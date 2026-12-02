use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use mini_llm_model::Sampling;
use mini_llm_nn::Rng;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

const DEFAULT_QUEUE: usize = 32;
const MAX_TOKENS: usize = 512;
const LATENCY_SAMPLES: usize = 1024;
const RATE_WINDOW: Duration = Duration::from_secs(60);

#[derive(Clone)]
struct AppState {
    jobs: Vec<mpsc::Sender<WorkerMessage>>,
    ready: Arc<AtomicUsize>,
    workers: usize,
    metrics: Arc<Metrics>,
    queue_capacity: usize,
    checkpoint: PathBuf,
    api_key: Option<String>,
    limiter: Option<Arc<RateLimiter>>,
}

#[derive(Default)]
struct Metrics {
    started: Option<Instant>,
    generate_requests: AtomicU64,
    tokens_generated: AtomicU64,
    errors: AtomicU64,
    rejected: AtomicU64,
    durations_ms: Mutex<Vec<u64>>,
    queue_waits_ms: Mutex<Vec<u64>>,
    recent_tokens: Mutex<VecDeque<(Instant, u64)>>,
}

impl Metrics {
    fn new() -> Self {
        Self {
            started: Some(Instant::now()),
            ..Self::default()
        }
    }

    /// Records tokens produced by one completed request.
    fn record_tokens(&self, tokens: u64) {
        if let Ok(mut recent) = self.recent_tokens.lock() {
            recent.push_back((Instant::now(), tokens));
        }
    }

    /// Tokens per second over the last [`RATE_WINDOW`], divided by the window.
    fn tokens_per_second_window(&self) -> f64 {
        let Ok(mut recent) = self.recent_tokens.lock() else {
            return 0.0;
        };
        let now = Instant::now();
        while let Some((recorded_at, _)) = recent.front() {
            if now.saturating_duration_since(*recorded_at) > RATE_WINDOW {
                recent.pop_front();
            } else {
                break;
            }
        }
        let tokens: u64 = recent.iter().map(|(_, tokens)| *tokens).sum();
        tokens as f64 / RATE_WINDOW.as_secs_f64()
    }

    /// Records one completed generation (queue wait excluded).
    fn record_latency(&self, millis: u64) {
        if let Ok(mut durations) = self.durations_ms.lock() {
            if durations.len() == LATENCY_SAMPLES {
                durations.remove(0);
            }
            durations.push(millis);
        }
    }

    /// Records how long a job waited in the queue before pickup.
    fn record_queue_wait(&self, millis: u64) {
        if let Ok(mut waits) = self.queue_waits_ms.lock() {
            if waits.len() == LATENCY_SAMPLES {
                waits.remove(0);
            }
            waits.push(millis);
        }
    }

    /// `(mean, p50, p95, samples)` in milliseconds.
    fn latency_summary(&self) -> (f64, u64, u64, usize) {
        match self.durations_ms.lock() {
            Ok(values) => summarize(&values),
            Err(_) => (0.0, 0, 0, 0),
        }
    }

    /// `(mean, p50, p95, samples)` in milliseconds.
    fn queue_summary(&self) -> (f64, u64, u64, usize) {
        match self.queue_waits_ms.lock() {
            Ok(values) => summarize(&values),
            Err(_) => (0.0, 0, 0, 0),
        }
    }

    fn snapshot(&self, ready: bool, queue_capacity: usize) -> MetricsSnapshot {
        let (latency_ms_mean, latency_ms_p50, latency_ms_p95, latency_samples) =
            self.latency_summary();
        let (queue_ms_mean, _, queue_ms_p95, queue_waits_samples) = self.queue_summary();
        let uptime_seconds = self
            .started
            .map(|started| started.elapsed().as_secs())
            .unwrap_or(0);
        let tokens_generated = self.tokens_generated.load(Ordering::Relaxed);
        let tokens_per_second = if uptime_seconds == 0 {
            0.0
        } else {
            tokens_generated as f64 / uptime_seconds as f64
        };
        let tokens_per_second_60s = self.tokens_per_second_window();
        MetricsSnapshot {
            uptime_seconds,
            ready,
            queue_capacity,
            generate_requests: self.generate_requests.load(Ordering::Relaxed),
            tokens_generated,
            errors: self.errors.load(Ordering::Relaxed),
            rejected: self.rejected.load(Ordering::Relaxed),
            latency_ms_mean,
            latency_ms_p50,
            latency_ms_p95,
            latency_samples,
            queue_ms_mean,
            queue_ms_p95,
            queue_waits_samples,
            tokens_per_second,
            tokens_per_second_60s,
        }
    }
}

fn summarize(values: &[u64]) -> (f64, u64, u64, usize) {
    if values.is_empty() {
        return (0.0, 0, 0, 0);
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let samples = sorted.len();
    let mean = sorted.iter().map(|value| *value as f64).sum::<f64>() / samples as f64;
    let p50 = sorted[samples * 50 / 100];
    let p95 = sorted[(samples * 95 / 100).min(samples - 1)];
    (mean, p50, p95, samples)
}

#[derive(Serialize)]
struct MetricsSnapshot {
    uptime_seconds: u64,
    ready: bool,
    queue_capacity: usize,
    generate_requests: u64,
    tokens_generated: u64,
    errors: u64,
    rejected: u64,
    latency_ms_mean: f64,
    latency_ms_p50: u64,
    latency_ms_p95: u64,
    latency_samples: usize,
    queue_ms_mean: f64,
    queue_ms_p95: u64,
    queue_waits_samples: usize,
    tokens_per_second: f64,
    tokens_per_second_60s: f64,
}

struct Job {
    request: GenerateRequest,
    events: mpsc::Sender<Result<Event, Infallible>>,
    queued_at: Instant,
}

/// What a worker can be asked to do.
#[allow(dead_code)] // Reload is wired to /reload in the next step.
enum WorkerMessage {
    Job(Job),
    Reload {
        checkpoint: PathBuf,
        lora: Option<PathBuf>,
        reply: std::sync::mpsc::Sender<Result<(), String>>,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct GenerateRequest {
    prompt: String,
    #[serde(default = "default_tokens")]
    tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    top_k: Option<usize>,
    top_p: Option<f32>,
    #[serde(default = "default_repetition_penalty")]
    repetition_penalty: f32,
    #[serde(default)]
    stop: Vec<String>,
    #[serde(default = "default_seed")]
    seed: u64,
}

/// Index where the first stop sequence starts (generated tail only).
#[allow(dead_code)]
fn trim_at_stop(tokens: &[usize], prompt_len: usize, stops: &[Vec<usize>]) -> usize {
    let mut end = tokens.len();
    for stop in stops {
        if stop.is_empty() || stop.len() > tokens.len().saturating_sub(prompt_len) {
            continue;
        }
        if let Some(index) = tokens[prompt_len..]
            .windows(stop.len())
            .position(|window| window == stop.as_slice())
        {
            end = end.min(prompt_len + index);
        }
    }
    end
}

#[derive(Serialize)]
struct Health<'a> {
    status: &'a str,
}

/// Accepts x-api-key: <key> or Authorization: Bearer <key>; no key means open.
/// Per-identity request limiter: at most `limit` requests per `window`.
struct RateLimiter {
    limit: usize,
    window: Duration,
    hits: Mutex<HashMap<String, VecDeque<Instant>>>,
}

impl RateLimiter {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            window: Duration::from_secs(60),
            hits: Mutex::new(HashMap::new()),
        }
    }

    /// True when `identity` is under the limit; records the request either way.
    fn allow(&self, identity: &str) -> bool {
        let now = Instant::now();
        let Ok(mut hits) = self.hits.lock() else {
            return true;
        };
        let entry = hits.entry(identity.to_string()).or_default();
        while let Some(oldest) = entry.front() {
            if now.saturating_duration_since(*oldest) > self.window {
                entry.pop_front();
            } else {
                break;
            }
        }
        if entry.len() >= self.limit {
            return false;
        }
        entry.push_back(now);
        true
    }
}
fn authorized(expected: Option<&str>, headers: &HeaderMap) -> bool {
    let Some(expected) = expected else {
        return true;
    };
    if let Some(value) = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
    {
        return value == expected;
    }
    headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(|value| value == expected)
        .unwrap_or(false)
}

fn default_tokens() -> usize {
    32
}
fn default_temperature() -> f32 {
    0.8
}
fn default_repetition_penalty() -> f32 {
    1.0
}

fn default_seed() -> u64 {
    2024
}

#[tokio::main]
async fn main() {
    let (address, checkpoint, queue, lora, api_key, rate_limit, timeout_secs, workers) =
        arguments();
    let workers = workers.max(1);
    let ready = Arc::new(AtomicUsize::new(0));
    let metrics = Arc::new(Metrics::new());
    let limiter = (rate_limit > 0).then(|| Arc::new(RateLimiter::new(rate_limit)));
    let mut jobs = Vec::with_capacity(workers);
    for _ in 0..workers {
        let (sender, receiver) = mpsc::channel(queue);
        jobs.push(sender);
        start_model_worker(
            checkpoint.clone(),
            lora.clone(),
            timeout_secs,
            receiver,
            ready.clone(),
            metrics.clone(),
        );
    }

    let state = AppState {
        jobs,
        ready,
        workers,
        metrics,
        queue_capacity: queue * workers,
        checkpoint,
        api_key,
        limiter,
    };
    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics_view))
        .route("/generate", post(generate))
        .route("/reload", post(reload))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .expect("bind inference server");
    println!("mini-llm async server listening on http://{address}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown())
        .await
        .expect("serve requests");
}

async fn health(State(state): State<AppState>) -> (StatusCode, Json<Health<'static>>) {
    if state.ready.load(Ordering::Acquire) >= state.workers {
        (StatusCode::OK, Json(Health { status: "ready" }))
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(Health { status: "loading" }),
        )
    }
}

async fn metrics_view(State(state): State<AppState>) -> Json<MetricsSnapshot> {
    Json(state.metrics.snapshot(
        state.ready.load(Ordering::Acquire) >= state.workers,
        state.queue_capacity,
    ))
}

async fn generate(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut request): Json<GenerateRequest>,
) -> Result<impl IntoResponse, StatusCode> {
    if !authorized(state.api_key.as_deref(), &headers) {
        state.metrics.rejected.fetch_add(1, Ordering::Relaxed);
        return Err(StatusCode::UNAUTHORIZED);
    }
    let identity = state
        .api_key
        .clone()
        .or_else(|| {
            headers
                .get("x-forwarded-for")
                .and_then(|value| value.to_str().ok())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "anonymous".to_string());
    if let Some(limiter) = &state.limiter {
        if !limiter.allow(&identity) {
            state.metrics.rejected.fetch_add(1, Ordering::Relaxed);
            return Err(StatusCode::TOO_MANY_REQUESTS);
        }
    }
    if state.ready.load(Ordering::Acquire) < state.workers {
        state.metrics.rejected.fetch_add(1, Ordering::Relaxed);
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    }
    request.tokens = request.tokens.clamp(1, MAX_TOKENS);
    request.temperature = request.temperature.clamp(0.0, 2.0);
    request.top_p = request.top_p.map(|value| value.clamp(0.0, 1.0));
    request.top_k = request.top_k.map(|value| value.max(1));
    let (events, stream) = mpsc::channel(16);
    state
        .metrics
        .generate_requests
        .fetch_add(1, Ordering::Relaxed);
    static NEXT_WORKER: AtomicUsize = AtomicUsize::new(0);
    let mut accepted = false;
    let first = NEXT_WORKER.fetch_add(1, Ordering::Relaxed);
    for offset in 0..state.jobs.len() {
        let index = (first + offset) % state.jobs.len();
        if state.jobs[index]
            .try_send(WorkerMessage::Job(Job {
                request: request.clone(),
                events: events.clone(),
                queued_at: Instant::now(),
            }))
            .is_ok()
        {
            accepted = true;
            break;
        }
    }
    if !accepted {
        state.metrics.rejected.fetch_add(1, Ordering::Relaxed);
        return Err(StatusCode::TOO_MANY_REQUESTS);
    }
    Ok(Sse::new(ReceiverStream::new(stream)).keep_alive(KeepAlive::default()))
}

fn start_model_worker(
    checkpoint: PathBuf,
    lora: Option<PathBuf>,
    timeout_secs: u64,
    mut jobs: mpsc::Receiver<WorkerMessage>,
    ready: Arc<AtomicUsize>,
    metrics: Arc<Metrics>,
) {
    std::thread::Builder::new()
        .name("mini-llm-model".into())
        .spawn(move || {
            let (mut model, mut tokenizer) = match mini_llm_train::load_checkpoint(&checkpoint) {
                Ok(loaded) => loaded,
                Err(error) => {
                    eprintln!("cannot load {}: {error}", checkpoint.display());
                    return;
                }
            };
            if let Some(path) = &lora {
                let (rank, scale) = match mini_llm_train::read_lora_metadata(path) {
                    Ok(values) => values,
                    Err(error) => {
                        eprintln!("cannot read LoRA metadata {}: {error}", path.display());
                        return;
                    }
                };
                let mut rng = Rng::new(7);
                model = match model.with_lora(rank, scale * rank as f32, &mut rng) {
                    Ok(model) => model,
                    Err(error) => {
                        eprintln!("cannot add LoRA adapters: {error}");
                        return;
                    }
                };
                if let Err(error) = mini_llm_train::load_lora_adapters(path, &model) {
                    eprintln!("cannot load LoRA adapters {}: {error}", path.display());
                    return;
                }
                println!("LoRA adapters: {} (rank {rank})", path.display());
            }
            ready.fetch_add(1, Ordering::Release);
            while let Some(message) = jobs.blocking_recv() {
                let job = match message {
                    WorkerMessage::Job(job) => job,
                    WorkerMessage::Reload {
                        checkpoint: path,
                        lora,
                        reply,
                    } => {
                        let result =
                            reload_model(&path, lora.as_deref(), &mut model, &mut tokenizer);
                        let _ = reply.send(result);
                        continue;
                    }
                };
                let started = Instant::now();
                let queued_ms = started.saturating_duration_since(job.queued_at).as_millis() as u64;
                let encoded = match tokenizer.encode(&job.request.prompt) {
                    Ok(tokens) if !tokens.is_empty() => tokens,
                    Ok(_) => vec![0],
                    Err(error) => {
                        metrics.errors.fetch_add(1, Ordering::Relaxed);
                        let _ = job.events.blocking_send(Ok(Event::default()
                            .event("error")
                            .data(error.to_string())));
                        metrics.record_queue_wait(queued_ms);
                        metrics.record_latency(started.elapsed().as_millis() as u64);
                        continue;
                    }
                };
                let sampling = Sampling {
                    temperature: job.request.temperature,
                    top_k: job.request.top_k,
                    top_p: job.request.top_p,
                    repetition_penalty: job.request.repetition_penalty,
                };
                let stop_sequences: Vec<Vec<usize>> = job
                    .request
                    .stop
                    .iter()
                    .filter_map(|stop| tokenizer.encode(stop).ok())
                    .filter(|tokens| !tokens.is_empty())
                    .collect();
                let deadline =
                    (timeout_secs > 0).then(|| Instant::now() + Duration::from_secs(timeout_secs));
                let stop_limit = stop_sequences.iter().map(Vec::len).max().unwrap_or(0);
                let mut timed_out = false;
                let mut disconnected = false;
                let mut pending: Vec<usize> = Vec::new();
                let mut sent: u64 = 0;
                let mut rng = Rng::new(job.request.seed);
                let result = model.generate_streaming(
                    &encoded,
                    job.request.tokens,
                    sampling,
                    &mut rng,
                    &stop_sequences,
                    |token| {
                        if let Some(deadline) = deadline {
                            if Instant::now() >= deadline {
                                timed_out = true;
                                return false;
                            }
                        }
                        pending.push(token);
                        if let Some(index) = stop_sequences
                            .iter()
                            .position(|stop| pending.ends_with(stop))
                        {
                            let stop_len = stop_sequences[index].len();
                            pending.truncate(pending.len() - stop_len);
                            return false;
                        }
                        while pending.len() > stop_limit {
                            let token = pending.remove(0);
                            let text = tokenizer.decode(&[token]).unwrap_or_default();
                            if job
                                .events
                                .blocking_send(Ok(Event::default().event("token").data(text)))
                                .is_err()
                            {
                                disconnected = true;
                                return false;
                            }
                            sent += 1;
                        }
                        true
                    },
                );
                if !disconnected {
                    for token in pending.drain(..) {
                        let text = tokenizer.decode(&[token]).unwrap_or_default();
                        if job
                            .events
                            .blocking_send(Ok(Event::default().event("token").data(text)))
                            .is_err()
                        {
                            disconnected = true;
                            break;
                        }
                        sent += 1;
                    }
                }
                metrics.tokens_generated.fetch_add(sent, Ordering::Relaxed);
                metrics.record_tokens(sent);
                match result {
                    Ok(_) => {
                        if timed_out {
                            metrics.errors.fetch_add(1, Ordering::Relaxed);
                            let _ = job
                                .events
                                .blocking_send(Ok(Event::default().event("error").data("timeout")));
                        } else if !disconnected {
                            let _ = job
                                .events
                                .blocking_send(Ok(Event::default().event("done").data("{}")));
                        }
                    }
                    Err(error) => {
                        metrics.errors.fetch_add(1, Ordering::Relaxed);
                        let _ = job.events.blocking_send(Ok(Event::default()
                            .event("error")
                            .data(error.to_string())));
                    }
                }
                metrics.record_queue_wait(queued_ms);
                metrics.record_latency(started.elapsed().as_millis() as u64);
            }
        })
        .expect("start model worker");
}

async fn shutdown() {
    let _ = tokio::signal::ctrl_c().await;
}

#[derive(Debug, Deserialize)]
struct ReloadRequest {
    #[serde(default)]
    checkpoint: Option<String>,
    #[serde(default)]
    lora: Option<String>,
}

/// Replaces the worker's model in place; on error the old model is untouched.
fn reload_model(
    checkpoint: &std::path::Path,
    lora: Option<&std::path::Path>,
    model: &mut mini_llm_model::TinyGpt,
    tokenizer: &mut mini_llm_data::Tokenizer,
) -> Result<(), String> {
    let (mut new_model, new_tokenizer) =
        mini_llm_train::load_checkpoint(checkpoint).map_err(|error| error.to_string())?;
    if let Some(path) = lora {
        let (rank, scale) =
            mini_llm_train::read_lora_metadata(path).map_err(|error| error.to_string())?;
        let mut rng = Rng::new(7);
        new_model = new_model
            .with_lora(rank, scale * rank as f32, &mut rng)
            .map_err(|error| error.to_string())?;
        mini_llm_train::load_lora_adapters(path, &new_model).map_err(|error| error.to_string())?;
    }
    *model = new_model;
    *tokenizer = new_tokenizer;
    Ok(())
}

/// `POST /reload` — rolling reload of every worker; requires `--api-key`.
async fn reload(
    State(state): State<AppState>,
    headers: HeaderMap,
    payload: Option<Json<ReloadRequest>>,
) -> Result<StatusCode, StatusCode> {
    let request = payload
        .map(|Json(request)| request)
        .unwrap_or(ReloadRequest {
            checkpoint: None,
            lora: None,
        });
    if state.api_key.is_none() || !authorized(state.api_key.as_deref(), &headers) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let checkpoint = PathBuf::from(
        request
            .checkpoint
            .unwrap_or_else(|| state.checkpoint.to_string_lossy().into_owned()),
    );
    let lora = request.lora.map(PathBuf::from);
    for sender in &state.jobs {
        let (reply, receiver) = std::sync::mpsc::channel();
        sender
            .send(WorkerMessage::Reload {
                checkpoint: checkpoint.clone(),
                lora: lora.clone(),
                reply,
            })
            .await
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
        let received = tokio::task::spawn_blocking(move || {
            receiver.recv_timeout(std::time::Duration::from_secs(120))
        })
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        if !matches!(received, Ok(Ok(()))) {
            return Err(StatusCode::INTERNAL_SERVER_ERROR);
        }
    }
    Ok(StatusCode::OK)
}
fn arguments() -> (
    SocketAddr,
    PathBuf,
    usize,
    Option<PathBuf>,
    Option<String>,
    usize,
    u64,
    usize,
) {
    let mut address = "127.0.0.1:8080".parse().unwrap();
    let mut checkpoint = PathBuf::from("checkpoints/tiny-gpt.bin");
    let mut queue = DEFAULT_QUEUE;
    let mut lora = None;
    let mut api_key = None;
    let mut rate_limit = 0usize;
    let mut timeout_secs = 0u64;
    let mut workers = 1usize;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--addr" => {
                address = args
                    .get(index + 1)
                    .expect("--addr value")
                    .parse()
                    .expect("valid address")
            }
            "--checkpoint" => checkpoint = args.get(index + 1).expect("--checkpoint value").into(),
            "--lora" => lora = Some(args.get(index + 1).expect("--lora value").into()),
            "--api-key" => {
                api_key = Some(args.get(index + 1).expect("--api-key value").to_string())
            }
            "--workers" => {
                workers = args
                    .get(index + 1)
                    .expect("--workers value")
                    .parse::<usize>()
                    .expect("valid worker count")
            }
            "--timeout" => {
                timeout_secs = args
                    .get(index + 1)
                    .expect("--timeout value")
                    .parse::<u64>()
                    .expect("valid timeout")
            }
            "--rate-limit" => {
                rate_limit = args
                    .get(index + 1)
                    .expect("--rate-limit value")
                    .parse::<usize>()
                    .expect("valid rate limit")
            }
            "--queue" => {
                queue = args
                    .get(index + 1)
                    .expect("--queue value")
                    .parse::<usize>()
                    .expect("valid queue")
                    .max(1)
            }
            other => panic!("unknown argument: {other}"),
        }
        index += 2;
    }
    (
        address,
        checkpoint,
        queue,
        lora,
        api_key,
        rate_limit,
        timeout_secs,
        workers,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_trimming_cuts_at_first_match() {
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(trim_at_stop(&tokens, 2, &[vec![4, 5]]), 3);
        assert_eq!(trim_at_stop(&tokens, 2, &[vec![7]]), 6);
        assert_eq!(trim_at_stop(&tokens, 2, &[vec![9]]), 8);
        assert_eq!(trim_at_stop(&tokens, 2, &[]), 8);
    }
    #[test]
    fn snapshot_reports_counters_and_uptime() {
        let metrics = Metrics::new();
        metrics.generate_requests.fetch_add(3, Ordering::Relaxed);
        metrics.tokens_generated.fetch_add(42, Ordering::Relaxed);
        metrics.errors.fetch_add(1, Ordering::Relaxed);
        metrics.rejected.fetch_add(2, Ordering::Relaxed);
        let snapshot = metrics.snapshot(true, 8);
        assert_eq!(snapshot.generate_requests, 3);
        assert_eq!(snapshot.tokens_generated, 42);
        assert_eq!(snapshot.errors, 1);
        assert_eq!(snapshot.rejected, 2);
        assert!(snapshot.ready);
        assert_eq!(snapshot.queue_capacity, 8);
    }

    #[test]
    fn snapshot_reports_latency_percentiles() {
        let metrics = Metrics::new();
        for millis in [10, 20, 30, 40, 50] {
            metrics.record_latency(millis);
        }
        metrics.record_queue_wait(4);
        metrics.record_queue_wait(8);
        metrics.record_tokens(120);
        let snapshot = metrics.snapshot(true, 8);
        assert_eq!(snapshot.latency_samples, 5);
        assert!((snapshot.latency_ms_mean - 30.0).abs() < 1e-9);
        assert_eq!(snapshot.latency_ms_p50, 30);
        assert_eq!(snapshot.latency_ms_p95, 50);
        assert_eq!(snapshot.queue_waits_samples, 2);
        assert!((snapshot.queue_ms_mean - 6.0).abs() < 1e-9);
        assert_eq!(snapshot.queue_ms_p95, 8);
        assert!(snapshot.tokens_per_second >= 0.0);
        assert!((snapshot.tokens_per_second_60s - 2.0).abs() < 1e-9);
    }
}

#[cfg(test)]
mod auth_tests {
    use super::*;

    #[test]
    fn auth_accepts_matching_keys_only() {
        use axum::http::HeaderValue;

        let mut headers = HeaderMap::new();
        assert!(authorized(None, &headers));
        assert!(!authorized(Some("secret"), &headers));

        headers.insert("x-api-key", HeaderValue::from_static("secret"));
        assert!(authorized(Some("secret"), &headers));
        assert!(!authorized(Some("other"), &headers));

        headers.remove("x-api-key");
        headers.insert("authorization", HeaderValue::from_static("Bearer secret"));
        assert!(authorized(Some("secret"), &headers));
    }
}

#[cfg(test)]
mod limiter_tests {
    use super::*;

    #[test]
    fn limiter_enforces_the_budget_per_identity() {
        let limiter = RateLimiter::new(2);
        assert!(limiter.allow("a"));
        assert!(limiter.allow("a"));
        assert!(!limiter.allow("a"));
        assert!(limiter.allow("b"));
    }
}

#[cfg(test)]
mod reload_tests {
    use super::*;
    use mini_llm_data::{CharTokenizer, Tokenizer};
    use mini_llm_model::{ModelConfig, TinyGpt};

    fn tiny_model() -> (TinyGpt, Tokenizer) {
        let mut rng = Rng::new(1);
        let model = TinyGpt::new(ModelConfig::modern(16), &mut rng).unwrap();
        let tokenizer = Tokenizer::from(
            CharTokenizer::from_characters((0..16).map(|i| char::from(b'a' + i as u8)).collect())
                .unwrap(),
        );
        (model, tokenizer)
    }

    #[test]
    fn reload_rejects_missing_checkpoint_and_keeps_model() {
        let (mut model, mut tokenizer) = tiny_model();
        let before = model.parameters().len();
        let error = reload_model(
            std::path::Path::new("checkpoints/missing.bin"),
            None,
            &mut model,
            &mut tokenizer,
        )
        .unwrap_err();
        assert!(!error.is_empty());
        assert_eq!(model.parameters().len(), before);
    }
}
