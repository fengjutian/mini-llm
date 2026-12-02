# Async inference server

`mini-llm-server` is the deployable counterpart to the dependency-free teaching
server in `mini-llm-cli`. It uses Axum/Tokio for HTTP while a pool of dedicated
bounded workers owns the non-`Send` educational model (one worker by default).

```bash
cargo run -p mini-llm-server -- \
  --checkpoint checkpoints/tiny-gpt.bin \
  --addr 127.0.0.1:8080 \
  --queue 32 \
  --workers 1
```

`--workers N` starts N independent model copies and dispatches requests
round-robin. Each worker has its own bounded queue of `--queue` slots, so the
total in-flight capacity is `queue × workers` and a worker whose queue is full
rejects the request with HTTP 429. `/health` reports `ready` only after every
worker has loaded its checkpoint.

Authentication (optional): if the server started with `--api-key TOKEN`,
`POST /generate` requires `x-api-key: TOKEN` or `Authorization: Bearer TOKEN`
and returns HTTP 401 otherwise. `/health` and `/metrics` stay unauthenticated.

Rate limiting: `--rate-limit N` allows `N` requests per minute per identity (the
API key when set, otherwise the `x-forwarded-for` header), returning HTTP 429
when the budget is exhausted.

Timeouts: `--timeout SECS` stops a generation once the wall-clock budget is
spent and finishes the stream with `event: error` / `data: timeout`; the
partial tokens already sent stay valid, and errors is incremented.

TLS is expected to terminate in front of the server:

```nginx
server {
    listen 443 ssl;
    server_name llm.example.com;
    ssl_certificate     /etc/ssl/fullchain.pem;
    ssl_certificate_key /etc/ssl/privkey.pem;
    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_buffering off;
        proxy_read_timeout 300s;
    }
}
```

`proxy_buffering off` keeps the SSE token stream unframed; the longer read
timeout covers slow generations.

Readiness:

```bash
curl http://127.0.0.1:8080/health
```

SSE generation:

```bash
curl -N -X POST http://127.0.0.1:8080/generate \
  -H 'content-type: application/json' \
  -d '{"prompt":"The ","tokens":32,"temperature":0.8,"seed":7,"stop":["\n"]}'
```

The HTTP side accepts concurrent clients, each worker's queue applies
backpressure, and a full queue returns HTTP 429. Generation is serialized per
worker because the teaching autograd graph uses `Rc<RefCell<_>>`; adding workers
is the supported way to serve more concurrent generations.

`stop` is an optional list of strings: the worker encodes each one with the
checkpoint tokenizer, stops as soon as the generated tail matches, and does not
emit the stop sequence itself. An empty or unmatched list leaves generation
unchanged.

Common patterns:

| goal | request field |
| --- | --- |
| stop at the end of a line | `"stop": ["\n"]` |
| stop at the next speaker label | `"stop": ["\nROMEO:", "\nJULIET:"]` |
| stop at a closing code fence | `"stop": ["```"]` |
| stop before a chat marker | `"stop": ["<|user|>"]` |

Matching is token-wise (case-sensitive) after encoding, so a stop string the
tokenizer cannot represent exactly will never match. The stop tokens are
generated internally (the model context stays valid) but are trimmed before the
SSE response, so clients never see them. The CLI `generate` command accepts the
same option as `--stop TEXT` (repeatable); with `--batch N` it uses the cached
batch path, which trims after generation rather than stopping early.

## Metrics

`GET /metrics` returns the counters plus the latency of completed generations
(measured from worker pickup to the final `done` event, excluding queue wait):

```json
{
  "uptime_seconds": 13,
  "ready": true,
  "queue_capacity": 32,
  "generate_requests": 1,
  "tokens_generated": 6,
  "errors": 0,
  "rejected": 0,
  "latency_ms_mean": 1.0,
  "latency_ms_p50": 1,
  "latency_ms_p95": 1,
  "latency_samples": 1,
  "queue_ms_mean": 0.0,
  "queue_ms_p95": 0,
  "queue_waits_samples": 1,
  "tokens_per_second": 0.46,
  "tokens_per_second_60s": 0.4
}
```

Latency samples are kept in a ring of the last 1024 generations, so the
percentiles describe recent traffic rather than the whole process lifetime.
`queue_ms_*` is the time between `POST /generate` enqueueing a job and the worker
picking it up (a queue-full rejection is counted in `rejected` instead).
`tokens_per_second` is a lifetime average (`tokens_generated / uptime_seconds`),
while `tokens_per_second_60s` sums the tokens of requests completed in the last
60 seconds and divides by 60, so it reads low for the first minute of a run.


## Hot reload

`POST /reload` replaces every worker's model in place and requires `--api-key`:

```bash
curl -X POST http://127.0.0.1:8080/reload \
  -H 'content-type: application/json' -H 'x-api-key: secret' \
  -d '{"checkpoint":"checkpoints/tiny-gpt.bin","lora":"checkpoints/tiny-gpt.lora.safetensors"}'
```

Workers reload one at a time; a failure stops the rollout and returns an error
while the untouched workers keep serving. The body is optional (defaults to the
server's original checkpoint), and the worker that is mid-request finishes it
before reloading.
## SafeTensors exchange

Export weights for inspection with Hugging Face-compatible SafeTensors tooling:

```bash
cargo run -p mini-llm-cli -- export-safetensors \
  --checkpoint checkpoints/tiny-gpt.bin \
  --bundle checkpoints/tiny-gpt-hf
```

The bundle contains `config.json`, `tokenizer.json`, and `model.safetensors`.
`mini_llm_train::load_hf_bundle` reconstructs both the model and tokenizer from
that directory. The lower-level `save_safetensors`/`load_safetensors` APIs remain
available for weights-only exchange. Optimizer state stays in native checkpoints.
