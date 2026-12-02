//! Minimal concurrent load test for `mini-llm-server` (std only).
//!
//! ```text
//! cargo run --release -p mini-llm-server --example loadtest -- ADDR CONCURRENCY REQUESTS TOKENS
//! cargo run --release -p mini-llm-server --example loadtest -- 127.0.0.1:8080 8 4 128
//! ```

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let address = args
        .first()
        .cloned()
        .unwrap_or_else(|| "127.0.0.1:8080".to_string());
    let concurrency: usize = args
        .get(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let per_thread: usize = args
        .get(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(4);
    let tokens: usize = args
        .get(3)
        .and_then(|value| value.parse().ok())
        .unwrap_or(128);
    let body = format!(r#"{{"prompt":"ROMEO:","tokens":{tokens},"temperature":0.0,"seed":1}}"#);

    let started = Instant::now();
    let total: usize = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..concurrency)
            .map(|_| {
                let address = address.clone();
                let body = body.clone();
                scope.spawn(move || {
                    let mut produced = 0usize;
                    for _ in 0..per_thread {
                        let Ok(mut stream) = TcpStream::connect(&address) else {
                            eprintln!("connect failed: {address}");
                            continue;
                        };
                        let request = format!(
                            "POST /generate HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        if stream.write_all(request.as_bytes()).is_err() {
                            continue;
                        }
                        let mut response = String::new();
                        let _ = stream.read_to_string(&mut response);
                        produced += response.matches("event: token").count();
                    }
                    produced
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .sum()
    });
    let elapsed = started.elapsed().as_secs_f64();
    let requests = concurrency * per_thread;
    println!(
        "concurrency={concurrency} requests={requests} tokens={total} wall={elapsed:.3}s \
         requests/s={:.1} tokens/s={:.0}",
        requests as f64 / elapsed,
        total as f64 / elapsed
    );
}
