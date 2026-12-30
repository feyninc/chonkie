use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_chonkie")
}

fn run_with_stdin(args: &[&str], input: &str) -> (bool, String, String) {
    let mut child = Command::new(bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn chonkie");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.success(),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

#[test]
fn cli_chunk_all_four_chunkers_and_jsonl() {
    let sample = "First sentence. Second sentence.\n\nThird paragraph here 🦀!";
    for kind in ["token", "sentence", "recursive", "code"] {
        let (ok, stdout, stderr) = run_with_stdin(
            &[
                "chunk",
                "--chunker",
                kind,
                "--chunk-size",
                "20",
                "--tokenizer",
                "characters",
            ],
            sample,
        );
        assert!(ok, "{kind} failed: {stderr}");
        let chunks: Vec<serde_json::Value> = serde_json::from_str(&stdout).unwrap();
        let rebuilt: String = chunks.iter().map(|c| c["text"].as_str().unwrap()).collect();
        assert_eq!(rebuilt, sample, "{kind} did not reconstruct source");
        for c in &chunks {
            let s = c["start"].as_u64().unwrap() as usize;
            let e = c["end"].as_u64().unwrap() as usize;
            assert_eq!(&sample[s..e], c["text"].as_str().unwrap());
            assert!(c["token_count"].as_u64().unwrap() <= 20);
        }
    }

    let (ok, stdout, _) = run_with_stdin(
        &[
            "chunk",
            "--chunker",
            "sentence",
            "--chunk-size",
            "20",
            "--tokenizer",
            "characters",
            "--format",
            "jsonl",
        ],
        sample,
    );
    assert!(ok);
    assert!(stdout.lines().count() >= 2);
    for line in stdout.lines() {
        let _: serde_json::Value = serde_json::from_str(line).unwrap();
    }
}

#[test]
fn cli_code_context_and_count() {
    let py = "class A:\n    def f(self):\n        return 1\n\n    def g(self):\n        return 2\n";
    let (ok, stdout, stderr) = run_with_stdin(
        &[
            "chunk",
            "--chunker",
            "code",
            "--language",
            "python",
            "--context",
            "--chunk-size",
            "45",
            "--tokenizer",
            "characters",
        ],
        py,
    );
    assert!(ok, "stderr: {stderr}");
    let chunks: Vec<serde_json::Value> = serde_json::from_str(&stdout).unwrap();
    assert!(chunks.iter().any(|c| {
        c["context"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|h| h == "class A:"))
    }));
    assert_eq!(chunks[0]["start_line"], 1);
    assert!(chunks.last().unwrap()["end_line"].as_u64().unwrap() >= 5);

    let (ok, ansi_out, stderr) = run_with_stdin(
        &[
            "chunk",
            "--chunker",
            "token",
            "--chunk-size",
            "8",
            "--chunk-overlap",
            "2",
            "--tokenizer",
            "characters",
            "--format",
            "ansi",
            "--theme",
            "pastel_dark",
        ],
        "hello world from chonkie",
    );
    assert!(ok, "stderr: {stderr}");
    assert!(ansi_out.contains("\x1b[38;2;"));

    let (ok, html_out, stderr) = run_with_stdin(
        &[
            "chunk",
            "--chunker",
            "token",
            "--chunk-size",
            "8",
            "--tokenizer",
            "characters",
            "--format",
            "html",
        ],
        "hello <world>",
    );
    assert!(ok, "stderr: {stderr}");
    assert!(html_out.contains("<!DOCTYPE html>"));
    assert!(html_out.contains("&lt;w"));
    assert!(html_out.contains("&gt;"));

    let (ok, stdout, _) = run_with_stdin(&["count", "--tokenizer", "characters"], "hello 🦀");
    assert!(ok);
    assert_eq!(stdout.trim(), "7");
}

fn http_request(port: u16, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (head, body) = resp.split_once("\r\n\r\n").unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, body.to_owned())
}

#[test]
fn http_server_endpoints() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    let mut child = Command::new(bin())
        .args(["serve", "--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn chonkie serve");

    let mut ready = false;
    for _ in 0..50 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert!(ready, "server did not start in time");

    let (status, body) = http_request(port, "GET", "/health", None);
    assert_eq!(status, 200);
    let health: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["status"], "ok");

    let (status, body) = http_request(
        port,
        "POST",
        "/v1/count",
        Some(r#"{"text":"hello 🦀","tokenizer":"characters"}"#),
    );
    assert_eq!(status, 200);
    let count: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(count["token_count"], 7);

    let (status, body) = http_request(
        port,
        "POST",
        "/v1/chunk",
        Some(
            r#"{"text":"First sentence. Second sentence.","chunker":"sentence","chunk_size":20,"tokenizer":"characters"}"#,
        ),
    );
    assert_eq!(status, 200);
    let chunk_resp: serde_json::Value = serde_json::from_str(&body).unwrap();
    let rebuilt: String = chunk_resp["chunks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap())
        .collect();
    assert_eq!(rebuilt, "First sentence. Second sentence.");

    let (status, _) = http_request(
        port,
        "POST",
        "/v1/chunk",
        Some(r#"{"text":"hi","chunk_size":0,"tokenizer":"characters"}"#),
    );
    assert_eq!(status, 400);

    let _ = child.kill();
    let _ = child.wait();
}
