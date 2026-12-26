use chonkie::Overlap;
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::{ChunkerKind, JsonChunk, load_tokenizer, run_chunk};

#[derive(Deserialize)]
struct ChunkRequest {
    text: Option<String>,
    texts: Option<Vec<String>>,
    #[serde(default = "default_chunker")]
    chunker: ChunkerKind,
    #[serde(default = "default_chunk_size")]
    chunk_size: usize,
    #[serde(default)]
    chunk_overlap: Option<f64>,
    tokenizer: Option<String>,
    #[serde(default = "default_language")]
    language: String,
    #[serde(default)]
    include_context: bool,
}

#[derive(Deserialize)]
struct CountRequest {
    text: String,
    tokenizer: Option<String>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
}

#[derive(Serialize)]
struct ChunkResponse {
    chunks: Vec<JsonChunk>,
}

#[derive(Serialize)]
struct BatchChunkResponse {
    batches: Vec<Vec<JsonChunk>>,
}

#[derive(Serialize)]
struct CountResponse {
    token_count: usize,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

fn default_chunker() -> ChunkerKind {
    ChunkerKind::Recursive
}

fn default_chunk_size() -> usize {
    2048
}

fn default_language() -> String {
    "auto".to_owned()
}

fn parse_overlap_num(v: Option<f64>) -> Result<Overlap, String> {
    let Some(v) = v else {
        return Ok(Overlap::Tokens(0));
    };
    if !v.is_finite() || v < 0.0 {
        return Err("chunk_overlap must be a non-negative number".into());
    }
    if v > 0.0 && v < 1.0 {
        return Ok(Overlap::Fraction(v));
    }
    if v.fract() != 0.0 {
        return Err(
            "chunk_overlap must be a non-negative integer (tokens) or float in (0, 1)".into(),
        );
    }
    Ok(Overlap::Tokens(v as usize))
}

fn json_response<T: Serialize>(status: u16, body: &T) -> Response<std::io::Cursor<Vec<u8>>> {
    let data = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let header = Header::from_bytes("Content-Type", "application/json").unwrap();
    Response::from_data(data)
        .with_status_code(StatusCode(status))
        .with_header(header)
}

fn handle_request(mut req: Request) {
    let method = req.method().clone();
    let url = req.url().split('?').next().unwrap_or("").to_owned();

    let resp = match (method, url.as_str()) {
        (Method::Get, "/health") => json_response(
            200,
            &HealthResponse {
                status: "ok",
                version: env!("CARGO_PKG_VERSION"),
            },
        ),
        (Method::Post, "/v1/chunk") => {
            let mut body = String::new();
            if let Err(e) = req.as_reader().read_to_string(&mut body) {
                json_response(
                    400,
                    &ErrorResponse {
                        error: format!("failed to read body: {e}"),
                    },
                )
            } else {
                match serde_json::from_str::<ChunkRequest>(&body) {
                    Err(e) => json_response(
                        400,
                        &ErrorResponse {
                            error: format!("invalid JSON: {e}"),
                        },
                    ),
                    Ok(payload) => handle_chunk(payload),
                }
            }
        }
        (Method::Post, "/v1/count") => {
            let mut body = String::new();
            if let Err(e) = req.as_reader().read_to_string(&mut body) {
                json_response(
                    400,
                    &ErrorResponse {
                        error: format!("failed to read body: {e}"),
                    },
                )
            } else {
                match serde_json::from_str::<CountRequest>(&body) {
                    Err(e) => json_response(
                        400,
                        &ErrorResponse {
                            error: format!("invalid JSON: {e}"),
                        },
                    ),
                    Ok(payload) => match load_tokenizer(payload.tokenizer.as_deref()) {
                        Err(e) => json_response(400, &ErrorResponse { error: e }),
                        Ok(mut tok) => match tok.count(&payload.text) {
                            Ok(n) => json_response(200, &CountResponse { token_count: n }),
                            Err(e) => json_response(
                                400,
                                &ErrorResponse {
                                    error: e.to_string(),
                                },
                            ),
                        },
                    },
                }
            }
        }
        _ => json_response(
            404,
            &ErrorResponse {
                error: "not found".into(),
            },
        ),
    };

    let _ = req.respond(resp);
}

fn handle_chunk(req: ChunkRequest) -> Response<std::io::Cursor<Vec<u8>>> {
    let overlap = match parse_overlap_num(req.chunk_overlap) {
        Ok(o) => o,
        Err(e) => return json_response(400, &ErrorResponse { error: e }),
    };

    match (req.text, req.texts) {
        (Some(text), None) => {
            let tok = match load_tokenizer(req.tokenizer.as_deref()) {
                Ok(t) => t,
                Err(e) => return json_response(400, &ErrorResponse { error: e }),
            };
            match run_chunk(
                &text,
                req.chunker,
                req.chunk_size,
                overlap,
                tok,
                &req.language,
                req.include_context,
            ) {
                Ok(chunks) => json_response(200, &ChunkResponse { chunks }),
                Err(e) => json_response(400, &ErrorResponse { error: e }),
            }
        }
        (None, Some(texts)) => {
            let mut batches = Vec::with_capacity(texts.len());
            for text in &texts {
                let tok = match load_tokenizer(req.tokenizer.as_deref()) {
                    Ok(t) => t,
                    Err(e) => return json_response(400, &ErrorResponse { error: e }),
                };
                match run_chunk(
                    text,
                    req.chunker,
                    req.chunk_size,
                    overlap,
                    tok,
                    &req.language,
                    req.include_context,
                ) {
                    Ok(chunks) => batches.push(chunks),
                    Err(e) => return json_response(400, &ErrorResponse { error: e }),
                }
            }
            json_response(200, &BatchChunkResponse { batches })
        }
        _ => json_response(
            400,
            &ErrorResponse {
                error: "provide exactly one of 'text' or 'texts'".into(),
            },
        ),
    }
}

pub(crate) fn serve(host: &str, port: u16) -> Result<(), String> {
    let addr = format!("{host}:{port}");
    let server = Server::http(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    eprintln!("chonkie server listening on http://{addr}");
    for request in server.incoming_requests() {
        handle_request(request);
    }
    Ok(())
}
