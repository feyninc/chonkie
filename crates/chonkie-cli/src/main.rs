mod server;

use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::ExitCode;

use chonkie::{
    Chunk, CodeChunker, Language, Overlap, RecursiveChunker, SentenceChunker, TokenChunker,
    Tokenizer, Visualizer,
};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;

#[derive(Parser)]
#[command(
    name = "chonkie",
    version,
    about = "Small, fast, correct text chunking"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Chunk a file or stdin.
    Chunk {
        /// Input file path (reads stdin when omitted or '-').
        file: Option<PathBuf>,
        /// Chunker strategy.
        #[arg(long, value_enum, default_value_t = ChunkerKind::Recursive)]
        chunker: ChunkerKind,
        /// Maximum tokens per chunk.
        #[arg(long, default_value_t = 2048)]
        chunk_size: usize,
        /// Overlap between chunks: integer tokens (e.g. 64) or fraction in (0, 1) (e.g. 0.1).
        #[arg(long, default_value = "0")]
        chunk_overlap: String,
        /// Tokenizer: 'characters', a Hugging Face repo (e.g. 'tokiers/gpt2'), or a local file path.
        #[arg(long)]
        tokenizer: Option<String>,
        /// Language for the code chunker (auto, python, typescript, rust, ...).
        #[arg(long, default_value = "auto")]
        language: String,
        /// Include enclosing scope headers when using --chunker code.
        #[arg(long)]
        context: bool,
        /// Output format.
        #[arg(long, value_enum, default_value_t = OutputFormat::Json)]
        format: OutputFormat,
        /// Visualizer theme for --format ansi or --format html.
        #[arg(long, default_value = "pastel")]
        theme: String,
    },
    /// Count exact tokens in a file or stdin.
    Count {
        /// Input file path (reads stdin when omitted or '-').
        file: Option<PathBuf>,
        /// Tokenizer: 'characters', a Hugging Face repo (e.g. 'tokiers/gpt2'), or a local file path.
        #[arg(long)]
        tokenizer: Option<String>,
    },
    /// Run the lightweight HTTP JSON API server.
    Serve {
        /// Bind address.
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        /// Listen port.
        #[arg(long, default_value_t = 8000)]
        port: u16,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ChunkerKind {
    Token,
    Sentence,
    Recursive,
    Code,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum OutputFormat {
    Json,
    Jsonl,
    Text,
    Ansi,
    Html,
}

#[derive(Serialize)]
pub(crate) struct JsonChunk {
    pub text: String,
    pub start: usize,
    pub end: usize,
    pub token_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<usize>,
}

pub(crate) fn load_tokenizer(spec: Option<&str>) -> Result<Tokenizer, String> {
    let Some(s) = spec else {
        return Ok(Tokenizer::default());
    };
    if s == "character" || s == "characters" {
        return Ok(Tokenizer::characters());
    }
    let path = PathBuf::from(s);
    if path.is_file() {
        return Tokenizer::open(&path).map_err(|e| e.to_string());
    }
    Ok(Tokenizer::pretrained(s))
}

pub(crate) fn parse_overlap_str(s: &str) -> Result<Overlap, String> {
    if let Ok(n) = s.parse::<usize>() {
        return Ok(Overlap::Tokens(n));
    }
    if let Ok(f) = s.parse::<f64>() {
        if !f.is_finite() || f < 0.0 {
            return Err("chunk_overlap must be non-negative".into());
        }
        return Ok(Overlap::Fraction(f));
    }
    Err(format!("invalid chunk_overlap '{s}'"))
}

pub(crate) fn run_chunk(
    text: &str,
    kind: ChunkerKind,
    chunk_size: usize,
    overlap: Overlap,
    tok: Tokenizer,
    language: &str,
    include_context: bool,
) -> Result<Vec<JsonChunk>, String> {
    match kind {
        ChunkerKind::Token => {
            let mut c = TokenChunker::new(tok)
                .chunk_size(chunk_size)
                .chunk_overlap(overlap);
            let chunks = c.chunk(text).map_err(|e| e.to_string())?;
            Ok(chunks
                .into_iter()
                .map(|ch| JsonChunk {
                    text: ch.text.to_owned(),
                    start: ch.start,
                    end: ch.end,
                    token_count: ch.token_count,
                    context: None,
                    start_line: None,
                    end_line: None,
                })
                .collect())
        }
        ChunkerKind::Sentence => {
            let mut c = SentenceChunker::new(tok)
                .chunk_size(chunk_size)
                .chunk_overlap(overlap);
            let chunks = c.chunk(text).map_err(|e| e.to_string())?;
            Ok(chunks
                .into_iter()
                .map(|ch| JsonChunk {
                    text: ch.text.to_owned(),
                    start: ch.start,
                    end: ch.end,
                    token_count: ch.token_count,
                    context: None,
                    start_line: None,
                    end_line: None,
                })
                .collect())
        }
        ChunkerKind::Recursive => {
            let mut c = RecursiveChunker::new(tok).chunk_size(chunk_size);
            let chunks = c.chunk(text).map_err(|e| e.to_string())?;
            Ok(chunks
                .into_iter()
                .map(|ch| JsonChunk {
                    text: ch.text.to_owned(),
                    start: ch.start,
                    end: ch.end,
                    token_count: ch.token_count,
                    context: None,
                    start_line: None,
                    end_line: None,
                })
                .collect())
        }
        ChunkerKind::Code => {
            let lang = Language::from_name(language)
                .ok_or_else(|| format!("unknown language '{language}'"))?;
            let mut c = CodeChunker::new(tok)
                .chunk_size(chunk_size)
                .chunk_overlap(overlap)
                .language(lang);
            if include_context {
                let chunks = c.chunk_with_context(text).map_err(|e| e.to_string())?;
                Ok(chunks
                    .into_iter()
                    .map(|cc| JsonChunk {
                        text: cc.chunk.text.to_owned(),
                        start: cc.chunk.start,
                        end: cc.chunk.end,
                        token_count: cc.chunk.token_count,
                        context: Some(cc.context.into_iter().map(str::to_owned).collect()),
                        start_line: Some(cc.start_line),
                        end_line: Some(cc.end_line),
                    })
                    .collect())
            } else {
                let chunks = c.chunk_with_context(text).map_err(|e| e.to_string())?;
                Ok(chunks
                    .into_iter()
                    .map(|cc| JsonChunk {
                        text: cc.chunk.text.to_owned(),
                        start: cc.chunk.start,
                        end: cc.chunk.end,
                        token_count: cc.chunk.token_count,
                        context: None,
                        start_line: Some(cc.start_line),
                        end_line: Some(cc.end_line),
                    })
                    .collect())
            }
        }
    }
}

fn read_input(file: Option<PathBuf>) -> Result<String, String> {
    match file {
        Some(path) if path.as_os_str() != "-" => {
            fs::read_to_string(&path).map_err(|e| format!("failed to read {}: {e}", path.display()))
        }
        _ => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| format!("failed to read stdin: {e}"))?;
            Ok(buf)
        }
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.command {
        Command::Chunk {
            file,
            chunker,
            chunk_size,
            chunk_overlap,
            tokenizer,
            language,
            context,
            format,
            theme,
        } => {
            let text = read_input(file)?;
            let tok = load_tokenizer(tokenizer.as_deref())?;
            let overlap = parse_overlap_str(&chunk_overlap)?;
            let chunks = run_chunk(&text, chunker, chunk_size, overlap, tok, &language, context)?;
            match format {
                OutputFormat::Json => {
                    let out = serde_json::to_string_pretty(&chunks).map_err(|e| e.to_string())?;
                    println!("{out}");
                }
                OutputFormat::Jsonl => {
                    for ch in &chunks {
                        let line = serde_json::to_string(ch).map_err(|e| e.to_string())?;
                        println!("{line}");
                    }
                }
                OutputFormat::Text => {
                    for (idx, ch) in chunks.iter().enumerate() {
                        if idx > 0 {
                            println!("---");
                        }
                        print!("{}", ch.text);
                        if !ch.text.ends_with('\n') {
                            println!();
                        }
                    }
                }
                OutputFormat::Ansi => {
                    let viz = Visualizer::from_theme(&theme).map_err(|e| e.to_string())?;
                    let core: Vec<Chunk<'_>> = chunks
                        .iter()
                        .map(|c| Chunk {
                            text: &text[c.start..c.end],
                            start: c.start,
                            end: c.end,
                            token_count: c.token_count,
                        })
                        .collect();
                    println!("{}", viz.render_ansi(&core, Some(&text)));
                }
                OutputFormat::Html => {
                    let viz = Visualizer::from_theme(&theme).map_err(|e| e.to_string())?;
                    let core: Vec<Chunk<'_>> = chunks
                        .iter()
                        .map(|c| Chunk {
                            text: &text[c.start..c.end],
                            start: c.start,
                            end: c.end,
                            token_count: c.token_count,
                        })
                        .collect();
                    print!(
                        "{}",
                        viz.render_html(&core, Some(&text), "Chunk Visualization")
                    );
                }
            }
            Ok(())
        }
        Command::Count { file, tokenizer } => {
            let text = read_input(file)?;
            let mut tok = load_tokenizer(tokenizer.as_deref())?;
            let n = tok.count(&text).map_err(|e| e.to_string())?;
            println!("{n}");
            Ok(())
        }
        Command::Serve { host, port } => server::serve(&host, port),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
