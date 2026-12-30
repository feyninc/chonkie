//! Node.js / TypeScript bindings for `chonkie` via `napi-rs`.
//!
//! Wraps the four Rust chunkers (`TokenChunker`, `SentenceChunker`,
//! `RecursiveChunker`, `CodeChunker`) with zero reimplemented chunking logic.
//! Converts Rust UTF-8 byte offsets into JavaScript UTF-16 code unit indices
//! so `text.slice(chunk.startIndex, chunk.endIndex) === chunk.text` for every
//! string, including emoji surrogate pairs and CJK text.

use std::path::PathBuf;
use std::sync::Mutex;

use chonkie_core::{
    Chunk, CodeChunker, Error, Include, Language, LanguageSpec, Level, Overlap, RecursiveChunker,
    SentenceChunker, TokenChunker, Tokenizer, Visualizer,
};
use napi::NapiRaw;
use napi::bindgen_prelude::*;
use napi_derive::napi;

fn to_napi_err(err: Error) -> napi::Error {
    match err {
        Error::Config(msg) => napi::Error::new(Status::InvalidArg, msg),
        other => napi::Error::new(Status::GenericFailure, other.to_string()),
    }
}

/// Converts Rust UTF-8 byte offsets into JavaScript UTF-16 code unit indices.
/// ASCII strings are O(1) identity; non-ASCII strings walk a single cursor.
struct ByteToUtf16<'a> {
    text: &'a str,
    ascii: bool,
    byte_pos: usize,
    utf16_pos: usize,
}

impl<'a> ByteToUtf16<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            ascii: text.is_ascii(),
            byte_pos: 0,
            utf16_pos: 0,
        }
    }

    fn at(&mut self, byte_idx: usize) -> u32 {
        if self.ascii {
            return byte_idx as u32;
        }
        if byte_idx >= self.byte_pos {
            self.utf16_pos += self.text[self.byte_pos..byte_idx].encode_utf16().count();
        } else {
            self.utf16_pos -= self.text[byte_idx..self.byte_pos].encode_utf16().count();
        }
        self.byte_pos = byte_idx;
        self.utf16_pos as u32
    }
}

#[derive(Clone)]
enum TokenizerSpec {
    Characters,
    Pretrained(String),
    Open(PathBuf),
    Json(String),
}

impl TokenizerSpec {
    fn build(&self) -> std::result::Result<Tokenizer, Error> {
        match self {
            Self::Characters => Ok(Tokenizer::characters()),
            Self::Pretrained(repo) => Ok(Tokenizer::pretrained(repo.clone())),
            Self::Open(path) => Tokenizer::open(path),
            Self::Json(text) => Tokenizer::json(text),
        }
    }
}

fn parse_tokenizer(env: &Env, tok: Option<Unknown>) -> Result<Tokenizer> {
    let Some(val) = tok else {
        return Ok(Tokenizer::default());
    };
    match val.get_type()? {
        ValueType::Undefined | ValueType::Null => Ok(Tokenizer::default()),
        ValueType::String => {
            let s = val.coerce_to_string()?.into_utf8()?.into_owned()?;
            if s == "character" || s == "characters" {
                return Ok(Tokenizer::characters());
            }
            let path = PathBuf::from(&s);
            if path.is_file() {
                return Tokenizer::open(&path).map_err(to_napi_err);
            }
            Ok(Tokenizer::pretrained(s))
        }
        ValueType::Object => {
            let js_tok =
                unsafe { <&JsTokenizer as FromNapiValue>::from_napi_value(env.raw(), val.raw()) }
                    .map_err(|_| {
                    napi::Error::new(
                        Status::InvalidArg,
                        "tokenizer must be a Tokenizer instance or string",
                    )
                })?;
            js_tok.spec.build().map_err(to_napi_err)
        }
        _ => Err(napi::Error::new(
            Status::InvalidArg,
            "tokenizer must be a Tokenizer instance or string",
        )),
    }
}

fn parse_overlap(overlap: Option<f64>) -> Result<Overlap> {
    let Some(v) = overlap else {
        return Ok(Overlap::Tokens(0));
    };
    if !v.is_finite() || v < 0.0 {
        return Err(napi::Error::new(
            Status::InvalidArg,
            "chunkOverlap must be a non-negative number",
        ));
    }
    if v > 0.0 && v < 1.0 {
        return Ok(Overlap::Fraction(v));
    }
    if v.fract() != 0.0 {
        return Err(napi::Error::new(
            Status::InvalidArg,
            "chunkOverlap must be a non-negative integer (tokens) or a float in (0, 1) (fraction)",
        ));
    }
    Ok(Overlap::Tokens(v as usize))
}

fn parse_include(s: Option<String>) -> Result<Include> {
    match s.as_deref().unwrap_or("prev") {
        "prev" => Ok(Include::Prev),
        "next" => Ok(Include::Next),
        other => Err(napi::Error::new(
            Status::InvalidArg,
            format!("includeDelim must be 'prev' or 'next', got '{other}'"),
        )),
    }
}

fn parse_language(name: Option<String>) -> Result<Language> {
    let name = name.as_deref().unwrap_or("auto");
    Language::from_name(name).ok_or_else(|| {
        napi::Error::new(
            Status::InvalidArg,
            format!(
                "unknown language '{name}'; expected one of auto, python, typescript, javascript, rust, go, java, c, cpp, csharp, html, css, markdown"
            ),
        )
    })
}

fn convert_chunks(text: &str, chunks: Vec<chonkie_core::Chunk<'_>>) -> Vec<JsChunk> {
    let mut conv = ByteToUtf16::new(text);
    chunks
        .into_iter()
        .map(|c| {
            let start_index = conv.at(c.start);
            let end_index = conv.at(c.end);
            JsChunk {
                text: c.text.to_owned(),
                start_index,
                end_index,
                token_count: c.token_count as u32,
            }
        })
        .collect()
}

/// A single chunk of text with exact UTF-16 offsets and token count.
#[napi(object, js_name = "Chunk")]
pub struct JsChunk {
    pub text: String,
    pub start_index: u32,
    pub end_index: u32,
    pub token_count: u32,
}

/// A code chunk with enclosing scope headers.
#[napi(object, js_name = "CodeChunk")]
pub struct JsCodeChunk {
    pub text: String,
    pub start_index: u32,
    pub end_index: u32,
    pub token_count: u32,
    pub context: Vec<String>,
    pub start_line: u32,
    pub end_line: u32,
}

/// One delimiter level for `RecursiveChunker`.
#[napi(object, js_name = "RecursiveLevel")]
pub struct JsRecursiveLevel {
    pub delimiters: Vec<String>,
    pub include: Option<String>,
}

/// Block comment syntax for a custom `LanguageSpec`.
#[napi(object, js_name = "BlockComment")]
pub struct JsBlockComment {
    pub open: String,
    pub close: String,
    pub nested: Option<bool>,
}

/// Custom language specification for `CodeChunker`.
#[napi(object, js_name = "LanguageSpec")]
pub struct JsLanguageSpec {
    pub name: String,
    /// `"brace"` (default) or `"indent"`.
    pub kind: Option<String>,
    pub line_comments: Option<Vec<String>>,
    pub block_comment: Option<JsBlockComment>,
    pub string_quotes: Option<String>,
    pub triple_quotes: Option<bool>,
    pub raw_strings: Option<bool>,
    pub attach_prefixes: Option<Vec<String>>,
    pub import_prefixes: Option<Vec<String>>,
}

fn build_language_spec(js: JsLanguageSpec) -> Result<LanguageSpec> {
    let mut spec = match js.kind.as_deref().unwrap_or("brace") {
        "brace" => LanguageSpec::brace(js.name),
        "indent" => LanguageSpec::indent(js.name),
        other => {
            return Err(napi::Error::new(
                Status::InvalidArg,
                format!("spec.kind must be 'brace' or 'indent', got '{other}'"),
            ));
        }
    };
    if let Some(comments) = js.line_comments {
        spec = spec.line_comments(comments);
    }
    if let Some(bc) = js.block_comment {
        spec = spec.block_comment(bc.open, bc.close, bc.nested.unwrap_or(false));
    }
    if let Some(quotes) = js.string_quotes {
        if !quotes.is_ascii() {
            return Err(napi::Error::new(
                Status::InvalidArg,
                "stringQuotes must contain ASCII quote bytes",
            ));
        }
        spec = spec.string_quotes(quotes.into_bytes());
    }
    spec = spec
        .triple_quotes(js.triple_quotes.unwrap_or(false))
        .raw_strings(js.raw_strings.unwrap_or(false));
    if let Some(prefixes) = js.attach_prefixes {
        spec = spec.attach_prefixes(prefixes);
    }
    if let Some(prefixes) = js.import_prefixes {
        spec = spec.import_prefixes(prefixes);
    }
    Ok(spec)
}

/// Tokenizer used by chunkers to count tokens.
#[napi(js_name = "Tokenizer")]
pub struct JsTokenizer {
    spec: TokenizerSpec,
    inner: Mutex<Tokenizer>,
}

#[napi]
impl JsTokenizer {
    /// Count Unicode characters as tokens (zero downloads, zero deps).
    #[napi(factory)]
    pub fn characters() -> Self {
        Self {
            spec: TokenizerSpec::Characters,
            inner: Mutex::new(Tokenizer::characters()),
        }
    }

    /// Download and cache a tokenizer from Hugging Face Hub (default: `tokiers/gpt2`).
    #[napi(factory)]
    pub fn pretrained(repo: Option<String>) -> Self {
        let repo = repo.unwrap_or_else(|| "tokiers/gpt2".to_owned());
        Self {
            spec: TokenizerSpec::Pretrained(repo.clone()),
            inner: Mutex::new(Tokenizer::pretrained(repo)),
        }
    }

    /// Load a local `.tokie` or `tokenizer.json` file.
    #[napi(factory)]
    pub fn open(path: String) -> Result<Self> {
        let path_buf = PathBuf::from(path);
        let tok = Tokenizer::open(&path_buf).map_err(to_napi_err)?;
        Ok(Self {
            spec: TokenizerSpec::Open(path_buf),
            inner: Mutex::new(tok),
        })
    }

    /// Parse a Hugging Face `tokenizer.json` from a string.
    #[napi(factory)]
    pub fn json(text: String) -> Result<Self> {
        let tok = Tokenizer::json(&text).map_err(to_napi_err)?;
        Ok(Self {
            spec: TokenizerSpec::Json(text),
            inner: Mutex::new(tok),
        })
    }

    /// Exact token count of `text`.
    #[napi]
    pub fn count(&self, text: String) -> Result<u32> {
        let mut tok = self.inner.lock().unwrap();
        let n = tok.count(&text).map_err(to_napi_err)?;
        Ok(n as u32)
    }

    /// Exact token counts for a batch of strings.
    #[napi]
    pub fn count_batch(&self, texts: Vec<String>) -> Result<Vec<u32>> {
        let mut tok = self.inner.lock().unwrap();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let counts = tok.count_batch(&refs).map_err(to_napi_err)?;
        Ok(counts.into_iter().map(|n| n as u32).collect())
    }
}

#[napi(object)]
pub struct TokenChunkerOptions {
    pub tokenizer: Option<Unknown>,
    pub chunk_size: Option<u32>,
    pub chunk_overlap: Option<f64>,
}

/// Fixed-size token window chunker with optional token or fractional overlap.
#[napi(js_name = "TokenChunker")]
pub struct JsTokenChunker {
    inner: Mutex<TokenChunker>,
}

#[napi]
impl JsTokenChunker {
    #[napi(constructor)]
    pub fn new(env: Env, options: Option<TokenChunkerOptions>) -> Result<Self> {
        let opts = options.unwrap_or(TokenChunkerOptions {
            tokenizer: None,
            chunk_size: None,
            chunk_overlap: None,
        });
        let tok = parse_tokenizer(&env, opts.tokenizer)?;
        let overlap = parse_overlap(opts.chunk_overlap)?;
        let chunk_size = opts.chunk_size.unwrap_or(2048) as usize;
        let chunker = TokenChunker::new(tok)
            .chunk_size(chunk_size)
            .chunk_overlap(overlap);
        Ok(Self {
            inner: Mutex::new(chunker),
        })
    }

    #[napi]
    pub fn chunk(&self, text: String) -> Result<Vec<JsChunk>> {
        let mut inner = self.inner.lock().unwrap();
        let chunks = inner.chunk(&text).map_err(to_napi_err)?;
        Ok(convert_chunks(&text, chunks))
    }

    #[napi]
    pub fn chunk_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<JsChunk>>> {
        let mut inner = self.inner.lock().unwrap();
        texts
            .iter()
            .map(|t| {
                let chunks = inner.chunk(t).map_err(to_napi_err)?;
                Ok(convert_chunks(t, chunks))
            })
            .collect()
    }
}

#[napi(object)]
pub struct SentenceChunkerOptions {
    pub tokenizer: Option<Unknown>,
    pub chunk_size: Option<u32>,
    pub chunk_overlap: Option<f64>,
    pub delimiters: Option<Vec<String>>,
    pub include_delim: Option<String>,
}

/// Sentence-boundary chunker with smart abbreviation/decimal/CJK detection and overlap.
#[napi(js_name = "SentenceChunker")]
pub struct JsSentenceChunker {
    inner: Mutex<SentenceChunker>,
}

#[napi]
impl JsSentenceChunker {
    #[napi(constructor)]
    pub fn new(env: Env, options: Option<SentenceChunkerOptions>) -> Result<Self> {
        let opts = options.unwrap_or(SentenceChunkerOptions {
            tokenizer: None,
            chunk_size: None,
            chunk_overlap: None,
            delimiters: None,
            include_delim: None,
        });
        let tok = parse_tokenizer(&env, opts.tokenizer)?;
        let overlap = parse_overlap(opts.chunk_overlap)?;
        let chunk_size = opts.chunk_size.unwrap_or(2048) as usize;
        let mut chunker = SentenceChunker::new(tok)
            .chunk_size(chunk_size)
            .chunk_overlap(overlap);
        if let Some(delims) = opts.delimiters {
            let inc = parse_include(opts.include_delim)?;
            chunker = chunker.delimiters(delims, inc);
        }
        Ok(Self {
            inner: Mutex::new(chunker),
        })
    }

    #[napi]
    pub fn chunk(&self, text: String) -> Result<Vec<JsChunk>> {
        let mut inner = self.inner.lock().unwrap();
        let chunks = inner.chunk(&text).map_err(to_napi_err)?;
        Ok(convert_chunks(&text, chunks))
    }

    #[napi]
    pub fn chunk_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<JsChunk>>> {
        let mut inner = self.inner.lock().unwrap();
        texts
            .iter()
            .map(|t| {
                let chunks = inner.chunk(t).map_err(to_napi_err)?;
                Ok(convert_chunks(t, chunks))
            })
            .collect()
    }
}

#[napi(object)]
pub struct RecursiveChunkerOptions {
    pub tokenizer: Option<Unknown>,
    pub chunk_size: Option<u32>,
    pub levels: Option<Vec<JsRecursiveLevel>>,
}

/// Hierarchical delimiter chunker.
#[napi(js_name = "RecursiveChunker")]
pub struct JsRecursiveChunker {
    inner: Mutex<RecursiveChunker>,
}

#[napi]
impl JsRecursiveChunker {
    #[napi(constructor)]
    pub fn new(env: Env, options: Option<RecursiveChunkerOptions>) -> Result<Self> {
        let opts = options.unwrap_or(RecursiveChunkerOptions {
            tokenizer: None,
            chunk_size: None,
            levels: None,
        });
        let tok = parse_tokenizer(&env, opts.tokenizer)?;
        let chunk_size = opts.chunk_size.unwrap_or(2048) as usize;
        let mut chunker = RecursiveChunker::new(tok).chunk_size(chunk_size);
        if let Some(levels) = opts.levels {
            let mut rust_levels = Vec::with_capacity(levels.len());
            for lvl in levels {
                let inc = parse_include(lvl.include)?;
                rust_levels.push(Level::new(lvl.delimiters).include(inc));
            }
            chunker = chunker.levels(rust_levels);
        }
        Ok(Self {
            inner: Mutex::new(chunker),
        })
    }

    #[napi]
    pub fn chunk(&self, text: String) -> Result<Vec<JsChunk>> {
        let mut inner = self.inner.lock().unwrap();
        let chunks = inner.chunk(&text).map_err(to_napi_err)?;
        Ok(convert_chunks(&text, chunks))
    }

    #[napi]
    pub fn chunk_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<JsChunk>>> {
        let mut inner = self.inner.lock().unwrap();
        texts
            .iter()
            .map(|t| {
                let chunks = inner.chunk(t).map_err(to_napi_err)?;
                Ok(convert_chunks(t, chunks))
            })
            .collect()
    }
}

#[napi(object)]
pub struct CodeChunkerOptions {
    pub tokenizer: Option<Unknown>,
    pub chunk_size: Option<u32>,
    pub chunk_overlap: Option<f64>,
    pub language: Option<String>,
    pub spec: Option<JsLanguageSpec>,
}

/// Structure-aware code chunker supporting 12 built-in languages + custom `LanguageSpec`.
#[napi(js_name = "CodeChunker")]
pub struct JsCodeChunker {
    inner: Mutex<CodeChunker>,
}

#[napi]
impl JsCodeChunker {
    #[napi(constructor)]
    pub fn new(env: Env, options: Option<CodeChunkerOptions>) -> Result<Self> {
        let opts = options.unwrap_or(CodeChunkerOptions {
            tokenizer: None,
            chunk_size: None,
            chunk_overlap: None,
            language: None,
            spec: None,
        });
        let tok = parse_tokenizer(&env, opts.tokenizer)?;
        let overlap = parse_overlap(opts.chunk_overlap)?;
        let chunk_size = opts.chunk_size.unwrap_or(2048) as usize;
        let mut chunker = CodeChunker::new(tok)
            .chunk_size(chunk_size)
            .chunk_overlap(overlap);
        if let Some(custom) = opts.spec {
            chunker = chunker.spec(build_language_spec(custom)?);
        } else {
            chunker = chunker.language(parse_language(opts.language)?);
        }
        Ok(Self {
            inner: Mutex::new(chunker),
        })
    }

    #[napi]
    pub fn chunk(&self, text: String) -> Result<Vec<JsChunk>> {
        let mut inner = self.inner.lock().unwrap();
        let chunks = inner.chunk(&text).map_err(to_napi_err)?;
        Ok(convert_chunks(&text, chunks))
    }

    #[napi]
    pub fn chunk_with_context(&self, text: String) -> Result<Vec<JsCodeChunk>> {
        let mut inner = self.inner.lock().unwrap();
        let chunks = inner.chunk_with_context(&text).map_err(to_napi_err)?;
        let mut conv = ByteToUtf16::new(&text);
        Ok(chunks
            .into_iter()
            .map(|cc| {
                let start_index = conv.at(cc.chunk.start);
                let end_index = conv.at(cc.chunk.end);
                JsCodeChunk {
                    text: cc.chunk.text.to_owned(),
                    start_index,
                    end_index,
                    token_count: cc.chunk.token_count as u32,
                    context: cc.context.into_iter().map(str::to_owned).collect(),
                    start_line: cc.start_line as u32,
                    end_line: cc.end_line as u32,
                }
            })
            .collect())
    }

    #[napi]
    pub fn chunk_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<JsChunk>>> {
        let mut inner = self.inner.lock().unwrap();
        texts
            .iter()
            .map(|t| {
                let chunks = inner.chunk(t).map_err(to_napi_err)?;
                Ok(convert_chunks(t, chunks))
            })
            .collect()
    }
}

/// Options for `new Visualizer(options?)`.
#[napi(object)]
pub struct VisualizerOptions {
    /// Built-in theme name (`"pastel"`, `"tiktokenizer"`, `"ocean_breeze"`,
    /// `"pastel_dark"`, `"tiktokenizer_dark"`, `"midnight"`).
    pub theme: Option<String>,
    /// Custom list of hex colors (overrides `theme`).
    pub colors: Option<Vec<String>>,
    /// Use dark background/light text when using custom `colors`.
    pub dark: Option<bool>,
}

fn utf16_to_byte_offsets(text: &str) -> Vec<usize> {
    let mut map = Vec::new();
    for (b, ch) in text.char_indices() {
        for _ in 0..ch.len_utf16() {
            map.push(b);
        }
    }
    map.push(text.len());
    map
}

fn reconstruct_js_text(chunks: &[JsChunk]) -> String {
    let mut sorted: Vec<&JsChunk> = chunks.iter().collect();
    sorted.sort_by_key(|c| c.start_index);
    let mut out = String::new();
    let mut last_end = 0usize;
    for c in sorted {
        let s = c.start_index as usize;
        let e = c.end_index as usize;
        if s >= last_end {
            out.push_str(&c.text);
            last_end = e;
        } else if e > last_end {
            let skip = last_end - s;
            let map = utf16_to_byte_offsets(&c.text);
            let byte_skip = map[skip.min(map.len() - 1)];
            out.push_str(&c.text[byte_skip..]);
            last_end = e;
        }
    }
    out
}

fn build_core_chunks<'a>(text: &'a str, chunks: &[JsChunk]) -> Vec<Chunk<'a>> {
    let map = utf16_to_byte_offsets(text);
    let max_u16 = map.len() - 1;
    chunks
        .iter()
        .map(|c| {
            let s = map[(c.start_index as usize).min(max_u16)];
            let e = map[(c.end_index as usize).min(max_u16)].max(s);
            Chunk {
                text: &text[s..e],
                start: s,
                end: e,
                token_count: c.token_count as usize,
            }
        })
        .collect()
}

/// Zero-dependency chunk visualizer for terminal (24-bit ANSI) and standalone HTML.
#[napi(js_name = "Visualizer")]
pub struct JsVisualizer {
    inner: Visualizer,
}

#[napi]
impl JsVisualizer {
    #[napi(constructor)]
    pub fn new(options: Option<VisualizerOptions>) -> Result<Self> {
        let inner = match options {
            None => Visualizer::new(),
            Some(opts) => {
                if let Some(colors) = opts.colors {
                    Visualizer::from_colors(&colors, opts.dark.unwrap_or(false))
                        .map_err(to_napi_err)?
                } else if let Some(theme) = opts.theme {
                    Visualizer::from_theme(&theme).map_err(to_napi_err)?
                } else {
                    Visualizer::new()
                }
            }
        };
        Ok(Self { inner })
    }

    #[napi]
    pub fn render_ansi(&self, chunks: Vec<JsChunk>, full_text: Option<String>) -> String {
        let reconstructed;
        let text = match full_text.as_deref() {
            Some(t) => t,
            None => {
                reconstructed = reconstruct_js_text(&chunks);
                &reconstructed
            }
        };
        let core = build_core_chunks(text, &chunks);
        self.inner.render_ansi(&core, Some(text))
    }

    #[napi]
    pub fn render_html(
        &self,
        chunks: Vec<JsChunk>,
        full_text: Option<String>,
        title: Option<String>,
    ) -> String {
        let reconstructed;
        let text = match full_text.as_deref() {
            Some(t) => t,
            None => {
                reconstructed = reconstruct_js_text(&chunks);
                &reconstructed
            }
        };
        let core = build_core_chunks(text, &chunks);
        self.inner.render_html(
            &core,
            Some(text),
            title.as_deref().unwrap_or("Chunk Visualization"),
        )
    }

    #[napi]
    pub fn print(&self, chunks: Vec<JsChunk>, full_text: Option<String>) {
        let ansi = self.render_ansi(chunks, full_text);
        if ansi.is_empty() {
            println!("No chunks to visualize.");
        } else {
            println!("{ansi}");
        }
    }

    #[napi]
    pub fn save(
        &self,
        filename: String,
        chunks: Vec<JsChunk>,
        full_text: Option<String>,
        title: Option<String>,
    ) -> Result<()> {
        let reconstructed;
        let text = match full_text.as_deref() {
            Some(t) => t,
            None => {
                reconstructed = reconstruct_js_text(&chunks);
                &reconstructed
            }
        };
        let core = build_core_chunks(text, &chunks);
        self.inner
            .save_html(
                filename,
                &core,
                Some(text),
                title.as_deref().unwrap_or("Chunk Visualization"),
            )
            .map_err(|e| napi::Error::new(Status::GenericFailure, e.to_string()))
    }
}

/// Crate version string.
#[napi]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
