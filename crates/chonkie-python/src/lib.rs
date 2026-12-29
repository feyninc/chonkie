//! Python bindings for `chonkie`.
//!
//! Wraps the four Rust chunkers (`TokenChunker`, `SentenceChunker`,
//! `RecursiveChunker`, `CodeChunker`) with zero reimplemented chunking logic.
//! Chunking releases the GIL via `py.detach`, and converts Rust UTF-8 byte
//! offsets to Python Unicode codepoint indices so `text[c.start_index:c.end_index] == c.text`.

use std::path::PathBuf;
use std::sync::Mutex;

use chonkie_core::{
    Chunk, CodeChunker, Error, Include, Language, LanguageSpec, Level, Overlap, RecursiveChunker,
    SentenceChunker, TokenChunker, Tokenizer, Visualizer,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

create_exception!(chonkie, ChonkieError, pyo3::exceptions::PyException);

fn to_py_err(err: Error) -> PyErr {
    match err {
        Error::Config(msg) => PyValueError::new_err(msg),
        other => ChonkieError::new_err(other.to_string()),
    }
}

/// Converts Rust UTF-8 byte offsets into Python Unicode codepoint indices.
/// ASCII strings are O(1) identity; non-ASCII strings walk a single cursor.
struct ByteToChar<'a> {
    text: &'a str,
    ascii: bool,
    byte_pos: usize,
    char_pos: usize,
}

impl<'a> ByteToChar<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            ascii: text.is_ascii(),
            byte_pos: 0,
            char_pos: 0,
        }
    }

    fn at(&mut self, byte_idx: usize) -> usize {
        if self.ascii {
            return byte_idx;
        }
        if byte_idx >= self.byte_pos {
            self.char_pos += self.text[self.byte_pos..byte_idx].chars().count();
        } else {
            self.char_pos -= self.text[byte_idx..self.byte_pos].chars().count();
        }
        self.byte_pos = byte_idx;
        self.char_pos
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
    fn build(&self) -> Result<Tokenizer, Error> {
        match self {
            Self::Characters => Ok(Tokenizer::characters()),
            Self::Pretrained(repo) => Ok(Tokenizer::pretrained(repo.clone())),
            Self::Open(path) => Tokenizer::open(path),
            Self::Json(text) => Tokenizer::json(text),
        }
    }
}

fn parse_tokenizer(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Tokenizer> {
    let Some(obj) = obj else {
        return Ok(Tokenizer::default());
    };
    if obj.is_none() {
        return Ok(Tokenizer::default());
    }
    if let Ok(tok) = obj.extract::<PyRef<'_, PyTokenizer>>() {
        return tok.spec.build().map_err(to_py_err);
    }
    if let Ok(s) = obj.extract::<String>() {
        if s == "character" || s == "characters" {
            return Ok(Tokenizer::characters());
        }
        let path = PathBuf::from(&s);
        if path.is_file() {
            return Tokenizer::open(&path).map_err(to_py_err);
        }
        return Ok(Tokenizer::pretrained(s));
    }
    Err(PyTypeError::new_err(
        "tokenizer must be a Tokenizer, str, or None",
    ))
}

fn parse_overlap(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Overlap> {
    let Some(obj) = obj else {
        return Ok(Overlap::Tokens(0));
    };
    if obj.is_none() {
        return Ok(Overlap::Tokens(0));
    }
    if let Ok(n) = obj.extract::<isize>() {
        if n < 0 {
            return Err(PyValueError::new_err("chunk_overlap must be non-negative"));
        }
        return Ok(Overlap::Tokens(n as usize));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(Overlap::Fraction(f));
    }
    Err(PyTypeError::new_err(
        "chunk_overlap must be an int (tokens) or float (fraction in [0, 1))",
    ))
}

fn parse_include(s: &str) -> PyResult<Include> {
    match s {
        "prev" => Ok(Include::Prev),
        "next" => Ok(Include::Next),
        _ => Err(PyValueError::new_err(
            "include_delim must be 'prev' or 'next'",
        )),
    }
}

fn parse_language(name: &str) -> PyResult<Language> {
    Language::from_name(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown language '{name}'; expected one of auto, python, typescript, javascript, rust, go, java, c, cpp, csharp, html, css, markdown"
        ))
    })
}

/// Owned representation of a chunk before constructing Python objects.
struct OwnedChunk {
    text: String,
    start_index: usize,
    end_index: usize,
    token_count: usize,
}

struct OwnedCodeChunk {
    chunk: OwnedChunk,
    context: Vec<String>,
    start_line: usize,
    end_line: usize,
}

fn convert_chunks(text: &str, chunks: Vec<chonkie_core::Chunk<'_>>) -> Vec<OwnedChunk> {
    let mut conv = ByteToChar::new(text);
    chunks
        .into_iter()
        .map(|c| {
            let start_index = conv.at(c.start);
            let end_index = conv.at(c.end);
            OwnedChunk {
                text: c.text.to_owned(),
                start_index,
                end_index,
                token_count: c.token_count,
            }
        })
        .collect()
}

fn into_py_chunks(owned: Vec<OwnedChunk>) -> Vec<PyChunk> {
    owned
        .into_iter()
        .map(|c| PyChunk {
            text: c.text,
            start_index: c.start_index,
            end_index: c.end_index,
            token_count: c.token_count,
        })
        .collect()
}

/// A single chunk of text with exact character offsets and token count.
#[pyclass(name = "Chunk", frozen, skip_from_py_object)]
#[derive(Clone, Debug, PartialEq, Eq)]
struct PyChunk {
    #[pyo3(get)]
    text: String,
    #[pyo3(get)]
    start_index: usize,
    #[pyo3(get)]
    end_index: usize,
    #[pyo3(get)]
    token_count: usize,
}

#[pymethods]
impl PyChunk {
    /// Alias for `start_index`.
    #[getter]
    fn start(&self) -> usize {
        self.start_index
    }

    /// Alias for `end_index`.
    #[getter]
    fn end(&self) -> usize {
        self.end_index
    }

    fn __len__(&self) -> usize {
        self.end_index - self.start_index
    }

    fn __str__(&self) -> &str {
        &self.text
    }

    fn __repr__(&self) -> String {
        format!(
            "Chunk(text={:?}, start_index={}, end_index={}, token_count={})",
            self.text, self.start_index, self.end_index, self.token_count
        )
    }

    fn __eq__(&self, other: &Self) -> bool {
        self == other
    }
}

/// A code chunk with enclosing scope headers (e.g. `class Foo:`, `impl Bar {`).
#[pyclass(name = "CodeChunk", frozen, skip_from_py_object)]
#[derive(Clone, Debug, PartialEq, Eq)]
struct PyCodeChunk {
    #[pyo3(get)]
    chunk: PyChunk,
    #[pyo3(get)]
    context: Vec<String>,
    #[pyo3(get)]
    start_line: usize,
    #[pyo3(get)]
    end_line: usize,
}

#[pymethods]
impl PyCodeChunk {
    #[getter]
    fn text(&self) -> &str {
        &self.chunk.text
    }

    #[getter]
    fn start_index(&self) -> usize {
        self.chunk.start_index
    }

    #[getter]
    fn end_index(&self) -> usize {
        self.chunk.end_index
    }

    #[getter]
    fn token_count(&self) -> usize {
        self.chunk.token_count
    }

    fn __len__(&self) -> usize {
        self.chunk.__len__()
    }

    fn __str__(&self) -> &str {
        &self.chunk.text
    }

    fn __repr__(&self) -> String {
        format!(
            "CodeChunk(text={:?}, start_index={}, end_index={}, token_count={}, context={:?})",
            self.chunk.text,
            self.chunk.start_index,
            self.chunk.end_index,
            self.chunk.token_count,
            self.context
        )
    }

    fn __eq__(&self, other: &Self) -> bool {
        self == other
    }
}

/// Tokenizer used by chunkers to count tokens.
#[pyclass(name = "Tokenizer")]
struct PyTokenizer {
    spec: TokenizerSpec,
    inner: Mutex<Tokenizer>,
}

#[pymethods]
impl PyTokenizer {
    /// Count Unicode characters as tokens (zero downloads, zero deps).
    #[staticmethod]
    fn characters() -> Self {
        Self {
            spec: TokenizerSpec::Characters,
            inner: Mutex::new(Tokenizer::characters()),
        }
    }

    /// Download and cache a tokenizer from Hugging Face Hub (default: `tokiers/gpt2`).
    #[staticmethod]
    #[pyo3(signature = (repo = "tokiers/gpt2"))]
    fn pretrained(repo: &str) -> Self {
        let repo = repo.to_owned();
        Self {
            spec: TokenizerSpec::Pretrained(repo.clone()),
            inner: Mutex::new(Tokenizer::pretrained(repo)),
        }
    }

    /// Load a local `.tokie` or `tokenizer.json` file.
    #[staticmethod]
    fn open(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path_buf = PathBuf::from(path);
        let tok = py
            .detach(|| Tokenizer::open(&path_buf))
            .map_err(to_py_err)?;
        Ok(Self {
            spec: TokenizerSpec::Open(path_buf),
            inner: Mutex::new(tok),
        })
    }

    /// Parse a Hugging Face `tokenizer.json` from a string.
    #[staticmethod]
    fn json(py: Python<'_>, text: &str) -> PyResult<Self> {
        let text = text.to_owned();
        let tok = py.detach(|| Tokenizer::json(&text)).map_err(to_py_err)?;
        Ok(Self {
            spec: TokenizerSpec::Json(text),
            inner: Mutex::new(tok),
        })
    }

    /// Exact token count of `text`.
    fn count(&self, py: Python<'_>, text: &str) -> PyResult<usize> {
        let text = text.to_owned();
        py.detach(|| {
            let mut tok = self.inner.lock().unwrap();
            tok.count(&text)
        })
        .map_err(to_py_err)
    }

    /// Exact token counts for a batch of strings.
    fn count_batch(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<usize>> {
        py.detach(|| {
            let mut tok = self.inner.lock().unwrap();
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            tok.count_batch(&refs)
        })
        .map_err(to_py_err)
    }
}

/// One delimiter level for `RecursiveChunker`.
#[pyclass(name = "RecursiveLevel", frozen, from_py_object)]
#[derive(Clone)]
struct PyRecursiveLevel {
    delimiters: Vec<String>,
    include: Include,
}

#[pymethods]
impl PyRecursiveLevel {
    #[new]
    #[pyo3(signature = (delimiters, include = "prev"))]
    fn new(delimiters: Vec<String>, include: &str) -> PyResult<Self> {
        let include = parse_include(include)?;
        Ok(Self {
            delimiters,
            include,
        })
    }

    fn __repr__(&self) -> String {
        let inc = match self.include {
            Include::Prev => "prev",
            Include::Next => "next",
        };
        format!(
            "RecursiveLevel(delimiters={:?}, include={:?})",
            self.delimiters, inc
        )
    }
}

/// Custom language specification for `CodeChunker`.
#[pyclass(name = "LanguageSpec", frozen, from_py_object)]
#[derive(Clone)]
struct PyLanguageSpec {
    inner: LanguageSpec,
}

#[pymethods]
impl PyLanguageSpec {
    /// Brace-delimited language specification (e.g. Zig, Swift, Kotlin, Scala).
    #[staticmethod]
    #[pyo3(signature = (
        name,
        line_comments = None,
        block_comment = None,
        string_quotes = None,
        triple_quotes = false,
        raw_strings = false,
        attach_prefixes = None,
        import_prefixes = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn brace(
        name: String,
        line_comments: Option<Vec<String>>,
        block_comment: Option<(String, String, bool)>,
        string_quotes: Option<String>,
        triple_quotes: bool,
        raw_strings: bool,
        attach_prefixes: Option<Vec<String>>,
        import_prefixes: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let mut spec = LanguageSpec::brace(name);
        spec = apply_spec_options(
            spec,
            line_comments,
            block_comment,
            string_quotes,
            triple_quotes,
            raw_strings,
            attach_prefixes,
            import_prefixes,
        )?;
        Ok(Self { inner: spec })
    }

    /// Indentation-delimited language specification (e.g. Nim, CoffeeScript, YAML).
    #[staticmethod]
    #[pyo3(signature = (
        name,
        line_comments = None,
        block_comment = None,
        string_quotes = None,
        triple_quotes = false,
        raw_strings = false,
        attach_prefixes = None,
        import_prefixes = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn indent(
        name: String,
        line_comments: Option<Vec<String>>,
        block_comment: Option<(String, String, bool)>,
        string_quotes: Option<String>,
        triple_quotes: bool,
        raw_strings: bool,
        attach_prefixes: Option<Vec<String>>,
        import_prefixes: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let mut spec = LanguageSpec::indent(name);
        spec = apply_spec_options(
            spec,
            line_comments,
            block_comment,
            string_quotes,
            triple_quotes,
            raw_strings,
            attach_prefixes,
            import_prefixes,
        )?;
        Ok(Self { inner: spec })
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_spec_options(
    mut spec: LanguageSpec,
    line_comments: Option<Vec<String>>,
    block_comment: Option<(String, String, bool)>,
    string_quotes: Option<String>,
    triple_quotes: bool,
    raw_strings: bool,
    attach_prefixes: Option<Vec<String>>,
    import_prefixes: Option<Vec<String>>,
) -> PyResult<LanguageSpec> {
    if let Some(comments) = line_comments {
        spec = spec.line_comments(comments);
    }
    if let Some((open, close, nested)) = block_comment {
        spec = spec.block_comment(open, close, nested);
    }
    if let Some(quotes) = string_quotes {
        if !quotes.is_ascii() {
            return Err(PyValueError::new_err(
                "string_quotes must contain ASCII quote bytes",
            ));
        }
        spec = spec.string_quotes(quotes.into_bytes());
    }
    spec = spec.triple_quotes(triple_quotes).raw_strings(raw_strings);
    if let Some(prefixes) = attach_prefixes {
        spec = spec.attach_prefixes(prefixes);
    }
    if let Some(prefixes) = import_prefixes {
        spec = spec.import_prefixes(prefixes);
    }
    Ok(spec)
}

/// Fixed-size token window chunker with optional token or fractional overlap.
#[pyclass(name = "TokenChunker")]
struct PyTokenChunker {
    inner: Mutex<TokenChunker>,
}

#[pymethods]
impl PyTokenChunker {
    #[new]
    #[pyo3(signature = (tokenizer = None, chunk_size = 2048, chunk_overlap = None))]
    fn new(
        tokenizer: Option<&Bound<'_, PyAny>>,
        chunk_size: usize,
        chunk_overlap: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let tok = parse_tokenizer(tokenizer)?;
        let overlap = parse_overlap(chunk_overlap)?;
        let chunker = TokenChunker::new(tok)
            .chunk_size(chunk_size)
            .chunk_overlap(overlap);
        Ok(Self {
            inner: Mutex::new(chunker),
        })
    }

    /// Chunk a single string.
    fn chunk(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyChunk>> {
        let owned = py
            .detach(|| {
                let mut inner = self.inner.lock().unwrap();
                let chunks = inner.chunk(text)?;
                Ok::<Vec<OwnedChunk>, Error>(convert_chunks(text, chunks))
            })
            .map_err(to_py_err)?;
        Ok(into_py_chunks(owned))
    }

    /// Chunk a list of strings.
    fn chunk_batch(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<PyChunk>>> {
        let owned = py
            .detach(|| {
                let mut inner = self.inner.lock().unwrap();
                texts
                    .iter()
                    .map(|t| {
                        let chunks = inner.chunk(t)?;
                        Ok(convert_chunks(t, chunks))
                    })
                    .collect::<Result<Vec<_>, Error>>()
            })
            .map_err(to_py_err)?;
        Ok(owned.into_iter().map(into_py_chunks).collect())
    }

    /// Call on either a `str` or `list[str]`.
    fn __call__<'py>(&self, py: Python<'py>, text: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(s) = text.extract::<&str>() {
            return Ok(self.chunk(py, s)?.into_pyobject(py)?.unbind().into_any());
        }
        if let Ok(batch) = text.extract::<Vec<String>>() {
            return Ok(self
                .chunk_batch(py, batch)?
                .into_pyobject(py)?
                .unbind()
                .into_any());
        }
        Err(PyTypeError::new_err("expected str or list[str]"))
    }
}

/// Sentence-boundary chunker with smart abbreviation/decimal/CJK detection and overlap.
#[pyclass(name = "SentenceChunker")]
struct PySentenceChunker {
    inner: Mutex<SentenceChunker>,
}

#[pymethods]
impl PySentenceChunker {
    #[new]
    #[pyo3(signature = (
        tokenizer = None,
        chunk_size = 2048,
        chunk_overlap = None,
        delimiters = None,
        include_delim = "prev",
    ))]
    fn new(
        tokenizer: Option<&Bound<'_, PyAny>>,
        chunk_size: usize,
        chunk_overlap: Option<&Bound<'_, PyAny>>,
        delimiters: Option<Vec<String>>,
        include_delim: &str,
    ) -> PyResult<Self> {
        let tok = parse_tokenizer(tokenizer)?;
        let overlap = parse_overlap(chunk_overlap)?;
        let mut chunker = SentenceChunker::new(tok)
            .chunk_size(chunk_size)
            .chunk_overlap(overlap);
        if let Some(delims) = delimiters {
            let inc = parse_include(include_delim)?;
            chunker = chunker.delimiters(delims, inc);
        }
        Ok(Self {
            inner: Mutex::new(chunker),
        })
    }

    /// Chunk a single string.
    fn chunk(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyChunk>> {
        let owned = py
            .detach(|| {
                let mut inner = self.inner.lock().unwrap();
                let chunks = inner.chunk(text)?;
                Ok::<Vec<OwnedChunk>, Error>(convert_chunks(text, chunks))
            })
            .map_err(to_py_err)?;
        Ok(into_py_chunks(owned))
    }

    /// Chunk a list of strings.
    fn chunk_batch(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<PyChunk>>> {
        let owned = py
            .detach(|| {
                let mut inner = self.inner.lock().unwrap();
                texts
                    .iter()
                    .map(|t| {
                        let chunks = inner.chunk(t)?;
                        Ok(convert_chunks(t, chunks))
                    })
                    .collect::<Result<Vec<_>, Error>>()
            })
            .map_err(to_py_err)?;
        Ok(owned.into_iter().map(into_py_chunks).collect())
    }

    /// Call on either a `str` or `list[str]`.
    fn __call__<'py>(&self, py: Python<'py>, text: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(s) = text.extract::<&str>() {
            return Ok(self.chunk(py, s)?.into_pyobject(py)?.unbind().into_any());
        }
        if let Ok(batch) = text.extract::<Vec<String>>() {
            return Ok(self
                .chunk_batch(py, batch)?
                .into_pyobject(py)?
                .unbind()
                .into_any());
        }
        Err(PyTypeError::new_err("expected str or list[str]"))
    }
}

/// Hierarchical delimiter chunker.
#[pyclass(name = "RecursiveChunker")]
struct PyRecursiveChunker {
    inner: Mutex<RecursiveChunker>,
}

#[pymethods]
impl PyRecursiveChunker {
    #[new]
    #[pyo3(signature = (tokenizer = None, chunk_size = 2048, levels = None))]
    fn new(
        tokenizer: Option<&Bound<'_, PyAny>>,
        chunk_size: usize,
        levels: Option<Vec<PyRecursiveLevel>>,
    ) -> PyResult<Self> {
        let tok = parse_tokenizer(tokenizer)?;
        let mut chunker = RecursiveChunker::new(tok).chunk_size(chunk_size);
        if let Some(levels) = levels {
            let rust_levels = levels
                .into_iter()
                .map(|l| Level::new(l.delimiters).include(l.include))
                .collect();
            chunker = chunker.levels(rust_levels);
        }
        Ok(Self {
            inner: Mutex::new(chunker),
        })
    }

    /// Chunk a single string.
    fn chunk(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyChunk>> {
        let owned = py
            .detach(|| {
                let mut inner = self.inner.lock().unwrap();
                let chunks = inner.chunk(text)?;
                Ok::<Vec<OwnedChunk>, Error>(convert_chunks(text, chunks))
            })
            .map_err(to_py_err)?;
        Ok(into_py_chunks(owned))
    }

    /// Chunk a list of strings.
    fn chunk_batch(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<PyChunk>>> {
        let owned = py
            .detach(|| {
                let mut inner = self.inner.lock().unwrap();
                texts
                    .iter()
                    .map(|t| {
                        let chunks = inner.chunk(t)?;
                        Ok(convert_chunks(t, chunks))
                    })
                    .collect::<Result<Vec<_>, Error>>()
            })
            .map_err(to_py_err)?;
        Ok(owned.into_iter().map(into_py_chunks).collect())
    }

    /// Call on either a `str` or `list[str]`.
    fn __call__<'py>(&self, py: Python<'py>, text: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(s) = text.extract::<&str>() {
            return Ok(self.chunk(py, s)?.into_pyobject(py)?.unbind().into_any());
        }
        if let Ok(batch) = text.extract::<Vec<String>>() {
            return Ok(self
                .chunk_batch(py, batch)?
                .into_pyobject(py)?
                .unbind()
                .into_any());
        }
        Err(PyTypeError::new_err("expected str or list[str]"))
    }
}

/// Structure-aware code chunker supporting 12 built-in languages + custom `LanguageSpec`.
#[pyclass(name = "CodeChunker")]
struct PyCodeChunker {
    inner: Mutex<CodeChunker>,
}

#[pymethods]
impl PyCodeChunker {
    #[new]
    #[pyo3(signature = (
        tokenizer = None,
        chunk_size = 2048,
        chunk_overlap = None,
        language = "auto",
        spec = None,
    ))]
    fn new(
        tokenizer: Option<&Bound<'_, PyAny>>,
        chunk_size: usize,
        chunk_overlap: Option<&Bound<'_, PyAny>>,
        language: &str,
        spec: Option<PyLanguageSpec>,
    ) -> PyResult<Self> {
        let tok = parse_tokenizer(tokenizer)?;
        let overlap = parse_overlap(chunk_overlap)?;
        let mut chunker = CodeChunker::new(tok)
            .chunk_size(chunk_size)
            .chunk_overlap(overlap);
        if let Some(custom) = spec {
            chunker = chunker.spec(custom.inner);
        } else {
            chunker = chunker.language(parse_language(language)?);
        }
        Ok(Self {
            inner: Mutex::new(chunker),
        })
    }

    /// Chunk a single source file into `Chunk`s.
    fn chunk(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyChunk>> {
        let owned = py
            .detach(|| {
                let mut inner = self.inner.lock().unwrap();
                let chunks = inner.chunk(text)?;
                Ok::<Vec<OwnedChunk>, Error>(convert_chunks(text, chunks))
            })
            .map_err(to_py_err)?;
        Ok(into_py_chunks(owned))
    }

    /// Chunk a single source file into `CodeChunk`s with enclosing scope headers.
    fn chunk_with_context(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyCodeChunk>> {
        let owned = py
            .detach(|| {
                let mut inner = self.inner.lock().unwrap();
                let chunks = inner.chunk_with_context(text)?;
                let mut conv = ByteToChar::new(text);
                Ok::<Vec<OwnedCodeChunk>, Error>(
                    chunks
                        .into_iter()
                        .map(|cc| {
                            let start_index = conv.at(cc.chunk.start);
                            let end_index = conv.at(cc.chunk.end);
                            OwnedCodeChunk {
                                chunk: OwnedChunk {
                                    text: cc.chunk.text.to_owned(),
                                    start_index,
                                    end_index,
                                    token_count: cc.chunk.token_count,
                                },
                                context: cc.context.into_iter().map(str::to_owned).collect(),
                                start_line: cc.start_line,
                                end_line: cc.end_line,
                            }
                        })
                        .collect(),
                )
            })
            .map_err(to_py_err)?;
        Ok(owned
            .into_iter()
            .map(|cc| PyCodeChunk {
                chunk: PyChunk {
                    text: cc.chunk.text,
                    start_index: cc.chunk.start_index,
                    end_index: cc.chunk.end_index,
                    token_count: cc.chunk.token_count,
                },
                context: cc.context,
                start_line: cc.start_line,
                end_line: cc.end_line,
            })
            .collect())
    }

    /// Chunk a list of source files.
    fn chunk_batch(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<PyChunk>>> {
        let owned = py
            .detach(|| {
                let mut inner = self.inner.lock().unwrap();
                texts
                    .iter()
                    .map(|t| {
                        let chunks = inner.chunk(t)?;
                        Ok(convert_chunks(t, chunks))
                    })
                    .collect::<Result<Vec<_>, Error>>()
            })
            .map_err(to_py_err)?;
        Ok(owned.into_iter().map(into_py_chunks).collect())
    }

    /// Call on either a `str` or `list[str]`.
    fn __call__<'py>(&self, py: Python<'py>, text: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(s) = text.extract::<&str>() {
            return Ok(self.chunk(py, s)?.into_pyobject(py)?.unbind().into_any());
        }
        if let Ok(batch) = text.extract::<Vec<String>>() {
            return Ok(self
                .chunk_batch(py, batch)?
                .into_pyobject(py)?
                .unbind()
                .into_any());
        }
        Err(PyTypeError::new_err("expected str or list[str]"))
    }
}

/// Zero-dependency chunk visualizer for terminal (24-bit ANSI) and standalone HTML.
#[pyclass(name = "Visualizer")]
struct PyVisualizer {
    inner: Visualizer,
}

fn char_to_byte_offsets(text: &str) -> Vec<usize> {
    let mut map: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
    map.push(text.len());
    map
}

fn extract_viz_chunks(chunks: &Bound<'_, PyAny>) -> PyResult<Vec<OwnedChunk>> {
    let mut out = Vec::new();
    for item in chunks.try_iter()? {
        let item = item?;
        if let Ok(c) = item.extract::<PyRef<'_, PyChunk>>() {
            out.push(OwnedChunk {
                text: c.text.clone(),
                start_index: c.start_index,
                end_index: c.end_index,
                token_count: c.token_count,
            });
        } else if let Ok(cc) = item.extract::<PyRef<'_, PyCodeChunk>>() {
            out.push(OwnedChunk {
                text: cc.chunk.text.clone(),
                start_index: cc.chunk.start_index,
                end_index: cc.chunk.end_index,
                token_count: cc.chunk.token_count,
            });
        } else {
            return Err(PyTypeError::new_err(
                "chunks must be a sequence of Chunk or CodeChunk objects",
            ));
        }
    }
    Ok(out)
}

fn reconstruct_py_text(chunks: &[OwnedChunk]) -> String {
    let mut sorted: Vec<&OwnedChunk> = chunks.iter().collect();
    sorted.sort_by_key(|c| c.start_index);
    let mut out = String::new();
    let mut last_end = 0usize;
    for c in sorted {
        if c.start_index >= last_end {
            out.push_str(&c.text);
            last_end = c.end_index;
        } else if c.end_index > last_end {
            let skip = last_end - c.start_index;
            let suffix: String = c.text.chars().skip(skip).collect();
            out.push_str(&suffix);
            last_end = c.end_index;
        }
    }
    out
}

fn build_core_chunks<'a>(text: &'a str, owned: &[OwnedChunk]) -> Vec<Chunk<'a>> {
    let map = char_to_byte_offsets(text);
    let max_char = map.len() - 1;
    owned
        .iter()
        .map(|c| {
            let s = map[c.start_index.min(max_char)];
            let e = map[c.end_index.min(max_char)].max(s);
            Chunk {
                text: &text[s..e],
                start: s,
                end: e,
                token_count: c.token_count,
            }
        })
        .collect()
}

#[pymethods]
impl PyVisualizer {
    #[new]
    #[pyo3(signature = (theme = None, dark = false))]
    fn new(theme: Option<&Bound<'_, PyAny>>, dark: bool) -> PyResult<Self> {
        let inner = match theme {
            None => Visualizer::new(),
            Some(v) => {
                if let Ok(name) = v.extract::<&str>() {
                    Visualizer::from_theme(name).map_err(to_py_err)?
                } else if let Ok(colors) = v.extract::<Vec<String>>() {
                    Visualizer::from_colors(&colors, dark).map_err(to_py_err)?
                } else {
                    return Err(PyTypeError::new_err(
                        "theme must be a theme name str or a list[str] of hex colors",
                    ));
                }
            }
        };
        Ok(Self { inner })
    }

    /// Return chunks rendered with 24-bit ANSI background colors.
    #[pyo3(signature = (chunks, full_text = None))]
    fn render_ansi(&self, chunks: &Bound<'_, PyAny>, full_text: Option<&str>) -> PyResult<String> {
        let owned = extract_viz_chunks(chunks)?;
        let reconstructed;
        let text = match full_text {
            Some(t) => t,
            None => {
                reconstructed = reconstruct_py_text(&owned);
                &reconstructed
            }
        };
        let core = build_core_chunks(text, &owned);
        Ok(self.inner.render_ansi(&core, Some(text)))
    }

    /// Return chunks rendered as a standalone HTML document.
    #[pyo3(signature = (chunks, full_text = None, title = "Chunk Visualization"))]
    fn render_html(
        &self,
        chunks: &Bound<'_, PyAny>,
        full_text: Option<&str>,
        title: &str,
    ) -> PyResult<String> {
        let owned = extract_viz_chunks(chunks)?;
        let reconstructed;
        let text = match full_text {
            Some(t) => t,
            None => {
                reconstructed = reconstruct_py_text(&owned);
                &reconstructed
            }
        };
        let core = build_core_chunks(text, &owned);
        Ok(self.inner.render_html(&core, Some(text), title))
    }

    /// Print colored chunks directly to stdout.
    #[pyo3(signature = (chunks, full_text = None))]
    fn print(&self, chunks: &Bound<'_, PyAny>, full_text: Option<&str>) -> PyResult<()> {
        let ansi = self.render_ansi(chunks, full_text)?;
        if ansi.is_empty() {
            println!("No chunks to visualize.");
        } else {
            println!("{ansi}");
        }
        Ok(())
    }

    /// Save the standalone HTML visualization to `filename` (appending `.html` if missing).
    #[pyo3(signature = (filename, chunks, full_text = None, title = "Chunk Visualization"))]
    fn save(
        &self,
        filename: &str,
        chunks: &Bound<'_, PyAny>,
        full_text: Option<&str>,
        title: &str,
    ) -> PyResult<()> {
        let owned = extract_viz_chunks(chunks)?;
        let reconstructed;
        let text = match full_text {
            Some(t) => t,
            None => {
                reconstructed = reconstruct_py_text(&owned);
                &reconstructed
            }
        };
        let core = build_core_chunks(text, &owned);
        self.inner
            .save_html(filename, &core, Some(text), title)
            .map_err(|e| ChonkieError::new_err(e.to_string()))
    }

    #[pyo3(signature = (chunks, full_text = None))]
    fn __call__(&self, chunks: &Bound<'_, PyAny>, full_text: Option<&str>) -> PyResult<()> {
        self.print(chunks, full_text)
    }
}

#[pymodule]
fn chonkie(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("ChonkieError", py.get_type::<ChonkieError>())?;
    m.add_class::<PyChunk>()?;
    m.add_class::<PyCodeChunk>()?;
    m.add_class::<PyTokenizer>()?;
    m.add_class::<PyRecursiveLevel>()?;
    m.add_class::<PyLanguageSpec>()?;
    m.add_class::<PyTokenChunker>()?;
    m.add_class::<PySentenceChunker>()?;
    m.add_class::<PyRecursiveChunker>()?;
    m.add_class::<PyCodeChunker>()?;
    m.add_class::<PyVisualizer>()?;
    Ok(())
}
