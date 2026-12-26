//! Zero-dependency, per-language structural code chunker.
//!
//! Understands strings, raw strings, template literals, and comments so it never
//! splits mid-literal. Keeps leading comments, doc comments, decorators, and
//! attributes attached to the declaration below them, groups consecutive
//! imports, keeps functions/methods intact when they fit `chunk_size`, and
//! recurses into oversized containers (`class`, `impl`, `trait`, `mod`,
//! `namespace`, headings, HTML blocks) before falling back to lines, words, and
//! characters.

use std::borrow::Cow;

use crate::Result;
use crate::token::Overlap;
use crate::tokenizer::Tokenizer;
use crate::types::Chunk;

/// Built-in programming and markup languages supported by [`CodeChunker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    /// Detect the language heuristically from the input source.
    Auto,
    Python,
    TypeScript,
    JavaScript,
    Rust,
    Go,
    Java,
    C,
    Cpp,
    CSharp,
    Html,
    Css,
    Markdown,
}

/// Structural scoping family for a [`LanguageSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScopeStyle {
    /// Brace-delimited blocks (`{ ... }`), e.g. Rust, TS, JS, Go, Java, C/C++/C#, CSS.
    Brace,
    /// Indentation-delimited blocks, e.g. Python.
    Indent,
    /// Markdown ATX headings (`#`, `##`, ...) with fenced-code protection.
    Markdown,
    /// HTML/XML block tags with comment and `<script>`/`<style>` protection.
    Tag,
}

/// Declarative per-language syntax specification for [`CodeChunker`].
///
/// Use [`Language::spec`] for built-in languages, or construct a custom
/// `LanguageSpec` via [`LanguageSpec::brace`] / [`LanguageSpec::indent`] to
/// support any additional language without compiling a parser grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageSpec {
    pub name: Cow<'static, str>,
    pub style: ScopeStyle,
    pub line_comments: Cow<'static, [Cow<'static, str>]>,
    pub block_comment: Option<(Cow<'static, str>, Cow<'static, str>)>,
    pub nested_block_comments: bool,
    pub string_quotes: Cow<'static, [u8]>,
    pub triple_quotes: bool,
    pub raw_strings: bool,
    pub rust_lifetimes: bool,
    pub attach_prefixes: Cow<'static, [Cow<'static, str>]>,
    pub import_prefixes: Cow<'static, [Cow<'static, str>]>,
}

/// A code chunk paired with its zero-copy enclosing scope headers
/// (e.g. `["class AuthService:"]` or `["impl Parser {"]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeChunk<'a> {
    pub chunk: Chunk<'a>,
    pub context: Vec<&'a str>,
}

impl LanguageSpec {
    /// Start a custom brace-scoped language spec with C-like defaults
    /// (`//`, `/* */`, `"`, `'`).
    pub fn brace(name: impl Into<Cow<'static, str>>) -> Self {
        Self {
            name: name.into(),
            style: ScopeStyle::Brace,
            line_comments: Cow::Borrowed(&[Cow::Borrowed("//")]),
            block_comment: Some((Cow::Borrowed("/*"), Cow::Borrowed("*/"))),
            nested_block_comments: false,
            string_quotes: Cow::Borrowed(b"\"'"),
            triple_quotes: false,
            raw_strings: false,
            rust_lifetimes: false,
            attach_prefixes: Cow::Borrowed(&[]),
            import_prefixes: Cow::Borrowed(&[]),
        }
    }

    /// Start a custom indentation-scoped language spec with Python-like
    /// defaults (`#`, `"`, `'`, triple quotes).
    pub fn indent(name: impl Into<Cow<'static, str>>) -> Self {
        Self {
            name: name.into(),
            style: ScopeStyle::Indent,
            line_comments: Cow::Borrowed(&[Cow::Borrowed("#")]),
            block_comment: None,
            nested_block_comments: false,
            string_quotes: Cow::Borrowed(b"\"'"),
            triple_quotes: true,
            raw_strings: false,
            rust_lifetimes: false,
            attach_prefixes: Cow::Borrowed(&[Cow::Borrowed("@")]),
            import_prefixes: Cow::Borrowed(&[]),
        }
    }

    /// Set line-comment prefixes (e.g. `["//"]`, `["#"]`, `["--"]`).
    pub fn line_comments<S: Into<Cow<'static, str>>>(
        mut self,
        prefixes: impl IntoIterator<Item = S>,
    ) -> Self {
        self.line_comments = Cow::Owned(prefixes.into_iter().map(Into::into).collect());
        self
    }

    /// Set block-comment open/close delimiters and whether they nest.
    pub fn block_comment(
        mut self,
        open: impl Into<Cow<'static, str>>,
        close: impl Into<Cow<'static, str>>,
        nested: bool,
    ) -> Self {
        self.block_comment = Some((open.into(), close.into()));
        self.nested_block_comments = nested;
        self
    }

    /// Disable block comments for this language.
    pub fn no_block_comment(mut self) -> Self {
        self.block_comment = None;
        self.nested_block_comments = false;
        self
    }

    /// Set ASCII quote bytes that delimit strings (e.g. `b"\"'`"`).
    pub fn string_quotes(mut self, quotes: impl Into<Cow<'static, [u8]>>) -> Self {
        self.string_quotes = quotes.into();
        self
    }

    /// Enable or disable triple-quoted multi-line strings (`"""`, `'''`).
    pub fn triple_quotes(mut self, enabled: bool) -> Self {
        self.triple_quotes = enabled;
        self
    }

    /// Enable or disable Rust-style raw strings (`r#"..."#`).
    pub fn raw_strings(mut self, enabled: bool) -> Self {
        self.raw_strings = enabled;
        self
    }

    /// Set trimmed-line prefixes that attach to the following declaration
    /// (e.g. `["@"]` for decorators, `["#["]` for Rust attributes).
    pub fn attach_prefixes<S: Into<Cow<'static, str>>>(
        mut self,
        prefixes: impl IntoIterator<Item = S>,
    ) -> Self {
        self.attach_prefixes = Cow::Owned(prefixes.into_iter().map(Into::into).collect());
        self
    }

    /// Set trimmed-line prefixes for import statements that group together
    /// (e.g. `["import ", "from "]`, `["use "]`, `["#include"]`).
    pub fn import_prefixes<S: Into<Cow<'static, str>>>(
        mut self,
        prefixes: impl IntoIterator<Item = S>,
    ) -> Self {
        self.import_prefixes = Cow::Owned(prefixes.into_iter().map(Into::into).collect());
        self
    }
}

impl Language {
    /// Parse a language name or common file extension (case-insensitive).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "python" | "py" => Some(Self::Python),
            "typescript" | "ts" | "tsx" => Some(Self::TypeScript),
            "javascript" | "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "rust" | "rs" => Some(Self::Rust),
            "go" | "golang" => Some(Self::Go),
            "java" => Some(Self::Java),
            "c" | "h" => Some(Self::C),
            "cpp" | "c++" | "cc" | "cxx" | "hpp" | "hh" => Some(Self::Cpp),
            "csharp" | "c#" | "cs" => Some(Self::CSharp),
            "html" | "htm" => Some(Self::Html),
            "css" => Some(Self::Css),
            "markdown" | "md" => Some(Self::Markdown),
            _ => None,
        }
    }

    /// Return the built-in [`LanguageSpec`] for this language.
    ///
    /// For [`Language::Auto`], call [`Language::detect`] on the source first;
    /// calling `Auto.spec()` returns a generic brace-scoped spec.
    pub fn spec(self) -> LanguageSpec {
        match self {
            Self::Python => LanguageSpec::indent("python")
                .line_comments(["#"])
                .attach_prefixes(["@"])
                .import_prefixes(["import ", "from "]),
            Self::TypeScript => LanguageSpec::brace("typescript")
                .string_quotes(b"\"'`".as_slice())
                .attach_prefixes(["@"])
                .import_prefixes(["import ", "export type ", "import type "]),
            Self::JavaScript => LanguageSpec::brace("javascript")
                .string_quotes(b"\"'`".as_slice())
                .attach_prefixes(["@"])
                .import_prefixes(["import ", "const "]),
            Self::Rust => {
                let mut spec = LanguageSpec::brace("rust")
                    .block_comment("/*", "*/", true)
                    .raw_strings(true)
                    .attach_prefixes(["#[", "#!["])
                    .import_prefixes(["use ", "pub use ", "extern crate "]);
                spec.rust_lifetimes = true;
                spec
            }
            Self::Go => LanguageSpec::brace("go")
                .string_quotes(b"\"'`".as_slice())
                .import_prefixes(["import ", "package "]),
            Self::Java => LanguageSpec::brace("java")
                .attach_prefixes(["@"])
                .import_prefixes(["import ", "package "]),
            Self::C => LanguageSpec::brace("c").import_prefixes(["#include"]),
            Self::Cpp => LanguageSpec::brace("cpp")
                .attach_prefixes(["[["])
                .import_prefixes(["#include", "using "]),
            Self::CSharp => LanguageSpec::brace("csharp")
                .attach_prefixes(["["])
                .import_prefixes(["using "]),
            Self::Html => LanguageSpec {
                name: Cow::Borrowed("html"),
                style: ScopeStyle::Tag,
                line_comments: Cow::Borrowed(&[]),
                block_comment: Some((Cow::Borrowed("<!--"), Cow::Borrowed("-->"))),
                nested_block_comments: false,
                string_quotes: Cow::Borrowed(b"\"'"),
                triple_quotes: false,
                raw_strings: false,
                rust_lifetimes: false,
                attach_prefixes: Cow::Borrowed(&[]),
                import_prefixes: Cow::Borrowed(&[]),
            },
            Self::Css => LanguageSpec::brace("css")
                .line_comments([] as [&str; 0])
                .import_prefixes(["@import "]),
            Self::Markdown => LanguageSpec {
                name: Cow::Borrowed("markdown"),
                style: ScopeStyle::Markdown,
                line_comments: Cow::Borrowed(&[]),
                block_comment: None,
                nested_block_comments: false,
                string_quotes: Cow::Borrowed(b""),
                triple_quotes: false,
                raw_strings: false,
                rust_lifetimes: false,
                attach_prefixes: Cow::Borrowed(&[]),
                import_prefixes: Cow::Borrowed(&[]),
            },
            Self::Auto => LanguageSpec::brace("auto"),
        }
    }

    /// Fast, zero-dependency heuristic language detection from source text.
    pub fn detect(text: &str) -> Self {
        let sample = if text.len() > 4096 {
            let mut end = 4096;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            &text[..end]
        } else {
            text
        };

        // Check shebang first.
        if let Some(first_line) = sample.lines().next()
            && first_line.starts_with("#!")
        {
            let lower = first_line.to_ascii_lowercase();
            if lower.contains("python") {
                return Self::Python;
            }
            if lower.contains("node") || lower.contains("deno") || lower.contains("bun") {
                return Self::JavaScript;
            }
        }

        let trimmed = sample.trim_start();
        if trimmed.starts_with("<!DOCTYPE html")
            || trimmed.starts_with("<!doctype html")
            || trimmed.starts_with("<html")
        {
            return Self::Html;
        }

        let mut scores = [0i32; 12];
        // Index map: 0=Py, 1=TS, 2=JS, 3=Rust, 4=Go, 5=Java, 6=C, 7=Cpp, 8=C#, 9=Html, 10=Css, 11=Md
        for line in sample.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            // Python
            if (t.starts_with("def ") || t.starts_with("async def ") || t.starts_with("class "))
                && t.ends_with(':')
            {
                scores[0] += 5;
            }
            if t.starts_with("from ") && t.contains(" import ") {
                scores[0] += 4;
            }
            if t.starts_with("elif ") || t == "if __name__ == \"__main__\":" {
                scores[0] += 4;
            }

            // Rust
            if t.starts_with("fn ")
                || t.starts_with("pub fn ")
                || t.starts_with("pub async fn ")
                || t.starts_with("impl ")
                || t.starts_with("impl<")
                || t.starts_with("pub struct ")
                || t.starts_with("pub enum ")
                || t.starts_with("pub trait ")
                || t.starts_with("#[derive")
            {
                scores[3] += 5;
            }
            if t.starts_with("use ") && t.contains("::") {
                scores[3] += 4;
            }

            // Go
            if t.starts_with("package ") && !t.ends_with(';') {
                scores[4] += 4;
            }
            if t.starts_with("func ") || t.starts_with("func(") {
                scores[4] += 5;
            }
            if t.contains(" := ") {
                scores[4] += 3;
            }

            // TypeScript / JavaScript
            if t.starts_with("interface ")
                || t.starts_with("export interface ")
                || t.starts_with("export type ")
                || (t.starts_with("type ") && t.contains(" = "))
            {
                scores[1] += 5;
            }
            if t.contains(": string")
                || t.contains(": number")
                || t.contains(": boolean")
                || t.contains(": Promise<")
            {
                scores[1] += 3;
            }
            if t.starts_with("export default ")
                || t.starts_with("export function ")
                || t.starts_with("export const ")
                || t.starts_with("function ")
                || t.starts_with("const ")
                || t.contains(" => ")
            {
                scores[2] += 3;
                scores[1] += 2;
            }

            // Java
            if t.starts_with("public class ")
                || t.starts_with("public interface ")
                || t.starts_with("public static void main")
            {
                scores[5] += 5;
            }
            if t.starts_with("package ") && t.ends_with(';') {
                scores[5] += 4;
            }

            // C / C++
            if t.starts_with("#include ") {
                scores[6] += 4;
                scores[7] += 4;
            }
            if t.contains("std::")
                || t.starts_with("template<")
                || t.starts_with("template <")
                || t.starts_with("namespace ")
            {
                scores[7] += 4;
            }

            // C#
            if t.starts_with("using System")
                || (t.starts_with("namespace ") && (t.ends_with(';') || t.ends_with('{')))
            {
                scores[8] += 4;
            }
            if t.starts_with("public async Task") || t.contains("Console.WriteLine") {
                scores[8] += 5;
            }

            // HTML
            if t.starts_with("<div")
                || t.starts_with("<section")
                || t.starts_with("<body")
                || t.starts_with("<head")
                || t.starts_with("</")
            {
                scores[9] += 3;
            }

            // CSS
            if (t.starts_with('.') || t.starts_with('@') || t.starts_with(':'))
                && t.ends_with('{')
                && !t.contains("function")
            {
                scores[10] += 3;
            }
            if t.ends_with(';')
                && t.contains(": ")
                && !t.contains('(')
                && !t.starts_with("return")
                && !t.starts_with("let ")
                && !t.starts_with("const ")
            {
                scores[10] += 2;
            }

            // Markdown
            if t.starts_with("# ")
                || t.starts_with("## ")
                || t.starts_with("### ")
                || t.starts_with("```")
            {
                scores[11] += 3;
            }
        }

        let langs = [
            Self::Python,
            Self::TypeScript,
            Self::JavaScript,
            Self::Rust,
            Self::Go,
            Self::Java,
            Self::C,
            Self::Cpp,
            Self::CSharp,
            Self::Html,
            Self::Css,
            Self::Markdown,
        ];
        let mut best_idx = 3; // Default to Rust/brace if nothing matched
        let mut best_score = 0;
        for (i, &s) in scores.iter().enumerate() {
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
        }
        langs[best_idx]
    }
}

/// Code chunker that splits source files along structural boundaries.
pub struct CodeChunker {
    tokenizer: Tokenizer,
    chunk_size: usize,
    overlap: Overlap,
    language: Language,
    custom_spec: Option<LanguageSpec>,
    bytes_per_pretoken: f64,
}

impl CodeChunker {
    /// Build a code chunker with `chunk_size = 512`, `overlap = 0`, and
    /// `Language::Auto`.
    pub fn new(tokenizer: impl Into<Tokenizer>) -> Self {
        Self {
            tokenizer: tokenizer.into(),
            chunk_size: 512,
            overlap: Overlap::Tokens(0),
            language: Language::Auto,
            custom_spec: None,
            bytes_per_pretoken: 2.0,
        }
    }

    pub fn chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    pub fn chunk_overlap(mut self, overlap: Overlap) -> Self {
        self.overlap = overlap;
        self
    }

    /// Set a built-in language (clears any custom [`LanguageSpec`]).
    pub fn language(mut self, language: Language) -> Self {
        self.language = language;
        self.custom_spec = None;
        self
    }

    /// Use a custom [`LanguageSpec`] for chunking.
    pub fn spec(mut self, spec: LanguageSpec) -> Self {
        self.custom_spec = Some(spec);
        self
    }

    /// Measure this tokenizer's byte-to-pretoken ratio on `sample` to tighten
    /// the oversized-slice fast path. Output is identical without calling this.
    pub fn calibrate(mut self, sample: &str) -> Result<Self> {
        let lower = self.tokenizer.lower_bound(sample)?;
        if lower > 0 {
            self.bytes_per_pretoken = (sample.len() as f64 / lower as f64) * 1.1;
        }
        Ok(self)
    }

    pub fn tokenizer(&mut self) -> &mut Tokenizer {
        &mut self.tokenizer
    }

    /// Split `text` into structural code chunks.
    pub fn chunk<'a>(&mut self, text: &'a str) -> Result<Vec<Chunk<'a>>> {
        let with_ctx = self.chunk_with_context(text)?;
        Ok(with_ctx.into_iter().map(|c| c.chunk).collect())
    }

    /// Split `text` into structural code chunks, each paired with the zero-copy
    /// headers of its enclosing scopes (e.g. class, impl, module, heading).
    pub fn chunk_with_context<'a>(&mut self, text: &'a str) -> Result<Vec<CodeChunk<'a>>> {
        let overlap = self.overlap.resolve(self.chunk_size)?;
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if !self.over(text)? {
            let count = self.tokenizer.count(text)?;
            if count <= self.chunk_size {
                return Ok(vec![CodeChunk {
                    chunk: Chunk::new(text, 0, text.len(), count),
                    context: Vec::new(),
                }]);
            }
        }

        let spec = match &self.custom_spec {
            Some(s) => s.clone(),
            None => match self.language {
                Language::Auto => Language::detect(text).spec(),
                lang => lang.spec(),
            },
        };

        let items = scan_items(text, 0, text.len(), &spec);
        let mut units: Vec<Unit<'a>> = Vec::with_capacity(items.len());
        let mut scope: Vec<&'a str> = Vec::new();
        self.expand_items(text, &items, &spec, &mut scope, &mut units, 0)?;

        self.pack_units(text, &units, overlap)
    }

    fn expand_items<'a>(
        &mut self,
        text: &'a str,
        items: &[CodeItem],
        spec: &LanguageSpec,
        scope: &mut Vec<&'a str>,
        out: &mut Vec<Unit<'a>>,
        depth: usize,
    ) -> Result<()> {
        let spans: Vec<(usize, usize)> = items.iter().map(|it| (it.start, it.end)).collect();
        let counts = self.counts(text, &spans)?;

        for (item, &count) in items.iter().zip(&counts) {
            if count <= self.chunk_size {
                out.push(Unit {
                    start: item.start,
                    end: item.end,
                    tokens: count,
                    context: scope.clone(),
                    starts_item: false,
                    is_header: false,
                    is_trailer: false,
                    ends_split: false,
                });
                continue;
            }

            let first_idx = out.len();

            // Try recursing into the container's body (class, impl, mod, heading, tag).
            if depth < 8
                && let Some((body_start, body_end)) = item.body
                && body_start < body_end
            {
                let children = scan_items(text, body_start, body_end, spec);
                let useful = children.len() >= 2
                    || (children.len() == 1
                        && children[0].body.is_some()
                        && (children[0].start > item.start || children[0].end < item.end));
                if useful {
                    let pushed = if let Some((hs, he)) = item.header {
                        let h = text[hs..he].trim();
                        if !h.is_empty() {
                            scope.push(h);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    // Leading container header (`item.start..body_start`)
                    if item.start < body_start {
                        let hdr_start = out.len();
                        self.emit_or_split_raw(text, item.start, body_start, scope, out)?;
                        for u in &mut out[hdr_start..] {
                            u.is_header = true;
                        }
                    }

                    // Container body items
                    self.expand_items(text, &children, spec, scope, out, depth + 1)?;

                    // Trailing closing delimiter (`body_end..item.end`)
                    if body_end < item.end {
                        let tr_start = out.len();
                        self.emit_or_split_raw(text, body_end, item.end, scope, out)?;
                        for u in &mut out[tr_start..] {
                            u.is_trailer = true;
                        }
                    }

                    if pushed {
                        scope.pop();
                    }
                    if depth <= 1 && first_idx < out.len() {
                        out[first_idx].starts_item = true;
                        out.last_mut().unwrap().ends_split = true;
                    }
                    continue;
                }
            }

            // No splittable sub-structure: fall back to blank lines -> lines -> words -> chars.
            self.split_oversized_raw(text, item.start, item.end, scope, out)?;
            if depth <= 1 && first_idx < out.len() {
                out[first_idx].starts_item = true;
                out.last_mut().unwrap().ends_split = true;
            }
        }
        Ok(())
    }

    fn emit_or_split_raw<'a>(
        &mut self,
        text: &'a str,
        start: usize,
        end: usize,
        scope: &[&'a str],
        out: &mut Vec<Unit<'a>>,
    ) -> Result<()> {
        if !self.over(&text[start..end])? {
            let c = self.tokenizer.count(&text[start..end])?;
            if c <= self.chunk_size {
                out.push(Unit::plain(start, end, c, scope.to_vec()));
                return Ok(());
            }
        }
        self.split_oversized_raw(text, start, end, scope, out)
    }

    fn split_oversized_raw<'a>(
        &mut self,
        text: &'a str,
        start: usize,
        end: usize,
        scope: &[&'a str],
        out: &mut Vec<Unit<'a>>,
    ) -> Result<()> {
        // Level 1: split on blank-line paragraphs inside an oversized function/block.
        let paras = split_blank_lines(text, start, end);
        if paras.len() >= 2 {
            let counts = self.counts(text, &paras)?;
            for (&(s, e), &c) in paras.iter().zip(&counts) {
                if c <= self.chunk_size {
                    out.push(Unit::plain(s, e, c, scope.to_vec()));
                } else {
                    self.split_lines(text, s, e, scope, out)?;
                }
            }
            return Ok(());
        }
        self.split_lines(text, start, end, scope, out)
    }

    fn split_lines<'a>(
        &mut self,
        text: &'a str,
        start: usize,
        end: usize,
        scope: &[&'a str],
        out: &mut Vec<Unit<'a>>,
    ) -> Result<()> {
        let lines = split_byte(&text[start..end], b'\n', start);
        if lines.len() < 2 {
            return self.split_words(text, start, end, scope, out);
        }
        let counts = self.counts(text, &lines)?;
        for (&(s, e), &c) in lines.iter().zip(&counts) {
            if c <= self.chunk_size {
                out.push(Unit::plain(s, e, c, scope.to_vec()));
            } else {
                self.split_words(text, s, e, scope, out)?;
            }
        }
        Ok(())
    }

    fn split_words<'a>(
        &mut self,
        text: &'a str,
        start: usize,
        end: usize,
        scope: &[&'a str],
        out: &mut Vec<Unit<'a>>,
    ) -> Result<()> {
        let words = split_byte(&text[start..end], b' ', start);
        if words.len() < 2 {
            return self.cut_chars(text, start, end, scope, out);
        }
        let counts = self.counts(text, &words)?;
        let mut i = 0;
        while i < words.len() {
            if counts[i] > self.chunk_size {
                self.cut_chars(text, words[i].0, words[i].1, scope, out)?;
                i += 1;
                continue;
            }
            let mut j = i + 1;
            let mut sum = counts[i];
            while j < words.len() && sum.saturating_add(counts[j]) <= self.chunk_size {
                sum += counts[j];
                j += 1;
            }
            loop {
                let (s, e) = (words[i].0, words[j - 1].1);
                let real = if j - i == 1 {
                    counts[i]
                } else {
                    self.tokenizer.count(&text[s..e])?
                };
                if real <= self.chunk_size || j - i == 1 {
                    out.push(Unit::plain(s, e, real, scope.to_vec()));
                    i = j;
                    break;
                }
                j -= 1;
            }
        }
        Ok(())
    }

    fn cut_chars<'a>(
        &mut self,
        text: &'a str,
        start: usize,
        end: usize,
        scope: &[&'a str],
        out: &mut Vec<Unit<'a>>,
    ) -> Result<()> {
        let slice = &text[start..end];
        let mut pos: Vec<usize> = slice.char_indices().map(|(i, _)| start + i).collect();
        pos.push(end);

        let mut i = 0;
        while i + 1 < pos.len() {
            let mut lo = i + 1;
            let mut hi = (pos.len() - 1).min(i + self.chunk_size.saturating_mul(16).max(1));
            while hi < pos.len() - 1
                && self.tokenizer.count(&text[pos[i]..pos[hi]])? <= self.chunk_size
            {
                lo = hi;
                hi = (pos.len() - 1).min(hi + (hi - i));
            }
            let mut best = lo;
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                if self.tokenizer.count(&text[pos[i]..pos[mid]])? <= self.chunk_size {
                    best = mid;
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            let real = self.tokenizer.count(&text[pos[i]..pos[best]])?;
            out.push(Unit::plain(pos[i], pos[best], real, scope.to_vec()));
            i = best;
        }
        Ok(())
    }

    fn pack_units<'a>(
        &mut self,
        text: &'a str,
        units: &[Unit<'a>],
        overlap: usize,
    ) -> Result<Vec<CodeChunk<'a>>> {
        let mut chunks = Vec::new();
        let mut i = 0;
        let mut prev_end = 0;
        while i < units.len() {
            let mut j = i + 1;
            let mut sum = units[i].tokens;
            while j < units.len() && sum.saturating_add(units[j].tokens) <= self.chunk_size {
                // Keep split/oversized functions and containers cleanly separated from
                // neighboring items, while always allowing a container header to attach
                // to its own first child.
                if !units[j - 1].is_header
                    && !units[j].is_trailer
                    && (units[j].starts_item || units[j - 1].ends_split)
                {
                    break;
                }
                sum += units[j].tokens;
                j += 1;
            }
            // Never strand a container header (e.g. `class Foo:`, `impl Bar {`) as
            // the trailing line of a chunk.
            if j < units.len() {
                while j - 1 > i && units[j - 1].is_header {
                    j -= 1;
                }
            }
            let (j, real) = loop {
                let (s, e) = (units[i].start, units[j - 1].end);
                let real = if j - i == 1 {
                    units[i].tokens
                } else {
                    self.tokenizer.count(&text[s..e])?
                };
                if real <= self.chunk_size || j - i == 1 {
                    break (j, real);
                }
                j -= 1;
                if j < units.len() {
                    while j - 1 > i && units[j - 1].is_header {
                        j -= 1;
                    }
                }
            };
            if j <= prev_end {
                i = prev_end;
                continue;
            }
            let (s, e) = (units[i].start, units[j - 1].end);
            // Collect enclosing context from the units in this chunk (using the
            // first unit's scope, or the deepest shared prefix across units).
            let context = shared_context(&units[i..j]);
            chunks.push(CodeChunk {
                chunk: Chunk::new(text, s, e, real),
                context,
            });
            if j == units.len() {
                break;
            }
            prev_end = j;
            if overlap == 0 {
                i = j;
            } else {
                let mut sum = 0usize;
                let mut k = j;
                while k > i + 1 && sum.saturating_add(units[k - 1].tokens) <= overlap {
                    k -= 1;
                    sum += units[k].tokens;
                }
                while k < j && self.tokenizer.count(&text[units[k].start..e])? > overlap {
                    k += 1;
                }
                while k > i + 1 && self.tokenizer.count(&text[units[k - 1].start..e])? <= overlap {
                    k -= 1;
                }
                i = k;
            }
        }
        Ok(chunks)
    }

    fn over(&mut self, text: &str) -> Result<bool> {
        Ok(
            text.len() as f64 > self.bytes_per_pretoken * self.chunk_size as f64
                && self.tokenizer.lower_bound(text)? > self.chunk_size,
        )
    }

    fn counts(&mut self, text: &str, spans: &[(usize, usize)]) -> Result<Vec<usize>> {
        let mut counts = vec![usize::MAX; spans.len()];
        let mut todo = Vec::with_capacity(spans.len());
        for (i, &(s, e)) in spans.iter().enumerate() {
            if !self.over(&text[s..e])? {
                todo.push(i);
            }
        }
        let slices: Vec<&str> = todo
            .iter()
            .map(|&i| &text[spans[i].0..spans[i].1])
            .collect();
        for (i, n) in todo.into_iter().zip(self.tokenizer.count_batch(&slices)?) {
            counts[i] = n;
        }
        Ok(counts)
    }
}

struct Unit<'a> {
    start: usize,
    end: usize,
    tokens: usize,
    context: Vec<&'a str>,
    starts_item: bool,
    is_header: bool,
    is_trailer: bool,
    ends_split: bool,
}

impl<'a> Unit<'a> {
    fn plain(start: usize, end: usize, tokens: usize, context: Vec<&'a str>) -> Self {
        Self {
            start,
            end,
            tokens,
            context,
            starts_item: false,
            is_header: false,
            is_trailer: false,
            ends_split: false,
        }
    }
}

struct CodeItem {
    start: usize,
    end: usize,
    body: Option<(usize, usize)>,
    header: Option<(usize, usize)>,
}

fn shared_context<'a>(units: &[Unit<'a>]) -> Vec<&'a str> {
    let first = &units[0].context;
    if units.len() == 1 || first.is_empty() {
        return first.clone();
    }
    let mut len = first.len();
    for u in &units[1..] {
        len = len.min(u.context.len());
        let mut k = 0;
        while k < len && first[k] == u.context[k] {
            k += 1;
        }
        len = k;
        if len == 0 {
            break;
        }
    }
    first[..len].to_vec()
}

// ---------------------------------------------------------------------------
// Structural scanners (every scanner returns an exact contiguous partition of
// `start..end`).
// ---------------------------------------------------------------------------

fn scan_items(text: &str, start: usize, end: usize, spec: &LanguageSpec) -> Vec<CodeItem> {
    if start >= end {
        return Vec::new();
    }
    match spec.style {
        ScopeStyle::Brace => scan_brace(text, start, end, spec),
        ScopeStyle::Indent => scan_indent(text, start, end, spec),
        ScopeStyle::Markdown => scan_markdown(text, start, end),
        ScopeStyle::Tag => scan_html(text, start, end),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineKind {
    Blank,
    Comment,
    Attach,
    Import,
    Code,
}

struct LineInfo {
    start: usize,
    end: usize,
    indent: usize,
    depth_before: usize,
    depth_after: usize,
    in_multiline_start: bool,
    kind: LineKind,
}

fn analyze_lines(
    text: &str,
    start: usize,
    end: usize,
    spec: &LanguageSpec,
    count_all_brackets: bool,
) -> Vec<LineInfo> {
    let bytes = text.as_bytes();
    let mut lines = Vec::new();
    let mut depth: usize = 0;
    let mut block_comment_depth: usize = 0;
    let mut string_quote: Option<u8> = None;
    let mut triple_quote: Option<u8> = None;
    let mut raw_hashes: Option<usize> = None;

    let mut pos = start;
    while pos < end {
        let line_start = pos;
        let line_end = match memchr::memchr(b'\n', &bytes[pos..end]) {
            Some(off) => pos + off + 1,
            None => end,
        };
        let depth_before = depth;
        let in_multiline_start = block_comment_depth > 0
            || string_quote.is_some()
            || triple_quote.is_some()
            || raw_hashes.is_some();

        // Compute leading indentation and trimmed slice (without trailing \r\n).
        let content_end = {
            let mut ce = line_end;
            if ce > line_start && bytes[ce - 1] == b'\n' {
                ce -= 1;
            }
            if ce > line_start && bytes[ce - 1] == b'\r' {
                ce -= 1;
            }
            ce
        };
        let mut indent = 0usize;
        let mut first_non_ws = line_start;
        while first_non_ws < content_end {
            match bytes[first_non_ws] {
                b' ' => {
                    indent += 1;
                    first_non_ws += 1;
                }
                b'\t' => {
                    indent += 4;
                    first_non_ws += 1;
                }
                _ => break,
            }
        }
        let trimmed = &text[first_non_ws..content_end];

        // Classify the line before lexing changes state.
        let kind = if trimmed.is_empty() {
            LineKind::Blank
        } else if in_multiline_start {
            if block_comment_depth > 0 {
                LineKind::Comment
            } else {
                LineKind::Code
            }
        } else if is_line_comment(trimmed, spec) || is_block_comment_start(trimmed, spec) {
            LineKind::Comment
        } else if matches_any_prefix(trimmed, &spec.attach_prefixes) {
            LineKind::Attach
        } else if matches_any_prefix(trimmed, &spec.import_prefixes) {
            LineKind::Import
        } else {
            LineKind::Code
        };

        // Lex the line to track strings, comments, and brace/bracket depth.
        let mut i = line_start;
        while i < content_end {
            if let Some(hashes) = raw_hashes {
                if bytes[i] == b'"' && has_n_hashes(bytes, i + 1, content_end, hashes) {
                    i += 1 + hashes;
                    raw_hashes = None;
                } else {
                    i += 1;
                }
                continue;
            }

            if let Some(q) = triple_quote {
                if bytes[i] == b'\\' && i + 1 < content_end {
                    i += 2;
                    continue;
                }
                if i + 2 < content_end && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                    triple_quote = None;
                    i += 3;
                } else {
                    i += 1;
                }
                continue;
            }

            if let Some(q) = string_quote {
                if bytes[i] == b'\\' && i + 1 < content_end {
                    i += 2;
                    continue;
                }
                if bytes[i] == q {
                    string_quote = None;
                }
                i += 1;
                continue;
            }

            if block_comment_depth > 0 {
                if let Some((open, close)) = &spec.block_comment {
                    if spec.nested_block_comments
                        && bytes[i..content_end].starts_with(open.as_bytes())
                    {
                        block_comment_depth += 1;
                        i += open.len();
                        continue;
                    }
                    if bytes[i..content_end].starts_with(close.as_bytes()) {
                        block_comment_depth -= 1;
                        i += close.len();
                        continue;
                    }
                }
                i += 1;
                continue;
            }

            // Not inside any string or comment: check comment starts first.
            if is_line_comment_bytes(&bytes[i..content_end], spec) {
                break;
            }
            if let Some((open, _)) = &spec.block_comment
                && bytes[i..content_end].starts_with(open.as_bytes())
            {
                block_comment_depth = 1;
                i += open.len();
                continue;
            }

            // Rust raw string: r"...", r#"..."#, br#"..."#
            if spec.raw_strings
                && (bytes[i] == b'r' || bytes[i] == b'b')
                && let Some((advance, hashes)) = try_rust_raw_string(bytes, i, content_end)
            {
                raw_hashes = Some(hashes);
                i += advance;
                continue;
            }

            // Triple-quoted strings
            let b = bytes[i];
            if spec.triple_quotes
                && (b == b'"' || b == b'\'')
                && i + 2 < content_end
                && bytes[i + 1] == b
                && bytes[i + 2] == b
            {
                triple_quote = Some(b);
                i += 3;
                continue;
            }

            // Single-quoted / double-quoted / backtick strings
            if spec.string_quotes.contains(&b) {
                if b == b'\'' && spec.rust_lifetimes && is_rust_lifetime(bytes, i, content_end) {
                    i += 1;
                    continue;
                }
                string_quote = Some(b);
                i += 1;
                continue;
            }

            // Update brace or bracket depth.
            if count_all_brackets {
                match b {
                    b'(' | b'[' | b'{' => depth += 1,
                    b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                    _ => {}
                }
            } else {
                match b {
                    b'{' => depth += 1,
                    b'}' => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
            i += 1;
        }

        // Single-line quotes (except backticks) don't span lines in C-like/Python languages.
        if let Some(q) = string_quote
            && q != b'`'
        {
            string_quote = None;
        }

        lines.push(LineInfo {
            start: line_start,
            end: line_end,
            indent,
            depth_before,
            depth_after: depth,
            in_multiline_start,
            kind,
        });
        pos = line_end;
    }
    lines
}

fn scan_brace(text: &str, start: usize, end: usize, spec: &LanguageSpec) -> Vec<CodeItem> {
    let lines = analyze_lines(text, start, end, spec, false);
    if lines.is_empty() {
        return Vec::new();
    }

    let mut items: Vec<CodeItem> = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let item_start = lines[i].start;

        // Absorb leading blank lines into the first item if at start.
        while i < lines.len() && lines[i].kind == LineKind::Blank {
            i += 1;
        }
        if i == lines.len() {
            if let Some(last) = items.last_mut() {
                last.end = end;
            } else {
                items.push(CodeItem {
                    start: item_start,
                    end,
                    body: None,
                    header: None,
                });
            }
            break;
        }

        // Group consecutive imports (with optional leading comments).
        if lines[i].kind == LineKind::Import {
            let mut j = i + 1;
            while j < lines.len()
                && (lines[j].kind == LineKind::Import || lines[j].depth_before > 0)
            {
                j += 1;
            }
            while j < lines.len() && lines[j].kind == LineKind::Blank {
                j += 1;
            }
            items.push(CodeItem {
                start: item_start,
                end: lines[j - 1].end,
                body: None,
                header: None,
            });
            i = j;
            continue;
        }

        // Collect leading comments & decorators/attributes that attach to the
        // following declaration.
        let mut decl_idx = i;
        while decl_idx < lines.len()
            && (lines[decl_idx].kind == LineKind::Comment
                || lines[decl_idx].kind == LineKind::Attach)
        {
            decl_idx += 1;
            // If a comment block is followed by a blank line, only keep
            // attaching if there's an attach prefix next; otherwise treat it
            // as a standalone comment block.
            if decl_idx < lines.len()
                && lines[decl_idx].kind == LineKind::Blank
                && lines[decl_idx - 1].kind == LineKind::Comment
            {
                let mut peek = decl_idx;
                while peek < lines.len() && lines[peek].kind == LineKind::Blank {
                    peek += 1;
                }
                if peek == lines.len() || lines[peek].kind == LineKind::Import {
                    decl_idx = peek;
                    break;
                }
                // Standalone file header comment separated by a blank line:
                // emit it on its own so it doesn't fuse with imports/code.
                items.push(CodeItem {
                    start: item_start,
                    end: lines[peek - 1].end,
                    body: None,
                    header: None,
                });
                i = peek;
                decl_idx = usize::MAX;
                break;
            }
        }
        if decl_idx == usize::MAX {
            continue;
        }

        if decl_idx == lines.len() {
            items.push(CodeItem {
                start: item_start,
                end: lines[lines.len() - 1].end,
                body: None,
                header: None,
            });
            break;
        }

        // If comments/attributes were followed by imports, group the imports.
        if lines[decl_idx].kind == LineKind::Import {
            let mut j = decl_idx + 1;
            while j < lines.len() && lines[j].kind == LineKind::Import {
                j += 1;
            }
            while j < lines.len() && lines[j].kind == LineKind::Blank {
                j += 1;
            }
            items.push(CodeItem {
                start: item_start,
                end: lines[j - 1].end,
                body: None,
                header: None,
            });
            i = j;
            continue;
        }

        // Code declaration starting at `decl_idx`.
        let header_line = decl_idx;
        let mut j = decl_idx;
        let mut open_line: Option<usize> = None;
        let mut close_line: Option<usize> = None;

        // Advance through multi-line signatures until we either see `{` or finish at depth 0.
        if lines[j].depth_after > 0 {
            open_line = Some(j);
            j += 1;
            while j < lines.len() && lines[j].depth_after > 0 {
                j += 1;
            }
            if j < lines.len() {
                close_line = Some(j);
                j += 1;
            }
        } else {
            // Check if the opening `{` is on a subsequent line (e.g. Allman style or multi-line fn signature).
            let mut k = j + 1;
            let trimmed_cur = text[lines[j].start..lines[j].end].trim();
            let terminated = trimmed_cur.ends_with(';') || trimmed_cur.ends_with('}');
            if !terminated {
                while k < lines.len()
                    && lines[k].kind == LineKind::Code
                    && lines[k].depth_before == 0
                {
                    if lines[k].depth_after > 0 {
                        open_line = Some(k);
                        k += 1;
                        while k < lines.len() && lines[k].depth_after > 0 {
                            k += 1;
                        }
                        if k < lines.len() {
                            close_line = Some(k);
                            k += 1;
                        }
                        j = k;
                        break;
                    }
                    let tk = text[lines[k].start..lines[k].end].trim();
                    k += 1;
                    if tk.ends_with(';') || tk.ends_with('}') {
                        j = k;
                        break;
                    }
                    // Don't scan arbitrarily far for a `{` in semicolon-optional languages (JS/TS/Go).
                    if k - j > 8 {
                        j += 1;
                        break;
                    }
                }
                if j == decl_idx {
                    j += 1;
                }
            } else {
                j += 1;
            }
        }

        // Attach trailing blank lines to this item.
        while j < lines.len() && lines[j].kind == LineKind::Blank {
            j += 1;
        }

        let body = match (open_line, close_line) {
            (Some(ol), Some(cl)) if ol + 1 < cl => Some((lines[ol].end, lines[cl].start)),
            _ => None,
        };
        let header = body.map(|_| (lines[header_line].start, lines[header_line].end));

        items.push(CodeItem {
            start: item_start,
            end: lines[j - 1].end,
            body,
            header,
        });
        i = j;
    }

    items
}

fn scan_indent(text: &str, start: usize, end: usize, spec: &LanguageSpec) -> Vec<CodeItem> {
    let lines = analyze_lines(text, start, end, spec, true);
    if lines.is_empty() {
        return Vec::new();
    }

    // Find the baseline indentation of code lines in this region.
    let base_indent = lines
        .iter()
        .filter(|l| l.kind != LineKind::Blank && l.depth_before == 0 && !l.in_multiline_start)
        .map(|l| l.indent)
        .min()
        .unwrap_or(0);

    let mut items: Vec<CodeItem> = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let item_start = lines[i].start;

        while i < lines.len() && lines[i].kind == LineKind::Blank {
            i += 1;
        }
        if i == lines.len() {
            if let Some(last) = items.last_mut() {
                last.end = end;
            } else {
                items.push(CodeItem {
                    start: item_start,
                    end,
                    body: None,
                    header: None,
                });
            }
            break;
        }

        // Group consecutive top-level imports.
        if lines[i].kind == LineKind::Import && lines[i].indent == base_indent {
            let mut j = i + 1;
            while j < lines.len()
                && (lines[j].depth_before > 0
                    || lines[j].in_multiline_start
                    || (lines[j].kind == LineKind::Import && lines[j].indent == base_indent))
            {
                j += 1;
            }
            while j < lines.len() && lines[j].kind == LineKind::Blank {
                j += 1;
            }
            items.push(CodeItem {
                start: item_start,
                end: lines[j - 1].end,
                body: None,
                header: None,
            });
            i = j;
            continue;
        }

        // Attach leading comments and `@decorator` lines at `base_indent`.
        let mut decl_idx = i;
        while decl_idx < lines.len()
            && lines[decl_idx].indent == base_indent
            && (lines[decl_idx].kind == LineKind::Comment
                || lines[decl_idx].kind == LineKind::Attach)
        {
            // Decorators can span multiple lines with parentheses.
            let mut next = decl_idx + 1;
            while next < lines.len()
                && (lines[next].depth_before > 0 || lines[next].in_multiline_start)
            {
                next += 1;
            }
            let was_comment = lines[decl_idx].kind == LineKind::Comment;
            decl_idx = next;

            if decl_idx < lines.len() && lines[decl_idx].kind == LineKind::Blank && was_comment {
                let mut peek = decl_idx;
                while peek < lines.len() && lines[peek].kind == LineKind::Blank {
                    peek += 1;
                }
                items.push(CodeItem {
                    start: item_start,
                    end: lines[peek - 1].end,
                    body: None,
                    header: None,
                });
                i = peek;
                decl_idx = usize::MAX;
                break;
            }
        }
        if decl_idx == usize::MAX {
            continue;
        }

        if decl_idx == lines.len() {
            items.push(CodeItem {
                start: item_start,
                end: lines[lines.len() - 1].end,
                body: None,
                header: None,
            });
            break;
        }

        // Advance past the declaration header (including multi-line signature).
        let header_line = decl_idx;
        let mut header_end_idx = decl_idx;
        while header_end_idx + 1 < lines.len()
            && (lines[header_end_idx].depth_after > 0
                || lines[header_end_idx + 1].in_multiline_start)
        {
            header_end_idx += 1;
        }

        // Consume indented body (everything with indent > base_indent, plus
        // internal blank lines and multi-line strings/expressions).
        let mut j = header_end_idx + 1;
        let mut last_body_line = header_end_idx;
        while j < lines.len() {
            if lines[j].kind == LineKind::Blank {
                j += 1;
                continue;
            }
            if lines[j].depth_before > 0
                || lines[j].in_multiline_start
                || lines[j].indent > base_indent
            {
                last_body_line = j;
                j += 1;
            } else {
                break;
            }
        }

        let body = if last_body_line > header_end_idx {
            Some((lines[header_end_idx].end, lines[last_body_line].end))
        } else {
            None
        };
        let header = body.map(|_| (lines[header_line].start, lines[header_line].end));

        items.push(CodeItem {
            start: item_start,
            end: lines[j - 1].end,
            body,
            header,
        });
        i = j;
    }

    items
}

fn scan_markdown(text: &str, start: usize, end: usize) -> Vec<CodeItem> {
    let bytes = text.as_bytes();
    let mut lines: Vec<(usize, usize, Option<usize>, bool)> = Vec::new();
    // (line_start, line_end, heading_level, in_fence)
    let mut fence: Option<(u8, usize)> = None;
    let mut pos = start;
    while pos < end {
        let ls = pos;
        let le = match memchr::memchr(b'\n', &bytes[pos..end]) {
            Some(off) => pos + off + 1,
            None => end,
        };
        let trimmed = text[ls..le].trim();
        let was_in_fence = fence.is_some();
        if let Some((fc, flen)) = fence {
            let count = trimmed.bytes().take_while(|&b| b == fc).count();
            if count >= flen && trimmed[count..].trim().is_empty() {
                fence = None;
            }
            lines.push((ls, le, None, true));
        } else {
            let fc = trimmed.as_bytes().first().copied();
            if matches!(fc, Some(b'`' | b'~')) {
                let c = fc.unwrap();
                let count = trimmed.bytes().take_while(|&b| b == c).count();
                if count >= 3 {
                    fence = Some((c, count));
                    lines.push((ls, le, None, true));
                    pos = le;
                    continue;
                }
            }
            let heading = atx_heading_level(trimmed);
            lines.push((ls, le, heading, was_in_fence));
        }
        pos = le;
    }

    // Find the shallowest ATX heading level in this region.
    let min_level = lines.iter().filter_map(|l| l.2).min();
    if let Some(level) = min_level {
        let mut items = Vec::new();
        let mut sec_start = lines[0].0;
        let mut sec_header: Option<(usize, usize)> = None;
        let mut sec_body_start: Option<usize> = None;

        for (idx, &(ls, le, h, _)) in lines.iter().enumerate() {
            if h == Some(level) {
                if idx > 0 {
                    let body = sec_body_start.filter(|&bs| bs < ls).map(|bs| (bs, ls));
                    items.push(CodeItem {
                        start: sec_start,
                        end: ls,
                        body,
                        header: sec_header,
                    });
                }
                sec_start = ls;
                sec_header = Some((ls, le));
                sec_body_start = Some(le);
            }
        }
        let body = sec_body_start.filter(|&bs| bs < end).map(|bs| (bs, end));
        items.push(CodeItem {
            start: sec_start,
            end,
            body,
            header: sec_header,
        });
        return items;
    }

    // No headings left: split on blank lines outside fenced code blocks.
    let mut items = Vec::new();
    let mut block_start = lines[0].0;
    let mut i = 0;
    while i < lines.len() {
        let (ls, le, _, in_fence) = lines[i];
        if !in_fence && text[ls..le].trim().is_empty() {
            while i + 1 < lines.len()
                && !lines[i + 1].3
                && text[lines[i + 1].0..lines[i + 1].1].trim().is_empty()
            {
                i += 1;
            }
            items.push(CodeItem {
                start: block_start,
                end: lines[i].1,
                body: None,
                header: None,
            });
            if i + 1 < lines.len() {
                block_start = lines[i + 1].0;
            }
        }
        i += 1;
    }
    if items.last().is_none_or(|last| last.end < end) {
        items.push(CodeItem {
            start: block_start,
            end,
            body: None,
            header: None,
        });
    }
    items
}

fn scan_html(text: &str, start: usize, end: usize) -> Vec<CodeItem> {
    let bytes = text.as_bytes();
    let mut lines: Vec<(usize, usize, usize, usize, bool)> = Vec::new();
    // (start, end, depth_before, depth_after, is_comment_or_blank)
    let mut depth: usize = 0;
    let mut in_comment = false;
    let mut pos = start;

    while pos < end {
        let ls = pos;
        let le = match memchr::memchr(b'\n', &bytes[pos..end]) {
            Some(off) => pos + off + 1,
            None => end,
        };
        let depth_before = depth;
        let line = &text[ls..le];
        let trimmed = line.trim();
        let is_comment_or_blank = trimmed.is_empty() || in_comment || trimmed.starts_with("<!--");

        let mut i = 0;
        let lb = line.as_bytes();
        while i < lb.len() {
            if in_comment {
                if lb[i..].starts_with(b"-->") {
                    in_comment = false;
                    i += 3;
                } else {
                    i += 1;
                }
                continue;
            }
            if lb[i..].starts_with(b"<!--") {
                in_comment = true;
                i += 4;
                continue;
            }
            if lb[i] == b'<'
                && let Some(gt) = memchr::memchr(b'>', &lb[i..])
            {
                let tag = &line[i + 1..i + gt];
                let closing = tag.starts_with('/');
                let self_closing = tag.ends_with('/');
                let name = tag
                    .trim_start_matches('/')
                    .split(|c: char| c.is_ascii_whitespace() || c == '/')
                    .next()
                    .unwrap_or("");
                if is_html_block_tag(name) && !self_closing {
                    if closing {
                        depth = depth.saturating_sub(1);
                    } else {
                        depth += 1;
                    }
                }
                i += gt + 1;
                continue;
            }
            i += 1;
        }
        lines.push((ls, le, depth_before, depth, is_comment_or_blank));
        pos = le;
    }

    let mut items: Vec<CodeItem> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let item_start = lines[i].0;
        while i < lines.len() && text[lines[i].0..lines[i].1].trim().is_empty() {
            i += 1;
        }
        if i == lines.len() {
            if let Some(last) = items.last_mut() {
                last.end = end;
            } else {
                items.push(CodeItem {
                    start: item_start,
                    end,
                    body: None,
                    header: None,
                });
            }
            break;
        }

        // Attach leading HTML comments to the following element.
        let mut elem_idx = i;
        while elem_idx < lines.len() && lines[elem_idx].4 {
            elem_idx += 1;
        }
        if elem_idx == lines.len() {
            items.push(CodeItem {
                start: item_start,
                end: lines[lines.len() - 1].1,
                body: None,
                header: None,
            });
            break;
        }

        let mut j = elem_idx;
        let open_line = elem_idx;
        let mut close_line = None;
        if lines[j].3 > lines[j].2 {
            let target = lines[j].2;
            j += 1;
            while j < lines.len() && lines[j].3 > target {
                j += 1;
            }
            if j < lines.len() {
                close_line = Some(j);
                j += 1;
            }
        } else {
            j += 1;
        }

        while j < lines.len() && text[lines[j].0..lines[j].1].trim().is_empty() {
            j += 1;
        }

        let body = close_line
            .filter(|&cl| open_line + 1 < cl)
            .map(|cl| (lines[open_line].1, lines[cl].0));
        let header = body.map(|_| (lines[open_line].0, lines[open_line].1));

        items.push(CodeItem {
            start: item_start,
            end: lines[j - 1].1,
            body,
            header,
        });
        i = j;
    }

    items
}

// ---------------------------------------------------------------------------
// Small pure helpers
// ---------------------------------------------------------------------------

fn is_line_comment(s: &str, spec: &LanguageSpec) -> bool {
    is_line_comment_bytes(s.as_bytes(), spec)
}

fn is_line_comment_bytes(b: &[u8], spec: &LanguageSpec) -> bool {
    spec.line_comments
        .iter()
        .any(|p| !p.is_empty() && b.starts_with(p.as_bytes()))
}

fn is_block_comment_start(s: &str, spec: &LanguageSpec) -> bool {
    spec.block_comment
        .as_ref()
        .is_some_and(|(open, _)| s.starts_with(open.as_ref()))
}

fn matches_any_prefix(s: &str, prefixes: &[Cow<'static, str>]) -> bool {
    prefixes
        .iter()
        .any(|p| !p.is_empty() && s.starts_with(p.as_ref()))
}

fn has_n_hashes(bytes: &[u8], start: usize, end: usize, n: usize) -> bool {
    start + n <= end && bytes[start..start + n].iter().all(|&b| b == b'#')
}

fn try_rust_raw_string(bytes: &[u8], i: usize, end: usize) -> Option<(usize, usize)> {
    let mut j = i;
    if bytes[j] == b'b' {
        j += 1;
        if j >= end || bytes[j] != b'r' {
            return None;
        }
    }
    if bytes[j] != b'r' {
        return None;
    }
    // Must not be part of an identifier (e.g. `for"` isn't a raw string).
    if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
        return None;
    }
    j += 1;
    let mut hashes = 0;
    while j < end && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j < end && bytes[j] == b'"' {
        Some((j + 1 - i, hashes))
    } else {
        None
    }
}

/// Distinguish Rust lifetimes (`'a`, `'static`, `'_`) from char literals (`'x'`, `'\n'`).
fn is_rust_lifetime(bytes: &[u8], i: usize, end: usize) -> bool {
    if i + 1 >= end {
        return true;
    }
    if bytes[i + 1] == b'\\' {
        return false; // Escaped char literal like `'\n'`
    }
    // Char literal has closing `'` right after 1 UTF-8 char (1..=4 bytes).
    let limit = (i + 6).min(end);
    !bytes[(i + 2).min(end)..limit].contains(&b'\'')
}

fn atx_heading_level(trimmed: &str) -> Option<usize> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) {
        let rest = &trimmed.as_bytes()[hashes..];
        if rest.is_empty() || rest[0] == b' ' || rest[0] == b'\t' {
            return Some(hashes);
        }
    }
    None
}

fn is_html_block_tag(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "html"
            | "head"
            | "body"
            | "header"
            | "footer"
            | "main"
            | "nav"
            | "section"
            | "article"
            | "aside"
            | "div"
            | "form"
            | "table"
            | "thead"
            | "tbody"
            | "tfoot"
            | "ul"
            | "ol"
            | "dl"
            | "figure"
            | "details"
            | "dialog"
            | "script"
            | "style"
    )
}

fn split_blank_lines(text: &str, start: usize, end: usize) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut block_start = start;
    let mut pos = start;
    while pos < end {
        let le = match memchr::memchr(b'\n', &bytes[pos..end]) {
            Some(off) => pos + off + 1,
            None => end,
        };
        if text[pos..le].trim().is_empty() && pos > block_start {
            // Absorb consecutive blank lines into the preceding block.
            let mut next = le;
            while next < end {
                let nle = match memchr::memchr(b'\n', &bytes[next..end]) {
                    Some(off) => next + off + 1,
                    None => end,
                };
                if text[next..nle].trim().is_empty() {
                    next = nle;
                } else {
                    break;
                }
            }
            out.push((block_start, next));
            block_start = next;
            pos = next;
            continue;
        }
        pos = le;
    }
    if block_start < end {
        out.push((block_start, end));
    }
    out
}

fn split_byte(slice: &str, needle: u8, base: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut pos = 0;
    for off in memchr::memchr_iter(needle, slice.as_bytes()) {
        let cut = off + 1;
        out.push((base + pos, base + cut));
        pos = cut;
    }
    if pos < slice.len() {
        out.push((base + pos, base + slice.len()));
    }
    out
}
