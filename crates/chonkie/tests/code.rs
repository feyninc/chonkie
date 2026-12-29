mod common;

use chonkie::{Chunk, CodeChunker, Language, LanguageSpec, Overlap, Tokenizer};
use common::Verdict;

const CHUNK_SIZES: [usize; 5] = [1, 2, 16, 64, 512];
const OVERLAPS: [Overlap; 2] = [Overlap::Tokens(0), Overlap::Fraction(0.25)];

const PYTHON_SAMPLE: &str = r#"import os
import sys
from pathlib import Path

# Helper comment
@staticmethod
def helper(x: int) -> int:
    """Returns x doubled."""
    return x * 2


class AuthService:
    """Handles user authentication."""

    def __init__(self, secret: str) -> None:
        self.secret = secret

    @property
    def is_ready(self) -> bool:
        return bool(self.secret)

    def login(self, user: str, password: str) -> bool:
        # Validate credentials with braces inside string: "{ } }"
        token = f"{user}:{password}"
        return len(token) > 0

    def logout(self, session_id: str) -> None:
        print(f"closing {session_id}")
"#;

const RUST_SAMPLE: &str = r##"use std::collections::HashMap;
use std::fmt;

/// Configuration for the parser.
#[derive(Debug, Clone)]
pub struct Parser<'a> {
    input: &'a str,
    table: HashMap<String, usize>,
}

impl<'a> Parser<'a> {
    /// Create a new parser from a borrowed slice.
    pub fn new(input: &'a str) -> Self {
        let raw = r#"fn fake() { let x = "}"; }"#;
        let _ = raw;
        /* outer /* nested } comment */ still comment */
        Self {
            input,
            table: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.input.len()
    }

    pub fn is_empty(&self) -> bool {
        self.input.is_empty()
    }
}
"##;

const TS_SAMPLE: &str = r#"import { readFile } from "fs/promises";
import type { Config } from "./types";

/**
 * Formats a greeting message.
 */
export function greet(name: string): string {
    const tpl = `hello { ${name} }`;
    return tpl;
}

export interface User {
    id: number;
    name: string;
}

export class Store {
    private items: Map<string, string> = new Map();

    get(key: string): string | undefined {
        return this.items.get(key);
    }

    set(key: string, value: string): void {
        this.items.set(key, value);
    }
}
"#;

const GO_SAMPLE: &str = r#"package main

import "fmt"

// Add sums two integers.
func Add(a, b int) int {
    return a + b
}

func main() {
    msg := `raw { string } literal`
    fmt.Println(msg, Add(1, 2))
}
"#;

const MARKDOWN_SAMPLE: &str = r#"# Guide

Intro paragraph.

## Installation

Install with cargo:

```python
# This is a Python comment, NOT a Markdown heading!
def install():
    return True
```

### Linux

Run `cargo build --release`.

### macOS

Run `brew install rust`.

## Usage

Call `CodeChunker::new(tokenizer)`.
"#;

const HTML_SAMPLE: &str = r#"<!DOCTYPE html>
<html>
<body>
<!-- Hero section -->
<section class="hero">
  <div class="title">
    <h1>Chonkie</h1>
  </div>
  <div class="subtitle">
    <p>Fast, tiny chunking.</p>
  </div>
</section>
<footer>
  <p>MIT</p>
</footer>
</body>
</html>
"#;

fn code_corpus() -> Vec<String> {
    let mut c = common::corpus();
    c.extend([
        PYTHON_SAMPLE.to_string(),
        RUST_SAMPLE.to_string(),
        TS_SAMPLE.to_string(),
        GO_SAMPLE.to_string(),
        MARKDOWN_SAMPLE.to_string(),
        HTML_SAMPLE.to_string(),
    ]);
    c
}

#[derive(Clone, Copy)]
enum Mode {
    Auto,
    Rust,
    Python,
    Markdown,
    Html,
    CustomZig,
}

impl Mode {
    const ALL: [Mode; 6] = [
        Mode::Auto,
        Mode::Rust,
        Mode::Python,
        Mode::Markdown,
        Mode::Html,
        Mode::CustomZig,
    ];

    fn name(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Rust => "rust",
            Mode::Python => "python",
            Mode::Markdown => "markdown",
            Mode::Html => "html",
            Mode::CustomZig => "custom-zig",
        }
    }

    fn apply(self, chunker: CodeChunker) -> CodeChunker {
        match self {
            Mode::Auto => chunker.language(Language::Auto),
            Mode::Rust => chunker.language(Language::Rust),
            Mode::Python => chunker.language(Language::Python),
            Mode::Markdown => chunker.language(Language::Markdown),
            Mode::Html => chunker.language(Language::Html),
            Mode::CustomZig => chunker.spec(
                LanguageSpec::brace("zig")
                    .line_comments(["//"])
                    .no_block_comment()
                    .attach_prefixes(["///", "//!"]),
            ),
        }
    }
}

struct Case<'a> {
    chunk_size: usize,
    overlap: usize,
    chunker: &'a mut CodeChunker,
    counter: &'a mut Tokenizer,
    fresh: &'a dyn Fn() -> CodeChunker,
    other: &'a mut Option<CodeChunker>,
    corpus: &'a [String],
}

fn every_case(rule: &str, mut check: impl FnMut(&str, &[Chunk], Case) -> Verdict) {
    let corpus = code_corpus();
    let mut failures = Vec::new();
    for (name, make) in common::tokenizers() {
        let mut counter = make();
        for mode in Mode::ALL {
            let overlaps: &[Overlap] = match mode {
                Mode::Auto => &OVERLAPS,
                _ => &[Overlap::Tokens(0)],
            };
            for &overlap in overlaps {
                for chunk_size in CHUNK_SIZES {
                    let tokens = match overlap {
                        Overlap::Tokens(n) => n,
                        Overlap::Fraction(f) => (f * chunk_size as f64) as usize,
                    };
                    let fresh = || {
                        mode.apply(
                            CodeChunker::new(make())
                                .chunk_size(chunk_size)
                                .chunk_overlap(overlap),
                        )
                    };
                    let mut chunker = fresh();
                    let mut other = None;
                    for (i, text) in corpus.iter().enumerate() {
                        let chunks = chunker.chunk(text).unwrap_or_else(|e| {
                            panic!(
                                "{name} mode={} chunk_size={chunk_size} corpus[{i}] failed: {e}",
                                mode.name()
                            )
                        });
                        if let Err(why) = check(
                            text,
                            &chunks,
                            Case {
                                chunk_size,
                                overlap: tokens,
                                chunker: &mut chunker,
                                counter: &mut counter,
                                fresh: &fresh,
                                other: &mut other,
                                corpus: &corpus,
                            },
                        ) {
                            failures.push(format!(
                                "{name} mode={} chunk_size={chunk_size} overlap={tokens} corpus[{i}]: {why}",
                                mode.name()
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{rule} broke in {} case(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn rule_1_chunks_rebuild_the_source() {
    every_case("rule 1", |text, chunks, case| match case.overlap {
        0 => common::rebuilds_source(text, chunks),
        _ => Ok(()),
    });
}

#[test]
fn rule_2_offsets_slice_the_source() {
    every_case("rule 2", |text, chunks, case| match case.overlap {
        0 => common::offsets_slice_source(text, chunks),
        n => common::overlaps_slice_source(text, chunks, case.counter, n),
    });
}

#[test]
fn rule_3_token_counts_are_exact_and_fit() {
    every_case("rule 3", |_, chunks, case| {
        common::token_counts_exact(chunks, case.counter, case.chunk_size)
    });
}

#[test]
fn rule_4_same_input_gives_same_chunks() {
    every_case("rule 4", |text, chunks, case| {
        common::same_chunks(chunks, &case.chunker.chunk(text).unwrap())?;
        let other = case.other.get_or_insert_with(|| {
            let mut other = (case.fresh)();
            for text in case.corpus.iter().rev() {
                other.chunk(text).unwrap();
            }
            other
        });
        common::same_chunks(chunks, &other.chunk(text).unwrap())
    });
}

#[test]
fn rule_5_no_dropped_chars_or_split_codepoints() {
    every_case("rule 5", |text, chunks, case| match case.overlap {
        0 => common::keeps_every_char(text, chunks),
        _ => {
            let edges = chunks.iter().flat_map(|c| [c.start, c.end]);
            match edges.into_iter().find(|&at| !text.is_char_boundary(at)) {
                Some(at) => Err(format!("a chunk edge at byte {at} is inside a codepoint")),
                None => Ok(()),
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Semantic / per-language behavior tests
// ---------------------------------------------------------------------------

#[test]
fn python_keeps_decorators_and_splits_oversized_class_by_methods() {
    let mut chunker = CodeChunker::new(Tokenizer::characters())
        .language(Language::Python)
        .chunk_size(180);
    let chunks = chunker.chunk_with_context(PYTHON_SAMPLE).unwrap();
    assert!(
        chunks.len() >= 3,
        "expected multiple chunks, got {}",
        chunks.len()
    );

    // `@staticmethod` and `# Helper comment` stay attached to `def helper`.
    let helper_chunk = chunks
        .iter()
        .find(|c| c.chunk.text.contains("def helper"))
        .expect("helper function chunk");
    assert!(
        helper_chunk.chunk.text.contains("@staticmethod"),
        "decorator should stay attached to def helper: {:?}",
        helper_chunk.chunk.text
    );
    assert!(
        helper_chunk.chunk.text.contains("# Helper comment"),
        "leading comment should stay attached to def helper: {:?}",
        helper_chunk.chunk.text
    );

    // Oversized class splits cleanly between methods and records class header context.
    let login_chunk = chunks
        .iter()
        .find(|c| c.chunk.text.contains("def login"))
        .expect("login method chunk");
    assert!(
        login_chunk
            .context
            .iter()
            .any(|h| h.contains("class AuthService:")),
        "expected class AuthService context on split method chunk, got {:?}",
        login_chunk.context
    );
}

#[test]
fn rust_handles_raw_strings_lifetimes_nested_comments_and_impl_context() {
    let mut chunker = CodeChunker::new(Tokenizer::characters())
        .language(Language::Rust)
        .chunk_size(240);
    let chunks = chunker.chunk_with_context(RUST_SAMPLE).unwrap();
    assert!(chunks.len() >= 2);

    // Doc comment and #[derive] stay attached to `pub struct Parser`.
    let struct_chunk = chunks
        .iter()
        .find(|c| c.chunk.text.contains("pub struct Parser"))
        .expect("struct chunk");
    assert!(struct_chunk.chunk.text.contains("#[derive(Debug, Clone)]"));
    assert!(
        struct_chunk
            .chunk
            .text
            .contains("/// Configuration for the parser.")
    );

    // Raw string with fake `fn fake() { }` stays intact inside `pub fn new`.
    let new_chunk = chunks
        .iter()
        .find(|c| c.chunk.text.contains("pub fn new"))
        .expect("new method chunk");
    assert!(
        new_chunk
            .chunk
            .text
            .contains(r##"r#"fn fake() { let x = "}"; }"#"##)
    );
    assert!(
        new_chunk
            .context
            .iter()
            .any(|h| h.contains("impl<'a> Parser<'a>")),
        "expected impl context on split method, got {:?}",
        new_chunk.context
    );
}

#[test]
fn typescript_keeps_jsdoc_and_template_literal_intact() {
    let mut chunker = CodeChunker::new(Tokenizer::characters())
        .language(Language::TypeScript)
        .chunk_size(180);
    let chunks = chunker.chunk(TS_SAMPLE).unwrap();
    let greet = chunks
        .iter()
        .find(|c| c.text.contains("export function greet"))
        .expect("greet chunk");
    assert!(greet.text.contains("Formats a greeting message."));
    assert!(greet.text.contains("const tpl = `hello { ${name} }`;"));
}

#[test]
fn markdown_ignores_hashes_in_fenced_code_blocks() {
    let mut chunker = CodeChunker::new(Tokenizer::characters())
        .language(Language::Markdown)
        .chunk_size(120);
    let chunks = chunker.chunk_with_context(MARKDOWN_SAMPLE).unwrap();
    let fence_chunk = chunks
        .iter()
        .find(|c| c.chunk.text.contains("def install():"))
        .expect("fenced code chunk");
    assert!(
        fence_chunk
            .chunk
            .text
            .contains("# This is a Python comment"),
        "comment inside code fence must not split the fence: {:?}",
        fence_chunk.chunk.text
    );
    let linux_chunk = chunks
        .iter()
        .find(|c| c.chunk.text.contains("### Linux"))
        .expect("linux subsection");
    assert!(
        linux_chunk
            .context
            .iter()
            .any(|h| h.contains("## Installation")),
        "expected parent heading context, got {:?}",
        linux_chunk.context
    );
}

#[test]
fn html_attaches_comments_and_splits_oversized_section() {
    let mut chunker = CodeChunker::new(Tokenizer::characters())
        .language(Language::Html)
        .chunk_size(120);
    let chunks = chunker.chunk_with_context(HTML_SAMPLE).unwrap();
    let hero = chunks
        .iter()
        .find(|c| c.chunk.text.contains("<section class=\"hero\">"))
        .expect("hero chunk");
    assert!(hero.chunk.text.contains("<!-- Hero section -->"));
}

#[test]
fn custom_language_spec_works_for_zig() {
    let zig_code = r#"const std = @import("std");

/// Adds two numbers.
pub fn add(a: i32, b: i32) i32 {
    return a + b;
}

/// Multiplies two numbers.
pub fn mul(a: i32, b: i32) i32 {
    return a * b;
}
"#;
    let spec = LanguageSpec::brace("zig")
        .line_comments(["//"])
        .no_block_comment()
        .attach_prefixes(["///", "//!"])
        .import_prefixes(["const std = @import"]);
    let mut chunker = CodeChunker::new(Tokenizer::characters())
        .spec(spec)
        .chunk_size(90);
    let chunks = chunker.chunk(zig_code).unwrap();
    assert!(chunks.len() >= 2);
    let add = chunks
        .iter()
        .find(|c| c.text.contains("pub fn add"))
        .unwrap();
    assert!(add.text.contains("/// Adds two numbers."));
    assert_eq!(chunks.iter().map(|c| c.text).collect::<String>(), zig_code);
}

#[test]
fn auto_detection_recognizes_languages() {
    assert_eq!(Language::detect(PYTHON_SAMPLE), Language::Python);
    assert_eq!(Language::detect(RUST_SAMPLE), Language::Rust);
    assert_eq!(Language::detect(TS_SAMPLE), Language::TypeScript);
    assert_eq!(Language::detect(GO_SAMPLE), Language::Go);
    assert_eq!(Language::detect(MARKDOWN_SAMPLE), Language::Markdown);
    assert_eq!(Language::detect(HTML_SAMPLE), Language::Html);
    assert_eq!(
        Language::detect("#!/usr/bin/env python3\nprint('hi')\n"),
        Language::Python
    );
}

#[test]
fn from_name_aliases() {
    assert_eq!(Language::from_name("py"), Some(Language::Python));
    assert_eq!(Language::from_name("TSX"), Some(Language::TypeScript));
    assert_eq!(Language::from_name("rs"), Some(Language::Rust));
    assert_eq!(Language::from_name("c++"), Some(Language::Cpp));
    assert_eq!(Language::from_name("c#"), Some(Language::CSharp));
    assert_eq!(Language::from_name("md"), Some(Language::Markdown));
    assert_eq!(Language::from_name("auto"), Some(Language::Auto));
    assert_eq!(Language::from_name("unknown-lang"), None);
}

#[test]
fn calibration_does_not_change_output() {
    let mut plain = CodeChunker::new(Tokenizer::characters())
        .language(Language::Rust)
        .chunk_size(120);
    let mut cal = CodeChunker::new(Tokenizer::characters())
        .language(Language::Rust)
        .chunk_size(120)
        .calibrate(RUST_SAMPLE)
        .unwrap();
    assert_eq!(
        plain.chunk(RUST_SAMPLE).unwrap(),
        cal.chunk(RUST_SAMPLE).unwrap()
    );
}

#[test]
fn no_dangling_headers_or_lone_closing_braces_on_real_rust_file() {
    let src = include_str!("../src/recursive.rs");
    let mut chunker = CodeChunker::new(Tokenizer::characters())
        .language(Language::Rust)
        .chunk_size(1200);
    let chunks = chunker.chunk_with_context(src).unwrap();
    assert!(chunks.len() >= 5);
    for (i, c) in chunks.iter().enumerate() {
        let last_non_empty = c
            .chunk
            .text
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .trim();
        assert!(
            !last_non_empty.starts_with("impl ") && !last_non_empty.starts_with("pub fn "),
            "chunk[{i}] ended with a dangling header: {last_non_empty:?}"
        );
        assert_ne!(
            c.chunk.text.trim(),
            "}",
            "chunk[{i}] should not be a lone closing brace"
        );
    }
}

#[test]
fn empty_and_invalid_config() {
    let mut c = CodeChunker::new(Tokenizer::characters()).chunk_size(64);
    assert!(c.chunk("").unwrap().is_empty());

    let mut zero = CodeChunker::new(Tokenizer::characters()).chunk_size(0);
    assert!(zero.chunk("fn main() {}").is_err());

    let mut bad_overlap = CodeChunker::new(Tokenizer::characters())
        .chunk_size(10)
        .chunk_overlap(Overlap::Tokens(10));
    assert!(bad_overlap.chunk("fn main() {}").is_err());
}

#[test]
fn code_chunks_report_exact_line_numbers() {
    let src = "def first():\n    return 1\n\ndef second():\n    return 2\n";
    // Single-chunk fast path
    let mut big = CodeChunker::new(Tokenizer::characters())
        .language(Language::Python)
        .chunk_size(512);
    let single = big.chunk_with_context(src).unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].start_line, 1);
    assert_eq!(single[0].end_line, 5);

    // Multi-chunk split path
    let mut small = CodeChunker::new(Tokenizer::characters())
        .language(Language::Python)
        .chunk_size(30);
    let chunks = small.chunk_with_context(src).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].start_line, 1);
    assert_eq!(chunks[0].end_line, 3);
    assert_eq!(chunks[1].start_line, 4);
    assert_eq!(chunks[1].end_line, 5);

    // Verify invariants on a real Rust source file
    let rs = include_str!("../src/recursive.rs");
    let total_lines = rs.lines().count();
    let mut rs_chunker = CodeChunker::new(Tokenizer::characters())
        .language(Language::Rust)
        .chunk_size(600);
    let rs_chunks = rs_chunker.chunk_with_context(rs).unwrap();
    assert_eq!(rs_chunks.first().unwrap().start_line, 1);
    assert_eq!(rs_chunks.last().unwrap().end_line, total_lines);
    for c in &rs_chunks {
        assert!(c.start_line >= 1);
        assert!(c.start_line <= c.end_line);
        assert!(c.end_line <= total_lines);
    }
}
