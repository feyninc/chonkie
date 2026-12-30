# 🦛 How the code chunker works

The code chunker splits source files along real structural boundaries — functions, methods, classes, structs, impls, modules, Markdown sections, and HTML blocks — with zero parser-grammar dependencies. Every chunk is an exact zero-copy slice of the input with an exact `token_count`.

## 🧠 Per-language structural scanning

Bundling tree-sitter C grammars for a dozen languages adds 5–15 MB of parse tables, which blows v2's <1 MB binary budget. Instead, `CodeChunker` ships a fast, single-pass, string- and comment-aware structural scanner parameterized by a declarative `LanguageSpec`:

- **12 built-in languages** (matching v1's per-language experimental registry): `Python`, `TypeScript`, `JavaScript`, `Rust`, `Go`, `Java`, `C`, `Cpp`, `CSharp`, `Html`, `Css`, and `Markdown`, plus `Language::from_name` for common names and file extensions.
- **Zero-dep `Language::Auto`**: detects the language from shebangs and syntax signatures in microseconds (no ML model).
- **Custom languages (`LanguageSpec`)**: define your own language via `LanguageSpec::brace("zig")` or `LanguageSpec::indent(...)` with custom line/block comments, string quotes, triple/raw strings, decorator/attribute attach prefixes, and import prefixes — no C grammar compilation required.

Every language follows the same semantic rules:

1. **String & comment awareness**: tracks line comments, block comments (including Rust nested `/* /* */ */`), single/double/backtick quotes with escapes, triple quotes (`"""`, `'''`), Rust raw strings (`r#"..."#`), Rust lifetimes (`'a` vs `'x'`), Markdown fenced code blocks (`` ``` `` / `~~~`), and HTML comments (`<!-- -->`). Braces or `#` headings inside literals never cause bogus splits.
2. **Comments & decorators stay attached**: leading comments, doc comments, `@decorators`, and `#[attributes]` stay glued to the declaration right below them instead of stranding at the end of the previous chunk.
3. **Imports group together**: consecutive `import`, `from`, `use`, `#include`, and `using` lines merge into a single unit.
4. **Whole functions & smart container splitting**: functions and methods stay intact whenever they fit `chunk_size`. When a container (`class`, `impl`, `trait`, `mod`, `namespace`, Markdown heading section, HTML block) exceeds `chunk_size`, `CodeChunker` recurses into its body and splits cleanly between its methods/members.
5. **Guaranteed size bound**: any single oversized function or block falls back to blank-line paragraphs, then single lines, then spaces, then character boundaries so `token_count <= chunk_size` always holds.

## 🧭 Zero-copy scope context (`chunk_with_context`)

In v1's experimental code chunker, `add_split_context` mutated chunk text by prepending class headers and `...` breadcrumbs — which broke exact byte offsets and source reconstruction.

In v2:
- `CodeChunker::chunk(text)` returns `Vec<Chunk<'a>>` with exact zero-copy slices (`&text[start..end] == chunk.text`) and optional `Overlap`.
- `CodeChunker::chunk_with_context(text)` returns `Vec<CodeChunk<'a>>`, pairing each exact `Chunk<'a>` with `context: Vec<&'a str>` — the enclosing class, `impl`, module, heading, or tag headers borrowed straight from `text`. Callers that want breadcrumb headers for RAG/embeddings can format them without corrupting offsets.

## 🔀 Differences from 1.7

- **Zero external parser/ML dependencies.** 1.7 pulled in `tree-sitter-language-pack` and `magika`; v2 runs a tiny pure-Rust scanner in the core (an opt-in `tree-sitter` feature is planned separately if full AST queries are needed).
- **Custom languages without compiling grammars.** Any language can be added at runtime with `LanguageSpec`.
- **No text mutation.** Scope headers are returned out-of-band in `CodeChunk::context` instead of rewritten into `chunk.text`, preserving all five v2 guarantees.
- **Exact `token_count <= chunk_size` and optional `Overlap`.** Oversized blocks always split cleanly down to the budget.

## ✅ How the guarantees are tested

`crates/chonkie/tests/code.rs` runs the shared five-rule harness ([how it works](recursive.md#-how-the-guarantees-are-tested)) across every tokenizer, chunk sizes 1, 2, 16, 64, and 512, overlap `0` and `Fraction(0.25)`, the full edge/random corpus plus multi-language samples (Python, Rust, TypeScript, Go, Markdown, HTML), across `Auto`, `Rust`, `Python`, `Markdown`, `Html`, and a custom Zig `LanguageSpec`. Dedicated tests verify decorator/comment attachment, oversized class/impl method splitting with `context`, Rust raw strings/lifetimes/nested comments, TypeScript template literals, Markdown code-fence `#` protection, HTML comments, auto-detection, `from_name` aliases, calibration invariance, and invalid config rejection.
