# Formal Verification (Verus)

Chonkie's core chunking kernel lives directly inside [`crates/chonkie/src/verified/`](../crates/chonkie/src/verified/mod.rs) and is formally verified with [Verus](https://github.com/verus-lang/verus) (SMT-backed verification for Rust, powered by Z3).

Because the verified functions use Verus's `#[cfg_attr(verus_keep_ghost, verus_spec(...))]` hybrid attribute style:
- **Zero drift**: `TokenChunker`, `SentenceChunker`, and `CodeChunker` execute these exact verified functions at runtime.
- **Zero extra dependencies**: under standard `cargo build`, `verus_keep_ghost` is unset, so every proof and specification is erased before compilation with zero runtime overhead and no crates.io publishing blockers.
- **CI-enforced**: GitHub Actions runs `verus --crate-type=lib crates/chonkie/src/verified/mod.rs` on every push to `v2` and every PR.

## What is Proven (`43 verified, 0 errors`)

| Module | Verified Production Functions & Theorems | Guarantees Covered |
| --- | --- | --- |
| [`partition.rs`](../crates/chonkie/src/verified/partition.rs) | `is_contiguous_partition`, `lemma_partition_bounds`, `lemma_partition_reconstructs_source`, `lemma_concat_partitions`, `split_at_cuts` | **Rules 1, 2 & 5**: contiguous spans cover `[lo, hi)` with no gaps/overlaps; concatenating slices reconstructs `source[lo..hi]` byte-for-byte; recursive refinement preserves partition invariants; ordered delimiter cuts produce a valid partition. |
| [`packing.rs`](../crates/chonkie/src/verified/packing.rs) | `ExactTokenizer`, `pack_no_overlap`, `lemma_unit_range_ordered`, `lemma_unit_ends_unique` | **Rules 1, 2 & 3 + CodeChunker quality**: greedy packing terminates, preserves exact contiguous partitions, and recounts joined slices so `token_count` is exact and `<= chunk_size` even under non-additive BPE merges. Also proves no non-final multi-unit chunk ends with a dangling `is_header` unit. |
| [`overlap.rs`](../crates/chonkie/src/verified/overlap.rs) | `resolve_overlap`, `token_windows`, `pack_with_overlap` | **Rules 2 & 3 + Termination**: rejects `chunk_size == 0` and `overlap >= chunk_size`; `TokenChunker` windows strictly advance, terminate, stay within `chunk_size`, cover `[0, total_tokens)`, and repeat at most `overlap` tokens; unit-based overlap packing (`SentenceChunker`, `CodeChunker`) terminates even when overlap is large (verifying the `final_j <= prev_end` progress guard) and bounds repeated tails by `overlap`. |
| [`utf8.rs`](../crates/chonkie/src/verified/utf8.rs) | `is_utf8_char_boundary`, `lemma_ascii_delim_preserves_utf8`, `cut_chars_verified` | **Rules 3 & 5**: bit-vector proof that splitting before or after any ASCII delimiter (`< 0x80`) never splits a UTF-8 codepoint; binary-search character cutting terminates, stays strictly on valid UTF-8 character boundaries, preserves contiguous partitioning, and respects `chunk_size` whenever a single character fits. |

## Trusted Computing Base

What remains outside Verus and is tested via `cargo test` (including CI against real Hugging Face `gpt2`, `bert`, and `cl100k` tokenizers):
- `tokie` tokenizer execution (`SliceCounter` adapter).
- Per-language code scanners and sentence-boundary heuristics (`crates/chonkie/tests/`).

## Running Locally

Install a Verus release from [verus-lang/verus/releases](https://github.com/verus-lang/verus/releases), then run:

```bash
verus --crate-type=lib crates/chonkie/src/verified/mod.rs
```

Expected output:

```text
verification results:: 43 verified, 0 errors
```
