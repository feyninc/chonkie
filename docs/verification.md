# Formal Verification (Verus)

Chonkie's core chunking invariants are formally verified with [Verus](https://github.com/verus-lang/verus) (SMT-backed verification for Rust, powered by Z3) under [`verification/verus/`](../verification/verus/lib.rs).

Unlike unit or property tests — which check specific inputs — Verus proves that these properties hold for **all** possible inputs, **all** byte sequences, **all** valid `chunk_size` / `overlap` configurations, and **all** deterministic (including non-additive BPE) tokenizers.

## What is Proven (`41 verified, 0 errors`)

| Module | Verified Functions & Theorems | Guarantees Covered |
| --- | --- | --- |
| [`partition.rs`](../verification/verus/partition.rs) | `is_contiguous_partition`, `lemma_partition_bounds`, `lemma_partition_reconstructs_source`, `lemma_concat_partitions`, `split_at_cuts` | **Rules 1, 2 & 5**: contiguous spans cover `[lo, hi)` with no gaps/overlaps; concatenating slices reconstructs `source[lo..hi]` byte-for-byte; recursive refinement preserves partition invariants; ordered delimiter cuts produce a valid partition. |
| [`packing.rs`](../verification/verus/packing.rs) | `ExactTokenizer`, `pack_no_overlap`, `lemma_unit_range_ordered`, `lemma_unit_ends_unique` | **Rules 1, 2 & 3 + CodeChunker quality**: greedy packing terminates, preserves exact contiguous partitions, and recounts joined slices so `token_count` is exact and `<= chunk_size` even under non-additive BPE merges. Also proves no non-final multi-unit chunk ends with a dangling `is_header` unit. |
| [`overlap.rs`](../verification/verus/overlap.rs) | `resolve_overlap`, `token_windows`, `pack_with_overlap` | **Rules 2 & 3 + Termination**: rejects `chunk_size == 0` and `overlap >= chunk_size`; `TokenChunker` windows strictly advance, terminate, stay within `chunk_size`, cover `[0, total_tokens)`, and repeat at most `overlap` tokens; unit-based overlap packing (`SentenceChunker`, `CodeChunker`) terminates even when overlap is large (verifying the `final_j <= prev_end` progress guard) and bounds repeated tails by `overlap`. |
| [`utf8.rs`](../verification/verus/utf8.rs) | `is_utf8_char_boundary`, `lemma_ascii_delim_preserves_utf8`, `cut_chars_verified` | **Rules 3 & 5**: bit-vector proof that splitting before or after any ASCII delimiter (`< 0x80`) never splits a UTF-8 codepoint; binary-search character cutting terminates, stays strictly on valid UTF-8 character boundaries, preserves contiguous partitioning, and respects `chunk_size` whenever a single character fits. |

## Scope & Trusted Computing Base

The Verus suite verifies standalone executable Rust models of Chonkie's core algorithms (`partition`, `packing`, `overlap`, `utf8`) so that `crates/chonkie` stays zero-dependency and compiles with standard stable `rustc`.

What remains outside Verus and is covered by `cargo test`:
- `tokie` tokenizer execution (tested across `characters`, GPT-2, BERT, and `cl100k`).
- Per-language code scanners and sentence-boundary heuristics (tested against the 5-rule harness and real source files in `crates/chonkie/tests/`).

## Running Locally

Install a Verus release from [verus-lang/verus/releases](https://github.com/verus-lang/verus/releases), then run:

```bash
verus verification/verus/lib.rs
```

Expected output:

```text
verification results:: 41 verified, 0 errors
```
