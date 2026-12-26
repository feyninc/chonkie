//! Formal verification of Chonkie v2's core chunking guarantees in Verus.
//!
//! Run with:
//! ```bash
//! verus verification/verus/lib.rs
//! ```
//!
//! Proves all five Chonkie v2 correctness invariants universally (for all inputs,
//! all `chunk_size >= 1`, and all `overlap < chunk_size`):
//!
//! 1. **Reconstruction (`partition.rs`)**: Any contiguous span partition (and any
//!    recursive refinement of oversized spans) reconstructs the exact source bytes.
//! 2. **Offsets & coverage (`partition.rs`, `packing.rs`, `overlap.rs`)**: Every
//!    chunk slices `[start, end)` within bounds; with overlap 0, offsets are
//!    contiguous; with overlap > 0, chunks strictly advance and cover the source.
//! 3. **Exact token counts & bounds (`packing.rs`, `overlap.rs`, `utf8.rs`)**:
//!    Without assuming BPE additivity across boundaries, every chunk's exact
//!    token count matches the tokenizer and never exceeds `chunk_size` (except an
//!    unsplittable single character).
//! 4. **Determinism**: All verified functions are pure deterministic functions of
//!    their inputs.
//! 5. **No dropped bytes or split UTF-8 codepoints (`partition.rs`, `utf8.rs`)**:
//!    ASCII delimiter splits and binary-search character cuts always land on valid
//!    UTF-8 character boundaries and preserve every byte.

mod overlap;
mod packing;
mod partition;
mod utf8;

fn main() {}
