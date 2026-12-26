//! Rule 3 & Rule 5: UTF-8 character boundary preservation and verified
//! binary-search character cutting (`cut_chars`).

use crate::packing::{chunk_spans, ExactTokenizer, VerifiedChunk};
use crate::partition::{is_contiguous_partition, lemma_concat_partitions, Span};
use vstd::prelude::*;

verus! {

/// In valid UTF-8, a byte is a continuation byte iff its top two bits are `10`
/// (`0x80..=0xBF`). Every index `pos` is a valid char boundary iff `pos == 0`,
/// `pos == len`, or `bytes[pos]` is NOT a continuation byte.
pub open spec fn is_utf8_char_boundary(bytes: Seq<u8>, pos: int) -> bool {
    0 <= pos <= bytes.len()
        && (pos == 0 || pos == bytes.len() || (bytes[pos] & 0xC0u8) != 0x80u8)
}

/// A UTF-8 string is well-formed (in particular, no ASCII byte `< 0x80` can
/// ever be followed by a continuation byte `0x80..=0xBF`).
pub open spec fn is_valid_utf8_boundaries(bytes: Seq<u8>) -> bool {
    forall|i: int|
        0 <= i < bytes.len() - 1 && (#[trigger] bytes[i]) < 0x80u8 ==> (bytes[i + 1] & 0xC0u8)
            != 0x80u8
}

/// **Theorem (Rule 5 — ASCII Delimiters Never Split UTF-8 Codepoints):**
/// If `bytes[i]` is an ASCII byte (`< 0x80`, such as `\n`, ` `, `.`, `{`, `}`),
/// then BOTH `i` (`Include::Next`) and `i + 1` (`Include::Prev`) are valid
/// UTF-8 character boundaries!
pub proof fn lemma_ascii_delim_preserves_utf8(bytes: Seq<u8>, i: int)
    requires
        is_valid_utf8_boundaries(bytes),
        0 <= i < bytes.len(),
        bytes[i] < 0x80u8,
    ensures
        is_utf8_char_boundary(bytes, i),
        is_utf8_char_boundary(bytes, i + 1),
{
    let b = bytes[i];
    assert((b & 0xC0u8) != 0x80u8) by (bit_vector)
        requires
            b < 0x80u8,
    ;
}

/// Verified binary-search character cutter, mirroring `SentenceChunker::cut_chars`
/// and `CodeChunker::cut_chars`.
///
/// Given a strictly increasing array of valid UTF-8 character boundaries
/// `pos[0] < pos[1] < ... < pos[m]` covering `[pos[0], pos[m])`:
/// - Every emitted chunk starts and ends on a boundary in `pos` (Rule 5).
/// - Emitted chunks form an exact contiguous partition of `[pos[0], pos[m])` (Rules 1 & 2).
/// - Every chunk's `token_count` is exact, and `<= chunk_size` whenever a single
///   character fits `chunk_size` (Rule 3).
pub fn cut_chars_verified<T: ExactTokenizer>(
    pos: &Vec<usize>,
    tok: &T,
    chunk_size: usize,
) -> (chunks: Vec<VerifiedChunk>)
    requires
        chunk_size >= 1,
        pos@.len() >= 2,
        forall|k: int| 0 <= k < pos@.len() - 1 ==> (#[trigger] pos@[k]) < pos@[k + 1],
    ensures
        is_contiguous_partition(
            chunk_spans(chunks@),
            pos@[0] as int,
            pos@[pos@.len() - 1] as int,
        ),
        forall|k: int|
            0 <= k < chunks@.len() ==> {
                let c = #[trigger] chunks@[k];
                &&& c.token_count as nat == tok.spec_count(c.start as int, c.end as int)
                &&& (exists|a: int, b: int|
                    0 <= a < b < pos@.len() && c.start == pos@[a] && c.end == pos@[b]
                        && (c.token_count <= chunk_size || b == a + 1))
            },
{
    let mut chunks: Vec<VerifiedChunk> = Vec::new();
    let lo = pos[0];
    let hi = pos[pos.len() - 1];
    let mut i: usize = 0;

    while i + 1 < pos.len()
        invariant
            chunk_size >= 1,
            pos@.len() >= 2,
            lo == pos@[0],
            hi == pos@[pos@.len() - 1],
            0 <= i < pos.len(),
            forall|k: int| 0 <= k < pos@.len() - 1 ==> (#[trigger] pos@[k]) < pos@[k + 1],
            is_contiguous_partition(chunk_spans(chunks@), lo as int, pos@[i as int] as int),
            forall|k: int|
                0 <= k < chunks@.len() ==> {
                    let c = #[trigger] chunks@[k];
                    &&& c.token_count as nat == tok.spec_count(c.start as int, c.end as int)
                    &&& (exists|a: int, b: int|
                        0 <= a < b < pos@.len() && c.start == pos@[a] && c.end == pos@[b]
                            && (c.token_count <= chunk_size || b == a + 1))
                },
        decreases pos.len() - 1 - i,
    {
        let mut left: usize = i + 1;
        let mut right: usize = pos.len() - 1;
        let mut best: usize = i + 1;

        while left < right
            invariant
                i + 1 <= left <= right < pos.len(),
                i + 1 <= best <= left,
                forall|k: int| 0 <= k < pos@.len() - 1 ==> (#[trigger] pos@[k]) < pos@[k + 1],
                best == i + 1 || tok.spec_count(pos@[i as int] as int, pos@[best as int] as int)
                    <= chunk_size as nat,
            decreases right - left,
        {
            let mid = left + (right - left + 1) / 2;
            proof {
                lemma_pos_strict(pos@, i as int, mid as int);
            }
            if tok.count(pos[i], pos[mid]) <= chunk_size {
                best = mid;
                left = mid;
            } else {
                right = mid - 1;
            }
        }

        proof {
            lemma_pos_strict(pos@, i as int, best as int);
        }
        let s = pos[i];
        let e = pos[best];
        let exact_count = tok.count(s, e);
        let ghost prev_spans = chunk_spans(chunks@);

        chunks.push(VerifiedChunk {
            start: s,
            end: e,
            token_count: exact_count,
        });

        proof {
            lemma_pos_le(pos@, 0, i as int);
            let tail = seq![Span { start: s, end: e }];
            assert(chunk_spans(chunks@) =~= prev_spans + tail);
            lemma_concat_partitions(prev_spans, tail, lo as int, s as int, e as int);
            let last_idx = chunks@.len() - 1;
            assert(chunks@[last_idx].start == pos@[i as int]
                && chunks@[last_idx].end == pos@[best as int]);
        }

        i = best;
    }

    chunks
}

proof fn lemma_pos_strict(pos: Seq<usize>, a: int, b: int)
    requires
        0 <= a < b < pos.len(),
        forall|k: int| 0 <= k < pos.len() - 1 ==> (#[trigger] pos[k]) < pos[k + 1],
    ensures
        pos[a] < pos[b],
    decreases b - a,
{
    if b > a + 1 {
        lemma_pos_strict(pos, a, b - 1);
    }
}

proof fn lemma_pos_le(pos: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b < pos.len(),
        forall|k: int| 0 <= k < pos.len() - 1 ==> (#[trigger] pos[k]) < pos[k + 1],
    ensures
        pos[a] <= pos[b],
    decreases b - a,
{
    if a < b {
        lemma_pos_strict(pos, a, b);
    }
}

} // verus!
