//! Rules 3 & 5: UTF-8 character boundary preservation and verified
//! binary-search character cutting (`cut_chars_verified`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::packing::chunk_spans;
use super::packing::{ExactTokenizer, VerifiedChunk};
#[cfg(verus_keep_ghost)]
use super::partition::{Span, is_contiguous_partition, lemma_concat_partitions};

#[cfg(verus_keep_ghost)]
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
/// UTF-8 character boundaries.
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

proof fn lemma_pos_ordered(pos: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b < pos.len(),
        forall|k: int| 0 <= k < pos.len() - 1 ==> (#[trigger] pos[k]) < pos[k + 1],
    ensures
        a == b ==> pos[a] == pos[b],
        a < b ==> pos[a] < pos[b],
    decreases b - a,
{
    if a < b {
        lemma_pos_ordered(pos, a, b - 1);
    }
}

} // verus!

/// Verified binary-search character cutter, called by `SentenceChunker::cut_chars`
/// and `CodeChunker::cut_chars`.
///
/// Given a strictly increasing slice of valid UTF-8 character boundaries
/// `pos[0] < pos[1] < ... < pos[m]` covering `[pos[0], pos[m])`:
/// - Every emitted chunk starts and ends on a boundary in `pos` (Rule 5).
/// - Emitted chunks form an exact contiguous partition of `[pos[0], pos[m])` (Rules 1 & 2).
/// - Every chunk's `token_count` is exact, and `<= chunk_size` whenever a single
///   character fits `chunk_size` (Rule 3).
#[cfg_attr(verus_keep_ghost, verus_spec(chunks =>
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
                &&& (#[trigger] chunks@[k]).token_count as nat == tok.spec_count(
                    chunks@[k].start as int,
                    chunks@[k].end as int,
                )
                &&& exists|a: int, b: int|
                    0 <= a < b < pos@.len()
                        && chunks@[k].start == pos@[a]
                        && chunks@[k].end == pos@[b]
                        && (chunks@[k].token_count <= chunk_size || b == a + 1)
            },
))]
pub fn cut_chars_verified<T: ExactTokenizer>(
    pos: &[usize],
    tok: &T,
    chunk_size: usize,
) -> Vec<VerifiedChunk> {
    let mut chunks: Vec<VerifiedChunk> = Vec::new();
    let n = pos.len() - 1;
    let mut i: usize = 0;

    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_pos_ordered(pos@, 0, n as int);
    }

    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            chunk_size >= 1,
            pos@.len() >= 2,
            n == pos@.len() - 1,
            0 <= i <= n,
            forall|k: int| 0 <= k < pos@.len() - 1 ==> (#[trigger] pos@[k]) < pos@[k + 1],
            is_contiguous_partition(
                chunk_spans(chunks@),
                pos@[0] as int,
                pos@[i as int] as int,
            ),
            forall|k: int|
                0 <= k < chunks@.len() ==> {
                    &&& (#[trigger] chunks@[k]).token_count as nat == tok.spec_count(
                        chunks@[k].start as int,
                        chunks@[k].end as int,
                    )
                    &&& exists|a: int, b: int|
                        0 <= a < b < pos@.len()
                            && chunks@[k].start == pos@[a]
                            && chunks@[k].end == pos@[b]
                            && (chunks@[k].token_count <= chunk_size || b == a + 1)
                },
        decreases n - i,
    ))]
    while i < n {
        let mut lo = i + 1;
        let mut hi = n;
        let mut best = i + 1;

        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= i < n,
                n == pos@.len() - 1,
                i + 1 <= lo,
                hi <= n,
                lo <= hi + 1,
                i + 1 <= best <= n,
                best > i + 1 ==> tok.spec_count(pos@[i as int] as int, pos@[best as int] as int)
                    <= chunk_size as nat,
                forall|k: int| 0 <= k < pos@.len() - 1 ==> (#[trigger] pos@[k]) < pos@[k + 1],
            decreases hi + 1 - lo,
        ))]
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_pos_ordered(pos@, i as int, mid as int);
            }
            let c = tok.count(pos[i], pos[mid]);
            if c <= chunk_size {
                best = mid;
                lo = mid + 1;
            } else {
                if mid == 0 {
                    break;
                }
                hi = mid - 1;
            }
        }

        let s = pos[i];
        let e = pos[best];
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_pos_ordered(pos@, 0, i as int);
            lemma_pos_ordered(pos@, i as int, best as int);
        }
        let exact_count = tok.count(s, e);

        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost prev_spans = chunk_spans(chunks@);
        }
        chunks.push(VerifiedChunk {
            start: s,
            end: e,
            token_count: exact_count,
        });

        #[cfg(verus_keep_ghost)]
        proof! {
            let tail = seq![Span { start: s, end: e }];
            assert(chunk_spans(chunks@) =~= prev_spans + tail);
            lemma_concat_partitions(prev_spans, tail, pos@[0] as int, s as int, e as int);
            assert(0 <= i as int && (i as int) < (best as int) && (best as int) < pos@.len());
            assert(chunks@[chunks@.len() - 1].start == pos@[i as int]);
            assert(chunks@[chunks@.len() - 1].end == pos@[best as int]);
        }

        i = best;
    }

    chunks
}
