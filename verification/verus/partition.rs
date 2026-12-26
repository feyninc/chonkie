//! Rule 1, Rule 2 & Rule 5: Contiguous span partitions, source byte
//! reconstruction, recursive refinement, and verified delimiter splitting.

use vstd::prelude::*;

verus! {

/// A half-open byte range `[start, end)` inside a source buffer.
#[derive(Copy, Clone, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

/// `spans` is a non-empty contiguous partition of `[lo, hi)`:
/// every span is non-empty, the first starts at `lo`, the last ends at `hi`,
/// and consecutive spans touch with no gaps or overlaps.
pub open spec fn is_contiguous_partition(spans: Seq<Span>, lo: int, hi: int) -> bool {
    if lo == hi {
        spans.len() == 0
    } else {
        lo < hi
            && spans.len() > 0
            && spans[0].start == lo
            && spans[spans.len() - 1].end == hi
            && (forall|i: int| 0 <= i < spans.len() ==> (#[trigger] spans[i]).start < spans[i].end)
            && (forall|i: int|
                0 <= i < spans.len() - 1 ==> (#[trigger] spans[i]).end == spans[i + 1].start)
    }
}

/// Concatenation of `source[s.start..s.end]` over all `s` in `spans`.
pub open spec fn concat_slices(source: Seq<u8>, spans: Seq<Span>) -> Seq<u8>
    decreases spans.len(),
{
    if spans.len() == 0 {
        Seq::empty()
    } else {
        let last = spans[spans.len() - 1];
        concat_slices(source, spans.drop_last()) + source.subrange(last.start as int, last.end as int)
    }
}

/// Helper: in a contiguous sequence of non-empty touching spans, starts and ends are monotone.
proof fn lemma_spans_monotone(spans: Seq<Span>, a: int, b: int)
    requires
        0 <= a <= b < spans.len(),
        forall|i: int| 0 <= i < spans.len() ==> (#[trigger] spans[i]).start < spans[i].end,
        forall|i: int|
            0 <= i < spans.len() - 1 ==> (#[trigger] spans[i]).end == spans[i + 1].start,
    ensures
        spans[a].start <= spans[b].start,
        spans[a].start < spans[b].end,
        spans[a].end <= spans[b].end,
    decreases b - a,
{
    if a < b {
        lemma_spans_monotone(spans, a, b - 1);
        assert(spans[b - 1].end == spans[b].start);
    }
}

/// Helper: every span in a contiguous partition lies within `[lo, hi]`.
pub proof fn lemma_partition_bounds(spans: Seq<Span>, lo: int, hi: int)
    requires
        is_contiguous_partition(spans, lo, hi),
    ensures
        lo <= hi,
        forall|i: int|
            0 <= i < spans.len() ==> lo <= (#[trigger] spans[i]).start && spans[i].end <= hi,
{
    if spans.len() > 0 {
        assert forall|i: int|
            0 <= i < spans.len() implies lo <= (#[trigger] spans[i]).start && spans[i].end <= hi by {
            lemma_spans_monotone(spans, 0, i);
            lemma_spans_monotone(spans, i, spans.len() - 1);
        };
    }
}

/// **Theorem (Rule 1 & Rule 5 — Exact Reconstruction):**
/// For EVERY byte sequence `source` and EVERY contiguous partition `spans` of
/// `[lo, hi)`, concatenating the slices `source[s.start..s.end]` equals
/// `source[lo..hi]` byte-for-byte. Zero dropped spaces, delimiters, or bytes.
pub proof fn lemma_partition_reconstructs_source(
    source: Seq<u8>,
    spans: Seq<Span>,
    lo: int,
    hi: int,
)
    requires
        0 <= lo <= hi <= source.len(),
        is_contiguous_partition(spans, lo, hi),
    ensures
        concat_slices(source, spans) =~= source.subrange(lo, hi),
    decreases spans.len(),
{
    if spans.len() == 0 {
        assert(lo == hi);
    } else if spans.len() == 1 {
        assert(spans[0].start == lo && spans[0].end == hi);
        assert(spans.drop_last().len() == 0);
        assert(concat_slices(source, spans.drop_last()) == Seq::<u8>::empty());
        assert(concat_slices(source, spans) =~= Seq::<u8>::empty() + source.subrange(lo, hi));
    } else {
        let prefix = spans.drop_last();
        let last = spans[spans.len() - 1];
        lemma_partition_bounds(spans, lo, hi);
        lemma_spans_monotone(spans, 0, spans.len() - 2);
        assert(prefix[prefix.len() - 1].end == last.start);
        assert(lo < last.start);
        assert(is_contiguous_partition(prefix, lo, last.start as int));
        lemma_partition_reconstructs_source(source, prefix, lo, last.start as int);
        assert(source.subrange(lo, last.start as int) + source.subrange(last.start as int, hi)
            =~= source.subrange(lo, hi));
    }
}

/// **Theorem (Recursive Refinement Preserves Partition):**
/// Concatenating two adjacent contiguous partitions of `[a, b)` and `[b, c)`
/// yields a contiguous partition of `[a, c)`. This justifies recursive
/// splitting of oversized chunks in `RecursiveChunker`, `SentenceChunker`, and
/// `CodeChunker`.
pub proof fn lemma_concat_partitions(
    left: Seq<Span>,
    right: Seq<Span>,
    a: int,
    b: int,
    c: int,
)
    requires
        a <= b <= c,
        is_contiguous_partition(left, a, b),
        is_contiguous_partition(right, b, c),
    ensures
        is_contiguous_partition(left + right, a, c),
{
    let joined = left + right;
    if a == b {
        assert(left.len() == 0);
        assert(joined =~= right);
    } else if b == c {
        assert(right.len() == 0);
        assert(joined =~= left);
    } else {
        assert(joined[0] == left[0]);
        assert(joined[joined.len() - 1] == right[right.len() - 1]);
        assert forall|i: int| 0 <= i < joined.len() - 1 implies (#[trigger] joined[i]).end
            == joined[i + 1].start by {
            if i < left.len() - 1 {
                assert(joined[i] == left[i] && joined[i + 1] == left[i + 1]);
            } else if i == left.len() - 1 {
                assert(joined[i] == left[left.len() - 1]);
                assert(joined[i + 1] == right[0]);
            } else {
                let k = i - left.len();
                assert(joined[i] == right[k] && joined[i + 1] == right[k + 1]);
            }
        }
    }
}

/// Verified delimiter-based splitting (`Include::Prev` / `Include::Next`),
/// mirroring `RecursiveChunker::pieces` and `CodeChunker::split_byte`.
///
/// Given a sorted list of cut points within `[lo, hi]`, produces an exact
/// contiguous partition of `[lo, hi)`.
pub fn split_at_cuts(lo: usize, hi: usize, cuts: &Vec<usize>) -> (out: Vec<Span>)
    requires
        lo <= hi,
        forall|k: int| 0 <= k < cuts@.len() ==> lo <= (#[trigger] cuts@[k]) <= hi,
        forall|k: int| 0 <= k < cuts@.len() - 1 ==> (#[trigger] cuts@[k]) <= cuts@[k + 1],
    ensures
        is_contiguous_partition(out@, lo as int, hi as int),
{
    let mut out: Vec<Span> = Vec::new();
    let mut pos: usize = lo;
    let mut idx: usize = 0;

    while idx < cuts.len()
        invariant
            lo <= pos <= hi,
            0 <= idx <= cuts.len(),
            forall|k: int| 0 <= k < cuts@.len() ==> lo <= (#[trigger] cuts@[k]) <= hi,
            forall|k: int| 0 <= k < cuts@.len() - 1 ==> (#[trigger] cuts@[k]) <= cuts@[k + 1],
            is_contiguous_partition(out@, lo as int, pos as int),
        decreases cuts.len() - idx,
    {
        let cut = cuts[idx];
        if cut > pos {
            let ghost prev = out@;
            out.push(Span { start: pos, end: cut });
            proof {
                let tail = seq![Span { start: pos, end: cut }];
                assert(out@ =~= prev + tail);
                lemma_concat_partitions(prev, tail, lo as int, pos as int, cut as int);
            }
            pos = cut;
        }
        idx += 1;
    }

    if pos < hi {
        let ghost prev = out@;
        out.push(Span { start: pos, end: hi });
        proof {
            let tail = seq![Span { start: pos, end: hi }];
            assert(out@ =~= prev + tail);
            lemma_concat_partitions(prev, tail, lo as int, pos as int, hi as int);
        }
    }

    out
}

} // verus!
