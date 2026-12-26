//! Rules 1, 2 & 3 + CodeChunker header invariant:
//! Verified greedy packing with an exact (non-additive) BPE token counter.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::partition::{Span, is_contiguous_partition, lemma_concat_partitions};

/// An atomic pre-counted unit produced by a chunker's scanner/splitter.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub start: usize,
    pub end: usize,
    pub tokens: usize,
    pub starts_item: bool,
    pub is_header: bool,
    pub is_trailer: bool,
    pub ends_split: bool,
}

/// A verified output chunk with its exact token count.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VerifiedChunk {
    pub start: usize,
    pub end: usize,
    pub token_count: usize,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Project `Unit` sequence to `Span` sequence.
pub open spec fn unit_spans(units: Seq<Unit>) -> Seq<Span> {
    units.map_values(|u: Unit| Span { start: u.start, end: u.end })
}

/// Project `VerifiedChunk` sequence to `Span` sequence.
pub open spec fn chunk_spans(chunks: Seq<VerifiedChunk>) -> Seq<Span> {
    chunks.map_values(|c: VerifiedChunk| Span { start: c.start, end: c.end })
}

/// Abstract exact tokenizer interface.
///
/// Crucially, we do **NOT** assume BPE additivity (`count(a, c) == count(a, b) + count(b, c)`),
/// because real BPE tokenizers can merge or split tokens across boundaries.
/// We only require that `count(s, e)` is deterministic (`spec_count(s, e)`).
pub trait ExactTokenizer {
    spec fn spec_count(&self, start: int, end: int) -> nat;

    fn count(&self, start: usize, end: usize) -> (n: usize)
        requires
            start <= end,
        ensures
            n as nat == self.spec_count(start as int, end as int);
}

/// Helper: in a contiguous unit partition, `units[a].start < units[b].end` for `a <= b`.
pub proof fn lemma_unit_range_ordered(units: Seq<Unit>, a: int, b: int)
    requires
        units.len() > 0,
        0 <= a <= b < units.len(),
        is_contiguous_partition(
            unit_spans(units),
            units[0].start as int,
            units[units.len() - 1].end as int,
        ),
    ensures
        units[a].start < units[b].end,
    decreases b - a,
{
    let sp = unit_spans(units);
    if a == b {
        assert(sp[a].start < sp[a].end);
    } else {
        lemma_unit_range_ordered(units, a, b - 1);
        assert(sp[b - 1].end == sp[b].start);
        assert(sp[b].start < sp[b].end);
    }
}

/// Helper: in a contiguous unit partition, unit end offsets are strictly increasing.
proof fn lemma_unit_ends_unique(units: Seq<Unit>, a: int, b: int)
    requires
        units.len() > 0,
        0 <= a < b < units.len(),
        is_contiguous_partition(
            unit_spans(units),
            units[0].start as int,
            units[units.len() - 1].end as int,
        ),
    ensures
        units[a].end < units[b].end,
    decreases b - a,
{
    let sp = unit_spans(units);
    if b == a + 1 {
        assert(sp[a].end == sp[b].start);
        assert(sp[b].start < sp[b].end);
    } else {
        lemma_unit_ends_unique(units, a, b - 1);
        assert(sp[b - 1].end == sp[b].start);
        assert(sp[b].start < sp[b].end);
    }
}

} // verus!

#[cfg(not(verus_keep_ghost))]
pub trait ExactTokenizer {
    fn count(&self, start: usize, end: usize) -> usize;
}

/// Verified greedy packing (overlap = 0), called by `SentenceChunker::chunk`
/// and `CodeChunker::pack_units`.
///
/// Proves:
/// - **Termination** (`decreases units@.len() - i`).
/// - **Rules 1 & 2**: output chunks form an exact contiguous partition of
///   `[units[0].start, units.last().end)`.
/// - **Rule 3**: every chunk has exact `token_count == tok.spec_count(start, end)`
///   and `token_count <= chunk_size`.
/// - **CodeChunker quality**: no non-final multi-unit chunk ends with a
///   dangling `is_header` unit.
#[cfg_attr(verus_keep_ghost, verifier::rlimit(30))]
#[cfg_attr(verus_keep_ghost, verus_spec(chunks =>
    requires
        chunk_size >= 1,
        units@.len() > 0,
        is_contiguous_partition(
            unit_spans(units@),
            units@[0].start as int,
            units@[units@.len() - 1].end as int,
        ),
        forall|k: int|
            0 <= k < units@.len() ==> {
                &&& (#[trigger] units@[k]).tokens as nat == tok.spec_count(
                    units@[k].start as int,
                    units@[k].end as int,
                )
                &&& units@[k].tokens <= chunk_size
            },
    ensures
        is_contiguous_partition(
            chunk_spans(chunks@),
            units@[0].start as int,
            units@[units@.len() - 1].end as int,
        ),
        forall|k: int|
            0 <= k < chunks@.len() ==> {
                &&& (#[trigger] chunks@[k]).token_count as nat == tok.spec_count(
                    chunks@[k].start as int,
                    chunks@[k].end as int,
                )
                &&& chunks@[k].token_count <= chunk_size
            },
        forall|k: int, u: int|
            0 <= k < chunks@.len() && 0 <= u < units@.len()
                && chunks@[k].end < units@[units@.len() - 1].end
                && (#[trigger] units@[u]).end == (#[trigger] chunks@[k]).end
                && units@[u].start > chunks@[k].start
                ==> !units@[u].is_header,
))]
#[allow(unused_variables, unused_assignments)]
pub fn pack_no_overlap<T: ExactTokenizer>(
    units: &[Unit],
    tok: &T,
    chunk_size: usize,
) -> Vec<VerifiedChunk> {
    let mut chunks: Vec<VerifiedChunk> = Vec::new();
    let lo = units[0].start;
    let hi = units[units.len() - 1].end;
    let mut i: usize = 0;

    #[cfg(verus_keep_ghost)]
    proof! {
        super::partition::lemma_partition_bounds(unit_spans(units@), lo as int, hi as int);
    }

    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            chunk_size >= 1,
            units@.len() > 0,
            0 <= i <= units@.len(),
            lo == units@[0].start,
            hi == units@[units@.len() - 1].end,
            is_contiguous_partition(unit_spans(units@), lo as int, hi as int),
            forall|k: int|
                0 <= k < units@.len() ==> {
                    &&& (#[trigger] units@[k]).tokens as nat == tok.spec_count(
                        units@[k].start as int,
                        units@[k].end as int,
                    )
                    &&& units@[k].tokens <= chunk_size
                },
            is_contiguous_partition(
                chunk_spans(chunks@),
                lo as int,
                if i < units@.len() { units@[i as int].start as int } else { hi as int },
            ),
            forall|k: int|
                0 <= k < chunks@.len() ==> {
                    &&& (#[trigger] chunks@[k]).token_count as nat == tok.spec_count(
                        chunks@[k].start as int,
                        chunks@[k].end as int,
                    )
                    &&& chunks@[k].token_count <= chunk_size
                },
            forall|k: int, u: int|
                0 <= k < chunks@.len() && 0 <= u < units@.len()
                    && chunks@[k].end < hi
                    && (#[trigger] units@[u]).end == (#[trigger] chunks@[k]).end
                    && units@[u].start > chunks@[k].start
                    ==> !units@[u].is_header,
        decreases units@.len() - i,
    ))]
    while i < units.len() {
        let mut j: usize = i + 1;
        let mut sum: usize = units[i].tokens;

        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                i + 1 <= j <= units@.len(),
                sum <= chunk_size,
            decreases units@.len() - j,
        ))]
        while j < units.len() && sum <= chunk_size && units[j].tokens <= chunk_size - sum {
            if !units[j - 1].is_header
                && !units[j].is_trailer
                && (units[j].starts_item || units[j - 1].ends_split)
            {
                break;
            }
            sum += units[j].tokens;
            j += 1;
        }

        // Never leave a container header stranded as the last unit of a chunk.
        if j < units.len() {
            #[cfg_attr(verus_keep_ghost, verus_spec(
                invariant
                    i + 1 <= j < units@.len(),
                decreases j - i,
            ))]
            while j - 1 > i && units[j - 1].is_header {
                j -= 1;
            }
        }

        // Verify exact token count on the joined slice (handles non-additive BPE merges).
        let mut exact_count: usize = units[i].tokens;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                i + 1 <= j <= units@.len(),
                j < units@.len() && j - 1 > i ==> !units@[(j - 1) as int].is_header,
                lo == units@[0].start,
                hi == units@[units@.len() - 1].end,
                is_contiguous_partition(unit_spans(units@), lo as int, hi as int),
                units@[i as int].tokens as nat == tok.spec_count(
                    units@[i as int].start as int,
                    units@[i as int].end as int,
                ),
                units@[i as int].tokens <= chunk_size,
            ensures
                i + 1 <= j <= units@.len(),
                j < units@.len() && j - 1 > i ==> !units@[(j - 1) as int].is_header,
                exact_count as nat == tok.spec_count(
                    units@[i as int].start as int,
                    units@[(j - 1) as int].end as int,
                ),
                exact_count <= chunk_size,
            decreases j - i,
        ))]
        loop {
            let s = units[i].start;
            let e = units[j - 1].end;
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_unit_range_ordered(units@, i as int, (j - 1) as int);
            }
            exact_count = if j - i == 1 {
                units[i].tokens
            } else {
                tok.count(s, e)
            };
            if exact_count <= chunk_size || j - i == 1 {
                break;
            }
            #[cfg(verus_keep_ghost)]
            proof_decl! {
                let ghost old_j = j;
            }
            j -= 1;
            if j < units.len() {
                #[cfg_attr(verus_keep_ghost, verus_spec(
                    invariant
                        i + 1 <= j < units@.len(),
                        j < old_j,
                    decreases j - i,
                ))]
                while j - 1 > i && units[j - 1].is_header {
                    j -= 1;
                }
            }
        }
        let final_j = j;

        let s = units[i].start;
        let e = units[final_j - 1].end;
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost prev_spans = chunk_spans(chunks@);
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_unit_range_ordered(units@, i as int, (final_j - 1) as int);
            super::partition::lemma_partition_bounds(unit_spans(units@), lo as int, hi as int);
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
            lemma_concat_partitions(prev_spans, tail, lo as int, s as int, e as int);
            if final_j < units@.len() {
                assert(unit_spans(units@)[(final_j - 1) as int].end
                    == unit_spans(units@)[final_j as int].start);
            }
            assert forall|u: int|
                0 <= u < units@.len()
                    && e < hi
                    && (#[trigger] units@[u]).end == e
                    && units@[u].start > s
                implies !units@[u].is_header by {
                if u < (final_j - 1) as int {
                    lemma_unit_ends_unique(units@, u, (final_j - 1) as int);
                } else if u > (final_j - 1) as int {
                    lemma_unit_ends_unique(units@, (final_j - 1) as int, u);
                }
                assert(u == (final_j - 1) as int);
                if final_j == units@.len() {
                    assert(e == hi);
                }
                if final_j - 1 == i {
                    assert(units@[u].start == s);
                }
            };
        }

        i = final_j;
    }

    chunks
}
