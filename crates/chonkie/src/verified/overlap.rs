//! Rules 2 & 3 + Termination:
//! Verified overlap configuration, token-window progress (`TokenChunker`),
//! and unit-based overlapping packing (`SentenceChunker`, `CodeChunker`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use super::packing::{ExactTokenizer, Unit, VerifiedChunk};
#[cfg(verus_keep_ghost)]
use super::packing::{lemma_unit_range_ordered, unit_spans};
#[cfg(verus_keep_ghost)]
use super::partition::is_contiguous_partition;

/// Verified overlap validation, matching `Overlap::resolve` in `token.rs`.
#[cfg_attr(verus_keep_ghost, verus_spec(res =>
    ensures
        chunk_size == 0 ==> res is Err,
        chunk_size > 0 && overlap >= chunk_size ==> res is Err,
        chunk_size > 0 && overlap < chunk_size ==> res == Ok::<usize, ()>(overlap),
))]
#[allow(clippy::result_unit_err)]
pub fn resolve_overlap(chunk_size: usize, overlap: usize) -> Result<usize, ()> {
    if chunk_size == 0 {
        return Err(());
    }
    if overlap >= chunk_size {
        return Err(());
    }
    Ok(overlap)
}

/// Verified token-window generator (`TokenChunker` sliding windows).
#[cfg_attr(verus_keep_ghost, verus_spec(windows =>
    requires
        total_tokens >= 1,
        chunk_size >= 1,
        overlap < chunk_size,
    ensures
        windows@.len() >= 1,
        windows@[0].0 == 0,
        windows@[windows@.len() - 1].1 == total_tokens,
        forall|k: int|
            0 <= k < windows@.len() ==> {
                let (s, e) = #[trigger] windows@[k];
                &&& s < e
                &&& e <= total_tokens
                &&& e - s <= chunk_size
            },
        forall|k: int|
            0 <= k < windows@.len() - 1 ==> {
                let (s0, e0) = #[trigger] windows@[k];
                let (s1, e1) = windows@[k + 1];
                &&& s0 < s1
                &&& s1 <= e0
                &&& e0 < e1
                &&& e0 - s1 <= overlap
            },
))]
#[allow(dead_code)]
pub fn token_windows(
    total_tokens: usize,
    chunk_size: usize,
    overlap: usize,
) -> Vec<(usize, usize)> {
    let step = chunk_size - overlap;
    let mut windows: Vec<(usize, usize)> = Vec::new();
    let mut start: usize = 0;

    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            total_tokens >= 1,
            chunk_size >= 1,
            overlap < chunk_size,
            step == chunk_size - overlap,
            step >= 1,
            forall|k: int|
                0 <= k < windows@.len() ==> {
                    let (s, e) = #[trigger] windows@[k];
                    &&& s < e
                    &&& e <= total_tokens
                    &&& e - s <= chunk_size
                },
            forall|k: int|
                0 <= k < windows@.len() - 1 ==> {
                    let (s0, e0) = #[trigger] windows@[k];
                    let (s1, e1) = windows@[k + 1];
                    &&& s0 < s1
                    &&& s1 <= e0
                    &&& e0 < e1
                    &&& e0 - s1 <= overlap
                },
        invariant_except_break
            start < total_tokens,
            windows@.len() == 0 ==> start == 0,
            windows@.len() > 0 ==> {
                let (ps, pe) = windows@[windows@.len() - 1];
                &&& windows@[0].0 == 0
                &&& ps < start
                &&& start <= pe
                &&& pe < total_tokens
                &&& pe - start <= overlap
            },
        ensures
            windows@.len() >= 1,
            windows@[0].0 == 0,
            windows@[windows@.len() - 1].1 == total_tokens,
        decreases total_tokens - start,
    ))]
    loop {
        let end = if total_tokens - start <= chunk_size {
            total_tokens
        } else {
            start + chunk_size
        };
        windows.push((start, end));
        if end == total_tokens {
            break;
        }
        start += step;
    }

    windows
}

#[cfg(verus_keep_ghost)]
verus! {

proof fn lemma_unit_starts_strict(units: Seq<Unit>, a: int, b: int)
    requires
        units.len() > 0,
        0 <= a < b < units.len(),
        is_contiguous_partition(
            unit_spans(units),
            units[0].start as int,
            units[units.len() - 1].end as int,
        ),
    ensures
        units[a].start < units[b].start,
    decreases b - a,
{
    let sp = unit_spans(units);
    if b == a + 1 {
        assert(sp[a].start < sp[a].end);
        assert(sp[a].end == sp[b].start);
    } else {
        lemma_unit_starts_strict(units, a, b - 1);
        assert(sp[b - 1].start < sp[b - 1].end);
        assert(sp[b - 1].end == sp[b].start);
    }
}

proof fn lemma_unit_ends_strict(units: Seq<Unit>, a: int, b: int)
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
        lemma_unit_ends_strict(units, a, b - 1);
        assert(sp[b - 1].end == sp[b].start);
        assert(sp[b].start < sp[b].end);
    }
}

} // verus!

/// Verified unit-based overlap packing, called by `SentenceChunker::chunk` and
/// `CodeChunker::pack_units` when `overlap > 0`.
///
/// Proves:
/// - **Termination** even when `overlap` is large (via the `if final_j <= prev_end` guard).
/// - **Coverage**: first chunk starts at `units[0].start`, last chunk ends at
///   `units.last().end`, and consecutive chunks strictly advance without gaps.
/// - **Rule 3**: every chunk's exact token count is `<= chunk_size`.
/// - **Overlap bound**: the repeated tail between consecutive chunks never
///   exceeds `overlap` tokens (`tok.spec_count(next.start, prev.end) <= overlap`).
#[cfg_attr(verus_keep_ghost, verifier::rlimit(30))]
#[cfg_attr(verus_keep_ghost, verus_spec(chunks =>
    requires
        chunk_size >= 1,
        overlap < chunk_size,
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
        chunks@.len() >= 1,
        chunks@[0].start == units@[0].start,
        chunks@[chunks@.len() - 1].end == units@[units@.len() - 1].end,
        forall|k: int|
            0 <= k < chunks@.len() ==> {
                &&& (#[trigger] chunks@[k]).start < chunks@[k].end
                &&& chunks@[k].token_count as nat == tok.spec_count(
                    chunks@[k].start as int,
                    chunks@[k].end as int,
                )
                &&& chunks@[k].token_count <= chunk_size
            },
        forall|k: int|
            0 <= k < chunks@.len() - 1 ==> {
                let c0 = #[trigger] chunks@[k];
                let c1 = chunks@[k + 1];
                &&& c0.start < c1.start
                &&& c1.start <= c0.end
                &&& c0.end < c1.end
                &&& (c1.start < c0.end ==> tok.spec_count(c1.start as int, c0.end as int)
                    <= overlap as nat)
            },
))]
#[allow(unused_variables, unused_assignments)]
pub fn pack_with_overlap<T: ExactTokenizer>(
    units: &[Unit],
    tok: &T,
    chunk_size: usize,
    overlap: usize,
) -> Vec<VerifiedChunk> {
    let mut chunks: Vec<VerifiedChunk> = Vec::new();
    let lo = units[0].start;
    let hi = units[units.len() - 1].end;
    let mut i: usize = 0;
    #[allow(unused_variables, unused_assignments)]
    let mut prev_start: usize = 0;
    let mut prev_end: usize = 0;

    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            chunk_size >= 1,
            overlap < chunk_size,
            units@.len() > 0,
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
            forall|k: int|
                0 <= k < chunks@.len() ==> {
                    &&& (#[trigger] chunks@[k]).start < chunks@[k].end
                    &&& chunks@[k].token_count as nat == tok.spec_count(
                        chunks@[k].start as int,
                        chunks@[k].end as int,
                    )
                    &&& chunks@[k].token_count <= chunk_size
                },
            forall|k: int|
                0 <= k < chunks@.len() - 1 ==> {
                    let c0 = #[trigger] chunks@[k];
                    let c1 = chunks@[k + 1];
                    &&& c0.start < c1.start
                    &&& c1.start <= c0.end
                    &&& c0.end < c1.end
                    &&& (c1.start < c0.end ==> tok.spec_count(c1.start as int, c0.end as int)
                        <= overlap as nat)
                },
        invariant_except_break
            0 <= i < units.len(),
            0 <= prev_end < units.len(),
            chunks@.len() == 0 ==> i == 0 && prev_end == 0 && prev_start == 0,
            chunks@.len() > 0 ==> {
                let last = chunks@[chunks@.len() - 1];
                &&& chunks@[0].start == lo
                &&& prev_start < i
                &&& i <= prev_end
                &&& last.start == units@[prev_start as int].start
                &&& last.end == units@[(prev_end - 1) as int].end
                &&& (i < prev_end ==> tok.spec_count(units@[i as int].start as int, last.end as int)
                    <= overlap as nat)
            },
        ensures
            chunks@.len() >= 1,
            chunks@[0].start == lo,
            chunks@[chunks@.len() - 1].end == hi,
        decreases units@.len() - prev_end, units@.len() - i,
    ))]
    loop {
        let mut j: usize = i + 1;
        let mut sum: usize = units[i].tokens;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                i + 1 <= j <= units@.len(),
                sum <= chunk_size,
            decreases units@.len() - j,
        ))]
        while j < units.len() && sum <= chunk_size && units[j].tokens <= chunk_size - sum {
            sum += units[j].tokens;
            j += 1;
        }

        let mut exact_count: usize = units[i].tokens;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                i + 1 <= j <= units@.len(),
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
            j -= 1;
        }
        let final_j = j;

        // Guard: if overlap prevented advancing past `prev_end`, drop overlap for this chunk.
        if !chunks.is_empty() && final_j <= prev_end {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(i < prev_end);
            }
            i = prev_end;
            continue;
        }

        let s = units[i].start;
        let e = units[final_j - 1].end;
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_unit_range_ordered(units@, i as int, (final_j - 1) as int);
            if chunks@.len() > 0 {
                lemma_unit_starts_strict(units@, prev_start as int, i as int);
                lemma_unit_ends_strict(units@, (prev_end - 1) as int, (final_j - 1) as int);
                if i < prev_end {
                    lemma_unit_range_ordered(units@, i as int, (prev_end - 1) as int);
                } else {
                    assert(i == prev_end);
                    assert(unit_spans(units@)[(prev_end - 1) as int].end
                        == unit_spans(units@)[prev_end as int].start);
                }
            }
        }

        chunks.push(VerifiedChunk {
            start: s,
            end: e,
            token_count: exact_count,
        });

        if final_j == units.len() {
            break;
        }

        // Walk back from `final_j` to find the largest overlapped tail within `overlap`.
        let mut k: usize = final_j;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                i + 1 <= k <= final_j,
                final_j < units@.len(),
                units@.len() > 0,
                lo == units@[0].start,
                hi == units@[units@.len() - 1].end,
                e == units@[(final_j - 1) as int].end,
                is_contiguous_partition(unit_spans(units@), lo as int, hi as int),
                k < final_j ==> tok.spec_count(units@[k as int].start as int, e as int)
                    <= overlap as nat,
            decreases k - (i + 1),
        ))]
        while k > i + 1 {
            let cand_s = units[k - 1].start;
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_unit_range_ordered(units@, (k - 1) as int, (final_j - 1) as int);
            }
            if tok.count(cand_s, e) <= overlap {
                k -= 1;
            } else {
                break;
            }
        }

        prev_start = i;
        prev_end = final_j;
        i = k;
    }

    chunks
}
