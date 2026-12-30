mod common;

use chonkie::{Chunk, Include, Overlap, SentenceChunker, Tokenizer};
use common::Verdict;

const CHUNK_SIZES: [usize; 5] = [1, 2, 7, 64, 512];
const OVERLAPS: [Overlap; 3] = [
    Overlap::Tokens(0),
    Overlap::Fraction(0.25),
    Overlap::Fraction(0.5),
];

#[derive(Clone, Copy)]
enum Mode {
    Smart,
    CustomPrev,
    CustomNext,
}

impl Mode {
    const ALL: [Mode; 3] = [Mode::Smart, Mode::CustomPrev, Mode::CustomNext];

    fn name(self) -> &'static str {
        match self {
            Mode::Smart => "smart",
            Mode::CustomPrev => "custom Include::Prev",
            Mode::CustomNext => "custom Include::Next",
        }
    }

    fn apply(self, chunker: SentenceChunker) -> SentenceChunker {
        match self {
            Mode::Smart => chunker,
            Mode::CustomPrev => chunker.delimiters([". ", "! ", "? ", "\n"], Include::Prev),
            Mode::CustomNext => chunker.delimiters([". ", "! ", "? ", "\n"], Include::Next),
        }
    }
}

struct Case<'a> {
    chunk_size: usize,
    overlap: usize,
    chunker: &'a mut SentenceChunker,
    counter: &'a mut Tokenizer,
    fresh: &'a dyn Fn() -> SentenceChunker,
    other: &'a mut Option<SentenceChunker>,
    corpus: &'a [String],
}

fn every_case(rule: &str, mut check: impl FnMut(&str, &[Chunk], Case) -> Verdict) {
    let mut corpus = common::corpus();
    corpus.push(
        "Dr. Smith met J. K. Rowling at 3.14 p.m. in the U.S. economy. \
         He said \"Hello!\" Then he left. Wait... what happened? Really?! Yes."
            .into(),
    );
    let mut failures = Vec::new();
    for (name, make) in common::tokenizers() {
        let mut counter = make();
        for mode in Mode::ALL {
            let overlaps: &[Overlap] = match mode {
                Mode::Smart => &OVERLAPS,
                Mode::CustomPrev | Mode::CustomNext => &[Overlap::Tokens(0)],
            };
            for &overlap in overlaps {
                for chunk_size in CHUNK_SIZES {
                    let tokens = match overlap {
                        Overlap::Tokens(n) => n,
                        Overlap::Fraction(f) => (f * chunk_size as f64) as usize,
                    };
                    let fresh = || {
                        mode.apply(
                            SentenceChunker::new(make())
                                .chunk_size(chunk_size)
                                .chunk_overlap(overlap),
                        )
                    };
                    let mut chunker = fresh();
                    let mut other = None;
                    for (i, text) in corpus.iter().enumerate() {
                        let chunks = chunker.chunk(text).unwrap();
                        let case = Case {
                            chunk_size,
                            overlap: tokens,
                            chunker: &mut chunker,
                            counter: &mut counter,
                            fresh: &fresh,
                            other: &mut other,
                            corpus: &corpus,
                        };
                        if let Err(why) = check(text, &chunks, case) {
                            failures.push(format!(
                                "{name}, {}, {overlap:?}, chunk_size {chunk_size}, corpus text {i}: {why}",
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

fn texts(chunks: &[Chunk]) -> Vec<String> {
    chunks.iter().map(|c| c.text.to_string()).collect()
}

#[test]
fn keeps_abbreviations_and_decimals_intact() {
    let text = "Dr. Smith paid 3.14 for e.g. coffee. Next sentence.";
    let chunks = SentenceChunker::new(Tokenizer::characters())
        .chunk_size(40)
        .chunk(text)
        .unwrap();
    assert_eq!(
        texts(&chunks),
        ["Dr. Smith paid 3.14 for e.g. coffee. ", "Next sentence."]
    );
}

#[test]
fn splits_after_closing_quotes_and_parens() {
    let text = "He said \"Hello!\" (Really?) Then he left.";
    let chunks = SentenceChunker::new(Tokenizer::characters())
        .chunk_size(20)
        .chunk(text)
        .unwrap();
    assert_eq!(
        texts(&chunks),
        ["He said \"Hello!\" ", "(Really?) ", "Then he left."]
    );
}

#[test]
fn splits_cjk_sentences() {
    let text = "日本語の文章です。句読点で区切ります。英語とは違います。";
    let chunks = SentenceChunker::new(Tokenizer::characters())
        .chunk_size(12)
        .chunk(text)
        .unwrap();
    assert_eq!(
        texts(&chunks),
        [
            "日本語の文章です。",
            "句読点で区切ります。",
            "英語とは違います。"
        ]
    );
}

#[test]
fn splits_oversized_sentence_at_word_boundaries() {
    let text = "alpha beta gamma delta epsilon.";
    let chunks = SentenceChunker::new(Tokenizer::characters())
        .chunk_size(12)
        .chunk(text)
        .unwrap();
    assert_eq!(texts(&chunks), ["alpha beta ", "gamma delta ", "epsilon."]);
}

#[test]
fn sentence_overlap_repeats_whole_sentences_within_budget() {
    let text = "One. Two. Three. Four.";
    let chunks = SentenceChunker::new(Tokenizer::characters())
        .chunk_size(12)
        .chunk_overlap(Overlap::Tokens(6))
        .chunk(text)
        .unwrap();
    assert_eq!(texts(&chunks), ["One. Two. ", "Two. Three. ", "Four."]);
}

#[test]
fn custom_delimiters_respect_include_side() {
    let text = "One. Two. Three.";
    let prev = SentenceChunker::new(Tokenizer::characters())
        .chunk_size(6)
        .delimiters([". "], Include::Prev)
        .chunk(text)
        .unwrap();
    let next = SentenceChunker::new(Tokenizer::characters())
        .chunk_size(6)
        .delimiters([". "], Include::Next)
        .chunk(text)
        .unwrap();
    assert_eq!(texts(&prev), ["One. ", "Two. ", "Three."]);
    assert_eq!(texts(&next), ["One", ". Two", ". ", "Three."]);
}

#[test]
fn calibration_keeps_the_chunks() {
    let text = common::corpus().concat();
    for (_, make) in common::tokenizers() {
        let plain = SentenceChunker::new(make())
            .chunk_size(64)
            .chunk(&text)
            .unwrap();
        for sample in ["", "x", "The quick brown fox jumps over the lazy dog."] {
            let mut calibrated = SentenceChunker::new(make())
                .chunk_size(64)
                .calibrate(sample)
                .unwrap();
            assert_eq!(plain, calibrated.chunk(&text).unwrap());
        }
    }
}

#[test]
fn empty_text_has_no_chunks() {
    assert!(
        SentenceChunker::new(Tokenizer::characters())
            .chunk("")
            .unwrap()
            .is_empty()
    );
}

#[test]
fn rejects_bad_config() {
    let bad = [
        (0, Overlap::Tokens(0)),
        (4, Overlap::Tokens(4)),
        (4, Overlap::Fraction(1.0)),
        (4, Overlap::Fraction(-0.1)),
    ];
    for (size, overlap) in bad {
        let result = SentenceChunker::new(Tokenizer::characters())
            .chunk_size(size)
            .chunk_overlap(overlap)
            .chunk("hi");
        assert!(result.is_err(), "chunk_size {size}, {overlap:?}");
    }
    assert!(
        SentenceChunker::new(Tokenizer::characters())
            .delimiters([""], Include::Prev)
            .chunk("hi")
            .is_err()
    );
    let empty: [&str; 0] = [];
    assert!(
        SentenceChunker::new(Tokenizer::characters())
            .delimiters(empty, Include::Prev)
            .chunk("hi")
            .is_err()
    );
}
