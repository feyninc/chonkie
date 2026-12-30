# 🦛 How the sentence chunker works

The sentence chunker splits text into whole sentences and packs as many as fit into each chunk, up to `chunk_size` tokens. Optionally, each chunk can start with whole sentences from the end of the previous chunk up to `chunk_overlap` tokens. Like the other v2 chunkers, every chunk is an exact slice of the input with an exact `token_count`.

## ✂️ Smart sentence boundaries

Naive delimiter splitting (`. `, `! `, `? `) breaks on real text: `Dr. Smith`, `U.S. economy`, `J. K. Rowling`, `e.g. apples`, `3.14`, ellipses before lowercase text (`Wait... what?`), closing quotes (`"Hello!" Then`), and CJK text without spaces (`日本語。英語。`).

By default, `SentenceChunker` uses a single-pass byte scanner with a 256-entry candidate table (`.`, `!`, `?`, `\n`, `\r`, and the UTF-8 lead bytes of `。`, `！`, `？`):

- **Terminators**: `.`, `!`, `?` (including runs like `?!` or `...`), line breaks (`\r\n`, `\n`, `\r`), and CJK terminators (`。`, `！`, `？`).
- **Closing quotes & brackets**: consumes trailing `"`, `'`, `)`, `]`, `}`, `”`, `’`, `»`, `」`, `』`, `）`, `】`, `》` after punctuation before checking for whitespace, so `"Hello!" Next` splits after `"Hello!" `.
- **Non-splitting periods**: skips periods not followed by whitespace (decimals `3.14`, URLs, versions `v2.0`), single-letter initials (`J. K.`), multi-dot abbreviations (`e.g.`, `i.e.`, `U.S.`, `Ph.D.`, `a.m.`), and a sorted table of ~100 common abbreviations (`Dr.`, `Mr.`, `Fig.`, `Vol.`, `Inc.`, `Jan.`, ...).
- **Ellipses**: `...` followed by a lowercase letter stays in the same sentence (`Wait... what?`); followed by uppercase or a newline, it splits.
- **Custom delimiters**: call `.delimiters([...], Include::Prev | Include::Next)` to use explicit delimiters via Chonkie's `memchr` matcher instead of the default detector.

## 📦 Packing, oversized sentences, and overlap

1. **Fast path**: if the whole input fits `chunk_size`, return one chunk directly.
2. **Count sentences**: each sentence gets the same pretoken lower-bound check as the recursive chunker, then exact token counting on one thread.
3. **Oversized sentences**: any single sentence over `chunk_size` is split on spaces first, then at character boundaries by binary search if a single word still exceeds `chunk_size`. No chunk ever exceeds `chunk_size` (unless a single character takes multiple tokens).
4. **Pack greedily**: neighbouring units are merged while their counts sum to at most `chunk_size`, then recounted on the joined slice (dropping the last unit if joining changed the token count over budget).
5. **Optional overlap**: `chunk_overlap` accepts `Overlap::Tokens(n)` or `Overlap::Fraction(f)` counted inside `chunk_size` (default `0`). To start the next chunk, it walks back whole units from the previous chunk using cached unit counts and verifies the exact token count of the overlapped tail. If overlap leaves no room to add new text, overlap is dropped for that chunk.

## ⚡ Numbers

5MB of mixed English and CJK prose (with abbreviations, decimals, quotes, and ellipses), gpt2, one core. **Warm** is the best of 3 passes; **cold** is the first.

| `chunk_size` | `SentenceChunker` warm | `SentenceChunker` cold | With 20% overlap (warm) |
| -----------: | ---------------------: | ---------------------: | ----------------------: |
| 128 | 123 MB/s | 52 MB/s | 110 MB/s |
| 512 | 134 MB/s | 64 MB/s | 110 MB/s |
| 2048 | 107 MB/s | 42 MB/s | 93 MB/s |

## 🔀 Differences from 1.7

- **No `min_characters_per_sentence` hack.** 1.7 glued pieces under 12 characters onto their neighbour to paper over naive `. ` splits on `Dr.` and `e.g.`. Smart boundary detection handles abbreviations directly without gluing legitimate short sentences like `"Yes."` or `"Wait!"`.
- **No `min_sentences_per_chunk`.** In 1.7, forcing a minimum sentence count could emit chunks over `chunk_size`, violating rule 3.
- **Oversized sentences are split.** 1.7 emitted a single sentence over `chunk_size` as-is; v2 splits it on spaces, then characters, so `token_count <= chunk_size` always holds.
- **Exact overlap.** Overlap is verified against the tokenizer on the exact sliced tail rather than estimating `+ 1` token per sentence for spaces.

## ✅ How the guarantees are tested

`crates/chonkie/tests/sentence.rs` runs the shared five-rule harness ([how it works](recursive.md#-how-the-guarantees-are-tested)) across every tokenizer, chunk sizes 1, 2, 7, 64 and 512, the full edge/random corpus plus abbreviations/quotes/ellipses/CJK, smart boundaries with overlap `0`, `Fraction(0.25)` and `Fraction(0.5)`, and custom delimiters with both `Include::Prev` and `Include::Next`. Dedicated tests pin down abbreviations, decimals, closing quotes, CJK terminators, oversized sentence word splitting, sentence overlap, calibration, and invalid config rejection.
