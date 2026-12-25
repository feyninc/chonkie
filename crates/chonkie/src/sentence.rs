use crate::delim::Delimiters;
use crate::{Chunk, Error, Include, Overlap, Result, Tokenizer};

/// Typical bytes per pretoken in English text, until `calibrate` measures it.
const BYTES_PER_PRETOKEN: f64 = 4.0;

/// Bytes that can start a sentence terminator: `.`, `!`, `?`, `\n`, `\r`, or
/// the UTF-8 lead bytes of `。` (`0xE3`), `！` and `？` (`0xEF`).
const CANDIDATE: [bool; 256] = {
    let mut t = [false; 256];
    t[b'.' as usize] = true;
    t[b'!' as usize] = true;
    t[b'?' as usize] = true;
    t[b'\n' as usize] = true;
    t[b'\r' as usize] = true;
    t[0xE3] = true;
    t[0xEF] = true;
    t
};

/// Common abbreviations (ASCII lowercase, strictly sorted) that should not end
/// a sentence when followed by a period and a space.
const ABBREVIATIONS: &[&str] = &[
    "adm", "al", "approx", "apr", "apt", "aug", "ave", "bldg", "blvd", "bros", "capt", "cf", "ch",
    "cit", "cmdr", "co", "col", "corp", "ct", "dec", "dept", "div", "dr", "ed", "eds", "eg", "eq",
    "eqs", "est", "et", "etc", "ext", "feb", "fig", "figs", "fri", "ft", "gen", "gov", "hon", "hr",
    "hrs", "ibid", "ie", "inc", "jan", "jr", "jul", "jun", "lb", "lbs", "llc", "ln", "lt", "ltd",
    "mar", "max", "messrs", "mi", "min", "misc", "mmes", "mon", "mr", "mrs", "ms", "msgr", "mt",
    "no", "nos", "nov", "oct", "op", "oz", "pl", "pp", "pres", "prof", "rd", "ref", "refs", "rep",
    "resp", "rev", "sat", "sec", "sen", "sep", "sept", "sgt", "sq", "sr", "st", "ste", "sun",
    "tel", "thu", "thur", "thurs", "tue", "tues", "viz", "vol", "vols", "vs", "wed", "yd", "yr",
    "yrs",
];

/// Splits text into chunks on sentence boundaries, packing as many whole
/// sentences into each chunk as fit `chunk_size`.
///
/// By default, sentence boundaries are detected without breaking on
/// abbreviations (`Dr.`, `e.g.`, `U.S.`, `J. K.`), decimals (`3.14`),
/// ellipses before lowercase text, or closing quotes (`"Hello!" `), and
/// include CJK terminators (`。`, `！`, `？`) and line breaks. Custom
/// delimiters can be supplied instead with [`SentenceChunker::delimiters`].
///
/// Any single sentence longer than `chunk_size` is split on spaces, then on
/// character boundaries, so `token_count` never exceeds `chunk_size`.
pub struct SentenceChunker {
    tokenizer: Tokenizer,
    chunk_size: usize,
    overlap: Overlap,
    custom: Option<(Vec<String>, Delimiters, Include)>,
    word_delim: Delimiters,
    bytes_per_pretoken: f64,
}

impl Default for SentenceChunker {
    fn default() -> Self {
        Self::new(Tokenizer::default())
    }
}

impl SentenceChunker {
    pub fn new(tokenizer: impl Into<Tokenizer>) -> Self {
        Self {
            tokenizer: tokenizer.into(),
            chunk_size: 2048,
            overlap: Overlap::default(),
            custom: None,
            word_delim: Delimiters::new([b" ".as_slice()]),
            bytes_per_pretoken: BYTES_PER_PRETOKEN,
        }
    }

    pub fn chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    pub fn chunk_overlap(mut self, overlap: Overlap) -> Self {
        self.overlap = overlap;
        self
    }

    /// Replace the default sentence boundary detector with explicit delimiters.
    pub fn delimiters<S: Into<String>>(
        mut self,
        delimiters: impl IntoIterator<Item = S>,
        include: Include,
    ) -> Self {
        let patterns: Vec<String> = delimiters.into_iter().map(Into::into).collect();
        let compiled = Delimiters::new(patterns.iter().map(String::as_bytes));
        self.custom = Some((patterns, compiled, include));
        self
    }

    /// Measure bytes per pretoken on `sample`, text like what will be chunked.
    /// Pieces shorter than that many bytes per allowed token skip the pretoken
    /// bound. This only changes speed: the chunks are the same either way.
    pub fn calibrate(mut self, sample: &str) -> Result<Self> {
        let pretokens = self.tokenizer.lower_bound(sample)?;
        if pretokens > 0 {
            self.bytes_per_pretoken = sample.len() as f64 / pretokens as f64;
        }
        Ok(self)
    }

    pub fn tokenizer(&mut self) -> &mut Tokenizer {
        &mut self.tokenizer
    }

    pub fn chunk<'a>(&mut self, text: &'a str) -> Result<Vec<Chunk<'a>>> {
        let overlap = self.overlap.resolve(self.chunk_size)?;
        if let Some((patterns, _, _)) = &self.custom {
            if patterns.is_empty() {
                return Err(Error::Config("delimiters cannot be empty".into()));
            }
            if patterns.iter().any(String::is_empty) {
                return Err(Error::Config("delimiters cannot be empty".into()));
            }
        }
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if !self.over(text)? {
            let count = self.tokenizer.count(text)?;
            if count <= self.chunk_size {
                return Ok(vec![Chunk::new(text, 0, text.len(), count)]);
            }
        }

        let spans = match &self.custom {
            Some((_, delims, include)) => split_delims(text, delims, *include, 0),
            None => sentence_spans(text),
        };
        let counts = self.counts(text, &spans)?;

        // Flatten into atomic units that each fit `chunk_size` (or are one char).
        let mut units: Vec<(usize, usize, usize)> = Vec::with_capacity(spans.len());
        for (&(s, e), &c) in spans.iter().zip(&counts) {
            if c <= self.chunk_size {
                units.push((s, e, c));
            } else {
                self.split_oversized(text, s, e, &mut units)?;
            }
        }

        let mut chunks = Vec::new();
        let mut i = 0;
        let mut prev_end = 0;
        while i < units.len() {
            let mut j = i + 1;
            let mut sum = units[i].2;
            while j < units.len() && sum.saturating_add(units[j].2) <= self.chunk_size {
                sum += units[j].2;
                j += 1;
            }
            let (j, real) = loop {
                let (s, e) = (units[i].0, units[j - 1].1);
                let real = if j - i == 1 {
                    units[i].2
                } else {
                    self.tokenizer.count(&text[s..e])?
                };
                if real <= self.chunk_size || j - i == 1 {
                    break (j, real);
                }
                j -= 1;
            };
            // If overlap left no room to reach past the previous chunk, drop it.
            if j <= prev_end {
                i = prev_end;
                continue;
            }
            let (s, e) = (units[i].0, units[j - 1].1);
            chunks.push(Chunk::new(text, s, e, real));
            if j == units.len() {
                break;
            }
            prev_end = j;
            if overlap == 0 {
                i = j;
            } else {
                // Estimate the overlap start using unit counts (integer sum),
                // then verify the exact count once and adjust if boundary merges changed it.
                let mut sum = 0usize;
                let mut k = j;
                while k > i + 1 && sum.saturating_add(units[k - 1].2) <= overlap {
                    k -= 1;
                    sum += units[k].2;
                }
                while k < j && self.tokenizer.count(&text[units[k].0..e])? > overlap {
                    k += 1;
                }
                while k > i + 1 && self.tokenizer.count(&text[units[k - 1].0..e])? <= overlap {
                    k -= 1;
                }
                i = k;
            }
        }
        Ok(chunks)
    }

    fn over(&mut self, text: &str) -> Result<bool> {
        Ok(
            text.len() as f64 > self.bytes_per_pretoken * self.chunk_size as f64
                && self.tokenizer.lower_bound(text)? > self.chunk_size,
        )
    }

    fn counts(&mut self, text: &str, spans: &[(usize, usize)]) -> Result<Vec<usize>> {
        let mut counts = vec![usize::MAX; spans.len()];
        let mut todo = Vec::with_capacity(spans.len());
        for (i, &(s, e)) in spans.iter().enumerate() {
            if !self.over(&text[s..e])? {
                todo.push(i);
            }
        }
        let slices: Vec<&str> = todo
            .iter()
            .map(|&i| &text[spans[i].0..spans[i].1])
            .collect();
        for (i, n) in todo.into_iter().zip(self.tokenizer.count_batch(&slices)?) {
            counts[i] = n;
        }
        Ok(counts)
    }

    /// Break an oversized sentence on spaces first, then at character
    /// boundaries for any single word still over `chunk_size`.
    fn split_oversized(
        &mut self,
        text: &str,
        start: usize,
        end: usize,
        out: &mut Vec<(usize, usize, usize)>,
    ) -> Result<()> {
        let words = split_delims(&text[start..end], &self.word_delim, Include::Prev, start);
        if words.len() < 2 {
            return self.cut_chars(text, start, end, out);
        }
        let counts = self.counts(text, &words)?;
        let mut i = 0;
        while i < words.len() {
            if counts[i] > self.chunk_size {
                self.cut_chars(text, words[i].0, words[i].1, out)?;
                i += 1;
                continue;
            }
            let mut j = i + 1;
            let mut sum = counts[i];
            while j < words.len() && sum.saturating_add(counts[j]) <= self.chunk_size {
                sum += counts[j];
                j += 1;
            }
            loop {
                let (s, e) = (words[i].0, words[j - 1].1);
                let real = if j - i == 1 {
                    counts[i]
                } else {
                    self.tokenizer.count(&text[s..e])?
                };
                if real <= self.chunk_size || j - i == 1 {
                    out.push((s, e, real));
                    break;
                }
                j -= 1;
            }
            i = j;
        }
        Ok(())
    }

    fn cut_chars(
        &mut self,
        text: &str,
        start: usize,
        end: usize,
        out: &mut Vec<(usize, usize, usize)>,
    ) -> Result<()> {
        let bounds: Vec<usize> = text[start..end]
            .char_indices()
            .map(|(i, _)| start + i)
            .skip(1)
            .chain([end])
            .collect();
        let mut from = start;
        let mut first = 0;
        while from < end {
            let (mut lo, mut hi) = (first, bounds.len() - 1);
            let mut best = None;
            while lo <= hi {
                let mid = (lo + hi) / 2;
                let n = self.tokenizer.count(&text[from..bounds[mid]])?;
                if n <= self.chunk_size {
                    best = Some((mid, n));
                    lo = mid + 1;
                } else if mid == 0 {
                    break;
                } else {
                    hi = mid - 1;
                }
            }
            let (idx, n) = match best {
                Some(found) => found,
                None => (first, self.tokenizer.count(&text[from..bounds[first]])?),
            };
            out.push((from, bounds[idx], n));
            from = bounds[idx];
            first = idx + 1;
        }
        Ok(())
    }
}

/// Partition `text` into sentence byte ranges with no gaps and no empty spans.
fn sentence_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let (mut cut, mut i) = (0, 0);

    while i < bytes.len() {
        while i < bytes.len() && !CANDIDATE[bytes[i] as usize] {
            i += 1;
        }
        if i == bytes.len() {
            break;
        }
        match bytes[i] {
            b'\n' | b'\r' => {
                let mut end = i + 1;
                while end < bytes.len() && matches!(bytes[end], b'\n' | b'\r') {
                    end += 1;
                }
                out.push((cut, end));
                cut = end;
                i = end;
            }
            0xE3 | 0xEF => {
                let Some(len) = cjk_terminator(&bytes[i..]) else {
                    i += 1;
                    continue;
                };
                let mut end = i + len;
                while let Some(n) = any_terminator(&bytes[end..]) {
                    end += n;
                }
                end = consume_closers(bytes, end);
                end = consume_trailing_ws(bytes, end).0;
                out.push((cut, end));
                cut = end;
                i = end;
            }
            b'.' | b'!' | b'?' => {
                let punct_start = i;
                let first = bytes[i];
                let mut punct_end = i + 1;
                while punct_end < bytes.len() && matches!(bytes[punct_end], b'.' | b'!' | b'?') {
                    punct_end += 1;
                }
                let close_end = consume_closers(bytes, punct_end);
                if close_end < bytes.len()
                    && !text[close_end..]
                        .chars()
                        .next()
                        .is_some_and(char::is_whitespace)
                {
                    i = punct_end;
                    continue;
                }
                let (ws_end, saw_newline) = consume_trailing_ws(bytes, close_end);
                if !saw_newline && ws_end < bytes.len() {
                    let punct_len = punct_end - punct_start;
                    if first == b'.' && punct_len == 1 && is_abbreviation(text, cut, punct_start) {
                        i = punct_end;
                        continue;
                    }
                    if first == b'.'
                        && punct_len >= 3
                        && text[ws_end..]
                            .chars()
                            .next()
                            .is_some_and(char::is_lowercase)
                    {
                        i = punct_end;
                        continue;
                    }
                }
                out.push((cut, ws_end));
                cut = ws_end;
                i = ws_end;
            }
            _ => i += 1,
        }
    }
    if cut < bytes.len() {
        out.push((cut, bytes.len()));
    }
    out
}

#[inline]
fn cjk_terminator(rest: &[u8]) -> Option<usize> {
    if rest.starts_with("。".as_bytes())
        || rest.starts_with("！".as_bytes())
        || rest.starts_with("？".as_bytes())
    {
        Some(3)
    } else {
        None
    }
}

#[inline]
fn any_terminator(rest: &[u8]) -> Option<usize> {
    match rest.first() {
        Some(b'.' | b'!' | b'?') => Some(1),
        Some(0xE3 | 0xEF) => cjk_terminator(rest),
        _ => None,
    }
}

fn consume_closers(bytes: &[u8], mut at: usize) -> usize {
    const UTF8_CLOSERS: &[&[u8]] = &[
        "\u{201D}".as_bytes(), // ”
        "\u{2019}".as_bytes(), // ’
        "\u{00BB}".as_bytes(), // »
        "\u{300D}".as_bytes(), // 」
        "\u{300F}".as_bytes(), // 』
        "\u{FF09}".as_bytes(), // ）
        "\u{3011}".as_bytes(), // 】
        "\u{300B}".as_bytes(), // 》
    ];
    while at < bytes.len() {
        if matches!(bytes[at], b'"' | b'\'' | b')' | b']' | b'}') {
            at += 1;
        } else if let Some(c) = UTF8_CLOSERS.iter().find(|c| bytes[at..].starts_with(c)) {
            at += c.len();
        } else {
            break;
        }
    }
    at
}

/// Consume trailing spaces/tabs and, if immediately followed by a newline run,
/// that newline run as well. Returns `(new_offset, saw_newline)`.
fn consume_trailing_ws(bytes: &[u8], mut at: usize) -> (usize, bool) {
    while at < bytes.len() && matches!(bytes[at], b' ' | b'\t') {
        at += 1;
    }
    let mut saw_newline = false;
    while at < bytes.len() && matches!(bytes[at], b'\n' | b'\r') {
        saw_newline = true;
        at += 1;
    }
    (at, saw_newline)
}

fn is_abbreviation(text: &str, floor: usize, dot: usize) -> bool {
    let bytes = text.as_bytes();
    let mut start = dot;
    while start > floor {
        let b = bytes[start - 1];
        if b.is_ascii_whitespace() || matches!(b, b'(' | b'[' | b'{' | b'"' | b'\'') {
            break;
        }
        start -= 1;
    }
    let word = &text[start..dot];
    if word.is_empty() {
        return false;
    }
    // Single-letter initial: "J. K. Rowling", "p. 42".
    if word.len() == 1 && word.as_bytes()[0].is_ascii_alphabetic() {
        return true;
    }
    // Multi-dot abbreviation: "e.g.", "i.e.", "U.S.", "Ph.D.", "a.m.".
    if word.as_bytes().contains(&b'.') {
        return true;
    }
    if word.len() > 8 || !word.is_ascii() {
        return false;
    }
    let mut lower = [0u8; 8];
    for (dst, &src) in lower.iter_mut().zip(word.as_bytes()) {
        *dst = src.to_ascii_lowercase();
    }
    let key = std::str::from_utf8(&lower[..word.len()]).unwrap_or("");
    ABBREVIATIONS.binary_search(&key).is_ok()
}

fn split_delims(
    text: &str,
    delims: &Delimiters,
    include: Include,
    base: usize,
) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let (mut from, mut cut) = (0, 0);
    while let Some((s, e)) = delims.find(bytes, from) {
        let at = match include {
            Include::Prev => e,
            Include::Next => s,
        };
        if at > cut {
            out.push((base + cut, base + at));
            cut = at;
        }
        from = e;
    }
    if cut < text.len() {
        out.push((base + cut, base + text.len()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{ABBREVIATIONS, sentence_spans};

    fn split(text: &str) -> Vec<&str> {
        sentence_spans(text)
            .into_iter()
            .map(|(s, e)| &text[s..e])
            .collect()
    }

    #[test]
    fn abbreviations_table_is_sorted() {
        for pair in ABBREVIATIONS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "out of order: {} >= {}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn smart_boundaries() {
        assert_eq!(
            split("Dr. Smith met J. K. Rowling at 3.14 p.m. in the U.S. economy. They talked."),
            vec![
                "Dr. Smith met J. K. Rowling at 3.14 p.m. in the U.S. economy. ",
                "They talked."
            ]
        );
        assert_eq!(
            split("He said \"Hello!\" Then he left."),
            vec!["He said \"Hello!\" ", "Then he left."]
        );
        assert_eq!(
            split("Wait... what happened? Really?! Yes."),
            vec!["Wait... what happened? ", "Really?! ", "Yes."]
        );
        assert_eq!(
            split("日本語の文章です。句読点で区切ります。英語とは違います。"),
            vec![
                "日本語の文章です。",
                "句読点で区切ります。",
                "英語とは違います。"
            ]
        );
    }
}
