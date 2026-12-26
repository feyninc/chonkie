use std::cell::RefCell;

use crate::verified::ExactTokenizer;
use crate::{Error, Result};

/// The Hub repo of the default tokenizer.
pub const DEFAULT_TOKENIZER: &str = "tokiers/gpt2";

/// The `tokiers/gpt2` `.tokie` file, built into the binary by the `gpt2` feature.
#[cfg(feature = "gpt2")]
static GPT2: &[u8] = include_bytes!("../assets/gpt2.tokie");

/// What a chunker counts.
///
/// The default is gpt2. With the `gpt2` feature it is built into the binary;
/// otherwise it is downloaded from the Hugging Face Hub the first time it
/// counts and cached after that.
pub struct Tokenizer(Kind);

enum Kind {
    Characters,
    Tokie(Box<tokie::Tokenizer>),
    Pretrained(String),
    #[cfg(feature = "gpt2")]
    Gpt2,
}

impl Tokenizer {
    /// One token per Unicode scalar value. Needs no model file.
    pub fn characters() -> Self {
        Self(Kind::Characters)
    }

    /// Load a tokie tokenizer from a `.tokie` or `tokenizer.json` file.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Ok(tokie::Tokenizer::open(path)?.into())
    }

    /// Parse a tokie tokenizer from the text of a `tokenizer.json`.
    pub fn json(text: &str) -> Result<Self> {
        Ok(tokie::Tokenizer::json(text)?.into())
    }

    /// A tokenizer from a Hub repo such as `tokiers/cl100k`. Nothing is
    /// downloaded until the first count.
    pub fn pretrained(repo: impl Into<String>) -> Self {
        Self(Kind::Pretrained(repo.into()))
    }

    /// The gpt2 tokenizer built into the binary. Loaded on the first count,
    /// with no download.
    #[cfg(feature = "gpt2")]
    pub fn gpt2() -> Self {
        Self(Kind::Gpt2)
    }

    /// Tokens in `text`. Special tokens from a template are not added.
    pub fn count(&mut self, text: &str) -> Result<usize> {
        Ok(match self.load()? {
            Some(tok) => tok.count_tokens(text)?,
            None => text.chars().count(),
        })
    }

    /// A lower bound on `count(text)` that is cheaper to compute: the number of
    /// pretokens, since no token spans two pretokens. Exact for characters.
    pub fn lower_bound(&mut self, text: &str) -> Result<usize> {
        Ok(match self.load()? {
            Some(tok) => tok.count_pretokens(text),
            None => text.chars().count(),
        })
    }

    /// Tokens in each of `texts`.
    pub fn count_batch(&mut self, texts: &[&str]) -> Result<Vec<usize>> {
        Ok(match self.load()? {
            Some(tok) => tok.count_tokens_batch(texts)?,
            None => texts.iter().map(|t| t.chars().count()).collect(),
        })
    }

    /// Byte offset where each token of `text` ends, when the tokens decode
    /// back to exactly `text`. `None` for tokenizers that rewrite text
    /// (lowercasing, accent stripping), whose tokens don't map to bytes.
    /// `lens` caches each token's decoded length between calls.
    pub(crate) fn token_ends(
        &mut self,
        text: &str,
        lens: &mut Vec<u32>,
    ) -> Result<Option<Vec<usize>>> {
        let Some(tok) = self.load()? else {
            return Ok(Some(
                text.char_indices().map(|(i, c)| i + c.len_utf8()).collect(),
            ));
        };
        let mut ids = Vec::new();
        tok.encode(text, &mut ids)?;
        if tok.decode_bytes(&ids, tokie::Specials::Keep)? != text.as_bytes() {
            return Ok(None);
        }
        lens.resize(tok.vocab_size().max(lens.len()), u32::MAX);
        let mut end = 0;
        let mut ends = Vec::with_capacity(ids.len());
        for &id in &ids {
            let len = &mut lens[id as usize];
            if *len == u32::MAX {
                *len = tok.decode_bytes(&[id], tokie::Specials::Keep)?.len() as u32;
            }
            end += *len as usize;
            ends.push(end);
        }
        Ok((end == text.len()).then_some(ends))
    }

    fn load(&mut self) -> Result<Option<&mut tokie::Tokenizer>> {
        let loaded = match &self.0 {
            Kind::Pretrained(repo) => tokie::Tokenizer::pretrained(repo)?,
            #[cfg(feature = "gpt2")]
            Kind::Gpt2 => tokie::Tokenizer::from_bytes(GPT2)?,
            _ => return Ok(self.tokie()),
        };
        self.0 = Kind::Tokie(Box::new(loaded));
        Ok(self.tokie())
    }

    pub(crate) fn slice_counter<'a>(&'a mut self, text: &'a str) -> SliceCounter<'a> {
        SliceCounter {
            tok: RefCell::new(self),
            text,
            err: RefCell::new(None),
        }
    }

    /// Chunkers count many short pieces, where tokie's worker threads cost
    /// more than they save, so counting stays on the calling thread.
    fn tokie(&mut self) -> Option<&mut tokie::Tokenizer> {
        match &mut self.0 {
            Kind::Tokie(tok) => {
                tok.threads(1);
                Some(tok)
            }
            _ => None,
        }
    }
}

pub(crate) struct SliceCounter<'a> {
    tok: RefCell<&'a mut Tokenizer>,
    text: &'a str,
    err: RefCell<Option<Error>>,
}

impl SliceCounter<'_> {
    pub(crate) fn finish(self) -> Result<()> {
        match self.err.into_inner() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl ExactTokenizer for SliceCounter<'_> {
    fn count(&self, start: usize, end: usize) -> usize {
        if self.err.borrow().is_some() {
            return 1;
        }
        match self.tok.borrow_mut().count(&self.text[start..end]) {
            Ok(n) => n,
            Err(e) => {
                *self.err.borrow_mut() = Some(e);
                1
            }
        }
    }
}

impl Default for Tokenizer {
    fn default() -> Self {
        #[cfg(feature = "gpt2")]
        return Self::gpt2();
        #[cfg(not(feature = "gpt2"))]
        Self::pretrained(DEFAULT_TOKENIZER)
    }
}

impl From<tokie::Tokenizer> for Tokenizer {
    fn from(tok: tokie::Tokenizer) -> Self {
        Self(Kind::Tokie(Box::new(tok)))
    }
}
