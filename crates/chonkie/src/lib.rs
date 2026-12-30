//! Chonkie: small, fast, correct text chunking.
//!
//! Every chunk borrows its text from the input. `start` and `end` are byte
//! offsets, so `&text[chunk.start..chunk.end] == chunk.text`.

mod code;
mod delim;
mod error;
mod recursive;
mod sentence;
mod token;
mod tokenizer;
mod types;
pub(crate) mod verified;
mod viz;

pub use code::{CodeChunk, CodeChunker, Language, LanguageSpec, ScopeStyle};
pub use error::Error;
pub use recursive::{Include, Level, RecursiveChunker};
pub use sentence::SentenceChunker;
pub use token::{Overlap, TokenChunker};
pub use tokenizer::{DEFAULT_TOKENIZER, Tokenizer};
pub use types::Chunk;
pub use viz::Visualizer;

pub type Result<T> = std::result::Result<T, Error>;
