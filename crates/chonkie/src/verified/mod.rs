//! Formally verified chunking kernel (Verus + Z3).
//!
//! This module is compiled directly into `chonkie` with standard stable `rustc`
//! (zero extra dependencies, zero runtime overhead) **and** verified directly
//! by Verus:
//!
//! ```bash
//! verus --crate-type=lib crates/chonkie/src/verified/mod.rs
//! ```
//!
//! Because `crates/chonkie` calls these exact functions at runtime, the proofs
//! cannot drift from the production implementation.

#![allow(unexpected_cfgs)]
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

pub mod overlap;
pub mod packing;
pub mod partition;
pub mod utf8;

pub use overlap::{pack_with_overlap, resolve_overlap};
pub use packing::{ExactTokenizer, Unit, pack_no_overlap};
pub use utf8::cut_chars_verified;
