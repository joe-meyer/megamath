//! Command-line behaviour of the real `megamath` binary: usage errors, exit codes, the tuning cache,
//! `--limbs`, early exit (`--ee`), `--lock`, the Gerbicz check, the sieve and the canary. One test binary, one
//! module per topic; what is pure logic lives in the library's own tests.

#[path = "../common/mod.rs"]
mod common;

mod cache;
mod canary;
mod capacity;
mod early_exit;
mod gec;
mod limbs;
mod lock;
mod sieve;
mod support;
mod usage;
