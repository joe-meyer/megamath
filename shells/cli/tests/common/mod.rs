//! Helpers shared by the GPU-dependent integration tests.
//!
//! These tests need an adapter *and* subgroup support: without subgroups
//! `Backend::Auto` keeps the CPU (megamath's `one_lane` tests cover the kernels for
//! such an adapter). A machine with no adapter (a CI
//! runner), or with only a software adapter that lacks subgroups (for example
//! Windows' Basic Render Driver), cannot run those tests. They are strict by
//! default and fail; `MEGAMATH_ALLOW_SKIP=1` turns that into a loud skip.
#![allow(dead_code)] // each test crate uses a different subset

// The one copy of the skip-log writer, shared with megamath's tests.
#[path = "../../../../megamath/tests/common/skip_log.rs"]
mod skip_log;
use skip_log::log_skip;

pub fn allow_skip() -> bool {
    std::env::var("MEGAMATH_ALLOW_SKIP").is_ok_and(|v| v == "1")
}

/// Whether the engine's GPU backend can run here. Returns `false` (the caller should return) when it
/// cannot and `MEGAMATH_ALLOW_SKIP=1` is set; fails the test when it cannot and the variable is unset.
pub fn usable_gpu() -> bool {
    match megamath_cli::env::open_gpu() {
        Ok(g) if g.has_subgroups => true,
        Ok(_) => skip("the adapter lacks subgroup support, so `auto` keeps the CPU"),
        Err(e) => skip(&format!("no adapter: {e}")),
    }
}

fn skip(why: &str) -> bool {
    record_skip(why);
    false
}

/// A GPU-dependent test cannot run here: fails the test unless `MEGAMATH_ALLOW_SKIP=1`, otherwise
/// prints `SKIP <why>` and, when `MEGAMATH_SKIP_LOG` names a file, appends a tab-separated
/// `binary`, `test`, `reason` line to it (see `skip_log.rs`). CI summarises that file so reduced
/// coverage is visible instead of reading as a pass.
pub fn record_skip(why: &str) {
    assert!(
        allow_skip(),
        "{why} (set MEGAMATH_ALLOW_SKIP=1 to allow skips)"
    );
    note_skip(why);
}

/// Prints `SKIP <why>` and logs it like `record_skip`, without failing the test: for a case that is
/// skipped even in a strict run (part of a test's matrix does not apply on this adapter).
pub fn note_skip(why: &str) {
    eprintln!("SKIP {why}");
    log_skip(why);
}
