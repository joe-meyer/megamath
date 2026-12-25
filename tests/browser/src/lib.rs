//! The browser test harness: what the pages in `pages/` need that a browser cannot make for itself.
//!
//! - [`kernels`] generates the WGSL the pages compile, from `megamath`'s generators, on request (nothing
//!   generated is committed).
//! - The `serve` binary serves `pages/` and those kernels over HTTP on localhost.
//! - On wasm32 the crate is the `Engine` that `rust.html` drives, the real Rust Fermat runner on the
//!   page's WebGPU, and the CPU Fermat test (`cpu_fermat_hex`, `cpu_fermat_checked_hex`), which needs
//!   no WebGPU.
//!
//! Build the wasm and run the pages as `README.md` describes. Nothing here is published.

pub mod kernels;

#[cfg(not(target_arch = "wasm32"))]
pub mod http;

#[cfg(target_arch = "wasm32")]
mod wasm;
#[cfg(target_arch = "wasm32")]
pub use wasm::{Engine, cpu_fermat_checked_hex, cpu_fermat_hex};
