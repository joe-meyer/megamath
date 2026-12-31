//! Algorithms on very large numbers, on GPUs (wgpu: Vulkan, DX12, Metal, and WebGPU in a browser) and
//! CPUs. Today that is the base-2 Fermat probable-prime test at sizes of up to a few thousand bits,
//! run by generated WGSL kernels (cooperative Montgomery arithmetic, 13-bit or 32-bit limbs) and by a
//! pure-Rust 64-bit-limb CPU backend, with an autotuner that picks the fastest kernel shape per adapter.
//!
//! # Where things are
//!
//! **Math**: what is computed.
//! - [`arith`]: number representations and multiplication (Montgomery form, on the host and as
//!   kernel sources).
//!   [`arith::hugeint::limbs`] is plain multi-limb arithmetic on the host, the reference for the generated
//!   kernel functions; [`arith::hugeint`] is integers of any size ([`arith::hugeint::HugeInt`]) and
//!   the multiply that scales to a hundred million digits (schoolbook, Karatsuba, a three-prime
//!   number-theoretic transform). [`arith::mersenne`] (with the field arithmetic [`arith::gfq`]) is
//!   the CPU twin of the Mersenne squaring engine: squaring modulo `2^p - 1` by a weighted transform.
//! - [`ntheory`]: number-theoretic functions built on `arith`: modular exponentiation, as a Fermat
//!   test with an optional Gerbicz-Li error check, and trial division by small primes
//!   ([`ntheory::sieve`]).
//! - [`primality`]: the primality problem: the outcome [`primality::Verdict`], the
//!   [`primality::PrimalityTest`] trait and its method [`primality::Fermat`], and the rule
//!   [`primality::FirstHit`] a search uses.
//!
//! **Runtime**: where and how it runs.
//! - [`executor`]: where work runs, [`executor::cpu`] (threads) and [`executor::gpu`] (the device,
//!   compiled [`executor::gpu::Kernel`]s, the persistent-buffer [`executor::gpu::runner::Runner`]).
//! - [`kernel`]: kernel configurations and the WGSL generators (native and browser targets).
//!   [`kernel::limb_ops`] generates embeddable WGSL for multi-limb multiply/add/subtract, and
//!   [`kernel::multiply`] the stage kernels of the huge multiply that [`executor::gpu::hugemul`] runs.
//!   [`kernel::mersenne`] holds the stages of the Mersenne engine, [`executor::gpu::mersenne`]
//!   ([`executor::gpu::mersenne::MersenneEngine`]) runs them with the number resident on the GPU
//!   (measured only on an NVIDIA GPU). Both use `SHADER_INT64` where the device has it and emulate
//!   64-bit integers with pairs of `u32` where it does not ([`kernel::Int64Mode`]), so they also run
//!   in a browser.
//! - [`tune`] and [`validate`]: choosing the fastest kernel shape for an adapter and checking it
//!   against known answers.
//! - [`policy`]: [`policy::Hybrid`], GPU first with CPU re-checks and fallback on device loss.
//! - [`canary`]: the pass/fail decision of a run against known verdicts.
//! - [`schedule`]: [`schedule::Search`], which tests groups of numbers in waves and retires a group at
//!   its first hit.
//! - [`observe`]: the events the library reports instead of printing.
//!
//! **Data**: [`io`], numbers and outcomes as bytes ([`io::Batch`], [`io::Results`]).
//!
//! [`prelude`] re-exports the items most programs need, and [`Error`] says what a failed call asks of
//! its caller (reopen the device, fix the input, fall back).
//!
//! # A first test
//!
//! ```
//! use megamath::prelude::*;
//! use num_bigint::BigUint;
//!
//! # pollster::block_on(async {
//! let mut test = Fermat::cpu(0); // every core
//! let numbers: Vec<BigUint> = [97u32, 91, 65_537].map(BigUint::from).to_vec();
//! let verdicts = test.verdicts(&numbers).await?;
//! assert_eq!(verdicts, [Verdict::ProbablePrime, Verdict::Composite, Verdict::ProbablePrime]);
//! # Ok::<(), Error>(())
//! # }).unwrap();
//! ```
//!
//! On a GPU, open a [`executor::gpu::Gpu`] and use [`primality::Fermat::tuned`], which times the
//! kernel shapes the adapter can run and keeps the fastest that passes the self-test.
//!
//! # Rules the library keeps
//!
//! - The work is `async` (a browser cannot block); native callers run it with `pollster::block_on`.
//!   There are no blocking twins.
//! - It reads no environment variables and prints nothing: shells read the environment, and the
//!   library reports through an [`observe::Observer`].
//! - Layers are compile-time structure, never a call per arithmetic operation: the executor boundary
//!   is crossed once per batch.
//! - Test hooks that simulate faulty devices exist only with the `fault-injection` feature.

// The unit tests share helpers with the integration tests (`tests/common`), which name this crate.
#[cfg(test)]
extern crate self as megamath;

pub mod arith;
pub mod canary;
mod error;
pub mod executor;
pub mod io;
pub mod kernel;
pub mod ntheory;
pub mod observe;
pub mod policy;
pub mod prelude;
pub mod primality;
mod reference;
pub mod schedule;
/// Limb schemes (radix-dependent host helpers) and device capabilities.
pub mod scheme;
mod signal;
pub mod tune;
pub mod validate;
mod verdict;

pub use error::Error;
