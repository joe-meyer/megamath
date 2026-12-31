//! The driver engine: a blocking wrapper over [`megamath::policy::Hybrid`] that fills in what the
//! shell owns (the tuning cache file, the stderr log) and speaks in verdict bytes.
//!
//! The engine is also a [`PrimalityTest`] (it answers [`Verdict`]s), so the library's search
//! (`megamath::schedule::Search`) can drive it.
//!
//! Verdicts: `n < 2` or even `n != 2` is 0 (composite), `n == 2` is 1, everything else comes from
//! a backend, or with `Options::sieve` from trial division. The engine returns 2 (a Gerbicz alarm)
//! only with `Options::gec`. The policy itself (bucketing by bit length, GPU or CPU, the CPU re-checks,
//! device-loss recovery) is `Hybrid`'s; see its module docs.

use crate::cache::FileCache;
use crate::log::StderrObserver;
use megamath::executor::gpu::AdapterSelector;
use megamath::policy::{Hybrid, Options as PolicyOptions};
use megamath::primality::{PrimalityTest, Verdict};
use megamath::tune::{self, Cache};
use num_bigint::BigUint;
use std::path::PathBuf;
use std::time::Duration;

pub use megamath::executor::gpu::runner::DEFAULT_CAPACITY;
pub use megamath::policy::{Backend, Report as EngineReport};

/// The engine's options: [`megamath::policy::Options`] plus the cache file the shell owns.
#[derive(Clone, Debug)]
pub struct Options {
    pub backend: Backend,
    pub selector: AdapterSelector,
    /// Tuning cache file; `None` tunes every run. (The `megamath` binary fills this from `--cache`,
    /// `MEGAMATH_CACHE` or the per-user default; the library default is no cache.)
    pub cache: Option<PathBuf>,
    pub retune: bool,
    /// Which limb schemes the tuner may pick from (`--limbs`): `Auto` (the default) takes whichever
    /// the adapter runs fastest, `Only(s)` forces one. A forced scheme has its own cache entries.
    pub scheme: tune::SchemeChoice,
    /// One in `verify_rate` GPU composites is re-checked on the CPU (0 = never). Every GPU
    /// probable prime is always re-checked.
    pub verify_rate: u32,
    /// Bit-length buckets with fewer candidates than this run on the CPU.
    pub min_gpu_batch: usize,
    /// With `Backend::Auto`, candidates of at most this many bits run on the CPU (0 = none).
    pub cpu_max_bits: u32,
    /// Most candidates per GPU dispatch ([`DEFAULT_CAPACITY`] by default).
    pub capacity: u32,
    /// CPU worker threads, 0 = all cores.
    pub threads: usize,
    /// Device re-opens allowed per `verdicts` call after device-level GPU failures.
    pub device_retries: u32,
    /// Device re-opens allowed over the engine's whole life.
    pub device_retries_total: u32,
    /// The longest one GPU wait may take; `None` keeps the library default (the `megamath` binary
    /// fills it from `MEGAMATH_POLL_TIMEOUT_MS`).
    pub poll_timeout: Option<Duration>,
    /// Runs every Fermat test under the Gerbicz error check (see `megamath::policy::Options::gec`).
    pub gec: bool,
    /// Trial division by the odd primes up to this bound before any Fermat test, 0 = off (see
    /// `megamath::policy::Options::sieve`, also for the verdicts it changes).
    pub sieve: u32,
    /// Test only: destroy the next N freshly opened devices right after opening.
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub inject_loss_on_open: u32,
}

impl Default for Options {
    fn default() -> Options {
        let p = PolicyOptions::default();
        Options {
            backend: p.backend,
            selector: p.selector,
            cache: None,
            retune: p.retune,
            scheme: p.scheme,
            verify_rate: p.verify_rate,
            min_gpu_batch: p.min_gpu_batch,
            cpu_max_bits: p.cpu_max_bits,
            capacity: p.capacity,
            threads: p.threads,
            device_retries: p.device_retries,
            device_retries_total: p.device_retries_total,
            poll_timeout: p.poll_timeout,
            gec: p.gec,
            sieve: p.sieve,
            #[cfg(feature = "fault-injection")]
            inject_loss_on_open: 0,
        }
    }
}

impl Options {
    /// The library's options (everything but the cache file).
    fn policy(&self) -> PolicyOptions {
        PolicyOptions {
            backend: self.backend,
            selector: self.selector.clone(),
            retune: self.retune,
            scheme: self.scheme,
            verify_rate: self.verify_rate,
            min_gpu_batch: self.min_gpu_batch,
            cpu_max_bits: self.cpu_max_bits,
            capacity: self.capacity,
            threads: self.threads,
            device_retries: self.device_retries,
            device_retries_total: self.device_retries_total,
            poll_timeout: self.poll_timeout,
            gec: self.gec,
            sieve: self.sieve,
            #[cfg(feature = "fault-injection")]
            inject_loss_on_open: self.inject_loss_on_open,
        }
    }
}

pub struct Engine {
    hybrid: Hybrid,
}

impl Engine {
    pub fn open(opts: Options) -> Engine {
        let cache = opts
            .cache
            .as_ref()
            .map(|path| Box::new(FileCache::new(path)) as Box<dyn Cache>);
        let hybrid =
            pollster::block_on(Hybrid::open(opts.policy(), cache, Box::new(StderrObserver)));
        Engine { hybrid }
    }

    pub fn describe(&self) -> String {
        self.hybrid.describe()
    }

    /// Whether a GPU is in use (the backend resolved to the GPU rather than the CPU, and the engine
    /// has not switched to the CPU after an unrecoverable device failure).
    pub fn gpu_active(&self) -> bool {
        self.hybrid.gpu_active()
    }

    pub fn report(&self) -> EngineReport {
        self.hybrid.report()
    }

    /// Fails if the GPU backend was demanded (`--backend gpu`) but could not be opened. `verdicts`
    /// checks this too; callers that may never call it (an empty input) check it up front.
    pub fn require_backend(&self) -> Result<(), String> {
        self.hybrid.require_backend().map_err(|e| e.to_string())
    }

    /// Verdicts (0 composite, 1 probable prime, and with `Options::gec` 2 for a Gerbicz alarm) for
    /// `ns`, in input order.
    pub fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<u8>, String> {
        pollster::block_on(self.hybrid.verdicts(ns))
            .map(|v| v.into_iter().map(|v| v.byte()).collect())
            .map_err(|e| e.to_string())
    }

    /// Test only: destroys the current device (wgpu then reports it lost).
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub fn inject_device_loss(&mut self) {
        self.hybrid.inject_device_loss();
    }

    /// Test only: the next GPU wait behaves as if `Device::poll` had panicked.
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub fn inject_poll_panic(&mut self) {
        self.hybrid.inject_poll_panic();
    }

    /// Test only: the next recovery treats the re-opened device as a different adapter.
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub fn inject_adapter_change(&mut self) {
        self.hybrid.inject_adapter_change();
    }
}

impl PrimalityTest for Engine {
    async fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<Verdict>, megamath::Error> {
        self.hybrid.verdicts(ns).await
    }
}
