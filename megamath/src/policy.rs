//! Policies decide between executors. [`Hybrid`] is the command-line driver's engine: it chooses the GPU
//! or the CPU, buckets candidates by bit length, and cross-checks the GPU against the CPU reference.
//!
//! Verdicts: `n < 2` or even `n != 2` is [`Verdict::Composite`], `n == 2` is
//! [`Verdict::ProbablePrime`], everything else comes from a backend. `Hybrid` answers
//! [`Verdict::Retest`] (a Gerbicz alarm) only with [`Options::gec`], for a candidate whose checked run
//! (on the GPU or on the CPU) or whose CPU re-check failed the check.
//!
//! With [`Options::sieve`] an odd candidate that has a small prime factor is composite by trial division
//! on the CPU and reaches no backend. This is the one option that changes verdicts: a base-2 pseudoprime
//! with a small factor (341 = 11 * 31) is a probable prime to the Fermat test and composite to the sieve.
//!
//! Device-level GPU failures (a lost device, a GPU wait longer than the poll timeout, an uncaptured
//! wgpu error; see [`Gpu::check_health`]) are recovered: the device and its runners are dropped, the
//! device is re-opened and the whole bucket is re-run. After [`Options::device_retries`] re-opens
//! within one `verdicts` call `Hybrid` gives up on the GPU and answers on the CPU for the rest of its
//! life. Verdicts are correct in every path: a failed GPU run contributes nothing, the bucket is
//! redone from scratch.
//!
//! Everything it would otherwise print goes to the [`Observer`] it was opened with.

use crate::error::Error;
use crate::executor::cpu::factor_batch;
use crate::executor::gpu::runner::{DEFAULT_CAPACITY, Runner, capacity_for};
use crate::executor::gpu::{AdapterSelector, Gpu, is_device_error, same_adapter};
use crate::kernel::KernelConfig;
use crate::ntheory::sieve::SmallPrimes;
use crate::observe::{AlarmSource, Event, Observer};
use crate::primality::{Fermat, PrimalityTest, Verdict};
use crate::scheme::Caps;
use crate::tune::{self, Cache};
use crate::validate;
use num_bigint::BigUint;
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;
use web_time::Instant;

/// Where [`Hybrid`] is allowed to run its tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// GPU when one opens and has subgroups, otherwise the CPU. (Without subgroups the GPU runs one
    /// lane per number, which can be slower than the CPU: only [`Backend::Gpu`] uses it.) Candidates of
    /// at most [`Options::cpu_max_bits`] bits run on the CPU even then, because it is faster at them.
    Auto,
    /// GPU only: `verdicts` fails if no adapter opens at [`Hybrid::open`]. Buckets still fall back
    /// to the CPU when autotuning or the runner returns an ordinary `Err` (counted in
    /// [`Report::gpu_errors`]), and the whole policy falls back to the CPU when a lost device
    /// cannot be recovered (see [`Options::device_retries`]).
    Gpu,
    /// CPU only.
    Cpu,
}

/// The default [`Options::cpu_max_bits`]: one 64-bit word natively. A GPU run has to work out `R mod n`,
/// `2R mod n` and `-n^-1` for every candidate on the CPU first, and up to one word that costs the CPU
/// about as much as the whole Fermat test does. On an RTX 4070 Laptop with a 16-thread CPU, the CPU
/// was faster up to 64 bits and the GPU from 96. A browser page, which has one thread and was not
/// measured, keeps every length on the GPU.
pub const DEFAULT_CPU_MAX_BITS: u32 = if cfg!(target_arch = "wasm32") { 0 } else { 64 };

/// What [`Hybrid`] was asked to do.
#[derive(Clone, Debug)]
pub struct Options {
    /// Where tests may run.
    pub backend: Backend,
    /// Which adapter to open.
    pub selector: AdapterSelector,
    /// Tune again even when the cache has an entry.
    pub retune: bool,
    /// Which limb schemes the tuner may pick from: `Auto` (the default) takes whichever the adapter
    /// runs fastest, `Only(s)` forces one. A forced scheme has its own cache entries.
    pub scheme: tune::SchemeChoice,
    /// One in `verify_rate` GPU composites is re-checked on the CPU (0 = never). Every GPU
    /// probable prime is always re-checked.
    pub verify_rate: u32,
    /// Bit-length buckets with fewer candidates than this run on the CPU (tuning and dispatch
    /// overhead is not worth it). Under [`Backend::Gpu`] this is the only size-based reason a bucket
    /// skips the GPU, which is then used from 2-bit numbers (n = 3) up; under [`Backend::Auto`] see also
    /// [`Options::cpu_max_bits`]. (A failed autotune or runner `Err` also sends a bucket to the CPU;
    /// see [`Backend::Gpu`].)
    pub min_gpu_batch: usize,
    /// Under [`Backend::Auto`], candidates of at most this many bits run on the CPU whatever the size
    /// of their bucket (0 = none; [`DEFAULT_CPU_MAX_BITS`] by default). The other backends ignore it.
    pub cpu_max_bits: u32,
    /// Most candidates per GPU dispatch ([`DEFAULT_CAPACITY`] by default).
    pub capacity: u32,
    /// CPU worker threads, 0 = all cores.
    pub threads: usize,
    /// Device re-opens allowed per `verdicts` call after device-level GPU failures (successful
    /// re-opens count too, so a device that keeps dying cannot loop). When they are used up the
    /// failing bucket, every later bucket and every later call run on the CPU.
    pub device_retries: u32,
    /// Device re-opens allowed over `Hybrid`'s whole life (a caller that calls `verdicts` once per
    /// chunk would otherwise let a device that dies on every chunk be re-opened, and leaked,
    /// without bound). Reaching it makes `Hybrid` CPU-only.
    pub device_retries_total: u32,
    /// The longest one GPU wait may take (`Gpu::poll_timeout`); `None` keeps the `Gpu` default
    /// ([`crate::executor::gpu::DEFAULT_POLL_TIMEOUT`]). A longer wait counts as a device-level
    /// failure.
    pub poll_timeout: Option<Duration>,
    /// Runs every Fermat test under the Gerbicz error check: GPU buckets through
    /// `Runner::fermat_checked_async`, CPU buckets (`Backend::Cpu`, buckets smaller than
    /// `min_gpu_batch`, and buckets answered on the CPU after a GPU error or a device that could not
    /// be recovered) and the CPU re-checks of GPU verdicts through
    /// [`crate::executor::cpu::fermat_batch_gec`]. A candidate whose computation fails the check gets
    /// [`Verdict::Retest`] instead of a verdict, is counted in [`Report::gec_alarms`] and stays that
    /// way (the caller retests or arbitrates it). A GPU alarm is not re-checked on the CPU; a CPU
    /// re-check that alarms turns the candidate into an alarm too, since neither computation can then
    /// be trusted. Off by default; with it off nothing changes.
    pub gec: bool,
    /// Trial-divides every odd candidate by the odd primes up to this bound (at most
    /// [`SmallPrimes::MAX_BOUND`]) on the CPU first. One with such a factor, other than itself, is
    /// [`Verdict::Composite`] without a Fermat test and is counted in [`Report::sieved`] only: no GPU
    /// run, no Gerbicz check (there is no exponentiation to check) and no part in the `verify_rate`
    /// sampling. Buckets are formed from what is left, so a bucket can fall below `min_gpu_batch` and
    /// run on the CPU. A base-2 pseudoprime with a small factor, a probable prime without the sieve, is
    /// composite with it; no other verdict changes. Below 3 there is no odd prime and the sieve is off;
    /// 0, off, is the default.
    pub sieve: u32,
    /// Test only: destroy the next N freshly opened devices (the first one and re-opened ones)
    /// right after opening, which makes wgpu report them lost.
    #[cfg(feature = "fault-injection")]
    pub inject_loss_on_open: u32,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            backend: Backend::Auto,
            selector: AdapterSelector::default(),
            retune: false,
            scheme: tune::SchemeChoice::Auto,
            verify_rate: 4096,
            min_gpu_batch: 64,
            cpu_max_bits: DEFAULT_CPU_MAX_BITS,
            capacity: DEFAULT_CAPACITY,
            threads: 0,
            device_retries: 2,
            device_retries_total: 8,
            poll_timeout: None,
            gec: false,
            sieve: 0,
            #[cfg(feature = "fault-injection")]
            inject_loss_on_open: 0,
        }
    }
}

/// What [`Hybrid`] did, in counts.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Odd candidates of at least 3 found composite by trial division ([`Options::sieve`]). They are in
    /// no other count.
    pub sieved: u64,
    /// Odd candidates of at least 3 tested on the GPU. Degenerate inputs resolved by the verdict
    /// rules (below 2, even, 2) are in neither count. A bucket counts once, when its GPU run
    /// succeeded (a run lost with its device and redone does not count twice).
    pub gpu_tests: u64,
    /// Odd candidates of at least 3 tested on the CPU as the primary backend.
    pub cpu_tests: u64,
    /// CPU re-runs of GPU verdicts (every GPU PRP plus the sampled composites).
    pub rechecks: u64,
    /// GPU said PRP, CPU said composite (the CPU verdict was used).
    pub prp_disagreements: u64,
    /// GPU said composite, CPU said PRP (the CPU verdict was used).
    pub composite_disagreements: u64,
    /// GPU errors that sent a bucket to the CPU: an ordinary `Err` from autotuning or the runner, or a
    /// device that could not be recovered. Counted once, on the bucket that hit the error: later
    /// buckets of that bit length, or of a policy that has switched to the CPU, go straight to the
    /// CPU and are not counted again.
    pub gpu_errors: u64,
    /// Seconds spent in autotuning (inside `verdicts`).
    pub tune_secs: f64,
    /// Extra self-tests of a retargeted kernel: the tuner self-tests a shape at its class's
    /// representative length, and a shorter length can build a program with fewer limbs (32-bit
    /// kernels only), which is self-tested once per (limb class, limb count) before it is used, unless the
    /// cache remembers a recent pass.
    pub retarget_self_tests: u64,
    /// Limb classes autotuned (or loaded from the cache): one per distinct `tune::limb_class` among
    /// the GPU buckets, however many bit lengths share it.
    pub tuned_classes: u64,
    /// Device-level GPU failures seen on a device in use: a lost device, a timed-out wait (also
    /// counted in `poll_timeouts`) or an uncaptured wgpu error. Each one drops the device.
    pub device_losses: u64,
    /// Devices successfully re-opened after a device-level failure.
    pub device_recoveries: u64,
    /// Device-level failures that were a GPU wait longer than the poll timeout.
    pub poll_timeouts: u64,
    /// Candidates given [`Verdict::Retest`] with [`Options::gec`]: by a checked GPU run, a checked
    /// CPU run, or a checked CPU re-check of a GPU verdict. Each candidate counts once.
    pub gec_alarms: u64,
    /// Candidates tested on the CPU as the primary backend with the Gerbicz check
    /// ([`Options::gec`]); at most `cpu_tests`.
    pub cpu_checked: u64,
    /// CPU re-checks of GPU verdicts that ran with the Gerbicz check ([`Options::gec`]); at most
    /// `rechecks`.
    pub rechecks_checked: u64,
}

/// CPU verdicts for `nums` on `threads` threads (0 = all cores): with `gec` from the checked batch
/// [`crate::executor::cpu::fermat_batch_gec`] (an alarm is [`Verdict::Retest`]), adding the candidates
/// it tested to `checked`; otherwise from the plain [`crate::executor::cpu::fermat_batch`], which never
/// alarms.
fn cpu_verdicts(gec: bool, threads: usize, nums: &[BigUint], checked: &mut u64) -> Vec<Verdict> {
    if gec {
        *checked += nums.len() as u64;
        crate::executor::cpu::fermat_batch_gec(nums, threads)
    } else {
        crate::executor::cpu::fermat_batch(nums, threads)
    }
}

/// Counts the alarms in `verdicts` (the `bits`-bit candidates of one bucket, or of its CPU
/// re-checks) in `report.gec_alarms` and reports one [`Event::Alarms`] for them. Returns the number of
/// alarms; no alarm, no count and no event.
fn count_alarms(
    report: &mut Report,
    observer: &dyn Observer,
    bits: u32,
    verdicts: &[Verdict],
    source: AlarmSource,
) -> usize {
    let alarms = verdicts.iter().filter(|&&v| v == Verdict::Retest).count();
    if alarms == 0 {
        return 0;
    }
    report.gec_alarms += alarms as u64;
    observer.event(&Event::Alarms {
        count: alarms,
        of: verdicts.len(),
        bits,
        source,
    });
    alarms
}

/// What one GPU attempt at a bucket gave.
enum GpuRun {
    Done(Vec<Verdict>),
    /// Use the CPU: no GPU, a small bucket, small numbers, or an ordinary error (already counted).
    Cpu,
    /// The device failed; re-open it and re-run the bucket.
    DeviceFailure(String),
}

/// What to do with a healthy re-opened device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reopen {
    /// The same adapter: keep the tuned configurations.
    Keep,
    /// A different adapter: forget the tuned configurations (autotune and self-test again).
    Retune,
    /// Unusable under `Backend::Auto` (no subgroups): CPU for the rest of the process.
    CpuOnly,
    /// Unusable under `Backend::Gpu` (a different adapter without subgroups): `verdicts` fails.
    Fail,
}

/// The rule for a re-opened device. It mirrors [`Hybrid::open`], where `Auto` refuses an adapter
/// without subgroups and `Gpu` accepts any adapter. Under `Gpu`, a re-open that silently switched
/// to a different adapter without subgroups is refused: that is not the GPU the run was started on.
fn reopen_decision(backend: Backend, same_adapter: bool, has_subgroups: bool) -> Reopen {
    match (has_subgroups, same_adapter, backend) {
        (false, _, Backend::Auto | Backend::Cpu) => Reopen::CpuOnly,
        (false, false, Backend::Gpu) => Reopen::Fail,
        (false, true, Backend::Gpu) | (true, true, _) => Reopen::Keep,
        (true, false, _) => Reopen::Retune,
    }
}

/// Why an adapter that opened is not used, or `None`. Under [`Backend::Auto`] an adapter without
/// subgroups is not (its one-lane kernels can be slower than the CPU, which does the work). Under `Auto`
/// and [`Backend::Gpu`] alike, an adapter that lacks what the forced limb scheme needs is not either:
/// every autotune would fail on it, bucket after bucket, so it is refused once here, with the missing
/// capability named.
fn adapter_refusal(
    backend: Backend,
    caps: Caps,
    scheme: tune::SchemeChoice,
    adapter: &str,
) -> Option<String> {
    if backend == Backend::Auto && !caps.subgroups {
        return Some(format!("{adapter} lacks subgroup support"));
    }
    tune::scheme_refusal(caps, scheme).map(|why| format!("{adapter}: {why}"))
}

/// Whether a bucket of `count` candidates of `bits` bits goes to the GPU when there is one.
fn worth_the_gpu(opts: &Options, bits: u32, count: usize) -> bool {
    let small_numbers = opts.backend == Backend::Auto && bits <= opts.cpu_max_bits;
    count >= opts.min_gpu_batch && !small_numbers
}

/// How a recovery attempt ended.
enum Recovery {
    Recovered,
    CpuOnly,
    Fatal(String),
}

/// Whether `e`, returned by a GPU call on `gpu`, means the device itself failed.
fn device_failure(gpu: &Gpu, e: &str) -> bool {
    gpu.check_health().is_err() || is_device_error(e)
}

/// Self-tests `cfg` (the tuned shape `tuned` retargeted to some bit length of limb class `class`) when
/// it is a different program from the one the tuner self-tested, i.e. when its limb count differs
/// (13-bit kernels never differ within a class). It runs once per (class, limb count) and the outcome
/// is remembered in `done`, except when the device itself failed (that says nothing about `cfg`). With
/// `cache`, a recent pass it remembers counts unless `retune`, a new one is remembered there and a failure
/// withdraws it (see `tune::autotune`).
/// The test length is the largest the retargeted kernel supports, capped at the class's
/// representative length: `min(class_bits(class), cfg.r_bits() - 4)`. A 32-bit kernel has at least 4
/// limbs, so that length is at least 124 bits, above the self-test's 32-bit minimum.
#[allow(clippy::too_many_arguments)]
async fn retarget_check(
    gpu: &Gpu,
    cache: Option<&dyn Cache>,
    retune: bool,
    observer: &dyn Observer,
    done: &mut HashMap<(u32, u32), Result<(), String>>,
    report: &mut Report,
    class: u32,
    tuned: &KernelConfig,
    cfg: &KernelConfig,
) -> Result<(), String> {
    if cfg.limbs == tuned.limbs {
        return Ok(());
    }
    if let Some(known) = done.get(&(class, cfg.limbs)) {
        return known.clone();
    }
    if !retune && cache.is_some_and(|cache| tune::passed_recently(gpu, cfg, cache)) {
        done.insert((class, cfg.limbs), Ok(()));
        return Ok(());
    }
    let test_bits = tune::class_bits(class).min(cfg.r_bits().saturating_sub(4));
    let outcome = validate::self_test(gpu, *cfg, test_bits).await;
    if let Some(cache) = cache {
        match &outcome {
            Ok(()) => tune::remember_pass(gpu, cfg, cache),
            Err(_) => tune::withdraw_pass(gpu, cfg, cache),
        }
    }
    if let Err(e) = &outcome {
        // A device-level failure says nothing about `cfg`: not a verdict, not counted (the bucket is
        // redone after recovery and this check runs again).
        if device_failure(gpu, e) {
            return outcome;
        }
        // `e` already names the configuration (see `validate::self_test`).
        observer.event(&Event::RetargetFailed {
            test_bits,
            error: e,
        });
    }
    report.retarget_self_tests += 1;
    done.insert((class, cfg.limbs), outcome.clone());
    outcome
}

/// The hybrid policy: GPU first, CPU re-checks, CPU fallback. See the module docs.
pub struct Hybrid {
    opts: Options,
    /// The primes of `Options::sieve`; none when it is off.
    small_primes: SmallPrimes,
    cache: Option<Box<dyn Cache>>,
    observer: Box<dyn Observer>,
    gpu: Option<Gpu>,
    /// Why no GPU is in use (open failure, or no subgroups for `Auto`).
    gpu_err: Option<String>,
    /// Set when a device-level failure could not be recovered: CPU-only from then on.
    cpu_only: Option<String>,
    /// One runner per bit length (a runner bakes its exact `bits`), sized for the largest bucket of that
    /// length so far; `None` records that building it failed.
    runners: HashMap<u32, Option<Runner>>,
    /// The tuned kernel shape per limb class (`tune::limb_class`), shared by every bit length in the
    /// class; the error is why tuning the class failed. Kept across device re-opens.
    tuned: HashMap<u32, Result<KernelConfig, String>>,
    /// The outcome of the extra self-test of a retargeted kernel, per (limb class, limb count) of the
    /// retargeted kernel (see `retarget_check`). Cleared with `tuned`.
    retarget_checked: HashMap<(u32, u32), Result<(), String>>,
    report: Report,
    /// GPU composites seen over `Hybrid`'s life: every `Options::verify_rate`-th is re-checked on the CPU,
    /// however the candidates are split over `verdicts` calls.
    composites_seen: u64,
    /// Freshly opened devices still to destroy (`Options::inject_loss_on_open`).
    #[cfg(feature = "fault-injection")]
    inject_on_open: u32,
    /// Device re-opens left in the current `verdicts` call.
    reopens_left: u32,
    /// Device re-opens over `Hybrid`'s life (capped by `Options::device_retries_total`).
    reopens_done: u32,
    /// Test hook: the next recovery treats the re-opened device as a different adapter.
    #[cfg(feature = "fault-injection")]
    inject_adapter_change: bool,
}

impl Hybrid {
    /// Opens the policy: tries to open the GPU unless `opts.backend` is [`Backend::Cpu`]. A GPU that
    /// does not open is not an error here (see [`Hybrid::require_backend`]), and neither is one that
    /// cannot run the forced limb scheme (`Options::scheme`): it counts as unavailable, once. `cache` remembers tuning
    /// results between runs (`None` tunes every class once per `Hybrid`); `observer` receives
    /// everything that would otherwise be printed.
    pub async fn open(
        opts: Options,
        cache: Option<Box<dyn Cache>>,
        observer: Box<dyn Observer>,
    ) -> Hybrid {
        let mut h = Hybrid {
            #[cfg(feature = "fault-injection")]
            inject_on_open: opts.inject_loss_on_open,
            reopens_left: opts.device_retries,
            reopens_done: 0,
            #[cfg(feature = "fault-injection")]
            inject_adapter_change: false,
            small_primes: SmallPrimes::new(opts.sieve),
            opts,
            cache,
            observer,
            gpu: None,
            gpu_err: None,
            cpu_only: None,
            runners: HashMap::new(),
            tuned: HashMap::new(),
            retarget_checked: HashMap::new(),
            report: Report::default(),
            composites_seen: 0,
        };
        if h.opts.backend != Backend::Cpu {
            match h.open_device().await {
                Ok(g) => {
                    match adapter_refusal(h.opts.backend, g.caps(), h.opts.scheme, &g.describe()) {
                        Some(why) => h.gpu_err = Some(why),
                        None => h.gpu = Some(g),
                    }
                }
                Err(why) => h.gpu_err = Some(why),
            }
        }
        h
    }

    /// Opens the selected adapter with the policy's poll timeout (and the test hook applied).
    async fn open_device(&mut self) -> Result<Gpu, String> {
        #[cfg(not(target_arch = "wasm32"))]
        let mut gpu = Gpu::open(&self.opts.selector)?;
        #[cfg(target_arch = "wasm32")]
        let mut gpu = Gpu::open_async(&self.opts.selector).await?;
        if let Some(timeout) = self.opts.poll_timeout {
            gpu.set_poll_timeout(timeout);
        }
        #[cfg(feature = "fault-injection")]
        if self.inject_on_open > 0 {
            self.inject_on_open -= 1;
            self.observer.event(&Event::Injected {
                what: "destroying the freshly opened device",
            });
            gpu.device.destroy();
        }
        Ok(gpu)
    }

    fn cpu_threads(&self) -> usize {
        if self.opts.threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            self.opts.threads
        }
    }

    /// A line saying where tests run.
    pub fn describe(&self) -> String {
        match (&self.gpu, &self.gpu_err, &self.cpu_only) {
            (Some(g), _, _) => format!("GPU: {} [{:?}]", g.info.name, g.info.backend),
            (None, _, Some(why)) => {
                format!("CPU: {} threads (GPU disabled: {why})", self.cpu_threads())
            }
            (None, Some(why), None) if self.opts.backend == Backend::Gpu => {
                format!("GPU unavailable: {why}")
            }
            (None, Some(why), None) => format!(
                "CPU: {} threads (GPU unavailable: {why})",
                self.cpu_threads()
            ),
            (None, None, None) => format!("CPU: {} threads", self.cpu_threads()),
        }
    }

    /// Whether a GPU is in use (the backend resolved to the GPU rather than the CPU, and the policy
    /// has not switched to the CPU after an unrecoverable device failure).
    pub fn gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    /// Test only: destroys the current device (wgpu then reports it lost), as if the driver had
    /// lost it. The next GPU bucket detects the loss and recovers.
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub fn inject_device_loss(&mut self) {
        if let Some(g) = &self.gpu {
            self.observer.event(&Event::Injected {
                what: "destroying the current device",
            });
            g.device.destroy();
        }
    }

    /// Test only: the next GPU wait behaves as if `Device::poll` had panicked, as wgpu 30 does on
    /// a real driver-side loss (see `Gpu::inject_poll_panic`).
    #[doc(hidden)]
    #[cfg(all(feature = "fault-injection", not(target_arch = "wasm32")))]
    pub fn inject_poll_panic(&mut self) {
        if let Some(g) = &self.gpu {
            self.observer.event(&Event::Injected {
                what: "the next GPU wait panics",
            });
            g.inject_poll_panic();
        }
    }

    /// Test only: the next recovery treats the re-opened device as a different adapter (one host
    /// cannot portably make `Gpu::open` return another adapter).
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub fn inject_adapter_change(&mut self) {
        self.inject_adapter_change = true;
    }

    /// What was done so far.
    pub fn report(&self) -> Report {
        self.report.clone()
    }

    /// Answers the `bits`-bit bucket `nums` on the CPU (checked with `Options::gec`; alarms are
    /// counted in `gec_alarms`, with one event per bucket).
    fn cpu(&mut self, bits: u32, nums: &[BigUint]) -> Vec<Verdict> {
        self.report.cpu_tests += nums.len() as u64;
        let verdicts = cpu_verdicts(
            self.opts.gec,
            self.opts.threads,
            nums,
            &mut self.report.cpu_checked,
        );
        count_alarms(
            &mut self.report,
            &*self.observer,
            bits,
            &verdicts,
            AlarmSource::Cpu,
        );
        verdicts
    }

    /// Fails if the GPU backend was demanded ([`Backend::Gpu`]) but could not be opened. `verdicts`
    /// checks this too; callers that may never call it (an empty input) check it up front.
    pub fn require_backend(&self) -> Result<(), Error> {
        if self.opts.backend == Backend::Gpu
            && let Some(why) = &self.gpu_err
        {
            return Err(Error::Failed(format!(
                "GPU backend requested but unavailable: {why}"
            )));
        }
        Ok(())
    }

    async fn verdicts_impl(&mut self, ns: &[BigUint]) -> Result<Vec<Verdict>, Error> {
        self.require_backend()?;
        self.reopens_left = self.opts.device_retries;
        let two = BigUint::from(2u32);
        let mut out = vec![Verdict::Composite; ns.len()];
        let factors = factor_batch(&self.small_primes, ns, self.opts.threads);
        let mut buckets: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (i, n) in ns.iter().enumerate() {
            if n < &two || !n.bit(0) {
                out[i] = Verdict::from_prp(n == &two);
            } else if factors[i].is_some() {
                self.report.sieved += 1;
            } else {
                buckets
                    .entry(u32::try_from(n.bits()).unwrap_or(u32::MAX))
                    .or_default()
                    .push(i);
            }
        }
        for (bits, idx) in buckets {
            let nums: Vec<BigUint> = idx.iter().map(|&i| ns[i].clone()).collect();
            let verdicts = loop {
                match self.try_gpu(bits, &nums).await {
                    GpuRun::Done(v) => break v,
                    GpuRun::Cpu => break self.cpu(bits, &nums),
                    // Re-run the whole bucket on the re-opened device, or answer it on the CPU.
                    GpuRun::DeviceFailure(why) => match self.recover(bits, &why).await {
                        Recovery::Recovered => {}
                        Recovery::CpuOnly => {
                            self.report.gpu_errors += 1;
                            break self.cpu(bits, &nums);
                        }
                        Recovery::Fatal(e) => return Err(Error::Failed(e)),
                    },
                }
            };
            for (&i, v) in idx.iter().zip(verdicts) {
                out[i] = v;
            }
        }
        Ok(out)
    }

    /// After a device-level failure on the `bits`-bit bucket: drops the device and every runner and
    /// re-opens the device, at most `reopens_left` times in this call and `device_retries_total`
    /// times over `Hybrid`'s life. On the same adapter the tuned configurations are kept; on a
    /// different one they are dropped, so the next bucket autotunes and self-tests again, and the
    /// `Auto`/subgroup rule of [`Hybrid::open`] applies (see `reopen_decision`).
    async fn recover(&mut self, bits: u32, why: &str) -> Recovery {
        self.report.device_losses += 1;
        if self.gpu.as_ref().is_some_and(Gpu::is_poisoned) {
            self.report.poll_timeouts += 1;
        }
        self.observer.event(&Event::DeviceFailed { bits, why });
        // Runners first: they hold the old device's buffers. A poisoned or driver-lost Gpu leaks
        // its device on drop instead of blocking (see `Gpu`).
        self.runners.clear();
        let lost_info = self.gpu.take().map(|g| g.info.clone());
        while self.reopens_left > 0 && self.reopens_done < self.opts.device_retries_total {
            self.reopens_left -= 1;
            self.reopens_done += 1;
            let g = match self.open_device().await {
                Ok(g) => g,
                Err(e) => {
                    self.observer.event(&Event::ReopenFailed { error: &e });
                    continue;
                }
            };
            if let Err(e) = g.check_health() {
                self.observer.event(&Event::ReopenedUnusable { error: &e });
                continue;
            }
            #[cfg(feature = "fault-injection")]
            let forced_change = std::mem::take(&mut self.inject_adapter_change);
            #[cfg(not(feature = "fault-injection"))]
            let forced_change = false;
            let same = !forced_change
                && lost_info
                    .as_ref()
                    .is_some_and(|old| same_adapter(old, &g.info));
            match reopen_decision(self.opts.backend, same, g.has_subgroups) {
                Reopen::Keep => {}
                Reopen::Retune => {
                    self.observer.event(&Event::DifferentAdapter {
                        adapter: &g.describe(),
                    });
                    self.tuned.clear();
                    self.retarget_checked.clear();
                }
                Reopen::CpuOnly => {
                    let reason = format!(
                        "the re-opened GPU {} lacks subgroup support (after: {why})",
                        g.describe()
                    );
                    self.observer.event(&Event::CpuOnly { reason: &reason });
                    self.cpu_only = Some(reason);
                    return Recovery::CpuOnly;
                }
                Reopen::Fail => {
                    let reason = format!(
                        "the GPU device failed ({why}) and re-opening it gave a different adapter without subgroup support: {}",
                        g.describe()
                    );
                    self.observer.event(&Event::Unavailable { reason: &reason });
                    self.gpu_err = Some(reason.clone());
                    return Recovery::Fatal(format!(
                        "GPU backend requested but unavailable: {reason}"
                    ));
                }
            }
            self.report.device_recoveries += 1;
            self.observer.event(&Event::Reopened {
                adapter: &g.describe(),
                bits,
            });
            self.gpu = Some(g);
            return Recovery::Recovered;
        }
        let limit = if self.reopens_done >= self.opts.device_retries_total {
            format!(
                "the policy's limit of {} re-opens (device_retries_total) is used up",
                self.opts.device_retries_total
            )
        } else {
            format!(
                "not recovered within {} re-opens in this call (device_retries)",
                self.opts.device_retries
            )
        };
        let reason = format!("device failure, {limit}: {why}");
        self.observer.event(&Event::CpuOnly { reason: &reason });
        self.cpu_only = Some(reason);
        Recovery::CpuOnly
    }

    /// Runs the bucket on the GPU with integrity checks. `Cpu` means "use the CPU": the GPU is not
    /// in play for this bucket, or autotuning / `Runner::new_async` / `Runner::fermat_async` returned an
    /// ordinary `Err` (counted in `gpu_errors`, then the bucket is redone on the CPU).
    /// `DeviceFailure` means the device itself failed (lost, a timed-out wait, an uncaptured wgpu
    /// error): nothing of the attempt is kept, a failed tuning is not cached, and the caller
    /// re-opens the device and calls again.
    async fn try_gpu(&mut self, bits: u32, nums: &[BigUint]) -> GpuRun {
        let Some(gpu) = self.gpu.as_ref() else {
            return GpuRun::Cpu;
        };
        // The GPU can run any bit length from 2 (n = 3) up; buckets only hold odd n >= 3.
        if !worth_the_gpu(&self.opts, bits, nums.len()) {
            return GpuRun::Cpu;
        }
        let capacity = capacity_for(nums.len(), self.opts.capacity);
        let usable = match self.runners.get(&bits) {
            Some(Some(runner)) => !runner.outgrown_by(capacity),
            Some(None) => true,
            None => false,
        };
        if !usable {
            self.runners.remove(&bits);
            let t = Instant::now();
            // Tune once per limb class, not per bit length; the Runner is still per exact length.
            let class = tune::limb_class(bits);
            if !self.tuned.contains_key(&class) {
                let tuned = tune::autotune(
                    gpu,
                    bits,
                    self.cache.as_deref(),
                    self.opts.retune,
                    self.opts.scheme,
                    &*self.observer,
                )
                .await
                .map(|t| t.cfg);
                if let Err(e) = &tuned
                    && device_failure(gpu, e)
                {
                    self.report.tune_secs += t.elapsed().as_secs_f64();
                    return GpuRun::DeviceFailure(e.clone());
                }
                self.report.tuned_classes += 1;
                self.tuned.insert(class, tuned);
            }
            let built = match self.tuned[&class].clone() {
                // The class's kernel shape (scheme, tpi, wg) at this exact length. A 32-bit kernel's
                // limb count can be smaller than at the class's representative length, and that is a
                // different program from the one the tuner self-tested: check it once first.
                Ok(tuned) => {
                    let cfg = tuned.retarget(bits);
                    match retarget_check(
                        gpu,
                        self.cache.as_deref(),
                        self.opts.retune,
                        &*self.observer,
                        &mut self.retarget_checked,
                        &mut self.report,
                        class,
                        &tuned,
                        &cfg,
                    )
                    .await
                    {
                        Ok(()) => {
                            let built = self.build_runner(gpu, cfg, bits, capacity).await;
                            if let (Err(_), Some(cache)) = (&built, &self.cache) {
                                tune::withdraw_pass(gpu, &cfg, &**cache);
                            }
                            built
                        }
                        Err(e) => Err(e),
                    }
                }
                Err(e) => Err(e),
            };
            self.report.tune_secs += t.elapsed().as_secs_f64();
            if let Err(e) = &built {
                if device_failure(gpu, e) {
                    return GpuRun::DeviceFailure(e.clone());
                }
                self.observer.event(&Event::GpuUnusable { bits, error: e });
                self.report.gpu_errors += 1;
            }
            self.runners.insert(bits, built.ok());
        }
        let Some(runner) = self.runners.get_mut(&bits).and_then(Option::as_mut) else {
            return GpuRun::Cpu;
        };
        let (gec, threads) = (self.opts.gec, self.opts.threads);
        let mut rechecks = Rechecks::new(self.opts.verify_rate, self.composites_seen);
        let mut on_chunk = |nums: &[BigUint], verdicts: &[Verdict]| {
            rechecks.chunk(nums, verdicts, |subset, checked| {
                cpu_verdicts(gec, threads, subset, checked)
            });
        };
        let run = runner
            .fermat_with_async(gpu, nums, gec, &mut on_chunk)
            .await;
        if let (Err(_), Some(cache)) = (&run, &self.cache) {
            tune::withdraw_pass(gpu, &runner.config(), &**cache);
        }
        let verdicts = match run {
            Ok(v) => v,
            Err(e) if device_failure(gpu, &e) => return GpuRun::DeviceFailure(e),
            Err(e) => {
                self.observer.event(&Event::GpuBucketFailed {
                    bits,
                    candidates: nums.len(),
                    error: &e,
                });
                // The runner's buffers may be in an unknown state: drop it, later buckets use the CPU.
                self.runners.insert(bits, None);
                self.report.gpu_errors += 1;
                return GpuRun::Cpu;
            }
        };
        self.report.gpu_tests += nums.len() as u64;
        self.composites_seen = rechecks.composites_seen;
        let wrong = |r: &Report| r.prp_disagreements + r.composite_disagreements + r.gec_alarms;
        let before = wrong(&self.report);
        let verdicts = rechecks.settle(bits, verdicts, &mut self.report, &*self.observer);
        if let Some(cache) = &self.cache
            && wrong(&self.report) > before
        {
            tune::withdraw_pass(gpu, &runner.config(), &**cache);
        }
        GpuRun::Done(verdicts)
    }

    /// The runner for `bits`-bit candidates, `capacity` a dispatch, with kernel configuration `cfg` (the Gerbicz state too
    /// with `Options::gec`).
    async fn build_runner(
        &self,
        gpu: &Gpu,
        cfg: KernelConfig,
        bits: u32,
        capacity: u32,
    ) -> Result<Runner, String> {
        let mut runner = Runner::new_async(gpu, cfg, bits, capacity).await?;
        runner.set_threads(self.opts.threads);
        if self.opts.gec {
            runner.enable_gec_async(gpu).await?;
        }
        Ok(runner)
    }
}

impl PrimalityTest for Hybrid {
    /// The verdicts of `ns`, in order. Any `n` is accepted: below 2 or even (other than 2) is
    /// composite, 2 is prime. Fails only when the GPU backend was demanded and is gone.
    async fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<Verdict>, Error> {
        self.verdicts_impl(ns).await
    }
}

/// The CPU re-checks of one GPU run over a bucket. [`Rechecks::chunk`] takes the run's verdicts chunk by
/// chunk, while the GPU is on a later one, and re-runs every `Verdict::ProbablePrime` and every
/// `verify_rate`-th composite on the CPU; [`Rechecks::settle`] applies the answers once the run has
/// succeeded. Until then nothing leaves it, so the re-checks of a run that failed are dropped with it.
struct Rechecks {
    verify_rate: u32,
    /// GPU composites seen over `Hybrid`'s whole life, this run's included, so a caller that sends few
    /// candidates per `verdicts` call is sampled at the same rate.
    composites_seen: u64,
    /// Candidates of the chunks seen so far.
    seen: usize,
    /// The re-checked candidates' indices in the bucket, ascending.
    picked: Vec<usize>,
    /// The CPU's verdict of each.
    truth: Vec<Verdict>,
    /// How many of them ran with the Gerbicz check.
    checked: u64,
}

impl Rechecks {
    fn new(verify_rate: u32, composites_seen: u64) -> Rechecks {
        Rechecks {
            verify_rate,
            composites_seen,
            seen: 0,
            picked: Vec::new(),
            truth: Vec::new(),
            checked: 0,
        }
    }

    /// Re-checks one chunk with `cpu_check`, which answers one verdict per candidate of the slice it
    /// gets, adds those that ran with the Gerbicz check to its counter, and alarms only when it is such
    /// a run (`Options::gec`). A `Verdict::Retest`, and an outcome this policy does not know, is never
    /// passed to it.
    fn chunk(
        &mut self,
        nums: &[BigUint],
        verdicts: &[Verdict],
        cpu_check: impl FnOnce(&[BigUint], &mut u64) -> Vec<Verdict>,
    ) {
        let mut subset = Vec::new();
        for (i, (n, v)) in nums.iter().zip(verdicts).enumerate() {
            let pick = match v {
                Verdict::ProbablePrime => true,
                Verdict::Composite => {
                    self.composites_seen += 1;
                    self.verify_rate > 0
                        && self
                            .composites_seen
                            .is_multiple_of(u64::from(self.verify_rate))
                }
                _ => false,
            };
            if pick {
                self.picked.push(self.seen + i);
                subset.push(n.clone());
            }
        }
        self.seen += nums.len();
        self.truth.extend(cpu_check(&subset, &mut self.checked));
    }

    /// The bucket's verdicts after the re-checks: a disagreement is counted and replaced by the CPU
    /// verdict. A `Verdict::Retest` is counted in `report.gec_alarms` (one event per bucket) and stays an
    /// alarm: the caller retests or arbitrates it. A re-check that alarms makes the candidate an alarm
    /// (counted in `gec_alarms`, not a disagreement): neither computation can then be trusted.
    fn settle(
        self,
        bits: u32,
        mut verdicts: Vec<Verdict>,
        report: &mut Report,
        observer: &dyn Observer,
    ) -> Vec<Verdict> {
        // `Verdict` is `#[non_exhaustive]`: an outcome this policy does not know is untrustworthy, so
        // it becomes a retest here, which is counted, never re-checked and reported as a retest.
        for v in &mut verdicts {
            if !matches!(
                v,
                Verdict::Composite | Verdict::ProbablePrime | Verdict::Retest
            ) {
                *v = Verdict::Retest;
            }
        }
        count_alarms(report, observer, bits, &verdicts, AlarmSource::Gpu);
        report.rechecks += self.picked.len() as u64;
        report.rechecks_checked += self.checked;
        count_alarms(report, observer, bits, &self.truth, AlarmSource::Recheck);
        for (i, cpu) in self.picked.into_iter().zip(self.truth) {
            if cpu == Verdict::Retest {
                verdicts[i] = Verdict::Retest;
                continue;
            }
            if verdicts[i] != cpu {
                if verdicts[i] == Verdict::ProbablePrime {
                    report.prp_disagreements += 1;
                } else {
                    report.composite_disagreements += 1;
                }
                observer.event(&Event::Disagreement {
                    bits,
                    gpu: verdicts[i],
                    cpu,
                });
                verdicts[i] = cpu;
            }
        }
        verdicts
    }
}

// The integration tests' helpers (the skip rule, the device from the environment). Declared here, not
// inside `mod tests`: a `#[path]` in an inline module resolves through a directory that does not
// exist, which only Windows tolerates.
/// Whichever primality method was chosen: the set is closed (it lives here, above both the methods and
/// [`Hybrid`], so it can hold either), so this is an enum rather than a boxed
/// trait object (`async fn` in a trait is not object-safe), which costs nothing and works on wasm.
#[non_exhaustive]
pub enum AnyPrimalityTest {
    /// The base-2 Fermat test.
    Fermat(Fermat),
    /// The hybrid policy: GPU first, CPU re-checks and fallback.
    Hybrid(Box<Hybrid>),
}

impl From<Hybrid> for AnyPrimalityTest {
    fn from(h: Hybrid) -> AnyPrimalityTest {
        AnyPrimalityTest::Hybrid(Box::new(h))
    }
}

impl From<Fermat> for AnyPrimalityTest {
    fn from(f: Fermat) -> AnyPrimalityTest {
        AnyPrimalityTest::Fermat(f)
    }
}

impl PrimalityTest for AnyPrimalityTest {
    async fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<Verdict>, Error> {
        match self {
            AnyPrimalityTest::Fermat(f) => f.verdicts(ns).await,
            AnyPrimalityTest::Hybrid(h) => h.verdicts(ns).await,
        }
    }
}

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod test_common;

#[cfg(test)]
mod tests {
    use super::test_common as common;
    use super::*;
    use crate::observe::Silent;
    use crate::scheme::LimbScheme;
    use std::cell::RefCell;

    const NO_INT64: Caps = Caps {
        subgroups: true,
        int64: false,
    };

    #[test]
    fn a_forced_limb_scheme_the_adapter_lacks_makes_it_unusable_under_auto_and_gpu() {
        let forced = tune::SchemeChoice::Only(LimbScheme::Limb32);
        for backend in [Backend::Auto, Backend::Gpu] {
            let why = adapter_refusal(backend, NO_INT64, forced, "Some GPU").unwrap();
            assert!(
                why.starts_with("Some GPU:") && why.contains("32-bit") && why.contains("int64"),
                "{why}"
            );
        }
    }

    #[test]
    fn an_adapter_is_refused_only_for_what_the_choice_and_backend_need() {
        use tune::SchemeChoice::{Auto, Only};
        // Without 64-bit integers: fine unless 32-bit limbs are forced.
        assert_eq!(adapter_refusal(Backend::Auto, NO_INT64, Auto, "g"), None);
        assert_eq!(
            adapter_refusal(Backend::Gpu, NO_INT64, Only(LimbScheme::Limb13), "g"),
            None
        );
        // Without subgroups: `Auto` keeps the CPU, `Gpu` runs the one-lane 13-bit kernels, and the
        // 32-bit kernels, which are all cooperative, are refused.
        let none = Caps::default();
        let why = adapter_refusal(Backend::Auto, none, Auto, "g").unwrap();
        assert_eq!(why, "g lacks subgroup support");
        for scheme in [Auto, Only(LimbScheme::Limb13)] {
            assert_eq!(adapter_refusal(Backend::Gpu, none, scheme, "g"), None);
        }
        let int64 = Caps {
            subgroups: false,
            int64: true,
        };
        let why = adapter_refusal(Backend::Gpu, int64, Only(LimbScheme::Limb32), "g").unwrap();
        assert!(why.contains("32-bit") && why.contains("subgroups"), "{why}");
    }

    #[test]
    fn auto_keeps_small_numbers_on_the_cpu_and_a_demanded_gpu_takes_them() {
        let opts = |backend, cpu_max_bits| Options {
            backend,
            cpu_max_bits,
            min_gpu_batch: 10,
            ..Options::default()
        };
        let auto = opts(Backend::Auto, 64);
        assert!(!worth_the_gpu(&auto, 2, 1 << 20));
        assert!(!worth_the_gpu(&auto, 64, 1 << 20));
        assert!(worth_the_gpu(&auto, 65, 10));
        assert!(!worth_the_gpu(&auto, 65, 9), "a small bucket");
        assert!(worth_the_gpu(&opts(Backend::Auto, 0), 2, 10), "rule off");
        let gpu = opts(Backend::Gpu, 64);
        assert!(worth_the_gpu(&gpu, 2, 10), "the caller asked for the GPU");
        assert!(!worth_the_gpu(&gpu, 2, 9));
        assert_eq!(Options::default().cpu_max_bits, DEFAULT_CPU_MAX_BITS);
    }

    /// Runs `Rechecks` with a fake CPU that calls exactly the candidates in `primes` probable
    /// primes. Returns the verdicts, the report and the candidates the fake CPU was asked about.
    fn pass(
        verdicts: &[Verdict],
        primes: &[u32],
        verify_rate: u32,
        seen_before: u64,
    ) -> (Vec<Verdict>, Report, Vec<u32>, u64) {
        pass_with(verdicts, primes, &[], verify_rate, seen_before)
    }

    /// `pass` whose fake CPU also raises a GEC alarm on the candidates in `alarms`. The outcome must not
    /// depend on how the bucket is split into chunks.
    fn pass_with(
        verdicts: &[Verdict],
        primes: &[u32],
        alarms: &[u32],
        verify_rate: u32,
        seen_before: u64,
    ) -> (Vec<Verdict>, Report, Vec<u32>, u64) {
        let run = |per| pass_chunked(verdicts, primes, alarms, verify_rate, seen_before, per);
        let whole = run(verdicts.len().max(1));
        for per in 1..verdicts.len() {
            assert_eq!(
                format!("{:?}", run(per)),
                format!("{whole:?}"),
                "chunks of {per}"
            );
        }
        whole
    }

    fn pass_chunked(
        verdicts: &[Verdict],
        primes: &[u32],
        alarms: &[u32],
        verify_rate: u32,
        seen_before: u64,
        per: usize,
    ) -> (Vec<Verdict>, Report, Vec<u32>, u64) {
        // Candidate i is the number 1000 + i, so a recheck names its position.
        let nums: Vec<BigUint> = (0..verdicts.len() as u32)
            .map(|i| BigUint::from(1000 + i))
            .collect();
        let asked = RefCell::new(Vec::new());
        let mut report = Report::default();
        let mut rechecks = Rechecks::new(verify_rate, seen_before);
        for (nums, verdicts) in nums.chunks(per).zip(verdicts.chunks(per)) {
            rechecks.chunk(nums, verdicts, |subset, _| {
                subset
                    .iter()
                    .map(|n| {
                        let id = u32::try_from(n).unwrap() - 1000;
                        asked.borrow_mut().push(id);
                        if alarms.contains(&id) {
                            Alarm
                        } else {
                            Verdict::from_prp(primes.contains(&id))
                        }
                    })
                    .collect()
            });
        }
        let seen = rechecks.composites_seen;
        let out = rechecks.settle(12, verdicts.to_vec(), &mut report, &Silent);
        (out, report, asked.into_inner(), seen)
    }

    use Verdict::{Composite, ProbablePrime as Prp, Retest as Alarm};

    /// Records every event as its `Debug` text.
    #[derive(Default)]
    struct Recorder(RefCell<Vec<String>>);

    impl Observer for Recorder {
        fn event(&self, event: &Event<'_>) {
            self.0.borrow_mut().push(format!("{event:?}"));
        }
    }

    #[test]
    fn an_alarm_stays_an_alarm_is_counted_once_and_is_never_rechecked() {
        // The fake CPU calls everything prime: an alarm that were re-checked would be overruled.
        let (out, report, asked, seen) = pass(&[Composite, Alarm, Prp, Alarm], &[0, 1, 2, 3], 1, 0);
        assert_eq!(out, [Prp, Alarm, Prp, Alarm]);
        assert_eq!(report.gec_alarms, 2, "counted once each");
        assert_eq!(asked, [0, 2], "an alarm is never passed to the CPU");
        assert_eq!(
            seen, 1,
            "an alarm is not a composite for the sampling counter"
        );
        assert_eq!(
            report.composite_disagreements, 1,
            "the composite at 0 was wrong"
        );
        assert_eq!(report.prp_disagreements, 0);
        // Alarms only, with every composite sampled: nothing reaches the CPU at all.
        let (out, report, asked, _) = pass(&[Alarm, Alarm], &[], 1, 0);
        assert_eq!(out, [Alarm, Alarm]);
        assert_eq!((report.gec_alarms, report.rechecks), (2, 0));
        assert!(asked.is_empty());
    }

    #[test]
    fn a_prp_the_cpu_calls_composite_becomes_composite() {
        let (out, report, asked, _) = pass(&[Prp, Prp], &[1], 0, 0);
        assert_eq!(out, [Composite, Prp]);
        assert_eq!(report.prp_disagreements, 1);
        assert_eq!(report.composite_disagreements, 0);
        assert_eq!(asked, [0, 1]);
    }

    #[test]
    fn a_sampled_composite_the_cpu_calls_prime_becomes_prp_and_the_sampling_spans_calls() {
        // Every 3rd composite of the whole call is sampled; two were already seen, so the first
        // composite of this bucket (index 0) is the 3rd and the last one (index 4) is the 6th.
        let verdicts = [Composite, Composite, Alarm, Composite, Composite];
        let (out, report, asked, seen) = pass(&verdicts, &[0, 4], 3, 2);
        assert_eq!(seen, 6);
        assert_eq!(asked, [0, 4], "the 3rd and 6th composites of the call");
        assert_eq!(out, [Prp, Composite, Alarm, Composite, Prp]);
        assert_eq!(report.composite_disagreements, 2);
        assert_eq!(report.prp_disagreements, 0);
        // The same bucket with a fresh counter samples the 3rd composite only (index 3).
        let (_, _, asked, seen) = pass(&verdicts, &[], 3, 0);
        assert_eq!((asked, seen), (vec![3], 4));
    }

    #[test]
    fn rechecks_counts_exactly_the_checked_candidates() {
        // PRPs at 0 and 4, composites at 1, 2, 3, 5 (sampled: every 2nd, so 2 and 5), an alarm at 6.
        let verdicts = [Prp, Composite, Composite, Composite, Prp, Composite, Alarm];
        let (out, report, asked, _) = pass(&verdicts, &[0, 4], 2, 0);
        assert_eq!(asked, [0, 2, 4, 5]);
        assert_eq!(report.rechecks, 4);
        assert_eq!(
            (report.prp_disagreements, report.composite_disagreements),
            (0, 0)
        );
        assert_eq!(out, verdicts);
        assert_eq!(report.gec_alarms, 1);
    }

    #[test]
    fn verify_rate_0_rechecks_only_the_prps() {
        let verdicts = [Composite, Prp, Composite, Alarm, Prp];
        let (out, report, asked, seen) = pass(&verdicts, &[1, 4, 0], 0, 0);
        assert_eq!(asked, [1, 4]);
        assert_eq!(report.rechecks, 2);
        assert_eq!(out, verdicts, "an unchecked composite is left alone");
        assert_eq!(seen, 2, "composites are still counted");
    }

    #[test]
    fn a_cpu_recheck_alarm_turns_the_candidate_into_an_alarm_counted_once() {
        // A GPU PRP (0) and a sampled GPU composite (2) whose CPU re-checks alarm: neither side can be
        // trusted, so both become alarms. The PRP at 1 is confirmed.
        let (out, report, asked, _) = pass_with(&[Prp, Prp, Composite], &[1], &[0, 2], 1, 0);
        assert_eq!(out, [Alarm, Prp, Alarm]);
        assert_eq!(asked, [0, 1, 2]);
        assert_eq!(report.gec_alarms, 2, "each alarm counted once");
        assert_eq!(report.rechecks, 3);
        assert_eq!(
            (report.prp_disagreements, report.composite_disagreements),
            (0, 0),
            "an alarm is not a disagreement"
        );
        // A GPU alarm next to a re-check alarm: two alarms, both counted once.
        let (out, report, asked, _) = pass_with(&[Alarm, Prp], &[], &[1], 0, 0);
        assert_eq!(out, [Alarm, Alarm]);
        assert_eq!(asked, [1]);
        assert_eq!(report.gec_alarms, 2);
    }

    #[test]
    fn the_cpu_runs_the_checked_batch_exactly_when_gec_is_on() {
        // Primes, composites, base-2 pseudoprimes (341, 561) and a 127-bit Mersenne prime.
        let mut nums: Vec<BigUint> = [5u32, 7, 9, 341, 561, 1105, 65_537]
            .map(BigUint::from)
            .to_vec();
        nums.push((BigUint::from(1u32) << 127u32) - 1u32);
        let want: Vec<Verdict> = nums
            .iter()
            .map(|n| Verdict::from_prp(megamath_support::fermat_base2(n)))
            .collect();
        let mut checked = 0;
        assert_eq!(cpu_verdicts(false, 2, &nums, &mut checked), want);
        assert_eq!(checked, 0, "gec off: the checked batch never runs");
        assert_eq!(cpu_verdicts(true, 2, &nums, &mut checked), want);
        assert_eq!(
            checked,
            nums.len() as u64,
            "gec on: every candidate is checked"
        );
        // A clean checked run never alarms, so the counter is what tells the two batches apart.
    }

    /// The candidates 7 (prime), 9, 11 (prime) and 15 with GPU verdicts Prp, Composite, Composite
    /// (wrong) and Alarm, through the real CPU re-check with every composite sampled.
    fn real_recheck(gec: bool) -> (Vec<Verdict>, Report) {
        let nums = [7u32, 9, 11, 15].map(BigUint::from);
        let verdicts = vec![Prp, Composite, Composite, Alarm];
        let mut report = Report::default();
        let mut rechecks = Rechecks::new(1, 0);
        rechecks.chunk(&nums, &verdicts, |subset, checked| {
            cpu_verdicts(gec, 2, subset, checked)
        });
        let out = rechecks.settle(4, verdicts, &mut report, &Silent);
        (out, report)
    }

    #[test]
    fn the_real_recheck_is_the_checked_one_exactly_when_gec_is_on() {
        for gec in [false, true] {
            let (out, report) = real_recheck(gec);
            assert_eq!(out, [Prp, Composite, Prp, Alarm], "gec {gec}");
            assert_eq!(report.rechecks, 3, "the alarm is not re-checked");
            assert_eq!(report.composite_disagreements, 1);
            assert_eq!(report.gec_alarms, 1, "only the GPU alarm");
            assert_eq!(
                report.rechecks_checked,
                if gec { 3 } else { 0 },
                "gec {gec}"
            );
            assert_eq!(report.cpu_checked, 0, "re-checks are not primary CPU tests");
        }
    }

    #[test]
    fn count_alarms_counts_each_alarm_once_and_reports_one_event() {
        let mut report = Report::default();
        let rec = Recorder::default();
        let mut count = |bits: u32, verdicts: &[Verdict], source| {
            count_alarms(&mut report, &rec, bits, verdicts, source)
        };
        assert_eq!(
            count(12, &[Prp, Alarm, Composite, Alarm], AlarmSource::Cpu),
            2
        );
        assert_eq!(count(9, &[Alarm], AlarmSource::Gpu), 1);
        assert_eq!(count(12, &[Prp, Composite], AlarmSource::Cpu), 0);
        assert_eq!(count(12, &[], AlarmSource::Recheck), 0);
        assert_eq!(report.gec_alarms, 3, "no alarm, no count");
        assert_eq!(
            rec.0.into_inner(),
            [
                "Alarms { count: 2, of: 4, bits: 12, source: Cpu }",
                "Alarms { count: 1, of: 1, bits: 9, source: Gpu }",
            ],
            "no alarm, no event"
        );
    }

    #[test]
    fn a_disagreement_is_reported_with_both_verdicts() {
        let rec = Recorder::default();
        let nums = [BigUint::from(1000u32), BigUint::from(1001u32)];
        let mut report = Report::default();
        let verdicts = vec![Prp, Composite];
        let mut rechecks = Rechecks::new(1, 0);
        rechecks.chunk(&nums, &verdicts, |subset, _| {
            subset
                .iter()
                .map(|n| Verdict::from_prp(n == &BigUint::from(1001u32)))
                .collect()
        });
        let out = rechecks.settle(12, verdicts, &mut report, &rec);
        assert_eq!(out, [Composite, Prp]);
        assert_eq!(
            rec.0.into_inner(),
            [
                "Disagreement { bits: 12, gpu: ProbablePrime, cpu: Composite }",
                "Disagreement { bits: 12, gpu: Composite, cpu: ProbablePrime }",
            ]
        );
    }

    #[test]
    fn the_same_adapter_keeps_its_tuning_and_a_different_one_is_retuned() {
        for backend in [Backend::Auto, Backend::Gpu] {
            assert_eq!(
                reopen_decision(backend, true, true),
                Reopen::Keep,
                "{backend:?}"
            );
            assert_eq!(
                reopen_decision(backend, false, true),
                Reopen::Retune,
                "{backend:?}"
            );
        }
    }

    #[test]
    fn a_retargeted_kernel_is_self_tested_once_and_a_failure_is_remembered() {
        use crate::kernel::Variant;
        use crate::scheme::LimbScheme;
        let gpu = match common::gpu_from_env() {
            Ok(g) => g,
            Err(e) => {
                common::skip(format!("no adapter: {e}"));
                return;
            }
        };
        let mut done = HashMap::new();
        let mut report = Report::default();
        let check = async |done: &mut HashMap<(u32, u32), Result<(), String>>,
                           report: &mut Report,
                           tuned: &KernelConfig,
                           cfg: &KernelConfig| {
            retarget_check(&gpu, None, false, &Silent, done, report, 20, tuned, cfg).await
        };
        // Same limb count as the tuned shape: the same program, nothing to test.
        let tuned =
            KernelConfig::for_bits_scheme(LimbScheme::Limb13, 256, 8, 64, Variant::Unrolled);
        assert!(
            pollster::block_on(check(&mut done, &mut report, &tuned, &tuned.retarget(252))).is_ok()
        );
        assert_eq!(report.retarget_self_tests, 0);
        // A different limb count whose self-test fails (the workgroup size is invalid): the error is
        // returned, counted once and remembered for the same (class, limbs).
        let mut broken =
            KernelConfig::for_bits_scheme(LimbScheme::Limb32, 252, 8, 64, Variant::Unrolled);
        broken.wg = 300;
        let wider =
            KernelConfig::for_bits_scheme(LimbScheme::Limb32, 256, 8, 64, Variant::Unrolled);
        assert_ne!(broken.limbs, wider.limbs);
        let first = pollster::block_on(check(&mut done, &mut report, &wider, &broken));
        assert!(
            first.as_ref().is_err_and(|e| e.contains("workgroup")),
            "{first:?}"
        );
        let second = pollster::block_on(check(&mut done, &mut report, &wider, &broken));
        assert_eq!(first, second);
        assert_eq!(
            report.retarget_self_tests, 1,
            "the failed self-test is not repeated"
        );
    }

    #[test]
    fn a_reopened_adapter_without_subgroups_follows_the_open_rules() {
        // Auto refuses an adapter without subgroups, as Hybrid::open does: CPU from then on.
        assert_eq!(
            reopen_decision(Backend::Auto, false, false),
            Reopen::CpuOnly
        );
        assert_eq!(reopen_decision(Backend::Auto, true, false), Reopen::CpuOnly);
        // Gpu: a silent switch to a different adapter without subgroups is an error; the same
        // adapter is what Hybrid::open already accepted.
        assert_eq!(reopen_decision(Backend::Gpu, false, false), Reopen::Fail);
        assert_eq!(reopen_decision(Backend::Gpu, true, false), Reopen::Keep);
    }

    #[test]
    fn a_cpu_policy_answers_every_kind_of_input() {
        // 0, 1 and the even numbers are composite, 2 is prime, odd numbers go to the backend.
        let ns: Vec<BigUint> = [0u32, 1, 2, 3, 4, 9, 341, 65_537]
            .map(BigUint::from)
            .to_vec();
        let mut h = pollster::block_on(Hybrid::open(
            Options {
                backend: Backend::Cpu,
                ..Options::default()
            },
            None,
            Box::new(Silent),
        ));
        assert!(!h.gpu_active());
        let got = pollster::block_on(h.verdicts(&ns)).expect("cpu verdicts");
        // 341 = 11 * 31 is a base-2 Fermat pseudoprime, so the method calls it a probable prime.
        let want = [
            Composite, Composite, Prp, Prp, Composite, Composite, Prp, Prp,
        ];
        assert_eq!(got, want);
        assert_eq!(
            h.report().cpu_tests,
            4,
            "3, 9, 341 and 65537 reached the backend"
        );
        assert_eq!((h.report().gpu_tests, h.report().sieved), (0, 0));
    }

    #[test]
    fn the_sieve_is_off_by_default_and_below_the_first_odd_prime() {
        assert_eq!(Options::default().sieve, 0);
        for sieve in [0, 1, 2] {
            let (got, report) = sieved_cpu_run(sieve, false, &[9, 15, 341]);
            assert_eq!(got, [Composite, Composite, Prp], "sieve {sieve}");
            assert_eq!((report.cpu_tests, report.sieved), (3, 0), "sieve {sieve}");
        }
    }

    /// The verdicts and the report of a CPU policy with this sieve bound.
    fn sieved_cpu_run(sieve: u32, gec: bool, ns: &[u32]) -> (Vec<Verdict>, Report) {
        let ns: Vec<BigUint> = ns.iter().copied().map(BigUint::from).collect();
        let mut h = pollster::block_on(Hybrid::open(
            Options {
                backend: Backend::Cpu,
                sieve,
                gec,
                ..Options::default()
            },
            None,
            Box::new(Silent),
        ));
        let got = pollster::block_on(h.verdicts(&ns)).expect("cpu verdicts");
        (got, h.report())
    }

    #[test]
    fn the_sieve_removes_composites_and_no_small_prime_and_counts_each_candidate_once() {
        let ns = [0, 1, 2, 3, 4, 6, 9, 11, 31, 33, 35, 97, 101, 10_201, 65_537];
        let want = [
            Composite, Composite, Prp, Prp, Composite, Composite, Composite, Prp, Prp, Composite,
            Composite, Prp, Prp, Composite, Prp,
        ];
        for gec in [false, true] {
            let (got, report) = sieved_cpu_run(97, gec, &ns);
            assert_eq!(got, want);
            assert_eq!(report.sieved, 3, "9, 33 and 35; 10201 = 101^2 is tested");
            assert_eq!(report.cpu_tests, 7);
            assert_eq!(report.cpu_checked, if gec { 7 } else { 0 });
            assert_eq!((report.gec_alarms, report.rechecks), (0, 0));
        }
    }

    /// 341 = 11 * 31, 561 = 3 * 11 * 17 and 1387 = 19 * 73 pass the base-2 Fermat test.
    #[test]
    fn a_pseudoprime_with_a_factor_within_the_bound_is_composite_only_with_the_sieve() {
        let ns = [341, 561, 1387];
        for (sieve, want, sieved) in [
            (0, [Prp, Prp, Prp], 0),
            (7, [Prp, Composite, Prp], 1),
            (11, [Composite, Composite, Prp], 2),
            (19, [Composite, Composite, Composite], 3),
        ] {
            let (got, report) = sieved_cpu_run(sieve, false, &ns);
            assert_eq!(got, want, "sieve {sieve}");
            assert_eq!(report.sieved, sieved, "sieve {sieve}");
        }
    }
}
