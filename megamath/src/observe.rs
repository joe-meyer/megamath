//! Events the library reports to its caller instead of printing them.
//!
//! The tuner, the self-test and the hybrid policy never write to stderr (in a browser nobody would
//! see it). Functions that have something worth logging take an [`Observer`] and hand it [`Event`]s;
//! the caller decides whether to print, count or ignore them. [`Silent`] ignores everything.

use crate::kernel::KernelConfig;
use crate::primality::Verdict;

/// Which computation a [`Event::Alarms`] count belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlarmSource {
    /// A checked GPU run of a bucket.
    Gpu,
    /// A checked CPU run of a bucket (the CPU as the primary backend).
    Cpu,
    /// The checked CPU re-check of GPU verdicts: the candidates get verdict 2.
    Recheck,
}

/// Something the library did that a caller may want to log. More variants will be added, so a
/// `match` outside this crate needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Event<'a> {
    /// The tuner timed a candidate configuration.
    Timed {
        /// The configuration that was timed.
        cfg: &'a KernelConfig,
        /// Its measured rate: Montgomery squarings per second of one number each.
        squarings_per_sec: f64,
    },
    /// The tuner dropped a candidate because its timing run or its self-test failed on a healthy
    /// device. `reason` names the configuration.
    Skipped {
        /// Why it was dropped; names the configuration.
        reason: &'a str,
    },
    /// A cached tuning winner failed its self-test, so its size class is tuned again.
    CachedFailed {
        /// The cached configuration.
        cfg: &'a KernelConfig,
        /// The self-test failure, without the configuration's name (`cfg` has it).
        reason: &'a str,
    },
    /// Some candidates of a bucket failed the Gerbicz check (`count` of `of`, all `bits`-bit).
    Alarms {
        /// How many alarms.
        count: usize,
        /// How many candidates were checked in that run.
        of: usize,
        /// The bucket's bit length.
        bits: u32,
        /// Which run raised them.
        source: AlarmSource,
    },
    /// The CPU re-check of a `bits`-bit candidate disagreed with the GPU; the CPU verdict is used.
    Disagreement {
        /// The candidate's bit length.
        bits: u32,
        /// What the GPU said.
        gpu: Verdict,
        /// What the CPU says.
        cpu: Verdict,
    },
    /// The device failed (lost, a wait timed out, an uncaptured wgpu error) on the `bits`-bit bucket.
    DeviceFailed {
        /// The bucket's bit length.
        bits: u32,
        /// What happened.
        why: &'a str,
    },
    /// Opening the device again after a failure did not work.
    ReopenFailed {
        /// Why.
        error: &'a str,
    },
    /// The device opened again but is unusable.
    ReopenedUnusable {
        /// Why.
        error: &'a str,
    },
    /// The device opened again is a different adapter, so the tuned configurations are dropped.
    DifferentAdapter {
        /// The new adapter.
        adapter: &'a str,
    },
    /// The device was opened again; the `bits`-bit bucket runs again on it.
    Reopened {
        /// The adapter.
        adapter: &'a str,
        /// The bucket's bit length.
        bits: u32,
    },
    /// The GPU is given up for the rest of the process; the CPU answers from now on.
    CpuOnly {
        /// Why.
        reason: &'a str,
    },
    /// The requested GPU backend cannot be had any more (a failure that cannot be recovered).
    Unavailable {
        /// Why.
        reason: &'a str,
    },
    /// A retargeted kernel failed its self-test at `test_bits` bits.
    RetargetFailed {
        /// The test length.
        test_bits: u32,
        /// The self-test failure.
        error: &'a str,
    },
    /// The GPU cannot be used for `bits`-bit candidates (tuning or building the runner failed); the
    /// CPU answers them.
    GpuUnusable {
        /// The bucket's bit length.
        bits: u32,
        /// Why.
        error: &'a str,
    },
    /// A GPU run of a `bits`-bit bucket of `candidates` failed with an ordinary error; the CPU
    /// answers it.
    GpuBucketFailed {
        /// The bucket's bit length.
        bits: u32,
        /// How many candidates it held.
        candidates: usize,
        /// Why.
        error: &'a str,
    },
    /// A fault-injection hook fired (feature `fault-injection`).
    #[cfg(feature = "fault-injection")]
    Injected {
        /// What the hook did.
        what: &'a str,
    },
}

/// Receives the library's [`Event`]s. The default method ignores them.
pub trait Observer {
    /// Called once per event, in the order the events happen.
    fn event(&self, event: &Event<'_>) {
        let _ = event;
    }
}

/// An [`Observer`] that ignores every event.
#[derive(Clone, Copy, Debug, Default)]
pub struct Silent;

impl Observer for Silent {}
