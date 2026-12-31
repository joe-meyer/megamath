//! The hybrid policy through the library API: verdicts against the exact reference, the observer
//! seeing what the policy would otherwise print, and recovery from a lost device.

mod common;

use megamath::observe::{Event, Observer, Silent};
use megamath::policy::{AnyPrimalityTest, Backend, Hybrid, Options};
use megamath::primality::{PrimalityTest, Verdict};
use megamath::tune::Cache;
use megamath_support::{XorShift64, fermat_base2, random_odd_modulus, random_prp};
use num_bigint::BigUint;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// A cache whose entries the test can read while the policy owns it.
#[derive(Clone, Default)]
struct SharedCache(Arc<Mutex<HashMap<String, String>>>);

impl Cache for SharedCache {
    fn lookup(&self, key: &str) -> Option<String> {
        self.0.lock().unwrap().get(key).cloned()
    }
    fn store(&self, key: &str, value: &str) {
        self.0.lock().unwrap().insert(key.into(), value.into());
    }
}

impl SharedCache {
    /// How many remembered self-tests count as passed, and how many were withdrawn.
    fn self_tests(&self) -> (usize, usize) {
        let entries = self.0.lock().unwrap();
        let count = |what: &str| {
            entries
                .iter()
                .filter(|(k, v)| k.contains("|verified|") && v.starts_with(what))
                .count()
        };
        (count("passed "), count("withdrawn"))
    }
}

/// Records every event as its `Debug` text, through a handle the test keeps.
#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Vec<String>>>);

impl Observer for Recorder {
    fn event(&self, event: &Event<'_>) {
        self.0.lock().unwrap().push(format!("{event:?}"));
    }
}

impl Recorder {
    fn lines(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

/// Degenerate inputs (0, 1, 2, even), then odd numbers of three lengths, composites and probable
/// primes, enough per length to pass a small `min_gpu_batch`.
fn batch() -> Vec<BigUint> {
    let mut rng = XorShift64::new(0xB1D0_0001);
    let mut ns: Vec<BigUint> = [0u32, 1, 2, 4, 100].map(BigUint::from).to_vec();
    for bits in [64u32, 200, 1019] {
        for _ in 0..6 {
            ns.push(random_odd_modulus(&mut rng, bits));
        }
        for _ in 0..3 {
            ns.push(random_prp(&mut rng, bits));
        }
    }
    ns
}

fn want(ns: &[BigUint]) -> Vec<Verdict> {
    ns.iter()
        .map(|n| {
            let two = BigUint::from(2u32);
            if n < &two || !n.bit(0) {
                Verdict::from_prp(n == &two)
            } else {
                Verdict::from_prp(fermat_base2(n))
            }
        })
        .collect()
}

/// `Backend::Gpu` accepts any adapter, but a bucket the adapter cannot run (no subgroups, as on
/// WARP) is answered by the CPU and reported as `GpuUnusable`. The verdicts are still checked
/// above; what these tests are about, the GPU path, did not run, so it is a loud skip (and a
/// failure unless skips are allowed). Returns whether it skipped.
fn skip_when_the_gpu_cannot_run_the_kernels(rec: &Recorder) -> bool {
    match rec.lines().iter().find(|l| l.starts_with("GpuUnusable")) {
        Some(line) => {
            common::skip(format!("the adapter cannot run the kernels: {line}"));
            true
        }
        None => false,
    }
}

fn gpu_options(min_gpu_batch: usize) -> Options {
    Options {
        backend: Backend::Gpu,
        selector: common::selector_from_env(),
        poll_timeout: common::poll_timeout_from_env(),
        min_gpu_batch,
        verify_rate: 3,
        ..Options::default()
    }
}

#[test]
fn the_cpu_policy_is_a_primality_test_like_any_other() {
    let ns = batch();
    let mut any: AnyPrimalityTest = pollster::block_on(Hybrid::open(
        Options {
            backend: Backend::Cpu,
            ..Options::default()
        },
        None,
        Box::new(Silent),
    ))
    .into();
    let got = pollster::block_on(any.verdicts(&ns)).expect("verdicts");
    assert_eq!(got, want(&ns));
}

/// A runner is sized for the bucket that needed it first; a larger bucket of the same length gets a larger
/// one, and a smaller one after that still runs. The tuning is not repeated.
#[test]
fn a_length_whose_buckets_grow_keeps_its_verdicts_and_its_tuning() {
    let ns: Vec<BigUint> = (0..1500u32)
        .map(|i| BigUint::from((1u32 << 31) + 2 * i + 1))
        .collect();
    let want = want(&ns);
    let rec = Recorder::default();
    let mut h = pollster::block_on(Hybrid::open(gpu_options(1), None, Box::new(rec.clone())));
    if !h.gpu_active() {
        common::skip(format!("no usable GPU: {}", h.describe()));
        return;
    }
    for count in [40, ns.len(), 700] {
        let got = pollster::block_on(h.verdicts(&ns[..count])).expect("verdicts");
        assert_eq!(got, want[..count], "{count} candidates");
        if skip_when_the_gpu_cannot_run_the_kernels(&rec) {
            return;
        }
    }
    let r = h.report();
    assert_eq!((r.gpu_tests, r.tuned_classes, r.gpu_errors), (2240, 1, 0));
}

/// `verify_rate` samples one GPU composite in so many over the policy's whole life, not of each
/// `verdicts` call: three calls of three composites at a rate of 5 re-check the fifth of the nine, where
/// restarting the count every call (as it once did) re-checked none.
#[test]
fn composite_sampling_continues_across_calls() {
    let rec = Recorder::default();
    let opts = Options {
        verify_rate: 5,
        ..gpu_options(1)
    };
    let mut h = pollster::block_on(Hybrid::open(opts, None, Box::new(rec.clone())));
    if !h.gpu_active() {
        common::skip(format!("no usable GPU: {}", h.describe()));
        return;
    }
    // 33, 35 and 39 are odd composites of 6 bits: one bucket.
    let composites = [33u32, 35, 39].map(BigUint::from).to_vec();
    for call in 0..3 {
        let got = pollster::block_on(h.verdicts(&composites)).expect("verdicts");
        assert_eq!(got, vec![Verdict::Composite; 3], "call {call}");
    }
    if skip_when_the_gpu_cannot_run_the_kernels(&rec) {
        return;
    }
    let report = h.report();
    assert_eq!(report.gpu_tests, 9);
    assert_eq!(report.rechecks, 1, "the fifth composite of nine");
    assert_eq!(
        (report.prp_disagreements, report.composite_disagreements),
        (0, 0)
    );
}

#[test]
fn the_gpu_policy_matches_the_reference_and_checks_the_gpu_on_the_cpu() {
    let ns = batch();
    let rec = Recorder::default();
    let mut h = pollster::block_on(Hybrid::open(gpu_options(2), None, Box::new(rec.clone())));
    if !h.gpu_active() {
        common::skip(format!("no usable GPU: {}", h.describe()));
        return;
    }
    let got = pollster::block_on(h.verdicts(&ns)).expect("verdicts");
    assert_eq!(got, want(&ns));
    if skip_when_the_gpu_cannot_run_the_kernels(&rec) {
        return;
    }
    let report = h.report();
    assert_eq!(report.gpu_tests, 27, "three buckets of nine");
    assert_eq!(report.cpu_tests, 0);
    assert!(report.rechecks >= 9, "every probable prime is re-checked");
    assert_eq!(
        (report.prp_disagreements, report.composite_disagreements),
        (0, 0)
    );
    assert_eq!(report.tuned_classes, 3);
    // Tuning reports its timings to the observer, not to stderr.
    assert!(
        rec.lines().iter().any(|l| l.starts_with("Timed")),
        "{:?}",
        rec.lines()
    );
}

#[test]
fn a_lost_device_is_reported_recovered_and_the_bucket_redone() {
    let ns = batch();
    let rec = Recorder::default();
    let cache = SharedCache::default();
    let mut h = pollster::block_on(Hybrid::open(
        gpu_options(2),
        Some(Box::new(cache.clone())),
        Box::new(rec.clone()),
    ));
    if !h.gpu_active() {
        common::skip(format!("no usable GPU: {}", h.describe()));
        return;
    }
    assert_eq!(
        pollster::block_on(h.verdicts(&ns)).expect("first"),
        want(&ns)
    );
    if skip_when_the_gpu_cannot_run_the_kernels(&rec) {
        return;
    }
    let (passed, withdrawn) = cache.self_tests();
    assert!(passed > 0 && withdrawn == 0, "{passed} {withdrawn}");
    h.inject_device_loss();
    assert_eq!(
        pollster::block_on(h.verdicts(&ns)).expect("after the loss"),
        want(&ns)
    );
    assert_eq!(
        cache.self_tests(),
        (passed - 1, 1),
        "the kernel that ran when the device was lost is self-tested again by the next process"
    );
    let report = h.report();
    assert_eq!(report.device_losses, 1);
    assert_eq!(report.device_recoveries, 1);
    assert!(h.gpu_active());
    let lines = rec.lines();
    assert!(
        lines.iter().any(|l| l.starts_with("DeviceFailed")),
        "{lines:?}"
    );
    assert!(lines.iter().any(|l| l.starts_with("Reopened")), "{lines:?}");
    assert!(lines.iter().any(|l| l.starts_with("Injected")), "{lines:?}");
}

/// With the sieve every odd candidate is either sieved or tested on the GPU, once, also when the bucket
/// is redone after a lost device; sampling every composite re-checks exactly the ones the GPU tested; and
/// a run with the Gerbicz check gives the same verdicts and raises no alarm. Every candidate has at most 48
/// bits, one limb class, so the kernels are tuned once.
#[test]
fn the_sieve_in_front_of_the_gpu_keeps_the_verdicts_and_the_counters() {
    const BOUND: u32 = 100;
    let mut rng = XorShift64::new(0x51E7_E000);
    let mut ns: Vec<BigUint> = [0u32, 1, 2, 3, 4, 97, 100, 101, 9409, 10_201]
        .map(BigUint::from)
        .to_vec();
    ns.extend((0..24).map(|_| random_odd_modulus(&mut rng, 48)));
    ns.extend((0..4).map(|_| random_prp(&mut rng, 48)));
    let cache = SharedCache::default();
    let sieved = ns
        .iter()
        .filter(|n| n.bit(0) && **n > BigUint::from(1u32))
        .filter(|n| {
            (3..=BOUND)
                .step_by(2)
                .any(|d| *n % d == BigUint::ZERO && **n != BigUint::from(d))
        })
        .count() as u64;
    let odd = ns
        .iter()
        .filter(|n| n.bit(0) && **n > BigUint::from(1u32))
        .count() as u64;
    assert!(sieved > 0 && sieved < odd, "{sieved} of {odd}");
    for gec in [false, true] {
        let rec = Recorder::default();
        let opts = Options {
            sieve: BOUND,
            gec,
            verify_rate: 1,
            ..gpu_options(1)
        };
        let mut h = pollster::block_on(Hybrid::open(
            opts,
            Some(Box::new(cache.clone())),
            Box::new(rec.clone()),
        ));
        if !h.gpu_active() {
            common::skip(format!("no usable GPU: {}", h.describe()));
            return;
        }
        for call in 1..=2 {
            let got = pollster::block_on(h.verdicts(&ns)).expect("verdicts");
            assert_eq!(got, want(&ns), "gec {gec}, call {call}");
            if skip_when_the_gpu_cannot_run_the_kernels(&rec) {
                return;
            }
            let report = h.report();
            assert_eq!(report.sieved, call * sieved, "gec {gec}, call {call}");
            assert_eq!(report.gpu_tests, call * (odd - sieved));
            assert_eq!(report.cpu_tests, 0);
            assert_eq!(report.rechecks, report.gpu_tests);
            assert_eq!(
                report.rechecks_checked,
                if gec { report.rechecks } else { 0 }
            );
            assert_eq!(report.gec_alarms, 0);
            assert_eq!(
                (report.prp_disagreements, report.composite_disagreements),
                (0, 0)
            );
            assert_eq!(report.device_losses, call - 1);
            h.inject_device_loss();
        }
    }
}

#[test]
fn a_demanded_gpu_that_is_not_there_is_an_error_not_a_cpu_answer() {
    // Under Backend::Gpu an adapter that cannot be opened fails the call.
    let mut h = pollster::block_on(Hybrid::open(
        Options {
            backend: Backend::Gpu,
            selector: megamath::executor::gpu::AdapterSelector {
                name: Some("no such adapter anywhere".into()),
                ..Default::default()
            },
            ..Options::default()
        },
        None,
        Box::new(Silent),
    ));
    assert!(!h.gpu_active());
    let err = pollster::block_on(h.verdicts(&[BigUint::from(7u32)])).expect_err("no gpu");
    assert!(
        err.to_string()
            .contains("GPU backend requested but unavailable"),
        "{err}"
    );
}

/// `Report::gpu_errors` counts the error, not every later bucket of the length it hit: a runner that
/// cannot be built (a capacity of 0 is refused) is one error a bit length, however many calls follow.
#[test]
fn a_gpu_error_is_counted_once_a_bit_length() {
    let rec = Recorder::default();
    let opts = Options {
        capacity: 0,
        ..gpu_options(1)
    };
    let mut h = pollster::block_on(Hybrid::open(opts, None, Box::new(rec.clone())));
    if !h.gpu_active() {
        common::skip(format!("no usable GPU: {}", h.describe()));
        return;
    }
    let six_bits = [33u32, 35, 37].map(BigUint::from).to_vec();
    let seven_bits = [65u32, 67].map(BigUint::from).to_vec();
    for (ns, errors) in [
        (&six_bits, 1),
        (&six_bits, 1),
        (&seven_bits, 2),
        (&six_bits, 2),
        (&seven_bits, 2),
    ] {
        let got = pollster::block_on(h.verdicts(ns)).expect("verdicts");
        assert_eq!(got, want(ns));
        assert_eq!(h.report().gpu_errors, errors);
    }
    let unusable = |l: &&String| l.starts_with("GpuUnusable");
    assert_eq!(rec.lines().iter().filter(unusable).count(), 2);
    let report = h.report();
    assert_eq!((report.gpu_tests, report.cpu_tests), (0, 13));
}
