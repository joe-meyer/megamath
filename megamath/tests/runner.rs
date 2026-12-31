//! `Runner` itself: what it refuses to build, how it clamps its capacity and what its counters say. The
//! verdicts are checked in `fermat.rs` and the checked runs in `gec.rs`.

mod common;
use megamath::executor::gpu::runner::{RunStats, Runner};
use megamath::executor::gpu::{Gpu, Kernel, Mode};
use megamath::kernel::{KernelConfig, Variant};
use megamath_support::{XorShift64, random_odd_modulus};
use num_bigint::BigUint;

const BITS: u32 = 100;

fn cfg() -> KernelConfig {
    KernelConfig::for_bits(BITS, 8, 64, Variant::Unrolled)
}

fn refusal(gpu: &Gpu, cfg: KernelConfig, bits: u32, capacity: u32) -> String {
    pollster::block_on(Runner::new_async(gpu, cfg, bits, capacity))
        .err()
        .unwrap_or_else(|| panic!("{cfg:?} at {bits} bits, capacity {capacity} was accepted"))
}

fn candidates(count: usize) -> Vec<BigUint> {
    let mut rng = XorShift64::new(0x5EED_0044);
    (0..count)
        .map(|_| random_odd_modulus(&mut rng, BITS))
        .collect()
}

#[test]
fn what_cannot_run_is_refused_with_the_reason_before_anything_is_compiled() {
    let Some(gpu) = common::open_gpu(cfg()) else {
        return;
    };
    let rolled = KernelConfig::for_bits(BITS, 8, 64, Variant::Rolled);
    for (cfg, bits, capacity, reason) in [
        (cfg().with_limbs(9), BITS, 16, "must be a multiple of tpi 8"),
        (rolled, BITS, 16, "needs the unrolled variant"),
        (cfg(), 1, 16, "below the 2-bit minimum"),
        (cfg(), 101, 16, "not above 16n for 101-bit n"),
        (cfg(), BITS, 0, "capacity must be at least 1"),
    ] {
        let err = refusal(&gpu, cfg, bits, capacity);
        assert!(err.contains(reason), "{reason:?} is not in {err:?}");
    }
    assert!(gpu.compile_counts().is_empty());
    assert!(gpu.check_health().is_ok(), "a refusal harms nothing");
}

#[test]
fn a_kernel_of_another_mode_or_device_is_refused() {
    let Some(gpu) = common::open_gpu(cfg()) else {
        return;
    };
    let build = |kernel: Kernel| {
        pollster::block_on(Runner::new_with_kernel_async(&gpu, kernel, BITS, 16)).err()
    };
    let squaring = pollster::block_on(gpu.kernel_async(cfg(), Mode::Squaring)).expect("compile");
    let err = build(squaring).expect("a squaring kernel is no Fermat ladder");
    assert!(err.contains("squaring kernel, not a Fermat"), "{err}");
    let fermat = pollster::block_on(gpu.kernel_async(cfg(), Mode::Fermat)).expect("compile");
    assert_eq!(build(fermat), None);

    let Some(other) = common::open_gpu(cfg()) else {
        return;
    };
    let foreign = pollster::block_on(other.kernel_async(cfg(), Mode::Fermat)).expect("compile");
    let err = build(foreign).expect("a kernel of another device");
    assert!(err.contains("another device"), "{err}");
}

#[test]
fn the_capacity_is_the_requested_one_up_to_what_a_dispatch_and_a_buffer_hold() {
    let Some(gpu) = common::open_gpu(cfg()) else {
        return;
    };
    let capacity = |requested| {
        pollster::block_on(Runner::new_async(&gpu, cfg(), BITS, requested))
            .expect("runner")
            .capacity()
    };
    assert_eq!(capacity(1), 1);
    assert_eq!(capacity(16), 16);
    let limits = gpu.device.limits();
    let by_groups = u64::from(limits.max_compute_workgroups_per_dimension.min(65535))
        * u64::from(cfg().instances_per_workgroup());
    let bytes = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        .min(128 << 20);
    let by_bytes = bytes / (u64::from(cfg().limbs) * 4);
    assert_eq!(u64::from(capacity(u32::MAX)), by_groups.min(by_bytes));
}

#[test]
fn a_chunk_over_the_capacity_is_refused_and_a_call_splits_instead() {
    let Some(gpu) = common::open_gpu(cfg()) else {
        return;
    };
    let mut runner = pollster::block_on(Runner::new_async(&gpu, cfg(), BITS, 4)).expect("runner");
    let ns = candidates(5);
    let err = runner.prepare(&ns).err().expect("5 candidates, capacity 4");
    assert!(
        err.contains("5 candidates") && err.contains("of 4"),
        "{err}"
    );
    let verdicts = pollster::block_on(runner.fermat_async(&gpu, &ns)).expect("two dispatches");
    assert_eq!(verdicts.len(), 5);
}

#[test]
fn the_stats_count_candidates_and_dispatches_across_calls() {
    let Some(gpu) = common::open_gpu(cfg()) else {
        return;
    };
    let mut runner = pollster::block_on(Runner::new_async(&gpu, cfg(), BITS, 16)).expect("runner");
    runner.segment_override = Some(BITS - 1);
    let RunStats {
        gpu_secs,
        host_prep_secs,
        upload_secs,
        readback_secs,
        verdict_secs,
        tests,
        dispatches,
    } = runner.stats;
    assert_eq!((gpu_secs, host_prep_secs), (0.0, 0.0));
    assert_eq!((upload_secs, readback_secs, verdict_secs), (0.0, 0.0, 0.0));
    assert_eq!((tests, dispatches), (0, 0));

    assert!(
        pollster::block_on(runner.fermat_async(&gpu, &[]))
            .expect("no candidates")
            .is_empty()
    );
    assert_eq!((runner.stats.tests, runner.stats.dispatches), (0, 0));

    pollster::block_on(runner.fermat_async(&gpu, &candidates(40))).expect("three chunks");
    assert_eq!((runner.stats.tests, runner.stats.dispatches), (40, 3));
    let first = runner.stats;
    assert!(first.gpu_secs > 0.0 && first.host_prep_secs > 0.0);

    pollster::block_on(runner.fermat_async(&gpu, &candidates(16))).expect("one chunk");
    assert_eq!((runner.stats.tests, runner.stats.dispatches), (56, 4));
    assert!(runner.stats.gpu_secs > first.gpu_secs);
    assert!(runner.stats.host_prep_secs > first.host_prep_secs);

    let mut bad = candidates(2);
    bad[1] += 1u32;
    let err = pollster::block_on(runner.fermat_async(&gpu, &bad)).expect_err("an even candidate");
    assert!(err.contains("candidate 1 must be odd"), "{err}");
    assert_eq!(runner.stats.tests, 56, "a refused chunk is not counted");
}
