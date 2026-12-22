//! The GPU Mersenne engine against its CPU twin and `num-bigint`.

mod common;
use megamath::arith::gfq::{M31, M61};
use megamath::arith::mersenne::{CARRY_CHUNK, Ibdwt, WordWidth, crt, crt_inverse, to_field};
use megamath::executor::gpu::Gpu;
use megamath::executor::gpu::compute::Program;
use megamath::executor::gpu::mersenne::{
    CheckOptions, Fault, FaultTarget, MersenneEngine, prp3_async, prp3_checked_async,
    prp3_checked_on_async,
};
use megamath::kernel::Int64Mode;
use megamath::kernel::mersenne::Stage;
use megamath::kernel::mersenne::{DIT_CARRY24_BYTES, TWO_FIELD_TILE_BYTES, field_wgsl, requires};
use megamath_support::XorShift64;
use num_bigint::BigUint;

/// An engine on the shortest power-of-two transform for `p`, whatever `Ibdwt::fastest` would pick:
/// the tests that compare against `Ibdwt::new(p)` and its CPU twin want that one.
fn power_engine(gpu: &Gpu, p: u32) -> Result<MersenneEngine, String> {
    pollster::block_on(MersenneEngine::with_ibdwt_async(gpu, Ibdwt::new(p)?))
}

/// [`power_engine`] with the stages in `mode`.
fn power_engine_in(gpu: &Gpu, p: u32, mode: Int64Mode) -> Result<MersenneEngine, String> {
    pollster::block_on(MersenneEngine::with_ibdwt_in_async(
        gpu,
        Ibdwt::new(p)?,
        mode,
    ))
}

fn engine_of(gpu: &Gpu, t: Ibdwt, mode: Int64Mode) -> Result<MersenneEngine, String> {
    pollster::block_on(MersenneEngine::with_ibdwt_in_async(gpu, t, mode))
}

/// Transforms whose squarings fold carry pass 2 into the next one's first pass, narrow and wide
/// words each: one row (2^13 words of 26 bits and 2^12 of 39, `DifLoad`) and three rows (`LoadCarry`:
/// 3 * 2^12 words of 18 bits, and 3 * 2^10 of 36, too short for head passes).
fn one_and_three_rows() -> [Ibdwt; 4] {
    let all = [
        Ibdwt::new(216_091).unwrap(),
        Ibdwt::new(159_743).unwrap(),
        Ibdwt::with_rows(216_091, 3, 12).unwrap(),
        Ibdwt::with_rows(110_503, 3, 10).unwrap(),
    ];
    assert!(all[0].log2n() >= 12 && all[1].log2n() >= 12);
    assert_eq!(all[2].word_width(), WordWidth::Narrow);
    assert_eq!(all[3].word_width(), WordWidth::Wide);
    all
}

fn open(what: &str) -> Option<Gpu> {
    common::open_gpu_caps(
        &format!("mersenne engine {what}"),
        requires(Int64Mode::Native),
    )
}

fn random_below(rng: &mut XorShift64, n: &BigUint) -> BigUint {
    let limbs = (n.bits() as usize).div_ceil(32);
    BigUint::new((0..limbs).map(|_| rng.next_u64() as u32).collect()) % n
}

#[test]
fn squarings_match_the_cpu_twin_and_num_bigint() {
    let Some(gpu) = open("squarings") else {
        return;
    };
    let mut rng = XorShift64::new(61);
    for p in [89u32, 127, 521, 1279, 4423, 9689, 86243] {
        let mut engine = power_engine(&gpu, p).expect("engine");
        let t = Ibdwt::new(p).unwrap();
        let n = t.modulus();
        let x = random_below(&mut rng, &n);
        let words = t.to_words(&x);
        engine.set_words(&gpu, &words).unwrap();
        pollster::block_on(engine.square_async(&gpu, 7)).unwrap();
        let got = pollster::block_on(engine.words_async(&gpu)).unwrap();
        let want = x.modpow(&BigUint::from(128u32), &n);
        assert_eq!(t.value(&got), want, "M{p}: GPU against num-bigint");
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let mut cpu = words;
        for _ in 0..7 {
            t.square(&mut cpu, &t31, &t61).unwrap();
        }
        assert_eq!(t.value(&cpu), want, "M{p}: CPU twin against num-bigint");
    }
}

/// Many squarings at small `n` take many submissions; each stays within the dispatch budget.
#[test]
fn many_squarings_at_small_lengths_match_num_bigint() {
    let Some(gpu) = open("many squarings") else {
        return;
    };
    let mut rng = XorShift64::new(89);
    for p in [89u32, 521] {
        let mut engine = power_engine(&gpu, p).expect("engine");
        let t = Ibdwt::new(p).unwrap();
        let n = t.modulus();
        let x = random_below(&mut rng, &n);
        engine.set_words(&gpu, &t.to_words(&x)).unwrap();
        pollster::block_on(engine.square_async(&gpu, 100_000)).unwrap();
        let got = pollster::block_on(engine.words_async(&gpu)).unwrap();
        let mut want = x;
        for _ in 0..100_000 {
            want = &want * &want % &n;
        }
        assert_eq!(t.value(&got), want, "M{p}: 100,000 squarings");
    }
}

/// A carry that runs past its chunk in the first pass of a squaring (`DifLoad`, or `LoadCarry` with
/// three rows, which runs carry pass 2 of the squaring before) sets the carry flag, and reading the words is then an error. Words
/// at the top of their range plus a carry of 1 into every chunk: each word wraps to the bottom and
/// carries 1 on, through the whole chunk.
#[test]
fn a_carry_past_its_chunk_in_the_first_pass_sets_the_flag() {
    let Some(gpu) = open("carry flag") else {
        return;
    };
    for (t, mode) in one_and_three_rows()
        .into_iter()
        .flat_map(|t| Int64Mode::ALL.map(|m| (t.clone(), m)))
    {
        let p = t.p();
        let high: Vec<i64> = (0..t.n()).map(|j| (1i64 << (t.bits(j) - 1)) - 1).collect();
        let engine = || {
            engine_of(&gpu, t.clone(), mode).unwrap_or_else(|e| panic!("M{p} {}: {e}", mode.name()))
        };
        // Without the planted carries, the same words square without a flag.
        let mut e = engine();
        e.set_words(&gpu, &high).unwrap();
        pollster::block_on(e.square_async(&gpu, 1)).unwrap();
        pollster::block_on(e.words_async(&gpu))
            .unwrap_or_else(|err| panic!("M{p} {}: {err}", mode.name()));
        let mut e = engine();
        e.set_words(&gpu, &high).unwrap();
        e.inject_carries(&gpu, &vec![1; t.n().div_ceil(CARRY_CHUNK)])
            .unwrap();
        pollster::block_on(e.square_async(&gpu, 1)).unwrap();
        let err = pollster::block_on(e.words_async(&gpu)).unwrap_err();
        assert!(err.contains("ran past"), "M{p} {}: {err}", mode.name());
    }
}

/// From 2^12 words on, and with three rows of 2^8 words on, a squaring leaves carry pass 2 for the
/// next one's first pass (`DifLoad`, `LoadCarry`), and each batch ends with a separate pass 2. One run of several batches, many short runs, and
/// the CPU twin must agree word for word, in both forms, with narrow and wide words.
#[test]
fn deferred_carries_match_across_runs_and_batches() {
    let Some(gpu) = open("deferred carries") else {
        return;
    };
    let mut rng = XorShift64::new(97);
    for (t, times) in one_and_three_rows()
        .into_iter()
        .zip([2_500u64, 4_500, 2_500, 4_500])
    {
        let p = t.p();
        let x = t.to_words(&random_below(&mut rng, &t.modulus()));
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let mut cpu = x.clone();
        for _ in 0..times {
            t.square(&mut cpu, &t31, &t61).unwrap();
        }
        for mode in Int64Mode::ALL {
            let mut e = engine_of(&gpu, t.clone(), mode)
                .unwrap_or_else(|e| panic!("M{p} {}: {e}", mode.name()));
            e.set_words(&gpu, &x).unwrap();
            pollster::block_on(e.square_async(&gpu, times)).unwrap();
            let one_run = pollster::block_on(e.words_async(&gpu)).unwrap();
            assert!(one_run == cpu, "M{p} {}: one run differs", mode.name());
            e.set_words(&gpu, &x).unwrap();
            let mut done = 0;
            for step in [1u64, 7, 250, 1].into_iter().cycle() {
                let k = step.min(times - done);
                pollster::block_on(e.square_async(&gpu, k)).unwrap();
                done += k;
                if done == times {
                    break;
                }
            }
            let many_runs = pollster::block_on(e.words_async(&gpu)).unwrap();
            assert!(many_runs == cpu, "M{p} {}: many runs differ", mode.name());
        }
        eprintln!(
            "M{p}: {} rows of 2^{} {:?} words, {times} squarings match",
            t.rows(),
            t.log2n(),
            t.word_width()
        );
    }
}

/// A second device on `gpu`'s adapter with WebGPU's default limits (16 KiB of workgroup memory,
/// 256 invocations), so the engine takes its fallback passes there.
fn open_with_default_limits(gpu: &Gpu) -> Gpu {
    reopen(gpu, wgpu::Features::empty(), wgpu::Limits::default()).expect("the default limits")
}

/// A second device on `gpu`'s adapter with its features plus `extra`, and `limits`; `None` when the
/// adapter lacks one of `extra`.
fn reopen(gpu: &Gpu, extra: wgpu::Features, limits: wgpu::Limits) -> Option<Gpu> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: common::instance_backends_from_env().unwrap_or(wgpu::Backends::all()),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .enumerate_adapters(wgpu::Backends::all())
            .await
            .into_iter()
            .find(|a| a.get_info() == gpu.info)
            .expect("the open adapter enumerates again");
        if !adapter.features().contains(extra) {
            return None;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: gpu.device.features() | extra,
                required_limits: limits,
                ..Default::default()
            })
            .await
            .expect("a second device");
        Some(Gpu::from_parts(
            gpu.info.clone(),
            gpu.has_subgroups,
            device,
            queue,
        ))
    })
}

/// `stage_times_async` squares the state as `square_async` does: word for word against the CPU
/// twin, across batches, in both forms, with and without head passes. It reports the dispatches of
/// a squaring in the engine's order, the settle apart, all with a time; and on a device without
/// timestamp queries ([`Gpu::open`] does not ask for them) it refuses and the engine stays usable.
#[test]
fn stage_timing_squares_as_square_async_does() {
    let Some(gpu) = open("stage timing") else {
        return;
    };
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
    {
        let p = 4423;
        let t = Ibdwt::new(p).unwrap();
        let mut e = power_engine(&gpu, p).unwrap();
        e.set_words(&gpu, &t.to_words(&BigUint::from(3u32)))
            .unwrap();
        let err = pollster::block_on(e.stage_times_async(&gpu, 1)).unwrap_err();
        assert!(err.contains("TIMESTAMP_QUERY"), "{err}");
        pollster::block_on(e.square_async(&gpu, 1)).expect("still usable");
    }
    let Some(timed) = reopen(&gpu, wgpu::Features::TIMESTAMP_QUERY, gpu.device.limits()) else {
        common::skip("mersenne engine stage timing: the adapter has no TIMESTAMP_QUERY".into());
        return;
    };
    let mut rng = XorShift64::new(127);
    // No head pass; 2^13 words over more than one batch (511 squarings a batch there); 2^17 wide.
    for (p, times) in [(4423u32, 20u64), (216_091, 1100), (4_500_007, 3)] {
        let t = Ibdwt::new(p).unwrap();
        let x = t.to_words(&random_below(&mut rng, &t.modulus()));
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let mut cpu = x.clone();
        for _ in 0..times {
            t.square(&mut cpu, &t31, &t61).unwrap();
        }
        for mode in Int64Mode::ALL {
            let mut e = power_engine_in(&timed, p, mode).unwrap();
            let err = pollster::block_on(e.stage_times_async(&timed, 0)).unwrap_err();
            assert!(err.contains("at least one"), "{err}");
            e.set_words(&timed, &x).unwrap();
            let st = pollster::block_on(e.stage_times_async(&timed, times))
                .unwrap_or_else(|e| panic!("M{p} {}: {e}", mode.name()));
            let got = pollster::block_on(e.words_async(&timed)).unwrap();
            assert!(
                got == cpu,
                "M{p} {}: differs from the CPU twin",
                mode.name()
            );
            let stages: Vec<Stage> = st.squaring.iter().map(|s| s.stage).collect();
            let settle: Vec<Stage> = st.settle.iter().map(|s| s.stage).collect();
            if t.log2n() <= 11 {
                assert_eq!(stages.first(), Some(&Stage::Load), "M{p}");
                assert_eq!(stages.last(), Some(&Stage::Carry2), "M{p}");
                assert!(settle.is_empty(), "M{p}");
            } else {
                assert!(
                    matches!(stages.first(), Some(Stage::DifLoad | Stage::DifLoad24)),
                    "M{p}: {stages:?}"
                );
                assert_eq!(settle, [Stage::Carry2], "M{p}");
            }
            assert_eq!(
                stages.iter().filter(|&&s| s == Stage::Tail).count(),
                1,
                "M{p}: {stages:?}"
            );
            for s in st.squaring.iter().chain(&st.settle) {
                assert!(s.workgroups > 0 && s.micros > 0.0, "M{p}: {s:?}");
            }
        }
        eprintln!("M{p}: {times} timed squarings match");
    }
}

/// From 2^21 words (1,024 tiles) the first pass is `Stage::DifLoad24` where the device allows its
/// workgroup: the load, the carry pass 2 of the squaring before and the first forward stages of both
/// fields in one workgroup. A few squarings from random words, in both forms and both word widths,
/// against the CPU twin word for word, and the first stage the engine reports.
#[test]
fn the_two_field_first_pass_matches_the_cpu_twin() {
    let Some(gpu) = open("two-field first pass") else {
        return;
    };
    let two_field = gpu.device.limits().max_compute_workgroup_storage_size >= TWO_FIELD_TILE_BYTES;
    let mut rng = XorShift64::new(211);
    for (p, width) in [
        (60_000_011u32, WordWidth::Narrow),
        (72_000_007, WordWidth::Wide),
    ] {
        let t = Ibdwt::new(p).unwrap();
        assert_eq!((t.log2n(), t.word_width()), (21, width), "M{p}");
        let x = t.to_words(&random_below(&mut rng, &t.modulus()));
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let mut cpu = x.clone();
        for _ in 0..3 {
            t.square(&mut cpu, &t31, &t61).unwrap();
        }
        for mode in Int64Mode::ALL {
            let mut e = power_engine_in(&gpu, p, mode)
                .unwrap_or_else(|e| panic!("M{p} {}: {e}", mode.name()));
            e.set_words(&gpu, &x).unwrap();
            pollster::block_on(e.square_async(&gpu, 3)).unwrap();
            let got = pollster::block_on(e.words_async(&gpu)).unwrap();
            assert!(
                got == cpu,
                "M{p} {}: differs from the CPU twin",
                mode.name()
            );
        }
        // The stage the engine runs first, where the adapter can time stages.
        if let Some(timed) = reopen(&gpu, wgpu::Features::TIMESTAMP_QUERY, gpu.device.limits()) {
            let mut e = power_engine(&timed, p).unwrap();
            e.set_words(&timed, &x).unwrap();
            let st = pollster::block_on(e.stage_times_async(&timed, 1)).unwrap();
            let want = if two_field {
                Stage::DifLoad24
            } else {
                Stage::DifLoad
            };
            assert_eq!(st.squaring[0].stage, want, "M{p}");
        }
        eprintln!("M{p}: 2^21 {width:?} words match");
    }
}

/// The fallbacks for devices without the 24 KiB two-field passes: `Stage::DifLoad` for `DifLoad24`,
/// and `Stage::DitCarry` from 2^18 words, the separate last `Dit` and `Carry1` below, for
/// `DitCarry24`. Both word widths, both forms, against the CPU twin.
#[test]
fn the_default_limit_passes_match_the_cpu_twin() {
    let Some(gpu) = open("default limits") else {
        return;
    };
    let small = open_with_default_limits(&gpu);
    assert!(
        small.device.limits().max_compute_workgroup_storage_size < TWO_FIELD_TILE_BYTES,
        "the second device must lack the two-field pass's memory"
    );
    let mut rng = XorShift64::new(113);
    for (p, log2n, width, times) in [
        (216_091u32, 13, WordWidth::Narrow, 300u64),
        (159_743, 12, WordWidth::Wide, 300),
        (6_000_001, 18, WordWidth::Narrow, 4),
        (9_000_001, 18, WordWidth::Wide, 4),
    ] {
        let t = Ibdwt::new(p).unwrap();
        assert_eq!((t.log2n(), t.word_width()), (log2n, width), "M{p}");
        let x = t.to_words(&random_below(&mut rng, &t.modulus()));
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let mut cpu = x.clone();
        for _ in 0..times {
            t.square(&mut cpu, &t31, &t61).unwrap();
        }
        for mode in Int64Mode::ALL {
            let mut e = power_engine_in(&small, p, mode)
                .unwrap_or_else(|e| panic!("M{p} {}: {e}", mode.name()));
            e.set_words(&small, &x).unwrap();
            pollster::block_on(e.square_async(&small, times)).unwrap();
            let got = pollster::block_on(e.words_async(&small)).unwrap();
            assert!(
                got == cpu,
                "M{p} {}: differs from the CPU twin",
                mode.name()
            );
        }
        eprintln!("M{p}: 2^{log2n} {width:?} words at the default limits match");
    }
}

/// `Stage::DitCarry24` settles each chunk's carry pass 1 by speculation, and in rounds, one invocation
/// at a time, the chunks where that fails. At 16 to 17 bits a word it fails for some invocations of a
/// workgroup and holds for the rest; at 34 to 35 bits it almost never fails. Both, and every chunk
/// forced through the rounds, in both forms, against the CPU twin word for word.
#[test]
fn the_speculative_carry_matches_its_rounds_and_the_cpu_twin() {
    let Some(gpu) = open("speculative carry") else {
        return;
    };
    if gpu.device.limits().max_compute_workgroup_storage_size < DIT_CARRY24_BYTES {
        common::skip(format!(
            "mersenne engine speculative carry: the device lacks {DIT_CARRY24_BYTES} bytes of \
             workgroup memory"
        ));
        return;
    }
    let mut rng = XorShift64::new(307);
    for (p, log2n, bits) in [(4_325_377u32, 18, 16), (9_000_001, 18, 34)] {
        let t = Ibdwt::with_log2n(p, log2n).unwrap();
        assert_eq!(t.p() as usize / t.n(), bits as usize, "M{p}");
        let x = t.to_words(&random_below(&mut rng, &t.modulus()));
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let mut cpu = x.clone();
        for _ in 0..4 {
            t.square(&mut cpu, &t31, &t61).unwrap();
        }
        for mode in Int64Mode::ALL {
            for forced in [false, true] {
                let mut e =
                    pollster::block_on(MersenneEngine::with_ibdwt_in_async(&gpu, t.clone(), mode))
                        .unwrap_or_else(|e| panic!("M{p} {}: {e}", mode.name()));
                e.force_carry_rounds(&gpu, forced).unwrap();
                e.set_words(&gpu, &x).unwrap();
                pollster::block_on(e.square_async(&gpu, 4)).unwrap();
                let got = pollster::block_on(e.words_async(&gpu)).unwrap();
                assert!(
                    got == cpu,
                    "M{p} {} (rounds forced: {forced}): differs from the CPU twin",
                    mode.name()
                );
            }
        }
        eprintln!("M{p}: {bits}-bit words match, speculated and in rounds");
    }
}

#[test]
fn prp3_gives_the_known_answers_on_the_gpu() {
    let Some(gpu) = open("known answers") else {
        return;
    };
    for p in [521u32, 607, 1279, 2203, 2281, 3217, 4253, 4423] {
        let v = pollster::block_on(prp3_async(&gpu, p, |_, _| {})).unwrap();
        assert_eq!(v, BigUint::from(9u32), "M{p} is prime");
    }
    for p in [523u32, 9691] {
        let n = (BigUint::from(1u32) << p) - 1u32;
        let want = BigUint::from(3u32).modpow(&(BigUint::from(1u32) << p), &n);
        let got = pollster::block_on(prp3_async(&gpu, p, |_, _| {})).unwrap();
        assert_eq!(got, want, "M{p}");
        assert_ne!(got, BigUint::from(9u32), "M{p} is composite");
    }
}

/// The GPU multiply (`D <- D x`) against the CPU twin's `mul`, word for word, and `num-bigint`:
/// lengths with and without head passes, random operands and the extreme words (every word at the
/// bottom of its range, the largest convolution coefficients).
#[test]
fn products_match_the_cpu_twin_and_num_bigint() {
    let Some(gpu) = open("products") else {
        return;
    };
    let mut rng = XorShift64::new(62);
    for p in [89u32, 521, 4423, 86243, 1_000_003] {
        let t = Ibdwt::new(p).unwrap();
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let n = t.modulus();
        let mut engine = power_engine(&gpu, p).expect("engine");
        pollster::block_on(engine.enable_check_async(&gpu)).expect("check state");
        let low: Vec<i64> = (0..t.n()).map(|j| -(1i64 << (t.bits(j) - 1))).collect();
        let random = |rng: &mut XorShift64| t.to_words(&random_below(rng, &n));
        let pairs = [
            (random(&mut rng), random(&mut rng)),
            (low.clone(), low.clone()),
        ];
        for (k, (d, x)) in pairs.into_iter().enumerate() {
            engine.set_words(&gpu, &x).unwrap();
            engine.set_check(&gpu, &d).unwrap();
            pollster::block_on(engine.mul_check_async(&gpu)).unwrap();
            let got = pollster::block_on(engine.check_words_async(&gpu)).unwrap();
            let mut cpu = d.clone();
            t.mul(&mut cpu, &x, &t31, &t61).unwrap();
            assert!(
                got == cpu,
                "M{p} pair {k}: GPU words differ from the CPU twin"
            );
            assert_eq!(
                t.value(&got),
                t.value(&d) * t.value(&x) % &n,
                "M{p} pair {k}: against num-bigint"
            );
            // The state is untouched by a multiply into D.
            let state = pollster::block_on(engine.words_async(&gpu)).unwrap();
            assert!(state == x, "M{p} pair {k}: the multiply changed the state");
        }
    }
}

/// The emulated form (pairs of `u32`, what a browser runs) gives the native form's words exactly, and
/// both the CPU twin's: squarings and products, random values and the extreme words (every word at
/// the bottom or the top of its range, the longest carries), from the shortest transform to 2^18.
#[test]
fn the_emulated_engine_matches_native_word_for_word() {
    let Some(gpu) = open("emulated against native") else {
        return;
    };
    let mut rng = XorShift64::new(64);
    for p in [89u32, 521, 4423, 86243, 1_000_003, 6_000_001, 1_212_415] {
        let t = Ibdwt::new(p).unwrap();
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let n = t.modulus();
        let engine = |mode| {
            let mut e = power_engine_in(&gpu, p, mode)
                .unwrap_or_else(|e| panic!("M{p} {}: {e}", mode.name()));
            assert_eq!(e.int64_mode(), mode);
            pollster::block_on(e.enable_check_async(&gpu)).expect("check state");
            e
        };
        let (mut native, mut emulated) = (engine(Int64Mode::Native), engine(Int64Mode::Emulated));
        let low: Vec<i64> = (0..t.n()).map(|j| -(1i64 << (t.bits(j) - 1))).collect();
        let high: Vec<i64> = (0..t.n()).map(|j| (1i64 << (t.bits(j) - 1)) - 1).collect();
        let x = t.to_words(&random_below(&mut rng, &n));
        let d = t.to_words(&random_below(&mut rng, &n));
        for (k, (d, x)) in [(d, x), (low.clone(), low), (high.clone(), high)]
            .into_iter()
            .enumerate()
        {
            let mut words = Vec::new();
            for e in [&mut native, &mut emulated] {
                e.set_words(&gpu, &x).unwrap();
                e.set_check(&gpu, &d).unwrap();
                pollster::block_on(e.mul_check_async(&gpu)).unwrap();
                pollster::block_on(e.square_async(&gpu, 3)).unwrap();
                words.push((
                    pollster::block_on(e.words_async(&gpu)).unwrap(),
                    pollster::block_on(e.check_words_async(&gpu)).unwrap(),
                ));
            }
            assert!(
                words[0] == words[1],
                "M{p} case {k}: emulated words differ from native"
            );
            let (mut sq, mut prod) = (x.clone(), d.clone());
            for _ in 0..3 {
                t.square(&mut sq, &t31, &t61).unwrap();
            }
            t.mul(&mut prod, &x, &t31, &t61).unwrap();
            assert!(
                words[1] == (sq, prod),
                "M{p} case {k}: emulated words differ from the CPU twin"
            );
        }
    }
}

/// The field helpers' complex products against `arith::gfq`, in both int64 forms: `cmul` (three
/// products in GF(M61^2)), the products by `i`, `-i`, `r = 2^k (1 + i)` and `r^-1 = 2^k (1 - i)`
/// the tails use for their cheap twiddles, and `csel` (`b` when the flag is set). Every pair of complex values whose parts are edge values (0, 1, 2,
/// 2^31 - 1, 2^32 - 1, 2^32, M - 2, M - 1: the largest sums `a.re + a.im` that `mul61` must take),
/// then random pairs.
#[test]
fn the_field_products_match_the_cpu_at_the_edges() {
    let Some(gpu) = open("field products") else {
        return;
    };
    let mut rng = XorShift64::new(68);
    let edges = |m: u64| {
        let mut e: Vec<u64> = [
            0,
            1,
            2,
            (1u64 << 31) - 1,
            (1u64 << 32) - 1,
            1u64 << 32,
            m - 2,
            m - 1,
        ]
        .into_iter()
        .map(|v| v % m)
        .collect();
        e.sort_unstable();
        e.dedup();
        e
    };
    let complexes = |m: u64, rng: &mut XorShift64| {
        let e = edges(m);
        let mut v: Vec<(u64, u64)> = e
            .iter()
            .flat_map(|&re| e.iter().map(move |&im| (re, im)))
            .collect();
        v.extend((0..64).map(|_| (rng.next_u64() % m, rng.next_u64() % m)));
        v
    };
    let (c61, c31) = (complexes(M61.m(), &mut rng), complexes(M31.m(), &mut rng));
    // Every pair (a, b) of each list, the shorter list cycled so both fields have one pair a slot.
    type Pair = ((u64, u64), (u64, u64));
    let pairs = |c: &[(u64, u64)]| -> Vec<Pair> {
        c.iter()
            .flat_map(|&a| c.iter().map(move |&b| (a, b)))
            .collect()
    };
    let (p61, p31) = (pairs(&c61), pairs(&c31));
    let count = p61.len().max(p31.len());
    let words = |p: &[Pair], wide: bool, first: bool| -> Vec<u32> {
        (0..count)
            .flat_map(|i| {
                let (a, b) = p[i % p.len()];
                let (re, im) = if first { a } else { b };
                if wide {
                    vec![re as u32, (re >> 32) as u32, im as u32, (im >> 32) as u32]
                } else {
                    vec![re as u32, im as u32]
                }
            })
            .collect()
    };
    let inputs = [
        words(&p61, true, true),
        words(&p61, true, false),
        words(&p31, false, true),
        words(&p31, false, false),
    ];
    for mode in Int64Mode::ALL {
        let (make, lo, hi) = match mode {
            Int64Mode::Native => ("u64(lo) | (u64(hi) << 32u)", "u32(x)", "u32(x >> 32u)"),
            Int64Mode::Emulated => ("W(lo, hi)", "x.x", "x.y"),
        };
        let word = if mode == Int64Mode::Native {
            "u64"
        } else {
            "W"
        };
        let source = format!(
            "{field}
fn mk61(lo: u32, hi: u32) -> {word} {{ return {make}; }}
fn lo61(x: {word}) -> u32 {{ return {lo}; }}
fn hi61(x: {word}) -> u32 {{ return {hi}; }}
struct P {{ count: u32, pad0: u32, pad1: u32, pad2: u32 }}
@group(0) @binding(0) var<uniform> prm: P;
@group(0) @binding(1) var<storage, read> a61: array<u32>;
@group(0) @binding(2) var<storage, read> b61: array<u32>;
@group(0) @binding(3) var<storage, read> a31: array<u32>;
@group(0) @binding(4) var<storage, read> b31: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<u32>;
fn put61(i: u32, k: u32, c: C61) {{
    let o = 36u * i + 4u * k;
    out[o] = lo61(c.re);
    out[o + 1u] = hi61(c.re);
    out[o + 2u] = lo61(c.im);
    out[o + 3u] = hi61(c.im);
}}
fn put31(i: u32, k: u32, c: C31) {{
    let o = 36u * i + 24u + 2u * k;
    out[o] = c.re;
    out[o + 1u] = c.im;
}}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= prm.count) {{ return; }}
    let f = (i & 1u) == 1u;
    let a = C61(mk61(a61[4u * i], a61[4u * i + 1u]), mk61(a61[4u * i + 2u], a61[4u * i + 3u]));
    let b = C61(mk61(b61[4u * i], b61[4u * i + 1u]), mk61(b61[4u * i + 2u], b61[4u * i + 3u]));
    put61(i, 0u, cmul61(a, b));
    put61(i, 1u, cmuli61(a));
    put61(i, 2u, cmulni61(a));
    put61(i, 3u, cmulr61(a));
    put61(i, 4u, cmulnr61(a));
    put61(i, 5u, csel61(a, b, f));
    let c = C31(a31[2u * i], a31[2u * i + 1u]);
    let d = C31(b31[2u * i], b31[2u * i + 1u]);
    put31(i, 0u, cmul31(c, d));
    put31(i, 1u, cmuli31(c));
    put31(i, 2u, cmulni31(c));
    put31(i, 3u, cmulr31(c));
    put31(i, 4u, cmulnr31(c));
    put31(i, 5u, csel31(c, d, f));
}}
",
            field = field_wgsl(mode),
        );
        let out = pollster::block_on(async {
            let program = Program::compile_async(&gpu, "field products", source).await?;
            let refs: Vec<&[u32]> = inputs.iter().map(|v| v.as_slice()).collect();
            program
                .run_async(
                    &gpu,
                    &[count as u32],
                    &refs,
                    36 * count,
                    count.div_ceil(64) as u32,
                )
                .await
        })
        .unwrap_or_else(|e| panic!("{}: {e}", mode.name()));
        for i in 0..count {
            let odd = i % 2 == 1;
            for (f, (a, b), base, wide) in [
                (M61, p61[i % p61.len()], 0, true),
                (M31, p31[i % p31.len()], 24, false),
            ] {
                let k = 1u64 << (f.q() / 2);
                let want = [
                    f.cmul(a, b),
                    f.cmul(a, (0, 1)),
                    f.cmul(a, (0, f.m() - 1)),
                    f.cmul(a, (k, k)),
                    f.cmul(a, (k, f.m() - k)),
                    if odd { b } else { a },
                ];
                for (k, w) in want.iter().enumerate() {
                    let got = if wide {
                        let o = 36 * i + base + 4 * k;
                        let v =
                            |j: usize| u64::from(out[o + j]) | (u64::from(out[o + j + 1]) << 32);
                        (v(0), v(2))
                    } else {
                        let o = 36 * i + base + 2 * k;
                        (u64::from(out[o]), u64::from(out[o + 1]))
                    };
                    assert_eq!(
                        got,
                        *w,
                        "M{} {} op {k}: a {a:?} b {b:?}",
                        f.q(),
                        mode.name()
                    );
                }
            }
        }
    }
}

/// The packed engine (two words a point) against the full-length transform it replaced: the CPU
/// twin's `square_unpacked` and `mul_unpacked`, which the unpacked engine matched word for word. Both
/// int64 forms; random values and the extreme words. Split in three tests, each its own process and
/// time limit in CI, where the software rasteriser takes minutes over all of them.
#[test]
fn the_packed_tail_matches_the_unpacked_transform_word_for_word() {
    // One block of every size from 2 points (M64, M89) to 2^10 (M331, M521, M2203, M9689, M19937,
    // M21701, M44497, with M1279 and M4423 of the wide test for 2^4 and 2^6: the tail runs its
    // stages two at a time, so this covers both parities).
    packed_matches_unpacked(
        "packed tail against unpacked",
        65,
        &[64, 89, 331, 521, 2203, 9689, 19_937, 21_701, 44497],
    );
}

/// As [`the_packed_tail_matches_the_unpacked_transform_word_for_word`], for the head passes: the first
/// paired blocks with one head pass of 2 stages (M86243), one pass of 3, 5 and 7 stages (M216091,
/// M756839, M2976221) and two passes of 4 (M6000001, 2^18 words in 2^17 points).
#[test]
fn the_packed_head_passes_match_the_unpacked_transform_word_for_word() {
    packed_matches_unpacked(
        "packed head passes against unpacked",
        66,
        &[86243, 216_091, 756_839, 2_976_221, 6_000_001],
    );
}

/// As [`the_packed_tail_matches_the_unpacked_transform_word_for_word`], with wide words (more than 31
/// bits, stored as 64-bit integers) in the same shapes: 2^5 words of 40 bits (M1279) and 2^7 of 35
/// (M4423), and at the largest exponent their length takes (`max_exponent`), 2^2 words of 44 bits
/// (p 176), and 2^12, 2^15, 2^17 and 2^18 words of 39.5, 38, 37 and 36.5 bits on average.
#[test]
fn the_packed_engine_with_wide_words_matches_the_unpacked_transform_word_for_word() {
    packed_matches_unpacked(
        "packed wide words against unpacked",
        67,
        &[176, 1279, 4423, 161_792, 1_245_184, 4_849_664, 9_568_256],
    );
}

fn packed_matches_unpacked(what: &str, seed: u64, exponents: &[u32]) {
    let Some(gpu) = open(what) else {
        return;
    };
    let mut rng = XorShift64::new(seed);
    for &p in exponents {
        let t = Ibdwt::new(p).unwrap();
        let n = t.modulus();
        let low: Vec<i64> = (0..t.n()).map(|j| -(1i64 << (t.bits(j) - 1))).collect();
        let high: Vec<i64> = (0..t.n()).map(|j| (1i64 << (t.bits(j) - 1)) - 1).collect();
        let x = t.to_words(&random_below(&mut rng, &n));
        let d = t.to_words(&random_below(&mut rng, &n));
        let cases = [(d, x), (low.clone(), low), (high.clone(), high)];
        let want: Vec<(Vec<i64>, Vec<i64>)> = cases
            .iter()
            .map(|(d, x)| {
                let mut sq = x.clone();
                for _ in 0..2 {
                    t.square_unpacked(&mut sq).unwrap();
                }
                let mut prod = d.clone();
                t.mul_unpacked(&mut prod, x).unwrap();
                (sq, prod)
            })
            .collect();
        for mode in Int64Mode::ALL {
            let mut e = power_engine_in(&gpu, p, mode)
                .unwrap_or_else(|e| panic!("M{p} {}: {e}", mode.name()));
            pollster::block_on(e.enable_check_async(&gpu)).expect("check state");
            for (k, ((d, x), want)) in cases.iter().zip(&want).enumerate() {
                e.set_words(&gpu, x).unwrap();
                e.set_check(&gpu, d).unwrap();
                pollster::block_on(e.mul_check_async(&gpu)).unwrap();
                pollster::block_on(e.square_async(&gpu, 2)).unwrap();
                let sq = pollster::block_on(e.words_async(&gpu)).unwrap();
                let prod = pollster::block_on(e.check_words_async(&gpu)).unwrap();
                assert!(
                    sq == want.0,
                    "M{p} {} case {k}: squares differ",
                    mode.name()
                );
                assert!(
                    prod == want.1,
                    "M{p} {} case {k}: products differ",
                    mode.name()
                );
            }
        }
        eprintln!(
            "M{p}: 2^{} {:?} words in 2^{} points match",
            t.log2n(),
            t.word_width(),
            t.log2_points()
        );
    }
}

/// The checked test in the emulated form: the known answers, and a fault caught and redone.
#[test]
fn checked_prp3_in_the_emulated_form_gives_the_known_answers() {
    let Some(gpu) = open("checked prp3 emulated") else {
        return;
    };
    let emulated = |block, bpv| CheckOptions {
        int64: Some(Int64Mode::Emulated),
        ..opts(block, bpv)
    };
    for (p, prime) in [(521u32, true), (523, false), (1279, true), (4423, true)] {
        let report = pollster::block_on(prp3_checked_async(&gpu, p, &emulated(64, 3), |_, _| {}))
            .unwrap_or_else(|e| panic!("M{p}: {e}"));
        assert_eq!(report.residue == BigUint::from(9u32), prime, "M{p}");
        assert_eq!(report.errors, 0, "M{p}");
    }
    let faulty = CheckOptions {
        faults: vec![Fault {
            iteration: 300,
            target: FaultTarget::State,
        }],
        ..emulated(64, 3)
    };
    let report = pollster::block_on(prp3_checked_async(&gpu, 1279, &faulty, |_, _| {})).unwrap();
    assert_eq!((report.residue, report.errors), (BigUint::from(9u32), 1));
}

/// `verify_async` passes exactly when `D` and the state are consistent: `D = 3`, the state 3 squared
/// `B` times; then the same with `D` off by one.
#[test]
fn a_verification_passes_on_consistent_state_and_fails_otherwise() {
    let Some(gpu) = open("verification") else {
        return;
    };
    let p = 4423u32;
    let t = Ibdwt::new(p).unwrap();
    let mut engine = power_engine(&gpu, p).expect("engine");
    pollster::block_on(engine.enable_check_async(&gpu)).expect("check state");
    let three = t.to_words(&BigUint::from(3u32));
    let block = 37u64;
    for tamper in [false, true] {
        engine.set_words(&gpu, &three).unwrap();
        let mut d = three.clone();
        if tamper {
            d[5] ^= 1;
        }
        engine.set_check(&gpu, &d).unwrap();
        pollster::block_on(engine.square_async(&gpu, block)).unwrap();
        let ok = pollster::block_on(engine.verify_async(&gpu, block)).unwrap();
        assert_eq!(ok, !tamper, "tampered: {tamper}");
        // D is now D x either way: 3 * 3^(2^37) when untampered.
        let n = t.modulus();
        let x = BigUint::from(3u32).modpow(&(BigUint::from(1u32) << block), &n);
        let got = pollster::block_on(engine.check_words_async(&gpu)).unwrap();
        assert_eq!(t.value(&got), t.value(&d) * x % &n, "tampered: {tamper}");
    }
}

fn opts(block: u32, blocks_per_verify: u32) -> CheckOptions {
    CheckOptions {
        block,
        blocks_per_verify,
        ..CheckOptions::default()
    }
}

#[test]
fn checked_prp3_gives_the_known_answers() {
    let Some(gpu) = open("checked known answers") else {
        return;
    };
    // Blocks that divide p (the residue's block ends exactly at p: one block of p squarings, and
    // blocks of one), that do not, one block longer than p, and the defaults.
    for (p, o) in [
        (1279u32, opts(1279, 1)),
        (127, opts(1, 16)),
        (521, opts(10, 3)),
        (1279, opts(64, 2)),
        (2203, opts(5000, 1)),
        (4423, CheckOptions::default()),
    ] {
        let r = pollster::block_on(prp3_checked_async(&gpu, p, &o, |_, _| {})).unwrap();
        assert_eq!(r.residue, BigUint::from(9u32), "M{p} is prime");
        assert_eq!(r.errors, 0, "M{p}");
        assert!(r.verifications >= 1, "M{p}");
    }
    for p in [523u32, 9691] {
        let n = (BigUint::from(1u32) << p) - 1u32;
        let want = BigUint::from(3u32).modpow(&(BigUint::from(1u32) << p), &n);
        let r = pollster::block_on(prp3_checked_async(&gpu, p, &opts(100, 4), |_, _| {})).unwrap();
        assert_eq!(r.residue, want, "M{p}");
        assert_ne!(r.residue, BigUint::from(9u32), "M{p} is composite");
        assert_eq!(r.errors, 0, "M{p}");
    }
}

/// The schedule: p = 1279 with blocks of 10 is 128 blocks; verifications after block 2, every 25th
/// block (25, 50, 75, 100, 125) and the last (128).
#[test]
fn checked_prp3_verifies_on_schedule() {
    let Some(gpu) = open("checked schedule") else {
        return;
    };
    let mut calls = Vec::new();
    let r = pollster::block_on(prp3_checked_async(
        &gpu,
        1279,
        &opts(10, 25),
        |done, total| calls.push((done, total)),
    ))
    .unwrap();
    assert_eq!(r.residue, BigUint::from(9u32));
    assert_eq!(r.verifications, 7);
    assert_eq!(calls.len(), 128);
    assert_eq!(calls.last(), Some(&(1279, 1279)));
}

/// A corrupted state or check product is caught by the next verification, the run rolls back and
/// still returns the right residue; faults before and after the residue is read, in either vector.
#[test]
fn checked_prp3_recovers_from_injected_faults() {
    let Some(gpu) = open("checked faults") else {
        return;
    };
    let p = 1279u32;
    for (faults, errors) in [
        (vec![(55, FaultTarget::State)], 1),
        (vec![(55, FaultTarget::Check)], 1),
        // After the residue is read (at 1279), before the final verification at 1280.
        (vec![(1280, FaultTarget::State)], 1),
        // Two faults in different verification intervals, then one in the first block.
        (
            vec![
                (10, FaultTarget::State),
                (300, FaultTarget::Check),
                (900, FaultTarget::State),
            ],
            3,
        ),
    ] {
        let o = CheckOptions {
            faults: faults
                .iter()
                .map(|&(iteration, target)| Fault { iteration, target })
                .collect(),
            ..opts(10, 25)
        };
        let r = pollster::block_on(prp3_checked_async(&gpu, p, &o, |_, _| {})).unwrap();
        assert_eq!(r.residue, BigUint::from(9u32), "{faults:?}");
        assert_eq!(r.errors, errors, "{faults:?}");
    }
}

/// A fault that comes back every time the run passes the same point is not transient: the run
/// gives up after `max_consecutive_errors` failed verifications instead of looping.
#[test]
fn checked_prp3_gives_up_on_a_persistent_fault() {
    let Some(gpu) = open("checked persistent fault") else {
        return;
    };
    let o = CheckOptions {
        faults: vec![
            Fault {
                iteration: 40,
                target: FaultTarget::State,
            };
            3
        ],
        ..opts(10, 25)
    };
    let err = pollster::block_on(prp3_checked_async(&gpu, 1279, &o, |_, _| {})).unwrap_err();
    assert!(
        err.contains("3 errors in a row") && err.contains("failed Gerbicz-Li verification"),
        "{err}"
    );
    let zero = CheckOptions {
        block: 0,
        ..CheckOptions::default()
    };
    assert!(pollster::block_on(prp3_checked_async(&gpu, 1279, &zero, |_, _| {})).is_err());
}

#[test]
fn the_check_needs_enabling() {
    let Some(gpu) = open("check not enabled") else {
        return;
    };
    let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, 1279)).unwrap();
    let t = Ibdwt::new(1279).unwrap();
    let err = engine.set_check(&gpu, &vec![0; t.n()]).unwrap_err();
    assert!(err.contains("enable_check_async"), "{err}");
    for err in [
        pollster::block_on(engine.mul_check_async(&gpu)).unwrap_err(),
        pollster::block_on(engine.check_words_async(&gpu)).unwrap_err(),
        pollster::block_on(engine.verify_async(&gpu, 1)).unwrap_err(),
    ] {
        assert!(err.contains("enable_check_async"), "{err}");
    }
    // Argument errors: the engine stays usable.
    engine
        .set_words(&gpu, &t.to_words(&BigUint::from(3u32)))
        .unwrap();
    pollster::block_on(engine.square_async(&gpu, 1)).unwrap();
    let words = pollster::block_on(engine.words_async(&gpu)).unwrap();
    assert_eq!(t.value(&words), BigUint::from(9u32));
}

#[test]
fn the_engine_refuses_what_it_cannot_do() {
    let Some(gpu) = open("refusals") else {
        return;
    };
    assert!(pollster::block_on(MersenneEngine::new_async(&gpu, 63)).is_err());
    assert!(pollster::block_on(MersenneEngine::new_async(&gpu, 600_000_000)).is_err());
    let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, 1279)).unwrap();
    let err = engine.set_words(&gpu, &[0; 3]).unwrap_err();
    assert!(err.contains("words"), "{err}");
    // A word outside its balanced range is an argument error: refused, and the engine stays usable.
    let t = Ibdwt::new(1279).unwrap();
    let mut words = vec![0i64; t.n()];
    words[0] = 1 << (t.bits(0) - 1);
    let err = engine.set_words(&gpu, &words).unwrap_err();
    assert!(err.contains("word 0"), "{err}");
    words[0] = -(1 << (t.bits(0) - 1));
    engine.set_words(&gpu, &words).unwrap();
    let Some(other) = open("second device") else {
        return;
    };
    let err = pollster::block_on(engine.square_async(&other, 1)).unwrap_err();
    assert!(err.contains("another device"), "{err}");
}

#[test]
fn a_lost_device_errs_and_then_refuses() {
    let Some(gpu) = open("device loss") else {
        return;
    };
    let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, 4423)).unwrap();
    gpu.device.destroy();
    assert!(pollster::block_on(engine.square_async(&gpu, 10)).is_err());
    let err = pollster::block_on(engine.words_async(&gpu)).unwrap_err();
    assert!(err.contains("failed earlier"), "{err}");
}

/// The advertised range, at 2^18, 2^20, 2^23 and 2^24 words (2^17 to 2^23 points) with 31-bit words,
/// and at 2^18, 2^20, 2^21, 2^22, 2^23 and 2^24 with wide words at each length's largest exponent
/// (`max_exponent`: 36.5, 35.5, 35, 34.5, 34 and 33.5 bits a word on average), and p 37,156,667 in
/// 2^20 words (the earlier, looser bound needed 2^21): two
/// squarings on the GPU against two of the full-length CPU reference ([`Ibdwt::square_unpacked`]),
/// word for word, and at 2^18 also against `num-bigint`. The engine runs in the device's default
/// [`Int64Mode`], and wide words also in [`Int64Mode::Emulated`] (the browser form) on the same input.
#[test]
#[ignore = "manual: large lengths, minutes"]
fn large_lengths_match_the_cpu_twin() {
    let Some(gpu) = open("large lengths") else {
        return;
    };
    let mut rng = XorShift64::new(23);
    for (p, log2n) in [
        (6_000_001u32, 18u32),
        (20_000_001, 20),
        (259_999_999, 23),
        (519_999_999, 24),
        (9_568_256, 18),
        (37_224_448, 20),
        (37_156_667, 20),
        (73_400_320, 21),
        (144_703_488, 22),
        (285_212_672, 23),
        (562_036_736, 24),
    ] {
        let t = Ibdwt::new(p).unwrap();
        assert_eq!(t.log2n(), log2n, "p {p}");
        let width = t.word_width();
        let start = std::time::Instant::now();
        let mut engine =
            pollster::block_on(MersenneEngine::with_ibdwt_async(&gpu, t.clone())).expect("engine");
        eprintln!(
            "p {p}, 2^{log2n} {width:?} words: engine built in {:.1?}",
            start.elapsed()
        );
        let x = random_below(&mut rng, &t.modulus());
        let words = t.to_words(&x);
        engine.set_words(&gpu, &words).unwrap();
        let start = std::time::Instant::now();
        pollster::block_on(engine.square_async(&gpu, 2)).unwrap();
        let got = pollster::block_on(engine.words_async(&gpu)).unwrap();
        eprintln!(
            "p {p}: 2 squarings and read back on the GPU in {:.1?}",
            start.elapsed()
        );
        drop(engine);
        let emulated = (width == WordWidth::Wide).then(|| {
            let mut e = pollster::block_on(MersenneEngine::with_ibdwt_in_async(
                &gpu,
                t.clone(),
                Int64Mode::Emulated,
            ))
            .expect("emulated engine");
            e.set_words(&gpu, &words).unwrap();
            pollster::block_on(e.square_async(&gpu, 2)).unwrap();
            pollster::block_on(e.words_async(&gpu)).unwrap()
        });
        let start = std::time::Instant::now();
        let mut cpu = words;
        for _ in 0..2 {
            t.square_unpacked(&mut cpu).unwrap();
        }
        eprintln!(
            "p {p}: 2 squarings on the full-length CPU reference in {:.1?}",
            start.elapsed()
        );
        assert!(got == cpu, "p {p}: GPU words differ from the CPU reference");
        if let Some(em) = emulated {
            assert!(
                em == cpu,
                "p {p}: emulated GPU words differ from the CPU reference"
            );
            eprintln!("p {p}: emulated form matches too");
        }
        if log2n == 18 {
            // num-bigint's division is quadratic, so reduce by folding: 2^p = 1.
            let fold = |v: BigUint| {
                let mask = t.modulus();
                let mut v = v;
                while v.bits() > u64::from(p) {
                    v = (&v & &mask) + (&v >> p);
                }
                if v == mask { BigUint::from(0u32) } else { v }
            };
            let sq = fold(&x * &x);
            assert_eq!(t.value(&got), fold(&sq * &sq), "p {p}");
        }
        eprintln!("p {p}: 2^{log2n} words match");
    }
}

#[test]
#[ignore = "manual: minutes on a fast GPU"]
fn m756839_is_a_probable_prime_under_the_check() {
    let Some(gpu) = open("M756839 checked") else {
        return;
    };
    let r = pollster::block_on(prp3_checked_async(
        &gpu,
        756_839,
        &CheckOptions::default(),
        |_, _| {},
    ))
    .unwrap();
    assert_eq!(r.residue, BigUint::from(9u32));
    assert_eq!(r.errors, 0);
}

#[test]
#[ignore = "manual: minutes on a fast GPU"]
fn m756839_is_a_probable_prime() {
    let Some(gpu) = open("M756839") else {
        return;
    };
    let v = pollster::block_on(prp3_async(&gpu, 756_839, |done, total| {
        eprintln!("{done} / {total}")
    }))
    .unwrap();
    assert_eq!(v, BigUint::from(9u32));
}

/// Runs `stage` (its source in `mode` for `width` words) once with `buffers` bound after the
/// parameter block, over `threads` invocations, the grid as the engine lays it out; `rows` is the
/// layout of the words ([`Stage::source_rows`]).
fn dispatch_stage(
    gpu: &Gpu,
    (stage, mode, width, rows): (Stage, Int64Mode, WordWidth, u32),
    params: &[u32; 12],
    buffers: &[&wgpu::Buffer],
    threads: u64,
) {
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(stage.name()),
        source: wgpu::ShaderSource::Wgsl(stage.source_rows(mode, width, rows).into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(stage.name()),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("params"),
        size: 48,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bytes: Vec<u8> = params.iter().flat_map(|w| w.to_le_bytes()).collect();
    gpu.queue.write_buffer(&uniform, 0, &bytes);
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: uniform.as_entire_binding(),
    }];
    entries.extend(
        buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: b.as_entire_binding(),
            }),
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(stage.name()),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let groups = threads.div_ceil(256).max(1);
    let x = groups.min(65_535);
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x as u32, groups.div_ceil(x) as u32, 1);
    }
    gpu.queue.submit([enc.finish()]);
}

/// The first `bytes` of `buffer`, read back.
fn read_buffer(gpu: &Gpu, buffer: &wgpu::Buffer, bytes: u64) -> Vec<u32> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
    gpu.queue.submit([enc.finish()]);
    gpu.read_back(&staging, bytes).expect("read back")
}

/// The stages that touch the words, on the lengths of three rows: [`Stage::Load`], then (with the
/// scale a transform would have undone put back on the host) [`Stage::Carry1`] and [`Stage::Carry2`],
/// against the CPU twin. The word boundaries `ceil(j p / n)`, the weights and the chunks' carries
/// all depend on `n` here; the transform stages are not involved. At three rows `Load` ends with the
/// forward 3-point DFT across the rows and `Dft3` is the inverse one before `Carry1`, which with the
/// rotation (a field multiplication, which commutes with them) between give back the words.
///
/// Load multiplies word `j` by its weight, `2^(s_j e)`; carry pass 1 multiplies by the inverse
/// weight and `2^-(log2n + 1)` (the scale of the inverse transform and the pairing), so rotating the
/// loaded values left by `log2n + 1` between the two gives back the words, as residues, and carry
/// pass 1 must split exactly what [`Ibdwt::carry`] does from the CRT of those.
#[test]
fn the_word_stages_match_the_cpu_twin_at_three_rows() {
    let Some(gpu) = open("word stages at three rows") else {
        return;
    };
    let mut rng = XorShift64::new(91);
    // (p, rows, log2n): both shapes, narrow and wide words, a few chunks to millions, p near the
    // largest the 3 * 2^22 words take (427,819,008: 3 p + 2 is the largest value the emulated start
    // divides, below 2^31).
    let cases: [(u32, u32, u32); 14] = [
        (127, 3, 2),
        (521, 3, 4),
        (4001, 3, 5),
        (4423, 3, 6),
        (86_243, 3, 10),
        (1_257_787, 3, 14),
        (1_257_787, 1, 16),
        (86_243, 1, 12),
        (40_000_001, 3, 19),
        (110_100_480, 3, 20),
        (110_100_481, 1, 22),
        (217_055_232, 3, 21),
        (427_819_008, 3, 22),
        (13_466_917, 1, 19),
    ];
    for (p, rows, log2n) in cases {
        let t = Ibdwt::with_rows(p, rows, log2n).unwrap_or_else(|e| panic!("{p}: {e}"));
        let (n, width) = (t.n(), t.word_width());
        let chunks = n.div_ceil(CARRY_CHUNK);
        // Words as the host makes them: random with carries, all at the top, and balanced.
        let cap = if width == WordWidth::Narrow { 30 } else { 50 };
        let big = |j: usize| 1i64 << (t.bits(j) + 6).min(cap);
        let random: Vec<i64> = (0..n)
            .map(|j| (rng.next_u64() % (2 * big(j) as u64)) as i64 - big(j))
            .collect();
        let top: Vec<i64> = (0..n).map(|j| big(j) / 2).collect();
        let low: Vec<i64> = (0..n).map(|j| -(1i64 << (t.bits(j) - 1))).collect();
        for (case, x) in [("random", random), ("top", top), ("low", low)] {
            for mode in Int64Mode::ALL {
                let what = format!(
                    "p {p} rows {rows} 2^{log2n} {width:?} {case} {}",
                    mode.name()
                );
                let params: [u32; 12] = [
                    n as u32,
                    n as u32,
                    log2n,
                    0,
                    p,
                    t.e(M31),
                    t.e(M61),
                    crt_inverse() as u32,
                    0,
                    log2n - 1,
                    0,
                    0,
                ];
                let storage = wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC;
                let buffer = |bytes: u64| {
                    gpu.device.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size: bytes,
                        usage: storage,
                        mapped_at_creation: false,
                    })
                };
                let wbytes = width.bytes() * n as u64;
                let (words, f31, f61) =
                    (buffer(wbytes), buffer(4 * n as u64), buffer(8 * n as u64));
                let (out, carries, flag) = (buffer(wbytes), buffer(8 * chunks as u64), buffer(4));
                let encoded: Vec<u8> = match width {
                    WordWidth::Narrow => x.iter().flat_map(|&w| (w as i32).to_le_bytes()).collect(),
                    WordWidth::Wide => x.iter().flat_map(|w| w.to_le_bytes()).collect(),
                };
                gpu.queue.write_buffer(&words, 0, &encoded);
                let on = |stage| (stage, mode, width, rows);
                // One invocation a word of a row at three rows (the 3-point DFT is in Load).
                let mut load_params = params;
                load_params[0] = (n / rows as usize) as u32;
                dispatch_stage(
                    &gpu,
                    on(Stage::Load),
                    &load_params,
                    &[&words, &f31, &f61],
                    u64::from(load_params[0]),
                );
                let l31 = read_buffer(&gpu, &f31, 4 * n as u64);
                let l61 = read_buffer(&gpu, &f61, 8 * n as u64);
                let mut r31 = Vec::with_capacity(n);
                let mut r61 = Vec::with_capacity(n);
                // What Load gives: the weighted words, and with three rows the forward 3-point DFT
                // across them (column word w of row i is at i 2^log2n + w, in the point w / 2 of
                // the row, whose index mod 3 is (R i + w / 2) mod 3, R = 2^(log2n - 1)).
                let expect = |f: megamath::arith::gfq::Mersenne| -> Vec<u64> {
                    let at: Vec<u64> = (0..n)
                        .map(|j| f.shl(to_field(f, x[j]), t.weight_shift(f, j)))
                        .collect();
                    if rows == 1 {
                        return at;
                    }
                    let c = f.cube_root_of_unity();
                    let pow = [1, c, f.mul(c, c)];
                    (0..n)
                        .map(|j| {
                            let (o, w) = (j >> log2n, j & ((1 << log2n) - 1));
                            (0..3usize).fold(0u64, |acc, k| {
                                let t = ((1usize << (log2n - 1)) % 3 * k + (w >> 1)) % 3;
                                f.add(acc, f.mul(at[(k << log2n) + w], pow[(o * t) % 3]))
                            })
                        })
                        .collect()
                };
                let (e31, e61) = (expect(M31), expect(M61));
                for j in 0..n {
                    assert_eq!(u64::from(l31[j]), e31[j], "{what}: Load 31 of word {j}");
                    let got = u64::from(l61[2 * j]) | (u64::from(l61[2 * j + 1]) << 32);
                    assert_eq!(got, e61[j], "{what}: Load 61 of word {j}");
                    // What the transform would have scaled by, put back.
                    r31.push(M31.shl(l31[j] as u64, (log2n + 1) % 31));
                    r61.push(M61.shl(got, (log2n + 1) % 61));
                }
                let up31: Vec<u8> = r31.iter().flat_map(|&v| (v as u32).to_le_bytes()).collect();
                let up61: Vec<u8> = r61.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.queue.write_buffer(&f31, 0, &up31);
                gpu.queue.write_buffer(&f61, 0, &up61);
                if rows == 3 {
                    // The inverse 3-point DFT across the rows, which Carry1 follows.
                    let mut dft_params = params;
                    dft_params[0] = (2 * n / rows as usize) as u32;
                    dispatch_stage(
                        &gpu,
                        on(Stage::Dft3),
                        &dft_params,
                        &[&f31, &f61],
                        u64::from(dft_params[0]),
                    );
                }
                dispatch_stage(
                    &gpu,
                    on(Stage::Carry1),
                    &[
                        chunks as u32,
                        params[1],
                        params[2],
                        0,
                        p,
                        params[5],
                        params[6],
                        params[7],
                        0,
                        log2n - 1,
                        0,
                        0,
                    ],
                    &[&f31, &f61, &out, &carries],
                    chunks as u64,
                );
                dispatch_stage(
                    &gpu,
                    on(Stage::Carry2),
                    &[
                        chunks as u32,
                        params[1],
                        params[2],
                        0,
                        p,
                        params[5],
                        params[6],
                        params[7],
                        0,
                        log2n - 1,
                        0,
                        0,
                    ],
                    &[&out, &carries, &flag],
                    chunks as u64,
                );
                let raw = read_buffer(&gpu, &out, wbytes);
                let got: Vec<i64> = match width {
                    WordWidth::Narrow => raw.iter().map(|&w| i64::from(w as i32)).collect(),
                    WordWidth::Wide => raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&[lo, hi]| (u64::from(lo) | (u64::from(hi) << 32)) as i64)
                        .collect(),
                };
                let flagged = read_buffer(&gpu, &flag, 4)[0] != 0;
                if rows == 3 && (1u64 << log2n) >= 256 {
                    // Dft3Carry, the two stages in one pass, from the same field values.
                    gpu.queue.write_buffer(&f31, 0, &up31);
                    gpu.queue.write_buffer(&f61, 0, &up61);
                    gpu.queue
                        .write_buffer(&carries, 0, &vec![0u8; carries.size() as usize]);
                    gpu.queue.write_buffer(&flag, 0, &[0u8; 4]);
                    let groups = (1u32 << log2n) / 256;
                    let fused = [
                        groups,
                        params[1],
                        params[2],
                        0,
                        p,
                        params[5],
                        params[6],
                        params[7],
                        0,
                        log2n - 1,
                        0,
                        0,
                    ];
                    dispatch_stage(
                        &gpu,
                        on(Stage::Dft3Carry),
                        &fused,
                        &[&f31, &f61, &out, &carries],
                        u64::from(groups) * 256,
                    );
                    // LoadCarry from the same unsettled words and carries: carry pass 2 and the load
                    // in one pass, which must give what Load gives from the settled words below.
                    let (g31, g61, flag2) = (buffer(4 * n as u64), buffer(8 * n as u64), buffer(4));
                    gpu.queue.write_buffer(&flag2, 0, &[0u8; 4]);
                    dispatch_stage(
                        &gpu,
                        on(Stage::LoadCarry),
                        &fused,
                        &[&out, &carries, &flag2, &g31, &g61],
                        u64::from(groups) * 256,
                    );
                    dispatch_stage(
                        &gpu,
                        on(Stage::Carry2),
                        &[
                            chunks as u32,
                            params[1],
                            params[2],
                            0,
                            p,
                            params[5],
                            params[6],
                            params[7],
                            0,
                            log2n - 1,
                            0,
                            0,
                        ],
                        &[&out, &carries, &flag],
                        chunks as u64,
                    );
                    assert!(
                        read_buffer(&gpu, &out, wbytes) == raw,
                        "{what}: Dft3Carry gives other words than Dft3 and Carry1"
                    );
                    assert_eq!(read_buffer(&gpu, &flag, 4)[0] != 0, flagged, "{what}: flag");
                    dispatch_stage(
                        &gpu,
                        on(Stage::Load),
                        &load_params,
                        &[&out, &f31, &f61],
                        u64::from(load_params[0]),
                    );
                    assert!(
                        read_buffer(&gpu, &g31, 4 * n as u64)
                            == read_buffer(&gpu, &f31, 4 * n as u64)
                            && read_buffer(&gpu, &g61, 8 * n as u64)
                                == read_buffer(&gpu, &f61, 8 * n as u64),
                        "{what}: LoadCarry loads other values than Carry2 and Load"
                    );
                    assert_eq!(
                        read_buffer(&gpu, &flag2, 4)[0] != 0,
                        flagged,
                        "{what}: LoadCarry's flag"
                    );
                }
                let values: Vec<(i64, i64)> = x
                    .iter()
                    .map(|&w| crt(to_field(M31, w), to_field(M61, w)))
                    .collect();
                let mut want = vec![0i64; n];
                match t.carry(&values, &mut want) {
                    Ok(()) => {
                        assert!(!flagged, "{what}: flag set");
                        if let Some(j) = (0..n).find(|&j| got[j] != want[j]) {
                            panic!(
                                "{what}: word {j} is {}, the CPU twin has {}",
                                got[j], want[j]
                            );
                        }
                        if p < 200_000 {
                            let (a, b) = (t.value(&got), t.value(&x));
                            assert_eq!(a, b, "{what}: the words are not the same number");
                        }
                    }
                    Err(_) => assert!(flagged, "{what}: a carry ran past a chunk, no flag"),
                }
            }
        }
        eprintln!("p {p} rows {rows} 2^{log2n}: word stages match");
    }
}

/// The transforms of three rows (`3 * 2^k` words, `Ibdwt::with_rows`) on the GPU, against the CPU twin
/// word for word, in both `Int64Mode` forms: squarings and products of random values and of the
/// extreme words, from the shortest length (tail only, 3 * 2^2 words) through the head passes (rows of
/// 2^11 points and more). Small `p` also against `num-bigint`. The CPU twin is slow at millions of
/// words: `three_row_transforms_match_the_cpu_twin_at_millions_of_words` has those.
#[test]
fn three_row_transforms_match_the_cpu_twin() {
    three_rows_against_the_twin(
        "three rows",
        &[
            (127, 2),
            (521, 4),
            (4001, 5),
            (4423, 6),
            (9689, 8),
            (86_243, 10),
            (200_003, 11),
            (400_009, 12),
            (1_257_787, 14),
            (4_000_037, 16),
        ],
    );
}

#[test]
#[ignore = "manual: the CPU twin takes minutes at millions of words"]
fn three_row_transforms_match_the_cpu_twin_at_millions_of_words() {
    three_rows_against_the_twin(
        "three rows, millions of words",
        &[(13_466_917, 19), (55_836_672, 19), (110_100_480, 20)],
    );
}

fn three_rows_against_the_twin(what: &str, cases: &[(u32, u32)]) {
    let Some(gpu) = open(what) else {
        return;
    };
    let mut rng = XorShift64::new(97);
    for &(p, log2n) in cases {
        let t = Ibdwt::with_rows(p, 3, log2n).unwrap_or_else(|e| panic!("{p}: {e}"));
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let n = t.modulus();
        let low: Vec<i64> = (0..t.n()).map(|j| -(1i64 << (t.bits(j) - 1))).collect();
        let high: Vec<i64> = (0..t.n()).map(|j| (1i64 << (t.bits(j) - 1)) - 1).collect();
        let random = |rng: &mut XorShift64| t.to_words(&random_below(rng, &n));
        let big = p < 200_000;
        // What the CPU twin gives, once for both forms.
        let squares: Vec<(Vec<i64>, Vec<i64>)> = [random(&mut rng), low.clone(), high.clone()]
            .into_iter()
            .map(|x| {
                let mut cpu = x.clone();
                for _ in 0..3 {
                    t.square(&mut cpu, &t31, &t61).unwrap();
                }
                (x, cpu)
            })
            .collect();
        let products: Vec<(Vec<i64>, Vec<i64>, Vec<i64>)> = [
            (random(&mut rng), random(&mut rng)),
            (low.clone(), low.clone()),
            (high.clone(), low.clone()),
        ]
        .into_iter()
        .map(|(d, x)| {
            let mut cpu = d.clone();
            t.mul(&mut cpu, &x, &t31, &t61).unwrap();
            (d, x, cpu)
        })
        .collect();
        for mode in Int64Mode::ALL {
            let what = format!("p {p} 3 * 2^{log2n} {}", mode.name());
            let mut engine =
                pollster::block_on(MersenneEngine::with_ibdwt_in_async(&gpu, t.clone(), mode))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
            pollster::block_on(engine.enable_check_async(&gpu)).expect("check state");
            for (k, (x, cpu)) in squares.iter().enumerate() {
                engine.set_words(&gpu, x).unwrap();
                pollster::block_on(engine.square_async(&gpu, 3)).unwrap();
                let got = pollster::block_on(engine.words_async(&gpu)).unwrap();
                if let Some(j) = (0..t.n()).find(|&j| got[j] != cpu[j]) {
                    panic!(
                        "{what} square {k}: word {j} is {}, the CPU twin {}",
                        got[j], cpu[j]
                    );
                }
                if big && k == 0 {
                    let want = t.value(x).modpow(&BigUint::from(8u32), &n);
                    assert_eq!(t.value(&got), want, "{what}: against num-bigint");
                }
            }
            for (k, (d, x, cpu)) in products.iter().enumerate() {
                engine.set_words(&gpu, x).unwrap();
                engine.set_check(&gpu, d).unwrap();
                pollster::block_on(engine.mul_check_async(&gpu)).unwrap();
                let got = pollster::block_on(engine.check_words_async(&gpu)).unwrap();
                if let Some(j) = (0..t.n()).find(|&j| got[j] != cpu[j]) {
                    panic!(
                        "{what} product {k}: word {j} is {}, the CPU twin {}",
                        got[j], cpu[j]
                    );
                }
                if big {
                    assert_eq!(
                        t.value(&got),
                        t.value(d) * t.value(x) % &n,
                        "{what} product {k}: against num-bigint"
                    );
                }
            }
        }
        eprintln!("p {p} 3 * 2^{log2n}: squarings and products match");
    }
}

/// `3^(2^p) mod 2^p - 1` on the GPU through a transform of three rows: 9 for the Mersenne primes,
/// the CPU value for composites.
#[test]
fn three_row_prp3_gives_the_known_answers_on_the_gpu() {
    let Some(gpu) = open("three rows known answers") else {
        return;
    };
    let run = |p: u32, mode: Int64Mode| {
        let t = Ibdwt::with_rows(p, 3, 2)
            .ok()
            .or_else(|| (3..=20).find_map(|k| Ibdwt::with_rows(p, 3, k).ok()))
            .unwrap();
        let mut engine =
            pollster::block_on(MersenneEngine::with_ibdwt_in_async(&gpu, t.clone(), mode))
                .expect("engine");
        engine
            .set_words(&gpu, &t.to_words(&BigUint::from(3u32)))
            .unwrap();
        pollster::block_on(engine.square_async(&gpu, u64::from(p))).unwrap();
        t.value(&pollster::block_on(engine.words_async(&gpu)).unwrap())
    };
    for mode in Int64Mode::ALL {
        for p in [607u32, 1279, 2203, 2281, 3217, 4253, 4423, 9689] {
            assert_eq!(
                run(p, mode),
                BigUint::from(9u32),
                "M{p} is prime ({})",
                mode.name()
            );
        }
        for p in [1009u32, 9691] {
            let n = (BigUint::from(1u32) << p) - 1u32;
            let want = BigUint::from(3u32).modpow(&(BigUint::from(1u32) << p), &n);
            let got = run(p, mode);
            assert_eq!(got, want, "M{p} ({})", mode.name());
            assert_ne!(got, BigUint::from(9u32), "M{p} is composite");
        }
    }
}

/// The checked run and its verification on transforms of three rows: `verify_async` passes on
/// consistent state and fails on a tampered check product, as at one row
/// (`a_verification_passes_on_consistent_state_and_fails_otherwise`), and `prp3_checked_on_async`
/// gives the known answers (9 for the Mersenne primes) and recovers from an injected fault, in both
/// forms of the stages. The lengths are the shortest three-row ones for each exponent that fits.
#[test]
fn three_row_runs_are_checked_like_one_row_runs() {
    let Some(gpu) = open("three rows checked") else {
        return;
    };
    let rows3 = |p: u32| {
        (2..=22)
            .find_map(|k| Ibdwt::with_rows(p, 3, k).ok())
            .unwrap_or_else(|| panic!("{p}: no three-row transform"))
    };
    for mode in Int64Mode::ALL {
        let engine = |t: &Ibdwt| {
            pollster::block_on(MersenneEngine::with_ibdwt_in_async(&gpu, t.clone(), mode))
                .expect("engine")
        };
        // The verification.
        let (p, block) = (4423u32, 37u64);
        let t = rows3(p);
        let mut e = engine(&t);
        pollster::block_on(e.enable_check_async(&gpu)).expect("check state");
        let three = t.to_words(&BigUint::from(3u32));
        for tamper in [false, true] {
            e.set_words(&gpu, &three).unwrap();
            let mut d = three.clone();
            if tamper {
                d[5] ^= 1;
            }
            e.set_check(&gpu, &d).unwrap();
            pollster::block_on(e.square_async(&gpu, block)).unwrap();
            let ok = pollster::block_on(e.verify_async(&gpu, block)).unwrap();
            assert_eq!(ok, !tamper, "{}: tampered: {tamper}", mode.name());
        }
        // The checked run: the answers, and one fault in each vector.
        for p in [607u32, 1279, 2203, 4253] {
            let t = rows3(p);
            let report = pollster::block_on(prp3_checked_on_async(
                &gpu,
                engine(&t),
                &opts(10, 25),
                |_, _| {},
            ))
            .unwrap();
            assert_eq!(
                report.residue,
                BigUint::from(9u32),
                "M{p} ({})",
                mode.name()
            );
            assert_eq!(report.errors, 0, "M{p} ({})", mode.name());
        }
        let t = rows3(1279);
        for target in [FaultTarget::State, FaultTarget::Check] {
            let o = CheckOptions {
                faults: vec![Fault {
                    iteration: 55,
                    target,
                }],
                ..opts(10, 25)
            };
            let r =
                pollster::block_on(prp3_checked_on_async(&gpu, engine(&t), &o, |_, _| {})).unwrap();
            assert_eq!(
                r.residue,
                BigUint::from(9u32),
                "{target:?} ({})",
                mode.name()
            );
            assert_eq!(r.errors, 1, "{target:?} ({})", mode.name());
        }
    }
}

/// `MersenneEngine::new_async` runs three rows where `Ibdwt::fastest` says they are faster (10M and up,
/// words of at most 31 bits) and the power of two elsewhere, with the same words as the CPU twin of
/// the transform it chose, in both forms of the stages.
#[test]
fn the_default_engine_runs_three_rows_where_they_are_faster() {
    let Some(gpu) = open("default engine") else {
        return;
    };
    let mut rng = XorShift64::new(31);
    for (p, rows) in [
        (3_000_017u32, 1u32),
        (4_000_037, 1),
        (6_000_001, 3),
        (10_000_001, 3),
    ] {
        for mode in Int64Mode::ALL {
            let mut engine =
                pollster::block_on(MersenneEngine::new_in_async(&gpu, p, mode)).expect("engine");
            let t = engine.ibdwt().clone();
            assert_eq!(t.rows(), rows, "p {p}");
            let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
            let words = t.to_words(&random_below(&mut rng, &t.modulus()));
            engine.set_words(&gpu, &words).unwrap();
            pollster::block_on(engine.square_async(&gpu, 2)).unwrap();
            let got = pollster::block_on(engine.words_async(&gpu)).unwrap();
            let mut cpu = words;
            for _ in 0..2 {
                t.square(&mut cpu, &t31, &t61).unwrap();
            }
            assert!(
                got == cpu,
                "p {p} ({}): GPU words differ from the twin",
                mode.name()
            );
        }
    }
}
