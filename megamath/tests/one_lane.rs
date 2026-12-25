//! The Fermat path on a device without subgroups: one lane per number, 13-bit limbs. Every test opens
//! the selected adapter without `Features::SUBGROUP` (wgpu then rejects any shader that uses a subgroup
//! operation), so the whole path runs as it does on an adapter that has none, and compares it with
//! the CPU reference.
mod common;
use megamath::executor::gpu::runner::Runner;
use megamath::executor::gpu::{Batch, Gpu, run_async, run_mul_async};
use megamath::kernel::{KernelConfig, Packing, Squaring, Target, Variant};
use megamath::observe::{Event, Observer, Silent};
use megamath::policy::{Backend, Hybrid, Options};
use megamath::primality::{PrimalityTest, Verdict};
use megamath::scheme::{Caps, LimbScheme};
use megamath::tune::{self, Cache, MemoryCache, SchemeChoice};
use megamath_support::*;
use num_bigint::BigUint;
use num_traits::One;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// The selected adapter opened without subgroups, or `None` after a loud skip.
fn open() -> Option<Gpu> {
    match common::open_with(&common::selector_without_subgroups()) {
        Ok(g) => {
            assert!(!g.caps().subgroups);
            assert!(!g.device.features().contains(wgpu::Features::SUBGROUP));
            eprintln!("adapter: {} ({:?})", g.info.name, g.info.backend);
            Some(g)
        }
        Err(e) => {
            common::skip(format!("one lane: no adapter: {e}"));
            None
        }
    }
}

fn one_lane(bits: u32, wg: u32) -> KernelConfig {
    KernelConfig::for_bits(bits, 1, wg, Variant::Unrolled)
}

fn all_ones(bits: u32) -> BigUint {
    (BigUint::one() << bits) - 1u32
}

/// `2^(bits - 1) + 1`: long runs of zero limbs.
fn sparse(bits: u32) -> BigUint {
    (BigUint::one() << (bits - 1)) + 1u32
}

#[test]
fn the_sources_need_no_capability_and_are_the_same_on_both_targets() {
    for bits in [2u32, 48, 64, 254, 1019, 2029, 3000] {
        let cfg = one_lane(bits, 64);
        assert!(cfg.validate().is_ok(), "{cfg:?}");
        assert_eq!(cfg.requires(), Caps::default());
        for (what, native, browser) in [
            (
                "squaring",
                cfg.try_wgsl_for(Target::Native),
                cfg.try_wgsl_for(Target::Browser),
            ),
            (
                "fermat",
                cfg.try_fermat_wgsl_for(Target::Native),
                cfg.try_fermat_wgsl_for(Target::Browser),
            ),
            (
                "mul",
                cfg.try_mul_wgsl_for(Target::Native),
                cfg.try_mul_wgsl_for(Target::Browser),
            ),
        ] {
            let src = native.unwrap_or_else(|e| panic!("{cfg:?} {what}: {e}"));
            assert_eq!(Ok(&src), browser.as_ref(), "{cfg:?} {what}");
            for word in ["subgroup", "enable ", "u64", "i64"] {
                assert!(!src.contains(word), "{cfg:?} {what} contains {word:?}");
            }
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{cfg:?} {what}: {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{cfg:?} {what}: {e:?}"));
        }
    }
}

#[test]
fn one_lane_exists_for_13_bit_fused_squaring_only() {
    let ok = one_lane(2029, 64);
    assert_eq!(ok.limbs, 157, "no padding to a lane count");
    let limb32 = KernelConfig::for_bits_scheme(LimbScheme::Limb32, 2029, 1, 64, Variant::Unrolled);
    let symmetric = ok.with_squaring(Squaring::Symmetric);
    for bad in [limb32, symmetric, symmetric.with_packing(Packing::Pairs)] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
    // The smallest class has four limbs at every width, so its kernels are the ones that were tuned.
    for bits in [2u32, 9, 10, 48] {
        assert_eq!(one_lane(bits, 64).limbs, 4, "{bits} bits");
    }
}

/// Montgomery squaring chains at `limbs` limbs against the reference chain: random moduli of
/// `13 * limbs - 3` bits (R > 4n), the all-ones and the sparse one.
fn check_chain(gpu: &Gpu, limbs: u32, wg: u32, squarings: u32) {
    let cfg = KernelConfig::new(1, wg, Variant::Unrolled).with_limbs(limbs);
    let bits = 13 * limbs - 3;
    let mut values = Batch::random_values(67, bits, 9);
    for n in [all_ones(bits), sparse(bits)] {
        values.push((n.clone(), &n - 1u32));
    }
    let batch = Batch::from_values_cfg(&values, &cfg);
    let run = pollster::block_on(run_async(gpu, cfg, &batch, squarings, 1)).expect("run");
    let l = limbs as usize;
    for (i, (n, x0)) in values.iter().enumerate() {
        let got = &run.x[i * l..(i + 1) * l];
        assert!(cfg.scheme.normalised(got), "{cfg:?} instance {i}");
        let got = cfg.scheme.unpack(got);
        assert!(got < n * 2u32, "{cfg:?} instance {i}: not below 2n");
        assert_eq!(
            &got % n,
            cfg.scheme.chain(n, x0, squarings, l),
            "{cfg:?} instance {i}: wrong value"
        );
    }
}

/// Limb counts around the 20 steps between carry passes, up to the 2,029-bit size and above it.
#[test]
fn squaring_chains_match_the_reference_at_every_carry_pass_layout() {
    let Some(gpu) = open() else { return };
    for limbs in [1u32, 2, 4, 5, 19, 20, 21, 39, 40, 41, 80, 157, 160, 200] {
        check_chain(&gpu, limbs, 64, 3);
    }
    for wg in [128, 256] {
        check_chain(&gpu, 40, wg, 3);
        check_chain(&gpu, 157, wg, 3);
    }
    for limbs in [4, 41, 157] {
        check_chain(&gpu, limbs, 64, 128);
    }
}

/// `a b R^-1 mod n` for operands up to `4n - 1`, once and chained.
#[test]
fn multiplies_match_the_reference() {
    let Some(gpu) = open() else { return };
    let mut rng = XorShift64::new(5);
    for bits in [20u32, 48, 49, 100, 256, 1019, 2029] {
        let cfg = one_lane(bits, 64);
        let mut values = Vec::new();
        let mut ns: Vec<BigUint> = (0..20)
            .map(|_| random_odd_modulus(&mut rng, bits))
            .collect();
        ns.extend([all_ones(bits), sparse(bits)]);
        for n in ns {
            let four_n = &n * 4u32;
            let top = &four_n - 1u32;
            values.push((
                n.clone(),
                random_below(&mut rng, &four_n),
                random_below(&mut rng, &four_n),
            ));
            values.push((n.clone(), top.clone(), top.clone()));
            values.push((n, BigUint::from(0u32), top));
        }
        let l = cfg.limbs as usize;
        for times in [1u32, 3] {
            let out = pollster::block_on(run_mul_async(&gpu, cfg, &values, times)).expect("mul");
            for (i, (n, a, b)) in values.iter().enumerate() {
                let got = &out[i * l..(i + 1) * l];
                assert!(cfg.scheme.normalised(got), "{cfg:?} case {i}");
                let got = cfg.scheme.unpack(got);
                assert!(got < n * 2u32, "{cfg:?} case {i}: not below 2n");
                let want = (0..times).fold(a.clone(), |x, _| mont_mul_bits(n, &x, b, cfg.r_bits()));
                assert_eq!(&got % n, want % n, "{cfg:?} case {i}, {times} times");
            }
        }
    }
}

fn mixed(bits: u32, random: u32, prps: u32, seed: u64) -> Vec<BigUint> {
    let mut rng = XorShift64::new(seed);
    let mut ns: Vec<BigUint> = (0..random)
        .map(|_| random_odd_modulus(&mut rng, bits))
        .collect();
    ns.extend((0..prps).map(|_| random_prp(&mut rng, bits)));
    ns
}

fn truth(ns: &[BigUint]) -> Vec<Verdict> {
    ns.iter()
        .map(|n| Verdict::from_prp(fermat_base2(n)))
        .collect()
}

fn check_fermat(gpu: &Gpu, bits: u32, wg: u32, ns: &[BigUint], segment: Option<u32>) {
    let cfg = one_lane(bits, wg);
    let mut runner = pollster::block_on(Runner::new_async(gpu, cfg, bits, 64)).expect("runner");
    runner.segment_override = segment;
    let got = pollster::block_on(runner.fermat_async(gpu, ns)).expect("fermat");
    assert_eq!(got, truth(ns), "{cfg:?} at {bits} bits");
}

#[test]
fn every_odd_number_from_3_to_4095_matches_the_reference() {
    let mut groups: BTreeMap<u32, Vec<BigUint>> = BTreeMap::new();
    for v in (3u32..4096).step_by(2) {
        let n = BigUint::from(v);
        groups.entry(n.bits() as u32).or_default().push(n);
    }
    let Some(gpu) = open() else { return };
    for (&bits, ns) in &groups {
        check_fermat(&gpu, bits, 64, ns, None);
    }
}

/// All-ones, sparse, random and probable-prime candidates of each length.
fn check_lengths(lengths: &[u32]) {
    let Some(gpu) = open() else { return };
    for &bits in lengths {
        let mut ns = vec![all_ones(bits), sparse(bits)];
        ns.extend(mixed(bits, 12, 2, 0x013 + u64::from(bits)));
        check_fermat(&gpu, bits, 64, &ns, None);
    }
}

/// Lengths on both sides of 13-bit limb classes (`13k - 4` is the longest of a class) and of the 32-bit
/// exponent words. The long lengths are a test of their own: they compile slowly on software adapters.
#[test]
fn verdicts_match_the_reference_at_the_limb_boundaries_up_to_517_bits() {
    check_lengths(&[
        20, 26, 31, 32, 33, 48, 49, 61, 62, 63, 64, 65, 127, 256, 257, 516, 517,
    ]);
}

#[test]
fn verdicts_match_the_reference_at_the_limb_boundaries_up_to_2029_bits() {
    check_lengths(&[1019, 1024, 1279, 2024, 2025, 2029]);
}

#[test]
fn chunks_segments_and_workgroup_sizes_do_not_change_the_verdicts() {
    let Some(gpu) = open() else { return };
    let ns = mixed(1019, 70, 3, 21);
    check_fermat(&gpu, 1019, 64, &ns, Some(97));
    check_fermat(&gpu, 1019, 128, &ns, None);
    check_fermat(&gpu, 1019, 256, &ns, None);
}

#[test]
fn checked_runs_match_the_reference_and_never_alarm() {
    let Some(gpu) = open() else { return };
    for bits in [3u32, 41, 42, 130, 300, 2029] {
        let cfg = one_lane(bits, 64);
        let mut r = pollster::block_on(Runner::new_async(&gpu, cfg, bits, 64)).expect("runner");
        pollster::block_on(r.enable_gec_async(&gpu)).expect("enable_gec");
        let ns = mixed(bits, 12, 2, u64::from(bits));
        let got = pollster::block_on(r.fermat_checked_async(&gpu, &ns)).expect("checked");
        assert_eq!(got, truth(&ns), "{bits} bits");
    }
}

#[test]
fn a_cooperative_kernel_is_refused_naming_the_missing_subgroups() {
    let Some(gpu) = open() else { return };
    let cfg = KernelConfig::new(8, 64, Variant::Unrolled);
    let err = pollster::block_on(Runner::new_async(&gpu, cfg, 2029, 8))
        .err()
        .expect("must be refused");
    assert!(err.contains("subgroups"), "{err}");
}

#[test]
fn the_tuner_offers_one_lane_only_without_subgroups_and_caches_a_verified_winner() {
    let Some(gpu) = open() else { return };
    let bits = tune::class_bits(tune::limb_class(300));
    let auto = tune::candidates(&gpu, bits, SchemeChoice::Auto);
    assert_eq!(
        auto.iter().map(|c| (c.tpi, c.wg)).collect::<Vec<_>>(),
        [(1, 64), (1, 128), (1, 256)]
    );
    assert!(auto.iter().all(|c| c.scheme == LimbScheme::Limb13));
    let only = SchemeChoice::Only;
    assert_eq!(
        tune::candidates(&gpu, bits, only(LimbScheme::Limb13)),
        auto,
        "forcing 13-bit limbs changes nothing"
    );
    assert!(tune::candidates(&gpu, bits, only(LimbScheme::Limb32)).is_empty());

    let cache = MemoryCache::new();
    let tuned = |retune| {
        pollster::block_on(tune::autotune(
            &gpu,
            300,
            Some(&cache as &dyn Cache),
            retune,
            SchemeChoice::Auto,
            &Silent,
        ))
        .expect("autotune")
    };
    let first = tuned(false);
    assert!(!first.from_cache && auto.contains(&first.cfg));
    let again = tuned(false);
    assert!(again.from_cache);
    assert_eq!(again.cfg, first.cfg);
}

#[test]
fn an_adapter_with_subgroups_is_never_offered_one_lane() {
    let gpu = match common::gpu_from_env() {
        Ok(g) if g.has_subgroups => g,
        Ok(g) => return common::skip(format!("{} has no subgroups", g.describe())),
        Err(e) => return common::skip(format!("no adapter: {e}")),
    };
    for bits in [2u32, 300, 2029] {
        let cands = tune::candidates(&gpu, bits, SchemeChoice::Auto);
        assert!(!cands.is_empty() && cands.iter().all(|c| c.tpi > 1));
    }
}

#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Vec<String>>>);

impl Observer for Recorder {
    fn event(&self, event: &Event<'_>) {
        self.0.lock().unwrap().push(format!("{event:?}"));
    }
}

fn policy(backend: Backend, scheme: SchemeChoice, rec: &Recorder) -> Hybrid {
    pollster::block_on(Hybrid::open(
        Options {
            backend,
            scheme,
            selector: common::selector_without_subgroups(),
            poll_timeout: common::poll_timeout_from_env(),
            min_gpu_batch: 1,
            ..Options::default()
        },
        None,
        Box::new(rec.clone()),
    ))
}

/// The whole policy on the GPU: every bucket (from 2-bit numbers up) is tuned, self-tested and
/// answered there, before and after a device loss.
#[test]
fn the_gpu_policy_answers_every_bucket_on_the_gpu() {
    if open().is_none() {
        return;
    }
    let mut ns: Vec<BigUint> = [3u32, 5, 7, 9, 341].map(BigUint::from).to_vec();
    for bits in [20u32, 64, 200, 1019] {
        ns.extend(mixed(bits, 6, 2, u64::from(bits)));
    }
    let rec = Recorder::default();
    let mut h = policy(Backend::Gpu, SchemeChoice::Auto, &rec);
    assert!(h.gpu_active(), "{}", h.describe());
    for round in 1..=2u64 {
        let got = pollster::block_on(h.verdicts(&ns)).expect("verdicts");
        assert_eq!(got, truth(&ns), "round {round}");
        let r = h.report();
        assert_eq!(
            (r.gpu_tests, r.gpu_errors, r.device_recoveries),
            (round * ns.len() as u64, 0, round - 1),
            "{:?}",
            rec.0.lock().unwrap()
        );
        assert_eq!((r.prp_disagreements, r.composite_disagreements), (0, 0));
        h.inject_device_loss();
    }
}

#[test]
fn auto_keeps_the_cpu_and_forced_32_bit_limbs_are_refused() {
    if open().is_none() {
        return;
    }
    let rec = Recorder::default();
    let mut h = policy(Backend::Auto, SchemeChoice::Auto, &rec);
    assert!(!h.gpu_active());
    assert!(h.describe().contains("subgroup"), "{}", h.describe());
    let ns = mixed(64, 4, 2, 1);
    assert_eq!(pollster::block_on(h.verdicts(&ns)), Ok(truth(&ns)));

    let limb32 = SchemeChoice::Only(LimbScheme::Limb32);
    let mut h = policy(Backend::Gpu, limb32, &rec);
    assert!(!h.gpu_active());
    let err = pollster::block_on(h.verdicts(&ns)).expect_err("refused");
    assert!(err.to_string().contains("subgroups"), "{err}");
}
