//! Base-2 Fermat verdicts through the `Runner`, for every kernel shape: each limb scheme with its fused
//! and with its symmetric squaring, and the 13-bit symmetric squaring with packed operands. Each test opens one device and runs
//! its checks for each shape the device supports (strict: an unsupported shape fails unless
//! MEGAMATH_ALLOW_SKIP=1).
mod common;
use megamath::executor::gpu::Gpu;
use megamath::executor::gpu::runner::Runner;
use megamath::kernel::{KernelConfig, Packing, Squaring, Variant};
use megamath::primality::Verdict;
use megamath::scheme::LimbScheme;
use megamath_support::*;
use num_bigint::BigUint;
use num_traits::One;
use std::collections::BTreeMap;

/// A kernel shape under test: a limb scheme and how it squares.
#[derive(Clone, Copy, Debug)]
struct Shape {
    scheme: LimbScheme,
    squaring: Squaring,
    packing: Packing,
}

/// Every scheme with its fused squaring, then every scheme with the symmetric squaring, then the
/// 13-bit symmetric squaring with packed operands.
fn shapes() -> Vec<Shape> {
    [Squaring::Fused, Squaring::Symmetric]
        .into_iter()
        .flat_map(|squaring| {
            LimbScheme::ALL.iter().map(move |&scheme| Shape {
                scheme,
                squaring,
                packing: Packing::Limbs,
            })
        })
        .chain([Shape {
            scheme: LimbScheme::Limb13,
            squaring: Squaring::Symmetric,
            packing: Packing::Pairs,
        }])
        .collect()
}

fn shape_cfg(shape: Shape, bits: u32, tpi: u32, wg: u32, variant: Variant) -> KernelConfig {
    KernelConfig::for_bits_scheme(shape.scheme, bits, tpi, wg, variant)
        .with_squaring(shape.squaring)
        .with_packing(shape.packing)
}

fn mersenne(p: u32) -> BigUint {
    (BigUint::one() << p) - 1u32
}

/// One device per test (not per check): opening many devices in one process exhausts the Linux
/// NVIDIA driver's static TLS. `None` after a loud skip.
fn open() -> Option<Gpu> {
    match common::gpu_from_env() {
        Ok(g) => {
            eprintln!("adapter: {} ({:?})", g.info.name, g.info.backend);
            Some(g)
        }
        Err(e) => {
            common::skip(format!("fermat: no adapter: {e}"));
            None
        }
    }
}

/// Whether the device can run `shape` at `tpi` lanes (capabilities and subgroup width); a loud
/// skip (a failure unless MEGAMATH_ALLOW_SKIP=1) when it cannot.
fn supports(gpu: &Gpu, shape: Shape, tpi: u32) -> bool {
    let cfg = shape_cfg(shape, 2, tpi, 64, Variant::Unrolled);
    if !gpu.caps().satisfies(cfg.requires()) {
        common::skip(format!(
            "{cfg:?}: the adapter lacks {}",
            gpu.caps().missing(cfg.requires()).join(" and ")
        ));
        return false;
    }
    if let Err(e) = gpu.check_subgroups(tpi) {
        common::skip(format!("{cfg:?}: {e}"));
        return false;
    }
    true
}

/// Runs the Fermat ladder on `ns` (all of `bits` bits) with `shape` and compares each verdict with
/// the oracle; returns the number of probable primes among `ns`.
#[allow(clippy::too_many_arguments)]
fn verify_on(
    gpu: &Gpu,
    shape: Shape,
    bits: u32,
    tpi: u32,
    wg: u32,
    ns: &[BigUint],
    segment: Option<u32>,
    capacity: u32,
) -> usize {
    let cfg = shape_cfg(shape, bits, tpi, wg, Variant::Unrolled);
    let mut runner =
        pollster::block_on(Runner::new_async(gpu, cfg, bits, capacity)).expect("runner");
    runner.segment_override = segment;
    let got: Vec<bool> = pollster::block_on(runner.fermat_async(gpu, ns))
        .expect("fermat failed")
        .into_iter()
        .map(Verdict::passes)
        .collect();
    assert_eq!(got.len(), ns.len());
    for (i, n) in ns.iter().enumerate() {
        assert_eq!(
            got[i],
            fermat_base2(n),
            "{cfg:?} candidate {i} (n = {n}, {} bits)",
            n.bits()
        );
    }
    got.iter().filter(|&&v| v).count()
}

fn mixed(bits: u32, random: u32, prps: u32, seed: u64) -> Vec<BigUint> {
    let mut rng = XorShift64::new(seed);
    let mut ns: Vec<BigUint> = (0..random)
        .map(|_| random_odd_modulus(&mut rng, bits))
        .collect();
    ns.extend((0..prps).map(|_| random_prp(&mut rng, bits)));
    ns
}

#[test]
fn mersenne_primes_and_composites_across_sizes() {
    // 2^127-1, 2^521-1, 2^1279-1, 2^2203-1 are prime. 2^2029-1 is composite but, like every 2^p-1
    // with p prime (2029 is prime), a base-2 Fermat pseudoprime: p | 2^p - 2 = n - 1, so
    // 2^(n-1) = 1 mod n. 2^1024-1 and 2^2030-1 (composite exponents) fail the test.
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        if !supports(&gpu, shape, 8) {
            continue;
        }
        for (p, expect) in [
            (127u32, true),
            (521, true),
            (1279, true),
            (2203, true),
            (2029, true),
            (2030, false),
            (1024, false),
        ] {
            let n = mersenne(p);
            assert_eq!(fermat_base2(&n), expect);
            verify_on(&gpu, shape, p, 8, 64, &[n], None, 64);
        }
    }
}

#[test]
fn mixed_batch_at_the_2029_bit_size_class_spans_chunks() {
    // 70 random + 3 probable primes, capacity 64 forces two chunks; segment 97 forces several dispatches.
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        if supports(&gpu, shape, 8) {
            verify_on(
                &gpu,
                shape,
                2029,
                8,
                64,
                &mixed(2029, 70, 3, 21),
                Some(97),
                64,
            );
        }
    }
}

#[test]
fn every_cooperative_width_agrees_with_the_oracle() {
    let ns = mixed(1019, 20, 2, 5);
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        for tpi in [4u32, 8, 16, 32] {
            if supports(&gpu, shape, tpi) {
                verify_on(&gpu, shape, 1019, tpi, 64, &ns, Some(200), 64);
            }
        }
    }
}

#[test]
fn other_bit_lengths_and_workgroup_sizes() {
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        if !supports(&gpu, shape, 8) {
            continue;
        }
        for (bits, wg) in [
            (64u32, 64u32),
            (127, 64),
            (1500, 128),
            (2029, 256),
            (3000, 64),
        ] {
            verify_on(
                &gpu,
                shape,
                bits,
                8,
                wg,
                &mixed(bits, 12, 1, u64::from(bits)),
                None,
                32,
            );
        }
    }
}

#[test]
fn rejects_candidates_of_the_wrong_length_or_even() {
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        if !supports(&gpu, shape, 8) {
            continue;
        }
        let cfg = shape_cfg(shape, 2029, 8, 64, Variant::Unrolled);
        let mut runner = pollster::block_on(Runner::new_async(&gpu, cfg, 2029, 16)).unwrap();
        assert!(pollster::block_on(runner.fermat_async(&gpu, &[mersenne(521)])).is_err());
        let even = BigUint::one() << 2028u32;
        assert!(pollster::block_on(runner.fermat_async(&gpu, &[even])).is_err());
    }
}

#[test]
fn runner_is_reusable_across_calls() {
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        if !supports(&gpu, shape, 8) {
            continue;
        }
        let cfg = shape_cfg(shape, 1019, 8, 64, Variant::Unrolled);
        let mut runner = pollster::block_on(Runner::new_async(&gpu, cfg, 1019, 64)).unwrap();
        for seed in [1u64, 2, 3] {
            let ns = mixed(1019, 10, 1, seed);
            let got: Vec<bool> = pollster::block_on(runner.fermat_async(&gpu, &ns))
                .unwrap()
                .into_iter()
                .map(Verdict::passes)
                .collect();
            for (n, g) in ns.iter().zip(got) {
                assert_eq!(g, fermat_base2(n), "{cfg:?} seed {seed}");
            }
        }
    }
}

// ---- small bit lengths: the GPU is used down to 2-bit numbers (n = 3) ----

/// Runs `groups` (exact bit length -> candidates) through a `Runner` per length with `shape` and
/// `tpi` (workgroup 64) and returns how many probable primes the GPU found.
fn verify_groups(gpu: &Gpu, shape: Shape, tpi: u32, groups: &BTreeMap<u32, Vec<BigUint>>) -> usize {
    groups
        .iter()
        .map(|(&bits, ns)| verify_on(gpu, shape, bits, tpi, 64, ns, None, 256))
        .sum()
}

#[test]
fn every_odd_number_from_3_to_4095_matches_the_oracle() {
    // Bits 2..=12 exhaustively: 3 alone is the 2-bit group, then 5 and 7 (3 bits), 9..15 (4 bits), ...
    let mut groups: BTreeMap<u32, Vec<BigUint>> = BTreeMap::new();
    for v in (3u32..4096).step_by(2) {
        let n = BigUint::from(v);
        groups.entry(n.bits() as u32).or_default().push(n);
    }
    assert_eq!(
        groups.keys().copied().collect::<Vec<_>>(),
        (2..=12).collect::<Vec<_>>()
    );
    assert_eq!(
        groups[&2],
        [BigUint::from(3u32)],
        "the 2-bit group is the single number 3"
    );
    assert_eq!(groups.values().map(Vec::len).sum::<usize>(), 2047);
    let oracle_prps = groups
        .values()
        .flatten()
        .filter(|n| fermat_base2(n))
        .count();
    assert!(
        oracle_prps >= 563,
        "the 563 odd primes below 4096 all pass base 2: {oracle_prps}"
    );
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        for tpi in [8u32, 4] {
            if supports(&gpu, shape, tpi) {
                assert_eq!(
                    verify_groups(&gpu, shape, tpi, &groups),
                    oracle_prps,
                    "{shape:?} tpi {tpi}: GPU probable-prime count"
                );
            }
        }
    }
}

#[test]
fn the_smallest_candidate_n_equals_3_is_a_probable_prime_on_the_gpu() {
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        for tpi in [8u32, 4, 16, 32] {
            if !supports(&gpu, shape, tpi) {
                continue;
            }
            let cfg = shape_cfg(shape, 2, tpi, 64, Variant::Unrolled);
            let mut runner =
                pollster::block_on(Runner::new_async(&gpu, cfg, 2, 16)).expect("a 2-bit runner");
            assert_eq!(
                pollster::block_on(runner.fermat_async(&gpu, &[BigUint::from(3u32)])).unwrap(),
                [Verdict::ProbablePrime],
                "{shape:?} tpi {tpi}"
            );
            // Several copies, and a sub-wave count, still give one verdict each.
            assert_eq!(
                pollster::block_on(runner.fermat_async(&gpu, &vec![BigUint::from(3u32); 5]))
                    .unwrap(),
                [Verdict::ProbablePrime; 5],
                "{shape:?} tpi {tpi}"
            );
        }
    }
}

/// For each length `k`: 2^k-1, 2^(k-1)+1 (exactly k bits), 2^k+1 (k+1 bits), random odd moduli and
/// probable primes, grouped by exact bit length.
fn boundary_groups(ks: &[u32], seed: u64) -> BTreeMap<u32, Vec<BigUint>> {
    let mut rng = XorShift64::new(seed);
    let mut groups: BTreeMap<u32, Vec<BigUint>> = BTreeMap::new();
    let mut add = |n: BigUint| groups.entry(n.bits() as u32).or_default().push(n);
    for &k in ks {
        add(mersenne(k));
        add((BigUint::one() << (k - 1)) + 1u32);
        add((BigUint::one() << k) + 1u32);
        for _ in 0..8 {
            add(random_odd_modulus(&mut rng, k));
        }
        for _ in 0..3 {
            add(random_prp(&mut rng, k));
        }
    }
    groups
}

#[test]
fn edge_lengths_around_the_word_and_limb_boundaries() {
    // 2^k-1 and 2^(k-1)+1 have exactly k bits; 2^k+1 has k+1 bits. Lengths straddle 13-bit limbs
    // (26, 39, 52, 65), 32-bit limbs and exponent words (31, 32, 33, 62..65) and the 64-bit CPU limb.
    // 3 and 62 are the 32-bit additions, kept last so the seeded draws of the earlier lengths are unchanged.
    let ks = [20u32, 26, 31, 32, 33, 39, 47, 48, 49, 52, 63, 64, 65, 3, 62];
    let mut groups = boundary_groups(&ks, 0xB175);
    let mut add = |n: BigUint| groups.entry(n.bits() as u32).or_default().push(n);
    // Known primes at the boundary lengths: 2^31-1, 2^61-1, 2^64-59, and the Fermat prime 65537.
    add(mersenne(31));
    add(mersenne(61));
    add((BigUint::one() << 64u32) - 59u32);
    add(BigUint::from(65_537u32));
    let oracle_prps = groups
        .values()
        .flatten()
        .filter(|n| fermat_base2(n))
        .count();
    assert!(
        oracle_prps >= 3 * ks.len(),
        "every length has probable primes: {oracle_prps}"
    );
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        for tpi in [8u32, 4] {
            if supports(&gpu, shape, tpi) {
                assert_eq!(
                    verify_groups(&gpu, shape, tpi, &groups),
                    oracle_prps,
                    "{shape:?} tpi {tpi}: GPU probable-prime count"
                );
            }
        }
    }
}

#[test]
fn lengths_at_the_32_bit_limb_class_boundaries() {
    // limbs_for_bits(bits) = ceil((bits + 4) / 32) steps up at 32k - 3, so 32k - 4 is the longest
    // number of a class and 32k - 3 the shortest of the next: R is barely above 16n at the first.
    let ks: Vec<u32> = [2u32, 3, 8, 64]
        .iter()
        .flat_map(|k| [32 * k - 4, 32 * k - 3])
        .collect();
    assert_eq!(ks, [60, 61, 92, 93, 252, 253, 2044, 2045]);
    let groups = boundary_groups(&ks, 0x32B1);
    let oracle_prps = groups
        .values()
        .flatten()
        .filter(|n| fermat_base2(n))
        .count();
    assert!(
        oracle_prps >= 3 * ks.len(),
        "every length has probable primes: {oracle_prps}"
    );
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        for tpi in [8u32, 4] {
            if supports(&gpu, shape, tpi) {
                assert_eq!(
                    verify_groups(&gpu, shape, tpi, &groups),
                    oracle_prps,
                    "{shape:?} tpi {tpi}: GPU probable-prime count"
                );
            }
        }
    }
}

#[test]
fn runner_rejects_fewer_than_two_bits() {
    let Some(gpu) = open() else { return };
    for shape in shapes() {
        if !supports(&gpu, shape, 8) {
            continue;
        }
        let cfg = shape_cfg(shape, 2, 8, 64, Variant::Unrolled);
        for bits in [0u32, 1] {
            let err = pollster::block_on(Runner::new_async(&gpu, cfg, bits, 16))
                .err()
                .unwrap_or_else(|| panic!("{bits} bits must be rejected"));
            assert!(
                err.contains("2-bit minimum") && err.contains(&format!("{bits} bits")),
                "unclear error: {err}"
            );
        }
        assert!(
            pollster::block_on(Runner::new_async(&gpu, cfg, 2, 16)).is_ok(),
            "2 bits is the smallest supported length"
        );
    }
}

/// The host half of a chunk needs no device and gives the same verdicts as the one-call path, plain
/// and checked, and a prepared chunk can be run on a runner that did not prepare it.
#[test]
fn a_chunk_prepared_without_a_device_runs_to_the_same_verdicts() {
    let cfg = KernelConfig::new(8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(cfg) else {
        return;
    };
    let bits = 255u32;
    let mut rng = XorShift64::new(0x9E9A_0001);
    let mut ns: Vec<BigUint> = (0..9).map(|_| random_odd_modulus(&mut rng, bits)).collect();
    ns.extend((0..3).map(|_| random_prp(&mut rng, bits)));
    let cfg = KernelConfig::for_bits_scheme(LimbScheme::Limb13, bits, 8, 64, Variant::Unrolled);
    let mut runner = pollster::block_on(Runner::new_async(&gpu, cfg, bits, 16)).expect("runner");
    pollster::block_on(runner.enable_gec_async(&gpu)).expect("gec");
    let want: Vec<Verdict> = ns
        .iter()
        .map(|n| Verdict::from_prp(fermat_base2(n)))
        .collect();

    // `prepare` takes no `Gpu`: it can run on another thread while the device is busy elsewhere.
    let prepared = std::thread::scope(|s| {
        s.spawn(|| runner.prepare(&ns).expect("prepare"))
            .join()
            .unwrap()
    });
    assert_eq!(prepared.len(), ns.len());
    assert!(!prepared.is_empty());
    let plain = pollster::block_on(runner.fermat_prepared_async(&gpu, &prepared)).expect("plain");
    assert_eq!(plain, want);
    let checked =
        pollster::block_on(runner.fermat_checked_prepared_async(&gpu, &prepared)).expect("checked");
    assert_eq!(checked, want, "a clean checked run gives the same verdicts");
    // The same prepared chunk can run again, and the one-call paths agree with it.
    assert_eq!(
        pollster::block_on(runner.fermat_prepared_async(&gpu, &prepared)).unwrap(),
        pollster::block_on(runner.fermat_async(&gpu, &ns)).unwrap()
    );

    // Refusals happen at the host step, before any device work.
    let err = runner.prepare(&[BigUint::from(10u32)]).err().expect("even");
    assert!(err.contains("must be odd with exactly"), "{err}");
    let too_many: Vec<BigUint> = (0..17)
        .map(|_| random_odd_modulus(&mut rng, bits))
        .collect();
    let err = runner.prepare(&too_many).err().expect("over capacity");
    assert!(err.contains("exceed the runner's capacity of 16"), "{err}");
    let empty = runner.prepare(&[]).expect("an empty chunk");
    assert!(empty.is_empty());
    assert_eq!(
        pollster::block_on(runner.fermat_prepared_async(&gpu, &empty)).unwrap(),
        []
    );
}

/// The largest capacity a caller can ask for is clamped to 128 MiB a buffer, whatever the device's own
/// limits (gigabytes on many adapters), and the runner still answers.
#[test]
fn a_huge_capacity_is_clamped_to_a_fixed_buffer_size() {
    let Some(gpu) = open() else { return };
    let shape = shapes()[0];
    if !supports(&gpu, shape, 8) {
        return;
    }
    let bits = 2029;
    let cfg = shape_cfg(shape, bits, 8, 64, Variant::Unrolled);
    let mut runner =
        pollster::block_on(Runner::new_async(&gpu, cfg, bits, u32::MAX)).expect("runner");
    let bytes = u64::from(runner.capacity()) * u64::from(cfg.limbs) * 4;
    assert!(bytes <= 128 << 20, "{bytes} bytes a buffer");
    assert!(runner.capacity() > 16_384, "{}", runner.capacity());
    let ns = mixed(bits, 6, 1, 61);
    let want: Vec<bool> = ns.iter().map(fermat_base2).collect();
    let got: Vec<bool> = pollster::block_on(runner.fermat_async(&gpu, &ns))
        .expect("fermat")
        .into_iter()
        .map(Verdict::passes)
        .collect();
    assert_eq!(got, want);
}

/// A runner's first call ramps up from one iteration a dispatch (the watchdog protection); later calls
/// start at the length it learned, shortened for a dispatch larger than the one it learned from. A new
/// runner starts over.
#[test]
fn the_dispatch_ramp_runs_once_per_runner() {
    let cfg = KernelConfig::new(8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(cfg) else {
        return;
    };
    let bits = 300u32;
    let cfg = KernelConfig::for_bits_scheme(LimbScheme::Limb13, bits, 8, 64, Variant::Unrolled);
    let per_group = cfg.instances_per_workgroup();
    let ns = mixed(bits, 3 * per_group - 3, 3, 0x9ACE_0001);
    let want: Vec<Verdict> = ns
        .iter()
        .map(|n| Verdict::from_prp(fermat_base2(n)))
        .collect();
    let few = &ns[..per_group as usize];
    let new_runner = || {
        let mut r = pollster::block_on(Runner::new_async(&gpu, cfg, bits, 3 * per_group)).unwrap();
        // No dispatch reaches the target, so the length doubles every time.
        r.target_secs = 1e9;
        r
    };
    let mut runner = new_runner();
    let mut dispatches = |ns: &[BigUint], want: &[Verdict]| {
        let before = runner.stats.dispatches;
        let got = pollster::block_on(runner.fermat_async(&gpu, ns)).expect("fermat");
        assert_eq!(got, want);
        runner.stats.dispatches - before
    };
    // 299 iterations: 1 + 2 + ... + 128 = 255 in eight dispatches, then the remaining 44.
    assert_eq!(dispatches(few, &want[..few.len()]), 9, "the first call");
    // Learned: 512 iterations for one workgroup, so 170 for three.
    assert_eq!(dispatches(&ns, &want), 2, "three times the workgroups");
    assert_eq!(dispatches(&ns, &want), 1);
    assert_eq!(dispatches(few, &want[..few.len()]), 1);
    let mut fresh = new_runner();
    pollster::block_on(fresh.fermat_async(&gpu, few)).expect("fermat");
    assert_eq!(
        fresh.stats.dispatches, 9,
        "a new runner has learned nothing"
    );
}

/// `fermat_with_async` shows its caller every chunk once, in order, with the verdicts it returns, in a run
/// of one chunk and of several, and refuses a checked run without the Gerbicz state.
#[test]
fn a_caller_sees_every_chunk_once_in_order() {
    let cfg = KernelConfig::new(8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(cfg) else {
        return;
    };
    let bits = 200u32;
    let cfg = KernelConfig::for_bits_scheme(LimbScheme::Limb13, bits, 8, 64, Variant::Unrolled);
    let ns = mixed(bits, 57, 5, 0xC4A1_0001);
    let mut runner = pollster::block_on(Runner::new_async(&gpu, cfg, bits, 16)).unwrap();
    let refused = pollster::block_on(runner.fermat_with_async(&gpu, &ns, true, &mut |_, _| {
        panic!("no chunk ran");
    }));
    assert!(refused.unwrap_err().contains("enable_gec"));
    pollster::block_on(runner.enable_gec_async(&gpu)).unwrap();
    for (count, chunks) in [(9usize, 1), (ns.len(), 4)] {
        for checked in [false, true] {
            let (mut seen, mut answers, mut calls) = (Vec::new(), Vec::new(), 0);
            let got = pollster::block_on(runner.fermat_with_async(
                &gpu,
                &ns[..count],
                checked,
                &mut |ns, verdicts| {
                    calls += 1;
                    seen.extend_from_slice(ns);
                    answers.extend_from_slice(verdicts);
                },
            ))
            .expect("fermat");
            assert_eq!(calls, chunks, "{count} candidates, checked {checked}");
            assert_eq!(seen, ns[..count], "{count} candidates, checked {checked}");
            assert_eq!(answers, got, "{count} candidates, checked {checked}");
        }
    }
}

/// Host work overlaps the GPU in a call of several chunks: the verdicts keep their order at every number
/// of host threads, plain and checked, and a bad candidate in a later chunk is still named by its index.
#[test]
fn overlapped_chunks_keep_their_order_and_report_a_bad_candidate_by_its_index() {
    let cfg = KernelConfig::new(8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(cfg) else {
        return;
    };
    let bits = 255u32;
    let mut ns = mixed(bits, 70, 9, 0x9ACE_0002);
    // Spread the probable primes over the chunks.
    for i in 0..9 {
        ns.swap(70 + i, i * 8);
    }
    let want: Vec<Verdict> = ns
        .iter()
        .map(|n| Verdict::from_prp(fermat_base2(n)))
        .collect();
    let cfg = KernelConfig::for_bits_scheme(LimbScheme::Limb13, bits, 8, 64, Variant::Unrolled);
    let mut runner = pollster::block_on(Runner::new_async(&gpu, cfg, bits, 16)).expect("runner");
    pollster::block_on(runner.enable_gec_async(&gpu)).expect("gec");
    for threads in [0, 1, 3] {
        runner.set_threads(threads);
        let plain = pollster::block_on(runner.fermat_async(&gpu, &ns)).expect("plain");
        assert_eq!(plain, want, "{threads} threads");
        let checked = pollster::block_on(runner.fermat_checked_async(&gpu, &ns)).expect("checked");
        assert_eq!(checked, want, "{threads} threads, checked");
    }
    assert_eq!(runner.stats.tests, 6 * ns.len() as u64);
    let mut bad = ns.clone();
    bad[60] += 1u32;
    let err = pollster::block_on(runner.fermat_async(&gpu, &bad)).expect_err("an even candidate");
    assert!(err.contains("candidate 60 must be odd"), "{err}");
    let again = pollster::block_on(runner.fermat_async(&gpu, &ns)).expect("the runner still works");
    assert_eq!(again, want);
}
