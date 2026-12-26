//! The carry-overflow ("wrap") branch of the 32-bit-limb kernels (`kernel/limb32.rs`, `step`, and
//! `kernel/limb32sq.rs`, `phase2`): inputs that take it, checked on the GPU against the oracle.
//!
//! Every step adds a lane's deferred carry `pend` to `q = n' m + lo(a) + c2`, where `n'` is the next
//! lane's limb 0 of the modulus and `m` the step's Montgomery factor. The sum passes 2^64 only when `n'`
//! and `m` are both within a few units of 2^32 - 1, which random inputs practically never give, so the
//! inputs here are built backwards from it:
//!
//! - The factors `m` of a product `x b` are the limbs of `M = -x b n^-1 mod R`. They are all
//!   2^32 - 1 in the low `k` limbs exactly when `x b = n mod 2^(32 k)`. For a multiply that gives
//!   `b = n x^-1`, for a squaring `x = sqrt(n)`, which exists when `n = 1 mod 8`.
//! - The limbs `n'` are free to choose, so they are 2^32 - 1.
//!
//! [`model`] replays the kernels' arithmetic on the host. It shows that these inputs wrap, in which
//! lanes, and that the result is wrong when the `wrap` term is left out, so a kernel that loses the term
//! must fail here. The host tests need no GPU; the GPU tests are strict like the others and need
//! `SHADER_INT64`.
mod common;
use megamath::executor::gpu::runner::Runner;
use megamath::executor::gpu::{Batch, Gpu, run_async, run_mul_async};
use megamath::kernel::{KernelConfig, Squaring, Variant};
use megamath::primality::Verdict;
use megamath::scheme::{Caps, LimbScheme};
use megamath_support::*;
use num_bigint::BigUint;
use num_traits::One;

const SCHEME: LimbScheme = LimbScheme::Limb32;
const TPIS: [u32; 4] = [4, 8, 16, 32];
const SIZES: [u32; 2] = [508, 2029];
const COUNT: usize = 24;
const FERMAT_BITS: u32 = 508;

/// `(n, x, b)`: one instance of `x b R^-1 mod n`; a squaring has `x == b`.
type Instance = (BigUint, BigUint, BigUint);

fn config(squaring: Squaring, bits: u32, tpi: u32) -> KernelConfig {
    KernelConfig::for_bits_scheme(SCHEME, bits, tpi, 64, Variant::Unrolled).with_squaring(squaring)
}

/// What [`model`] computed.
struct Outcome {
    /// The kernel's result, in `[0, 2n)` when the arithmetic is right.
    value: BigUint,
    /// Per lane, how many steps wrapped.
    wraps: Vec<u32>,
}

/// One Montgomery product as the kernel of `cfg` computes it, lane by lane: the fused loop of
/// `limb32.rs`, or for [`Squaring::Symmetric`] (`x == b` only) phase 2 of `limb32sq.rs`, which is the
/// same step without the `x b` products, started from the low half of `x^2` and fed its high half.
/// `keep_wrap: false` leaves out the `wrap` term.
///
/// Sums that the kernels claim cannot overflow are checked here, among them the symmetric kernel's
/// `qt + injt`: only the last lane takes a word of `x^2`, and its next-lane limbs of `n` and of the window
/// are 0, so `qt` is just the carry `c2` and the first of that kernel's two wrap terms is always 0.
fn model(cfg: &KernelConfig, (n, x, b): &Instance, keep_wrap: bool) -> Outcome {
    let limbs = cfg.limbs as usize;
    let lpl = cfg.limbs_per_lane() as usize;
    let lo = |v: u64| v & 0xffff_ffff;
    let at = |v: &[u32], i: usize| v.get(i).map_or(0, |&w| u64::from(w));
    let add = |p: u64, q: u64| p.checked_add(q).expect("a sum the kernel takes as exact");
    let ninv = SCHEME.neg_inv(n);
    let n = SCHEME.pack(n, limbs);
    let (x, b, mut t, high) = match cfg.squaring {
        Squaring::Fused => (
            SCHEME.pack(x, limbs),
            SCHEME.pack(b, limbs),
            vec![0; limbs],
            vec![0; limbs],
        ),
        Squaring::Symmetric => {
            assert_eq!(x, b, "the symmetric kernel only squares");
            let mut square = SCHEME.pack(&(x * x), 2 * limbs);
            let high = square.split_off(limbs);
            (vec![0; limbs], vec![0; limbs], square, high)
        }
    };
    let mut pend = vec![0u64; cfg.tpi as usize];
    let mut wraps = vec![0u32; cfg.tpi as usize];
    for (&b, &high) in b.iter().zip(&high) {
        let bb = u64::from(b);
        let a0 = add(at(&x, 0) * bb, at(&t, 0));
        let m = u64::from((a0 as u32).wrapping_mul(ninv));
        let b0 = add(at(&n, 0) * m, lo(a0));
        assert_eq!(lo(b0), 0, "the Montgomery factor clears limb 0");
        let old = t.clone();
        for (lane, pend) in pend.iter_mut().enumerate() {
            let (mut c1, mut c2) = if lane == 0 {
                (a0 >> 32, b0 >> 32)
            } else {
                (0, 0)
            };
            let top = (lane + 1) * lpl - 1;
            for (i, t) in t.iter_mut().enumerate().take(top).skip(lane * lpl) {
                let a = add(add(at(&x, i + 1) * bb, at(&old, i + 1)), c1);
                let q = add(add(at(&n, i + 1) * m, lo(a)), c2);
                *t = q as u32;
                (c1, c2) = (a >> 32, q >> 32);
            }
            let a = add(add(at(&x, top + 1) * bb, at(&old, top + 1)), c1);
            let q = add(add(at(&n, top + 1) * m, lo(a)), c2);
            let injected = add(q, if top + 1 == limbs { u64::from(high) } else { 0 });
            let (sum, wrapped) = injected.overflowing_add(*pend);
            t[top] = sum as u32;
            wraps[lane] += u32::from(wrapped);
            *pend = (sum >> 32) + (a >> 32) + (u64::from(wrapped && keep_wrap) << 32);
            assert!(*pend < (1 << 33) + 4, "the bound documented on `step`");
        }
    }
    let mut value = SCHEME.unpack(&t);
    for (lane, &p) in pend.iter().enumerate() {
        value += BigUint::from(p) << (32 * lpl * (lane + 1));
    }
    Outcome { value, wraps }
}

/// The lanes whose top element reads a limb of `n` that [`modulus`] sets: the next lane's limb 0, below
/// the top limb of a `bits`-bit modulus.
fn steered_lanes(cfg: &KernelConfig, bits: u32) -> usize {
    (free_limbs(bits) - 1) / cfg.limbs_per_lane() as usize
}

/// The limbs below the top limb of a `bits`-bit number.
fn free_limbs(bits: u32) -> usize {
    ((bits - 1) / 32) as usize
}

/// A random odd modulus of exactly `bits` bits with limb 0 of every lane but the first at 2^32 - 1. The
/// top byte of its limb 0 is set too: with one limb per lane that limb alone makes the carry `c2` of lane
/// 0's top element, about `n_0` when `m` is 2^32 - 1, and a small one would seldom complete a wrap.
fn modulus(rng: &mut XorShift64, cfg: &KernelConfig, bits: u32) -> BigUint {
    let mut n = SCHEME.pack(&random_odd_modulus(rng, bits), cfg.limbs as usize);
    n[0] |= 0xff00_0000;
    for lane in 1..=steered_lanes(cfg, bits) {
        n[lane * cfg.limbs_per_lane() as usize] = u32::MAX;
    }
    SCHEME.unpack(&n)
}

/// A square root of `n` modulo `2^bits`, for `n = 1 mod 8`. If `x^2 = n mod 2^i` with `i >= 3`, adding
/// `2^(i-1)` to `x` flips bit `i` of `x^2` and nothing below it.
fn sqrt_mod_pow2(n: &BigUint, bits: u32) -> BigUint {
    assert_eq!(n % 8u32, BigUint::one());
    let (mut x, mut square) = (BigUint::one(), BigUint::one());
    for i in 3..u64::from(bits) {
        if square.bit(i) != n.bit(i) {
            square += (&x << i) + (BigUint::one() << (2 * i - 2));
            x.set_bit(i - 1, true);
        }
    }
    x
}

/// Squarings whose Montgomery factors are 2^32 - 1 in every step but the last few: `x^2 = n` modulo
/// `2^(32 k)`, `k` the limbs below the top one.
fn squarings(cfg: &KernelConfig, bits: u32) -> Vec<Instance> {
    let mut rng = XorShift64::new(0x3a9d ^ u64::from(bits) ^ (u64::from(cfg.tpi) << 24));
    (0..COUNT)
        .map(|_| {
            let mut n = modulus(&mut rng, cfg, bits);
            n.set_bit(1, false);
            n.set_bit(2, false);
            let x = sqrt_mod_pow2(&n, 32 * free_limbs(bits) as u32);
            (n, x.clone(), x)
        })
        .collect()
}

/// Multiplications with the same factors: `b = n x^-1` modulo `2^(32 k)`, for a random odd `x` below
/// `4n`. The first modulus is `2^bits - 1`.
fn multiplications(cfg: &KernelConfig, bits: u32) -> Vec<Instance> {
    let mut rng = XorShift64::new(0x51c7 ^ u64::from(bits) ^ (u64::from(cfg.tpi) << 24));
    let low = 32 * free_limbs(bits) as u32;
    (0..COUNT)
        .map(|i| {
            let n = if i == 0 {
                (BigUint::one() << bits) - 1u32
            } else {
                modulus(&mut rng, cfg, bits)
            };
            let x = random_below(&mut rng, &(&n * 4u32)) | BigUint::one();
            let b = (&n * inv_mod_pow2(&x, low)) % (BigUint::one() << low);
            (n, x, b)
        })
        .collect()
}

/// The base-2 Fermat ladder of the kernel of `cfg` on [`model`]: whether `n` passes, and the wraps of the
/// first squaring.
fn ladder(cfg: &KernelConfig, n: &BigUint, keep_wrap: bool) -> (bool, u32) {
    let r = BigUint::one() << cfg.r_bits();
    let exponent = n - 1u32;
    let mut x = (&r * 2u32) % n;
    let mut first = None;
    for i in (0..n.bits() - 1).rev() {
        let out = model(cfg, &(n.clone(), x.clone(), x), keep_wrap);
        first.get_or_insert(out.wraps.iter().sum());
        x = out.value;
        if exponent.bit(i) {
            x *= 2u32;
        }
        if !keep_wrap {
            x %= n;
        }
    }
    (x % n == r % n, first.expect("n has at least two bits"))
}

/// Probable primes whose Fermat ladder wraps in its first squaring with both squaring structures.
///
/// The ladder starts at `x = 2R mod n = 2R - q n`, `q = floor(2R / n)`, so `x^2 = q^2 n^2` modulo a
/// low power of two and the first factors are 2^32 - 1 where `n = q^-2`. `q` depends on the top of `n`
/// alone as long as only the low limbs move, so lane 0's limbs of `n` are set to `q^-2` for an odd `q`.
/// That steers one step a limb of lane 0, and the first step has no deferred carry to add, so it needs
/// two limbs per lane.
fn fermat_primes(tpi: u32, count: usize) -> Vec<BigUint> {
    let cfg = config(Squaring::Fused, FERMAT_BITS, tpi);
    assert!(cfg.limbs_per_lane() >= 2);
    let low = 32 * cfg.limbs_per_lane();
    let mut rng = XorShift64::new(0x7e11 ^ u64::from(tpi));
    let mut found = Vec::new();
    while found.len() < count {
        let n = modulus(&mut rng, &cfg, FERMAT_BITS);
        let q = (BigUint::one() << (cfg.r_bits() + 1)) / &n;
        if !q.bit(0) {
            continue;
        }
        let n = ((&n >> low) << low) + inv_mod_pow2(&(&q * &q), low);
        let x = (BigUint::one() << (cfg.r_bits() + 1)) % &n;
        let first = (n, x.clone(), x);
        let wraps = [Squaring::Fused, Squaring::Symmetric].iter().all(|&s| {
            let out = model(&cfg.with_squaring(s), &first, true);
            out.wraps.iter().any(|&w| w > 0)
        });
        if wraps && fermat_base2(&first.0) {
            found.push(first.0);
        }
    }
    found
}

/// Checks a result against the oracle: below `2n`, and the right residue.
fn check_value(what: &str, cfg: &KernelConfig, (n, x, b): &Instance, got: &BigUint) {
    assert!(*got < n * 2u32, "{what}: value not below 2n (n = {n})");
    assert_eq!(
        got % n,
        mont_mul_bits(n, x, b, cfg.r_bits()),
        "{what}: wrong value (n = {n})"
    );
}

/// The model agrees with the oracle on `instances`, each of them wraps, and each result is wrong without
/// the `wrap` term. Between them they wrap in the first `lanes` lanes and in no other.
fn check_model(cfg: &KernelConfig, instances: &[Instance], lanes: usize) {
    let mut wrapped = vec![false; cfg.tpi as usize];
    for (i, instance) in instances.iter().enumerate() {
        let what = format!("{cfg:?} instance {i}");
        let out = model(cfg, instance, true);
        check_value(&what, cfg, instance, &out.value);
        assert!(out.wraps.iter().any(|&w| w > 0), "{what}: never wraps");
        for (seen, &w) in wrapped.iter_mut().zip(&out.wraps) {
            *seen |= w > 0;
        }
        let (n, x, b) = instance;
        assert_ne!(
            model(cfg, instance, false).value % n,
            mont_mul_bits(n, x, b, cfg.r_bits()),
            "{what}: right without the wrap term"
        );
    }
    let expected: Vec<bool> = (0..wrapped.len()).map(|lane| lane < lanes).collect();
    assert_eq!(wrapped, expected, "{cfg:?}: lanes that wrapped");
}

#[test]
fn the_model_matches_the_oracle_on_random_values() {
    let mut rng = XorShift64::new(0xd1ce);
    for bits in SIZES {
        for tpi in TPIS {
            for squaring in [Squaring::Fused, Squaring::Symmetric] {
                let cfg = config(squaring, bits, tpi);
                for i in 0..COUNT {
                    let n = random_odd_modulus(&mut rng, bits);
                    let x = random_below(&mut rng, &(&n * 4u32));
                    let b = match squaring {
                        Squaring::Fused => random_below(&mut rng, &(&n * 4u32)),
                        Squaring::Symmetric => x.clone(),
                    };
                    let instance = (n, x, b);
                    let out = model(&cfg, &instance, true);
                    check_value(
                        &format!("{cfg:?} instance {i}"),
                        &cfg,
                        &instance,
                        &out.value,
                    );
                }
            }
        }
    }
}

/// Every lane that reads a steered limb of `n` wraps, with one exception. With one limb per lane only
/// lane 0's chain has a carry, so in the symmetric kernel the other lanes add just `n' m`, a window limb
/// and `pend`. `pend` is below 2^32 until a first wrap, and then the sum is at most
/// `(2^32 - 1)^2 + 2 (2^32 - 1) = 2^64 - 1`, so that first wrap never comes.
#[test]
fn the_steered_inputs_need_the_wrap_term() {
    for bits in SIZES {
        for tpi in TPIS {
            let cfg = config(Squaring::Fused, bits, tpi);
            let lanes = steered_lanes(&cfg, bits);
            check_model(&cfg, &multiplications(&cfg, bits), lanes);
            check_model(&cfg, &squarings(&cfg, bits), lanes);
            let symmetric_lanes = if cfg.limbs_per_lane() == 1 { 1 } else { lanes };
            let cfg = config(Squaring::Symmetric, bits, tpi);
            check_model(&cfg, &squarings(&cfg, bits), symmetric_lanes);
        }
    }
}

#[test]
fn a_prime_fails_the_modelled_ladder_without_the_wrap_term() {
    for tpi in [4, 8] {
        for n in fermat_primes(tpi, 2) {
            for squaring in [Squaring::Fused, Squaring::Symmetric] {
                let cfg = config(squaring, FERMAT_BITS, tpi);
                let (passes, wraps) = ladder(&cfg, &n, true);
                assert!(passes && wraps > 0, "{cfg:?}, n = {n}: {wraps} wraps");
                assert!(!ladder(&cfg, &n, false).0, "{cfg:?}, n = {n}");
            }
        }
    }
}

/// The selected adapter if it can run 32-bit kernels, else a skip.
fn open(what: &str) -> Option<Gpu> {
    let need = Caps {
        subgroups: true,
        int64: true,
    };
    common::open_gpu_caps(what, need)
}

/// Whether the adapter's subgroups take `cfg`'s lanes; a skip if not.
fn fits(gpu: &Gpu, cfg: &KernelConfig) -> bool {
    gpu.check_subgroups(cfg.tpi)
        .map_err(|e| common::skip(format!("{cfg:?}: {e}")))
        .is_ok()
}

/// Checks the kernel's output limbs for `instances` and reports every wrong instance at once.
fn check_gpu(cfg: &KernelConfig, instances: &[Instance], out: &[u32]) {
    let limbs = cfg.limbs as usize;
    assert_eq!(out.len(), instances.len() * limbs);
    let wrong: Vec<usize> = instances
        .iter()
        .zip(out.chunks_exact(limbs))
        .enumerate()
        .filter(|(_, ((n, x, b), got))| {
            let got = SCHEME.unpack(got);
            got >= n * 2u32 || got % n != mont_mul_bits(n, x, b, cfg.r_bits())
        })
        .map(|(i, _)| i)
        .collect();
    assert!(
        wrong.is_empty(),
        "{cfg:?}: {} of {} instances wrong: {wrong:?}",
        wrong.len(),
        instances.len()
    );
}

fn check_gpu_squarings(squaring: Squaring) {
    let Some(gpu) = open("limb32 wrap, squaring") else {
        return;
    };
    for bits in SIZES {
        for tpi in TPIS {
            let cfg = config(squaring, bits, tpi);
            if !fits(&gpu, &cfg) {
                continue;
            }
            let instances = squarings(&cfg, bits);
            let values: Vec<_> = instances
                .iter()
                .map(|(n, x, _)| (n.clone(), x.clone()))
                .collect();
            let batch = Batch::from_values_cfg(&values, &cfg);
            let run = pollster::block_on(run_async(&gpu, cfg, &batch, 1, 1))
                .unwrap_or_else(|e| panic!("{cfg:?}: run failed: {e}"));
            check_gpu(&cfg, &instances, &run.x);
        }
    }
}

#[test]
fn the_fused_squaring_counts_a_wrapped_carry() {
    check_gpu_squarings(Squaring::Fused);
}

#[test]
fn the_symmetric_squaring_counts_a_wrapped_carry() {
    check_gpu_squarings(Squaring::Symmetric);
}

#[test]
fn the_multiply_counts_a_wrapped_carry() {
    let Some(gpu) = open("limb32 wrap, multiply") else {
        return;
    };
    for bits in SIZES {
        for tpi in TPIS {
            let cfg = config(Squaring::Fused, bits, tpi);
            if !fits(&gpu, &cfg) {
                continue;
            }
            let instances = multiplications(&cfg, bits);
            let out = pollster::block_on(run_mul_async(&gpu, cfg, &instances, 1))
                .unwrap_or_else(|e| panic!("{cfg:?}: run failed: {e}"));
            check_gpu(&cfg, &instances, &out);
        }
    }
}

#[test]
fn the_fermat_ladder_passes_primes_that_wrap() {
    let Some(gpu) = open("limb32 wrap, Fermat ladder") else {
        return;
    };
    for tpi in [4, 8] {
        let primes = fermat_primes(tpi, 4);
        for squaring in [Squaring::Fused, Squaring::Symmetric] {
            let cfg = config(squaring, FERMAT_BITS, tpi);
            if !fits(&gpu, &cfg) {
                continue;
            }
            let verdicts = pollster::block_on(async {
                let mut runner = Runner::new_async(&gpu, cfg, FERMAT_BITS, 16).await?;
                runner.fermat_async(&gpu, &primes).await
            })
            .unwrap_or_else(|e| panic!("{cfg:?}: run failed: {e}"));
            assert_eq!(
                verdicts,
                vec![Verdict::ProbablePrime; primes.len()],
                "{cfg:?}"
            );
        }
    }
}
