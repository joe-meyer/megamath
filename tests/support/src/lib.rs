//! Ground truth for the megamath test suites: plain big-integer arithmetic, deliberately unrelated
//! to the kernels' and the CPU backend's tricks, so that the two can be compared. Nothing here is
//! used at run time; the library has its own small references for the tuner and the self-test
//! (`megamath::validate`), and this crate depends on nothing of ours.
//!
//! - random numbers: [`XorShift64`], [`random_bits`], [`random_odd_modulus`], [`random_below`],
//!   [`random_values`], [`random_prp`];
//! - Montgomery references: [`inv_mod_pow2`], [`mont_square_chain_bits`], [`mont_square_chain_n`],
//!   [`mont_square_chain`], [`mont_mul_bits`];
//! - Fermat: [`fermat_base2`];
//! - the Gerbicz-Li check: [`gec_window_sum`], [`gerbicz_model`].

use num_bigint::BigUint;
use num_traits::{One, Zero};

/// Limb width of the 13-bit scheme, for the helpers that take a limb count.
const LIMB_BITS: u32 = 13;
/// The 13-bit scheme's default limb count: 160 * 13 = 2080 bits.
const LIMBS: usize = 160;

/// Small deterministic RNG (xorshift64); test data only.
#[derive(Clone)]
pub struct XorShift64(u64);

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Uniform random number below 2^bits.
pub fn random_bits(rng: &mut XorShift64, bits: u32) -> BigUint {
    let nbytes = bits.div_ceil(8) as usize;
    let mut bytes = Vec::with_capacity(nbytes + 8);
    while bytes.len() < nbytes {
        bytes.extend_from_slice(&rng.next_u64().to_le_bytes());
    }
    bytes.truncate(nbytes);
    BigUint::from_bytes_le(&bytes) & ((BigUint::one() << bits) - 1u32)
}

/// Odd number of exactly `bits` bits.
pub fn random_odd_modulus(rng: &mut XorShift64, bits: u32) -> BigUint {
    random_bits(rng, bits) | (BigUint::one() << (bits - 1)) | BigUint::one()
}

/// Random number in [0, n).
pub fn random_below(rng: &mut XorShift64, n: &BigUint) -> BigUint {
    random_bits(rng, n.bits() as u32 + 64) % n
}

/// `count` random (odd modulus of exactly `bits` bits, x below the modulus) pairs.
pub fn random_values(count: u32, bits: u32, seed: u64) -> Vec<(BigUint, BigUint)> {
    let mut rng = XorShift64::new(seed);
    (0..count)
        .map(|_| {
            let n = random_odd_modulus(&mut rng, bits);
            let x = random_below(&mut rng, &n);
            (n, x)
        })
        .collect()
}

/// n^-1 mod 2^bits for odd n (Newton / Hensel lifting).
pub fn inv_mod_pow2(n: &BigUint, bits: u32) -> BigUint {
    assert!(n.bit(0), "modulus must be odd");
    let mut inv = BigUint::one(); // n * 1 = 1 mod 2 for odd n
    let mut p = 1u32;
    while p < bits {
        p = (p * 2).min(bits);
        let modulus = BigUint::one() << p;
        let t = (n * &inv) % &modulus; // n * inv mod 2^p
        let two_minus_t = (BigUint::from(2u32) + &modulus - t) % &modulus;
        inv = (inv * two_minus_t) % &modulus;
    }
    inv
}

/// A Montgomery modulus must be odd and below R = 2^r_bits, or it does not fit the limbs R stands for.
fn check_modulus(n: &BigUint, r_bits: u32) {
    assert!(n.bit(0), "modulus must be odd");
    assert!(
        n.bits() <= u64::from(r_bits),
        "a {}-bit modulus must be below R = 2^{r_bits}",
        n.bits()
    );
}

/// x <- x^2 * R^-1 mod n, `squarings` times, with R = 2^r_bits. `n` must be odd. The result is in
/// [0, n); with `squarings == 0` it is `x0 % n`. Panics unless `n < R`.
pub fn mont_square_chain_bits(n: &BigUint, x0: &BigUint, squarings: u32, r_bits: u32) -> BigUint {
    check_modulus(n, r_bits);
    let mask = (BigUint::one() << r_bits) - 1u32;
    let ninv = inv_mod_pow2(n, r_bits);
    let mut x = x0 % n;
    for _ in 0..squarings {
        let x2 = &x * &x;
        // m = -x2 * n^-1 mod R, so that x2 + m*n is divisible by R
        let m = ((&mask + 1u32) - ((&x2 * &ninv) & &mask)) & &mask;
        x = ((x2 + m * n) >> r_bits) % n;
    }
    x
}

/// x <- x^2 * R^-1 mod n, `squarings` times, with R = 2^(13*limbs). `n` must be odd. The result is in
/// [0, n); with `squarings == 0` it is `x0 % n`. Panics unless `n < R`.
pub fn mont_square_chain_n(n: &BigUint, x0: &BigUint, squarings: u32, limbs: usize) -> BigUint {
    let r_bits = LIMB_BITS * limbs as u32;
    check_modulus(n, r_bits);
    let mask = (BigUint::one() << r_bits) - 1u32;
    let ninv = inv_mod_pow2(n, r_bits);
    let mut x = x0 % n;
    for _ in 0..squarings {
        let x2 = &x * &x;
        // m = -x2 * n^-1 mod R, so that x2 + m*n is divisible by R
        let m = ((&mask + 1u32) - ((&x2 * &ninv) & &mask)) & &mask;
        x = ((x2 + m * n) >> r_bits) % n;
    }
    x
}

pub fn mont_square_chain(n: &BigUint, x0: &BigUint, squarings: u32) -> BigUint {
    mont_square_chain_n(n, x0, squarings, LIMBS)
}

/// Base-2 Fermat test: 2^(n-1) = 1 (mod n). True for primes and base-2 pseudoprimes.
pub fn fermat_base2(n: &BigUint) -> bool {
    if n < &BigUint::from(2u32) {
        return false;
    }
    if n == &BigUint::from(2u32) {
        return true;
    }
    if !n.bit(0) {
        return false;
    }
    BigUint::from(2u32).modpow(&(n - 1u32), n).is_one()
}

/// Odd number of exactly `bits` bits that passes `fermat_base2` (small-prime trial filter first).
/// Panics below 2 bits, where there is none.
pub fn random_prp(rng: &mut XorShift64, bits: u32) -> BigUint {
    assert!(bits >= 2, "no {bits}-bit odd number passes the Fermat test");
    let small: Vec<u32> = (3u32..1000)
        .filter(|&p| (2..p).take_while(|d| d * d <= p).all(|d| p % d != 0))
        .collect();
    loop {
        let c = random_odd_modulus(rng, bits);
        if small
            .iter()
            .any(|&p| (&c % p).is_zero() && c != BigUint::from(p))
        {
            continue;
        }
        if fermat_base2(&c) {
            return c;
        }
    }
}

/// x <- a * b * R^-1 mod n with R = 2^r_bits; the result is in `[0, n)`. `n` must be odd
/// and below R.
pub fn mont_mul_bits(n: &BigUint, a: &BigUint, b: &BigUint, r_bits: u32) -> BigUint {
    check_modulus(n, r_bits);
    let mask = (BigUint::one() << r_bits) - 1u32;
    let ninv = inv_mod_pow2(n, r_bits);
    let p = a * b;
    // m = -p * n^-1 mod R, so that p + m*n is divisible by R
    let m = ((&mask + 1u32) - ((&p * &ninv) & &mask)) & &mask;
    ((p + m * n) >> r_bits) % n
}

/// Full Gerbicz blocks of `s` iterations in a ladder of `bits - 1` iterations.
fn gec_blocks(bits: u32, s: u32) -> u32 {
    (bits - 1) / s
}

/// Sum over the full blocks `j = 1..=gec_blocks(bits, s)` of the block exponent
/// `V_j = (e >> (bits - 1 - j*s)) & (2^s - 1)`, for the base-2 ladder over `e = n - 1`.
/// Panics if the sum does not fit 64 bits (`s` up to 40 and any size this crate supports fit).
pub fn gec_window_sum(e: &BigUint, bits: u32, s: u32) -> u64 {
    assert!((1..=48).contains(&s), "block size must be 1..=48");
    let mask = (BigUint::one() << s) - 1u32;
    (1..=gec_blocks(bits, s)).fold(0u64, |acc, j| {
        let v = ((e >> (bits - 1 - j * s)) & &mask)
            .to_u64_digits()
            .first()
            .copied()
            .unwrap_or(0);
        acc.checked_add(v).expect("window sum overflows 64 bits")
    })
}

/// What [`gerbicz_model`] found.
pub struct GecModel {
    /// Whether `A^(2^s) * 2^(sum V) == B (mod n)` held.
    pub consistent: bool,
    /// The ladder's final value (`2^(n-1) mod n` when no fault was injected).
    pub result: BigUint,
}

/// The Gerbicz check on plain modular arithmetic: the executable specification the GPU runner is
/// tested against. Runs the base-2 ladder over `e = n - 1` (`n` odd, at least 2 bits), multiplies the
/// state at every block boundary (every `s` iterations) into `A` (the previous boundary's state) and
/// `B` (the new one), and tests the identity at the end. `fault = Some((i, b))` flips bit `b` of the
/// state after iteration `i` completes and reduces it mod n. The last `(bits - 1) % s` iterations are
/// not covered by any block.
pub fn gerbicz_model(n: &BigUint, s: u32, fault: Option<(u32, u32)>) -> GecModel {
    let bits = n.bits() as u32;
    let e = n - 1u32;
    let two = BigUint::from(2u32);
    let mut x = &two % n;
    let (mut y_prev, mut a, mut b) = (x.clone(), BigUint::one(), BigUint::one());
    for i in 0..bits - 1 {
        x = (&x * &x) % n;
        if e.bit(u64::from(bits - 2 - i)) {
            x = (&x * 2u32) % n;
        }
        if let Some((fi, fb)) = fault
            && fi == i
        {
            x = (&x ^ (BigUint::one() << fb)) % n;
        }
        if (i + 1) % s == 0 {
            a = (&a * &y_prev) % n;
            b = (&b * &x) % n;
            y_prev = x.clone();
        }
    }
    let sum = gec_window_sum(&e, bits, s);
    let lhs = (a.modpow(&(BigUint::one() << s), n) * two.modpow(&BigUint::from(sum), n)) % n;
    GecModel {
        consistent: lhs == b % n,
        result: x,
    }
}
