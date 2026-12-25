//! The runtime's own trusted references: a small deterministic RNG, the Montgomery squaring chain
//! in plain big-integer arithmetic, and the Fermat test through `num-bigint`'s `modpow`.
//!
//! The tuner and the self-test ([`crate::tune`], [`crate::validate`]) check kernels against these.
//! They share no code with the kernels or with the CPU backend, which is what makes the comparison
//! mean something. Test code has its own copy of the ground truth in the `megamath-support` crate.

use num_bigint::BigUint;
use num_traits::One;

/// Small deterministic RNG (xorshift64); test data only.
#[derive(Clone)]
pub(crate) struct XorShift64(u64);

impl XorShift64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Uniform random number below 2^bits.
pub(crate) fn random_bits(rng: &mut XorShift64, bits: u32) -> BigUint {
    let nbytes = bits.div_ceil(8) as usize;
    let mut bytes = Vec::with_capacity(nbytes + 8);
    while bytes.len() < nbytes {
        bytes.extend_from_slice(&rng.next_u64().to_le_bytes());
    }
    bytes.truncate(nbytes);
    BigUint::from_bytes_le(&bytes) & ((BigUint::one() << bits) - 1u32)
}

/// Odd number of exactly `bits` bits.
pub(crate) fn random_odd_modulus(rng: &mut XorShift64, bits: u32) -> BigUint {
    random_bits(rng, bits) | (BigUint::one() << (bits - 1)) | BigUint::one()
}

/// Random number in [0, n).
pub(crate) fn random_below(rng: &mut XorShift64, n: &BigUint) -> BigUint {
    random_bits(rng, n.bits() as u32 + 64) % n
}

/// `count` random (odd modulus of exactly `bits` bits, x below the modulus) pairs.
pub(crate) fn random_values(count: u32, bits: u32, seed: u64) -> Vec<(BigUint, BigUint)> {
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
pub(crate) fn inv_mod_pow2(n: &BigUint, bits: u32) -> BigUint {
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

/// x <- x^2 * R^-1 mod n, `squarings` times, with R = 2^r_bits. `n` must be odd. The result is in
/// [0, n); with `squarings == 0` it is `x0 % n`.
pub(crate) fn mont_square_chain_bits(
    n: &BigUint,
    x0: &BigUint,
    squarings: u32,
    r_bits: u32,
) -> BigUint {
    assert!(n.bit(0), "modulus must be odd");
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

/// Base-2 Fermat test: 2^(n-1) = 1 (mod n), through `num-bigint`'s `modpow`. True for primes and
/// base-2 pseudoprimes; below 2 and even numbers other than 2 are false, 2 is true.
pub(crate) fn fermat_base2(n: &BigUint) -> bool {
    let two = BigUint::from(2u32);
    if n < &two {
        return false;
    }
    if n == &two {
        return true;
    }
    if !n.bit(0) {
        return false;
    }
    two.modpow(&(n - 1u32), n).is_one()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The library's pairs and the test crate's are two copies by design; the tuner and the self-test
    /// must keep drawing the same inputs as the suites (see `tests/reference_matches_support.rs`).
    #[test]
    fn random_values_are_the_test_crates() {
        for (count, bits, seed) in [
            (0u32, 64u32, 1u64),
            (5, 64, 0x5EED_0001),
            (24, 1019, 0x5EED_0002),
            (3, 2077, 7),
        ] {
            assert_eq!(
                random_values(count, bits, seed),
                megamath_support::random_values(count, bits, seed),
                "{count} of {bits} bits, seed {seed}"
            );
        }
    }
}
