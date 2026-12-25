//! The ground-truth helpers against independent small cases and the Montgomery relations they
//! define. (Moved from the oracle's tests; the tests of the production helpers live in
//! `megamath/tests/montgomery.rs`.)

use megamath_support::*;
use num_bigint::BigUint;
use num_traits::One;

/// The 13-bit scheme's default radix: 160 limbs of 13 bits.
const R_BITS: u32 = 13 * 160;
/// The Gerbicz block size the drivers use.
const GEC_BLOCK: u32 = 40;

fn modpow_u128(mut b: u128, mut e: u128, m: u128) -> u128 {
    let mut r = 1 % m;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = r * b % m;
        }
        b = b * b % m;
        e >>= 1;
    }
    r
}

/// Inverse of a modulo m (m small), by the extended Euclidean algorithm.
fn inv_u128(a: u128, m: u128) -> u128 {
    let (mut old_r, mut r) = (a as i128, m as i128);
    let (mut old_s, mut s) = (1i128, 0i128);
    while r != 0 {
        let q = old_r / r;
        (old_r, r) = (r, old_r - q * r);
        (old_s, s) = (s, old_s - q * s);
    }
    assert_eq!(old_r, 1, "not invertible");
    old_s.rem_euclid(m as i128) as u128
}

#[test]
fn random_modulus_has_exact_size_and_is_odd() {
    let mut rng = XorShift64::new(2);
    for _ in 0..50 {
        let n = random_odd_modulus(&mut rng, 2029);
        assert_eq!(n.bits(), 2029);
        assert_eq!(n.to_u32_digits()[0] & 1, 1);
    }
}

#[test]
fn inv_mod_pow2_property() {
    let mut rng = XorShift64::new(4);
    for bits in [1, 13, 100, 2080] {
        let n = random_odd_modulus(&mut rng, 2029);
        let inv = inv_mod_pow2(&n, bits);
        let mask = (BigUint::one() << bits) - 1u32;
        assert_eq!((&n * &inv) & &mask, BigUint::one() & &mask, "bits={bits}");
    }
}

#[test]
fn chain_matches_independent_small_case() {
    // n and x0 small enough for u128 arithmetic; R = 2^2080.
    let (n, x0) = (1_000_003u128, 123_456u128);
    let r_mod_n = modpow_u128(2, u128::from(R_BITS), n);
    let rinv = inv_u128(r_mod_n, n);
    let one_step = x0 * x0 % n * rinv % n;
    let two_steps = one_step * one_step % n * rinv % n;
    let (nb, xb) = (BigUint::from(n), BigUint::from(x0));
    assert_eq!(mont_square_chain(&nb, &xb, 1), BigUint::from(one_step));
    assert_eq!(mont_square_chain(&nb, &xb, 2), BigUint::from(two_steps));
    assert_eq!(mont_square_chain(&nb, &xb, 0), xb);
}

#[test]
fn chain_composes_at_full_size() {
    let mut rng = XorShift64::new(5);
    let n = random_odd_modulus(&mut rng, 2029);
    let x0 = random_below(&mut rng, &n);
    let three = mont_square_chain(&n, &x0, 3);
    let one_then_two = mont_square_chain(&n, &mont_square_chain(&n, &x0, 1), 2);
    assert_eq!(three, one_then_two);
    assert!(three < n);
}

#[test]
fn single_squaring_matches_definition_at_full_size() {
    // Independent of the oracle's m-based reduction: y = x0^2 * R^-1 mod n  <=>  y * R = x0^2 mod n.
    let mut rng = XorShift64::new(6);
    for _ in 0..5 {
        let n = random_odd_modulus(&mut rng, 2029);
        let x0 = random_below(&mut rng, &n);
        let y = mont_square_chain(&n, &x0, 1);
        assert_eq!((&y << R_BITS) % &n, (&x0 * &x0) % &n);
    }
}

#[test]
fn square_chain_n_satisfies_the_montgomery_relation() {
    let mut rng = XorShift64::new(5);
    for limbs in [40usize, 80, 120] {
        let bits = (limbs as u32) * 13 - 3;
        let n = random_odd_modulus(&mut rng, bits);
        let x = random_below(&mut rng, &n);
        let r = BigUint::one() << (13 * limbs as u32);
        let y = mont_square_chain_n(&n, &x, 1, limbs);
        assert_eq!((&y * &r) % &n, (&x * &x) % &n);
    }
}

#[test]
fn chain_bits_matches_chain_n_at_13_bit_radices() {
    let mut rng = XorShift64::new(21);
    for limbs in [6usize, 20, 80] {
        let bits = (limbs as u32) * 13 - 4;
        let n = random_odd_modulus(&mut rng, bits);
        let x = random_below(&mut rng, &n);
        for sq in [0u32, 1, 5] {
            assert_eq!(
                mont_square_chain_bits(&n, &x, sq, 13 * limbs as u32),
                mont_square_chain_n(&n, &x, sq, limbs)
            );
        }
    }
}

#[test]
fn chain_bits_satisfies_the_montgomery_relation_at_32_bit_radices() {
    // Independent of the m-based reduction: y = x^2 R^-1 mod n  <=>  y R = x^2 mod n.
    let mut rng = XorShift64::new(22);
    for (bits, words) in [(64u32, 3u32), (256, 9), (1024, 33)] {
        let n = random_odd_modulus(&mut rng, bits);
        let x = random_below(&mut rng, &n);
        let r_bits = 32 * words;
        let y = mont_square_chain_bits(&n, &x, 1, r_bits);
        assert!(y < n);
        assert_eq!((&y << r_bits) % &n, (&x * &x) % &n, "bits={bits}");
        // composition
        let three = mont_square_chain_bits(&n, &x, 3, r_bits);
        assert_eq!(
            three,
            mont_square_chain_bits(&n, &mont_square_chain_bits(&n, &x, 1, r_bits), 2, r_bits)
        );
    }
    // u128 cross-check at a small modulus, R = 2^96.
    let (n, x0) = (1_000_003u128, 777_777u128);
    let rinv = inv_u128(modpow_u128(2, 96, n), n);
    let one = x0 * x0 % n * rinv % n;
    assert_eq!(
        mont_square_chain_bits(&BigUint::from(n), &BigUint::from(x0), 1, 96),
        BigUint::from(one)
    );
}

#[test]
fn fermat_base2_known_values() {
    let mersenne = |p: u32| (BigUint::one() << p) - 1u32;
    assert!(fermat_base2(&mersenne(127)));
    assert!(fermat_base2(&mersenne(521)));
    assert!(!fermat_base2(&BigUint::from(91u32)));
    assert!(fermat_base2(&BigUint::from(341u32))); // smallest base-2 pseudoprime: the test is Fermat, not primality
    assert!(!fermat_base2(&BigUint::from(100u32)));
    assert!(fermat_base2(&BigUint::from(2u32)));
    assert!(!fermat_base2(&BigUint::one()));
}

#[test]
fn random_prp_passes_the_fermat_test() {
    let mut rng = XorShift64::new(3);
    let p = random_prp(&mut rng, 160);
    assert_eq!(p.bits(), 160);
    assert!(fermat_base2(&p));
}

#[test]
fn mont_mul_matches_plain_modular_arithmetic() {
    let mut rng = XorShift64::new(11);
    for bits in [3u32, 64, 200] {
        let limbs = (bits + 4).div_ceil(13) as usize; // limbs for R > 16n, 13-bit limbs
        let r_bits = 13 * limbs as u32;
        let r = BigUint::one() << r_bits;
        for _ in 0..20 {
            let n = random_odd_modulus(&mut rng, bits);
            let a = random_below(&mut rng, &(&n * 4u32));
            let b = random_below(&mut rng, &(&n * 4u32));
            let got = mont_mul_bits(&n, &a, &b, r_bits);
            assert!(got < n, "result must be reduced");
            assert_eq!((&got * &r) % &n, (&a * &b) % &n, "bits {bits}");
        }
    }
}

#[test]
fn window_sum_adds_the_block_exponents() {
    // e = n - 1 with n = 2^10 + 1 is 2^10: one set bit at position 10 (bits = 11, 10 iterations).
    let n = (BigUint::one() << 10u32) + 1u32;
    // s = 5: blocks cover iterations 0..5 and 5..10, i.e. exponent bits 9..5 and 4..0, all zero.
    assert_eq!(gec_window_sum(&(&n - 1u32), 11, 5), 0);
    // n = 2^10 + 2^9 + 1: e = 2^10 + 2^9, bit 9 is the first bit a block reads: V_1 = 0b10000.
    let n = (BigUint::one() << 10u32) + (BigUint::one() << 9u32) + 1u32;
    assert_eq!(gec_window_sum(&(&n - 1u32), 11, 5), 0b10000);
}

#[test]
fn the_model_agrees_with_fermat_and_a_clean_run_is_consistent() {
    let mut rng = XorShift64::new(13);
    for bits in [2u32, 3, 41, 42, 81, 130, 300] {
        for _ in 0..8 {
            let n = random_odd_modulus(&mut rng, bits);
            let m = gerbicz_model(&n, GEC_BLOCK, None);
            assert!(m.consistent, "bits {bits} n {n}");
            assert_eq!(
                m.result,
                BigUint::from(2u32).modpow(&(&n - 1u32), &n),
                "bits {bits}"
            );
        }
    }
}

#[test]
fn a_fault_inside_the_blocks_is_detected_and_one_in_the_tail_is_not() {
    let mut rng = XorShift64::new(14);
    let bits = 300u32; // 299 iterations: 7 blocks (0..280) and a 19-iteration tail
    for _ in 0..6 {
        let n = random_odd_modulus(&mut rng, bits);
        for it in [0u32, 19, 20, 39, 40, 139, 279] {
            let m = gerbicz_model(&n, GEC_BLOCK, Some((it, 17)));
            assert!(!m.consistent, "fault after iteration {it} must be detected");
        }
        let m = gerbicz_model(&n, GEC_BLOCK, Some((285, 17)));
        assert!(
            m.consistent,
            "a tail fault is not covered (documented limitation)"
        );
        assert_ne!(m.result, BigUint::from(2u32).modpow(&(&n - 1u32), &n));
    }
}

#[test]
fn fermat_base2_answers_the_degenerate_numbers() {
    assert!(!fermat_base2(&BigUint::from(0u32)));
    assert!(fermat_base2(&BigUint::from(3u32)));
    for even in [4u32, 6, 8, 1 << 20] {
        assert!(!fermat_base2(&BigUint::from(even)), "{even}");
    }
    assert!(!fermat_base2(&(BigUint::one() << 2029u32)));
}

#[test]
fn random_prp_finds_one_at_every_small_length() {
    let mut rng = XorShift64::new(4);
    assert_eq!(random_prp(&mut rng, 2), BigUint::from(3u32));
    for bits in 3..=24 {
        let p = random_prp(&mut rng, bits);
        assert_eq!(p.bits(), u64::from(bits));
        assert!(fermat_base2(&p), "{p}");
    }
}

#[test]
#[should_panic(expected = "no 1-bit odd number")]
fn random_prp_refuses_one_bit_instead_of_searching_forever() {
    random_prp(&mut XorShift64::new(5), 1);
}

#[test]
fn random_values_are_odd_moduli_of_the_exact_size_with_smaller_starting_values() {
    let values = random_values(20, 300, 6);
    assert_eq!(values.len(), 20);
    for (n, x) in &values {
        assert!(n.bit(0) && n.bits() == 300 && x < n);
    }
    assert_eq!(values, random_values(20, 300, 6), "same seed, same values");
    assert_ne!(values, random_values(20, 300, 7));
}

#[test]
fn a_modulus_that_fills_the_limbs_is_accepted() {
    let n = (BigUint::one() << 52u32) - 1u32;
    let x = BigUint::from(12_345u32);
    let y = mont_square_chain_n(&n, &x, 1, 4);
    assert_eq!((y << 52u32) % &n, (&x * &x) % &n);
}

#[test]
#[should_panic(expected = "a 53-bit modulus must be below R = 2^52")]
fn the_chain_refuses_a_modulus_too_wide_for_its_limbs() {
    let n = (BigUint::one() << 52u32) + 1u32;
    mont_square_chain_n(&n, &BigUint::one(), 1, 4);
}

#[test]
#[should_panic(expected = "must be below R")]
fn the_product_refuses_a_modulus_too_wide_for_its_radix() {
    let n = (BigUint::one() << 64u32) + 1u32;
    mont_mul_bits(&n, &BigUint::one(), &BigUint::one(), 64);
}
