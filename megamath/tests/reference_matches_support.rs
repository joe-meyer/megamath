//! The library keeps its own small trusted references (`megamath::validate` and the tuner use a
//! deterministic RNG, a squaring chain and a Fermat check that share no code with the kernels).
//! The test crate `megamath-support` holds the same ground truth for the suites. They are two
//! copies by design, so this test pins them together: same random streams, same chains, same
//! verdicts. If one drifts, the self-test's inputs and the suites' inputs would silently differ.
//! (`random_values` is private to the library, so its test sits next to it in `src/reference.rs`.)

use megamath::scheme::LimbScheme;
use megamath::validate::KnownAnswers;
use megamath_support::{
    XorShift64, fermat_base2, mont_square_chain_bits, random_below, random_odd_modulus,
};

#[test]
fn the_known_answers_draw_from_the_ground_truth_random_stream() {
    for bits in [32u32, 64, 1019] {
        let answers = KnownAnswers::for_bits(bits).unwrap();
        let mut rng = XorShift64::new(0xFE12_3A5E ^ u64::from(bits));
        for (i, n) in answers.numbers().iter().take(14).enumerate() {
            assert_eq!(
                *n,
                random_odd_modulus(&mut rng, bits),
                "{bits} bits, number {i}"
            );
        }
    }
}

#[test]
fn the_known_answers_verdicts_are_the_ground_truth_verdicts() {
    for bits in [32u32, 64, 1019] {
        let answers = KnownAnswers::for_bits(bits).unwrap();
        for (n, &want) in answers.numbers().iter().zip(answers.expected()) {
            assert_eq!(fermat_base2(n), want, "{bits} bits: {n}");
        }
    }
}

#[test]
fn the_scheme_chain_is_the_ground_truth_chain() {
    let mut rng = XorShift64::new(99);
    for scheme in [LimbScheme::Limb13, LimbScheme::Limb32] {
        for (bits, limbs) in [(64u32, 8usize), (250, 24), (1019, 80)] {
            let n = random_odd_modulus(&mut rng, bits);
            let x = random_below(&mut rng, &n);
            for squarings in [0u32, 1, 5] {
                assert_eq!(
                    scheme.chain(&n, &x, squarings, limbs),
                    mont_square_chain_bits(&n, &x, squarings, scheme.r_bits(limbs as u32)),
                    "{scheme:?} {bits} bits, {limbs} limbs, {squarings} squarings"
                );
            }
        }
    }
}
