//! The CPU twin of the Mersenne engine against `num-bigint`.

use megamath::arith::gfq::{M31, M61};
use megamath::arith::mersenne::{self, Ibdwt, crt, split};
use megamath_support::XorShift64;
use num_bigint::BigUint;

fn random_below(rng: &mut XorShift64, n: &BigUint) -> BigUint {
    let limbs = (n.bits() as usize).div_ceil(32);
    BigUint::new((0..limbs).map(|_| rng.next_u64() as u32).collect()) % n
}

#[test]
fn crt_recovers_every_signed_value_in_range() {
    let mut rng = XorShift64::new(51);
    let (m31, m61) = (M31.m() as i128, M61.m() as i128);
    for _ in 0..100_000 {
        let c = (rng.next_u64() as i128) << 25 ^ (rng.next_u64() as i128);
        let c = c % (1i128 << 89) * if rng.next_u64() & 1 == 0 { 1 } else { -1 };
        let (hi, lo) = crt(c.rem_euclid(m31) as u64, c.rem_euclid(m61) as u64);
        assert_eq!(hi as i128 * (1i128 << 61) + lo as i128, c);
    }
}

#[test]
fn split_is_exact_and_balanced() {
    let mut rng = XorShift64::new(52);
    for _ in 0..100_000 {
        let bits = 8 + (rng.next_u64() % 24) as u32;
        // `hi` ranges over +-2^(bits-1), so the true carry always fits an i64.
        let hi = (rng.next_u64() % (1 << bits)) as i64 - (1 << (bits - 1));
        let lo = (rng.next_u64() >> 2) as i64 - (1 << 61);
        let (d, carry) = split(hi, lo, bits);
        assert!((-(1i64 << (bits - 1))..1i64 << (bits - 1)).contains(&i64::from(d)));
        let want = hi as i128 * (1i128 << 61) + lo as i128;
        assert_eq!(i128::from(d) + i128::from(carry) * (1i128 << bits), want);
    }
}

#[test]
fn words_round_trip() {
    let mut rng = XorShift64::new(53);
    for p in [89u32, 127, 521, 1279, 4423, 86243] {
        let t = Ibdwt::new(p).unwrap();
        let n = t.modulus();
        for _ in 0..5 {
            let x = random_below(&mut rng, &n);
            assert_eq!(t.value(&t.to_words(&x)), x, "p {p}");
        }
    }
}

#[test]
fn squarings_match_num_bigint_at_every_allowed_length() {
    let mut rng = XorShift64::new(54);
    let mut lengths = 0;
    for p in [89u32, 127, 521, 1279, 4423] {
        let n = (BigUint::from(1u32) << p) - 1u32;
        for log2n in mersenne::MIN_LOG2N..=12 {
            let Ok(t) = Ibdwt::with_log2n(p, log2n) else {
                continue;
            };
            lengths += 1;
            let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
            let mut x = random_below(&mut rng, &n);
            let mut words = t.to_words(&x);
            for k in 0..4 {
                t.square(&mut words, &t31, &t61).unwrap();
                x = &x * &x % &n;
                assert_eq!(t.value(&words), x, "p {p} log2n {log2n} square {k}");
            }
        }
    }
    assert!(lengths >= 9, "only {lengths} lengths were checked");
}

#[test]
fn products_match_num_bigint_at_every_allowed_length() {
    let mut rng = XorShift64::new(55);
    let mut lengths = 0;
    for p in [89u32, 127, 521, 1279, 4423] {
        let n = (BigUint::from(1u32) << p) - 1u32;
        for log2n in mersenne::MIN_LOG2N..=12 {
            let Ok(t) = Ibdwt::with_log2n(p, log2n) else {
                continue;
            };
            lengths += 1;
            let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
            let mut x = random_below(&mut rng, &n);
            let mut words = t.to_words(&x);
            for k in 0..4 {
                let y = random_below(&mut rng, &n);
                let other = t.to_words(&y);
                t.mul(&mut words, &other, &t31, &t61).unwrap();
                x = &x * &y % &n;
                assert_eq!(t.value(&words), x, "p {p} log2n {log2n} product {k}");
            }
        }
    }
    assert!(lengths >= 9, "only {lengths} lengths were checked");
}

#[test]
fn a_product_of_extreme_words_is_exact_at_the_most_bits_a_word() {
    // Every word at the bottom of its balanced range, in both operands: the largest convolution
    // coefficients the word sizes allow, at transforms with the most bits a word.
    for (p, log2n) in [(4423u32, 8u32), (86243, 12), (1_000_003, 15)] {
        let t = Ibdwt::with_log2n(p, log2n).unwrap();
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let low: Vec<i32> = (0..t.n()).map(|j| -(1i32 << (t.bits(j) - 1))).collect();
        let v = t.value(&low);
        let mut a = low.clone();
        t.mul(&mut a, &low, &t31, &t61).unwrap();
        assert_eq!(t.value(&a), &v * &v % t.modulus(), "p {p}");
    }
}

/// The packed transform (two words a point) against the full-length one the engine used before,
/// word for word, at every allowed length from the shortest: squarings and products of random
/// values and of the extreme words (every word at the bottom or the top of its range).
#[test]
fn the_packed_transform_matches_the_unpacked_one_word_for_word() {
    let mut rng = XorShift64::new(56);
    let mut lengths = 0;
    for p in [64u32, 89, 127, 521, 1279, 4423, 86243] {
        let n = (BigUint::from(1u32) << p) - 1u32;
        for log2n in mersenne::MIN_LOG2N..=13 {
            let Ok(t) = Ibdwt::with_log2n(p, log2n) else {
                continue;
            };
            lengths += 1;
            let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
            let low: Vec<i32> = (0..t.n()).map(|j| -(1i32 << (t.bits(j) - 1))).collect();
            let high: Vec<i32> = (0..t.n()).map(|j| (1i32 << (t.bits(j) - 1)) - 1).collect();
            let random = |rng: &mut XorShift64| t.to_words(&random_below(rng, &n));
            let cases = [
                (random(&mut rng), random(&mut rng)),
                (low.clone(), low.clone()),
                (high.clone(), high.clone()),
                (low, high),
            ];
            for (k, (x, y)) in cases.into_iter().enumerate() {
                let (mut packed, mut unpacked) = (x.clone(), x.clone());
                for _ in 0..3 {
                    t.square(&mut packed, &t31, &t61).unwrap();
                    t.square_unpacked(&mut unpacked).unwrap();
                    assert!(packed == unpacked, "p {p} log2n {log2n} case {k}: square");
                }
                let (mut packed, mut unpacked) = (x.clone(), x);
                t.mul(&mut packed, &y, &t31, &t61).unwrap();
                t.mul_unpacked(&mut unpacked, &y).unwrap();
                assert!(packed == unpacked, "p {p} log2n {log2n} case {k}: product");
            }
        }
    }
    // Two lengths for each p but 127 (one): from 2^2 words (two points) to 2^13.
    assert_eq!(lengths, 13, "lengths checked");
}

#[test]
fn prp3_gives_the_known_answers() {
    for p in [89u32, 107, 127, 521, 607, 1279, 2203, 2281] {
        assert_eq!(
            mersenne::prp3(p).unwrap(),
            BigUint::from(9u32),
            "M{p} is prime"
        );
    }
    for p in [101u32, 103, 1009, 2003] {
        let n = (BigUint::from(1u32) << p) - 1u32;
        let want = BigUint::from(3u32).modpow(&(BigUint::from(1u32) << p), &n);
        let got = mersenne::prp3(p).unwrap();
        assert_eq!(got, want, "M{p}");
        assert_ne!(got, BigUint::from(9u32), "M{p} is composite");
    }
}

#[test]
fn lengths_follow_the_rules() {
    assert!(Ibdwt::new(63).is_err(), "below 64 bits");
    let t = Ibdwt::new(756_839).unwrap();
    assert_eq!(t.log2n(), 15, "23.1 bits a word");
    assert_eq!(t.points(), 1 << 14, "two words a point");
    assert_eq!(Ibdwt::new(300_000_000).unwrap().log2n(), 24);
    assert!(Ibdwt::new(600_000_000).is_err(), "over 2^24 words");
    assert!(
        Ibdwt::with_log2n(521, 7).is_err(),
        "4 bits a word is under MIN_BITS"
    );
    for log2n in 2..=24 {
        assert!(mersenne::max_bits(log2n) <= 31 && 2 * mersenne::max_bits(log2n) + log2n <= 90);
    }
}

#[test]
fn to_words_is_exact_where_a_carry_crosses_a_chunk() {
    // Word 15's top bit set sends a carry of 1 out of chunk 0; every word of chunk 1 is 2^(b-1) - 1,
    // so that carry ripples through the whole chunk and beyond.
    for (p, log2n) in [(521u32, 6u32), (4423, 9), (86243, 12)] {
        let t = Ibdwt::with_log2n(p, log2n).unwrap();
        let mut x = BigUint::from(0u32);
        x |= BigUint::from(1u32) << (t.start(15) + u64::from(t.bits(15)) - 1);
        for j in mersenne::CARRY_CHUNK..2 * mersenne::CARRY_CHUNK {
            x |= BigUint::from((1u64 << (t.bits(j) - 1)) - 1) << t.start(j);
        }
        assert!(x < t.modulus());
        let mut words = t.to_words(&x);
        assert_eq!(t.value(&words), x, "p {p}");
        for (j, &w) in words.iter().enumerate() {
            let half = 1i64 << (t.bits(j) - 1);
            assert!(
                (-half..half).contains(&i64::from(w)),
                "p {p} word {j} = {w}"
            );
        }
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        t.square(&mut words, &t31, &t61).unwrap();
        assert_eq!(t.value(&words), &x * &x % t.modulus(), "p {p} squared");
    }
}
