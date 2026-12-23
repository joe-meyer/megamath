//! The CPU twin of the Mersenne engine against `num-bigint`.

use megamath::arith::gfq::{M31, M61};
use megamath::arith::mersenne::{self, Ibdwt, WordWidth, crt, split};
use megamath_support::XorShift64;
use num_bigint::{BigInt, BigUint};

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
        // 8 to 44 bits: every word size the transform allows.
        let bits = 8 + (rng.next_u64() % 37) as u32;
        // `hi` ranges over +-2^(bits-1), so the true carry always fits an i64.
        let hi = (rng.next_u64() % (1 << bits)) as i64 - (1 << (bits - 1));
        let lo = (rng.next_u64() >> 2) as i64 - (1 << 61);
        let (d, carry) = split(hi, lo, bits);
        assert!((-(1i64 << (bits - 1))..1i64 << (bits - 1)).contains(&d));
        let want = hi as i128 * (1i128 << 61) + lo as i128;
        assert_eq!(i128::from(d) + i128::from(carry) * (1i128 << bits), want);
    }
}

/// What the GPU's parallel carry (`Stage::DitCarry24`) relies on: splitting `lo + c` equals splitting
/// `lo` first, then `d0 + c`, with the carries added. Checked with the CPU `split` at every word size
/// from 8 to 44 bits, for small carries in and ones as large as a word's carry out. The WGSL `split`,
/// `splitw` and their emulated-`i64` forms are checked by the engine tests in `mersenne_engine`,
/// which compare the GPU's words with the CPU twin's.
#[test]
fn a_split_with_a_carry_in_equals_a_split_then_a_resplit_of_the_digit() {
    let mut rng = XorShift64::new(53);
    for _ in 0..200_000 {
        let bits = 8 + (rng.next_u64() % 37) as u32;
        let hi = (rng.next_u64() % (1 << bits)) as i64 - (1 << (bits - 1));
        let lo = (rng.next_u64() >> 2) as i64 - (1 << 61);
        // A carry in as large as one out of a word, with small values too.
        let c = match rng.next_u64() % 3 {
            0 => (rng.next_u64() % 64) as i64 - 32,
            _ => (rng.next_u64() >> 7) as i64 - (1 << 56),
        };
        let (d, carry) = split(hi, lo + c, bits);
        let (d0, k) = split(hi, lo, bits);
        let (d1, k1) = split(0, d0 + c, bits);
        assert_eq!(
            (d1, k + k1),
            (d, carry),
            "bits {bits} hi {hi} lo {lo} c {c}"
        );
    }
}

#[test]
fn words_round_trip() {
    let mut rng = XorShift64::new(53);
    for (p, log2n) in [
        (89u32, 2u32),
        (127, 2),
        (175, 2),
        (521, 4),
        (521, 5),
        (1279, 5),
        (4423, 7),
        (4423, 8),
        (86243, 12),
        (1_212_415, 15),
    ] {
        let t = Ibdwt::with_log2n(p, log2n).unwrap();
        let n = t.modulus();
        for _ in 0..5 {
            let x = random_below(&mut rng, &n);
            assert_eq!(t.value(&t.to_words(&x)), x, "p {p}");
        }
        // The extremes, every word at the bottom or the top of its range: `value` against the sum
        // `sum w_j 2^start(j)` in big integers.
        for top in [false, true] {
            let w: Vec<i64> = (0..t.n())
                .map(|j| {
                    let half = 1i64 << (t.bits(j) - 1);
                    if top { half - 1 } else { -half }
                })
                .collect();
            let m = BigInt::from(n.clone());
            let sum: BigInt = (0..t.n()).map(|j| BigInt::from(w[j]) << t.start(j)).sum();
            let want = ((sum % &m + &m) % &m).to_biguint().unwrap();
            assert_eq!(t.value(&w), want, "p {p} log2n {log2n} top {top}");
            assert_eq!(
                t.value(&t.to_words(&want)),
                want,
                "p {p} log2n {log2n} top {top}"
            );
        }
    }
}

#[test]
fn squarings_match_num_bigint_at_every_allowed_length() {
    let mut rng = XorShift64::new(54);
    let mut lengths = 0;
    for p in [89u32, 127, 175, 521, 1279, 4423] {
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
    // coefficients the word sizes allow, at transforms with the most bits a word. Narrow words (31
    // bits at most), then wide words at each length's largest exponent (`max_exponent`), at even and
    // odd lengths: 44 bits at 2^2 and 2^3, then 41.5, 41, 39.5, 38 and 37 on average at 2^8, 2^9,
    // 2^12, 2^15 and 2^17.
    let narrow = [(4423u32, 8u32), (86243, 12), (1_000_003, 15)];
    let wide = [2u32, 3, 8, 9, 12, 15, 17].map(|l| (mersenne::max_exponent(l) as u32, l));
    for (p, log2n) in narrow.into_iter().chain(wide) {
        let t = Ibdwt::with_log2n(p, log2n).unwrap();
        if t.word_width() != WordWidth::Narrow {
            let most = (0..t.n()).map(|j| t.bits(j)).max();
            assert_eq!(most, Some(mersenne::max_bits(log2n)), "p {p}");
        }
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let low: Vec<i64> = (0..t.n()).map(|j| -(1i64 << (t.bits(j) - 1))).collect();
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
            let low: Vec<i64> = (0..t.n()).map(|j| -(1i64 << (t.bits(j) - 1))).collect();
            let high: Vec<i64> = (0..t.n()).map(|j| (1i64 << (t.bits(j) - 1)) - 1).collect();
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
    // From 2^2 words (two points) to 2^13: two lengths for 64, 89, 127 and 86243, three for 521,
    // 1279 and 4423; the shortest for 127, 521, 1279 and 4423 has wide words (more than 31 bits).
    assert_eq!(lengths, 17, "lengths checked");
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
    assert_eq!(t.word_width(), WordWidth::Narrow);
    // 31 bits a word at 2^22 is p = 130,023,424; the bound allows 34.5 on average there, so up to
    // 144,703,488 fits 2^22 words, in 64-bit words.
    let t = Ibdwt::new(130_023_423).unwrap();
    assert_eq!((t.log2n(), t.word_width()), (22, WordWidth::Narrow));
    let t = Ibdwt::new(140_000_023).unwrap();
    assert_eq!(
        (t.log2n(), t.word_width()),
        (22, WordWidth::Medium),
        "33.4 bits a word"
    );
    let t = Ibdwt::new(142_606_336).unwrap();
    assert_eq!(
        (t.log2n(), t.word_width()),
        (22, WordWidth::Medium),
        "34 bits a word"
    );
    let t = Ibdwt::new(144_703_488).unwrap();
    assert_eq!(
        (t.log2n(), t.word_width()),
        (22, WordWidth::Medium),
        "34.5 bits a word"
    );
    assert_eq!(Ibdwt::new(144_703_489).unwrap().log2n(), 23);
    // 35.4 bits a word fits 2^20 words; the earlier rule needed 2^21.
    assert_eq!(Ibdwt::new(37_156_667).unwrap().log2n(), 20);
    assert_eq!(Ibdwt::new(300_000_000).unwrap().log2n(), 24);
    assert_eq!(
        Ibdwt::new(562_036_736).unwrap().log2n(),
        24,
        "33.5 bits a word"
    );
    assert!(
        Ibdwt::new(562_036_737).is_err(),
        "over 33.5 bits at 2^24 words"
    );
    assert!(Ibdwt::new(600_000_000).is_err(), "over 2^24 words");
    assert!(
        Ibdwt::with_log2n(521, 7).is_err(),
        "4 bits a word is under MIN_BITS"
    );
    // The proven bound (see `max_exponent`): a coefficient of at most 2^(log2n + ceil(2p/n) - 1) <=
    // 2^90, and at most MAX_WORD_BITS a word; the largest exponent meets both, one more fails one.
    let fits = |p: u64, log2n: u32| {
        let n = 1u64 << log2n;
        u64::from(log2n) + (2 * p).div_ceil(n) - 1 <= 90
            && p.div_ceil(n) <= u64::from(mersenne::MAX_WORD_BITS)
    };
    for log2n in 2..=24 {
        let p = mersenne::max_exponent(log2n);
        assert!(fits(p, log2n) && !fits(p + 1, log2n), "log2n {log2n}");
        assert_eq!(
            mersenne::max_bits(log2n),
            p.div_ceil(1 << log2n) as u32,
            "log2n {log2n}"
        );
    }
    assert_eq!((mersenne::max_bits(2), mersenne::max_bits(24)), (44, 34));
}

/// The CRT resolves every coefficient `max_exponent` allows, `|c| <= 2^90`, and its whole range
/// `-(2^30 - 1) M61 <= c < 2^30 M61`: the ends and the points around `+-2^90`.
#[test]
fn the_crt_resolves_every_coefficient_the_bound_allows() {
    let (m31, m61) = ((1i128 << 31) - 1, (1i128 << 61) - 1);
    let top = (1i128 << 30) * m61;
    let bottom = -((1i128 << 30) - 1) * m61;
    for c in [
        0,
        1,
        -1,
        1i128 << 90,
        (1i128 << 90) - 1,
        -(1i128 << 90),
        -(1i128 << 90) + 1,
        top - 1,
        bottom,
    ] {
        let (hi, lo) = mersenne::crt(c.rem_euclid(m31) as u64, c.rem_euclid(m61) as u64);
        assert_eq!(i128::from(hi) * (1i128 << 61) + i128::from(lo), c, "c {c}");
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
            assert!((-half..half).contains(&w), "p {p} word {j} = {w}");
        }
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        t.square(&mut words, &t31, &t61).unwrap();
        assert_eq!(t.value(&words), &x * &x % t.modulus(), "p {p} squared");
    }
}

/// The lengths `3 * 2^log2n` words: the exponents they take, and which of the two shapes is the
/// shortest for an exponent.
#[test]
fn three_row_lengths_follow_the_rules() {
    // The proven bound (see `max_exponent_with`): a coefficient is at most `n 2^E`, `E = ceil(2p/n) -
    // 1`, and the CRT resolves `|c| <= (2^30 - 1) M61`; at most MAX_WORD_BITS a word. Worked out here
    // from the bound itself, not from the formula `max_exponent_with` uses.
    let range = (1u128 << 30) - 1;
    let range = range * ((1u128 << 61) - 1);
    let fits = |p: u64, log2n: u32| {
        let n = 3u64 << log2n;
        let e = (2 * p).div_ceil(n) - 1;
        u128::from(n) * (1u128 << e) <= range && p.div_ceil(n) <= u64::from(mersenne::MAX_WORD_BITS)
    };
    for log2n in mersenne::log2n_range(3) {
        let p = mersenne::max_exponent_with(3, log2n);
        assert!(fits(p, log2n) && !fits(p + 1, log2n), "log2n {log2n}");
        assert_eq!(
            mersenne::max_bits_with(3, log2n),
            p.div_ceil(3 << log2n) as u32,
            "log2n {log2n}"
        );
    }
    // The ladder of 3 * 2^log2n words, next to the powers of two (18.9M, 37.2M, 73.4M, 144.7M).
    for (log2n, p) in [
        (16u32, 7_274_496u64),
        (17, 14_352_384),
        (18, 28_311_552),
        (19, 55_836_672),
        (20, 110_100_480),
        (21, 217_055_232),
        (22, 427_819_008),
    ] {
        assert_eq!(mersenne::max_exponent_with(3, log2n), p, "log2n {log2n}");
        assert!(Ibdwt::with_rows(p as u32, 3, log2n).is_ok());
        assert!(Ibdwt::with_rows(p as u32 + 1, 3, log2n).is_err());
        // 0.75 of the next power of two's exponent range, and half a bit a word more.
        let next = mersenne::max_exponent(log2n + 2);
        assert_eq!(p * 4, 3 * next + (3 << (log2n + 1)));
    }
    assert_eq!(
        mersenne::max_exponent_with(1, 20),
        mersenne::max_exponent(20)
    );
    assert_eq!(
        (
            mersenne::max_bits_with(3, 2),
            mersenne::max_bits_with(3, 22)
        ),
        (44, 34)
    );
    assert!(Ibdwt::with_rows(1_000_003, 2, 10).is_err(), "two rows");
    assert!(
        Ibdwt::with_rows(1_000_003, 3, 23).is_err(),
        "3 * 2^23 words is over 2^24"
    );
    assert!(
        Ibdwt::with_rows(521, 3, 5).is_err(),
        "5 bits a word is under MIN_BITS"
    );
    // The shortest of both shapes: the power of two where it is the shorter.
    let shape = |p: u32| {
        let t = Ibdwt::shortest(p).unwrap();
        (t.rows(), t.log2n())
    };
    assert_eq!(shape(89), (1, 2), "12 words would be 7 bits a word");
    assert_eq!(shape(756_839), (3, 13), "24,576 words against 2^15");
    assert_eq!(
        shape(37_156_667),
        (1, 20),
        "2^20 words are shorter than 3 * 2^19"
    );
    assert_eq!(shape(40_000_000), (3, 19), "2^21 words against 3 * 2^19");
    assert_eq!(shape(100_000_000), (3, 20), "2^22 words against 3 * 2^20");
    assert_eq!(shape(110_100_480), (3, 20));
    assert_eq!(
        shape(110_100_481),
        (1, 22),
        "3 * 2^21 words are longer than 2^22"
    );
    assert_eq!(shape(140_000_023), (1, 22));
    assert_eq!(shape(150_000_000), (3, 21), "2^23 words against 3 * 2^21");
    assert!(Ibdwt::shortest(63).is_err(), "below 64 bits");
    assert!(
        Ibdwt::shortest(600_000_000).is_err(),
        "over the longest lengths"
    );
    for p in [89u32, 521, 86_243, 1_257_787, 13_466_917, 72_000_007] {
        let (a, b) = (Ibdwt::new(p).unwrap(), Ibdwt::shortest(p).unwrap());
        assert!(b.n() <= a.n(), "p {p}");
        assert_eq!(b.rows() == 1, a.n() == b.n(), "p {p}");
    }
    // A power-of-two transform is unchanged: one row, `n`, `points` and `log2_points` as before.
    let t = Ibdwt::new(756_839).unwrap();
    assert_eq!(
        (t.rows(), t.n(), t.points(), t.row_points()),
        (1, 1 << 15, 1 << 14, 1 << 14)
    );
    let t = Ibdwt::with_rows(40_000_000, 3, 19).unwrap();
    assert_eq!(
        (t.rows(), t.n(), t.points(), t.row_points()),
        (3, 3 << 19, 3 << 18, 1 << 18)
    );
    assert_eq!(t.log2_points(), 18);
    assert!(t.square_unpacked(&mut vec![0; t.n()]).is_err());
}

/// The transform the GPU engine runs: three rows from 4M, where they are the shorter, the power of two
/// everywhere else (three rows are the shorter from 2.46M to 3.69M too, and slower there).
#[test]
fn the_engine_runs_three_rows_where_they_are_faster() {
    let shape = |p: u32| {
        let t = Ibdwt::fastest(p).unwrap();
        (t.rows(), t.log2n())
    };
    for p in [
        89u32, 521, 86_243, 1_257_787, 3_000_000, 3_689_999, 4_500_000, 4_830_000, 7_500_000,
        9_560_000,
    ] {
        assert_eq!(shape(p), (1, Ibdwt::new(p).unwrap().log2n()), "p {p}");
    }
    assert_eq!(
        shape(4_850_000),
        (3, 16),
        "the first exponent with three rows"
    );
    assert_eq!(shape(7_200_000), (3, 16));
    assert_eq!(shape(9_580_000), (3, 17));
    assert_eq!(shape(10_000_000), (3, 17));
    assert_eq!(shape(28_000_000), (3, 18), "wide words, a small transform");
    assert_eq!(shape(40_000_000), (3, 19));
    assert_eq!(shape(55_000_000), (3, 19), "wide words");
    assert_eq!(shape(75_000_000), (3, 20));
    assert_eq!(shape(97_000_000), (3, 20));
    assert_eq!(shape(108_000_000), (3, 20), "wide words in 3 * 2^20");
    assert_eq!(shape(150_000_000), (3, 21));
    assert_eq!(shape(200_000_000), (3, 21), "wide words in 3 * 2^21");
    assert_eq!(shape(300_000_000), (3, 22));
    assert_eq!(shape(420_000_000), (3, 22), "wide words in 3 * 2^22");
    assert_eq!(
        shape(140_000_023),
        (1, 22),
        "3 * 2^21 words are longer than 2^22"
    );
    for p in [607u32, 9689, 6_000_001, 62_000_000, 140_000_023] {
        let (a, b) = (Ibdwt::fastest(p).unwrap(), Ibdwt::shortest(p).unwrap());
        assert!(a.n() >= b.n(), "p {p}");
    }
    assert!(Ibdwt::fastest(63).is_err(), "below 64 bits");
    assert!(
        Ibdwt::fastest(600_000_000).is_err(),
        "over the longest lengths"
    );
}

#[test]
fn three_row_words_round_trip() {
    let mut rng = XorShift64::new(57);
    for (p, log2n) in [
        (127u32, 2u32),
        (521, 4),
        (1279, 5),
        (4423, 6),
        (86243, 10),
        (1_212_415, 14),
    ] {
        let t = Ibdwt::with_rows(p, 3, log2n).unwrap();
        assert_eq!(t.n(), 3 << log2n);
        let n = t.modulus();
        for _ in 0..5 {
            let x = random_below(&mut rng, &n);
            assert_eq!(t.value(&t.to_words(&x)), x, "p {p}");
        }
        // Word boundaries: start(j) = ceil(j p / n), start(n) = p, and bits sum to p.
        assert_eq!(t.start(0), 0);
        assert_eq!(t.start(t.n()), u64::from(p));
        let sum: u64 = (0..t.n()).map(|j| u64::from(t.bits(j))).sum();
        assert_eq!(sum, u64::from(p), "p {p}");
        for j in 0..t.n() {
            let (jp, nn) = (j as u128 * u128::from(p), t.n() as u128);
            assert_eq!(u128::from(t.start(j)), jp.div_ceil(nn), "p {p} word {j}");
            assert_eq!(
                u128::from(t.s(j)),
                nn * jp.div_ceil(nn) - jp,
                "p {p} word {j}"
            );
        }
        for top in [false, true] {
            let w: Vec<i64> = (0..t.n())
                .map(|j| {
                    let half = 1i64 << (t.bits(j) - 1);
                    if top { half - 1 } else { -half }
                })
                .collect();
            let m = BigInt::from(n.clone());
            let sum: BigInt = (0..t.n()).map(|j| BigInt::from(w[j]) << t.start(j)).sum();
            let want = ((sum % &m + &m) % &m).to_biguint().unwrap();
            assert_eq!(t.value(&w), want, "p {p} log2n {log2n} top {top}");
            assert_eq!(
                t.value(&t.to_words(&want)),
                want,
                "p {p} log2n {log2n} top {top}"
            );
        }
    }
}

#[test]
fn three_row_squarings_and_products_match_num_bigint() {
    let mut rng = XorShift64::new(58);
    let mut lengths = 0;
    for p in [127u32, 521, 1279, 4423, 9689, 86243] {
        let n = (BigUint::from(1u32) << p) - 1u32;
        for log2n in 2..=12 {
            let Ok(t) = Ibdwt::with_rows(p, 3, log2n) else {
                continue;
            };
            lengths += 1;
            let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
            assert_eq!(t31.forward.len(), t.row_points() / 2);
            let mut x = random_below(&mut rng, &n);
            let mut words = t.to_words(&x);
            for k in 0..4 {
                t.square(&mut words, &t31, &t61).unwrap();
                x = &x * &x % &n;
                assert_eq!(t.value(&words), x, "p {p} log2n {log2n} square {k}");
                let y = random_below(&mut rng, &n);
                t.mul(&mut words, &t.to_words(&y), &t31, &t61).unwrap();
                x = &x * &y % &n;
                assert_eq!(t.value(&words), x, "p {p} log2n {log2n} product {k}");
            }
        }
    }
    // 127: 1 length, 521: 3, 1279, 4423, 9689 and 86243: 2 each (the shortest ones have the most bits a
    // word, and wide words from 32 bits).
    assert_eq!(lengths, 12, "lengths checked");
}

/// Every word at the bottom or the top of its range, in both operands, at each length's largest
/// exponent (`max_exponent_with`): the largest convolution coefficients the bound allows, up to
/// `3 * 2^89`, which the CRT must still resolve, at even and odd `log2n` (the permutation of the three
/// points in a column depends on `2^(log2n - 1) mod 3`).
#[test]
fn three_row_products_of_extreme_words_are_exact_at_the_largest_exponent() {
    for log2n in 2..=12u32 {
        let p = mersenne::max_exponent_with(3, log2n) as u32;
        let t = Ibdwt::with_rows(p, 3, log2n).unwrap();
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let low: Vec<i64> = (0..t.n()).map(|j| -(1i64 << (t.bits(j) - 1))).collect();
        let high: Vec<i64> = (0..t.n()).map(|j| (1i64 << (t.bits(j) - 1)) - 1).collect();
        let cases = [(&low, &low), (&high, &high), (&low, &high)];
        for (k, (x, y)) in cases.into_iter().enumerate() {
            let want = t.value(x) * t.value(y) % t.modulus();
            let mut a = x.clone();
            t.mul(&mut a, y, &t31, &t61).unwrap();
            assert_eq!(t.value(&a), want, "p {p} log2n {log2n} case {k}");
        }
        let v = t.value(&low);
        let mut a = low.clone();
        t.square(&mut a, &t31, &t61).unwrap();
        assert_eq!(
            t.value(&a),
            &v * &v % t.modulus(),
            "p {p} log2n {log2n} square"
        );
    }
}

#[test]
fn three_row_prp3_gives_the_known_answers() {
    let shortest_three = |p: u32| {
        mersenne::log2n_range(3)
            .find_map(|log2n| Ibdwt::with_rows(p, 3, log2n).ok())
            .unwrap_or_else(|| panic!("no length of 3 rows for {p}"))
    };
    for p in [607u32, 1279, 2203, 2281, 3217, 4253, 4423, 9689] {
        let t = shortest_three(p);
        assert_eq!(t.rows(), 3);
        assert_eq!(
            mersenne::prp3_with(&t).unwrap(),
            BigUint::from(9u32),
            "M{p} is prime"
        );
    }
    for p in [1009u32, 2003, 4001, 9691] {
        let n = (BigUint::from(1u32) << p) - 1u32;
        let want = BigUint::from(3u32).modpow(&(BigUint::from(1u32) << p), &n);
        let got = mersenne::prp3_with(&shortest_three(p)).unwrap();
        assert_eq!(got, want, "M{p}");
        assert_ne!(got, BigUint::from(9u32), "M{p} is composite");
    }
}

/// The emulated-64-bit shader forms `start(j)` of three rows from a `u32`: `j p + n - 1` shifted
/// right by `log2n` is at most `3 p + 2` (at `j = n`), so it must stay below 2^32 at the largest
/// exponent of every length (kernel/mersenne.rs, `start`).
#[test]
fn the_three_row_exponents_keep_start_in_a_u32() {
    for log2n in mersenne::log2n_range(3) {
        let p = mersenne::max_exponent_with(3, log2n);
        assert!(3 * p + 2 < 1 << 32, "log2n {log2n}: p {p}");
    }
    // And a power of two's `p` itself fits (its start(n) = p).
    for log2n in mersenne::log2n_range(1) {
        assert!(mersenne::max_exponent(log2n) < 1 << 32, "log2n {log2n}");
    }
}

#[test]
fn every_word_width_encodes_and_decodes_its_extreme_words() {
    for (width, bits) in [
        (WordWidth::Narrow, 31u32),
        (WordWidth::Medium, 40),
        (WordWidth::Wide, 44),
    ] {
        let half = 1i64 << (bits - 1);
        let words = [
            -half,
            half - 1,
            0,
            -1,
            1,
            1 << 30,
            (1 << 30) - 1,
            -(1 << 30),
        ];
        let raw = width.encode(&words);
        assert_eq!(raw.len() as u64, width.bytes() * words.len() as u64);
        let raw: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        assert_eq!(width.decode(&raw), words, "{width:?}");
    }
    let low_half_top_bit = [1i64 << 31, -(1i64 << 31), (1 << 32) - 1, -(1 << 32)];
    let raw = WordWidth::Medium.encode(&low_half_top_bit);
    let raw: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect();
    assert_eq!(WordWidth::Medium.decode(&raw), low_half_top_bit);
}
