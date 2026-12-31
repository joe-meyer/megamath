use super::*;
use num_bigint::{BigInt, BigUint};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }
    /// Operands that stress carries (all ones, a lone top bit, alternating words) and random ones.
    fn limbs(&mut self, n: usize, kind: usize) -> Vec<u32> {
        match kind % 7 {
            0 => vec![u32::MAX; n],
            1 => {
                let mut v = vec![0; n];
                v[n - 1] = 0x8000_0000;
                v
            }
            2 => (0..n)
                .map(|i| if i % 2 == 0 { u32::MAX } else { 0 })
                .collect(),
            3 => {
                let mut v = vec![0; n];
                v[0] = 1;
                v
            }
            _ => (0..n).map(|_| self.next()).collect(),
        }
    }
}

fn big(l: &[u32]) -> BigUint {
    BigUint::from_slice(l)
}

fn expected(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut d = (big(a) * big(b)).to_u32_digits();
    d.resize(a.len() + b.len(), 0);
    d
}

/// Sizes around every boundary the methods have: powers of two and their neighbours, 1 limb against
/// many, unequal pairs.
fn size_pairs() -> Vec<(usize, usize)> {
    let mut v = vec![
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (1, 100),
        (100, 1),
        (3, 5),
        (16, 16),
        (31, 33),
        (32, 32),
        (33, 32),
        (64, 65),
        (100, 3),
        (127, 128),
        (128, 129),
        (255, 256),
        (257, 256),
        (1000, 999),
        (1024, 1024),
        (1025, 1024),
        (1025, 1025),
        (2047, 2049),
        (4096, 5000),
        (3, 4096),
    ];
    for k in 1..=10 {
        v.push((1 << k, 1 << k));
        v.push(((1 << k) + 1, 1 << k));
        v.push(((1 << k) - 1, (1 << k) - 1));
    }
    v
}

#[test]
fn ntt_matches_num_bigint_at_every_boundary_size() {
    let mut rng = Lcg(7);
    for (a, b) in size_pairs() {
        for kind in 0..7 {
            let (x, y) = (rng.limbs(a, kind), rng.limbs(b, kind / 2 + 1));
            assert_eq!(
                ntt::try_mul(&x, &y).unwrap(),
                expected(&x, &y),
                "ntt {a}x{b} kind {kind}"
            );
        }
    }
}

#[test]
fn karatsuba_matches_num_bigint_at_every_boundary_size() {
    let mut rng = Lcg(8);
    for (a, b) in size_pairs() {
        for kind in 0..7 {
            let (x, y) = (rng.limbs(a, kind), rng.limbs(b, kind / 2 + 1));
            // A small cut-off, so the recursion goes deep even on short operands.
            assert_eq!(
                karatsuba::mul(&x, &y, 4),
                expected(&x, &y),
                "karatsuba {a}x{b} kind {kind}"
            );
        }
    }
}

#[test]
fn the_ladder_matches_num_bigint_with_default_and_extreme_thresholds() {
    let mut rng = Lcg(9);
    let ladders = [
        Thresholds::default(),
        // Karatsuba all the way down, then the transform.
        Thresholds {
            karatsuba: 2,
            bigint: usize::MAX,
            ntt: 3,
            gpu: 0,
        },
        // `num-bigint` from two limbs, the transform from three.
        Thresholds {
            karatsuba: usize::MAX,
            bigint: 2,
            ntt: 3,
            gpu: 0,
        },
        // `num-bigint` alone, up to the transform's own cap; and schoolbook alone.
        Thresholds {
            karatsuba: usize::MAX,
            bigint: 1,
            ntt: usize::MAX,
            gpu: usize::MAX,
        },
        Thresholds {
            karatsuba: usize::MAX,
            bigint: usize::MAX,
            ntt: usize::MAX,
            gpu: usize::MAX,
        },
    ];
    for (a, b) in size_pairs() {
        let (x, y) = (rng.limbs(a, 6), rng.limbs(b, 5));
        for t in &ladders {
            assert_eq!(mul_limbs(&x, &y, t), expected(&x, &y), "{a}x{b} {t:?}");
        }
    }
}

#[test]
fn a_zero_operand_gives_a_zero_product_of_the_right_width() {
    assert_eq!(ntt::try_mul(&[0, 0, 0], &[5, 6]).unwrap(), vec![0; 5]);
    assert_eq!(ntt::try_mul(&[], &[5, 6]).unwrap(), vec![0; 2]);
    assert_eq!(karatsuba::mul(&[0; 70], &[1; 70], 4), vec![0; 140]);
}

#[test]
fn the_ntt_refuses_a_product_longer_than_its_largest_transform() {
    // A product longer than the largest transform is refused with the limit named; the ladder then
    // splits it (next test). (Lengths only: the refusal comes before any arithmetic.)
    let long = ntt::MAX_LEN + 1;
    let msg = ntt::check_len(long, 1).unwrap_err();
    assert!(msg.contains(&ntt::MAX_LEN.to_string()), "{msg}");
    assert!(ntt::check_len(ntt::MAX_LEN, 1).is_ok());
}

#[test]
fn a_product_too_long_for_one_transform_is_split_into_transforms_that_fit() {
    // With transforms capped at a few hundred points, operands up to ten times longer must be
    // split (both operands, when each alone is over the cap), including the carries between pieces:
    // all-ones operands carry out of every piece.
    let mut rng = Lcg(21);
    let t = Thresholds {
        karatsuba: 8,
        bigint: usize::MAX,
        ntt: 16,
        gpu: 0,
    };
    for max_len in [40, 100, 300] {
        for (a, b) in [
            (16, 16),
            (50, 50),
            (200, 40),
            (40, 200),
            (1000, 17),
            (500, 450),
        ] {
            for kind in [0, 1, 2, 4] {
                let (x, y) = (rng.limbs(a, kind), rng.limbs(b, kind + 1));
                assert_eq!(
                    mul_limbs_within(&x, &y, &t, max_len),
                    expected(&x, &y),
                    "{a}x{b} kind {kind} cap {max_len}"
                );
            }
        }
    }
}

#[test]
fn a_shifted_addition_carries_to_the_end_and_reports_what_does_not_fit() {
    let mut out = vec![5, u32::MAX, u32::MAX, u32::MAX, 7];
    assert!(add_at(&mut out, 1, &[1]));
    assert_eq!(out, [5, 0, 0, 0, 8]);
    assert!(
        add_at(&mut out, 3, &[2, 1, 0, 0]),
        "zero limbs past the end"
    );
    assert_eq!(out, [5, 0, 0, 2, 9]);
    assert!(!add_at(&mut out, 3, &[0, 0, 1]), "a limb past the end");
    assert_eq!(out, [5, 0, 0, 2, 9]);
    let mut out = vec![1, u32::MAX, u32::MAX];
    assert!(!add_at(&mut out, 1, &[1]), "a carry past the end");
    assert_eq!(out, [1, 0, 0]);
    let mut out = vec![u32::MAX; 2];
    assert!(!add_at(&mut out, 0, &[u32::MAX; 2]));
    assert_eq!(out, [u32::MAX - 1, u32::MAX]);
}

#[test]
fn both_sets_of_default_thresholds_match_num_bigint() {
    // The 32-bit-digit set is only the default on narrower targets, which CI does not run, so
    // exercise both here; and check that the default is the one for this target's pointer width.
    let mut rng = Lcg(12);
    for t in [Thresholds::WIDE_DIGITS, Thresholds::NARROW_DIGITS] {
        for (a, b) in size_pairs() {
            for kind in [0, 4, 5] {
                let (x, y) = (rng.limbs(a, kind), rng.limbs(b, kind + 1));
                assert_eq!(mul_limbs(&x, &y, &t), expected(&x, &y), "{a}x{b} {t:?}");
            }
        }
    }
    let wide = cfg!(target_pointer_width = "64");
    assert_eq!(
        Thresholds::default(),
        if wide {
            Thresholds::WIDE_DIGITS
        } else {
            Thresholds::NARROW_DIGITS
        }
    );
}

fn huge(v: &BigInt) -> HugeInt {
    HugeInt::from(v)
}

#[test]
fn hugeint_converts_and_multiplies_like_bigint() {
    let mut rng = Lcg(10);
    for t in 0..40 {
        let (a, b) = (1 + (t * 37) % 300, 1 + (t * 91) % 500);
        let (x, y) = (rng.limbs(a, t), rng.limbs(b, t + 3));
        let (bx, by) = (
            BigInt::from(big(&x)) * if t % 2 == 0 { 1 } else { -1 },
            BigInt::from(big(&y)) * if t % 3 == 0 { -1 } else { 1 },
        );
        let (hx, hy) = (huge(&bx), huge(&by));
        assert_eq!(BigInt::from(&hx), bx);
        assert_eq!(BigInt::from(&(&hx * &hy)), &bx * &by, "case {t}");
        let forced_ntt = Thresholds {
            karatsuba: 2,
            bigint: usize::MAX,
            ntt: 2,
            gpu: 0,
        };
        assert_eq!(
            BigInt::from(&hx.mul_with(&hy, &forced_ntt)),
            &bx * &by,
            "ntt case {t}"
        );
    }
}

#[test]
fn hugeint_small_types_zero_and_sign() {
    assert!(HugeInt::from(0u32).is_zero());
    assert_eq!(HugeInt::from(0u64), HugeInt::zero());
    assert_eq!(HugeInt::from(-0i64), HugeInt::zero());
    let m = HugeInt::from(i64::MIN);
    assert!(m.is_negative());
    assert_eq!(BigInt::from(&m), BigInt::from(i64::MIN));
    assert_eq!(
        BigInt::from(&(&HugeInt::from(u32::MAX) * u32::MAX)),
        BigInt::from(u64::from(u32::MAX).pow(2))
    );
    // -0 never exists: a negative times zero is zero and non-negative.
    let z = &HugeInt::from(-5i64) * &HugeInt::zero();
    assert!(!z.is_negative() && z.is_zero());
    assert_eq!((-HugeInt::zero()), HugeInt::zero());
    assert_eq!(HugeInt::from(1u64 << 40).bit_len(), 41);
    assert_eq!(HugeInt::zero().bit_len(), 0);
    // Leading zero limbs are dropped, so equal values compare equal.
    assert_eq!(HugeInt::from(vec![7, 0, 0]), HugeInt::from(7u32));
}

#[test]
fn hugeint_twos_complement_round_trips_and_matches_limbs() {
    let mut rng = Lcg(11);
    for width in [1usize, 2, 3, 8] {
        for t in 0..30 {
            let limbs = rng.limbs(width, t);
            let value = HugeInt::from_twos_complement(&limbs);
            assert_eq!(
                value.to_twos_complement(width),
                Some(limbs.clone()),
                "{limbs:x?}"
            );
        }
        // The range ends.
        let max = (BigInt::from(1) << (32 * width - 1)) - 1;
        let min = -(BigInt::from(1) << (32 * width - 1));
        assert!(huge(&max).to_twos_complement(width).is_some());
        assert!(huge(&min).to_twos_complement(width).is_some());
        assert!(huge(&(max + 1)).to_twos_complement(width).is_none());
        assert!(huge(&(min - 1)).to_twos_complement(width).is_none());
    }
    // A product of two's complement values through HugeInt equals the S1 reference at full width.
    let (x, y) = (rng.limbs(5, 6), rng.limbs(7, 6));
    let product = &HugeInt::from_twos_complement(&x) * &HugeInt::from_twos_complement(&y);
    assert_eq!(
        product.to_twos_complement(12).unwrap(),
        super::limbs::smul(&x, &y)
    );
}

#[test]
fn the_free_function_takes_every_kind_of_operand() {
    let big = BigUint::from(0xdead_beef_cafe_u64);
    let signed = BigInt::from(-123_456_789_i64);
    assert_eq!(BigInt::from(mul(7u32, 6u32)), BigInt::from(42));
    assert_eq!(
        BigInt::from(mul(u64::MAX, u64::MAX)),
        BigInt::from(u64::MAX) * BigInt::from(u64::MAX)
    );
    assert_eq!(BigInt::from(mul(-3i64, 5u32)), BigInt::from(-15));
    assert_eq!(
        BigInt::from(mul(&[u32::MAX, u32::MAX][..], vec![2u32])),
        BigInt::from((BigUint::from(1u8) << 64) - 1u8) * 2
    );
    assert_eq!(
        BigInt::from(mul(&big, &signed)),
        BigInt::from(big.clone()) * &signed
    );
    assert_eq!(
        BigInt::from(mul(signed.clone(), signed.clone())),
        &signed * &signed
    );
}
