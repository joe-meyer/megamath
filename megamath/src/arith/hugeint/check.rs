//! A cheap check of a product computed elsewhere (on a GPU, say): `(a mod m)(b mod m) = (a b) mod m`
//! for `m = 2^64 - 1` and `m = 2^61 - 1`. Both residues take one linear pass over the limbs, against
//! the `n log n` multiply they check.
//!
//! A wrong product passes only if its error is a multiple of both moduli, whose product is about
//! 2^125: random corruption essentially never is. The two moduli are unrelated to the transform's
//! primes, so an error from a faulty reconstruction (a multiple of one of those primes) is caught too.

/// `2^64 - 1`. As `2^64 = 1` modulo it, a number's residue is the sum of its 64-bit words.
const M64: u64 = u64::MAX;
/// `2^61 - 1`. As `2^61 = 1` modulo it, multiplying by `2^32` is a rotation of 61 bits.
const M61: u64 = (1 << 61) - 1;

/// `limbs` (least significant first) modulo `2^64 - 1`, in `0..2^64 - 1`.
pub fn residue_m64(limbs: &[u32]) -> u64 {
    // Each 64-bit word is below 2^64 and there are at most 2^63 of them, so the sum fits a u128.
    let sum: u128 = limbs
        .chunks(2)
        .map(|w| u128::from(w[0]) | (u128::from(*w.get(1).unwrap_or(&0)) << 32))
        .sum();
    // Fold 2^64 = 1 until the value is below 2^64, then 2^64 - 1 is 0.
    let mut v = sum;
    while v >> 64 != 0 {
        v = (v & u128::from(M64)) + (v >> 64);
    }
    let v = v as u64;
    if v == M64 { 0 } else { v }
}

/// `limbs` (least significant first) modulo `2^61 - 1`, in `0..2^61 - 1`.
pub fn residue_m61(limbs: &[u32]) -> u64 {
    // Horner from the top: r <- r 2^32 + limb. For r < 2^61, r 2^32 mod 2^61 - 1 is r rotated left by
    // 32 within 61 bits; adding a limb keeps the sum below 2^62, and one fold and one subtraction
    // bring it back below 2^61 - 1.
    let mut r = 0u64;
    for &l in limbs.iter().rev() {
        let rot = ((r << 32) & M61) | (r >> 29);
        let s = rot + u64::from(l);
        let s = (s & M61) + (s >> 61);
        r = if s >= M61 { s - M61 } else { s };
    }
    r
}

/// `x y mod m` for `x, y < m < 2^64`.
fn mul_mod(x: u64, y: u64, m: u64) -> u64 {
    (u128::from(x) * u128::from(y) % u128::from(m)) as u64
}

/// Whether `product` agrees with `a b` modulo `2^64 - 1` and `2^61 - 1` (all least significant limb
/// first; leading zero limbs anywhere are fine). `true` for a right product; `false` means `product`
/// is certainly not `a b`.
pub fn product_residues_agree(a: &[u32], b: &[u32], product: &[u32]) -> bool {
    [(residue_m64 as fn(&[u32]) -> u64, M64), (residue_m61, M61)]
        .into_iter()
        .all(|(residue, m)| mul_mod(residue(a), residue(b), m) == residue(product))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigUint;

    fn big(limbs: &[u32]) -> BigUint {
        BigUint::new(limbs.to_vec())
    }

    fn rng(seed: &mut u64) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed as u32
    }

    #[test]
    fn residues_match_num_bigint() {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let cases: Vec<Vec<u32>> = vec![
            vec![],
            vec![0],
            vec![u32::MAX; 2],
            vec![u32::MAX; 3],
            vec![u32::MAX; 1001],
            vec![0, 0, 0, 1],
            (0..777).map(|_| rng(&mut seed)).collect(),
        ];
        for limbs in &cases {
            let v = big(limbs);
            assert_eq!(
                BigUint::from(residue_m64(limbs)),
                &v % M64,
                "{} limbs",
                limbs.len()
            );
            assert_eq!(
                BigUint::from(residue_m61(limbs)),
                &v % M61,
                "{} limbs",
                limbs.len()
            );
        }
    }

    #[test]
    fn a_right_product_agrees_and_a_wrong_one_does_not() {
        let mut seed = 12345;
        for (la, lb) in [(1, 1), (3, 5), (64, 64), (500, 37)] {
            let a: Vec<u32> = (0..la).map(|_| rng(&mut seed)).collect();
            let b: Vec<u32> = (0..lb).map(|_| rng(&mut seed)).collect();
            let mut p = (big(&a) * big(&b)).to_u32_digits();
            p.resize(la + lb, 0);
            assert!(product_residues_agree(&a, &b, &p), "{la} x {lb}");
            // One flipped bit anywhere, one limb off by one, the top limb changed: all caught.
            for k in [0, p.len() / 2, p.len() - 1] {
                for bit in [0, 17, 31] {
                    let mut q = p.clone();
                    q[k] ^= 1 << bit;
                    assert!(
                        !product_residues_agree(&a, &b, &q),
                        "{la} x {lb}: limb {k} bit {bit}"
                    );
                }
            }
            // An error that is a multiple of one modulus only is caught by the other.
            for m in [M64, M61] {
                let wrong = big(&p) + BigUint::from(m);
                let mut q = wrong.to_u32_digits();
                q.resize(q.len().max(p.len()), 0);
                assert!(!product_residues_agree(&a, &b, &q), "{la} x {lb}: + {m}");
            }
        }
    }
}
