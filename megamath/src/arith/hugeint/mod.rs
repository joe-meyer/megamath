//! Integers of any size: sign-magnitude [`HugeInt`] and the multiply that scales to a hundred million
//! decimal digits.
//!
//! The limb-level functions work on little-endian `u32` limbs like [`limbs`] (the schoolbook functions, shared with the generated per-thread kernels), and are the CPU
//! reference and fallback for the GPU multiply ([`crate::executor::gpu::hugemul`]):
//!
//! - [`mul_limbs`] picks by size: schoolbook ([`limbs::mul`]), then the `num-bigint` crate's multiply
//!   (64-bit digits, with its own Karatsuba and Toom-3), then the three-prime number-theoretic
//!   transform [`ntt::try_mul`]. [`karatsuba::mul`] is still here and is used when [`Thresholds`] ask
//!   for it, but by default it is never reached: `num-bigint` was at least 2.3 times faster at every size
//!   from 64 to 8,192 limbs. The crossovers are [`Thresholds`].
//! - [`HugeInt`] is the owned value, with conversions from and to `u32`, `u64`, `i64`, limb slices,
//!   `BigUint` and `BigInt`, and `*` through the same ladder.

pub mod check;
pub mod karatsuba;
pub mod limbs;
pub mod ntt;

use num_bigint::{BigInt, BigUint, Sign};
use std::ops::{Mul, Neg};

/// Where [`mul_limbs`] and [`crate::executor::gpu::hugemul::HugeMul::mul_auto_async`] change method,
/// in limbs of the shorter operand.
///
/// Below `karatsuba` the CPU uses schoolbook; from `karatsuba` up Karatsuba (which also uses it as
/// its recursion cut-off); from `bigint` up the `num-bigint` crate's multiply; from `ntt` up the
/// number-theoretic transform; and `mul_auto_async` uses the GPU from `gpu` up. The rungs are tried
/// from the top, so a threshold at or below the one under it skips its rung: with the defaults
/// `karatsuba` (64) is above `bigint` (20), and Karatsuba is never used. Set `bigint` above
/// `karatsuba` to bring it back.
///
/// The defaults come from `examples/hugemul_probe.rs` (`-- middle` and `-- crossover`), run in release
/// with one thread, for operands of equal length:
///
/// - `bigint` 20: schoolbook is faster up to 16 limbs and `num-bigint` from 24 (AMD Ryzen 7 5800X:
///   176 against 226 ns at 16 limbs, 359 against 299 ns at 24). Karatsuba was never clearly faster
///   than schoolbook below 96 limbs.
/// - `ntt` 262,144: `num-bigint` (with the conversion to and from `u32` limbs) was about 3 to 4.6 times
///   faster than Karatsuba with cut-off 64 from 256 to 8,192 limbs, and still beat the transform up
///   to 131,072 limbs. At 262,144 the two were within 10% in both directions (5800X: 274 ms for
///   `num-bigint`, 302 ms for the transform; Intel Xeon E5-2690 v2: 568 and 524 ms), and from 524,288
///   limbs the transform wins, by 2 to 2.3 times at 2,097,152.
/// - `gpu` 12,288: the GPU takes 2 to 3 ms per call whatever the size up to 65,536 limbs (fixed cost
///   of buffers, bind groups, waits and readback), and `num-bigint` needs that long at about 12,000
///   to 13,000 limbs (AMD Radeon RX 6700 XT on Vulkan: GPU 3.03 ms against 2.75 ms at 12,000 limbs,
///   3.08 against 3.38 at 14,000; the GPU is 3 times faster at 20,000 and 14 times at 65,536).
///   Measured on that one card only.
///
/// The GPU figures are for one adapter and the CPU figures for two CPUs; another machine's crossovers
/// differ (the `gpu` one most): rerun the probe.
///
/// On a target whose pointers are not 64 bits (wasm32, measured under Node's V8) `num-bigint` works
/// in 32-bit digits and is only 1.0 to 1.4 times faster than Karatsuba, while the transform, which
/// is `u64` arithmetic, wins from about 2,048 limbs (at 8,192 limbs: 2.9 ms for the transform, 5.5 ms
/// for `num-bigint`, 7.3 ms for Karatsuba; at 262,144: 141 ms against 914 ms). The defaults there are
/// `karatsuba` 64, `bigint` never (`usize::MAX`) and `ntt` 2,048. Only wasm32 under V8 was measured;
/// other 32-bit targets and other WebAssembly engines may differ, so rerun the probe there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thresholds {
    /// First size that uses Karatsuba (and its recursion cut-off).
    pub karatsuba: usize,
    /// First size that uses `num-bigint`'s multiply.
    pub bigint: usize,
    /// First size that uses the CPU number-theoretic transform.
    pub ntt: usize,
    /// First size that uses the GPU, where one is offered.
    pub gpu: usize,
}

impl Thresholds {
    /// The defaults where `num-bigint` has 64-bit digits (targets with 64-bit pointers).
    const WIDE_DIGITS: Thresholds = Thresholds {
        karatsuba: 64,
        bigint: 20,
        ntt: 262_144,
        gpu: 12_288,
    };

    /// The defaults where it has 32-bit digits (wasm32 and other narrower targets): see the
    /// measurements above.
    const NARROW_DIGITS: Thresholds = Thresholds {
        karatsuba: 64,
        bigint: usize::MAX,
        ntt: 2_048,
        gpu: 12_288,
    };
}

impl Default for Thresholds {
    fn default() -> Self {
        if cfg!(target_pointer_width = "64") {
            Thresholds::WIDE_DIGITS
        } else {
            Thresholds::NARROW_DIGITS
        }
    }
}

/// The product of two limb slices as `a.len() + b.len()` limbs (leading zero limbs kept), by the
/// method [`Thresholds`] chooses for their sizes.
///
/// A product too long for one transform ([`ntt::MAX_LEN`] points, products of about 3 * 10^8 decimal
/// digits per operand) is not handed to Karatsuba, which would take hours there: the longer operand
/// is split in halves until each piece fits, and the pieces' products are added. It is correct at
/// any size, and slow in proportion (`HugeInt`'s `*` takes the same route).
///
/// The method is chosen by the shorter operand only. A pair whose shorter operand is below `ntt`
/// goes to schoolbook, `num-bigint` or Karatsuba however long the other is; against one transform
/// over the whole sum of the lengths, `num-bigint` was 1.2 to 7.2 times faster for shorter operands
/// of 4,096 to 262,144 limbs against longer ones of up to 2,097,152 (`hugemul_probe -- unbalanced`,
/// one 64-bit CPU only). A pair whose shorter operand is at least `ntt` runs one transform over the
/// sum of the lengths; whether cutting the long operand into pieces as long as the short one would
/// be faster was not measured, and the GPU's fixed cost per call (see [`Thresholds`]) makes it
/// unlikely there.
pub fn mul_limbs(a: &[u32], b: &[u32], thresholds: &Thresholds) -> Vec<u32> {
    mul_limbs_within(a, b, thresholds, ntt::MAX_LEN)
}

/// [`mul_limbs`] with transforms of at most `max_len` points (at most [`ntt::MAX_LEN`]); a smaller
/// value lets the tests reach the splitting without operands of tens of millions of limbs.
fn mul_limbs_within(a: &[u32], b: &[u32], thresholds: &Thresholds, max_len: usize) -> Vec<u32> {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if short.len() >= thresholds.ntt {
        if short.len() + long.len() <= max_len + 1
            && let Ok(product) = ntt::try_mul(a, b)
        {
            return product;
        }
        // Too long for one transform: split the longer operand, multiply the halves and add.
        // Each half is shorter than `long`, so the recursion ends once the pieces fit.
        let half = long.len() / 2;
        let (low, high) = long.split_at(half);
        let mut out = vec![0u32; a.len() + b.len()];
        for (offset, piece) in [(0, low), (half, high)] {
            let product = mul_limbs_within(short, piece, thresholds, max_len);
            let fits = add_at(&mut out, offset, &product);
            assert!(fits, "the pieces' products sum to the whole product");
        }
        return out;
    }
    if short.len() >= thresholds.bigint {
        return bigint_mul(a, b);
    }
    if short.len() >= thresholds.karatsuba {
        return karatsuba::mul(a, b, thresholds.karatsuba);
    }
    limbs::mul(a, b)
}

/// The product by `num-bigint`, as `a.len() + b.len()` limbs. The conversions to and from its 64-bit
/// digits cost under 2% of the multiply's time at 256 limbs and above (measured with the probe). They
/// also copy both operands and the product, so the peak memory is several times that of the operands
/// (not measured, and not compared with the transform's buffers).
fn bigint_mul(a: &[u32], b: &[u32]) -> Vec<u32> {
    let product = BigUint::from_slice(a) * BigUint::from_slice(b);
    let mut limbs = product.to_u32_digits();
    limbs.resize(a.len() + b.len(), 0);
    limbs
}

/// `out += add << (32 * offset)`, for an `offset` inside `out`. Whether the sum fits `out`: `false` when
/// a carry leaves it, or when `add` reaches past its end with a limb that is not zero (`out` then holds
/// the sum's low limbs).
#[must_use]
pub(crate) fn add_at(out: &mut [u32], offset: usize, add: &[u32]) -> bool {
    let out = &mut out[offset..];
    let (add, past) = add.split_at(add.len().min(out.len()));
    let (low, high) = out.split_at_mut(add.len());
    let mut carry = false;
    for (o, &x) in low.iter_mut().zip(add) {
        let (sum, c1) = o.overflowing_add(x);
        let (sum, c2) = sum.overflowing_add(u32::from(carry));
        *o = sum;
        carry = c1 | c2;
    }
    for o in high {
        if !carry {
            break;
        }
        (*o, carry) = o.overflowing_add(1);
    }
    !carry && past.iter().all(|&x| x == 0)
}

/// The product of two integers given as anything that converts to a [`HugeInt`] (`u32`, `u64`, `i64`,
/// limb slices and vectors, `BigUint`, `BigInt`), by the default ladder.
pub fn mul(a: impl Into<HugeInt>, b: impl Into<HugeInt>) -> HugeInt {
    let (a, b): (HugeInt, HugeInt) = (a.into(), b.into());
    a.mul_with(&b, &Thresholds::default())
}

/// An integer of any size and sign, as a sign and a magnitude of little-endian `u32` limbs.
///
/// The magnitude has no leading zero limbs, and zero is never negative, so equal values compare
/// equal. `*` multiplies with the default [`Thresholds`]; use [`HugeInt::mul_with`] for others, or
/// [`crate::executor::gpu::hugemul::HugeMul`] to run the multiply on a GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct HugeInt {
    negative: bool,
    magnitude: Vec<u32>,
}

fn trimmed(mut limbs: Vec<u32>) -> Vec<u32> {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
    limbs
}

impl HugeInt {
    /// Zero.
    pub fn zero() -> HugeInt {
        HugeInt::default()
    }

    /// The non-negative value of `limbs` (little-endian), leading zero limbs dropped.
    pub fn from_limbs(limbs: impl Into<Vec<u32>>) -> HugeInt {
        HugeInt {
            negative: false,
            magnitude: trimmed(limbs.into()),
        }
    }

    /// The value of `limbs` read as two's complement at their own width (the top bit of the top
    /// limb is the sign), the convention of [`limbs::smul`]. An empty slice is zero.
    pub fn from_twos_complement(limbs: &[u32]) -> HugeInt {
        let negative = limbs.last().is_some_and(|t| t & 0x8000_0000 != 0);
        if !negative {
            return HugeInt::from_limbs(limbs);
        }
        let mut magnitude = limbs::neg(limbs);
        magnitude = trimmed(magnitude);
        HugeInt {
            negative: true,
            magnitude,
        }
    }

    /// The value as two's complement in exactly `width` limbs, or `None` when it does not fit
    /// (the range is `-2^(32 width - 1)` up to `2^(32 width - 1) - 1`).
    pub fn to_twos_complement(&self, width: usize) -> Option<Vec<u32>> {
        if self.magnitude.len() > width {
            return None;
        }
        let mut limbs = self.magnitude.clone();
        limbs.resize(width, 0);
        if limbs.last().is_some_and(|t| t & 0x8000_0000 != 0) {
            // Only -2^(32 width - 1) has a magnitude with the top bit set.
            let is_minimum = self.negative
                && limbs[width - 1] == 0x8000_0000
                && limbs[..width - 1].iter().all(|&l| l == 0);
            if !is_minimum {
                return None;
            }
        }
        Some(if self.negative {
            limbs::neg(&limbs)
        } else {
            limbs
        })
    }

    /// The magnitude's limbs, little-endian, without leading zero limbs (empty for zero).
    pub fn magnitude(&self) -> &[u32] {
        &self.magnitude
    }

    /// Whether the value is below zero.
    pub fn is_negative(&self) -> bool {
        self.negative
    }

    /// Whether the value is zero.
    pub fn is_zero(&self) -> bool {
        self.magnitude.is_empty()
    }

    /// The number of bits of the magnitude (0 for zero).
    pub fn bit_len(&self) -> u64 {
        match self.magnitude.last() {
            None => 0,
            Some(top) => {
                32 * (self.magnitude.len() as u64 - 1) + u64::from(32 - top.leading_zeros())
            }
        }
    }

    /// The product, by the ladder `thresholds` describes.
    pub fn mul_with(&self, other: &HugeInt, thresholds: &Thresholds) -> HugeInt {
        if self.is_zero() || other.is_zero() {
            return HugeInt::zero();
        }
        HugeInt {
            negative: self.negative != other.negative,
            magnitude: trimmed(mul_limbs(&self.magnitude, &other.magnitude, thresholds)),
        }
    }

    pub(crate) fn from_product(negative: bool, magnitude: Vec<u32>) -> HugeInt {
        let magnitude = trimmed(magnitude);
        HugeInt {
            negative: negative && !magnitude.is_empty(),
            magnitude,
        }
    }
}

impl From<u32> for HugeInt {
    fn from(v: u32) -> HugeInt {
        HugeInt::from_limbs(vec![v])
    }
}

impl From<u64> for HugeInt {
    fn from(v: u64) -> HugeInt {
        HugeInt::from_limbs(vec![v as u32, (v >> 32) as u32])
    }
}

impl From<i64> for HugeInt {
    fn from(v: i64) -> HugeInt {
        let m = HugeInt::from(v.unsigned_abs());
        HugeInt::from_product(v < 0, m.magnitude)
    }
}

impl From<&[u32]> for HugeInt {
    fn from(limbs: &[u32]) -> HugeInt {
        HugeInt::from_limbs(limbs)
    }
}

impl From<Vec<u32>> for HugeInt {
    fn from(limbs: Vec<u32>) -> HugeInt {
        HugeInt::from_limbs(limbs)
    }
}

impl From<&BigUint> for HugeInt {
    fn from(v: &BigUint) -> HugeInt {
        HugeInt::from_limbs(v.to_u32_digits())
    }
}

impl From<BigUint> for HugeInt {
    fn from(v: BigUint) -> HugeInt {
        HugeInt::from_limbs(v.to_u32_digits())
    }
}

impl From<&BigInt> for HugeInt {
    fn from(v: &BigInt) -> HugeInt {
        let (sign, digits) = v.to_u32_digits();
        HugeInt::from_product(sign == Sign::Minus, digits)
    }
}

impl From<BigInt> for HugeInt {
    fn from(v: BigInt) -> HugeInt {
        HugeInt::from(&v)
    }
}

impl From<&HugeInt> for BigInt {
    fn from(v: &HugeInt) -> BigInt {
        let sign = if v.is_zero() {
            Sign::NoSign
        } else if v.negative {
            Sign::Minus
        } else {
            Sign::Plus
        };
        BigInt::from_slice(sign, &v.magnitude)
    }
}

impl From<HugeInt> for BigInt {
    fn from(v: HugeInt) -> BigInt {
        BigInt::from(&v)
    }
}

impl Neg for HugeInt {
    type Output = HugeInt;
    fn neg(self) -> HugeInt {
        HugeInt::from_product(!self.negative, self.magnitude)
    }
}

impl Mul for &HugeInt {
    type Output = HugeInt;
    fn mul(self, rhs: &HugeInt) -> HugeInt {
        self.mul_with(rhs, &Thresholds::default())
    }
}

impl Mul for HugeInt {
    type Output = HugeInt;
    fn mul(self, rhs: HugeInt) -> HugeInt {
        &self * &rhs
    }
}

impl Mul<u32> for &HugeInt {
    type Output = HugeInt;
    fn mul(self, rhs: u32) -> HugeInt {
        self * &HugeInt::from(rhs)
    }
}

#[cfg(test)]
mod tests;
