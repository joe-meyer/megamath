//! Squaring modulo a Mersenne number `2^p - 1` with an irrational-base discrete weighted transform
//! (Crandall and Fagin, 1994) over GF(M31^2) and GF(M61^2), combined by the Chinese remainder theorem.
//! This is the CPU twin of the WGSL kernels of [`crate::kernel::mersenne`], stage for stage, and the
//! Rust form of `tools/ibdwt-model/ibdwt_model.py`.
//!
//! `x mod 2^p - 1` is `n = 2^log2n` balanced words: word `j` starts at bit `ceil(j p / n)` and holds
//! `bits(j)` bits, `-2^(bits-1) <= x_j < 2^(bits-1)`. Weighting word `j` by `2^(s_j / n)`, with
//! `s_j = n ceil(j p / n) - j p`, makes the square a cyclic convolution of length `n`; in GF(M_q) that
//! weight is a rotation by `(s_j e) mod q` bits, `e = n^-1 mod q`, because 2 has order `q` there.
//!
//! The weighted words are real (in GF(M_q), not GF(M_q^2)), so the convolution runs as a transform of
//! half the length: point `k` holds words `2k` (real part) and `2k + 1` (imaginary part), the `m = n /
//! 2` points go through a length-`m` transform, and before the pointwise step each frequency `j` is
//! combined with its mirror `m - j` ([`pair_square`], [`pair_mul`]). That works because every root of
//! unity the transform uses has power-of-two order dividing `M_q + 1`, so its conjugate is its inverse:
//! `conj(Z_(m - j))` is the transform of the conjugated points at `j`, exactly as over the complex
//! numbers. [`Ibdwt::square_unpacked`] keeps the full-length transform as a reference.
//!
//! The length is `n = rows * 2^log2n` words, `rows` 1 or 3. With three rows the `m = n / 2 = 3 * 2^k`
//! points go through a Good-Thomas split: a 3-point DFT over the points `r`, `r + 2^k`, `r + 2 * 2^k`
//! (root `c`, the cube root of unity of GF(M), which is not on the norm-1 circle), then three
//! independent transforms of `2^k` points, one per row, with the same tables as a power-of-two length.
//! The roots multiply out as `w = c rho` (`rho` of order `2^k`), so `w^(j t)` is `c^(j t) rho^(j t)`
//! with `c^(j t)` depending on `j mod 3` and `t mod 3` and `rho^(j t)` on `j mod 2^k` and `t mod
//! 2^k`; and the three points of a column `r` have `t mod 3 = (2^k i + r) mod 3`, a permutation of
//! the three that `r mod 3` picks, so no twiddle is needed between the two steps. The mirror pairing
//! survives within each row: the conjugation `x -> x^M` sends frequency `j` to `M j mod m`, and `M` is
//! 1 mod 3 and -1 mod `2^k`, so it keeps `j mod 3` and negates `j mod 2^k`. The pointwise twiddle is
//! the row's table entry times `c^(j mod 3)`. The rows' inverse transforms multiply by `2^k`, the
//! inverse 3-point DFT by 3 and the pairing by 4, so the words come out `4 m = 4 * 3 * 2^k` times too
//! large: the `4 * 2^k` is a rotation, as for a power of two, and the 3 is one real multiply by `3^-1`
//! a word. The GPU engine runs power-of-two lengths only.

use super::gfq::{Complex, M31, M61, Mersenne};
use num_bigint::{BigInt, BigUint};

/// Words per invocation of the carry stages.
pub const CARRY_CHUNK: usize = 16;
/// The fewest words: 4, two points.
pub const MIN_LOG2N: u32 = 2;
/// The most words: 2^24, so 2^23 points, and one GF(M61^2) vector (16 bytes a point) fills exactly one
/// 128 MiB storage binding.
pub const MAX_LOG2N: u32 = 24;
/// The fewest bits a word may have: with fewer, a carry may not settle within one chunk in the second
/// carry pass (at 1 and 2 bits it does not; at 8 it settles in about 4 words).
pub const MIN_BITS: u32 = 8;

/// The most bits any word may have: the GPU's wide-word arithmetic assumes a balanced word fits
/// `|d| <= 2^43`.
pub const MAX_WORD_BITS: u32 = 44;

/// The smallest exponent for which [`Ibdwt::fastest`] uses three rows. [`Ibdwt::shortest`] picks them
/// from 2.46M to 3.69M (3 * 2^15 words, 4.6% slower than the power of two at 3M on an RTX 4070
/// Laptop: at that size a squaring is about the cost of its dispatches), then from 4.85M to 7.27M
/// (3 * 2^16 words, 2 to 4% faster at 5M to 7M) and from 9.57M (3 * 2^17 and longer, 7 to 8% faster at
/// 10M); in between the power of two is the shorter. Any value from 3.69M to 4.85M gives the same
/// lengths.
pub const THREE_ROW_MIN_P: u32 = 4_000_000;

/// The largest exponent `p` a transform of `2^log2n` words takes: `(91 - log2n) 2^(log2n - 1)`, so
/// `2p / n <= 91 - log2n` (35.5 bits a word on average at 2^20, 33.5 at 2^24), and at most
/// [`MAX_WORD_BITS`] bits a word (which binds only at 2^2 and 2^3 words).
///
/// The bound is proven, not measured. Word `j` starts at bit `s_j = ceil(j p / n)` and has
/// `b_j = s_(j+1) - s_j` bits; a balanced word has `|x_j| <= 2^(b_j - 1)`. After unweighting,
/// coefficient `k` of the weighted cyclic convolution is `sum x_i x_l 2^(e_il)` over `i + l = k (mod
/// n)`, with `e_il = s_i + s_l - s_k` (less `p` when `i + l = k + n`), which is 0 or 1. So a term is at
/// most `2^E` with `E = s_(i+1) + s_(l+1) - s_k - 2` (less `p` on a wrap), and since
/// `x <= ceil(x) < x + 1`, `E < (i + 1 + l + 1 - k) p / n - p [wrap] = 2p / n`. `E` is a whole
/// number, so `E <= ceil(2p / n) - 1`, and `|c_k| <= n 2^(ceil(2p/n) - 1) <= 2^90`. The CRT ([`crt`])
/// resolves every `c` with
/// `-(2^30 - 1) M61 <= c < 2^30 M61`, which holds every `|c| <= 2^90`. The earlier rule bounded every
/// word by the largest (`|c_k| <= 2^(log2n + 2B - 1)`, `B = ceil(p / n)`) and took the CRT range as
/// `M31 M61 / 4`; bounding each term by its own pair's sizes gains half a bit a word at even `log2n`,
/// and the CRT's full range a whole bit at odd `log2n`. Packing two words a point changes none of
/// this: the coefficients are those of the same length-`n` convolution.
///
/// # Panics
///
/// If `log2n` is outside [`MIN_LOG2N`]`..=`[`MAX_LOG2N`].
pub fn max_exponent(log2n: u32) -> u64 {
    assert!(
        (MIN_LOG2N..=MAX_LOG2N).contains(&log2n),
        "length 2^{log2n} is outside 2^{MIN_LOG2N}..=2^{MAX_LOG2N}"
    );
    ((91 - u64::from(log2n)) << (log2n - 1)).min(u64::from(MAX_WORD_BITS) << log2n)
}

/// The range of `log2n` for `rows` rows: `rows * 2^log2n` words, at most `2^`[`MAX_LOG2N`] (one
/// GF(M61^2) vector fills one 128 MiB binding at 2^23 points, and 3 * 2^22 words are 100 MB of it).
pub fn log2n_range(rows: u32) -> std::ops::RangeInclusive<u32> {
    match rows {
        1 => MIN_LOG2N..=MAX_LOG2N,
        3 => MIN_LOG2N..=MAX_LOG2N - 2,
        // No lengths: an empty range.
        #[allow(clippy::reversed_empty_ranges)]
        _ => 1..=0,
    }
}

/// [`max_exponent`] for `rows * 2^log2n` words, `rows` 1 or 3. For three rows it is `(90 - log2n) 3
/// 2^(log2n - 1)`, that is `2p / n <= 90 - log2n`: 0.75 `max_exponent(log2n + 2)` plus `n / 2`, so
/// 0.75 of what the next power of two but one takes, at half a bit a word more.
///
/// The proof is [`max_exponent`]'s with one change. Every coefficient is a sum of at most `n` terms of
/// at most `2^E`, `E = ceil(2p / n) - 1`, so `|c| <= n 2^E`, and the CRT resolves `-(2^30 - 1) M61 <=
/// c < 2^30 M61` ([`crt`]). With `n` a power of two `2^k` that holds up to `k + E = 90`
/// (`2^90 < (2^30 - 1) M61 < 2^91`). With `n = 3 * 2^k` it holds up to `E = 89 - k`: `3 * 2^89` is
/// 0.75 of `2^91`, under the bound, and `3 * 2^90` is over it. So `2p / n <= 90 - k`. The terms'
/// sizes and the weights do not depend on `n` being a power of two (the weights are `2^(s_j / n)`
/// with `s_j = n ceil(j p / n) - j p`, for any `n` that `q` does not divide), and packing two words
/// a point and the three-row transform change none of the coefficients: they are those of the same
/// length-`n` convolution.
///
/// # Panics
///
/// If `rows` is not 1 or 3, or `log2n` is outside [`log2n_range`]`(rows)`.
pub fn max_exponent_with(rows: u32, log2n: u32) -> u64 {
    assert!(
        log2n_range(rows).contains(&log2n),
        "{rows} rows of 2^{log2n} words are outside the lengths this module runs"
    );
    if rows == 1 {
        return max_exponent(log2n);
    }
    let n = 3u64 << log2n;
    ((90 - u64::from(log2n)) * (n / 2)).min(u64::from(MAX_WORD_BITS) * n)
}

/// The most bits a word has at length `2^log2n` ([`max_exponent`]'s words): from 44 at 4 words down
/// to 34 at 2^24. Panics as [`max_exponent`] does.
///
/// Words of more than 31 bits are stored in five or eight bytes on the GPU ([`WordWidth`]); the CPU
/// twin always uses `i64`.
pub fn max_bits(log2n: u32) -> u32 {
    max_exponent(log2n).div_ceil(1 << log2n) as u32
}

/// [`max_bits`] for `rows * 2^log2n` words: from 44 down to 34. Panics as [`max_exponent_with`]
/// does.
pub fn max_bits_with(rows: u32, log2n: u32) -> u32 {
    max_exponent_with(rows, log2n).div_ceil(u64::from(rows) << log2n) as u32
}

/// How the GPU stores the words of a transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WordWidth {
    /// `i32` words: every word has at most 31 bits.
    Narrow,
    /// Five-byte words: some word has 32 bits or more and none has more than 40. The low 32 bits of
    /// the `n` words come first, as `u32`s, then their top bytes, four words to a `u32`
    /// ([`WordWidth::encode`]).
    Medium,
    /// 64-bit words (`i64`, or a pair of `u32` in the emulated form): some word has 41 bits or more.
    Wide,
}

impl WordWidth {
    /// Bytes a word.
    pub fn bytes(self) -> u64 {
        match self {
            WordWidth::Narrow => 4,
            WordWidth::Medium => 5,
            WordWidth::Wide => 8,
        }
    }

    /// The GPU's layout of balanced `words`, little-endian. Each must fit the width, and
    /// [`WordWidth::Medium`] needs a multiple of four of them, as every transform length is.
    pub fn encode(self, words: &[i64]) -> Vec<u8> {
        match self {
            WordWidth::Narrow => words
                .iter()
                .flat_map(|&w| (w as i32).to_le_bytes())
                .collect(),
            WordWidth::Medium => {
                assert!(words.len().is_multiple_of(4), "{} words", words.len());
                let low = words.iter().flat_map(|&w| (w as u32).to_le_bytes());
                low.chain(words.iter().map(|&w| (w >> 32) as u8)).collect()
            }
            WordWidth::Wide => words.iter().flat_map(|&w| w.to_le_bytes()).collect(),
        }
    }

    /// [`WordWidth::encode`] undone, from the `u32`s read back.
    pub fn decode(self, raw: &[u32]) -> Vec<i64> {
        match self {
            WordWidth::Narrow => raw.iter().map(|&w| i64::from(w as i32)).collect(),
            WordWidth::Medium => {
                let (low, tops) = raw.split_at(raw.len() / 5 * 4);
                low.iter()
                    .enumerate()
                    .map(|(j, &lo)| {
                        let top = (tops[j / 4] >> (8 * (j % 4))) as u8 as i8;
                        (i64::from(top) << 32) | i64::from(lo)
                    })
                    .collect()
            }
            WordWidth::Wide => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[lo, hi]| (u64::from(lo) | (u64::from(hi) << 32)) as i64)
                .collect(),
        }
    }
}

/// A transform for one exponent: its length and the layout and weights of the words. The length is
/// `rows * 2^log2n` words, `rows` 1 or 3 (the module docs have the three-row transform); the GPU
/// engine runs one row only.
#[derive(Clone, Debug)]
pub struct Ibdwt {
    p: u32,
    rows: u32,
    log2n: u32,
    /// [`Ibdwt::e`] in GF(M31) and GF(M61), computed once: every weight needs it.
    e31: u32,
    e61: u32,
}

/// Twiddle tables of one field for a transform of `2^log2` points: `w^j` and `w^-j` for `j <
/// 2^(log2 - 1)`, `w` a primitive `2^log2`-th root of unity.
pub struct Twiddles {
    /// `w^j`, for the forward transform.
    pub forward: Vec<Complex>,
    /// `w^-j`, for the inverse transform.
    pub inverse: Vec<Complex>,
}

/// `n^-1 mod q`, by Fermat (`q` is prime and `n` is not a multiple of it).
fn inverse_of_n(f: Mersenne, n: u64) -> u32 {
    let q = u64::from(f.q());
    let n = n % q;
    let mut r = 1u64;
    for _ in 0..q - 2 {
        r = r * n % q;
    }
    r as u32
}

impl Ibdwt {
    /// The shortest power-of-two transform for `2^p - 1` (`p >= 64`). The GPU engine runs
    /// [`Ibdwt::fastest`], which is this one except where three rows are faster.
    pub fn new(p: u32) -> Result<Ibdwt, String> {
        if p < 64 {
            return Err(format!("the Mersenne engine needs p >= 64, not {p}"));
        }
        (MIN_LOG2N..=MAX_LOG2N)
            .find_map(|log2n| Ibdwt::with_log2n(p, log2n).ok())
            .ok_or_else(|| {
                format!(
                    "2^{p} - 1 needs more than {} words (they take p up to {})",
                    1u64 << MAX_LOG2N,
                    max_exponent(MAX_LOG2N)
                )
            })
    }

    /// The shortest transform for `2^p - 1` (`p >= 64`) of either shape, `2^log2n` or `3 * 2^log2n`
    /// words. The two never have the same length, so there is one.
    pub fn shortest(p: u32) -> Result<Ibdwt, String> {
        let power = Ibdwt::new(p);
        let three = log2n_range(3).find_map(|log2n| Ibdwt::with_rows(p, 3, log2n).ok());
        match (power, three) {
            (Ok(a), Some(b)) => Ok(if b.n() < a.n() { b } else { a }),
            (Ok(a), None) => Ok(a),
            (Err(_), Some(b)) => Ok(b),
            (Err(e), None) => Err(e),
        }
    }

    /// The transform the GPU engine runs for `2^p - 1` (`p >= 64`): [`Ibdwt::shortest`] where three
    /// rows are measured to be faster than the power of two, else [`Ibdwt::new`]: from
    /// [`THREE_ROW_MIN_P`] up, and with the power of two where it is the shorter. On an RTX 4070 Laptop
    /// a squaring takes 2 to 21% less from 4.85M to 420M (the least at 5M to 7M and at 108M)
    /// (`docs/results/2026-12-19-mersenne-three-row-default.md`).
    pub fn fastest(p: u32) -> Result<Ibdwt, String> {
        let t = Ibdwt::shortest(p)?;
        if t.rows() == 3
            && p < THREE_ROW_MIN_P
            && let Ok(power) = Ibdwt::new(p)
        {
            return Ok(power);
        }
        Ok(t)
    }

    /// A transform of exactly `2^log2n` words, if each has at least [`MIN_BITS`] bits and `p <=`
    /// [`max_exponent`]`(log2n)`.
    pub fn with_log2n(p: u32, log2n: u32) -> Result<Ibdwt, String> {
        Ibdwt::with_rows(p, 1, log2n)
    }

    /// A transform of exactly `rows * 2^log2n` words, `rows` 1 or 3, if each has at least
    /// [`MIN_BITS`] bits and `p <=` [`max_exponent_with`]`(rows, log2n)`.
    pub fn with_rows(p: u32, rows: u32, log2n: u32) -> Result<Ibdwt, String> {
        let range = log2n_range(rows);
        if range.is_empty() {
            return Err(format!("{rows} rows: the transform has 1 or 3"));
        }
        let shape = if rows == 1 {
            format!("2^{log2n}")
        } else {
            format!("{rows} * 2^{log2n}")
        };
        if !range.contains(&log2n) {
            let at = |log2n: &u32| {
                if rows == 1 {
                    format!("2^{log2n}")
                } else {
                    format!("{rows} * 2^{log2n}")
                }
            };
            return Err(format!(
                "length {shape} is outside {}..={}",
                at(range.start()),
                at(range.end())
            ));
        }
        let n = u64::from(rows) << log2n;
        let (low, high) = (u64::from(p) / n, u64::from(p).div_ceil(n));
        let most = max_exponent_with(rows, log2n);
        if low < u64::from(MIN_BITS) || u64::from(p) > most {
            return Err(format!(
                "2^{p} - 1 in {shape} words has {low} to {high} bits a word: it needs at least \
                 {MIN_BITS}, and {shape} words take p up to {most}"
            ));
        }
        Ok(Ibdwt {
            p,
            rows,
            log2n,
            e31: inverse_of_n(M31, n),
            e61: inverse_of_n(M61, n),
        })
    }

    /// The exponent `p` of `2^p - 1`.
    pub fn p(&self) -> u32 {
        self.p
    }

    /// `log2` of the number of words in a row: of all of them in a power-of-two length.
    pub fn log2n(&self) -> u32 {
        self.log2n
    }

    /// The rows the transform splits into: 1 for a power-of-two length, 3 for three times one.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// The number of words, `rows * 2^log2n`.
    pub fn n(&self) -> usize {
        (self.rows as usize) << self.log2n
    }

    /// How the GPU stores this transform's words: the narrowest [`WordWidth`] its longest word fits.
    pub fn word_width(&self) -> WordWidth {
        match u64::from(self.p).div_ceil(self.n() as u64) {
            0..=31 => WordWidth::Narrow,
            32..=40 => WordWidth::Medium,
            _ => WordWidth::Wide,
        }
    }

    /// `log2` of the number of points in a row: two words a point, so a row of `2^log2n` words has
    /// `2^(log2n - 1)` points, and the twiddle tables ([`Ibdwt::twiddles`]) are for that many.
    pub fn log2_points(&self) -> u32 {
        self.log2n - 1
    }

    /// The number of points in a row, `2^log2_points`.
    pub fn row_points(&self) -> usize {
        1 << self.log2_points()
    }

    /// The number of transform points, `n / 2`: [`Ibdwt::rows`] rows of [`Ibdwt::row_points`].
    pub fn points(&self) -> usize {
        (self.rows as usize) << self.log2_points()
    }

    /// `2^p - 1`.
    pub fn modulus(&self) -> BigUint {
        (BigUint::from(1u32) << self.p) - 1u32
    }

    /// The first bit of word `j`: `ceil(j p / n)` (`start(n) = p`).
    pub fn start(&self, j: usize) -> u64 {
        let jp = j as u64 * u64::from(self.p);
        if self.rows == 1 {
            (jp + (1u64 << self.log2n) - 1) >> self.log2n
        } else {
            let n = self.n() as u64;
            jp.div_ceil(n)
        }
    }

    /// The bits of word `j`.
    pub fn bits(&self, j: usize) -> u32 {
        (self.start(j + 1) - self.start(j)) as u32
    }

    /// `s_j = n start(j) - j p`, in `0..n`: the weight of word `j` is `2^(s_j / n)`.
    pub fn s(&self, j: usize) -> u32 {
        (self.start(j) * self.n() as u64 - j as u64 * u64::from(self.p)) as u32
    }

    /// `e = n^-1 mod q`: in GF(M_q), `(2^e)^n = 2`.
    pub fn e(&self, f: Mersenne) -> u32 {
        // M31 and M61 are the only fields there are.
        if f == M31 { self.e31 } else { self.e61 }
    }

    /// The weight of word `j` in `f`, as a left rotation: `(s_j e) mod q`.
    pub fn weight_shift(&self, f: Mersenne, j: usize) -> u32 {
        self.s(j) % f.q() * self.e(f) % f.q()
    }

    /// The inverse weight of word `j` times `1/(2 2^log2n)`, as a left rotation: the inverse transform
    /// of `m = n / 2` points multiplies by `m`, and the pairing ([`pair_square`]) by 4. With three
    /// rows `m` has a factor 3 that is no rotation: [`Ibdwt::square`] multiplies the words by `3^-1`
    /// after this one.
    pub fn unweight_shift(&self, f: Mersenne, j: usize) -> u32 {
        self.unweight_by(f, j, self.log2n + 1)
    }

    /// The inverse weight of word `j` times `2^-log2scale`, as a left rotation.
    fn unweight_by(&self, f: Mersenne, j: usize, log2scale: u32) -> u32 {
        (2 * f.q() - self.weight_shift(f, j) - log2scale % f.q()) % f.q()
    }

    /// The twiddle tables of `f` for the packed transform of [`Ibdwt::points`] points.
    pub fn twiddles(&self, f: Mersenne) -> Twiddles {
        twiddles_of(f, self.log2_points())
    }

    /// One squaring through the full-length transform of `n` points, one word each with a zero
    /// imaginary part, as the engine ran before packing: the reference [`Ibdwt::square`] must match
    /// word for word. Builds its own twiddle tables, so it is slow; for tests.
    pub fn square_unpacked(&self, words: &mut [i64]) -> Result<(), String> {
        self.product_unpacked(words, None)
    }

    /// [`Ibdwt::mul`] through the full-length transform, as [`Ibdwt::square_unpacked`].
    pub fn mul_unpacked(&self, a: &mut [i64], b: &[i64]) -> Result<(), String> {
        self.product_unpacked(a, Some(b))
    }

    fn product_unpacked(&self, words: &mut [i64], other: Option<&[i64]>) -> Result<(), String> {
        if self.rows != 1 {
            return Err(format!(
                "the full-length reference runs power-of-two lengths, not {} * 2^{}",
                self.rows, self.log2n
            ));
        }
        let n = self.n();
        if words.len() != n || other.is_some_and(|b| b.len() != n) {
            return Err(format!("the transform has {n} words"));
        }
        let mut residues = [Vec::new(), Vec::new()];
        for (slot, f) in residues.iter_mut().zip([M31, M61]) {
            let t = twiddles_of(f, self.log2n);
            let load = |w: &[i64]| -> Vec<Complex> {
                let mut a: Vec<Complex> = w
                    .iter()
                    .enumerate()
                    .map(|(j, &d)| (f.shl(to_field(f, d), self.weight_shift(f, j)), 0))
                    .collect();
                forward(f, &mut a, &t.forward, self.log2n);
                a
            };
            let mut a = load(words);
            match other {
                None => a.iter_mut().for_each(|x| *x = f.csq(*x)),
                Some(b) => {
                    let b = load(b);
                    a.iter_mut().zip(b).for_each(|(x, y)| *x = f.cmul(*x, y));
                }
            }
            inverse(f, &mut a, &t.inverse, self.log2n);
            *slot = a
                .iter()
                .enumerate()
                .map(|(j, x)| {
                    debug_assert_eq!(x.1, 0, "the product of real words is real");
                    f.shl(x.0, self.unweight_by(f, j, self.log2n))
                })
                .collect::<Vec<u64>>();
        }
        let values: Vec<(i64, i64)> = (0..n)
            .map(|j| crt(residues[0][j], residues[1][j]))
            .collect();
        self.carry(&values, words)
    }

    /// The balanced words of `x mod 2^p - 1`.
    pub fn to_words(&self, x: &BigUint) -> Vec<i64> {
        let x = x % self.modulus();
        let limbs = x.to_u32_digits();
        let bit = |k: u64| -> i64 {
            limbs
                .get((k / 32) as usize)
                .map_or(0, |&w| i64::from((w >> (k % 32)) & 1))
        };
        let raw: Vec<i64> = (0..self.n())
            .map(|j| {
                let s = self.start(j);
                (0..u64::from(self.bits(j))).fold(0, |a, b| a | (bit(s + b) << b))
            })
            .collect();
        // An exact sequential balanced conversion: one running carry, then the final carry wraps into
        // word 0 (2^p = 1) and keeps propagating. The wrap carry is 0 or +-1 and each later word
        // either absorbs it or passes at most +-1 on, so it settles within one more cycle; the bound
        // of 2n words is never reached.
        let n = self.n();
        let mut words = vec![0; n];
        let mut carry = 0i64;
        for (j, &raw) in raw.iter().enumerate() {
            let (d, k) = split(0, raw + carry, self.bits(j));
            words[j] = d;
            carry = k;
        }
        for k in 0..2 * n {
            if carry == 0 {
                break;
            }
            let j = k % n;
            let (d, c) = split(0, words[j] + carry, self.bits(j));
            words[j] = d;
            carry = c;
        }
        debug_assert_eq!(carry, 0, "a wrap carry settles within one cycle");
        words
    }

    /// The value of balanced words, modulo `2^p - 1`.
    pub fn value(&self, words: &[i64]) -> BigUint {
        let len = (self.p as usize).div_ceil(32) + 2;
        // Any i64 word: `w << 31` has |v| < 2^94, inside an i128, and `v` spreads over the three
        // digits at `at`, `at + 1` and `at + 2` (bits 0..32, 32..64 and 64..), all inside `acc`.
        let mut acc = vec![0i128; len + 2];
        for (j, &w) in words.iter().enumerate() {
            let s = self.start(j);
            let v = i128::from(w) << (s % 32);
            let at = (s / 32) as usize;
            acc[at] += v.rem_euclid(1 << 32);
            acc[at + 1] += v.div_euclid(1 << 32).rem_euclid(1 << 32);
            acc[at + 2] += v.div_euclid(1 << 64);
        }
        let mut carry = 0i128;
        let mut digits = Vec::with_capacity(acc.len());
        for a in &acc {
            let t = a + carry;
            digits.push(t.rem_euclid(1 << 32) as u32);
            carry = t.div_euclid(1 << 32);
        }
        let n = BigInt::from(self.modulus());
        let v = BigInt::from(BigUint::new(digits)) + (BigInt::from(carry) << (32 * acc.len()));
        ((v % &n + &n) % &n).to_biguint().expect("non-negative")
    }

    /// The two carry passes, exactly as the GPU runs them: pass 1 per chunk of [`CARRY_CHUNK`] words from
    /// carry 0, then pass 2 adds the carry out of the previous chunk (the last chunk's goes to chunk 0,
    /// as `2^p = 1`). `Err` if a carry is still nonzero at the end of a chunk in pass 2.
    pub fn carry(&self, values: &[(i64, i64)], words: &mut [i64]) -> Result<(), String> {
        let n = self.n();
        if values.len() != n || words.len() != n {
            return Err(format!(
                "carry: {} values and {} words, but the transform has {n} points",
                values.len(),
                words.len()
            ));
        }
        let chunks = n.div_ceil(CARRY_CHUNK);
        let mut out = vec![0i64; chunks];
        for (c, slot) in out.iter_mut().enumerate() {
            let mut carry = 0i64;
            for j in c * CARRY_CHUNK..((c + 1) * CARRY_CHUNK).min(n) {
                let (hi, lo) = values[j];
                let (d, k) = split(hi, lo.wrapping_add(carry), self.bits(j));
                words[j] = d;
                carry = k;
            }
            *slot = carry;
        }
        for c in 0..chunks {
            let mut carry = out[(c + chunks - 1) % chunks];
            let range = c * CARRY_CHUNK..((c + 1) * CARRY_CHUNK).min(n);
            for (word, j) in words[range.clone()].iter_mut().zip(range) {
                if carry == 0 {
                    break;
                }
                let (d, k) = split(0, *word + carry, self.bits(j));
                *word = d;
                carry = k;
            }
            if carry != 0 {
                return Err(format!(
                    "a carry ran past the end of chunk {c} ({} bits a word is too few?)",
                    u64::from(self.p) / self.n() as u64
                ));
            }
        }
        Ok(())
    }

    /// One squaring modulo `2^p - 1`, in place, through the same stages as the GPU: weight and load,
    /// forward transform, square, inverse transform, unweight, CRT, the two carry passes.
    pub fn square(&self, words: &mut [i64], t31: &Twiddles, t61: &Twiddles) -> Result<(), String> {
        self.product(words, None, t31, t61)
    }

    /// One product `a <- a b mod 2^p - 1`, in place, through the same stages as the GPU's multiply:
    /// `b` weighted, loaded and forward-transformed (the GPU's `TailFwd` path), `a` the same, the
    /// pointwise product (`TailMul`), then the inverse transform, unweight, CRT and carries as in
    /// [`Ibdwt::square`]. `b` must be balanced words of this transform.
    pub fn mul(
        &self,
        a: &mut [i64],
        b: &[i64],
        t31: &Twiddles,
        t61: &Twiddles,
    ) -> Result<(), String> {
        self.product(a, Some(b), t31, t61)
    }

    /// The weighted words of `words` in `f`, two to a point (word `2k` the real part of point `k`,
    /// `2k + 1` its imaginary part), forward-transformed: each row in bit-reversed order, and with
    /// three rows after the 3-point DFT across them, so row `j3` holds the frequencies `j = j3 (mod
    /// 3)`.
    fn transformed(&self, f: Mersenne, words: &[i64], t: &Twiddles) -> Vec<Complex> {
        let weighted = |j: usize| f.shl(to_field(f, words[j]), self.weight_shift(f, j));
        let mut a: Vec<Complex> = (0..self.points())
            .map(|k| (weighted(2 * k), weighted(2 * k + 1)))
            .collect();
        if self.rows == 3 {
            self.dft3(f, &mut a, false);
        }
        for row in a.chunks_mut(self.row_points()) {
            forward(f, row, &t.forward, self.log2_points());
        }
        a
    }

    /// `1, c, c^2`, `c` the cube root of unity of `f`: the twiddle scale of each row. One row has only
    /// the first, `1`, so `c` is not looked for.
    fn cube_powers(&self, f: Mersenne) -> [u64; 3] {
        if self.rows == 1 {
            return [1; 3];
        }
        let c = f.cube_root_of_unity();
        [1, c, f.mul(c, c)]
    }

    /// The 3-point DFT across the three rows, in place, or its inverse (without the factor `1/3`).
    /// Column `r` is the points `r`, `r + R`, `r + 2 R` (`R` the points in a row), and point `i` of it
    /// has `t = (R i + r) mod 3` as its index mod 3: that, not `i`, is the position the DFT's root
    /// `c` is taken to: output `j3` is `sum_i c^(j3 t(i)) x_i`. No twiddle is wanted between this
    /// step and the rows' transforms (Good-Thomas); `r mod 3` only picks which of the three points
    /// is at which position.
    fn dft3(&self, f: Mersenne, a: &mut [Complex], back: bool) {
        let row = self.row_points();
        let powers = self.cube_powers(f);
        for r in 0..row {
            let x = [a[r], a[row + r], a[2 * row + r]];
            let slot = |i: usize| (row % 3 * i + r) % 3;
            for out in 0..3 {
                let mut acc = (0, 0);
                for (inp, v) in x.iter().enumerate() {
                    // Forward, output `out` is the frequency `j3` and input `inp` the point `i`;
                    // back, the other way round and with the root `c^-1 = c^2`.
                    let (j3, i) = if back { (inp, out) } else { (out, inp) };
                    let e = j3 * slot(i) % 3;
                    let w = powers[if back { (3 - e) % 3 } else { e }];
                    acc = f.cadd(acc, (f.mul(v.0, w), f.mul(v.1, w)));
                }
                a[out * row + r] = acc;
            }
        }
    }

    /// [`pointwise`] on every row: the same pairing of `j` with `-j` within the row, with the twiddle
    /// `c^j3 rho^j2` (the row's table entry times a real constant, `1` for one row).
    fn pointwise_rows(
        &self,
        f: Mersenne,
        a: &mut [Complex],
        b: Option<&[Complex]>,
        table: &[Complex],
    ) {
        let row = self.row_points();
        let powers = self.cube_powers(f);
        for (j3, ra) in a.chunks_mut(row).enumerate() {
            let rb = b.map(|b| &b[j3 * row..(j3 + 1) * row]);
            pointwise_scaled(f, ra, rb, table, self.log2_points(), powers[j3]);
        }
    }

    /// The inverse transform of every row, then with three rows the inverse 3-point DFT across them.
    fn inverse_rows(&self, f: Mersenne, a: &mut [Complex], table: &[Complex]) {
        for row in a.chunks_mut(self.row_points()) {
            inverse(f, row, table, self.log2_points());
        }
        if self.rows == 3 {
            self.dft3(f, a, true);
        }
    }

    /// `words <- words * other` (`other = None`: the square), through the packed transform.
    fn product(
        &self,
        words: &mut [i64],
        other: Option<&[i64]>,
        t31: &Twiddles,
        t61: &Twiddles,
    ) -> Result<(), String> {
        let (n, half) = (self.n(), self.row_points() / 2);
        let what = if other.is_some() { "mul" } else { "square" };
        if words.len() != n || other.is_some_and(|b| b.len() != n) {
            return Err(format!(
                "{what}: {} and {} words, but the transform has {n} words",
                words.len(),
                other.map_or(words.len(), <[i64]>::len)
            ));
        }
        if [t31, t61]
            .iter()
            .any(|t| t.forward.len() != half || t.inverse.len() != half)
        {
            return Err(format!("{what}: twiddle tables must have {half} entries"));
        }
        let mut residues = [Vec::new(), Vec::new()];
        for (slot, (f, t)) in residues.iter_mut().zip([(M31, t31), (M61, t61)]) {
            let mut a = self.transformed(f, words, t);
            let b = other.map(|b| self.transformed(f, b, t));
            self.pointwise_rows(f, &mut a, b.as_deref(), &t.forward);
            self.inverse_rows(f, &mut a, &t.inverse);
            // The scale left after the rotation is 1 (one row) or `3^-1` (three).
            let third = if self.rows == 3 { f.inv(3) } else { 1 };
            *slot = (0..n)
                .map(|j| {
                    let x = a[j / 2];
                    let v = f.shl(
                        if j % 2 == 0 { x.0 } else { x.1 },
                        self.unweight_shift(f, j),
                    );
                    if third == 1 { v } else { f.mul(v, third) }
                })
                .collect::<Vec<u64>>();
        }
        let values: Vec<(i64, i64)> = (0..n)
            .map(|j| crt(residues[0][j], residues[1][j]))
            .collect();
        self.carry(&values, words)
    }
}

/// The twiddle tables of `f` for a transform of `2^log2` points (`log2 >= 1`).
pub fn twiddles_of(f: Mersenne, log2: u32) -> Twiddles {
    let half = 1usize << (log2 - 1);
    let w = f.root_of_unity(log2);
    let w_inv = f.cpow(w, (1u128 << log2) - 1);
    let powers = |b: Complex| {
        let mut v = Vec::with_capacity(half);
        let mut x = (1, 0);
        for _ in 0..half {
            v.push(x);
            x = f.cmul(x, b);
        }
        v
    };
    Twiddles {
        forward: powers(w),
        inverse: powers(w_inv),
    }
}

/// `x` with its low `bits` bits reversed (`bits <= 32`; 0 for `bits = 0`).
pub fn bit_reverse(x: usize, bits: u32) -> usize {
    if bits == 0 {
        0
    } else {
        ((x as u32).reverse_bits() >> (32 - bits)) as usize
    }
}

/// `conj(a)`: the Frobenius map of GF(M^2), `re - im i`.
pub fn conj(f: Mersenne, a: Complex) -> Complex {
    (a.0, f.neg(a.1))
}

/// The pointwise step of the packed square, for the frequencies `j` and `m - j` of the packed
/// transform `Z` (`a = Z_j`, `c = Z_(m - j)`, `w` = the forward root to the power `j`): returns
/// `(4 W_j, 4 W_(m - j))`, where `W` is the packed transform of the square. With `e = a + conj(c)`
/// and `d = a - conj(c)` (twice the transforms of the even and, times `i`, the odd words),
/// `4 W_j = s + t` and `4 W_(m - j) = conj(s - t)` for `s = e^2 - w d^2` and `t = 2 e d`. When `j = m -
/// j` (`j = 0` or `m / 2`) both are the same value.
pub fn pair_square(f: Mersenne, a: Complex, c: Complex, w: Complex) -> (Complex, Complex) {
    let cc = conj(f, c);
    let (e, d) = (f.cadd(a, cc), f.csub(a, cc));
    let s = f.csub(f.csq(e), f.cmul(w, f.csq(d)));
    let ed = f.cmul(e, d);
    let t = f.cadd(ed, ed);
    (f.cadd(s, t), conj(f, f.csub(s, t)))
}

/// [`pair_square`] for a product: `x = (Z_j, Z_(m - j))` of one operand, `y` of the other. `s = e_x
/// e_y - w d_x d_y`, `t = e_x d_y + d_x e_y`.
pub fn pair_mul(
    f: Mersenne,
    x: (Complex, Complex),
    y: (Complex, Complex),
    w: Complex,
) -> (Complex, Complex) {
    let ed = |(a, c): (Complex, Complex)| {
        let cc = conj(f, c);
        (f.cadd(a, cc), f.csub(a, cc))
    };
    let ((ex, dx), (ey, dy)) = (ed(x), ed(y));
    let s = f.csub(f.cmul(ex, ey), f.cmul(w, f.cmul(dx, dy)));
    let t = f.cadd(f.cmul(ex, dy), f.cmul(dx, ey));
    (f.cadd(s, t), conj(f, f.csub(s, t)))
}

/// `w^j` from a forward table of `2^(log2m - 1)` entries, for any `j < 2^log2m`: `w^(j + m/2) =
/// -w^j`.
pub fn twiddle(f: Mersenne, table: &[Complex], j: usize) -> Complex {
    let half = table.len();
    let w = table[j & (half - 1)];
    if j >= half {
        (f.neg(w.0), f.neg(w.1))
    } else {
        w
    }
}

/// The packed pointwise step on a forward-transformed vector `a` (bit-reversed order, `2^log2m`
/// points), in place: [`pair_square`] on every pair of mirror frequencies, or [`pair_mul`] against
/// `b` (forward-transformed the same way).
pub fn pointwise(
    f: Mersenne,
    a: &mut [Complex],
    b: Option<&[Complex]>,
    table: &[Complex],
    log2m: u32,
) {
    pointwise_scaled(f, a, b, table, log2m, 1);
}

/// [`pointwise`] with every twiddle `w^j` multiplied by `scale`, a real constant (`1`: none): the
/// three-row transform's rows have the twiddle `c^j3 rho^j2`, `c^j3` the scale.
fn pointwise_scaled(
    f: Mersenne,
    a: &mut [Complex],
    b: Option<&[Complex]>,
    table: &[Complex],
    log2m: u32,
    scale: u64,
) {
    let m = a.len();
    for j in 0..m {
        let jm = (m - j) % m;
        if j > jm {
            continue;
        }
        let (pj, pm) = (bit_reverse(j, log2m), bit_reverse(jm, log2m));
        let w = twiddle(f, table, j);
        let w = if scale == 1 {
            w
        } else {
            (f.mul(w.0, scale), f.mul(w.1, scale))
        };
        let (lo, hi) = match b {
            None => pair_square(f, a[pj], a[pm], w),
            Some(b) => pair_mul(f, (a[pj], a[pm]), (b[pj], b[pm]), w),
        };
        a[pj] = lo;
        a[pm] = hi;
    }
}

/// A signed word as an element of `f`, for any `i64` (balanced words are far smaller: at most
/// [`max_bits`] bits).
pub fn to_field(f: Mersenne, d: i64) -> u64 {
    let r = f.reduce(d.unsigned_abs());
    if d >= 0 { r } else { f.neg(r) }
}

/// Decimation in frequency, natural order in, bit-reversed out (the GPU's `Dif` stages, one per
/// `log2h` from `log2n - 1` down to 0).
pub fn forward(f: Mersenne, a: &mut [Complex], table: &[Complex], log2n: u32) {
    let half = a.len() / 2;
    for log2h in (0..log2n).rev() {
        let h = 1usize << log2h;
        for i in 0..half {
            let j = i & (h - 1);
            let i0 = ((i >> log2h) << (log2h + 1)) + j;
            let i1 = i0 + h;
            let (u, v) = (a[i0], a[i1]);
            a[i0] = f.cadd(u, v);
            a[i1] = f.cmul(f.csub(u, v), table[j << (log2n - 1 - log2h)]);
        }
    }
}

/// Decimation in time, bit-reversed in, natural order out, times `n` (the GPU's `Dit` stages, one per
/// `log2h` from 0 up).
pub fn inverse(f: Mersenne, a: &mut [Complex], table: &[Complex], log2n: u32) {
    let half = a.len() / 2;
    for log2h in 0..log2n {
        let h = 1usize << log2h;
        for i in 0..half {
            let j = i & (h - 1);
            let i0 = ((i >> log2h) << (log2h + 1)) + j;
            let i1 = i0 + h;
            let u = a[i0];
            let v = f.cmul(a[i1], table[j << (log2n - 1 - log2h)]);
            a[i0] = f.cadd(u, v);
            a[i1] = f.csub(u, v);
        }
    }
}

/// `(M61 mod M31)^-1 mod M31`, for [`crt`].
pub fn crt_inverse() -> u64 {
    M31.inv(M31.reduce(M61.m()))
}

/// The `c` with `c = r31 (mod M31)`, `c = r61 (mod M61)` and `-(2^30 - 1) M61 <= c < 2^30 M61`
/// (about `|c| < 2^91`; [`max_exponent`] keeps every coefficient within `2^90`), as `(hi, lo)` with
/// `c = hi 2^61 + lo`. Garner: `c = r61 + M61 k = k 2^61 + (r61 - k)`; `k >= 2^30` means `c` is the
/// negative representative, `c - M31 M61 = (k - M31) 2^61 + (r61 - k + M31)`.
pub fn crt(r31: u64, r61: u64) -> (i64, i64) {
    let k = M31.mul(M31.sub(r31, M31.reduce(r61)), crt_inverse());
    let (k, r61, m31) = (k as i64, r61 as i64, M31.m() as i64);
    if k >= 1 << 30 {
        (k - m31, r61 - k + m31)
    } else {
        (k, r61 - k)
    }
}

/// The balanced low `bits` bits of `hi 2^61 + lo` and the carry: `(digit, carry)` with
/// `hi 2^61 + lo = digit + carry 2^bits`, `-2^(bits-1) <= digit < 2^(bits-1)`, `1 <= bits <= 60`. The
/// arithmetic wraps; the result is exact whenever the true carry fits an `i64`.
pub fn split(hi: i64, lo: i64, bits: u32) -> (i64, i64) {
    let low = lo & ((1i64 << bits) - 1);
    let digit = if low >= 1i64 << (bits - 1) {
        low - (1i64 << bits)
    } else {
        low
    };
    let carry = hi
        .wrapping_shl(61 - bits)
        .wrapping_add(lo.wrapping_sub(digit) >> bits);
    (digit, carry)
}

/// `3^(2^p) mod 2^p - 1` on the CPU: `p` squarings of 3. 9 when `2^p - 1` is a probable prime.
pub fn prp3(p: u32) -> Result<BigUint, String> {
    prp3_with(&Ibdwt::new(p)?)
}

/// [`prp3`] through a transform of the caller's choice (`t.p()` squarings).
pub fn prp3_with(t: &Ibdwt) -> Result<BigUint, String> {
    let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
    let mut words = t.to_words(&BigUint::from(3u32));
    for _ in 0..t.p() {
        t.square(&mut words, &t31, &t61)?;
    }
    Ok(t.value(&words))
}
