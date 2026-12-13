//! Squaring modulo a Mersenne number `2^p - 1` with an irrational-base discrete weighted transform
//! (Crandall and Fagin, 1994) over GF(M31^2) and GF(M61^2), combined by the Chinese remainder theorem.
//! This is the CPU twin of the WGSL kernels of [`crate::kernel::mersenne`], stage for stage, and the
//! Rust form of `tools/ibdwt-model/ibdwt_model.py`.
//!
//! `x mod 2^p - 1` is `n = 2^log2n` balanced words: word `j` starts at bit `ceil(j p / n)` and holds
//! `bits(j)` bits, `-2^(bits-1) <= x_j < 2^(bits-1)`. Weighting word `j` by `2^(s_j / n)`, with
//! `s_j = n ceil(j p / n) - j p`, makes the square a cyclic convolution of length `n`; in GF(M_q) that
//! weight is a rotation by `(s_j e) mod q` bits, `e = n^-1 mod q`, because 2 has order `q` there.

use super::gfq::{Complex, M31, M61, Mersenne};
use num_bigint::{BigInt, BigUint};

/// Words per invocation of the carry stages.
pub const CARRY_CHUNK: usize = 16;
/// The shortest transform.
pub const MIN_LOG2N: u32 = 2;
/// The longest transform: 2^23 points, so one GF(M61^2) vector (16 bytes a point) fills exactly one
/// 128 MiB storage binding.
pub const MAX_LOG2N: u32 = 23;
/// The fewest bits a word may have: with fewer, a carry may not settle within one chunk in the second
/// carry pass (at 1 and 2 bits it does not; at 8 it settles in about 4 words).
pub const MIN_BITS: u32 = 8;

/// The most bits a word may have at length `2^log2n`. The weights add up to a factor of 2, so a
/// convolution coefficient is at most about `n 2^(2 bits - 1)`; the first term of the formula keeps that
/// below 2^89, under `M31 M61 / 4` (about 2^90), the range the CRT resolves. The second term, 31 bits,
/// keeps words `i32`s so that [`split`] is exact, and is the binding limit for every `log2n <= 23`:
/// there the bound is at most `2^23 2^61 = 2^84`, far under 2^90.
pub fn max_bits(log2n: u32) -> u32 {
    ((90 - log2n) / 2).min(31)
}

/// A transform for one exponent: its length and the layout and weights of the words.
#[derive(Clone, Debug)]
pub struct Ibdwt {
    p: u32,
    log2n: u32,
    /// [`Ibdwt::e`] in GF(M31) and GF(M61), computed once: every weight needs it.
    e31: u32,
    e61: u32,
}

/// Twiddle tables of one field: `w^j` and `w^-j` for `j < n / 2`, `w` a primitive `n`-th root of unity.
pub struct Twiddles {
    /// `w^j`, for the forward transform.
    pub forward: Vec<Complex>,
    /// `w^-j`, for the inverse transform.
    pub inverse: Vec<Complex>,
}

/// `2^-log2n mod q`, by Fermat (`q` is prime).
fn inverse_of_n(f: Mersenne, log2n: u32) -> u32 {
    let q = u64::from(f.q());
    let two_n = (0..log2n).fold(1u64, |a, _| a * 2 % q);
    let mut r = 1u64;
    for _ in 0..q - 2 {
        r = r * two_n % q;
    }
    r as u32
}

impl Ibdwt {
    /// The shortest transform for `2^p - 1` (`p >= 64`).
    pub fn new(p: u32) -> Result<Ibdwt, String> {
        if p < 64 {
            return Err(format!("the Mersenne engine needs p >= 64, not {p}"));
        }
        (MIN_LOG2N..=MAX_LOG2N)
            .find_map(|log2n| Ibdwt::with_log2n(p, log2n).ok())
            .ok_or_else(|| {
                format!(
                    "2^{p} - 1 needs more than {} words of {} bits",
                    1u64 << MAX_LOG2N,
                    max_bits(MAX_LOG2N)
                )
            })
    }

    /// A transform of exactly `2^log2n` points, if its words have `MIN_BITS..=max_bits(log2n)` bits.
    pub fn with_log2n(p: u32, log2n: u32) -> Result<Ibdwt, String> {
        if !(MIN_LOG2N..=MAX_LOG2N).contains(&log2n) {
            return Err(format!(
                "length 2^{log2n} is outside 2^{MIN_LOG2N}..=2^{MAX_LOG2N}"
            ));
        }
        let n = 1u64 << log2n;
        let (low, high) = (u64::from(p) / n, u64::from(p).div_ceil(n));
        if low < u64::from(MIN_BITS) || high > u64::from(max_bits(log2n)) {
            return Err(format!(
                "2^{p} - 1 in 2^{log2n} words has {low} to {high} bits a word, outside {MIN_BITS}..={}",
                max_bits(log2n)
            ));
        }
        Ok(Ibdwt {
            p,
            log2n,
            e31: inverse_of_n(M31, log2n),
            e61: inverse_of_n(M61, log2n),
        })
    }

    /// The exponent `p` of `2^p - 1`.
    pub fn p(&self) -> u32 {
        self.p
    }

    /// `log2` of the number of words.
    pub fn log2n(&self) -> u32 {
        self.log2n
    }

    /// The number of words.
    pub fn n(&self) -> usize {
        1 << self.log2n
    }

    /// `2^p - 1`.
    pub fn modulus(&self) -> BigUint {
        (BigUint::from(1u32) << self.p) - 1u32
    }

    /// The first bit of word `j`: `ceil(j p / n)` (`start(n) = p`).
    pub fn start(&self, j: usize) -> u64 {
        (j as u64 * u64::from(self.p) + (1u64 << self.log2n) - 1) >> self.log2n
    }

    /// The bits of word `j`.
    pub fn bits(&self, j: usize) -> u32 {
        (self.start(j + 1) - self.start(j)) as u32
    }

    /// `s_j = n start(j) - j p`, in `0..n`: the weight of word `j` is `2^(s_j / n)`.
    pub fn s(&self, j: usize) -> u32 {
        ((self.start(j) << self.log2n) - j as u64 * u64::from(self.p)) as u32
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

    /// The inverse weight of word `j` times `1/n`, as a left rotation.
    pub fn unweight_shift(&self, f: Mersenne, j: usize) -> u32 {
        (2 * f.q() - self.weight_shift(f, j) - self.log2n % f.q()) % f.q()
    }

    /// The twiddle tables of `f` for this length.
    pub fn twiddles(&self, f: Mersenne) -> Twiddles {
        let half = self.n() / 2;
        let w = f.root_of_unity(self.log2n);
        let w_inv = f.cpow(w, (1u128 << self.log2n) - 1);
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

    /// The balanced words of `x mod 2^p - 1`.
    pub fn to_words(&self, x: &BigUint) -> Vec<i32> {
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
            let (d, c) = split(0, i64::from(words[j]) + carry, self.bits(j));
            words[j] = d;
            carry = c;
        }
        debug_assert_eq!(carry, 0, "a wrap carry settles within one cycle");
        words
    }

    /// The value of balanced words, modulo `2^p - 1`.
    pub fn value(&self, words: &[i32]) -> BigUint {
        let len = (self.p as usize).div_ceil(32) + 2;
        let mut acc = vec![0i64; len + 1];
        for (j, &w) in words.iter().enumerate() {
            let s = self.start(j);
            let v = i64::from(w) << (s % 32);
            acc[(s / 32) as usize] += v.rem_euclid(1 << 32);
            acc[(s / 32) as usize + 1] += v.div_euclid(1 << 32);
        }
        let mut carry = 0i64;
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
    pub fn carry(&self, values: &[(i64, i64)], words: &mut [i32]) -> Result<(), String> {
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
                let (d, k) = split(0, i64::from(*word) + carry, self.bits(j));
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
    pub fn square(&self, words: &mut [i32], t31: &Twiddles, t61: &Twiddles) -> Result<(), String> {
        self.product(words, None, t31, t61)
    }

    /// One product `a <- a b mod 2^p - 1`, in place, through the same stages as the GPU's multiply:
    /// `b` weighted, loaded and forward-transformed (the GPU's `TailFwd` path), `a` the same, the
    /// pointwise product (`TailMul`), then the inverse transform, unweight, CRT and carries as in
    /// [`Ibdwt::square`]. `b` must be balanced words of this transform.
    pub fn mul(
        &self,
        a: &mut [i32],
        b: &[i32],
        t31: &Twiddles,
        t61: &Twiddles,
    ) -> Result<(), String> {
        self.product(a, Some(b), t31, t61)
    }

    /// The weighted field vector of `words` in `f`, forward-transformed (bit-reversed order).
    fn transformed(&self, f: Mersenne, words: &[i32], t: &Twiddles) -> Vec<Complex> {
        let mut a: Vec<Complex> = words
            .iter()
            .enumerate()
            .map(|(j, &d)| (f.shl(to_field(f, d), self.weight_shift(f, j)), 0))
            .collect();
        forward(f, &mut a, &t.forward, self.log2n);
        a
    }

    /// `words <- words * other` (`other = None`: the square), through the transform.
    fn product(
        &self,
        words: &mut [i32],
        other: Option<&[i32]>,
        t31: &Twiddles,
        t61: &Twiddles,
    ) -> Result<(), String> {
        let (n, half) = (self.n(), self.n() / 2);
        let what = if other.is_some() { "mul" } else { "square" };
        if words.len() != n || other.is_some_and(|b| b.len() != n) {
            return Err(format!(
                "{what}: {} and {} words, but the transform has {n} points",
                words.len(),
                other.map_or(words.len(), <[i32]>::len)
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
            match other {
                None => a.iter_mut().for_each(|x| *x = f.csq(*x)),
                Some(b) => {
                    let b = self.transformed(f, b, t);
                    a.iter_mut().zip(b).for_each(|(x, y)| *x = f.cmul(*x, y));
                }
            }
            inverse(f, &mut a, &t.inverse, self.log2n);
            *slot = a
                .iter()
                .enumerate()
                .map(|(j, x)| {
                    debug_assert_eq!(x.1, 0, "the product of real words is real");
                    f.shl(x.0, self.unweight_shift(f, j))
                })
                .collect::<Vec<u64>>();
        }
        let values: Vec<(i64, i64)> = (0..n)
            .map(|j| crt(residues[0][j], residues[1][j]))
            .collect();
        self.carry(&values, words)
    }
}

/// A balanced word as an element of `f`.
pub fn to_field(f: Mersenne, d: i32) -> u64 {
    if d >= 0 {
        d as u64
    } else {
        f.m() - u64::from(d.unsigned_abs())
    }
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

/// The `c` with `c = r31 (mod M31)`, `c = r61 (mod M61)` and `|c| < M31 M61 / 4`, as `(hi, lo)` with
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
/// `hi 2^61 + lo = digit + carry 2^bits`, `-2^(bits-1) <= digit < 2^(bits-1)`, `1 <= bits <= 31`. The
/// arithmetic wraps; the result is exact whenever the true carry fits an `i64`.
pub fn split(hi: i64, lo: i64, bits: u32) -> (i32, i64) {
    let low = lo & ((1i64 << bits) - 1);
    let digit = if low >= 1i64 << (bits - 1) {
        low - (1i64 << bits)
    } else {
        low
    };
    let carry = hi
        .wrapping_shl(61 - bits)
        .wrapping_add(lo.wrapping_sub(digit) >> bits);
    (digit as i32, carry)
}

/// `3^(2^p) mod 2^p - 1` on the CPU: `p` squarings of 3. 9 when `2^p - 1` is a probable prime.
pub fn prp3(p: u32) -> Result<BigUint, String> {
    let t = Ibdwt::new(p)?;
    let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
    let mut words = t.to_words(&BigUint::from(3u32));
    for _ in 0..p {
        t.square(&mut words, &t31, &t61)?;
    }
    Ok(t.value(&words))
}
