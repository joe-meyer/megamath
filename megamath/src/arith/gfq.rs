//! Arithmetic in GF(M) and GF(M^2) for the Mersenne primes M = 2^31 - 1 and M = 2^61 - 1: the CPU
//! twin of the field code in [`crate::kernel::mersenne`].
//!
//! Reduction modulo a Mersenne prime is a mask, a shift and an add, because `2^q = 1 (mod M)`.
//! `M = 3 (mod 4)`, so `x^2 + 1` is irreducible and GF(M^2) = GF(M)\[i\] is "complex" arithmetic. Its
//! multiplicative group has order `(M - 1) 2^q`, whose largest power of two is `2^(q + 1)`: roots of
//! unity of every power-of-two order up to `2^(q + 1)` exist. Multiplying by a power of two is a
//! rotation of the `q` bits, because 2 has order `q`.

/// A Mersenne prime field GF(2^q - 1). Elements are `u64` values in `0..M`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mersenne {
    q: u32,
}

/// GF(2^31 - 1).
pub const M31: Mersenne = Mersenne { q: 31 };
/// GF(2^61 - 1).
pub const M61: Mersenne = Mersenne { q: 61 };

/// An element `re + im i` of GF(M^2), as `(re, im)`.
pub type Complex = (u64, u64);

impl Mersenne {
    /// The exponent `q` of the modulus `2^q - 1`: 31 or 61.
    pub const fn q(self) -> u32 {
        self.q
    }

    /// The modulus `2^q - 1`.
    pub const fn m(self) -> u64 {
        (1u64 << self.q) - 1
    }

    /// `a mod M` for any `a`.
    pub fn reduce(self, a: u64) -> u64 {
        let m = self.m();
        let t = (a & m) + (a >> self.q());
        let t = (t & m) + (t >> self.q());
        if t >= m { t - m } else { t }
    }

    /// `a + b`
    pub fn add(self, a: u64, b: u64) -> u64 {
        let s = a + b;
        if s >= self.m() { s - self.m() } else { s }
    }

    /// `a - b`
    pub fn sub(self, a: u64, b: u64) -> u64 {
        if a >= b { a - b } else { a + self.m() - b }
    }

    /// `-a`
    pub fn neg(self, a: u64) -> u64 {
        if a == 0 { 0 } else { self.m() - a }
    }

    /// `a b`
    pub fn mul(self, a: u64, b: u64) -> u64 {
        let t = a as u128 * b as u128;
        // t < M^2, so (t mod 2^q) + (t >> q) < 2 M: one conditional subtraction.
        let s = ((t & self.m() as u128) + (t >> self.q)) as u64;
        if s >= self.m() { s - self.m() } else { s }
    }

    /// `a 2^k`: a rotation of the `q` bits, since `2^q = 1`.
    pub fn shl(self, a: u64, k: u32) -> u64 {
        let k = k % self.q;
        if k == 0 {
            return a;
        }
        ((a << k) & self.m()) | (a >> (self.q - k))
    }

    /// `b^e`
    pub fn pow(self, mut b: u64, mut e: u64) -> u64 {
        let mut r = 1;
        while e > 0 {
            if e & 1 == 1 {
                r = self.mul(r, b);
            }
            b = self.mul(b, b);
            e >>= 1;
        }
        r
    }

    /// `a^-1` for `a != 0`.
    pub fn inv(self, a: u64) -> u64 {
        self.pow(a, self.m() - 2)
    }

    /// `a + b` in GF(M^2).
    pub fn cadd(self, a: Complex, b: Complex) -> Complex {
        (self.add(a.0, b.0), self.add(a.1, b.1))
    }

    /// `a - b` in GF(M^2).
    pub fn csub(self, a: Complex, b: Complex) -> Complex {
        (self.sub(a.0, b.0), self.sub(a.1, b.1))
    }

    /// `a b` in GF(M^2).
    pub fn cmul(self, a: Complex, b: Complex) -> Complex {
        (
            self.sub(self.mul(a.0, b.0), self.mul(a.1, b.1)),
            self.add(self.mul(a.0, b.1), self.mul(a.1, b.0)),
        )
    }

    /// `a^2` as `(re + im)(re - im) + 2 re im i`: two multiplies.
    pub fn csq(self, a: Complex) -> Complex {
        (
            self.mul(self.add(a.0, a.1), self.sub(a.0, a.1)),
            self.shl(self.mul(a.0, a.1), 1),
        )
    }

    /// `b^e` in GF(M^2).
    pub fn cpow(self, mut b: Complex, mut e: u128) -> Complex {
        let mut r = (1, 0);
        while e > 0 {
            if e & 1 == 1 {
                r = self.cmul(r, b);
            }
            b = self.cmul(b, b);
            e >>= 1;
        }
        r
    }

    /// A primitive `2^log2n`-th root of unity (`1 <= log2n <= q + 1`), always the same one: the first
    /// `z = a + i` (`a = 1, 2, ...`) whose `(M - 1) / 2`-th power has order exactly `2^(q + 1)`, squared
    /// `q + 1 - log2n` times.
    pub fn root_of_unity(self, log2n: u32) -> Complex {
        assert!(
            (1..=self.q() + 1).contains(&log2n),
            "no root of order 2^{log2n} in GF(M{}^2)",
            self.q
        );
        let generator = (1u64..)
            .map(|a| self.cpow((a, 1), u128::from((self.m() - 1) / 2)))
            .find(|&g| self.cpow(g, 1u128 << self.q) != (1, 0))
            .expect("half of all elements give a generator");
        let mut w = generator;
        for _ in log2n..self.q() + 1 {
            w = self.csq(w);
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use megamath_support::XorShift64;

    fn fields() -> [Mersenne; 2] {
        [M31, M61]
    }

    #[test]
    fn mul_and_reduce_match_u128_arithmetic() {
        let mut rng = XorShift64::new(41);
        for f in fields() {
            let m = f.m();
            for _ in 0..100_000 {
                let (a, b) = (rng.next_u64() % m, rng.next_u64() % m);
                assert_eq!(f.mul(a, b), ((a as u128 * b as u128) % m as u128) as u64);
                let r = rng.next_u64();
                assert_eq!(f.reduce(r), r % m);
                assert_eq!(f.add(a, b), ((a as u128 + b as u128) % m as u128) as u64);
                assert_eq!(
                    f.sub(a, b),
                    ((a as u128 + m as u128 - b as u128) % m as u128) as u64
                );
            }
        }
    }

    #[test]
    fn shl_is_multiplication_by_a_power_of_two() {
        let mut rng = XorShift64::new(42);
        for f in fields() {
            for _ in 0..10_000 {
                let a = rng.next_u64() % f.m();
                let k = (rng.next_u64() % 200) as u32;
                assert_eq!(f.shl(a, k), f.mul(a, f.pow(2, u64::from(k))));
            }
        }
    }

    #[test]
    fn roots_of_unity_have_exactly_their_order() {
        for f in fields() {
            for log2n in [1, 2, 3, 10, 23, f.q() + 1] {
                let w = f.root_of_unity(log2n);
                assert_eq!(
                    f.cpow(w, 1u128 << log2n),
                    (1, 0),
                    "q {} log2n {log2n}",
                    f.q()
                );
                assert_eq!(
                    f.cpow(w, 1u128 << (log2n - 1)),
                    (f.m() - 1, 0),
                    "q {} log2n {log2n}",
                    f.q()
                );
            }
        }
    }

    #[test]
    fn complex_square_is_complex_multiply_by_itself() {
        let mut rng = XorShift64::new(43);
        for f in fields() {
            for _ in 0..10_000 {
                let a = (rng.next_u64() % f.m(), rng.next_u64() % f.m());
                assert_eq!(f.csq(a), f.cmul(a, a));
                assert_eq!(f.cmul(a, (1, 0)), a);
            }
        }
    }
}
