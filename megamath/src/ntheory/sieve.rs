//! Trial division by the small odd primes: a cheap proof that most random odd numbers are composite,
//! for use in front of a probable-prime test ([`crate::policy::Options::sieve`]).

use num_bigint::BigUint;

/// Consecutive primes whose product fits in 64 bits, so one pass over a number's words tests them all.
#[derive(Clone, Debug)]
struct Group {
    product: u64,
    /// `product^-1 mod 2^64`.
    inverse: u64,
    primes: Vec<u32>,
}

/// The odd primes up to a bound, prepared for trial division.
///
/// ```
/// use megamath::ntheory::sieve::SmallPrimes;
/// use num_bigint::BigUint;
///
/// let primes = SmallPrimes::new(100);
/// assert_eq!(primes.factor(&BigUint::from(341u32)), Some(11));
/// // A small prime is not its own small factor.
/// assert_eq!(primes.factor(&BigUint::from(31u32)), None);
/// ```
#[derive(Clone, Debug)]
pub struct SmallPrimes {
    groups: Vec<Group>,
}

impl SmallPrimes {
    /// The largest bound [`SmallPrimes::new`] uses, 2^24. Trial division past it costs far more than the
    /// Fermat tests it saves at any size this crate runs them.
    pub const MAX_BOUND: u32 = 1 << 24;

    /// The odd primes `p <= bound`; none for a bound below 3. A bound above
    /// [`SmallPrimes::MAX_BOUND`] is lowered to it.
    pub fn new(bound: u32) -> SmallPrimes {
        let mut groups: Vec<Group> = Vec::new();
        for p in odd_primes(bound.min(Self::MAX_BOUND)) {
            if let Some(group) = groups.last_mut()
                && let Some(product) = group.product.checked_mul(u64::from(p))
            {
                group.product = product;
                group.primes.push(p);
            } else {
                groups.push(Group {
                    product: u64::from(p),
                    inverse: 0,
                    primes: vec![p],
                });
            }
        }
        for group in &mut groups {
            group.inverse = inverse_mod_2_64(group.product);
        }
        SmallPrimes { groups }
    }

    /// The number of primes.
    pub fn len(&self) -> usize {
        self.groups.iter().map(|g| g.primes.len()).sum()
    }

    /// Whether there are no primes (a bound below 3).
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// Passes over a number's words that [`SmallPrimes::factor`] makes when it finds no factor.
    pub(crate) fn passes(&self) -> usize {
        self.groups.len()
    }

    /// The smallest of these primes that divides `n` and is not `n` itself. `Some` therefore proves an
    /// `n >= 1` composite, and a small prime is never reported as having a factor. The prime 2 is not
    /// among them: an even `n` is only tested for odd factors.
    pub fn factor(&self, n: &BigUint) -> Option<u32> {
        let words = n.to_u64_digits();
        let own = match words[..] {
            [word] => word,
            _ => 0,
        };
        self.groups.iter().find_map(|group| {
            let rest = scaled_remainder(&words, group);
            group
                .primes
                .iter()
                .copied()
                .find(|&p| rest.is_multiple_of(u64::from(p)) && u64::from(p) != own)
        })
    }
}

/// A value `c <= m` with `c * 2^(64 k) = -n (mod m)`, where `n` is the number with the `k` little-endian
/// `words` and `m` is `group.product`. `2^64` is a unit modulo every odd `p`, so a prime `p` of the group
/// divides `n` exactly when it divides `c`.
///
/// This is Hensel (right-to-left) division, two multiplies a word and no division. With `c` the value so
/// far and `s = word - c + 2^64 borrow`, the quotient digit `q = s / m mod 2^64` gives
/// `q m = high 2^64 + s`, so `word - c + (high + borrow) 2^64 = q m` is a multiple of `m`: the next `c` is
/// `high + borrow`. `q < 2^64` keeps `high` below `m`, so the next `c` is at most `m` and cannot overflow.
fn scaled_remainder(words: &[u64], group: &Group) -> u64 {
    words.iter().fold(0u64, |c, &word| {
        let (s, borrow) = word.overflowing_sub(c);
        let q = s.wrapping_mul(group.inverse);
        let high = ((u128::from(q) * u128::from(group.product)) >> 64) as u64;
        high + u64::from(borrow)
    })
}

/// `m^-1 mod 2^64` for odd `m`, by Newton's iteration: `m` is its own inverse modulo 8, and each step
/// doubles the number of correct low bits (3, 6, 12, 24, 48, 96).
fn inverse_mod_2_64(m: u64) -> u64 {
    (0..5).fold(m, |x, _| {
        x.wrapping_mul(2u64.wrapping_sub(m.wrapping_mul(x)))
    })
}

/// The odd primes up to `bound`, ascending (the sieve of Eratosthenes over the odd numbers: entry `i`
/// stands for `2 i + 1`). The squares are taken in 64 bits: `usize` has 32 on wasm32.
fn odd_primes(bound: u32) -> Vec<u32> {
    let mut composite = vec![false; (bound as usize).div_ceil(2)];
    let mut primes = Vec::new();
    for i in 1..composite.len() {
        if composite[i] {
            continue;
        }
        let p = 2 * i as u32 + 1;
        primes.push(p);
        let square = u64::from(p) * u64::from(p);
        if square <= u64::from(bound) {
            for multiple in ((square / 2) as usize..composite.len()).step_by(p as usize) {
                composite[multiple] = true;
            }
        }
    }
    primes
}

#[cfg(test)]
mod tests {
    use super::*;
    use megamath_support::{XorShift64, random_bits, random_odd_modulus};

    /// The smallest odd prime factor of `n` at most `bound` and other than `n`, by plain division.
    fn by_division(n: &BigUint, bound: u32) -> Option<u32> {
        (3..=bound).step_by(2).find(|&d| {
            (n % d) == BigUint::ZERO
                && n != &BigUint::from(d)
                && (3..)
                    .step_by(2)
                    .take_while(|e| e * e <= d)
                    .all(|e| d % e != 0)
        })
    }

    #[test]
    fn the_primes_are_the_odd_primes_up_to_and_including_the_bound() {
        assert_eq!(odd_primes(31), [3, 5, 7, 11, 13, 17, 19, 23, 29, 31]);
        assert_eq!(odd_primes(30), [3, 5, 7, 11, 13, 17, 19, 23, 29]);
        for bound in 0..3 {
            assert!(SmallPrimes::new(bound).is_empty(), "{bound}");
        }
        assert_eq!(SmallPrimes::new(3).len(), 1);
        assert_eq!(
            SmallPrimes::new(1_000_000).len(),
            78_498 - 1,
            "pi(10^6) - 1"
        );
    }

    #[test]
    fn a_bound_above_the_maximum_is_lowered_to_it() {
        let most = SmallPrimes::new(SmallPrimes::MAX_BOUND).len();
        assert_eq!(most, 1_077_871 - 1, "pi(2^24) - 1");
        assert_eq!(SmallPrimes::new(u32::MAX).len(), most);
    }

    #[test]
    fn the_inverse_is_exact_for_every_group() {
        for group in &SmallPrimes::new(100_000).groups {
            assert_eq!(group.product.wrapping_mul(group.inverse), 1);
            let product: u128 = group.primes.iter().map(|&p| u128::from(p)).product();
            assert_eq!(product, u128::from(group.product));
        }
    }

    #[test]
    fn every_small_number_gets_the_factor_plain_division_finds() {
        for bound in [3, 5, 7, 52, 53, 59, 100, 1000] {
            let primes = SmallPrimes::new(bound);
            for n in 0u32..4000 {
                let n = BigUint::from(n);
                assert_eq!(
                    primes.factor(&n),
                    by_division(&n, bound),
                    "{n}, bound {bound}"
                );
            }
        }
    }

    #[test]
    fn random_and_boundary_numbers_get_the_factor_plain_division_finds() {
        let bound = 1000;
        let primes = SmallPrimes::new(bound);
        let mut rng = XorShift64::new(42);
        let mut ns: Vec<BigUint> = Vec::new();
        for bits in [33, 63, 64, 65, 127, 128, 129, 1019, 2029] {
            ns.extend((0..60).map(|_| random_odd_modulus(&mut rng, bits)));
            let power = BigUint::from(1u32) << bits;
            ns.extend((0u32..40).flat_map(|d| [&power - d, &power + d]));
        }
        for n in &ns {
            assert_eq!(primes.factor(n), by_division(n, bound), "{n:x}");
        }
    }

    #[test]
    fn words_that_drive_the_borrow_to_its_limits_get_the_right_answer() {
        let primes = SmallPrimes::new(200);
        let edges = [0, 1, 2, u64::MAX - 1, u64::MAX, 1 << 63];
        let mut values = edges.to_vec();
        for group in &primes.groups {
            values.extend([group.product - 1, group.product, group.product + 1]);
        }
        for &a in &values {
            for &b in &values {
                for &c in &edges {
                    let n = BigUint::from(a)
                        + (BigUint::from(b) << 64u32)
                        + (BigUint::from(c) << 128u32);
                    assert_eq!(primes.factor(&n), by_division(&n, 200), "{n:x}");
                }
            }
        }
    }

    #[test]
    fn every_prime_up_to_the_bound_is_found_and_the_next_one_is_not() {
        let primes = SmallPrimes::new(1000);
        let mut rng = XorShift64::new(7);
        let mersenne_prime = (BigUint::from(1u32) << 521u32) - 1u32;
        for p in odd_primes(1000) {
            assert_eq!(primes.factor(&(&mersenne_prime * p)), Some(p));
            let any = random_bits(&mut rng, 700) * p;
            assert!(primes.factor(&any).is_some_and(|q| q <= p));
        }
        assert_eq!(primes.factor(&(&mersenne_prime * 1009u32)), None);
        assert_eq!(primes.factor(&mersenne_prime), None);
    }

    #[test]
    fn small_primes_and_their_squares_at_the_bound() {
        let primes = SmallPrimes::new(97);
        for p in odd_primes(97) {
            assert_eq!(primes.factor(&BigUint::from(p)), None, "{p} is prime");
            assert_eq!(primes.factor(&BigUint::from(p * p)), Some(p), "{p}^2");
        }
        let above = BigUint::from(101u32 * 101);
        assert_eq!(primes.factor(&above), None, "101 is above the bound");
    }
}
