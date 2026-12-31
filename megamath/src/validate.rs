//! Checking a GPU kernel configuration against known answers before it is trusted.
//!
//! [`self_test`] runs a configuration on the device in both modes the engine uses (chained
//! Montgomery squarings, and the Fermat ladder) and compares every result with a CPU reference.
//! The tuner self-tests its winner, and the engine self-tests a retargeted kernel, before either
//! is used.

use crate::executor::cpu;
use crate::executor::gpu::runner::Runner;
use crate::executor::gpu::{Batch, Gpu, Mode};
use crate::kernel::KernelConfig;
use crate::reference::{XorShift64, fermat_base2, random_odd_modulus, random_values};
use num_bigint::BigUint;
use num_traits::{One, Zero};

/// Self-tests need random moduli that are sometimes prime and sometimes not, which requires room
/// for them: a 2-bit modulus has exactly one value and 8-bit ones are mostly prime or tiny.
pub const MIN_SELF_TEST_BITS: u32 = 32;

/// Fermat-test inputs of one bit length with their reference verdicts: 14 random odd numbers, 3
/// probable primes, and the all-ones number. Deterministic (fixed seed per length). Building it
/// costs a CPU prime search (natively on every core), so build it once and pass it to every
/// [`self_test_with`] of that length.
///
/// Every verdict comes from `num-bigint`'s `modpow`, which shares no code with the kernels or the CPU
/// backend. The CPU backend only picks which numbers to ask it about: a number that backend calls
/// a probable prime is used only when the reference agrees.
#[derive(Clone, Debug)]
pub struct KnownAnswers {
    bits: u32,
    ns: Vec<BigUint>,
    expect: Vec<bool>,
    /// Number of leading entries (the random numbers and the probable primes) whose verdicts
    /// count towards the "not vacuous" check; the trailing all-ones number's verdict is not
    /// assumed.
    counted: usize,
}

fn small_primes() -> Vec<u32> {
    (3..1000u32)
        .filter(|p| (2..*p).take_while(|d| d * d <= *p).all(|d| p % d != 0))
        .collect()
}

/// The next `want` random odd `bits`-bit numbers from `rng` that no prime of `sieve` divides and that
/// `quick` calls probable primes, in the order they are drawn. `quick` answers a batch of numbers at a
/// time; `batch` is how many.
fn next_probable_primes(
    rng: &mut XorShift64,
    bits: u32,
    want: usize,
    batch: usize,
    quick: impl Fn(&[BigUint]) -> Vec<bool>,
) -> Vec<BigUint> {
    let sieve = small_primes();
    let mut found = Vec::with_capacity(want);
    loop {
        let mut drawn = Vec::with_capacity(batch);
        while drawn.len() < batch {
            let n = random_odd_modulus(rng, bits);
            if !sieve.iter().any(|&p| (&n % p).is_zero()) {
                drawn.push(n);
            }
        }
        let passes = quick(&drawn);
        for (n, passes) in drawn.into_iter().zip(passes) {
            if passes {
                found.push(n);
                if found.len() == want {
                    return found;
                }
            }
        }
    }
}

fn too_small(bits: u32) -> String {
    format!(
        "the self-test needs at least {MIN_SELF_TEST_BITS}-bit numbers, got {bits} (tune a limb class at tune::class_bits)"
    )
}

impl KnownAnswers {
    /// The known answers for `bits`-bit numbers. `Err` below [`MIN_SELF_TEST_BITS`], where the
    /// search for probable primes would not end.
    pub fn for_bits(bits: u32) -> Result<KnownAnswers, String> {
        if bits < MIN_SELF_TEST_BITS {
            return Err(too_small(bits));
        }
        let mut rng = XorShift64::new(0xFE12_3A5E ^ u64::from(bits));
        let mut ns: Vec<BigUint> = (0..14)
            .map(|_| random_odd_modulus(&mut rng, bits))
            .collect();
        ns.extend(next_probable_primes(
            &mut rng,
            bits,
            3,
            cpu::workers_for(usize::MAX, 0),
            |ns| {
                let quick = cpu::fermat_batch(ns, 0);
                quick.into_iter().map(|v| v.passes()).collect()
            },
        ));
        let counted = ns.len();
        ns.push((BigUint::one() << bits) - 1u32);
        let expect = cpu::map_batch(&ns, 0, false, fermat_base2);
        if expect[counted - 3..counted].contains(&false) {
            return Err(format!(
                "the CPU backend called a {bits}-bit number a probable prime that the reference calls composite"
            ));
        }
        Ok(KnownAnswers {
            bits,
            ns,
            expect,
            counted,
        })
    }

    /// The bit length every number has.
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// The numbers, in test order.
    pub fn numbers(&self) -> &[BigUint] {
        &self.ns
    }

    /// The reference base-2 Fermat verdict of each number (`true`: probable prime).
    pub fn expected(&self) -> &[bool] {
        &self.expect
    }
}

/// Checks `cfg` on this adapter against the CPU references: chained Montgomery squarings against
/// the reference chain, then Fermat verdicts for `bits`-bit numbers against `num-bigint`'s `modpow`.
/// Errors start with the configuration (`{cfg:?}: ...`). Builds the [`KnownAnswers`] for `bits`;
/// use [`self_test_with`] to self-test several configurations at one length.
pub async fn self_test(gpu: &Gpu, cfg: KernelConfig, bits: u32) -> Result<(), String> {
    check(gpu, cfg, bits).await.map_err(|e| named(&cfg, e))
}

/// [`self_test`] whose errors do not start with the configuration, for a caller that reports the
/// configuration itself.
pub(crate) async fn check(gpu: &Gpu, cfg: KernelConfig, bits: u32) -> Result<(), String> {
    precheck(gpu, &cfg, bits)?;
    run_checks(gpu, cfg, &KnownAnswers::for_bits(bits)?).await
}

/// [`self_test`] with known answers built by the caller.
pub async fn self_test_with(
    gpu: &Gpu,
    cfg: KernelConfig,
    answers: &KnownAnswers,
) -> Result<(), String> {
    let checked = async {
        precheck(gpu, &cfg, answers.bits)?;
        run_checks(gpu, cfg, answers).await
    };
    checked.await.map_err(|e| named(&cfg, e))
}

/// `e` with the configuration it is about in front.
pub(crate) fn named(cfg: &KernelConfig, e: String) -> String {
    format!("{cfg:?}: {e}")
}

/// The cheap refusals, in the order the self-test has always applied them.
fn precheck(gpu: &Gpu, cfg: &KernelConfig, bits: u32) -> Result<(), String> {
    cfg.validate()?;
    gpu.check_health()?;
    if bits < MIN_SELF_TEST_BITS {
        return Err(too_small(bits));
    }
    if cfg.r_bits() < bits + 4 {
        return Err(format!(
            "{} limbs are too few for {bits}-bit numbers (need R > 16n)",
            cfg.limbs
        ));
    }
    Ok(())
}

async fn run_checks(gpu: &Gpu, cfg: KernelConfig, answers: &KnownAnswers) -> Result<(), String> {
    let limbs = cfg.limbs as usize;
    let scheme = cfg.scheme;

    // (a) squaring mode: R > 4n moduli, plus the all-ones modulus.
    let bits_sq = cfg.r_bits() - 3;
    let mut values = random_values(24, bits_sq, 0x5EED_0001);
    let all_ones = (BigUint::one() << bits_sq) - 1u32;
    values.push((all_ones.clone(), &all_ones - 1u32));
    let squarings = 3;
    let batch = Batch::from_values_cfg(&values, &cfg);
    let kernel = gpu.kernel_async(cfg, Mode::Squaring).await?;
    let result = kernel
        .run_squarings_async(gpu, &batch, squarings, 1)
        .await?;
    for (i, (n, x0)) in values.iter().enumerate() {
        let got_limbs = &result.x[i * limbs..(i + 1) * limbs];
        if !scheme.normalised(got_limbs) {
            return Err(format!("squaring instance {i}: limbs are not normalised"));
        }
        let got = scheme.unpack(got_limbs);
        if got >= n * 2u32 {
            return Err(format!("squaring instance {i}: result is not below 2n"));
        }
        if &got % n != scheme.chain(n, x0, squarings, limbs) {
            return Err(format!("squaring instance {i}: wrong value"));
        }
    }

    // (b) Fermat ladder: composites, probable primes and the all-ones number, in several chunks.
    let mut runner = Runner::new_async(gpu, cfg, answers.bits, 8).await?;
    let verdicts = runner.fermat_async(gpu, &answers.ns).await?;
    for (i, (got, want)) in verdicts.iter().zip(&answers.expect).enumerate() {
        let got = got.passes();
        if got != *want {
            return Err(format!(
                "Fermat candidate {i}: GPU says {got}, CPU says {want}"
            ));
        }
    }
    let counted = &verdicts[..answers.counted];
    if !counted.iter().any(|v| v.passes()) || counted.iter().all(|v| v.passes()) {
        return Err("self-test is vacuous".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prime_search_draws_the_same_numbers_whatever_the_batch() {
        for bits in [32u32, 200] {
            let search = |batch| {
                let quick = |ns: &[BigUint]| ns.iter().map(fermat_base2).collect();
                next_probable_primes(&mut XorShift64::new(77), bits, 3, batch, quick)
            };
            let one_by_one = search(1);
            assert_eq!(one_by_one.len(), 3);
            assert!(one_by_one.iter().all(fermat_base2));
            for batch in [2, 7, 64] {
                assert_eq!(search(batch), one_by_one, "{bits} bits, batches of {batch}");
            }
        }
    }
}
