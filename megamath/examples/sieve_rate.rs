//! Cost and benefit of the small-prime sieve (`policy::Options::sieve`) in front of the CPU Fermat test:
//! for each bound, the share of random odd candidates it removes and the time it takes a candidate, on
//! one thread and on every core, next to the time of the Fermat test itself.
//!
//!   cargo run --release -p megamath --example sieve_rate -- [BITS] [CANDIDATES]
use megamath::executor::cpu::{factor_batch, fermat_batch};
use megamath::ntheory::sieve::SmallPrimes;
use megamath_support::{XorShift64, random_odd_modulus};
use std::time::Instant;

/// The median of five timings of `work`, in microseconds a candidate.
fn micros(candidates: usize, mut work: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..5)
        .map(|_| {
            let t = Instant::now();
            work();
            t.elapsed().as_secs_f64() * 1e6 / candidates as f64
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[2]
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut arg = |default: u32| {
        args.next()
            .map_or(default, |v| v.parse().expect("a number"))
    };
    let (bits, count) = (arg(2029), arg(16_384) as usize);
    let mut rng = XorShift64::new(42);
    let ns: Vec<_> = (0..count)
        .map(|_| random_odd_modulus(&mut rng, bits))
        .collect();
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());

    let few = &ns[..count.min(200)];
    let fermat_one = micros(few.len(), || {
        fermat_batch(few, 1);
    });
    let many = &ns[..count.min(200 * cores)];
    let fermat_all = micros(many.len(), || {
        fermat_batch(many, 0);
    });
    println!("{count} random odd {bits}-bit candidates, {cores} cores");
    println!("Fermat test: {fermat_one:.1} us on 1 thread, {fermat_all:.2} us on all");
    println!(
        "{:>9} {:>8} {:>9} {:>12} {:>14} {:>16} {:>16}",
        "bound",
        "primes",
        "removed",
        "sieve us, 1",
        "sieve us, all",
        "sieve+Fermat, 1",
        "sieve+Fermat, all"
    );
    for bound in [
        10, 30, 100, 300, 1000, 3000, 10_000, 30_000, 100_000, 300_000, 1_000_000,
    ] {
        let primes = SmallPrimes::new(bound);
        let removed = factor_batch(&primes, &ns, 0)
            .iter()
            .filter(|f| f.is_some())
            .count() as f64
            / count as f64;
        let one = micros(count, || {
            factor_batch(&primes, &ns, 1);
        });
        let all = micros(count, || {
            factor_batch(&primes, &ns, 0);
        });
        println!(
            "{bound:>9} {:>8} {:>8.2}% {one:>12.3} {all:>14.3} {:>16.1} {:>16.2}",
            primes.len(),
            removed * 100.0,
            one + (1.0 - removed) * fermat_one,
            all + (1.0 - removed) * fermat_all,
        );
    }
}
