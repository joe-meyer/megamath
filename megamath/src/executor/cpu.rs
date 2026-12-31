//! The CPU executor: batches of base-2 Fermat tests, and of trial divisions, spread over worker threads.
//!
//! Native builds split a batch over up to `threads` workers (`0` means every core). A browser
//! build has one thread and spawning one traps there (issue #48), so on wasm32 every batch runs
//! inline on the caller.

use crate::ntheory::modexp::{fermat_base2, fermat_base2_gec};
use crate::ntheory::sieve::SmallPrimes;
use crate::verdict::Verdict;
use num_bigint::BigUint;

/// Whether this build runs everything on the calling thread (wasm32 has no threads to spawn).
const SINGLE_THREADED: bool = cfg!(target_arch = "wasm32");

/// Workers for `len` numbers when `threads` were asked for (`0` = `available`, the machine's core
/// count): never more than there are numbers, never fewer than one.
fn worker_count(len: usize, threads: usize, available: usize) -> usize {
    let threads = if threads == 0 { available } else { threads };
    threads.min(len).max(1)
}

/// The workers to use for a batch of `len` numbers on this build.
pub(crate) fn workers_for(len: usize, threads: usize) -> usize {
    if SINGLE_THREADED {
        1
    } else {
        let available = std::thread::available_parallelism().map_or(1, |n| n.get());
        worker_count(len, threads, available)
    }
}

/// `f` over every `n`, in order, on `workers_for(ns.len(), threads)` workers; `init` only fills
/// the output before the workers overwrite it.
pub(crate) fn map_batch<T: Send + Clone>(
    ns: &[BigUint],
    threads: usize,
    init: T,
    f: impl Fn(&BigUint) -> T + Sync,
) -> Vec<T> {
    let workers = workers_for(ns.len(), threads);
    if workers == 1 {
        return ns.iter().map(f).collect();
    }
    let per = ns.len().div_ceil(workers).max(1);
    let mut out = vec![init; ns.len()];
    let f = &f;
    std::thread::scope(|s| {
        for (chunk_in, chunk_out) in ns.chunks(per).zip(out.chunks_mut(per)) {
            s.spawn(move || {
                for (n, o) in chunk_in.iter().zip(chunk_out.iter_mut()) {
                    *o = f(n);
                }
            });
        }
    });
    out
}

/// Verdicts for every `n`, in order: [`Verdict::ProbablePrime`] or [`Verdict::Composite`] (this
/// unchecked path never answers [`Verdict::Retest`]). `threads == 0` uses all cores.
pub fn fermat_batch(ns: &[BigUint], threads: usize) -> Vec<Verdict> {
    map_batch(ns, threads, Verdict::Composite, |n| {
        Verdict::from_prp(fermat_base2(n))
    })
}

/// [`fermat_base2_gec`] for every `n`, in order, with the threading of [`fermat_batch`]
/// (`threads == 0` uses all cores).
pub fn fermat_batch_gec(ns: &[BigUint], threads: usize) -> Vec<Verdict> {
    map_batch(ns, threads, Verdict::Composite, fermat_base2_gec)
}

/// A batch of trial divisions with at most this many word passes in all runs on the calling thread:
/// starting the workers would take longer than the work.
const INLINE_PASSES: usize = 1 << 13;

/// [`SmallPrimes::factor`] for every `n`, in order, with the threading of [`fermat_batch`]
/// (`threads == 0` uses all cores), except that a small batch runs on the calling thread.
pub fn factor_batch(primes: &SmallPrimes, ns: &[BigUint], threads: usize) -> Vec<Option<u32>> {
    if primes.is_empty() {
        return vec![None; ns.len()];
    }
    let threads = if ns.len().saturating_mul(primes.passes()) <= INLINE_PASSES {
        1
    } else {
        threads
    };
    map_batch(ns, threads, None, |n| primes.factor(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_worker_count_is_bounded_by_the_numbers_and_never_zero() {
        assert_eq!(worker_count(100, 4, 16), 4, "an explicit count wins");
        assert_eq!(worker_count(100, 0, 16), 16, "0 means every core");
        assert_eq!(worker_count(3, 0, 16), 3, "never more workers than numbers");
        assert_eq!(worker_count(3, 8, 16), 3);
        assert_eq!(
            worker_count(0, 4, 16),
            1,
            "an empty batch still has one (idle) worker"
        );
        assert_eq!(
            worker_count(100, 0, 0),
            1,
            "a machine reporting no cores gets one"
        );
    }

    #[test]
    fn a_single_threaded_build_never_asks_for_more_than_one_worker() {
        if SINGLE_THREADED {
            for (len, threads) in [(0, 0), (1, 0), (100, 0), (100, 8)] {
                assert_eq!(
                    workers_for(len, threads),
                    1,
                    "{len} numbers, {threads} threads"
                );
            }
        } else {
            assert_eq!(
                workers_for(100, 3),
                3,
                "an explicit count is honoured natively"
            );
        }
    }

    #[test]
    fn the_batch_functions_agree_with_the_scalar_ones_at_any_worker_count() {
        let ns: Vec<BigUint> = (3u32..120).step_by(2).map(BigUint::from).collect();
        for threads in [0usize, 1, 2, 7, 1000] {
            let plain: Vec<Verdict> = ns
                .iter()
                .map(|n| Verdict::from_prp(fermat_base2(n)))
                .collect();
            assert_eq!(
                fermat_batch(&ns, threads),
                plain,
                "plain, {threads} threads"
            );
            let checked: Vec<Verdict> = ns.iter().map(fermat_base2_gec).collect();
            assert_eq!(
                fermat_batch_gec(&ns, threads),
                checked,
                "checked, {threads} threads"
            );
        }
        assert!(fermat_batch(&[], 4).is_empty());
    }

    #[test]
    fn the_factor_batch_agrees_with_the_scalar_one_on_either_side_of_the_inline_limit() {
        let primes = SmallPrimes::new(1000);
        let limit = INLINE_PASSES / primes.passes();
        assert_eq!(
            factor_batch(&SmallPrimes::new(0), &[9u32.into()], 0),
            [None]
        );
        for len in [0, 1, limit, limit + 1, 3 * limit] {
            let ns: Vec<BigUint> = (0..len as u32).map(|i| BigUint::from(2 * i + 3)).collect();
            let want: Vec<Option<u32>> = ns.iter().map(|n| primes.factor(n)).collect();
            for threads in [0usize, 1, 3] {
                assert_eq!(
                    factor_batch(&primes, &ns, threads),
                    want,
                    "{len} numbers, {threads} threads"
                );
            }
        }
    }
}
