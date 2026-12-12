//! Times the multiply methods against each other: CPU schoolbook, CPU Karatsuba, the CPU transform and
//! the GPU transform, for operands of 2^k limbs each. Prints the best of a few runs per cell; the
//! crossovers in `arith::hugeint::Thresholds` come from a run of this on one machine.
//!
//!   cargo run --release -p megamath --example hugemul_probe
//!   MEGAMATH_ADAPTER=llvmpipe MEGAMATH_BACKEND=Vulkan cargo run --release -p megamath --example hugemul_probe
//!
//! With the argument `middle` it instead times only the CPU methods at 64..=8192 limbs, against
//! `num-bigint` and throwaway 64-bit-limb prototypes (no GPU needed):
//!
//!   cargo run --release -p megamath --example hugemul_probe -- middle
//!
//! With `unbalanced` it times `num-bigint` against one transform for a short operand against a much
//! longer one (the ladder picks by the shorter operand only).
//!
//!   cargo run --release -p megamath --example hugemul_probe -- unbalanced
//!
//! With `crossover` it times where the ladder's rungs meet: schoolbook against `num-bigint` below 96
//! limbs, and the GPU against `num-bigint` and the CPU transform from 4,096 to 65,536 limbs.
//!
//!   cargo run --release -p megamath --example hugemul_probe -- crossover
//!
//! With `split` it splits the GPU multiply's time at operands of 2^k limbs each: the wall time of
//! `mul_limbs_async` (upload, the three primes with a wait after each, readback), the GPU time of
//! its dispatches replayed back to back with no waits (`chain`), and the same dispatches with every
//! workgroup returning at once (`idle`: what the launches alone cost). Medians in microseconds.
//!
//!   cargo run --release -p megamath --example hugemul_probe -- split

#[path = "../tests/common/gpu_env.rs"]
mod gpu_env;

use megamath::arith::hugeint::limbs::mul as schoolbook;
use megamath::arith::hugeint::{karatsuba, ntt};
use megamath::executor::gpu::hugemul::HugeMul;
use std::time::Instant;

fn limbs(n: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 32) as u32
        })
        .collect()
}

/// The best time in milliseconds of `f` over runs that total at least `budget` seconds (at least 2).
fn best_ms(budget: f64, mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    let (start, mut runs) = (Instant::now(), 0);
    while runs < 2 || start.elapsed().as_secs_f64() < budget {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        runs += 1;
        if runs >= 200 {
            break;
        }
    }
    best
}

// ---- The "middle band" comparison: would a 64-bit-limb base case help the CPU methods? ----------------
//
// Throwaway prototypes that live only here: a portable (`u128`, no ADX assembly) u64 schoolbook and a
// u64 Karatsuba over it, and `num-bigint` as the outside yardstick. Operands arrive as `u32` limbs, so
// the u64 and `num-bigint` columns are timed twice: the multiply alone, and with the conversion in and
// out of `u32` limbs that the library's `HugeInt` would pay.

fn to_u64(x: &[u32]) -> Vec<u64> {
    x.chunks(2)
        .map(|c| u64::from(c[0]) | c.get(1).map_or(0, |&h| u64::from(h) << 32))
        .collect()
}

fn to_u32(x: &[u64], len: usize) -> Vec<u32> {
    let mut v: Vec<u32> = x
        .iter()
        .flat_map(|&w| [w as u32, (w >> 32) as u32])
        .collect();
    v.resize(len, 0);
    v
}

/// Schoolbook product of two u64-limb numbers: `a.len() + b.len()` limbs.
fn school64(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &ai) in a.iter().enumerate() {
        let mut carry = 0u64;
        for (j, &bj) in b.iter().enumerate() {
            let t = u128::from(ai) * u128::from(bj) + u128::from(out[i + j]) + u128::from(carry);
            out[i + j] = t as u64;
            carry = (t >> 64) as u64;
        }
        out[i + b.len()] = carry;
    }
    out
}

/// `out[at..] += src`, carrying; `src`'s top limbs must not reach past `out` unless they are zero.
fn add_at64(out: &mut [u64], at: usize, src: &[u64]) {
    let mut carry = false;
    for (i, &s) in src.iter().enumerate() {
        if at + i >= out.len() {
            assert!(s == 0 && !carry, "add_at64 overflow");
            continue;
        }
        let (x, c1) = out[at + i].overflowing_add(s);
        let (x, c2) = x.overflowing_add(u64::from(carry));
        out[at + i] = x;
        carry = c1 || c2;
    }
    let mut k = at + src.len();
    while carry {
        let (x, c) = out[k].overflowing_add(1);
        out[k] = x;
        carry = c;
        k += 1;
    }
}

fn sub_at64(out: &mut [u64], src: &[u64]) {
    let mut borrow = false;
    for (i, o) in out.iter_mut().enumerate() {
        let s = src.get(i).copied().unwrap_or(0);
        if i >= src.len() && !borrow {
            break;
        }
        let (x, b1) = o.overflowing_sub(s);
        let (x, b2) = x.overflowing_sub(u64::from(borrow));
        *o = x;
        borrow = b1 || b2;
    }
    assert!(!borrow, "sub_at64 underflow");
}

/// Karatsuba over equal-length u64 operands (the probe only needs equal lengths), cut-off in u64 limbs.
fn kara64(a: &[u64], b: &[u64], cutoff: usize) -> Vec<u64> {
    let n = a.len();
    debug_assert!(b.len() == n && cutoff >= 4);
    if n <= cutoff {
        return school64(a, b);
    }
    let h = n.div_ceil(2);
    let (a0, a1) = a.split_at(h);
    let (b0, b1) = b.split_at(h);
    let z0 = kara64(a0, b0, cutoff);
    let z2 = kara64(a1, b1, cutoff);
    let widen = |lo: &[u64], hi: &[u64]| {
        let mut s = lo.to_vec();
        s.push(0);
        add_at64(&mut s, 0, hi);
        s
    };
    let (sa, sb) = (widen(a0, a1), widen(b0, b1));
    let mut z1 = kara64(&sa, &sb, cutoff);
    sub_at64(&mut z1, &z0);
    sub_at64(&mut z1, &z2);
    let mut out = vec![0u64; 2 * n];
    add_at64(&mut out, 0, &z0);
    add_at64(&mut out, 2 * h, &z2);
    add_at64(&mut out, h, &z1);
    out
}

fn mul64(a: &[u32], b: &[u32], cutoff: usize) -> Vec<u32> {
    let n = a.len().max(b.len()).div_ceil(2);
    let (mut wa, mut wb) = (to_u64(a), to_u64(b));
    wa.resize(n, 0);
    wb.resize(n, 0);
    to_u32(&kara64(&wa, &wb, cutoff), a.len() + b.len())
}

fn bigint_mul(a: &[u32], b: &[u32]) -> Vec<u32> {
    let p = num_bigint::BigUint::from_slice(a) * num_bigint::BigUint::from_slice(b);
    let mut v = p.to_u32_digits();
    v.resize(a.len() + b.len(), 0);
    v
}

/// 64..=8192 limbs each, every column checked against `num-bigint` before it is timed.
fn middle_band() {
    println!(
        "middle band (u32 limbs each); u64 columns are portable u128 code, no ADX; \"+conv\" includes the \
         conversion to and from u32 limbs"
    );
    println!(
        "limbs | school32 | kara32/64 | cpu ntt | bigint | bigint+conv | school64 | kara64/c16 | kara64/c32 | kara64/c64 | kara64/c32 +conv"
    );
    for k in 6..=13 {
        let n = 1usize << k;
        let (a, b) = (limbs(n, 1), limbs(n, 2));
        let want = bigint_mul(&a, &b);
        assert_eq!(want, schoolbook(&a, &b), "u32 schoolbook {n}");
        assert_eq!(want, mul64(&a, &b, 16), "kara64 c16 {n}");
        assert_eq!(want, mul64(&a, &b, 32), "kara64 c32 {n}");
        assert_eq!(want, mul64(&a, &b, 64), "kara64 c64 {n}");
        // Also unequal-top cases: odd limb counts and all-ones carries.
        let ones = vec![u32::MAX; n + 1];
        assert_eq!(
            bigint_mul(&ones, &ones),
            mul64(&ones, &ones, 16),
            "ones {n}"
        );
        let (ba, bb) = (
            num_bigint::BigUint::from_slice(&a),
            num_bigint::BigUint::from_slice(&b),
        );
        let (wa, wb) = (to_u64(&a), to_u64(&b));
        let t = |f: &mut dyn FnMut()| best_ms(0.3, f);
        let school32 = (k <= 12).then(|| t(&mut || drop(schoolbook(&a, &b))));
        let kara32 = t(&mut || drop(karatsuba::mul(&a, &b, 64)));
        let cpu_ntt = t(&mut || drop(ntt::try_mul(&a, &b).unwrap()));
        let big = t(&mut || drop(&ba * &bb));
        let big_conv = t(&mut || drop(bigint_mul(&a, &b)));
        let s64 = (k <= 12).then(|| t(&mut || drop(school64(&wa, &wb))));
        let k16 = t(&mut || drop(kara64(&wa, &wb, 16)));
        let k32 = t(&mut || drop(kara64(&wa, &wb, 32)));
        let k64 = t(&mut || drop(kara64(&wa, &wb, 64)));
        let k32c = t(&mut || drop(mul64(&a, &b, 32)));
        let cell = |v: Option<f64>| v.map_or("-".to_string(), |ms| format!("{ms:.3}"));
        println!(
            "{n:>5} | {:>8} | {kara32:>9.3} | {cpu_ntt:>7.3} | {big:>6.3} | {big_conv:>11.3} | {:>8} | {k16:>10.3} | {k32:>10.3} | {k64:>10.3} | {k32c:>16.3}",
            cell(school32),
            cell(s64)
        );
    }
    // Where does `num-bigint` stop beating the CPU transform? (Both include nothing but the multiply and,
    // for `num-bigint`, the conversion to and from u32 limbs.)
    println!("limbs | cpu ntt ms | bigint+conv ms | kara32/64 ms");
    for k in 13..=21 {
        let n = 1usize << k;
        let (a, b) = (limbs(n, 1), limbs(n, 2));
        assert_eq!(bigint_mul(&a, &b), ntt::try_mul(&a, &b).unwrap(), "{n}");
        let cpu_ntt = best_ms(0.3, || drop(ntt::try_mul(&a, &b).unwrap()));
        let big = best_ms(0.3, || drop(bigint_mul(&a, &b)));
        let kara = (k <= 17).then(|| best_ms(0.3, || drop(karatsuba::mul(&a, &b, 64))));
        println!(
            "{n:>7} | {cpu_ntt:>10.3} | {big:>14.3} | {}",
            kara.map_or("-".to_string(), |ms| format!("{ms:.3}"))
        );
    }
}

/// Where the ladder's rungs meet: schoolbook against `num-bigint` below 64 limbs, and the GPU against
/// `num-bigint` and the CPU transform between 2^12 and 2^15 limbs (sizes that are not powers of two
/// too, since the GPU's transform length jumps at each power of two).
fn crossovers() {
    println!("small: limbs | school32 | bigint+conv | kara32/64   (ns per multiply)");
    for n in [2usize, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 96] {
        let (a, b) = (limbs(n, 1), limbs(n, 2));
        assert_eq!(bigint_mul(&a, &b), schoolbook(&a, &b), "{n}");
        // These take nanoseconds: time a batch of 1000 multiplies in ms; x 1e3 is ns per multiply.
        let batch = |f: &dyn Fn()| best_ms(0.2, || (0..1000).for_each(|_| f())) * 1e3;
        let school = batch(&|| drop(schoolbook(&a, &b)));
        let big = batch(&|| drop(bigint_mul(&a, &b)));
        let kara = batch(&|| drop(karatsuba::mul(&a, &b, 64)));
        println!("{n:>5} | {school:>9.0} | {big:>11.0} | {kara:>9.0}");
    }
    let gpu = gpu_env::open().ok();
    let gpu_mul = gpu.as_ref().and_then(|g| {
        pollster::block_on(HugeMul::new_async(g))
            .ok()
            .map(|m| (g, m))
    });
    match &gpu {
        Some(g) => println!("adapter: {}", g.describe()),
        None => println!("no adapter"),
    }
    // Let the GPU reach its working clocks first: the first few hundred milliseconds of work on an idle
    // card run slower and would flatter the CPU.
    if let Some((g, m)) = &gpu_mul {
        let (a, b) = (limbs(65536, 5), limbs(65536, 6));
        best_ms(1.5, || {
            drop(pollster::block_on(m.mul_limbs_async(g, &a, &b)).unwrap())
        });
    }
    println!("gpu: limbs | bigint+conv ms | cpu ntt ms | gpu ms");
    for n in [
        4096usize, 6000, 8192, 10000, 12000, 14000, 16384, 20000, 24000, 28000, 32768, 40000,
        49152, 65536,
    ] {
        let (a, b) = (limbs(n, 1), limbs(n, 2));
        let big = best_ms(0.3, || drop(bigint_mul(&a, &b)));
        let cpu = best_ms(0.3, || drop(ntt::try_mul(&a, &b).unwrap()));
        let on_gpu = gpu_mul.as_ref().map(|(g, m)| {
            best_ms(0.3, || {
                drop(pollster::block_on(m.mul_limbs_async(g, &a, &b)).unwrap())
            })
        });
        println!(
            "{n:>7} | {big:>14.3} | {cpu:>10.3} | {}",
            on_gpu.map_or("-".to_string(), |ms| format!("{ms:.3}"))
        );
    }
}

/// Unequal operands: `mul_limbs` picks its rung by the shorter operand only, so a short operand against a
/// much longer one goes to `num-bigint` below `Thresholds::ntt` and to one transform over the whole sum of the
/// lengths above it. Times in ms; both columns are checked against each other first.
fn unbalanced() {
    println!(
        "unbalanced: short x long limbs | num-bigint+conv ms | cpu ntt (one transform) ms | faster"
    );
    for (short, long) in [
        (4096usize, 16_384usize),
        (4096, 262_144),
        (32_768, 131_072),
        (32_768, 2_097_152),
        (131_072, 524_288),
        (131_072, 2_097_152),
        (262_144, 2_097_152),
    ] {
        let (a, b) = (limbs(short, 1), limbs(long, 2));
        assert_eq!(
            bigint_mul(&a, &b),
            ntt::try_mul(&a, &b).unwrap(),
            "{short}x{long}"
        );
        let big = best_ms(0.3, || drop(bigint_mul(&a, &b)));
        let cpu = best_ms(0.3, || drop(ntt::try_mul(&a, &b).unwrap()));
        println!(
            "{short:>8} x {long:>9} | {big:>18.3} | {cpu:>26.3} | {} {:.2}x",
            if big < cpu { "num-bigint" } else { "transform" },
            big.max(cpu) / big.min(cpu)
        );
    }
}

/// The median of `runs` timings of `f`, in microseconds.
fn median_us(runs: usize, mut f: impl FnMut() -> f64) -> f64 {
    let mut t: Vec<f64> = (0..runs).map(|_| f()).collect();
    t.sort_by(f64::total_cmp);
    t[runs / 2]
}

fn split() {
    let gpu = gpu_env::open().expect("an adapter");
    let m = pollster::block_on(HugeMul::new_async(&gpu)).expect("the huge multiply");
    println!("adapter: {}", gpu.describe());
    // Reach working clocks first.
    let (a, b) = (limbs(65536, 5), limbs(65536, 6));
    best_ms(1.5, || {
        drop(pollster::block_on(m.mul_limbs_async(&gpu, &a, &b)).unwrap())
    });
    println!("limbs each | points | dispatches | wall us | chain us | idle us");
    for k in 8..=22 {
        let n = 1usize << k;
        if 2 * n > HugeMul::max_product_limbs(&gpu) {
            break;
        }
        let (a, b) = (limbs(n, 1), limbs(n, 2));
        // Enough products per timing to cover the clock's resolution and the final wait.
        let reps = (1usize << 22 >> k).clamp(2, 200);
        let wall = median_us(7, || {
            let t = Instant::now();
            for _ in 0..reps {
                drop(pollster::block_on(m.mul_limbs_async(&gpu, &a, &b)).unwrap());
            }
            t.elapsed().as_secs_f64() * 1e6 / reps as f64
        });
        let mut dispatches = 0;
        let mut replay = |idle: bool| {
            median_us(7, || {
                let t = Instant::now();
                dispatches = pollster::block_on(m.replay_async(&gpu, (n, n), reps, idle)).unwrap();
                t.elapsed().as_secs_f64() * 1e6 / reps as f64
            })
        };
        let chain = replay(false);
        let idle = replay(true);
        println!(
            "2^{k:<2} {n:>8} | {:>8} | {dispatches:>10} | {wall:>9.1} | {chain:>9.1} | {idle:>8.1}",
            (2 * n - 1).next_power_of_two()
        );
    }
}

fn main() {
    if std::env::args().any(|a| a == "split") {
        split();
        return;
    }
    if std::env::args().any(|a| a == "unbalanced") {
        unbalanced();
        return;
    }
    if std::env::args().any(|a| a == "middle") {
        middle_band();
        return;
    }
    if std::env::args().any(|a| a == "crossover") {
        crossovers();
        return;
    }
    let gpu = gpu_env::open().ok();
    let gpu_mul = gpu.as_ref().and_then(|g| {
        pollster::block_on(HugeMul::new_async(g))
            .ok()
            .map(|m| (g, m))
    });
    match &gpu {
        Some(g) => println!(
            "adapter: {} (huge multiply on the GPU: {})",
            g.describe(),
            gpu_mul.is_some()
        ),
        None => println!("no adapter: CPU columns only"),
    }
    println!(
        "limbs each | schoolbook ms | karatsuba cutoff 32 / 64 / 128 ms | cpu ntt ms | gpu ntt ms"
    );
    for k in 5..=22 {
        let n = 1usize << k;
        let (a, b) = (limbs(n, 1), limbs(n, 2));
        let school = (k <= 14).then(|| best_ms(0.2, || drop(schoolbook(&a, &b))));
        let kara = [32, 64, 128]
            .map(|cutoff| (k <= 20).then(|| best_ms(0.2, || drop(karatsuba::mul(&a, &b, cutoff)))));
        let cpu = (k <= 22).then(|| best_ms(0.2, || drop(ntt::try_mul(&a, &b).unwrap())));
        let on_gpu = gpu_mul.as_ref().and_then(|(g, m)| {
            (2 * n <= HugeMul::max_product_limbs(g)).then(|| {
                best_ms(0.2, || {
                    drop(pollster::block_on(m.mul_limbs_async(g, &a, &b)).unwrap())
                })
            })
        });
        let cell = |v: Option<f64>| v.map_or("-".to_string(), |ms| format!("{ms:.3}"));
        println!(
            "2^{k:<2} {n:>9} | {:>13} | {:>9} {:>9} {:>9} | {:>10} | {:>10}",
            cell(school),
            cell(kara[0]),
            cell(kara[1]),
            cell(kara[2]),
            cell(cpu),
            cell(on_gpu)
        );
    }
    if let Some((g, m)) = &gpu_mul {
        let n = 10_381_026;
        let (a, b) = (limbs(n, 3), limbs(n, 4));
        let ms = best_ms(1.0, || {
            drop(pollster::block_on(m.mul_limbs_async(g, &a, &b)).unwrap())
        });
        println!("1e8 decimal digits ({n} limbs each) on the GPU: {ms:.1} ms");
    }
}
