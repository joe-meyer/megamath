//! Base-3 probable-prime test of a Mersenne number `2^p - 1`, squaring through the huge multiply.
//!
//! A known-answer workload for the any-size multiply: for a Mersenne exponent (2203, 9689, 216091,
//! ...) the verdict is "probably prime", for most other odd `p` it is "composite". It exercises the
//! multiply at the size of the number and a long dependent chain of products (one per bit of `p`),
//! but not a general modular reduction: reducing mod `2^p - 1` is a bit fold on the host.
//!
//! The test is `3^(N-1) == 1 (mod N)`. `N - 1` is `p - 1` one bits and a zero bit, so the loop is
//! `x = 3; (p - 2) times { x = x^2 * 3 }; x = x^2`. Base 3, not 2: powers of two modulo `2^p - 1` are
//! just rotations, so base 2 would not test the multiply.
//!
//!   cargo run --release -p megamath --example mersenne_prp -- 9689
//!   cargo run --release -p megamath --example mersenne_prp -- 216091 --cpu
//!
//!   cargo run --release -p megamath --example mersenne_prp -- 216091 --engine
//!   cargo run --release -p megamath --example mersenne_prp -- 216091 --gpu
//!
//! `--engine` runs the GPU-resident Mersenne engine under the Gerbicz-Li error check
//! (`executor::gpu::mersenne::prp3_checked_async`), which squares modulo `2^p - 1` by a weighted
//! transform; `--engine --no-check` runs it unchecked (`prp3_async`); `--engine --emulated` runs the
//! checked engine with its 64-bit arithmetic emulated by pairs of 32-bit words (what a browser runs)
//! even on a device with `SHADER_INT64`. `--cpu` keeps every multiply on the CPU
//! ladder; `--gpu` forces the GPU multiply whatever the size; with neither flag the GPU is used
//! above `Thresholds::default().gpu` limbs when an adapter is found (with 64-bit integers emulated
//! where it lacks `SHADER_INT64`).
//!
//! `--engine` computes and prints `3^(2^p) mod N` (a probable prime gives 9); the other paths
//! compute `3^(N-1) mod N` (a probable prime gives 1).

#[path = "../tests/common/gpu_env.rs"]
mod gpu_env;

use megamath::arith::hugeint::{Thresholds, mul_limbs};
use megamath::executor::gpu::hugemul::HugeMul;
use std::time::Instant;

/// `v >> bits`, as limbs.
fn shift_right(v: &[u32], bits: usize) -> Vec<u32> {
    let (limbs, rem) = (bits / 32, bits % 32);
    if v.len() <= limbs {
        return Vec::new();
    }
    (limbs..v.len())
        .map(|i| {
            let low = v[i] >> rem;
            let high = if rem > 0 && i + 1 < v.len() {
                v[i + 1] << (32 - rem)
            } else {
                0
            };
            low | high
        })
        .collect()
}

/// `v` reduced modulo `2^p - 1`, as exactly `p.div_ceil(32)` limbs.
fn reduce(mut v: Vec<u32>, p: usize) -> Vec<u32> {
    let width = p.div_ceil(32);
    loop {
        let hi = shift_right(&v, p);
        if hi.iter().all(|&w| w == 0) {
            break;
        }
        // Keep the low `p` bits, then add the high part back: 2^p is 1 modulo 2^p - 1.
        v.truncate(width);
        if !p.is_multiple_of(32) && v.len() == width {
            v[width - 1] &= (1u32 << (p % 32)) - 1;
        }
        let mut carry = 0u64;
        if v.len() < hi.len() {
            v.resize(hi.len(), 0);
        }
        for (i, limb) in v.iter_mut().enumerate() {
            let sum = u64::from(*limb) + u64::from(hi.get(i).copied().unwrap_or(0)) + carry;
            *limb = sum as u32;
            carry = sum >> 32;
        }
        if carry > 0 {
            v.push(carry as u32);
        }
    }
    v.resize(width, 0);
    // All p bits set is N itself, which is 0 modulo N.
    let top = if p.is_multiple_of(32) {
        u32::MAX
    } else {
        (1u32 << (p % 32)) - 1
    };
    if v[..width - 1].iter().all(|&w| w == u32::MAX) && v[width - 1] == top {
        v.iter_mut().for_each(|w| *w = 0);
    }
    v
}

fn times_three(x: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(x.len() + 1);
    let mut carry = 0u64;
    for &limb in x {
        let product = u64::from(limb) * 3 + carry;
        out.push(product as u32);
        carry = product >> 32;
    }
    out.push(carry as u32);
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let p: usize = args.iter().find_map(|a| a.parse().ok()).expect(
        "usage: mersenne_prp <odd exponent p >= 5> [--cpu | --gpu | --engine [--no-check | --emulated]]",
    );
    assert!(p >= 5 && p % 2 == 1, "p must be odd and at least 5");
    if args.iter().any(|a| a == "--engine") {
        let fail = |msg: String| -> ! {
            eprintln!("error: {msg}");
            std::process::exit(1)
        };
        let Ok(p32) = u32::try_from(p) else {
            fail(format!("p = {p} does not fit a u32"))
        };
        let gpu = gpu_env::open().unwrap_or_else(|e| fail(format!("no adapter: {e}")));
        println!("p = {p}: Mersenne engine on {}", gpu.describe());
        let unchecked = args.iter().any(|a| a == "--no-check");
        let emulated = args.iter().any(|a| a == "--emulated");
        if unchecked && emulated {
            fail("--emulated runs the checked engine; drop --no-check".to_string());
        }
        let start = Instant::now();
        let report = |done: u64, total: u64| {
            if done.is_multiple_of(100_000) || done == total {
                println!("  {done} / {total}, {:.1} s", start.elapsed().as_secs_f64());
            }
        };
        use megamath::executor::gpu::mersenne::{CheckOptions, prp3_async, prp3_checked_async};
        let (v, checked) = if unchecked {
            let v = pollster::block_on(prp3_async(&gpu, p32, report));
            (v, None)
        } else {
            match pollster::block_on(prp3_checked_async(
                &gpu,
                p32,
                &CheckOptions {
                    int64: emulated.then_some(megamath::kernel::Int64Mode::Emulated),
                    ..CheckOptions::default()
                },
                report,
            )) {
                Ok(r) => (Ok(r.residue), Some((r.verifications, r.errors))),
                Err(e) => (Err(e), None),
            }
        };
        let v = v.unwrap_or_else(|e| fail(format!("the Mersenne engine failed: {e}")));
        let secs = start.elapsed().as_secs_f64();
        let digits = v.to_u64_digits();
        println!(
            "2^{p} - 1: {} (3^(2^p) mod N low 64 bits = {:016x}), {secs:.1} s, {:.3} ms per squaring",
            if v == num_bigint::BigUint::from(9u32) {
                "probably prime"
            } else {
                "composite"
            },
            digits.first().copied().unwrap_or(0),
            secs * 1000.0 / p as f64
        );
        match checked {
            Some((verifications, errors)) => println!(
                "  Gerbicz-Li: {verifications} verifications passed, {errors} failed and redone"
            ),
            None => println!(
                "  not verified (--no-check): the engine checks only its carry flag, so a wrong value \
                 that stays in range (a GPU or driver fault) gives a wrong verdict"
            ),
        }
        return;
    }
    let cpu_only = args.iter().any(|a| a == "--cpu");
    let thresholds = Thresholds::default();
    let width = p.div_ceil(32);

    let gpu = if cpu_only { None } else { gpu_env::open().ok() };
    let gpu_mul = gpu.as_ref().and_then(|g| {
        pollster::block_on(HugeMul::new_async(g))
            .ok()
            .map(|m| (g, m))
    });
    let force_gpu = args.iter().any(|a| a == "--gpu");
    let on_gpu = gpu_mul.is_some() && (force_gpu || width >= thresholds.gpu);
    match (&gpu, on_gpu) {
        (Some(g), true) => println!(
            "p = {p} ({width} limbs): GPU multiply ({}) on {}",
            gpu_mul.as_ref().map_or("", |(_, m)| m.int64_mode().name()),
            g.describe()
        ),
        _ => println!(
            "p = {p} ({width} limbs): CPU multiply ({})",
            if cpu_only {
                "--cpu"
            } else if gpu_mul.is_some() {
                "below the GPU threshold"
            } else {
                "no usable GPU"
            }
        ),
    }

    let square = |x: &[u32]| -> Vec<u32> {
        match &gpu_mul {
            Some((g, m)) if on_gpu => pollster::block_on(m.mul_limbs_async(g, x, x)).unwrap(),
            _ => mul_limbs(x, x, &thresholds),
        }
    };

    let mut x = vec![0u32; width];
    x[0] = 3;
    let start = Instant::now();
    let steps = p - 1; // p - 2 square-and-times-3 steps, then one plain square
    for i in 0..steps {
        let mut y = reduce(square(&x), p);
        if i + 1 < steps {
            y = reduce(times_three(&y), p);
        }
        x = y;
        if (i + 1) % 20_000 == 0 {
            let done = (i + 1) as f64 / steps as f64;
            let elapsed = start.elapsed().as_secs_f64();
            println!(
                "  {:5.1}%  {elapsed:7.1} s elapsed, about {:.0} s left",
                done * 100.0,
                elapsed / done - elapsed
            );
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let is_one = x[0] == 1 && x[1..].iter().all(|&w| w == 0);
    let res64 = (u64::from(x.get(1).copied().unwrap_or(0)) << 32) | u64::from(x[0]);
    println!(
        "2^{p} - 1: {} (3^(N-1) mod N low 64 bits = {res64:016x}), {elapsed:.1} s, {:.3} ms per squaring",
        if is_one {
            "probably prime"
        } else {
            "composite"
        },
        elapsed * 1000.0 / steps as f64
    );
}
