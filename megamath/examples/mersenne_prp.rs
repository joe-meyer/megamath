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
//! A checked engine run can be stopped and continued:
//!
//!   cargo run --release -p megamath --example mersenne_prp -- 1257787 --engine --checkpoint m1257787.ckpt
//!   cargo run --release -p megamath --example mersenne_prp -- 1257787 --engine --checkpoint m1257787.ckpt --resume
//!
//! `--checkpoint FILE` writes a verified checkpoint to FILE every `--save-every MINUTES` (default 10)
//! and when the run stops: on Ctrl-C (a second one quits without saving), after `--iters N` squarings or
//! after `--seconds S`, each at the end of a block of `--block N` squarings (default 1,000; a resumed run
//! keeps the checkpoint's). `--resume` continues from FILE, on any device, or starts the test if there is
//! no such file; without it an existing FILE is an error, not overwritten. FILE stays when the test ends.
//!
//! `--engine` computes and prints `3^(2^p) mod N` (a probable prime gives 9); the other paths
//! compute `3^(N-1) mod N` (a probable prime gives 1).

#[path = "../tests/common/gpu_env.rs"]
mod gpu_env;

use megamath::arith::hugeint::{Thresholds, mul_limbs};
use megamath::executor::gpu::Gpu;
use megamath::executor::gpu::hugemul::HugeMul;
use megamath::executor::gpu::mersenne::{
    CheckOptions, Checkpoint, Control, Progress, Prp3Outcome, Prp3Report, StopAt, prp3_async,
    prp3_run_async,
};
use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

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

fn fail(msg: String) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1)
}

/// The command line: the exponent, the flags, and the options that take a value.
struct Args {
    p: usize,
    flags: Vec<String>,
    values: Vec<(String, String)>,
}

const FLAGS: [&str; 6] = [
    "--cpu",
    "--gpu",
    "--engine",
    "--no-check",
    "--emulated",
    "--resume",
];
const VALUES: [&str; 5] = [
    "--checkpoint",
    "--save-every",
    "--iters",
    "--seconds",
    "--block",
];

impl Args {
    fn parse() -> Result<Args, String> {
        let (mut p, mut flags, mut values) = (None, Vec::new(), Vec::new());
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            if FLAGS.contains(&a.as_str()) {
                flags.push(a);
            } else if VALUES.contains(&a.as_str()) {
                let v = args.next().ok_or_else(|| format!("{a} needs a value"))?;
                values.push((a, v));
            } else if p.is_none() {
                p = Some(a.parse().map_err(|_| format!("unknown argument {a}"))?);
            } else {
                return Err(format!("unknown argument {a}"));
            }
        }
        let p = p.ok_or(
            "usage: mersenne_prp <odd exponent p >= 5> [--cpu | --gpu | --engine [--no-check | \
             --emulated] [--checkpoint FILE [--resume] [--save-every MINUTES]] [--iters N] \
             [--seconds S] [--block N]]",
        )?;
        let args = Args { p, flags, values };
        if !args.has("--engine") || args.has("--no-check") {
            for name in VALUES.iter().chain(&["--resume"]) {
                if args.has(name) || args.value(name).is_some() {
                    return Err(format!("{name} needs a checked engine run (--engine)"));
                }
            }
        }
        if args.value("--checkpoint").is_none() {
            for name in ["--resume", "--save-every"] {
                if args.has(name) || args.value(name).is_some() {
                    return Err(format!("{name} needs --checkpoint FILE"));
                }
            }
        }
        Ok(args)
    }

    fn has(&self, flag: &str) -> bool {
        self.flags.iter().any(|f| f == flag)
    }

    fn value(&self, name: &str) -> Option<&str> {
        let found = self.values.iter().rev().find(|(n, _)| n == name)?;
        Some(&found.1)
    }

    fn number<T: std::str::FromStr>(&self, name: &str) -> Result<Option<T>, String> {
        self.value(name)
            .map(|v| v.parse().map_err(|_| format!("{name}: bad number {v}")))
            .transpose()
    }

    /// A length of time given in units of `unit` seconds.
    fn duration(&self, name: &str, unit: f64) -> Result<Option<Duration>, String> {
        self.number::<f64>(name)?
            .map(|v| Duration::try_from_secs_f64(v * unit).map_err(|e| format!("{name}: {e}")))
            .transpose()
    }
}

/// The file a checkpoint for `path` is written to before it replaces `path`.
fn beside(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    name.into()
}

/// `Err` when no checkpoint can be written for `path`, so that a run fails before it does any work.
fn check_writable(path: &Path) -> std::io::Result<()> {
    File::create(beside(path))?;
    std::fs::remove_file(beside(path))
}

/// Replaces `path` with the checkpoint, whole or not at all: written beside it, then renamed onto it.
fn write_checkpoint(path: &Path, c: &Checkpoint) -> std::io::Result<()> {
    let mut file = File::create(beside(path))?;
    file.write_all(&c.to_bytes())?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(beside(path), path)
}

/// The checkpoint to continue from: `None` to start the test.
fn read_checkpoint(path: &Path, resume: bool) -> Result<Option<Checkpoint>, String> {
    let name = path.display();
    match std::fs::read(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{name}: {e}")),
        Ok(_) if !resume => Err(format!(
            "{name} exists; add --resume to continue from it, or move it away"
        )),
        Ok(bytes) => Checkpoint::from_bytes(&bytes)
            .map(Some)
            .map_err(|e| format!("{name}: {e}")),
    }
}

/// The checked engine run. `None` when it was stopped (and saved, with `--checkpoint`).
fn checked_run(gpu: &Gpu, p: u32, args: &Args) -> Result<Option<Prp3Report>, String> {
    let file = args.value("--checkpoint").map(PathBuf::from);
    let from = match &file {
        Some(path) => {
            let from = read_checkpoint(path, args.has("--resume"))?;
            check_writable(path)
                .map_err(|e| format!("cannot write beside {}: {e}", path.display()))?;
            from
        }
        None => None,
    };
    let mut opts = from.as_ref().map_or_else(CheckOptions::default, |c| {
        println!(
            "  resuming after {} squarings, {} verifications passed, {} errors",
            c.iterations(),
            c.verifications(),
            c.errors()
        );
        c.options()
    });
    if let Some(block) = args.number("--block")? {
        opts.block = block;
    }
    if args.has("--emulated") {
        opts.int64 = Some(megamath::kernel::Int64Mode::Emulated);
    }

    let flag = Arc::new(AtomicBool::new(false));
    let mut rules = vec![StopAt::Flag(flag.clone())];
    rules.extend(args.number("--iters")?.map(StopAt::Iterations));
    rules.extend(args.duration("--seconds", 1.0)?.map(StopAt::Elapsed));
    let every = args
        .duration("--save-every", 60.0)?
        .unwrap_or(Duration::from_secs(600));
    if file.is_some() {
        ctrlc::set_handler(move || {
            if flag.swap(true, Ordering::Relaxed) {
                std::process::exit(130);
            }
            eprintln!("  stopping after this block; Ctrl-C again quits without saving");
        })
        .map_err(|e| format!("no Ctrl-C handler: {e}"))?;
    }

    let mut last_save = Duration::ZERO;
    let mut last_line = from.as_ref().map_or(0, Checkpoint::iterations) / 100_000;
    let hook = |at: &Progress| {
        let line = at.done / 100_000;
        if line > last_line || at.done == at.total {
            last_line = line;
            let secs = at.elapsed.as_secs_f64();
            println!("  {} / {}, {secs:.1} s", at.done, at.total);
        }
        if file.is_some() && at.elapsed - last_save >= every {
            last_save = at.elapsed;
            return Control::Save.max(StopAt::any(&rules, at));
        }
        StopAt::any(&rules, at)
    };
    let save = |c: Checkpoint| {
        if let Some(path) = &file
            && let Err(e) = write_checkpoint(path, &c)
        {
            eprintln!(
                "warning: {}: {e}; going on without this save",
                path.display()
            );
        }
    };
    let run = prp3_run_async(gpu, p, from.as_ref(), &opts, hook, save);
    let outcome =
        pollster::block_on(run).map_err(|e| format!("the Mersenne engine failed: {e}"))?;
    match outcome {
        Prp3Outcome::Finished(report) => Ok(Some(report)),
        Prp3Outcome::Stopped(c) => {
            println!(
                "2^{p} - 1: stopped after {} of {p} squarings, {} verifications passed, {} errors",
                c.iterations(),
                c.verifications(),
                c.errors()
            );
            match &file {
                Some(path) => {
                    write_checkpoint(path, &c).map_err(|e| format!("{}: {e}", path.display()))?;
                    println!("  saved to {}; --resume continues", path.display());
                }
                None => println!("  not saved (no --checkpoint FILE)"),
            }
            Ok(None)
        }
    }
}

fn main() {
    let args = Args::parse().unwrap_or_else(|e| fail(e));
    let p = args.p;
    assert!(p >= 5 && p % 2 == 1, "p must be odd and at least 5");
    if args.has("--engine") {
        let Ok(p32) = u32::try_from(p) else {
            fail(format!("p = {p} does not fit a u32"))
        };
        let unchecked = args.has("--no-check");
        if unchecked && args.has("--emulated") {
            fail("--emulated runs the checked engine; drop --no-check".to_string());
        }
        let gpu = gpu_env::open().unwrap_or_else(|e| fail(format!("no adapter: {e}")));
        println!("p = {p}: Mersenne engine on {}", gpu.describe());
        let start = Instant::now();
        let (v, checked) = if unchecked {
            let report = |done: u64, total: u64| {
                if done.is_multiple_of(100_000) || done == total {
                    println!("  {done} / {total}, {:.1} s", start.elapsed().as_secs_f64());
                }
            };
            let v = pollster::block_on(prp3_async(&gpu, p32, report))
                .unwrap_or_else(|e| fail(format!("the Mersenne engine failed: {e}")));
            (v, None)
        } else {
            match checked_run(&gpu, p32, &args) {
                Ok(Some(r)) => (r.residue, Some((r.verifications, r.errors))),
                Ok(None) => return,
                Err(e) => fail(e),
            }
        };
        let secs = start.elapsed().as_secs_f64();
        let digits = v.to_u64_digits();
        let pace = if args.has("--resume") {
            String::new()
        } else {
            format!(", {:.3} ms per squaring", secs * 1000.0 / p as f64)
        };
        println!(
            "2^{p} - 1: {} (3^(2^p) mod N low 64 bits = {:016x}), {secs:.1} s{pace}",
            if v == num_bigint::BigUint::from(9u32) {
                "probably prime"
            } else {
                "composite"
            },
            digits.first().copied().unwrap_or(0),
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
    let cpu_only = args.has("--cpu");
    let thresholds = Thresholds::default();
    let width = p.div_ceil(32);

    let gpu = if cpu_only { None } else { gpu_env::open().ok() };
    let gpu_mul = gpu.as_ref().and_then(|g| {
        pollster::block_on(HugeMul::new_async(g))
            .ok()
            .map(|m| (g, m))
    });
    let force_gpu = args.has("--gpu");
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
