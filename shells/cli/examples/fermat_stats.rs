//! Measures the raw GPU runner on a candidate file and prints `RunStats` (GPU dispatch time against the
//! host's preparation, upload, readback and verdicts), without the engine's CPU re-checks. The host's
//! preparation and verdicts overlap the GPU when the file takes several dispatches, so the parts can
//! add up to more than the wall time.
//!
//!   MEGAMATH_ADAPTER=... cargo run --release -p megamath-cli --example fermat_stats -- [--limbs auto|13|32] [--squaring tuned|fused|symmetric|symmetric-pairs] CAND [CAPACITY]
//!
//! `--limbs` restricts the autotuner to a scheme; `--squaring fused|symmetric` then overrides the tuned
//! squaring structure, to compare the two on the same candidates.
//! `--tpi N` and `--wg N` override the tuned lane count and workgroup size the same way.

use megamath::executor::gpu::runner::{DEFAULT_CAPACITY, Runner};
use megamath::kernel::{KernelConfig, parse_squaring};
use megamath::scheme::LimbScheme;
use megamath::tune::{self, SchemeChoice};
use megamath_cli::formats;
use megamath_cli::log::StderrObserver;
use std::path::Path;
use std::time::Instant;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut take = |name: &str| {
        args.iter().position(|a| a == name).map(|i| {
            let v = args.get(i + 1).cloned().unwrap_or_else(|| {
                eprintln!("{name} needs a value");
                std::process::exit(2);
            });
            args.drain(i..=i + 1);
            v
        })
    };
    let limbs = take("--limbs").unwrap_or_else(|| "auto".to_string());
    let squaring = take("--squaring").unwrap_or_else(|| "tuned".to_string());
    let tpi_override: Option<u32> = take("--tpi").map(|v| v.parse().expect("--tpi needs a number"));
    let wg_override: Option<u32> = take("--wg").map(|v| v.parse().expect("--wg needs a number"));
    let choice = match limbs.as_str() {
        "auto" => SchemeChoice::Auto,
        "13" => SchemeChoice::Only(LimbScheme::Limb13),
        "32" => SchemeChoice::Only(LimbScheme::Limb32),
        other => {
            eprintln!("--limbs must be auto, 13 or 32, got {other}");
            std::process::exit(2);
        }
    };
    let Some(cand) = args.first() else {
        eprintln!(
            "usage: fermat_stats [--limbs auto|13|32] [--squaring tuned|fused|symmetric|symmetric-pairs] CAND [CAPACITY]"
        );
        std::process::exit(2);
    };
    let capacity: u32 = args.get(1).map_or(DEFAULT_CAPACITY, |c| {
        c.parse().expect("CAPACITY must be a number")
    });
    let file = formats::read_candidates(Path::new(cand)).expect("read candidates");
    let bits = file
        .numbers
        .iter()
        .map(|n| n.bits())
        .max()
        .expect("no candidates") as u32;
    let gpu = megamath_cli::env::open_gpu().expect("no GPU");
    println!("adapter: {}", gpu.describe());
    let tuned = pollster::block_on(tune::autotune(
        &gpu,
        bits,
        None,
        true,
        choice,
        &StderrObserver,
    ))
    .expect("autotune");
    println!(
        "config: {:?} ({:.0} squarings/s measured by autotune)",
        tuned.cfg, tuned.squarings_per_sec
    );
    // The tuned shape at this exact length (a 32-bit limb count can differ within a tuning class).
    let mut cfg = tuned.cfg.retarget(bits);
    if tpi_override.is_some() || wg_override.is_some() {
        cfg = KernelConfig::for_bits_scheme(
            cfg.scheme,
            bits,
            tpi_override.unwrap_or(cfg.tpi),
            wg_override.unwrap_or(cfg.wg),
            cfg.variant,
        )
        .with_squaring(cfg.squaring)
        .with_packing(cfg.packing);
    }
    if squaring != "tuned" {
        let Some((sq, packing)) = parse_squaring(&squaring) else {
            eprintln!(
                "--squaring must be tuned, fused, symmetric or symmetric-pairs, got {squaring}"
            );
            std::process::exit(2);
        };
        cfg = cfg.with_squaring(sq).with_packing(packing);
    }
    if let Err(e) = cfg.validate() {
        eprintln!("this configuration is not valid ({e})");
        std::process::exit(2);
    }
    println!("running: {cfg:?}");
    let mut runner =
        pollster::block_on(Runner::new_async(&gpu, cfg, bits, capacity)).expect("runner");
    let cap = runner.capacity();
    let t = Instant::now();
    let prps = pollster::block_on(runner.fermat_async(&gpu, &file.numbers))
        .expect("fermat")
        .iter()
        .filter(|v| v.passes())
        .count();
    let wall = t.elapsed().as_secs_f64();
    let s = runner.stats;
    println!(
        "{} tests, {bits} bits, capacity {cap}: wall {wall:.3} s ({:.1} tests/s) | gpu {:.3} s ({:.1} tests/s) | host prep {:.3} s, upload {:.3} s, readback {:.3} s, verdicts {:.3} s | {} dispatches | PRP {prps}",
        s.tests,
        s.tests as f64 / wall,
        s.gpu_secs,
        s.tests as f64 / s.gpu_secs,
        s.host_prep_secs,
        s.upload_secs,
        s.readback_secs,
        s.verdict_secs,
        s.dispatches,
    );
}
