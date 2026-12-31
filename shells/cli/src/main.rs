//! `megamath`: tests candidate files (MEGAMATH batches) and writes verdict files (MEGAMATH results, codebook
//! `primality/v1`, linked to the candidates by their hash).
//!
//!   megamath CAND VERDICT [engine flags] [--gec]
//!   megamath CAND|LIST VERDICT --ee SIZES [--bins] [--chunk N] [--growth F] [engine flags]
//!   megamath canary CAND EXPECTED [engine flags]
//!   megamath tune [--bits N] [--limbs auto|13|32] [--adapter S] [--vk-backend S] [--device N] [--cache PATH | --no-cache]
//!
//! Early exit (`--ee SIZES`): the candidates are grouped into "k"s by a `G2S1` sizes file and tested in
//! waves; a k that yields a probable prime is retired and its remaining candidates are skipped (their
//! status in the results file is `Skipped`). With `--bins`, the first argument is a text file listing
//! candidate files (one path per line) that are concatenated. `--lock FILE` serialises the GPU phase
//! between processes (an exclusive lock taken after the inputs are read, released before the output is
//! written; in plain mode it surrounds the engine run).
//!
//! Error check: `--gec` runs every Fermat test (GPU and CPU buckets, and the CPU re-checks) with the Gerbicz
//! check; a candidate that fails it gets verdict byte 2 instead of 0 or 1.
//!
//! Sieve: `--sieve B` answers a candidate with an odd prime factor up to B (other than itself) composite
//! by trial division on the CPU, without a Fermat test. Off by default, since it changes the verdict of a
//! base-2 pseudoprime with a small factor (341 = 11 * 31) from 1 to 0.
//!
//! Dispatch size: `--capacity N` caps the candidates the GPU tests in one dispatch (default 32,768); the
//! engine lowers it further to what the device's buffer limits allow.
//!
//! Limb scheme: `--limbs auto` (the default) measures every scheme the adapter can run and uses the
//! fastest; `--limbs 13` or `--limbs 32` forces one (32 needs 64-bit integers in shaders). A forced
//! scheme keeps its own tuning-cache entries. Cache entries written before the limb schemes existed
//! (13-bit only) are not reused: the first run re-measures and writes the new entries.
//!
//! Tuning cache: `--cache PATH`, else `$MEGAMATH_CACHE`, else a per-user file (`%LOCALAPPDATA%\megamath\tune.cache`
//! on Windows, `$XDG_CACHE_HOME/megamath/tune.cache` or `~/.cache/megamath/tune.cache` elsewhere); `--no-cache`
//! tunes every run and writes nothing. With no usable cache location the engine runs without a cache.

use megamath::canary;
use megamath::executor::gpu::Gpu;
use megamath::kernel::{KernelConfig, Packing, Squaring};
use megamath::ntheory::sieve::SmallPrimes;
use megamath::primality::{FirstHit, Verdict};
use megamath::schedule::{Search, WavePlan, boundaries_exceed};
use megamath::tune;
use megamath::validate;
use megamath_cli::cache::{self as file_cache, FileCache};
use megamath_cli::engine::{Backend, DEFAULT_CAPACITY, Engine, EngineReport, Options};
use megamath_cli::formats;
use std::fs::{File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

/// Candidates per engine call: several GPU dispatches of the default capacity, so that the engine can
/// overlap its host work with them, and still a progress line every few seconds on a fast GPU.
const CHUNK: usize = 4 * DEFAULT_CAPACITY as usize;

const USAGE: &str = "usage: megamath CAND VERDICT [--backend auto|gpu|cpu] [--adapter SUBSTR] [--vk-backend SUBSTR] [--device N]
                    [--limbs auto|13|32] [--retune] [--cache PATH | --no-cache] [--verify-rate N] [--capacity N] [--repeat N]
                    [--lock FILE] [--gec] [--sieve B]
                    [--ee SIZES [--bins] [--chunk N] [--growth F]]
       megamath canary CAND EXPECTED [same engine flags]
       megamath tune [--bits N] [--limbs auto|13|32] [--adapter SUBSTR] [--vk-backend SUBSTR] [--device N] [--cache PATH | --no-cache]
error check: --gec runs every Fermat test with the Gerbicz error check (off by default), on the GPU and on the CPU
              (--backend cpu, buckets below the GPU threshold, after a GPU error, and the CPU re-checks): a candidate
              whose computation fails the check gets verdict byte 2 (neither composite nor probable prime; retest
              it) and is counted as a GEC alarm in the summary. Not covered: the final copy of the result back to
              the host when (bits - 1) is a multiple of 40 (no tail recomputation runs for that length).
sieve:       --sieve B trial-divides every odd candidate by the odd primes up to B (3 to 16777216; 0, the default, is
              off) on the CPU first; one with such a factor other than itself gets verdict 0 without a Fermat test.
              The summary counts them as sieved, not as tests, and --gec and --verify-rate do not apply to them. It
              changes the verdict of a base-2 pseudoprime with a small factor (341 = 11 * 31): 1 without the
              sieve, 0 with it, so a canary's expected verdicts must be made with the same B or hold none of these.
              Fewer candidates reach the GPU, and a bucket left below the GPU threshold runs on the CPU.
files:       CAND is a MEGAMATH batch file and VERDICT a MEGAMATH results file (see megamath::io), which names the
              candidates it answers by hash and carries a checksum. The older G2C1 and G2V1 files are not read or written.
early exit:  --ee SIZES (a G2S1 file) tests the candidates in waves and skips the rest of a k once one candidate is a probable
              prime; a skipped position has the status Skipped in the results. --bins reads CAND as a text file listing
              candidate files (one per line), tested as one concatenated array; it needs --ee. The first wave covers
              --chunk positions per k (default 6), each later wave --growth times more (default 1.15; 1.0 = constant;
              a --chunk of 0 or less steps one position at a time whatever the growth).
lock:        --lock FILE takes an exclusive lock (created if missing) before any GPU work and holds it until the last
              wave (early-exit mode) or the end of the engine run; other megamath processes using FILE wait their turn.
              The gpu-phase time of the g1_fermat[EE] line includes engine setup and any first-run tuning.
              Input and usage errors exit with status 2; a failure while testing (the engine gave up) exits with 3.
backend:     --backend auto (default) uses the GPU when there is one, except for candidates of at most 64 bits, which the
              CPU tests faster; gpu uses it for every size and fails without one; cpu never uses it
limb scheme: --limbs auto (default) measures every scheme the adapter can run and uses the fastest; 13 or 32 forces one
              (tuning caches from before the limb schemes are re-measured once)
tuning cache: --cache PATH, else $MEGAMATH_CACHE, else a per-user file (%LOCALAPPDATA%\\megamath\\tune.cache on Windows,
              $XDG_CACHE_HOME/megamath/tune.cache or ~/.cache/megamath/tune.cache elsewhere); --no-cache disables it";

/// Beacon flags this driver does not implement yet.
const UNSUPPORTED: [&str; 1] = ["--inject"];

/// A schedule with more boundaries than this is refused before it is built (`--chunk 1 --growth 1.0`
/// on a k of billions of candidates would otherwise allocate gigabytes).
const MAX_BOUNDARIES: u64 = 1_000_000;

struct Args {
    positional: Vec<String>,
    opts: Options,
    bits: u32,
    /// `--cache PATH` / `--no-cache`, resolved against the environment after parsing.
    cache_flag: Option<PathBuf>,
    no_cache: bool,
    /// `--ee SIZES`: early-exit mode.
    ee: Option<PathBuf>,
    /// `--bins`: CAND is a text file listing candidate files.
    bins: bool,
    chunk: i32,
    growth: f64,
    /// `--lock FILE`.
    lock: Option<PathBuf>,
}

fn usage_err(msg: impl std::fmt::Display) -> String {
    format!("megamath: {msg}\n{USAGE}")
}

fn parse<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
    v.parse()
        .map_err(|_| usage_err(format!("invalid value {v:?} for {flag}")))
}

fn parse_args(raw: &[String]) -> Result<Args, String> {
    let mut a = Args {
        positional: Vec::new(),
        opts: Options {
            selector: megamath_cli::env::selector_from_env(),
            poll_timeout: megamath_cli::env::poll_timeout_from_env(),
            ..Options::default()
        },
        bits: 2029,
        cache_flag: None,
        no_cache: false,
        ee: None,
        bins: false,
        chunk: 6,
        growth: 1.15,
        lock: None,
    };
    let mut it = raw.iter();
    while let Some(arg) = it.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (arg.as_str(), None),
        };
        if !flag.starts_with("--") {
            a.positional.push(arg.clone());
            continue;
        }
        if flag == "--marker" {
            return Err(usage_err(
                "--marker is gone: a skipped position has the status Skipped in the results file, not a byte",
            ));
        }
        if UNSUPPORTED.contains(&flag) {
            return Err(format!("megamath: {flag} is not supported yet"));
        }
        if flag == "--gec" {
            if inline.is_some() {
                return Err(usage_err("--gec takes no value"));
            }
            a.opts.gec = true;
            continue;
        }
        if flag == "--retune" {
            a.opts.retune = true;
            continue;
        }
        if flag == "--no-cache" {
            a.no_cache = true;
            continue;
        }
        if flag == "--bins" {
            if inline.is_some() {
                return Err(usage_err("--bins takes no value"));
            }
            a.bins = true;
            continue;
        }
        if !matches!(
            flag,
            "--backend"
                | "--adapter"
                | "--vk-backend"
                | "--device"
                | "--cache"
                | "--verify-rate"
                | "--capacity"
                | "--sieve"
                | "--repeat"
                | "--lock"
                | "--bits"
                | "--limbs"
                | "--ee"
                | "--chunk"
                | "--growth"
        ) {
            return Err(usage_err(format!("unknown flag {flag}")));
        }
        let value = match inline {
            Some(v) => v,
            None => it
                .next()
                .cloned()
                .ok_or_else(|| usage_err(format!("{flag} needs a value")))?,
        };
        match flag {
            "--backend" => {
                a.opts.backend = match value.as_str() {
                    "auto" => Backend::Auto,
                    "gpu" => Backend::Gpu,
                    "cpu" => Backend::Cpu,
                    _ => {
                        return Err(usage_err(format!(
                            "--backend must be auto, gpu or cpu, not {value:?}"
                        )));
                    }
                }
            }
            "--adapter" => a.opts.selector.name = Some(value),
            "--vk-backend" => a.opts.selector.backend = Some(value),
            "--device" => a.opts.selector.index = Some(parse(flag, &value)?),
            "--cache" => a.cache_flag = Some(PathBuf::from(value)),
            "--verify-rate" => a.opts.verify_rate = parse(flag, &value)?,
            "--capacity" => {
                a.opts.capacity = parse(flag, &value)?;
                if a.opts.capacity == 0 {
                    return Err(usage_err("--capacity must be at least 1"));
                }
            }
            "--sieve" => {
                a.opts.sieve = parse(flag, &value)?;
                if !matches!(a.opts.sieve, 0 | 3..=SmallPrimes::MAX_BOUND) {
                    return Err(usage_err(format!(
                        "--sieve must be 0 (off) or 3 to {}, not {value}",
                        SmallPrimes::MAX_BOUND
                    )));
                }
            }
            "--bits" => a.bits = parse(flag, &value)?,
            "--limbs" => {
                a.opts.scheme = tune::SchemeChoice::parse(&value)
                    .map_err(|e| usage_err(format!("--limbs: {e}")))?
            }
            "--ee" => a.ee = Some(PathBuf::from(value)),
            "--lock" => a.lock = Some(PathBuf::from(value)),
            "--chunk" => a.chunk = parse(flag, &value)?,
            "--growth" => {
                a.growth = parse(flag, &value)?;
                if !a.growth.is_finite() {
                    return Err(usage_err(format!(
                        "--growth must be a finite number, not {value:?}"
                    )));
                }
            }
            _ => eprintln!("megamath: note: {flag} is accepted and ignored"), // --repeat
        }
    }
    if a.no_cache && a.cache_flag.is_some() {
        return Err(usage_err("--cache and --no-cache are mutually exclusive"));
    }
    a.opts.cache = file_cache::resolve_cache(
        a.cache_flag.take(),
        a.no_cache,
        &file_cache::CacheEnv::from_process(),
        cfg!(windows),
    );
    Ok(a)
}

/// What a run produced: the verdicts, the engine's counters and whether a GPU was in use.
struct RunOutput {
    verdicts: Vec<u8>,
    report: EngineReport,
    gpu_active: bool,
}

/// Exit status for a failure while testing (the engine could not produce verdicts), as opposed to a
/// problem with the command line or the input files (2). The CUDA driver likewise ends a run that
/// cannot obtain a verdict with its own status (3), apart from its input errors (2).
const EXIT_RUN_FAILED: u8 = 3;

/// Why a test run did not produce verdicts.
#[derive(Debug, PartialEq, Eq)]
enum RunError {
    /// The request cannot be served as given (for example `--backend gpu` without a usable GPU).
    Config(String),
    /// The engine failed while testing (device failure it could not recover from, a malformed reply).
    Failed(String),
}

impl RunError {
    /// The process exit status for this error.
    fn status(&self) -> u8 {
        match self {
            RunError::Config(_) => 2,
            RunError::Failed(_) => EXIT_RUN_FAILED,
        }
    }

    /// Prints the message and returns the exit status.
    fn report(self) -> ExitCode {
        let status = self.status();
        match self {
            RunError::Config(m) => eprintln!("{m}"),
            RunError::Failed(m) => eprintln!("megamath: run failed: {m}"),
        }
        ExitCode::from(status)
    }
}

/// Runs the engine over `numbers` in chunks and prints the summary.
fn run_engine(opts: Options, numbers: &[num_bigint::BigUint]) -> Result<RunOutput, RunError> {
    let mut engine = Engine::open(opts);
    eprintln!("megamath: {}", engine.describe());
    // An empty input never reaches `verdicts`, so a demanded-but-missing GPU is reported here.
    engine.require_backend().map_err(RunError::Config)?;
    let t = Instant::now();
    let mut verdicts = Vec::with_capacity(numbers.len());
    for chunk in numbers.chunks(CHUNK) {
        verdicts.extend(engine.verdicts(chunk).map_err(RunError::Failed)?);
        if numbers.len() > CHUNK {
            eprintln!("megamath: {}/{} candidates", verdicts.len(), numbers.len());
        }
    }
    let secs = t.elapsed().as_secs_f64();
    let prps = verdicts.iter().filter(|&&v| v == 1).count() as u64;
    let report = print_engine_summary(&engine, secs, prps);
    Ok(RunOutput {
        verdicts,
        report,
        gpu_active: engine.gpu_active(),
    })
}

/// Prints the engine's one-line summary of a run that took `secs` and found `prps` probable primes.
fn print_engine_summary(engine: &Engine, secs: f64, prps: u64) -> EngineReport {
    let r = engine.report();
    let tests = r.gpu_tests + r.cpu_tests;
    let work_secs = (secs - r.tune_secs).max(1e-9);
    eprintln!(
        "megamath: {} | tests {tests} (gpu {}, cpu {}), sieved {} | {secs:.2} s ({:.2} s tuning) | {:.1} tests/s excluding tuning | PRP {prps} | disagreements: prp {}, composite {} | rechecks {} | GEC alarms {} | gpu errors {} | device losses {} (recovered {}, poll timeouts {})",
        engine.describe(),
        r.gpu_tests,
        r.cpu_tests,
        r.sieved,
        r.tune_secs,
        tests as f64 / work_secs,
        r.prp_disagreements,
        r.composite_disagreements,
        r.rechecks,
        r.gec_alarms,
        r.gpu_errors,
        r.device_losses,
        r.device_recoveries,
        r.poll_timeouts,
    );
    r
}

/// Takes the exclusive `--lock` file lock (creating the file), waiting for other holders. Returns the
/// open file (the lock lasts until it is dropped) and the seconds spent waiting; `(None, 0.0)` without
/// `--lock`.
fn take_lock(path: Option<&Path>) -> Result<(Option<File>, f64), String> {
    let Some(path) = path else {
        return Ok((None, 0.0));
    };
    let t = Instant::now();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("megamath: cannot open lock file {}: {e}", path.display()))?;
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            eprintln!("megamath: waiting for the lock on {}", path.display());
            file.lock()
                .map_err(|e| format!("megamath: cannot lock {}: {e}", path.display()))?;
        }
        Err(TryLockError::Error(e)) => {
            return Err(format!("megamath: cannot lock {}: {e}", path.display()));
        }
    }
    Ok((Some(file), t.elapsed().as_secs_f64()))
}

fn cmd_verdicts(a: Args) -> Result<ExitCode, String> {
    if let Some(sizes) = a.ee.clone() {
        return cmd_early_exit(a, &sizes);
    }
    if a.bins {
        return Err(usage_err("--bins requires --ee SIZES"));
    }
    let [cand, verdict] = a.positional.as_slice() else {
        return Err(usage_err("expected CAND and VERDICT"));
    };
    let file = formats::read_candidates(cand.as_ref())?;
    let (lock, _) = take_lock(a.lock.as_deref())?;
    let run = match run_engine(a.opts, &file.numbers) {
        Ok(run) => run,
        Err(e) => return Ok(e.report()),
    };
    drop(lock);
    formats::write_verdicts(verdict.as_ref(), file.hash, &run.verdicts)?;
    Ok(ExitCode::SUCCESS)
}

/// `--ee SIZES`: the candidates (one file, or the files listed by `--bins`) are tested in waves and a
/// k is retired at its first probable prime. Every input problem is reported before the lock is taken
/// or the engine opened, and no verdict file is written on error.
fn cmd_early_exit(a: Args, sizes_path: &Path) -> Result<ExitCode, String> {
    let [input, verdict] = a.positional.as_slice() else {
        return Err(usage_err("expected CAND and VERDICT"));
    };
    let inputs = if a.bins {
        formats::read_bin_list(input.as_ref())?
    } else {
        vec![PathBuf::from(input)]
    };
    let sizes = formats::read_sizes(sizes_path)?;
    // Judged from the sizes alone, before the schedule or the candidates are allocated.
    let s_max = sizes.iter().copied().max().unwrap_or(0);
    if boundaries_exceed(a.chunk, a.growth, s_max, MAX_BOUNDARIES) {
        return Err(format!(
            "megamath: the largest k has {s_max} candidates, which would take more than {MAX_BOUNDARIES} waves with --chunk {} --growth {}; raise --chunk or --growth",
            a.chunk, a.growth
        ));
    }
    let file = formats::read_candidate_files(&inputs)?;
    let sum: u64 = sizes.iter().map(|&s| u64::from(s)).sum();
    if sum != file.numbers.len() as u64 {
        return Err(format!(
            "megamath: sizes sum {sum} != count {}",
            file.numbers.len()
        ));
    }
    let (lock, lock_wait) = take_lock(a.lock.as_deref())?;
    let t = Instant::now();
    let mut engine = Engine::open(a.opts);
    eprintln!("megamath: {}", engine.describe());
    // No candidates (or all ks empty) means `run_waves` never calls the engine; still honour `--backend gpu`.
    if let Err(m) = engine.require_backend() {
        return Ok(RunError::Config(m).report());
    }
    let plan = WavePlan::Fixed {
        chunk: a.chunk,
        growth: a.growth,
    };
    // The sizes were checked against the candidate count above, so `new` cannot refuse them.
    let mut search =
        Search::new(&file.numbers, &sizes, plan, FirstHit).map_err(|e| e.to_string())?;
    if let Err(e) = pollster::block_on(search.run(&mut engine)) {
        return Ok(RunError::Failed(e.to_string()).report());
    }
    let out = search.finish();
    let (prp, alarms) = (out.probable_primes(), out.retests());
    let verdicts: Vec<u8> = out
        .outcomes
        .iter()
        .map(|v| v.map_or(formats::SKIPPED_BYTE, Verdict::byte))
        .collect();
    let secs = t.elapsed().as_secs_f64();
    let sieved = print_engine_summary(&engine, secs, prp).sieved;
    // The GPU phase is over: free the engine's GPU memory, then let the next process start its waves.
    drop(engine);
    drop(lock);
    formats::write_verdicts(verdict.as_ref(), file.hash, &verdicts)?;
    let count = file.numbers.len() as u64;
    let fraction = if count == 0 {
        0.0
    } else {
        out.tested as f64 / count as f64
    };
    eprintln!(
        "g1_fermat[EE]: bits={} count={count} ks={} tested={} ({fraction:.3}) waves={} | {secs:.3}s gpu-phase (lock wait {lock_wait:.2}s) | {:.1} tests/s | prp={} gec_alarm={}",
        file.bits,
        sizes.len(),
        out.tested,
        out.waves,
        out.tested.saturating_sub(sieved) as f64 / secs.max(1e-9),
        prp,
        alarms,
    );
    Ok(ExitCode::SUCCESS)
}

/// The early-exit flags only mean something to the verdict command.
fn reject_ee_flags(a: &Args, sub: &str) -> Result<(), String> {
    if a.ee.is_some() || a.bins {
        return Err(usage_err(format!(
            "--ee and --bins are not valid for `megamath {sub}`"
        )));
    }
    Ok(())
}

fn cmd_canary(mut a: Args) -> Result<ExitCode, String> {
    reject_ee_flags(&a, "canary")?;
    // A canary is there to test the GPU, whatever the size of its numbers.
    a.opts.cpu_max_bits = 0;
    let [cand, expected] = a.positional.as_slice() else {
        return Err(usage_err("expected CAND and EXPECTED"));
    };
    let file = formats::read_candidates(cand.as_ref())?;
    let expected_file = formats::read_verdicts(expected.as_ref())?;
    if expected_file.batch_hash != file.hash {
        return Err(format!(
            "megamath: {expected} answers other candidates than {cand}: its batch hash does not match"
        ));
    }
    let want = expected_file.codes;
    if let Some(msg) = canary::length_failure(file.numbers.len(), want.len()) {
        eprintln!("megamath: canary FAILED: {msg}");
        return Ok(ExitCode::from(1));
    }
    let (lock, _) = take_lock(a.lock.as_deref())?;
    let run = match run_engine(a.opts, &file.numbers) {
        Ok(run) => run,
        Err(e) => return Ok(e.report()),
    };
    drop(lock);
    let failed = canary::failures(&run.verdicts, &want, &run.report, run.gpu_active);
    if failed.is_empty() {
        eprintln!(
            "megamath: canary ok: all {} verdicts match",
            run.verdicts.len()
        );
        Ok(ExitCode::SUCCESS)
    } else {
        for f in &failed {
            eprintln!("megamath: canary FAILED: {f}");
        }
        Ok(ExitCode::from(1))
    }
}

/// The `--limbs` spelling of `choice`.
fn choice_name(choice: tune::SchemeChoice) -> &'static str {
    match choice {
        tune::SchemeChoice::Auto => "auto",
        tune::SchemeChoice::Only(s) => s.name(),
    }
}

fn cmd_tune(a: Args) -> Result<ExitCode, String> {
    reject_ee_flags(&a, "tune")?;
    if !a.positional.is_empty() {
        return Err(usage_err("tune takes no positional arguments"));
    }
    let (_lock, _) = take_lock(a.lock.as_deref())?; // held until the tuning run ends
    let gpu = Gpu::open(&a.opts.selector).map_err(|e| format!("megamath: no GPU: {e}"))?;
    println!("adapter: {}", gpu.describe());
    // Tuning is per limb class: test and time at the class's representative length.
    let (class, bits) = (
        tune::limb_class(a.bits),
        tune::class_bits(tune::limb_class(a.bits)),
    );
    let choice = a.opts.scheme;
    let cands = tune::candidates(&gpu, bits, choice);
    if cands.is_empty() {
        return Err(format!(
            "megamath: no kernel configuration fits {} for {} bits with --limbs {}",
            gpu.describe(),
            a.bits,
            choice_name(choice)
        ));
    }
    // One reference set for every row's self-test (bits is a class representative, at least 48).
    let answers = validate::KnownAnswers::for_bits(bits).map_err(|e| format!("megamath: {e}"))?;
    println!(
        "{} bits: limb class {class}, tuned at {bits} bits, --limbs {}, {} candidate configurations",
        a.bits,
        choice_name(choice),
        cands.len()
    );
    println!(
        "{:>6} {:>4} {:>5} {:>16}  status",
        "scheme", "tpi", "wg", "squarings/s"
    );
    let mut best: Option<(f64, KernelConfig)> = None;
    for cfg in cands {
        // `s` marks the symmetric squaring, `sp` the symmetric squaring with packed operands.
        let scheme = match (cfg.squaring, cfg.packing) {
            (Squaring::Fused, _) => cfg.scheme.name().to_string(),
            (Squaring::Symmetric, Packing::Limbs) => format!("{}s", cfg.scheme.name()),
            (Squaring::Symmetric, Packing::Pairs) => format!("{}sp", cfg.scheme.name()),
        };
        let outcome = pollster::block_on(validate::self_test_with(&gpu, cfg, &answers))
            .and_then(|()| pollster::block_on(tune::measure(&gpu, cfg)));
        match outcome {
            Ok(rate) => {
                println!(
                    "{scheme:>6} {:>4} {:>5} {:>16.0}  ok",
                    cfg.tpi, cfg.wg, rate
                );
                if best.as_ref().is_none_or(|(r, _)| rate > *r) {
                    best = Some((rate, cfg));
                }
            }
            Err(e) => {
                println!(
                    "{scheme:>6} {:>4} {:>5} {:>16}  FAILED: {e}",
                    cfg.tpi, cfg.wg, "-"
                );
                if let Err(problem) = gpu.check_health() {
                    return Err(format!(
                        "megamath: the GPU failed during tuning ({problem}); nothing cached, rerun `megamath tune`"
                    ));
                }
            }
        }
    }
    match best {
        Some((rate, cfg)) => {
            println!(
                "best: scheme {}{} tpi {} wg {} at {rate:.0} squarings/s",
                cfg.scheme.name(),
                match (cfg.squaring, cfg.packing) {
                    (Squaring::Fused, _) => "",
                    (Squaring::Symmetric, Packing::Limbs) => " (symmetric squaring)",
                    (Squaring::Symmetric, Packing::Pairs) =>
                        " (symmetric squaring, packed operands)",
                },
                cfg.tpi,
                cfg.wg
            );
            match &a.opts.cache {
                Some(path) => {
                    tune::store(&gpu, bits, choice, &cfg, rate, &FileCache::new(path));
                    println!("cached in {}", path.display());
                }
                None => println!("not cached (--no-cache, or no cache location)"),
            }
            Ok(ExitCode::SUCCESS)
        }
        None => Err("megamath: no configuration passed the self-test".into()),
    }
}

fn real_main() -> Result<ExitCode, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let (sub, rest) = match raw.first().map(String::as_str) {
        Some(s @ ("canary" | "tune")) => (s, &raw[1..]),
        _ => ("", &raw[..]),
    };
    if rest.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    if raw.is_empty() {
        return Err(usage_err("expected CAND and VERDICT (or a subcommand)"));
    }
    let args = parse_args(rest)?;
    match sub {
        "canary" => cmd_canary(args),
        "tune" => cmd_tune(args),
        _ => cmd_verdicts(args),
    }
}

fn main() -> ExitCode {
    match real_main() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Result<Args, String> {
        let raw: Vec<String> = list.iter().map(|s| s.to_string()).collect();
        parse_args(&raw)
    }

    #[test]
    fn gec_is_a_flag_without_a_value_and_inject_is_still_unsupported() {
        assert!(args(&["c", "v", "--gec", "--no-cache"]).unwrap().opts.gec);
        assert!(!args(&["c", "v", "--no-cache"]).unwrap().opts.gec);
        assert!(args(&["c", "v", "--gec=1"]).is_err());
        let err = args(&["c", "v", "--inject", "1", "3"]).err().unwrap();
        assert!(
            err.contains("--inject") && err.contains("not supported"),
            "{err}"
        );
    }

    /// Input and configuration problems exit 2, a failure while testing exits 3, so a caller can tell a
    /// bad request from a device that gave up.
    #[test]
    fn run_errors_map_to_distinct_exit_statuses() {
        assert_eq!(RunError::Config("x".into()).status(), 2);
        assert_eq!(RunError::Failed("x".into()).status(), 3);
    }
}
