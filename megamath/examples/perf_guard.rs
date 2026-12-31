//! Performance guard: throughput of the `Fermat` method on the CPU and on the GPU, written per device
//! and optionally compared with a stored baseline.
//!
//!   cargo run --release -p megamath --example perf_guard -- [--bits N] [--cpu-count N] [--gpu-count N]
//!       [--repeats N] [--out FILE] [--baseline FILE] [--margin F] [--strict] [--no-subgroups]
//!
//! Each line is `method<TAB>device<TAB>bits<TAB>count<TAB>tests_per_sec` (the best of `--repeats` runs
//! after a warm-up that builds the runner and compiles the kernels; tuning is not timed). `--out FILE`
//! writes them with `#` comment lines naming the adapter and driver. `--baseline FILE` compares by the
//! first three fields: a rate more than `--margin` (default 0.15, a fraction) below the baseline is
//! reported as `REGRESSION`, a rate more than the margin above it as `faster`, anything else as `ok`,
//! and a method on a device the baseline lacks as `new`. The exit status is 0 whatever the
//! comparison says unless `--strict` is given, because a shared or busy machine is noisy: the report
//! is for a person to read, not a gate. The baseline is only meaningful on the hardware it was
//! measured on: the CPU line is keyed by the thread count and the processor's name (what the
//! operating system reports; on Windows that is the family, model and stepping), so a baseline from
//! another processor shows as `new` instead of being compared.
//!
//! `--no-subgroups` opens the device as if the adapter had no subgroups, so the one-lane kernels are
//! measured; the method is then `Fermat/gpu-no-subgroups`.

#[path = "../tests/common/gpu_env.rs"]
mod gpu_env;

use megamath::prelude::*;
use megamath_support::{XorShift64, random_odd_modulus};
use num_bigint::BigUint;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

struct Args {
    bits: u32,
    cpu_count: usize,
    gpu_count: usize,
    repeats: u32,
    out: Option<String>,
    baseline: Option<String>,
    margin: f64,
    strict: bool,
    no_subgroups: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        bits: 2029,
        cpu_count: 256,
        gpu_count: 16_384,
        repeats: 3,
        out: None,
        baseline: None,
        margin: 0.15,
        strict: false,
        no_subgroups: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match flag.as_str() {
            "--bits" => a.bits = value(&flag)?.parse().map_err(|e| format!("--bits: {e}"))?,
            "--cpu-count" => {
                a.cpu_count = value(&flag)?
                    .parse()
                    .map_err(|e| format!("--cpu-count: {e}"))?
            }
            "--gpu-count" => {
                a.gpu_count = value(&flag)?
                    .parse()
                    .map_err(|e| format!("--gpu-count: {e}"))?
            }
            "--repeats" => {
                a.repeats = value(&flag)?
                    .parse()
                    .map_err(|e| format!("--repeats: {e}"))?
            }
            "--out" => a.out = Some(value(&flag)?),
            "--baseline" => a.baseline = Some(value(&flag)?),
            "--margin" => {
                a.margin = value(&flag)?
                    .parse()
                    .map_err(|e| format!("--margin: {e}"))?
            }
            "--strict" => a.strict = true,
            "--no-subgroups" => a.no_subgroups = true,
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if a.bits < 2 || a.repeats == 0 || !(0.0..1.0).contains(&a.margin) {
        return Err("--bits at least 2, --repeats at least 1, --margin in [0, 1)".into());
    }
    Ok(a)
}

/// One measurement.
struct Row {
    method: &'static str,
    device: String,
    bits: u32,
    count: usize,
    rate: f64,
}

impl Row {
    fn key(&self) -> String {
        format!("{}\t{}\t{}", self.method, self.device, self.bits)
    }

    fn line(&self) -> String {
        format!("{}\t{}\t{:.1}", self.key(), self.count, self.rate)
    }
}

/// `text` on one line, with any run of whitespace (tabs included, they separate the fields of a
/// baseline line) as one space.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The first `model name` of a Linux `/proc/cpuinfo`.
fn model_from_cpuinfo(text: &str) -> Option<String> {
    text.lines()
        .find_map(|l| l.strip_prefix("model name"))
        .and_then(|rest| rest.split_once(':'))
        .map(|(_, name)| one_line(name))
        .filter(|name| !name.is_empty())
}

/// The processor's name as the operating system reports it, or `unknown cpu`. Nothing here needs
/// `unsafe` or a dependency: Windows has it in the environment (family, model and stepping, not a
/// marketing name), Linux in `/proc/cpuinfo`, macOS from `sysctl`.
fn cpu_model() -> String {
    let found = if cfg!(windows) {
        std::env::var("PROCESSOR_IDENTIFIER")
            .ok()
            .map(|v| one_line(&v))
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|v| one_line(&v))
    } else {
        std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|t| model_from_cpuinfo(&t))
    };
    found
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "unknown cpu".to_string())
}

fn numbers(count: usize, bits: u32, seed: u64) -> Vec<BigUint> {
    let mut rng = XorShift64::new(seed);
    (0..count)
        .map(|_| random_odd_modulus(&mut rng, bits))
        .collect()
}

/// Tests per second of `test` over `ns`: the best of `repeats` runs after one warm-up on a few numbers.
fn rate(test: &mut Fermat, ns: &[BigUint], repeats: u32) -> Result<f64, Error> {
    pollster::block_on(test.verdicts(&ns[..ns.len().min(64)]))?;
    let mut best = 0.0f64;
    for _ in 0..repeats {
        let t = Instant::now();
        let verdicts = pollster::block_on(test.verdicts(ns))?;
        let secs = t.elapsed().as_secs_f64();
        assert_eq!(verdicts.len(), ns.len());
        best = best.max(ns.len() as f64 / secs.max(1e-9));
    }
    Ok(best)
}

fn measure(a: &Args) -> (Vec<Row>, Vec<String>) {
    let mut rows = Vec::new();
    let mut notes = Vec::new();

    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let model = cpu_model();
    notes.push(format!("cpu: {model}, {threads} threads"));
    let ns = numbers(a.cpu_count, a.bits, 0x9E7F_0001);
    let mut cpu = Fermat::cpu(0);
    match rate(&mut cpu, &ns, a.repeats) {
        Ok(r) => rows.push(Row {
            method: "Fermat/cpu",
            device: format!("cpu x{threads} {model}"),
            bits: a.bits,
            count: ns.len(),
            rate: r,
        }),
        Err(e) => notes.push(format!("Fermat/cpu failed: {e}")),
    }

    let (method, selector) = if a.no_subgroups {
        (
            "Fermat/gpu-no-subgroups",
            gpu_env::selector_without_subgroups(),
        )
    } else {
        ("Fermat/gpu", gpu_env::selector())
    };
    match gpu_env::open_with(&selector) {
        Err(e) => notes.push(format!("no GPU, {method} not measured: {e}")),
        Ok(gpu) => {
            let device = format!("{} [{:?}]", gpu.info.name, gpu.info.backend);
            notes.push(format!(
                "adapter: {device}, driver {} {}",
                gpu.info.driver, gpu.info.driver_info
            ));
            let ns = numbers(a.gpu_count, a.bits, 0x9E7F_0002);
            let tuned = pollster::block_on(Fermat::tuned(Arc::new(gpu), a.bits, None));
            match tuned.and_then(|mut t| rate(&mut t, &ns, a.repeats).map(|r| (t.executor(), r))) {
                Ok((executor, r)) => {
                    if let Executor::Gpu(cfg) = executor {
                        notes.push(format!("tuned shape: {cfg:?}"));
                    }
                    rows.push(Row {
                        method,
                        device,
                        bits: a.bits,
                        count: ns.len(),
                        rate: r,
                    });
                }
                Err(e) => notes.push(format!("{method} failed: {e}")),
            }
        }
    }
    (rows, notes)
}

/// The baseline's `(count, rate)` by `method<TAB>device<TAB>bits`.
fn read_baseline(path: &str) -> Result<BTreeMap<String, (usize, f64)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut map = BTreeMap::new();
    for line in text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let f: Vec<&str> = line.split('\t').collect();
        let [method, device, bits, count, rate] = f[..] else {
            return Err(format!("{path}: not a baseline line: {line:?}"));
        };
        let rate: f64 = rate.parse().map_err(|e| format!("{path}: {line:?}: {e}"))?;
        let count: usize = count
            .parse()
            .map_err(|e| format!("{path}: {line:?}: {e}"))?;
        map.insert(format!("{method}\t{device}\t{bits}"), (count, rate));
    }
    Ok(map)
}

/// How `rate` compares with `baseline` at `margin`.
fn verdict(rate: f64, baseline: f64, margin: f64) -> &'static str {
    if rate < baseline * (1.0 - margin) {
        "REGRESSION"
    } else if rate > baseline * (1.0 + margin) {
        "faster"
    } else {
        "ok"
    }
}

fn main() -> std::process::ExitCode {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("perf_guard: {e}");
            return std::process::ExitCode::from(2);
        }
    };
    let (rows, notes) = measure(&a);
    let mut out = String::new();
    for n in &notes {
        out.push_str(&format!("# {n}\n"));
    }
    for r in &rows {
        out.push_str(&r.line());
        out.push('\n');
    }
    print!("{out}");
    if let Some(path) = &a.out
        && let Err(e) = std::fs::write(path, &out)
    {
        eprintln!("perf_guard: cannot write {path}: {e}");
        return std::process::ExitCode::from(2);
    }
    let mut regressions = 0;
    if let Some(path) = &a.baseline {
        let baseline = match read_baseline(path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("perf_guard: {e}");
                return std::process::ExitCode::from(2);
            }
        };
        println!("# against {path}, margin {:.0}%", a.margin * 100.0);
        for r in &rows {
            match baseline.get(&r.key()) {
                None => println!(
                    "new\t{}\t{:.1} tests/s (not in the baseline)",
                    r.key(),
                    r.rate
                ),
                Some(&(count, _)) if count != r.count => println!(
                    "skipped\t{}\tbatch of {} numbers, the baseline's is {count}: not comparable",
                    r.key(),
                    r.count
                ),
                Some(&(_, base)) => {
                    let v = verdict(r.rate, base, a.margin);
                    regressions += usize::from(v == "REGRESSION");
                    println!(
                        "{v}\t{}\t{:.1} tests/s vs {base:.1} ({:+.1}%)",
                        r.key(),
                        r.rate,
                        (r.rate / base - 1.0) * 100.0
                    );
                }
            }
        }
    }
    if regressions > 0 && a.strict {
        return std::process::ExitCode::from(1);
    }
    std::process::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_margin_decides_between_regression_ok_and_faster() {
        assert_eq!(verdict(84.0, 100.0, 0.15), "REGRESSION");
        assert_eq!(verdict(85.0, 100.0, 0.15), "ok");
        assert_eq!(verdict(100.0, 100.0, 0.15), "ok");
        assert_eq!(verdict(114.0, 100.0, 0.15), "ok");
        assert_eq!(verdict(116.0, 100.0, 0.15), "faster");
    }

    #[test]
    fn a_baseline_is_read_by_method_device_and_bits_and_comments_are_skipped() {
        let dir = std::env::temp_dir().join(format!("perf-guard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("b.tsv");
        std::fs::write(
            &path,
            "# adapter: X\nFermat/cpu\tcpu x4\t2029\t256\t100.5\n\nFermat/gpu\tA [Vulkan]\t2029\t16384\t900\n",
        )
        .unwrap();
        let b = read_baseline(path.to_str().unwrap()).unwrap();
        assert_eq!(b.len(), 2);
        assert_eq!(b["Fermat/cpu\tcpu x4\t2029"], (256, 100.5));
        let row = Row {
            method: "Fermat/gpu",
            device: "A [Vulkan]".into(),
            bits: 2029,
            count: 16384,
            rate: 1.0,
        };
        assert_eq!(b[&row.key()], (16384, 900.0));
        std::fs::write(&path, "Fermat/cpu\tonly two\n").unwrap();
        assert!(read_baseline(path.to_str().unwrap()).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_processor_name_comes_out_on_one_line_without_tabs() {
        assert_eq!(
            one_line("  AMD64 Family 25\tModel 33,\n  Stepping 2 "),
            "AMD64 Family 25 Model 33, Stepping 2"
        );
        let cpuinfo = "processor\t: 0\nvendor_id\t: X\nmodel name\t: Some  CPU @ 3.0GHz\nmodel name\t: other\n";
        assert_eq!(
            model_from_cpuinfo(cpuinfo).as_deref(),
            Some("Some CPU @ 3.0GHz")
        );
        assert_eq!(model_from_cpuinfo("processor\t: 0\n"), None);
        assert_eq!(model_from_cpuinfo("model name\t:  \n"), None);
        let here = cpu_model();
        assert!(!here.is_empty() && !here.contains(['\t', '\n']), "{here:?}");
    }

    #[test]
    fn the_same_thread_count_on_another_processor_is_another_key() {
        let row = |device: &str| Row {
            method: "Fermat/cpu",
            device: device.into(),
            bits: 2029,
            count: 256,
            rate: 1.0,
        };
        assert_ne!(row("cpu x16 A").key(), row("cpu x16 B").key());
        assert_eq!(row("cpu x16 A").key(), row("cpu x16 A").key());
    }
}
