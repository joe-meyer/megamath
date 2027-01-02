//! Repeatable end-to-end benchmark of the Fermat engine ([`Hybrid`], what the `megamath` binary runs):
//! several sizes, mixed batches, the CPU and the GPU with each limb scheme, medians with their spread.
//!
//!   cargo run --release -p megamath --example bench -- [--bits LIST] [--mix LIST]... [--methods LIST]
//!       [--rounds N] [--count N] [--secs S] [--out FILE]
//!   cargo run --release -p megamath --example bench -- --summarize FILE...
//!
//! - `--bits 64,1024,2029`: the sizes, each a batch of random odd numbers of one length;
//! - `--mix 512,1024,2029`: one batch that interleaves equal shares of these lengths (repeatable);
//! - `--methods cpu,gpu,gpu-13,gpu-32`: the CPU engine; the GPU engine with the limb scheme the tuner
//!   picks, and with each scheme forced. Default `cpu,gpu`;
//! - `--rounds N` (default 9): how often each case is timed;
//! - `--count N`: numbers a batch. The default depends on the size only (see [`default_count`]), so
//!   that every device gets the same work; the CPU gets the first part of the GPU's batch at the
//!   larger sizes;
//! - `--secs S` (default 0.25): how long a sample lasts at least. Use 30 or more for the rate of a long run:
//!   a device that stalls every few seconds does so in some short samples and not in others;
//! - `--out FILE`: also writes every line to FILE as it comes, so a run that is stopped keeps its samples.
//!
//! Every case first runs untimed, which tunes and compiles. Then each round times every case once, in an
//! order shuffled anew each round and in each process, so a clock or temperature drift spreads over all
//! cases instead of hitting the last ones. Before its sample a case runs untimed for two seconds (at least one
//! call), because an idle device starts at a fraction of its clock, and what ran before decides how much is
//! left of it: a sample is the rate of a case that keeps running. It repeats its call until `--secs`
//! have passed and is the mean of those calls. The verdicts of every call are checked against the CPU's
//! (at the larger sizes those of the first part of a GPU batch), and a GPU case that fell back to the CPU,
//! or disagreed with its re-check, is an error.
//!
//! The output is one line a sample, `device method bits count round secs clock_mhz temp_c`
//! (tab-separated, `secs` for one batch), after `#` lines with the device, the driver and the tuned
//! kernels, and then the summary. `--summarize` merges the files of several processes: each one tunes for
//! itself, so their medians also show what the tuner's choice and a new process change. `clock_mhz` and
//! `temp_c` are the medians of the GPU's readings during the sample (`-` when there is no source: it takes
//! `nvidia-smi` for NVIDIA and Linux's sysfs for AMD, both found by the PCI address that Vulkan reports).
//!
//! `MEGAMATH_ADAPTER` and `MEGAMATH_BACKEND` pick the device. Nothing else should run on the machine.

#[path = "../tests/common/gpu_env.rs"]
mod gpu_env;

use megamath::executor::cpu::fermat_batch;
use megamath::executor::gpu::Gpu;
use megamath::observe::Silent;
use megamath::policy::{Backend, Hybrid, Options};
use megamath::primality::{PrimalityTest, Verdict};
use megamath::scheme::LimbScheme;
use megamath::tune::{self, Cache, MemoryCache, SchemeChoice};
use megamath_support::{XorShift64, random_odd_modulus};
use num_bigint::BigUint;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write as _};
use std::path::PathBuf;
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const USAGE: &str = "usage: bench [--bits LIST] [--mix LIST]... [--methods cpu,gpu,gpu-13,gpu-32] [--rounds N] [--count N] [--secs S] [--out FILE]
       bench --summarize FILE...";

/// How often the GPU's clock and temperature are read.
const READ_EVERY: Duration = Duration::from_millis(100);

/// How long a case runs untimed before its sample. A laptop's GPU needed more than half a second to reach
/// its full clock after work on the CPU.
const SPIN_UP: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    Cpu,
    Gpu(SchemeChoice),
}

impl Method {
    fn parse(name: &str) -> Result<Method, String> {
        match name {
            "cpu" => Ok(Method::Cpu),
            "gpu" => Ok(Method::Gpu(SchemeChoice::Auto)),
            "gpu-13" => Ok(Method::Gpu(SchemeChoice::Only(LimbScheme::Limb13))),
            "gpu-32" => Ok(Method::Gpu(SchemeChoice::Only(LimbScheme::Limb32))),
            _ => Err(format!("unknown method {name}")),
        }
    }

    fn name(self) -> String {
        match self {
            Method::Cpu => "cpu".into(),
            Method::Gpu(SchemeChoice::Auto) => "gpu".into(),
            Method::Gpu(SchemeChoice::Only(s)) => format!("gpu-{}", s.name()),
        }
    }
}

struct Args {
    /// The batches: one length each, or the lengths of a mixed one.
    sizes: Vec<Vec<u32>>,
    methods: Vec<Method>,
    rounds: u32,
    count: Option<usize>,
    /// A sample repeats its call until this much time has passed.
    sample: Duration,
    out: Option<String>,
}

fn parse_list(text: &str) -> Result<Vec<u32>, String> {
    text.split(',')
        .map(|t| match t.trim().parse() {
            Ok(bits) if bits >= 2 => Ok(bits),
            _ => Err(format!("{t:?} is not a bit length of at least 2")),
        })
        .collect()
}

fn parse_args(raw: &[String]) -> Result<Args, String> {
    let mut a = Args {
        sizes: Vec::new(),
        methods: vec![Method::Cpu, Method::Gpu(SchemeChoice::Auto)],
        rounds: 9,
        count: None,
        sample: Duration::from_millis(250),
        out: None,
    };
    let mut mixes = Vec::new();
    let mut it = raw.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let positive = || match value.parse::<u32>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(format!("{flag} needs a positive number, got {value:?}")),
        };
        match flag.as_str() {
            "--bits" => a.sizes = parse_list(value)?.into_iter().map(|b| vec![b]).collect(),
            "--mix" => mixes.push(parse_list(value)?),
            "--methods" => {
                a.methods = value
                    .split(',')
                    .map(|m| Method::parse(m.trim()))
                    .collect::<Result<_, _>>()?
            }
            "--rounds" => a.rounds = positive()?,
            "--count" => a.count = Some(positive()? as usize),
            "--secs" => {
                a.sample = value
                    .parse()
                    .ok()
                    .and_then(|s| Duration::try_from_secs_f64(s).ok())
                    .filter(|s| !s.is_zero())
                    .ok_or_else(|| format!("--secs needs a positive number, got {value:?}"))?
            }
            "--out" => a.out = Some(value.clone()),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    a.sizes.extend(mixes);
    if a.sizes.is_empty() {
        a.sizes = [64, 128, 256, 512, 1024, 2029].map(|b| vec![b]).into();
    }
    Ok(a)
}

fn label(size: &[u32]) -> String {
    let parts: Vec<String> = size.iter().map(u32::to_string).collect();
    parts.join("+")
}

/// Numbers a batch by the largest length in it: enough for a fast GPU to take a good part of a second,
/// few enough for a CPU to finish in seconds.
fn default_count(bits: u32, method: Method) -> usize {
    match (bits, method) {
        (..=128, _) => 1 << 20,
        (..=256, _) => 1 << 19,
        (..=512, Method::Cpu) => 1 << 17,
        (..=512, _) => 1 << 18,
        (..=1024, Method::Cpu) => 1 << 15,
        (_, Method::Cpu) => 1 << 13,
        (..=2048, _) => 1 << 17,
        (_, _) => 1 << 15,
    }
}

/// `count` random odd numbers, the lengths of `size` taking turns. A shorter batch is the beginning of a
/// longer one.
fn numbers(size: &[u32], count: usize) -> Vec<BigUint> {
    let mut rng = XorShift64::new(0xBE4C_0001);
    (0..count)
        .map(|i| random_odd_modulus(&mut rng, size[i % size.len()]))
        .collect()
}

/// One reading of the GPU: clock in MHz, temperature in degrees Celsius.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Reading {
    at: Instant,
    mhz: f64,
    celsius: f64,
}

/// Reads the GPU's clock and temperature in the background until it is dropped.
struct Monitor {
    readings: Arc<Mutex<Vec<Reading>>>,
    stop: Arc<AtomicBool>,
    child: Option<Child>,
}

impl Monitor {
    /// A monitor for the device at `pci` (`0000:01:00.0`), or `None` when there is no source for it.
    fn start(pci: &str) -> Option<Monitor> {
        if pci.is_empty() {
            return None;
        }
        Monitor::sysfs(pci).or_else(|| Monitor::nvidia_smi(pci))
    }

    fn sysfs(pci: &str) -> Option<Monitor> {
        let hwmon = std::fs::read_dir(format!("/sys/bus/pci/devices/{pci}/hwmon")).ok()?;
        let dir: PathBuf = hwmon.flatten().next()?.path();
        let read = move || {
            let number = |file: &str| -> Option<f64> {
                let text = std::fs::read_to_string(dir.join(file)).ok()?;
                text.trim().parse().ok()
            };
            Some((
                number("freq1_input")? / 1e6,
                number("temp1_input")? / 1000.0,
            ))
        };
        read()?;
        let (readings, stop) = (Arc::default(), Arc::new(AtomicBool::new(false)));
        let (sink, stopped) = (Arc::clone(&readings), Arc::clone(&stop));
        std::thread::spawn(move || {
            while !stopped.load(Ordering::Relaxed) {
                if let Some((mhz, celsius)) = read() {
                    push(&sink, mhz, celsius);
                }
                std::thread::sleep(READ_EVERY);
            }
        });
        Some(Monitor {
            readings,
            stop,
            child: None,
        })
    }

    fn nvidia_smi(pci: &str) -> Option<Monitor> {
        let query = ["--query-gpu=clocks.sm,temperature.gpu", "-i", pci];
        let format = "--format=csv,noheader,nounits";
        let once = Command::new("nvidia-smi")
            .args(query)
            .arg(format)
            .output()
            .ok()?;
        parse_smi(&String::from_utf8(once.stdout).ok()?)?;
        let mut child = Command::new("nvidia-smi")
            .args(query)
            .arg(format)
            .arg(format!("-lms={}", READ_EVERY.as_millis()))
            .stdout(Stdio::piped())
            .spawn()
            .ok()?;
        let lines = BufReader::new(child.stdout.take()?).lines();
        let (readings, stop) = (Arc::default(), Arc::new(AtomicBool::new(false)));
        let sink = Arc::clone(&readings);
        std::thread::spawn(move || {
            for line in lines.map_while(Result::ok) {
                if let Some((mhz, celsius)) = parse_smi(&line) {
                    push(&sink, mhz, celsius);
                }
            }
        });
        Some(Monitor {
            readings,
            stop,
            child: Some(child),
        })
    }

    /// The median clock and temperature between `from` and `to`, if anything was read then.
    fn during(&self, from: Instant, to: Instant) -> Option<(f64, f64)> {
        let readings = self.readings.lock().unwrap();
        let inside: Vec<Reading> = readings
            .iter()
            .copied()
            .filter(|r| from <= r.at && r.at <= to)
            .collect();
        (!inside.is_empty()).then(|| {
            let of =
                |f: fn(&Reading) -> f64| quantile(&inside.iter().map(f).collect::<Vec<_>>(), 0.5);
            (of(|r| r.mhz), of(|r| r.celsius))
        })
    }
}

impl Drop for Monitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn push(readings: &Mutex<Vec<Reading>>, mhz: f64, celsius: f64) {
    readings.lock().unwrap().push(Reading {
        at: Instant::now(),
        mhz,
        celsius,
    });
}

/// `2100, 63` as clock and temperature.
fn parse_smi(line: &str) -> Option<(f64, f64)> {
    let (mhz, celsius) = line.trim().split_once(',')?;
    Some((mhz.trim().parse().ok()?, celsius.trim().parse().ok()?))
}

/// A cache the program can read while the engine owns it.
struct Shared(Arc<MemoryCache>);

impl Cache for Shared {
    fn lookup(&self, key: &str) -> Option<String> {
        self.0.lookup(key)
    }

    fn store(&self, key: &str, value: &str) {
        self.0.store(key, value);
    }
}

/// One timed call.
#[derive(Clone, Debug, PartialEq)]
struct Sample {
    device: String,
    method: String,
    bits: String,
    count: usize,
    round: u32,
    secs: f64,
    gpu: Option<(f64, f64)>,
}

impl Sample {
    fn line(&self) -> String {
        let (mhz, celsius) = match self.gpu {
            Some((mhz, celsius)) => (format!("{mhz:.0}"), format!("{celsius:.0}")),
            None => ("-".to_string(), "-".to_string()),
        };
        format!(
            "{}\t{}\t{}\t{}\t{}\t{:.6}\t{mhz}\t{celsius}",
            self.device, self.method, self.bits, self.count, self.round, self.secs
        )
    }

    fn parse(line: &str) -> Option<Sample> {
        let f: Vec<&str> = line.split('\t').collect();
        let [device, method, bits, count, round, secs, mhz, celsius] = f[..] else {
            return None;
        };
        let secs: f64 = secs.parse().ok()?;
        (secs > 0.0).then_some(())?;
        Some(Sample {
            device: device.into(),
            method: method.into(),
            bits: bits.into(),
            count: count.parse().ok()?,
            round: round.parse().ok()?,
            secs,
            gpu: mhz.parse().ok().zip(celsius.parse().ok()),
        })
    }

    fn rate(&self) -> f64 {
        self.count as f64 / self.secs
    }
}

/// The `q` quantile of `values`, interpolated between neighbours. Panics when there are none.
fn quantile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let at = q * (v.len() - 1) as f64;
    let (low, high) = (v[at.floor() as usize], v[at.ceil() as usize]);
    low + (high - low) * at.fract()
}

/// A rate with its thousands separated, and with one decimal below 1,000.
fn tidy(rate: f64) -> String {
    if rate < 1000.0 {
        return format!("{rate:.1}");
    }
    let digits = format!("{rate:.0}");
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A Markdown table over the samples of one or more processes, one row a case: the single lengths in
/// ascending order, then the mixed batches.
fn summary(runs: &[Vec<Sample>]) -> String {
    let mut cases: BTreeMap<_, Vec<Vec<&Sample>>> = BTreeMap::new();
    for (run, samples) in runs.iter().enumerate() {
        for s in samples {
            let lengths: Vec<u32> = s.bits.split('+').flat_map(str::parse).collect();
            let key = (
                lengths.len(),
                lengths,
                &s.bits,
                &s.method,
                &s.device,
                s.count,
            );
            let by_run = cases
                .entry(key)
                .or_insert_with(|| vec![Vec::new(); runs.len()]);
            by_run[run].push(s);
        }
    }
    let mut out = String::from(
        "| device | bits | method | batch | samples | tests/s, median | middle half | min to max | median of each process | GPU MHz | GPU °C |\n|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for ((_, _, bits, method, device, count), by_run) in &cases {
        let rates: Vec<Vec<f64>> = by_run
            .iter()
            .filter(|r| !r.is_empty())
            .map(|r| r.iter().map(|s| s.rate()).collect())
            .collect();
        let all = rates.concat();
        let at = |q| tidy(quantile(&all, q));
        let medians: Vec<String> = rates.iter().map(|r| tidy(quantile(r, 0.5))).collect();
        let gpu: Vec<(f64, f64)> = by_run.iter().flatten().filter_map(|s| s.gpu).collect();
        let range = |f: fn(&(f64, f64)) -> f64| {
            let v: Vec<f64> = gpu.iter().map(f).collect();
            if v.is_empty() {
                return "-".to_string();
            }
            format!("{:.0} to {:.0}", quantile(&v, 0.0), quantile(&v, 1.0))
        };
        out += &format!(
            "| {device} | {bits} | {method} | {count} | {} | {} | {} to {} | {} to {} | {} | {} | {} |\n",
            all.len(),
            at(0.5),
            at(0.25),
            at(0.75),
            at(0.0),
            at(1.0),
            medians.join(", "),
            range(|g| g.0),
            range(|g| g.1),
        );
    }
    out
}

fn summarize(files: &[String]) -> Result<String, String> {
    let mut runs = Vec::new();
    for path in files {
        let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        let samples = text
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| Sample::parse(l).ok_or_else(|| format!("{path}: not a sample: {l:?}")))
            .collect::<Result<Vec<_>, _>>()?;
        runs.push(samples);
    }
    Ok(summary(&runs))
}

/// Numbers to test, and the CPU's verdicts of the first ones.
struct Batch {
    size: String,
    ns: Vec<BigUint>,
    want: Vec<Verdict>,
}

/// An engine, with the tuning cache it fills.
struct Engine {
    method: Method,
    device: String,
    hybrid: Hybrid,
    cache: Arc<MemoryCache>,
}

impl Engine {
    fn open(method: Method, device: String) -> Result<Engine, String> {
        let (backend, scheme) = match method {
            Method::Cpu => (Backend::Cpu, SchemeChoice::Auto),
            Method::Gpu(scheme) => (Backend::Gpu, scheme),
        };
        let cache = Arc::new(MemoryCache::new());
        let hybrid = pollster::block_on(Hybrid::open(
            Options {
                backend,
                scheme,
                selector: gpu_env::selector(),
                poll_timeout: gpu_env::poll_timeout(),
                min_gpu_batch: 1,
                ..Options::default()
            },
            Some(Box::new(Shared(cache.clone()))),
            Box::new(Silent),
        ));
        hybrid.require_backend().map_err(|e| e.to_string())?;
        Ok(Engine {
            method,
            device,
            hybrid,
            cache,
        })
    }

    /// Tests the first `n` numbers of `batch` and returns when the call started and ended. An error when a
    /// verdict is not the CPU's or the work did not run where it should.
    fn run(&mut self, batch: &Batch, n: usize) -> Result<(Instant, Instant), String> {
        let (ns, want) = (&batch.ns[..n], &batch.want[..batch.want.len().min(n)]);
        let start = Instant::now();
        let got = pollster::block_on(self.hybrid.verdicts(ns))
            .map_err(|e| self.at(batch, &e.to_string()))?;
        let end = Instant::now();
        if got.len() != ns.len() || got[..want.len()] != *want {
            return Err(self.at(batch, "the verdicts differ from the CPU's"));
        }
        let r = self.hybrid.report();
        let strays = match self.method {
            Method::Cpu => r.gpu_tests,
            Method::Gpu(_) => r.cpu_tests,
        };
        if strays + r.gpu_errors + r.device_losses + r.prp_disagreements + r.composite_disagreements
            > 0
        {
            return Err(self.at(batch, &format!("the engine did not run as asked: {r:?}")));
        }
        Ok((start, end))
    }

    fn at(&self, batch: &Batch, error: &str) -> String {
        format!("{} at {} bits: {error}", self.method.name(), batch.size)
    }

    /// Repeats the call, untimed, for [`SPIN_UP`].
    fn spin_up(&mut self, batch: &Batch, n: usize) -> Result<(), String> {
        let start = Instant::now();
        while start.elapsed() < SPIN_UP {
            self.run(batch, n)?;
        }
        Ok(())
    }

    /// Repeats the call until `least` has passed: when the first one started, when the last one ended, and the mean
    /// seconds of one.
    fn sample(
        &mut self,
        batch: &Batch,
        n: usize,
        least: Duration,
    ) -> Result<(Instant, Instant, f64), String> {
        let (first, mut last) = self.run(batch, n)?;
        let (mut busy, mut calls) = (last - first, 1);
        while busy < least {
            let (start, end) = self.run(batch, n)?;
            busy += end - start;
            calls += 1;
            last = end;
        }
        Ok((first, last, busy.as_secs_f64() / f64::from(calls)))
    }
}

fn measure(a: &Args, emit: &mut dyn FnMut(&str)) -> Result<Vec<Sample>, String> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let wants_gpu = a.methods.iter().any(|m| *m != Method::Cpu);
    let gpu: Option<Gpu> = wants_gpu.then(gpu_env::open).transpose()?;
    let gpu_name = gpu
        .as_ref()
        .map(|g| format!("{} [{:?}]", g.info.name, g.info.backend));
    let monitor = gpu
        .as_ref()
        .and_then(|g| Monitor::start(&g.info.device_pci_bus_id));
    if let Some(g) = &gpu {
        emit(&format!(
            "# gpu: {}, driver {} {}, clock and temperature {}",
            gpu_name.as_deref().unwrap_or_default(),
            g.info.driver,
            g.info.driver_info,
            if monitor.is_some() {
                "read"
            } else {
                "not available"
            }
        ));
    }
    emit(&format!("# cpu: {threads} threads"));
    if let Ok(load) = std::fs::read_to_string("/proc/loadavg") {
        let minute = load.split(' ').next().unwrap_or_default();
        emit(&format!("# load average before the start: {minute}"));
    }

    let mut engines = Vec::new();
    for &method in &a.methods {
        let device = match method {
            Method::Cpu => format!("cpu x{threads}"),
            Method::Gpu(_) => gpu_name.clone().unwrap_or_default(),
        };
        engines.push(Engine::open(method, device).map_err(|e| format!("{}: {e}", method.name()))?);
    }

    let mut batches = Vec::new();
    let mut cases = Vec::new();
    for size in &a.sizes {
        let longest = size.iter().copied().max().unwrap_or(2);
        let count = |m| a.count.unwrap_or_else(|| default_count(longest, m));
        let most = a.methods.iter().map(|&m| count(m)).max().unwrap_or(1);
        let ns = numbers(size, most);
        let known = most.min(count(Method::Cpu));
        let batch = Batch {
            size: label(size),
            want: fermat_batch(&ns[..known], 0),
            ns,
        };
        for (e, engine) in engines.iter_mut().enumerate() {
            let n = count(engine.method);
            let tuned = engine.hybrid.report().tune_secs;
            engine.run(&batch, n)?;
            if let (Method::Gpu(scheme), Some(g)) = (engine.method, &gpu) {
                let kernels: Vec<String> = size
                    .iter()
                    .filter_map(|&b| engine.cache.lookup(&tune::cache_key(g, b, scheme)))
                    .map(|v| match v.split_once('|') {
                        Some((kernel, rate)) => {
                            format!("{kernel} at {}", tidy(rate.parse().unwrap_or(0.0)))
                        }
                        None => v,
                    })
                    .collect();
                emit(&format!(
                    "# tuned {} for {} bits: {} squarings/s (kernel, lanes, workgroup), {:.1} s",
                    engine.method.name(),
                    batch.size,
                    kernels.join(", "),
                    engine.hybrid.report().tune_secs - tuned
                ));
            }
            cases.push((e, batches.len(), n));
        }
        batches.push(batch);
    }

    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |t| t.as_secs());
    emit(&format!("# seed of the order: {seed}"));
    emit(&format!("# a sample lasts at least {:?}", a.sample));
    let mut rng = XorShift64::new(seed);
    let mut samples = Vec::new();
    for round in 1..=a.rounds {
        for i in (1..cases.len()).rev() {
            cases.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        for &(e, b, n) in &cases {
            let (engine, batch) = (&mut engines[e], &batches[b]);
            engine.spin_up(batch, n)?;
            let (start, end, secs) = engine.sample(batch, n, a.sample)?;
            let sample = Sample {
                device: engine.device.clone(),
                method: engine.method.name(),
                bits: batch.size.clone(),
                count: n,
                round,
                secs,
                gpu: monitor
                    .as_ref()
                    .filter(|_| engine.method != Method::Cpu)
                    .and_then(|m| m.during(start, end)),
            };
            emit(&sample.line());
            samples.push(sample);
        }
    }
    Ok(samples)
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if let Some((flag, files)) = raw.split_first()
        && flag == "--summarize"
        && !files.is_empty()
    {
        return match summarize(files) {
            Ok(table) => {
                print!("{table}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("bench: {e}");
                ExitCode::from(2)
            }
        };
    }
    let a = match parse_args(&raw) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("bench: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let mut file = match a.out.as_ref().map(std::fs::File::create).transpose() {
        Ok(file) => file,
        Err(e) => {
            eprintln!("bench: cannot write the output file: {e}");
            return ExitCode::from(2);
        }
    };
    let mut lost = None;
    let result = measure(&a, &mut |line| {
        println!("{line}");
        if let Some(Err(e)) = file.as_mut().map(|f| writeln!(f, "{line}")) {
            lost = Some(e);
        }
    });
    if let Some(e) = lost {
        eprintln!("bench: cannot write the output file: {e}");
        return ExitCode::from(2);
    }
    match result {
        Ok(samples) => {
            print!("\n{}", summary(&[samples]));
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("bench: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(bits: &str, method: &str, secs: f64, gpu: Option<(f64, f64)>) -> Sample {
        Sample {
            device: "A GPU [Vulkan]".into(),
            method: method.into(),
            bits: bits.into(),
            count: 1000,
            round: 1,
            secs,
            gpu,
        }
    }

    #[test]
    fn quantiles_are_interpolated_and_do_not_need_sorted_values() {
        assert_eq!(quantile(&[3.0], 0.5), 3.0);
        assert_eq!(quantile(&[4.0, 1.0, 3.0, 2.0], 0.5), 2.5);
        assert_eq!(quantile(&[5.0, 1.0, 3.0, 2.0, 4.0], 0.25), 2.0);
        assert_eq!(quantile(&[2.0, 1.0], 0.0), 1.0);
        assert_eq!(quantile(&[2.0, 1.0], 1.0), 2.0);
    }

    #[test]
    fn a_sample_survives_its_line_with_and_without_gpu_readings() {
        for gpu in [Some((2100.0, 63.0)), None] {
            let s = sample("512+2029", "gpu-32", 0.25, gpu);
            assert_eq!(Sample::parse(&s.line()), Some(s));
        }
        for bad in [
            "",
            "a\tb",
            "d\tm\t64\t10\t1\t0\t-\t-",
            "d\tm\t64\tx\t1\t2\t-\t-",
        ] {
            assert_eq!(Sample::parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_summary_merges_processes_and_keeps_their_medians_apart() {
        let first = vec![
            sample("64", "gpu", 1.0, Some((2000.0, 60.0))),
            sample("64", "gpu", 0.5, Some((2100.0, 65.0))),
            sample("1024", "gpu", 4.0, None),
            sample("64+128", "gpu", 4.0, None),
            sample("64", "cpu", 2.0, None),
        ];
        let second = vec![sample("64", "gpu", 0.25, None)];
        let table = summary(&[first, second]);
        let rows: Vec<&str> = table.lines().skip(2).collect();
        assert_eq!(
            rows,
            [
                "| A GPU [Vulkan] | 64 | cpu | 1000 | 1 | 500.0 | 500.0 to 500.0 | 500.0 to 500.0 | 500.0 | - | - |",
                "| A GPU [Vulkan] | 64 | gpu | 1000 | 3 | 2,000 | 1,500 to 3,000 | 1,000 to 4,000 | 1,500, 4,000 | 2000 to 2100 | 60 to 65 |",
                "| A GPU [Vulkan] | 1024 | gpu | 1000 | 1 | 250.0 | 250.0 to 250.0 | 250.0 to 250.0 | 250.0 | - | - |",
                "| A GPU [Vulkan] | 64+128 | gpu | 1000 | 1 | 250.0 | 250.0 to 250.0 | 250.0 to 250.0 | 250.0 | - | - |",
            ]
        );
    }

    #[test]
    fn rates_are_grouped_in_thousands() {
        assert_eq!(tidy(12.34), "12.3");
        assert_eq!(tidy(1234.5), "1,234");
        assert_eq!(tidy(81_500.0), "81,500");
        assert_eq!(tidy(1_234_567.0), "1,234,567");
    }

    #[test]
    fn a_mixed_batch_takes_turns_and_a_shorter_one_is_its_beginning() {
        let ns = numbers(&[48, 100], 10);
        let lengths: Vec<u64> = ns.iter().map(BigUint::bits).collect();
        assert_eq!(lengths, [48, 100, 48, 100, 48, 100, 48, 100, 48, 100]);
        assert_eq!(numbers(&[48, 100], 4), ns[..4]);
    }

    #[test]
    fn arguments_are_parsed_and_bad_ones_refused() {
        let args = |line: &str| {
            let raw: Vec<String> = line.split_whitespace().map(String::from).collect();
            parse_args(&raw)
        };
        let a =
            args("--mix 64,2029 --bits 64,128 --methods cpu,gpu-32 --rounds 3 --secs 1.5").unwrap();
        assert_eq!(a.sizes, [vec![64], vec![128], vec![64, 2029]]);
        let names: Vec<String> = a.methods.iter().map(|m| m.name()).collect();
        assert_eq!(names, ["cpu", "gpu-32"]);
        assert_eq!((a.rounds, a.count), (3, None));
        assert_eq!(a.sample, Duration::from_millis(1500));
        for bad in [
            "--bits 1",
            "--bits",
            "--rounds 0",
            "--count x",
            "--secs 0",
            "--secs -1",
            "--secs nan",
            "--methods tpu",
            "--nonsense 1",
        ] {
            assert!(args(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn an_nvidia_smi_line_gives_clock_and_temperature() {
        assert_eq!(parse_smi("2100, 63\n"), Some((2100.0, 63.0)));
        assert_eq!(parse_smi("[N/A], 63"), None);
        assert_eq!(parse_smi("Failed to initialize NVML"), None);
    }
}
