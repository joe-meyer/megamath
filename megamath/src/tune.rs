//! Autotuning: every candidate kernel configuration for an adapter and size is timed, the fastest
//! one that passes the self-test ([`crate::validate`]) wins, and the winner is remembered per
//! adapter and size class in a [`Cache`].
//!
//! Async (a browser cannot block); native callers block with `pollster::block_on`. Nothing here
//! prints: progress goes to an [`Observer`].

use crate::arith::montgomery::{LIMB_BITS, limbs_for_bits};
use crate::error::Error;
use crate::executor::gpu::{Batch, Gpu, Mode};
use crate::kernel::{KernelConfig, MIN_LIMBS, Packing, Squaring, Target, Variant};
use crate::observe::{Event, Observer, Silent};
use crate::primality::Fermat;
use crate::reference::random_values;
use crate::scheme::{Caps, LimbScheme};
use crate::validate::{self, KnownAnswers};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Cooperative widths, offered on devices with subgroups.
const TPIS: [u32; 4] = [4, 8, 16, 32];
/// The width offered on devices without subgroups instead: one lane per number (13-bit limbs only).
const ONE_LANE: [u32; 1] = [1];
const WGS: [u32; 3] = [64, 128, 256];
/// Instances in the timing dispatch on a GPU: the same for every configuration, and enough to fill it.
/// (A fixed number of workgroups gave small workgroups fewer instances, 4,096 at TPI 4 and workgroup
/// 64 against 16,384 at 256, which under-filled the GPU and made them look slower than they are in the
/// engine.) The engine's own dispatches are larger
/// ([`DEFAULT_CAPACITY`](crate::executor::gpu::runner::DEFAULT_CAPACITY)): that spreads the fixed costs
/// thinner but does not change which kernel is fastest, and preparing that many inputs for every
/// candidate would make tuning slower. It is rounded up to whole workgroups. A CPU adapter gets
/// `CPU_MEASURE_GROUPS` workgroups.
const MEASURE_INSTANCES: u32 = 16384;
const CPU_MEASURE_GROUPS: u32 = 4;
/// The measurement generation in the cache key. Bump it when the timing method changes so that rates
/// measured the old way are never served instead of new ones: every older line becomes a miss and
/// is re-measured once. `m2`: every candidate timed on `MEASURE_INSTANCES` instances, with the
/// symmetric squaring (both schemes) among the candidates (lines without the field were timed on a
/// fixed number of workgroups, which favoured workgroup 256, and never saw it).
pub const MEASURE_GENERATION: &str = "m2";
/// Grow the timed dispatch until it takes at least this long.
const MEASURE_TARGET_SECS: f64 = 0.05;

/// Cooperative widths for which the symmetric squaring is offered as a candidate, per scheme.
///
/// 32-bit: it won at TPI 4 and 8 at 2,029 bits on an RTX 4070 Laptop and an RX 6700 XT; at TPI 16 it
/// lost on the NVIDIA card and never beat the TPI 4 and 8 candidates on the AMD one.
///
/// 13-bit: at 2,029 bits, kernel-only, the packed form won at TPI 4, 8 and 16 on an RTX 4070 Laptop
/// (+16%, +11%, +6%) and lost at TPI 32; on an RX 6700 XT the unpacked form won at TPI 8 (+6% over the
/// fused kernel at TPI 8, though still below the fused kernel at TPI 4) and lost at the other widths.
///
/// The generators also make the other widths. They are not tuner candidates, but the core `chain`,
/// `sizes`, `limb32` and `fermat` tests still run them on the GPU against the CPU reference (and
/// `source_matrix` validates their sources), so they stay correct if a later device makes them worth
/// offering.
fn symmetric_tpis(scheme: LimbScheme) -> &'static [u32] {
    match scheme {
        LimbScheme::Limb13 => &[4, 8, 16],
        LimbScheme::Limb32 => &[4, 8],
    }
}

/// The tuning class of `bits`-bit numbers: the minimum 13-bit limb count `limbs_for_bits(bits)`
/// (R > 16n), at least `MIN_LIMBS` = 4, so every length up to 48 bits (down to the 2-bit number 3) is
/// one class. For the 13-bit scheme every bit length of a class builds the same kernel for each width
/// (the limb count is that minimum rounded up to a multiple of `tpi`), so the tuned configuration, the
/// cache entry and the self-test are shared by the whole class. A 32-bit kernel's limb count can differ
/// between lengths of one class (it is smaller below the class's representative length): the tuned
/// (scheme, tpi, wg) shape is shared, but the kernel built for an exact length is a different program;
/// see the note on `autotune` and the engine's extra self-test.
pub fn limb_class(bits: u32) -> u32 {
    (limbs_for_bits(bits) as u32).max(MIN_LIMBS)
}

/// The bit length autotuning uses to exercise limb class `limbs`: the largest length the class
/// supports (`13 * limbs - 4`, so R > 16n still holds), which is at least 48 and so leaves room for
/// both probable primes and composites even when the class's smallest members are tiny.
pub fn class_bits(limbs: u32) -> u32 {
    LIMB_BITS * limbs - 4
}

/// Which limb schemes the tuner may pick from. `Auto` measures every scheme the adapter can run and
/// takes the fastest; `Only(s)` forces one (the CLI's `--limbs 13|32`). No vendor or device name
/// enters this: capabilities decide what can run, measurement decides what is faster.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SchemeChoice {
    /// Measure every scheme the adapter can run and take the fastest.
    #[default]
    Auto,
    /// Use only this scheme (cached under its own key, see [`cache_key_text`]).
    Only(LimbScheme),
}

impl SchemeChoice {
    /// Whether this choice permits `s`.
    pub fn allows(self, s: LimbScheme) -> bool {
        match self {
            SchemeChoice::Auto => true,
            SchemeChoice::Only(only) => only == s,
        }
    }

    /// `auto`, `13` or `32`.
    pub fn parse(s: &str) -> Result<SchemeChoice, String> {
        if s == "auto" {
            return Ok(SchemeChoice::Auto);
        }
        LimbScheme::parse(s)
            .map(SchemeChoice::Only)
            .ok_or_else(|| format!("the limb scheme must be auto, 13 or 32, not {s:?}"))
    }
}

/// Unrolled configurations for `bits`-bit numbers that `choice` allows and this adapter can run: every
/// allowed scheme, every (tpi, workgroup) whose lane count fits the adapter's subgroups, and only those
/// whose capability needs (`KernelConfig::requires`) the adapter offers. An adapter without subgroups
/// gets the 13-bit kernels with one lane per number, which no other adapter is offered. Empty when
/// nothing fits (a forced scheme the adapter lacks the capabilities for, or subgroups of a size no
/// cooperative width divides).
pub fn candidates(gpu: &Gpu, bits: u32, choice: SchemeChoice) -> Vec<KernelConfig> {
    let have = gpu.caps();
    let tpis: &[u32] = if have.subgroups { &TPIS } else { &ONE_LANE };
    let mut out = Vec::new();
    for &scheme in LimbScheme::ALL {
        if !choice.allows(scheme) {
            continue;
        }
        for &tpi in tpis {
            if gpu.check_subgroups(tpi).is_err() {
                continue;
            }
            for wg in WGS {
                let cfg = KernelConfig::for_bits_scheme(scheme, bits, tpi, wg, Variant::Unrolled);
                if cfg.validate().is_ok() && have.satisfies(cfg.requires()) {
                    out.push(cfg);
                    // The symmetric squaring is an extra candidate (never a replacement): the tuner
                    // times and verifies both, so an adapter where it is slower never selects it.
                    // The 13-bit one comes in both operand packings (see `Packing`).
                    if symmetric_tpis(scheme).contains(&tpi) {
                        for packing in [Packing::Limbs, Packing::Pairs] {
                            let sym = cfg.with_squaring(Squaring::Symmetric).with_packing(packing);
                            if sym.validate().is_ok() {
                                out.push(sym);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Why `candidates(gpu, bits, choice)` is empty, for error messages.
fn no_candidates_reason(gpu: &Gpu, bits: u32, choice: SchemeChoice) -> String {
    for &scheme in LimbScheme::ALL {
        if !choice.allows(scheme) {
            continue;
        }
        // The narrowest cooperative kernel is the easiest to satisfy: if it fails, so do the rest.
        if let Err(e) = gpu.check_subgroups(TPIS[0]) {
            return e;
        }
        let probe = KernelConfig::for_bits_scheme(scheme, bits, TPIS[0], WGS[0], Variant::Unrolled);
        if let Err(e) = probe.check_caps(gpu.caps()).and_then(|()| probe.validate()) {
            return e;
        }
    }
    "no configuration fits".into()
}

/// Why a device offering `have` can never run the limb scheme `choice` forces, or `None`: `Auto`, and a
/// forced scheme the device has the capabilities for, are fine. A forced scheme the device lacks (32-bit
/// limbs without `SHADER_INT64`, or without subgroups, which every 32-bit kernel uses) fails every
/// autotune, so [`crate::policy::Hybrid`] refuses it once, when it opens the device, instead of once per
/// bucket.
pub fn scheme_refusal(have: Caps, choice: SchemeChoice) -> Option<String> {
    let SchemeChoice::Only(scheme) = choice else {
        return None;
    };
    let need = Caps {
        subgroups: scheme == LimbScheme::Limb32,
        ..scheme.requires()
    };
    let missing = have.missing(need);
    (!missing.is_empty()).then(|| {
        format!(
            "{}-bit limbs need {}, which the adapter lacks",
            scheme.limb_bits(),
            missing.join(" and ")
        )
    })
}

/// Verified squarings per second for `cfg` (one squaring = one Montgomery squaring of one number).
/// Work grows from a small dispatch, so no single submission runs long enough to trip a driver
/// watchdog. The one-lane kernels start at one squaring per number: at large sizes they run at a
/// fraction of the cooperative rate.
///
/// The kernel is the device's shared squaring kernel for `cfg` ([`Gpu::kernel_async`]): compiled once,
/// every timed dispatch reuses it, and so does the self-test that follows (compiling used to be
/// repeated for each of the ten or so dispatches, which dominated tuning on a software rasteriser).
pub async fn measure(gpu: &Gpu, cfg: KernelConfig) -> Result<f64, String> {
    // Validates `cfg` and checks the device's health before compiling.
    let kernel = gpu.kernel_async(cfg, Mode::Squaring).await?;
    let limbs = cfg.limbs as usize;
    let on_cpu = gpu.info.device_type == wgpu::DeviceType::Cpu;
    let per_group = cfg.instances_per_workgroup();
    let count = if on_cpu {
        per_group * CPU_MEASURE_GROUPS
    } else {
        MEASURE_INSTANCES.div_ceil(per_group) * per_group
    };
    let max_work: u64 = if on_cpu { 1 << 18 } else { 1 << 26 };
    let values = random_values(count, cfg.r_bits() - 3, 0x5EED_0002);
    let batch = Batch::from_values_cfg(&values, &cfg);

    let mut squarings = if cfg.needs_subgroups() { 8u32 } else { 1 };
    loop {
        let t = kernel
            .run_squarings_async(gpu, &batch, squarings, 1)
            .await?
            .best_secs;
        if t >= MEASURE_TARGET_SECS || u64::from(count) * u64::from(squarings) >= max_work {
            break;
        }
        squarings *= 2;
    }
    let mut best = f64::MAX;
    let mut last = None;
    for _ in 0..2 {
        let r = kernel
            .run_squarings_async(gpu, &batch, squarings, 1)
            .await?;
        best = best.min(r.best_secs);
        last = Some(r);
    }
    let last = last.expect("two timed runs");
    for i in (0..count as usize)
        .step_by((count as usize / 4).max(1))
        .take(4)
    {
        let (n, x0) = &values[i];
        let got = cfg.scheme.unpack(&last.x[i * limbs..(i + 1) * limbs]);
        if &got % n != cfg.scheme.chain(n, x0, squarings, limbs) {
            return Err(format!("timing run: instance {i} differs from the oracle"));
        }
    }
    Ok(f64::from(count) * f64::from(squarings) / best)
}

/// The tuned factories of [`Fermat`], here because they use the tuner (a layer above the problem).
impl Fermat {
    /// The test on `gpu` with the kernel shape the tuner finds fastest for `bits`-bit numbers on this
    /// adapter (any scheme it can run), remembered in `cache`. A cache hit is self-tested again before
    /// it is used unless it passed within [`SELF_TEST_MAX_AGE`], and a fresh tuning is self-tested before it is kept. The shape is then applied at each
    /// number's own length, like [`Fermat::gpu`]. See [`Fermat::tuned_with`] to choose the scheme,
    /// force a retune or watch the tuner.
    pub async fn tuned(
        gpu: Arc<Gpu>,
        bits: u32,
        cache: Option<&dyn Cache>,
    ) -> Result<Fermat, Error> {
        Fermat::tuned_with(gpu, bits, cache, SchemeChoice::Auto, false, &Silent).await
    }

    /// [`Fermat::tuned`] with the limb schemes the tuner may pick from (`choice`), whether to ignore
    /// the cache's entry (`retune`) and an `observer` for the tuner's timings.
    pub async fn tuned_with(
        gpu: Arc<Gpu>,
        bits: u32,
        cache: Option<&dyn Cache>,
        choice: SchemeChoice,
        retune: bool,
        observer: &dyn Observer,
    ) -> Result<Fermat, Error> {
        let tuned = autotune(&gpu, bits, cache, retune, choice, observer)
            .await
            .map_err(|e| Error::classify(&gpu, e))?;
        Ok(Fermat::gpu(gpu, tuned.cfg))
    }
}

/// The outcome of [`autotune`]: the winning configuration and where its rate came from.
#[derive(Clone, Copy, Debug)]
pub struct Tuned {
    /// The fastest configuration that passed the self-test.
    pub cfg: KernelConfig,
    /// Its measured rate: Montgomery squarings per second of one number each.
    pub squarings_per_sec: f64,
    /// `true` when the winner was read from the [`Cache`] and not timed (see [`autotune`] for when it is
    /// self-tested again).
    pub from_cache: bool,
}

/// Where tuning results are remembered: a key (adapter, driver, scheme choice, measurement
/// generation, size class; see [`cache_key_text`]) maps to a value ([`cache_value`]). Keys and
/// values never contain a newline. The tuner also keeps a line per kernel that passed its self-test
/// ([`SELF_TEST_MAX_AGE`]). A cache is an optimisation: a failed store must not fail the
/// caller, so `store` returns nothing and an implementation reports its own errors.
///
/// The library ships [`MemoryCache`]. The CLI keeps a file; a browser can use localStorage.
pub trait Cache {
    /// The stored value for `key`, if any.
    fn lookup(&self, key: &str) -> Option<String>;
    /// Stores `value` for `key`, replacing any earlier value for that key.
    fn store(&self, key: &str, value: &str);
}

/// A [`Cache`] in memory, for one process or one page.
#[derive(Debug, Default)]
pub struct MemoryCache {
    entries: Mutex<HashMap<String, String>>,
}

impl MemoryCache {
    /// An empty cache.
    pub fn new() -> MemoryCache {
        MemoryCache::default()
    }
}

impl Cache for MemoryCache {
    fn lookup(&self, key: &str) -> Option<String> {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.get(key).cloned()
    }

    fn store(&self, key: &str, value: &str) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.insert(key.to_string(), value.to_string());
    }
}

fn clean(s: &str) -> String {
    s.chars()
        .map(|c| {
            if matches!(c, '|' | '\n' | '\r') {
                '/'
            } else {
                c
            }
        })
        .collect()
}

/// The cache key of the limb class of `bits`-bit numbers on an adapter described by these fields:
/// `name|backend|driver driver_info|<choice>|<generation>|class`, where `<choice>` is `any` for
/// `Auto` and `only-<name>` (`only-13`, `only-32`) for a forced scheme, and `<generation>` is
/// [`MEASURE_GENERATION`]. A forced run therefore has its own entry and never replaces or deletes the
/// `Auto` one. The class stays the last field.
///
/// Two older key formats exist. Their lines never match a key built here, so they are re-measured
/// once (their value text still parses; only the key moved):
/// - `name|backend|driver driver_info|class` (before the limb schemes): tuned among 13-bit kernels
///   only, it would otherwise hide a faster 32-bit scheme forever;
/// - `name|backend|driver driver_info|<choice>|class` (before the generation field): timed on a
///   fixed number of workgroups and without the symmetric squaring, it would otherwise keep a
///   workgroup-256 fused winner forever.
///
/// No key's lookup prefix (`key|`) is a prefix of another's, old formats included: the fields are
/// `|`-separated, field text never contains `|` (see `clean`), the choice field is `any` or
/// `only-..`, the generation starts with `m` and the class is numeric. So an older version's cache
/// writer, which drops the lines under its own prefix, never deletes a line written here.
#[doc(hidden)]
pub fn cache_key_text(
    name: &str,
    backend: &str,
    driver: &str,
    driver_info: &str,
    bits: u32,
    choice: SchemeChoice,
) -> String {
    let which = match choice {
        SchemeChoice::Auto => "any".to_string(),
        SchemeChoice::Only(s) => format!("only-{}", s.name()),
    };
    format!(
        "{}|{backend}|{} {}|{which}|{MEASURE_GENERATION}|{}",
        clean(name),
        clean(driver),
        clean(driver_info),
        limb_class(bits)
    )
}

#[doc(hidden)]
pub fn cache_key(gpu: &Gpu, bits: u32, choice: SchemeChoice) -> String {
    let i = &gpu.info;
    cache_key_text(
        &i.name,
        &format!("{:?}", i.backend),
        &i.driver,
        &i.driver_info,
        bits,
        choice,
    )
}

/// `unrolled <tpi> <wg>|<rate>` for a 13-bit winner (the text older versions wrote and read) and
/// `unrolled32 <tpi> <wg>|<rate>` for a 32-bit one; `unrolledsym`, `unrolledsympairs` (packed
/// operands) and `unrolled32sym` for the symmetric squaring.
#[doc(hidden)]
pub fn cache_value(cfg: &KernelConfig, rate: f64) -> String {
    let word = match (cfg.variant, cfg.scheme, cfg.squaring, cfg.packing) {
        (Variant::Unrolled, LimbScheme::Limb13, Squaring::Fused, _) => "unrolled",
        (Variant::Unrolled, LimbScheme::Limb13, Squaring::Symmetric, Packing::Limbs) => {
            "unrolledsym"
        }
        (Variant::Unrolled, LimbScheme::Limb13, Squaring::Symmetric, Packing::Pairs) => {
            "unrolledsympairs"
        }
        (Variant::Unrolled, LimbScheme::Limb32, Squaring::Fused, _) => "unrolled32",
        (Variant::Unrolled, LimbScheme::Limb32, Squaring::Symmetric, _) => "unrolled32sym",
        (Variant::Rolled, _, _, _) => "rolled",
    };
    format!("{word} {} {}|{}", cfg.tpi, cfg.wg, rate)
}

/// Parses `unrolled|unrolled32 <tpi> <wg>|<rate>`; any other first word is a miss. The caller looks the
/// shape up among the candidates, so corrupt cache text never reaches `KernelConfig` arithmetic.
#[doc(hidden)]
pub fn parse_value(v: &str) -> Option<(LimbScheme, u32, u32, f64)> {
    let (scheme, squaring, _, tpi, wg, rate) = parse_value_shape(v)?;
    (squaring == Squaring::Fused).then_some((scheme, tpi, wg, rate))
}

/// A parsed cache value: scheme, squaring, operand packing, tpi, workgroup size and rate.
#[doc(hidden)]
pub type CachedShape = (LimbScheme, Squaring, Packing, u32, u32, f64);

/// [`parse_value`] that also accepts the symmetric squaring's words (`unrolledsym`,
/// `unrolledsympairs`, `unrolled32sym`) and returns the squaring structure and operand packing.
#[doc(hidden)]
pub fn parse_value_shape(v: &str) -> Option<CachedShape> {
    let (c, rate) = v.split_once('|')?;
    let mut f = c.split_whitespace();
    let (scheme, squaring, packing) = match f.next()? {
        "unrolled" => (LimbScheme::Limb13, Squaring::Fused, Packing::Limbs),
        "unrolled32" => (LimbScheme::Limb32, Squaring::Fused, Packing::Limbs),
        "unrolledsym" => (LimbScheme::Limb13, Squaring::Symmetric, Packing::Limbs),
        "unrolledsympairs" => (LimbScheme::Limb13, Squaring::Symmetric, Packing::Pairs),
        "unrolled32sym" => (LimbScheme::Limb32, Squaring::Symmetric, Packing::Limbs),
        _ => return None,
    };
    let (tpi, wg) = (f.next()?.parse().ok()?, f.next()?.parse().ok()?);
    let rate: f64 = rate.trim().parse().ok()?;
    (rate.is_finite() && rate > 0.0).then_some((scheme, squaring, packing, tpi, wg, rate))
}

/// The candidate a cached `value` (`cache_value` text) names, with the cached rate: the value's
/// scheme, squaring, packing, tpi and workgroup must all match one of `cands`, so a value naming a
/// scheme the adapter cannot run (a 32-bit value on a device without int64), a scheme the choice
/// forbids, or a shape that is no longer offered is a miss. Returns the candidate (not a config
/// rebuilt from the text), so corrupt cache text never reaches `KernelConfig` arithmetic.
#[doc(hidden)]
pub fn cache_lookup(value: &str, cands: &[KernelConfig]) -> Option<(KernelConfig, f64)> {
    let (scheme, squaring, packing, tpi, wg, rate) = parse_value_shape(value)?;
    cands
        .iter()
        .find(|c| {
            c.scheme == scheme
                && c.squaring == squaring
                && c.packing == packing
                && c.tpi == tpi
                && c.wg == wg
        })
        .map(|&cfg| (cfg, rate))
}

/// Records `cfg` as the best configuration for the limb class of `bits`-bit numbers on this adapter
/// under `choice` (a forced choice has its own entry, see `cache_key_text`).
pub fn store(
    gpu: &Gpu,
    bits: u32,
    choice: SchemeChoice,
    cfg: &KernelConfig,
    squarings_per_sec: f64,
    cache: &dyn Cache,
) {
    cache.store(
        &cache_key(gpu, bits, choice),
        &cache_value(cfg, squarings_per_sec),
    );
}

/// How long a kernel's self-test is trusted once it has passed (see [`autotune`]).
pub const SELF_TEST_MAX_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// Everything that decides what the device runs for `cfg`: the adapter and its driver, and a hash over
/// the sources of the kernels the self-test runs, this crate's version and its manifest (which pins the
/// `wgpu` that translates them). `None` when `cfg` has no source.
fn self_test_key(gpu: &Gpu, cfg: &KernelConfig) -> Option<String> {
    let sources = [
        cfg.try_wgsl_for(Target::host()).ok()?,
        cfg.try_fermat_wgsl_for(Target::host()).ok()?,
    ];
    let i = &gpu.info;
    let what = format!("{cfg:?} {:x} {:x}", i.vendor, i.device);
    let mut hash = blake3::Hasher::new();
    for part in [
        env!("CARGO_PKG_VERSION"),
        include_str!("../Cargo.toml"),
        &what,
        &sources[0],
        &sources[1],
    ] {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part.as_bytes());
    }
    Some(format!(
        "{}|{:?}|{} {}|verified|{}",
        clean(&i.name),
        i.backend,
        clean(&i.driver),
        clean(&i.driver_info),
        &hash.finalize().to_hex()[..32]
    ))
}

/// Seconds since the Unix epoch, 0 for a clock before it.
fn unix_now() -> u64 {
    web_time::SystemTime::now()
        .duration_since(web_time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Whether the cache value `stamp` records a pass less than [`SELF_TEST_MAX_AGE`] before `now`. A pass in
/// the future (the clock was moved) and any other text do not count.
fn stamp_is_fresh(stamp: &str, now: u64) -> bool {
    stamp
        .strip_prefix("passed ")
        .and_then(|secs| secs.parse::<u64>().ok())
        .and_then(|passed| now.checked_sub(passed))
        .is_some_and(|age| age < SELF_TEST_MAX_AGE.as_secs())
}

/// Whether `cache` remembers that the kernels of `cfg` passed their self-test on this adapter, driver and
/// build within [`SELF_TEST_MAX_AGE`]. The self-test catches a kernel that the driver compiles wrongly; the
/// same sources through the same translator and driver compile to the same kernel, so a pass holds until one
/// of them changes, and any change is a miss here. The age limit bounds what the key cannot see.
pub(crate) fn passed_recently(gpu: &Gpu, cfg: &KernelConfig, cache: &dyn Cache) -> bool {
    self_test_key(gpu, cfg)
        .and_then(|key| cache.lookup(&key))
        .is_some_and(|stamp| stamp_is_fresh(&stamp, unix_now()))
}

/// Remembers in `cache` that the kernels of `cfg` have just passed their self-test.
pub(crate) fn remember_pass(gpu: &Gpu, cfg: &KernelConfig, cache: &dyn Cache) {
    if let Some(key) = self_test_key(gpu, cfg) {
        cache.store(&key, &format!("passed {}", unix_now()));
    }
}

/// Takes back a [`remember_pass`] of any age, if there is one: a self-test of the kernels of `cfg` failed or
/// something went wrong while they ran, so the next user of the cache self-tests them again.
pub(crate) fn withdraw_pass(gpu: &Gpu, cfg: &KernelConfig, cache: &dyn Cache) {
    if let Some(key) = self_test_key(gpu, cfg)
        && cache.lookup(&key).is_some()
    {
        cache.store(&key, "withdrawn");
    }
}

/// The fastest of `timed` (configurations with their measured rates) that passes `check`, trying
/// them fastest first; an exact tie keeps the order of `timed` (the sort is stable). `check` returns
/// `Err((device_failed, message))`: a device failure stops at once and is returned as `Err`; any other
/// failure is pushed onto `reasons`, reported as [`Event::Skipped`], and the next candidate is
/// tried. `Ok(None)` when none passes.
#[doc(hidden)]
pub async fn first_verified(
    mut timed: Vec<(KernelConfig, f64)>,
    reasons: &mut Vec<String>,
    observer: &dyn Observer,
    mut check: impl AsyncFnMut(KernelConfig) -> Result<(), (bool, String)>,
) -> Result<Option<Tuned>, String> {
    timed.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (cfg, rate) in timed {
        match check(cfg).await {
            Ok(()) => {
                return Ok(Some(Tuned {
                    cfg,
                    squarings_per_sec: rate,
                    from_cache: false,
                }));
            }
            Err((true, e)) => return Err(e),
            Err((false, e)) => {
                observer.event(&Event::Skipped { reason: &e });
                reasons.push(e);
            }
        }
    }
    Ok(None)
}
/// Picks the fastest configuration that passes the self-test, reusing `cache` unless `retune`.
/// `Err` when none passes (the engine then falls back to the CPU).
///
/// Every candidate is timed first ([`measure`], which also checks a sample of its timed instances
/// against the oracle, so a kernel giving wrong answers is rejected there), then the full
/// [`validate::self_test`] runs on the candidates from the fastest down until one passes, and that one wins.
/// So the kernel the engine uses always passed the full self-test, while the slower candidates,
/// which are never used, skip it: on a software rasteriser the self-test's Fermat ladder dominated
/// tuning. A cache hit is not timed again, but it is self-tested again before it is trusted (a new
/// build can generate different code for the same cached shape), unless the cache also remembers that
/// these very kernels passed on this adapter, driver and build within [`SELF_TEST_MAX_AGE`]. `retune`
/// ignores that too. (`megamath tune` self-tests every row, to print each one's status.)
///
/// Tuning is per limb class (`limb_class(bits)`), not per exact bit length: the self-test and the
/// timing run at the class's representative length `class_bits`, and the cache entry is keyed by the
/// class. The winner is a kernel shape (scheme, tpi, wg) at the representative length; apply it to an
/// exact bit length with `KernelConfig::retarget`. (A 13-bit kernel has the same limb count across the
/// class; a 32-bit one can have fewer limbs below the representative, which the self-test at the
/// representative covers.) This keeps tiny sizes testable (a 2-bit modulus has only the value 3) and
/// means two bit lengths in one class cost one tuning, not two.
///
/// `choice` limits the schemes tried: `Auto` times every scheme the adapter can run and the fastest
/// wins (the 13-bit scheme on an exact tie); a forced choice is cached under its own key.
///
/// A device-level failure (lost device, timed-out wait, uncaptured wgpu error: see
/// `Gpu::check_health`) stops tuning at once and returns that error, and nothing is written to the
/// cache: it says nothing about the configurations.
pub async fn autotune(
    gpu: &Gpu,
    bits: u32,
    cache: Option<&dyn Cache>,
    retune: bool,
    choice: SchemeChoice,
    observer: &dyn Observer,
) -> Result<Tuned, String> {
    gpu.check_health()?;
    let bits = class_bits(limb_class(bits));
    let cands = candidates(gpu, bits, choice);
    let tried = cands.clone();
    if cands.is_empty() {
        let why = no_candidates_reason(gpu, bits, choice);
        return Err(format!(
            "no usable kernel configuration on {} ({why})",
            gpu.describe()
        ));
    }
    let key = cache_key(gpu, bits, choice);
    if let (Some(cache), false) = (cache, retune)
        && let Some((cfg, rate)) = cache.lookup(&key).and_then(|v| cache_lookup(&v, &cands))
    {
        let outcome = if passed_recently(gpu, &cfg, cache) {
            Ok(())
        } else {
            let outcome = validate::check(gpu, cfg, bits).await;
            match &outcome {
                Ok(()) => remember_pass(gpu, &cfg, cache),
                Err(_) => withdraw_pass(gpu, &cfg, cache),
            }
            outcome
        };
        match outcome {
            Ok(()) => {
                return Ok(Tuned {
                    cfg,
                    squarings_per_sec: rate,
                    from_cache: true,
                });
            }
            Err(e) if gpu.check_health().is_err() => return Err(validate::named(&cfg, e)),
            Err(e) => observer.event(&Event::CachedFailed {
                cfg: &cfg,
                reason: &e,
            }),
        }
    }
    // One reference set for every self-test below (class_bits is at least 48, so this never refuses).
    let answers = KnownAnswers::for_bits(bits)?;
    let mut reasons = Vec::new();
    let mut timed: Vec<(KernelConfig, f64)> = Vec::new();
    for cfg in cands {
        match measure(gpu, cfg).await.map_err(|e| format!("{cfg:?}: {e}")) {
            Ok(rate) => {
                observer.event(&Event::Timed {
                    cfg: &cfg,
                    squarings_per_sec: rate,
                });
                timed.push((cfg, rate));
            }
            Err(e) if gpu.check_health().is_err() => return Err(e),
            Err(e) => {
                observer.event(&Event::Skipped { reason: &e });
                reasons.push(e);
            }
        }
    }
    let best = first_verified(timed, &mut reasons, observer, async |cfg| {
        validate::self_test_with(gpu, cfg, &answers)
            .await
            .map_err(|e| {
                if let Some(cache) = cache {
                    withdraw_pass(gpu, &cfg, cache);
                }
                (gpu.check_health().is_err(), e)
            })
    })
    .await?;
    let best = best.ok_or_else(|| {
        format!(
            "no kernel configuration passed the self-test on {}: {}",
            gpu.describe(),
            reasons.join("; ")
        )
    })?;
    // The candidates that lost are never run again: release their shared kernels (the winner's stay,
    // and so does everything the cache holds for other callers).
    gpu.retain_kernels(|k| k.config() == best.cfg || !tried.contains(&k.config()));
    if let Some(cache) = cache {
        store(gpu, bits, choice, &best.cfg, best.squarings_per_sec, cache);
        remember_pass(gpu, &best.cfg, cache);
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_INT64: Caps = Caps {
        subgroups: true,
        int64: false,
    };
    const FULL: Caps = Caps {
        subgroups: true,
        int64: true,
    };

    #[test]
    fn a_self_test_stamp_counts_for_a_day_and_nothing_else_counts() {
        let day = SELF_TEST_MAX_AGE.as_secs();
        let now = 1_800_000_000;
        assert!(stamp_is_fresh(&format!("passed {now}"), now));
        assert!(stamp_is_fresh(&format!("passed {}", now - day + 1), now));
        assert!(!stamp_is_fresh(&format!("passed {}", now - day), now));
        assert!(
            !stamp_is_fresh(&format!("passed {}", now + 1), now),
            "the future"
        );
        for text in [
            "withdrawn",
            "",
            "passed",
            "passed ",
            "passed x",
            "passed -1",
            "1800000000",
        ] {
            assert!(!stamp_is_fresh(text, now), "{text:?}");
        }
    }

    #[test]
    fn a_forced_scheme_the_adapter_lacks_is_refused_naming_what_is_missing() {
        let why = scheme_refusal(NO_INT64, SchemeChoice::Only(LimbScheme::Limb32)).unwrap();
        assert!(why.contains("32-bit") && why.contains("int64"), "{why}");
    }

    #[test]
    fn without_subgroups_only_a_forced_32_bit_scheme_is_refused() {
        for int64 in [false, true] {
            let have = Caps {
                subgroups: false,
                int64,
            };
            let only = SchemeChoice::Only;
            assert_eq!(scheme_refusal(have, SchemeChoice::Auto), None);
            assert_eq!(scheme_refusal(have, only(LimbScheme::Limb13)), None);
            let why = scheme_refusal(have, only(LimbScheme::Limb32)).unwrap();
            assert!(why.contains("subgroups"), "{why}");
            assert_eq!(why.contains("int64"), !int64, "{why}");
        }
    }

    #[test]
    fn auto_and_schemes_the_adapter_runs_are_never_refused() {
        for caps in [NO_INT64, FULL, Caps::BROWSER] {
            assert_eq!(scheme_refusal(caps, SchemeChoice::Auto), None);
            assert_eq!(
                scheme_refusal(caps, SchemeChoice::Only(LimbScheme::Limb13)),
                None
            );
        }
        assert_eq!(
            scheme_refusal(FULL, SchemeChoice::Only(LimbScheme::Limb32)),
            None
        );
    }
}
