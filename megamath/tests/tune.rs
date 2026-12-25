use megamath::kernel::{KernelConfig, Variant};
use megamath::observe::{Event, Observer, Silent};
use megamath::scheme::LimbScheme;
use std::sync::Mutex;

mod common;

/// Records every event as its `Debug` text.
#[derive(Default)]
struct Recorder(Mutex<Vec<String>>);

impl Observer for Recorder {
    fn event(&self, event: &Event<'_>) {
        self.0.lock().unwrap().push(format!("{event:?}"));
    }
}

#[test]
fn an_observer_receives_events_and_silent_ignores_them() {
    let cfg = KernelConfig::for_bits_scheme(LimbScheme::Limb13, 1019, 8, 64, Variant::Unrolled);
    let rec = Recorder::default();
    rec.event(&Event::Timed {
        cfg: &cfg,
        squarings_per_sec: 2.5,
    });
    rec.event(&Event::Skipped { reason: "why" });
    let got = rec.0.lock().unwrap().clone();
    assert_eq!(got.len(), 2);
    assert!(got[0].starts_with("Timed"), "{got:?}");
    assert!(got[1].contains("why"), "{got:?}");
    Silent.event(&Event::Skipped { reason: "ignored" }); // must compile and do nothing
}

#[test]
fn the_default_capacity_is_the_engines_batch_size() {
    assert_eq!(megamath::executor::gpu::runner::DEFAULT_CAPACITY, 16384);
}

use megamath::tune::{self, Cache, MemoryCache, SchemeChoice::Auto};

#[test]
fn a_memory_cache_returns_what_was_stored_and_replaces_a_key() {
    let c = MemoryCache::new();
    assert_eq!(c.lookup("k"), None);
    c.store("k", "v1");
    c.store("j", "v2");
    c.store("k", "v3");
    assert_eq!(c.lookup("k").as_deref(), Some("v3"));
    assert_eq!(c.lookup("j").as_deref(), Some("v2"));
}

#[test]
fn cache_lookup_resolves_a_value_to_one_of_the_candidates_only() {
    let fused = KernelConfig::for_bits_scheme(LimbScheme::Limb32, 2029, 4, 128, Variant::Unrolled);
    let sym = fused.with_squaring(megamath::kernel::Squaring::Symmetric);
    assert_eq!(
        tune::cache_lookup("unrolled32 4 128|5", &[fused, sym]),
        Some((fused, 5.0))
    );
    assert_eq!(
        tune::cache_lookup("unrolled32sym 4 128|6", &[fused, sym]),
        Some((sym, 6.0))
    );
    assert_eq!(tune::cache_lookup("unrolled32sym 4 128|6", &[fused]), None);
    assert_eq!(
        tune::cache_lookup("unrolled64 4 128|6", &[fused, sym]),
        None
    );
    assert_eq!(tune::cache_lookup("garbage", &[fused, sym]), None);
}

#[test]
fn autotune_reports_timings_and_serves_the_second_call_from_a_memory_cache() {
    let gpu = match common::gpu_from_env() {
        Ok(g) => g,
        Err(e) => {
            common::skip(format!("no adapter: {e}"));
            return;
        }
    };
    let bits = tune::class_bits(tune::limb_class(1019));
    let cands = tune::candidates(&gpu, bits, Auto);
    if cands.is_empty() {
        common::skip("no subgroup candidates on this adapter".to_string());
        return;
    }
    let cache = MemoryCache::new();
    let rec = Recorder::default();
    let first = pollster::block_on(tune::autotune(
        &gpu,
        1019,
        Some(&cache as &dyn Cache),
        false,
        Auto,
        &rec,
    ))
    .expect("autotune");
    assert!(!first.from_cache);
    assert!(cands.contains(&first.cfg));
    let timed = rec
        .0
        .lock()
        .unwrap()
        .iter()
        .filter(|e| e.starts_with("Timed"))
        .count();
    assert!(
        (1..=cands.len()).contains(&timed),
        "{timed} timed of {}",
        cands.len()
    );
    assert!(
        cache.lookup(&tune::cache_key(&gpu, 1019, Auto)).is_some(),
        "the winner is stored under the Auto key"
    );

    let rec2 = Recorder::default();
    let second = pollster::block_on(tune::autotune(
        &gpu,
        1019,
        Some(&cache as &dyn Cache),
        false,
        Auto,
        &rec2,
    ))
    .expect("autotune from cache");
    assert!(second.from_cache);
    assert_eq!(second.cfg, first.cfg);
    assert!(
        rec2.0
            .lock()
            .unwrap()
            .iter()
            .all(|e| !e.starts_with("Timed")),
        "a cache hit times nothing"
    );
}

/// Compiling is the expensive step on a software rasteriser, so tuning compiles each candidate's
/// squaring kernel once for its timing runs and its self-test together, the self-test's Fermat
/// kernel once, and the runner that then runs the winner compiles nothing.
#[test]
fn autotune_compiles_each_kernel_once_and_the_winners_runner_reuses_it() {
    use megamath::executor::gpu::Mode;
    use megamath::executor::gpu::runner::Runner;
    let gpu = match common::gpu_from_env() {
        Ok(g) => g,
        Err(e) => {
            common::skip(format!("no adapter: {e}"));
            return;
        }
    };
    let bits = tune::class_bits(tune::limb_class(1019));
    let cands = tune::candidates(&gpu, bits, Auto);
    if cands.is_empty() {
        common::skip("no subgroup candidates on this adapter".to_string());
        return;
    }
    let best = pollster::block_on(tune::autotune(&gpu, 1019, None, false, Auto, &Silent))
        .expect("autotune");
    let counts = gpu.compile_counts();
    assert!(
        counts.iter().all(|&(_, _, n)| n == 1),
        "a kernel was compiled twice: {counts:?}"
    );
    let squaring: Vec<_> = counts
        .iter()
        .filter(|(_, mode, _)| *mode == Mode::Squaring)
        .collect();
    assert_eq!(
        squaring.len(),
        cands.len(),
        "one squaring compile per candidate"
    );
    assert!(squaring.iter().all(|(cfg, _, _)| cands.contains(cfg)));
    assert!(
        counts
            .iter()
            .any(|&(cfg, mode, _)| cfg == best.cfg && mode == Mode::Fermat),
        "the self-test compiled the winner's Fermat kernel"
    );
    // The engine builds its runner for the winner next: nothing is compiled again.
    let runner = pollster::block_on(Runner::new_async(&gpu, best.cfg, bits, 16)).expect("runner");
    drop(runner);
    assert_eq!(
        gpu.compile_counts(),
        counts,
        "the winner's runner compiled nothing"
    );
}

/// A cached winner whose kernel now gives wrong answers is reported once, with the configuration in the
/// event's `cfg` and not again in its reason, and the class is tuned again without it.
#[test]
fn a_cached_winner_that_fails_its_self_test_is_reported_and_replaced() {
    use megamath::executor::gpu::{Kernel, Mode};
    use megamath::kernel::Target;
    use megamath::tune::SchemeChoice::Only;
    let bits = tune::class_bits(tune::limb_class(20));
    let choice = Only(LimbScheme::Limb13);
    let shape = KernelConfig::for_bits(bits, 4, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(shape) else {
        return;
    };
    let source = shape.try_wgsl_for(Target::host()).expect("source");
    let faulty = pollster::block_on(Kernel::compile_with_source_async(
        &gpu,
        shape,
        Mode::Squaring,
        common::faults::mul_path_flip(&source, shape.scheme, 0),
    ))
    .expect("the faulty kernel compiles");
    gpu.inject_kernel(faulty);
    let cache = MemoryCache::new();
    let key = tune::cache_key(&gpu, bits, choice);
    cache.store(&key, &tune::cache_value(&shape, 1e12));

    let rec = Recorder::default();
    let tuned = pollster::block_on(tune::autotune(
        &gpu,
        bits,
        Some(&cache as &dyn Cache),
        false,
        choice,
        &rec,
    ))
    .expect("another candidate wins");
    assert!(!tuned.from_cache);
    assert_ne!(tuned.cfg, shape);
    let events = rec.0.lock().unwrap().clone();
    let failed: Vec<&String> = events
        .iter()
        .filter(|e| e.starts_with("CachedFailed"))
        .collect();
    assert_eq!(failed.len(), 1, "{events:?}");
    assert!(
        failed[0].contains("squaring instance 0") && failed[0].matches("KernelConfig").count() == 1,
        "{}",
        failed[0]
    );
    let stored = cache.lookup(&key).expect("the new winner is stored");
    assert_eq!(
        stored,
        tune::cache_value(&tuned.cfg, tuned.squarings_per_sec)
    );
}

#[test]
fn numbers_past_the_limb_cap_are_refused_naming_the_cap() {
    let Some(gpu) = common::open_gpu(KernelConfig::new(4, 64, Variant::Unrolled)) else {
        return;
    };
    let err = pollster::block_on(tune::autotune(&gpu, 40_000, None, false, Auto, &Silent))
        .expect_err("no configuration has room for 40,000 bits");
    assert!(err.contains("at most 1024"), "{err}");
}
