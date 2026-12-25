#![allow(dead_code)]
pub mod faults;
// Shared with megamath-cli's tests, which include this same file.
mod gpu_env;
mod skip_log;
#[allow(unused_imports)]
pub use gpu_env::{
    instance_backends as instance_backends_from_env, open as gpu_from_env, open_with,
    poll_timeout as poll_timeout_from_env, selector as selector_from_env,
    selector_without_subgroups,
};
use megamath::executor::gpu::Gpu;
use megamath::kernel::KernelConfig;
use skip_log::log_skip;

/// Strict by default: a missing adapter or an unsupported configuration fails the test, so a skip
/// cannot masquerade as a pass. `MEGAMATH_ALLOW_SKIP=1` turns those cases into loud skips.
/// `MEGAMATH_REQUIRE_GPU=1` is accepted for compatibility (if both are set, strict wins).
pub fn skips_allowed() -> bool {
    let is_one = |name: &str| std::env::var(name).is_ok_and(|v| v == "1");
    is_one("MEGAMATH_ALLOW_SKIP") && !is_one("MEGAMATH_REQUIRE_GPU")
}

pub fn skip(msg: String) {
    if !skips_allowed() {
        panic!("{msg} (set MEGAMATH_ALLOW_SKIP=1 to allow skips)");
    }
    eprintln!("SKIP {msg}");
    log_skip(&msg);
}

/// The selected adapter, or `None` after a loud skip when it cannot run `cfg`.
pub fn open_gpu(cfg: KernelConfig) -> Option<Gpu> {
    let gpu = match gpu_env::open() {
        Ok(g) => g,
        Err(e) => {
            skip(format!("{cfg:?}: no adapter: {e}"));
            return None;
        }
    };
    if cfg.needs_subgroups()
        && let Err(e) = gpu.check_subgroups(cfg.tpi)
    {
        skip(format!("{cfg:?}: {e}"));
        return None;
    }
    eprintln!(
        "adapter: {} ({:?}), config {cfg:?}",
        gpu.info.name, gpu.info.backend
    );
    Some(gpu)
}

/// How many times [`run_or_skip_compile_failure`] tries a run whose pipeline the platform's shader
/// compiler rejects before it skips.
pub const COMPILE_ATTEMPTS: u32 = 3;

/// True when `err` is the platform's own shader compiler failing to build a compute pipeline, as
/// opposed to wgpu rejecting the shader or the run going wrong. Today that is Metal's
/// `new_compute_pipeline_state` returning `Compilation failed` (`CompilerError`), which CI's macOS
/// runner sometimes does for the largest unrolled 13-bit kernels (`tests/sizes.rs`). Nothing else
/// counts: a validation error from wgpu or naga, a lost device or a wrong answer must still fail.
pub fn is_platform_compile_failure(err: &str) -> bool {
    err.contains("compute pipeline for")
        && err.contains("new_compute_pipeline_state")
        && err.contains("Compilation failed")
        && err.contains("CompilerError")
}

/// Calls `run` (which compiles a kernel and runs it) and returns its result. When it fails only
/// because the platform's shader compiler rejected the pipeline ([`is_platform_compile_failure`]) it
/// is tried again, up to [`COMPILE_ATTEMPTS`] times in all, and if every attempt fails that way the
/// test skips loudly through [`skip`] (so CI counts it) and this returns `None`. Any other error
/// panics at once, so a kernel that compiles is always checked against the oracle.
pub fn run_or_skip_compile_failure<T>(
    what: &str,
    mut run: impl FnMut() -> Result<T, String>,
) -> Option<T> {
    let mut last = String::new();
    for attempt in 1..=COMPILE_ATTEMPTS {
        match run() {
            Ok(out) => return Some(out),
            Err(e) if is_platform_compile_failure(&e) => {
                eprintln!(
                    "{what}: the platform shader compiler rejected the kernel (attempt {attempt} of {COMPILE_ATTEMPTS})"
                );
                last = e;
            }
            Err(e) => panic!("{what}: run failed: {e:?}"),
        }
    }
    let one_line = last.split_whitespace().collect::<Vec<_>>().join(" ");
    skip(format!(
        "{what}: the platform shader compiler rejected the kernel {COMPILE_ATTEMPTS} times: {one_line}"
    ));
    None
}

/// The selected adapter when it offers `need`, or `None` after a loud skip (the tests' one way to
/// skip, so CI counts it).
pub fn open_gpu_caps(what: &str, need: megamath::scheme::Caps) -> Option<Gpu> {
    let gpu = match gpu_env::open() {
        Ok(g) => g,
        Err(e) => {
            skip(format!("{what}: no adapter: {e}"));
            return None;
        }
    };
    if !gpu.caps().satisfies(need) {
        skip(format!(
            "{what}: the adapter lacks {}",
            gpu.caps().missing(need).join(" and ")
        ));
        return None;
    }
    eprintln!(
        "adapter: {} ({:?}), {what}",
        gpu.info.name, gpu.info.backend
    );
    Some(gpu)
}
