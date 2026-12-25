//! Compiled GPU kernels.
//!
//! Generating a kernel's WGSL is pure code (`crate::kernel`); compiling it for a device (shader
//! module and pipeline) is the expensive step on some devices, since a software rasteriser compiles
//! each pipeline with LLVM. A [`Kernel`] is that compiled result for one configuration, one [`Mode`]
//! and one device, and every caller that runs the configuration shares it:
//!
//! - [`Gpu::kernel_async`] compiles a kernel once per `(configuration, mode)` and hands out cheap
//!   clones, so the tuner's timing runs, the self-test and the [`Runner`](super::runner::Runner)
//!   that finally runs the configuration compile it once between them;
//! - a `Kernel` belongs to the [`Gpu`] it was compiled on: running it on another one (for example
//!   one reopened after a device loss) is an `Err` asking for a recompile, never undefined behaviour;
//! - [`Gpu::compile_counts`] says how often each `(configuration, mode)` was compiled on this device.

use super::{
    Batch, Gpu, Run, check_batch, check_mul_values, guarded, mul_on_device, run_on_device,
};
use crate::kernel::{KernelConfig, Target};
use num_bigint::BigUint;
use std::sync::Mutex;

/// What a kernel computes. The three modes have different bindings, so each is its own pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Chained Montgomery squarings (the tuner's timing runs, the self-test's squaring check).
    Squaring,
    /// The base-2 Fermat ladder (the [`Runner`](super::runner::Runner)).
    Fermat,
    /// The Montgomery multiply the Gerbicz check uses.
    Multiply,
}

impl Mode {
    /// The mode's name as error messages and labels spell it.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Squaring => "squaring",
            Mode::Fermat => "Fermat",
            Mode::Multiply => "multiply",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Mode::Squaring => "mont",
            Mode::Fermat => "fermat",
            Mode::Multiply => "mont_mul",
        }
    }
}

/// A kernel compiled for one configuration and [`Mode`] on one device: the shader module's
/// pipeline, to run any number of times without compiling again. Cloning is cheap (the pipeline is
/// a handle), so a clone shares the compilation.
#[derive(Clone)]
pub struct Kernel {
    cfg: KernelConfig,
    mode: Mode,
    device: wgpu::Device,
    pipeline: wgpu::ComputePipeline,
}

impl Kernel {
    /// The cheap refusals of compiling `cfg` in `mode` on `gpu`, in the order the entry points have
    /// always applied them: the configuration, the adapter's capabilities, subgroups, then health.
    /// The Fermat ladder always needs subgroups; the other modes only where the configuration does.
    fn check(gpu: &Gpu, cfg: &KernelConfig, mode: Mode) -> Result<(), String> {
        cfg.validate()?;
        cfg.check_caps(gpu.caps())?;
        if mode == Mode::Fermat || cfg.needs_subgroups() {
            gpu.check_subgroups(cfg.tpi)?;
        }
        gpu.check_health()
    }

    /// Compiles the generated kernel of `cfg` in `mode` for `gpu` (the source of
    /// [`KernelConfig::try_wgsl_for`], `try_fermat_wgsl_for` or `try_mul_wgsl_for` for the host
    /// target). Fails when `cfg` is invalid or the device cannot run it. This always compiles; use
    /// [`Gpu::kernel_async`] to share one compilation.
    pub async fn compile_async(gpu: &Gpu, cfg: KernelConfig, mode: Mode) -> Result<Kernel, String> {
        Self::check(gpu, &cfg, mode)?;
        let target = Target::host();
        let source = match mode {
            Mode::Squaring => cfg.try_wgsl_for(target),
            Mode::Fermat => cfg.try_fermat_wgsl_for(target),
            Mode::Multiply => cfg.try_mul_wgsl_for(target),
        }
        .map_err(|e| gpu.explain(e))?;
        Self::compile_source(gpu, cfg, mode, source).await
    }

    /// [`Kernel::compile_async`] with a caller-supplied source instead of the generated one.
    ///
    /// `source` must follow the binding contract of the mode's generator for `cfg`. This is a seam for
    /// simulating faulty devices in tests (feature `fault-injection`); production code uses
    /// [`Kernel::compile_async`] or [`Gpu::kernel_async`].
    #[cfg(feature = "fault-injection")]
    pub async fn compile_with_source_async(
        gpu: &Gpu,
        cfg: KernelConfig,
        mode: Mode,
        source: String,
    ) -> Result<Kernel, String> {
        Self::check(gpu, &cfg, mode)?;
        Self::compile_source(gpu, cfg, mode, source).await
    }

    async fn compile_source(
        gpu: &Gpu,
        cfg: KernelConfig,
        mode: Mode,
        source: String,
    ) -> Result<Kernel, String> {
        let device = &gpu.device;
        let label = mode.label();
        let (module_what, pipeline_what) = match mode {
            Mode::Squaring => ("shader module", "compute pipeline"),
            Mode::Fermat => ("Fermat shader module", "Fermat compute pipeline"),
            Mode::Multiply => ("multiply shader module", "multiply pipeline"),
        };
        let compiled = async {
            let module = guarded(device, &format!("{module_what} for {cfg:?}"), || {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
            })
            .await?;
            guarded(device, &format!("{pipeline_what} for {cfg:?}"), || {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .await
        };
        let pipeline = compiled.await.map_err(|e| gpu.explain(e))?;
        gpu.kernels.note_compile(cfg, mode);
        Ok(Kernel {
            cfg,
            mode,
            device: device.clone(),
            pipeline,
        })
    }

    /// The configuration this kernel was compiled for.
    pub fn config(&self) -> KernelConfig {
        self.cfg
    }

    /// The mode this kernel was compiled for.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub(crate) fn pipeline(&self) -> &wgpu::ComputePipeline {
        &self.pipeline
    }

    /// `Err` unless this is a `mode` kernel compiled on `gpu`'s device.
    pub(crate) fn expect(&self, gpu: &Gpu, mode: Mode) -> Result<(), String> {
        if self.mode != mode {
            return Err(format!(
                "this is a {} kernel, not a {} kernel",
                self.mode.name(),
                mode.name()
            ));
        }
        if gpu.device != self.device {
            return Err(format!(
                "this {} kernel was compiled on another device (reopened?); compile it again",
                self.mode.name()
            ));
        }
        Ok(())
    }

    /// Uploads `batch`, runs `repeats` dispatches of `squarings` Montgomery squarings each (every
    /// dispatch continues from the previous one's output) and reads the result back, like
    /// [`run_async`](super::run_async) without compiling. Needs a [`Mode::Squaring`] kernel compiled
    /// on `gpu`.
    pub async fn run_squarings_async(
        &self,
        gpu: &Gpu,
        batch: &Batch,
        squarings: u32,
        repeats: u32,
    ) -> Result<Run, String> {
        self.expect(gpu, Mode::Squaring)?;
        let groups = check_batch(&self.cfg, batch)?;
        gpu.check_health()?;
        run_on_device(
            gpu,
            &self.pipeline,
            self.cfg,
            batch,
            squarings,
            repeats,
            groups,
        )
        .await
        .map_err(|e| gpu.explain(e))
    }

    /// Multiplies each `(n, a, b)` `times` times and returns the result limbs, like
    /// [`run_mul_async`](super::run_mul_async) without compiling. Needs a [`Mode::Multiply`] kernel
    /// compiled on `gpu`.
    pub async fn run_multiplies_async(
        &self,
        gpu: &Gpu,
        values: &[(BigUint, BigUint, BigUint)],
        times: u32,
    ) -> Result<Vec<u32>, String> {
        self.expect(gpu, Mode::Multiply)?;
        let (count, groups) = check_mul_values(&self.cfg, values)?;
        gpu.check_health()?;
        mul_on_device(gpu, &self.pipeline, self.cfg, values, times, count, groups)
            .await
            .map_err(|e| gpu.explain(e))
    }
}

/// The kernels compiled on one device, and how often each was compiled.
#[derive(Default)]
pub(super) struct KernelCache {
    state: Mutex<CacheState>,
}

#[derive(Default)]
struct CacheState {
    kernels: Vec<Kernel>,
    compiles: Vec<(KernelConfig, Mode, u32)>,
}

impl KernelCache {
    fn lock(&self) -> std::sync::MutexGuard<'_, CacheState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn get(&self, cfg: KernelConfig, mode: Mode) -> Option<Kernel> {
        let state = self.lock();
        state
            .kernels
            .iter()
            .find(|k| k.mode == mode && k.cfg == cfg)
            .cloned()
    }

    fn insert(&self, kernel: &Kernel) {
        let mut state = self.lock();
        if !state
            .kernels
            .iter()
            .any(|k| k.mode == kernel.mode && k.cfg == kernel.cfg)
        {
            state.kernels.push(kernel.clone());
        }
    }

    #[cfg(feature = "fault-injection")]
    fn replace(&self, kernel: Kernel) {
        let mut state = self.lock();
        state
            .kernels
            .retain(|k| k.mode != kernel.mode || k.cfg != kernel.cfg);
        state.kernels.push(kernel);
    }

    fn note_compile(&self, cfg: KernelConfig, mode: Mode) {
        let mut state = self.lock();
        match state
            .compiles
            .iter_mut()
            .find(|(c, m, _)| *m == mode && *c == cfg)
        {
            Some((_, _, n)) => *n += 1,
            None => state.compiles.push((cfg, mode, 1)),
        }
    }
}

impl Gpu {
    /// The `mode` kernel of `cfg` for this device, compiled the first time and shared afterwards
    /// (the result is a clone of one compilation). Fails like [`Kernel::compile_async`]; a lost or
    /// poisoned device is an `Err` even when the kernel was compiled before.
    ///
    /// Kernels from [`Kernel::compile_async`] are not shared, and neither are kernels built from a
    /// caller's own source.
    pub async fn kernel_async(&self, cfg: KernelConfig, mode: Mode) -> Result<Kernel, String> {
        Kernel::check(self, &cfg, mode)?;
        if let Some(kernel) = self.kernels.get(cfg, mode) {
            return Ok(kernel);
        }
        let kernel = Kernel::compile_async(self, cfg, mode).await?;
        self.kernels.insert(&kernel);
        Ok(kernel)
    }

    /// Test only: makes `kernel` the shared kernel of its configuration and mode, so that everything
    /// that goes through [`Gpu::kernel_async`] runs it (a simulated faulty device).
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub fn inject_kernel(&self, kernel: Kernel) {
        self.kernels.replace(kernel);
    }

    /// Drops the shared kernels `keep` rejects. Kernels already handed out stay valid; this only
    /// frees what the cache itself holds (the tuner uses it to release the candidates it lost with).
    pub fn retain_kernels(&self, keep: impl Fn(&Kernel) -> bool) {
        self.kernels.lock().kernels.retain(|k| keep(k));
    }

    /// How often each `(configuration, mode)` was compiled on this device, in first-compiled order:
    /// every compile counts, shared or not. A configuration that appears with a count above 1 was
    /// compiled again by a caller that did not go through [`Gpu::kernel_async`].
    pub fn compile_counts(&self) -> Vec<(KernelConfig, Mode, u32)> {
        self.kernels.lock().compiles.clone()
    }
}
