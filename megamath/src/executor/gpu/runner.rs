//! Reusable Fermat-test runner: shader, pipeline and buffers are built once per (config, bits).
//!
//! Each call to [`Runner::fermat_async`] prepares the Montgomery inputs on the host (`R mod n`, the start
//! value `2R mod n`, `-n^-1 mod 2^limb_bits`, and the exponent `n - 1`), uploads them into the persistent
//! buffers and runs the `bits - 1` ladder iterations as a sequence of short dispatches ("segments"),
//! so no single submission runs long enough to trip a driver watchdog (Windows TDR). The segment length
//! ramps up from one iteration the first time a runner runs, and the runner remembers what it learned
//! (its `Pace`) for its later chunks and calls.
//!
//! A call that needs several dispatches splits its candidates evenly over them and, natively, keeps
//! the GPU busy: the next chunk is prepared, and the last one's results are turned into verdicts, on
//! host threads while the GPU runs the chunk between them.
//!
//! [`Runner::fermat_checked_async`] (after [`Runner::enable_gec_async`]) adds the Gerbicz-Li error check: every
//! block of [`GEC_BLOCK`] ladder iterations ends with `A <- A * y_prev`, `B <- B * x`, `y_prev <- x`,
//! and after the last block `A^(2^GEC_BLOCK) * 2^(sum V)` must equal `B` mod n. The iterations after
//! the last full block (the tail) are run twice, on `x` and on the copy in `y_prev`, and the two
//! results must agree mod n. A candidate failing either check gets [`Verdict::Retest`].
//!
//! Every ladder-kernel submission of either path runs at most one segment, so the checked path
//! splits its blocks, its tail and its check passes the same way (a block's boundary multiplies go
//! into the submission of its last segment). The checked path has a pace of its own, kept across
//! blocks, passes and chunks, so a device fast enough for a whole block per submission makes one
//! submission per block.
//!
//! Every ladder dispatch gets `fp = [first iteration, bits, words, role]`. The generated kernels
//! ignore the role (`fp.w`): 0 for the primary computation on `x`, 1 for the tail recomputation's
//! copy, 2 for the check's own passes (`A^(2^GEC_BLOCK)` and `2^(sum V)`). It lets a test that
//! builds the runner from a mutated kernel simulate a transient fault
//! in exactly one of these computations.

use super::{Gpu, Kernel, Mode, guarded};
use crate::arith::montgomery::{GEC_BLOCK, gec_blocks, gec_window_sum_words};
use crate::kernel::{KernelConfig, Variant};
use crate::scheme::LimbScheme;
use crate::verdict::Verdict;
use num_bigint::BigUint;
use num_traits::One;
use web_time::Instant;

#[derive(Clone, Copy, Debug, Default)]
pub struct RunStats {
    /// Wall time of the ladder dispatches (submit to completion).
    pub gpu_secs: f64,
    /// Host-side Montgomery preparation (`R mod n`, `2R mod n`, packing). In a call of several
    /// chunks it overlaps the GPU's work.
    pub host_prep_secs: f64,
    /// Handing the prepared inputs to the queue.
    pub upload_secs: f64,
    /// Reading the results back: the copy, the mapping and the wait for both.
    pub readback_secs: f64,
    /// Turning the results into verdicts on the host; overlaps the GPU like `host_prep_secs`.
    pub verdict_secs: f64,
    /// Candidates tested.
    pub tests: u64,
    /// Submissions containing the ladder kernel (plain and checked runs).
    pub dispatches: u64,
}

/// The smallest bit length a [`Runner`] accepts: 2, the length of n = 3, the smallest odd number
/// the Fermat test applies to. Every length from here up is supported (the kernel arithmetic needs
/// only R = 2^(limb_bits * limbs) > 16n, which `KernelConfig::for_bits_scheme` and
/// `KernelConfig::retarget` guarantee at any size).
pub const MIN_BITS: u32 = 2;

/// The default number of candidates per dispatch for callers that do not choose one (the engine's
/// `Options::capacity`): enough to fill a discrete GPU and to make the work around a dispatch small
/// next to it. A runner allocates its buffers for this many (at 2,029 bits about 8 MB each with
/// 32-bit limbs and 21 MB with 13-bit ones).
pub const DEFAULT_CAPACITY: u32 = 32768;

/// The capacity to build a runner with for `count` candidates of one bit length, when at most `most` may
/// go into a dispatch. Callers keep a runner per length, so a length with few candidates must not hold
/// the buffers of a full dispatch; rounding up to a power of two keeps a growing length from outgrowing
/// its runner ([`Runner::outgrown_by`]) more than a few times.
pub(crate) fn capacity_for(count: usize, most: u32) -> u32 {
    const LEAST: usize = 1024;
    let rounded = count.max(LEAST).checked_next_power_of_two();
    rounded
        .and_then(|c| u32::try_from(c).ok())
        .map_or(most, |c| c.min(most))
}

/// Fewest candidates worth a host thread of their own when verdicts are worked out: about a
/// microsecond each, against the tens of microseconds a thread costs to start.
const VERDICTS_PER_THREAD: usize = 1024;

/// The most bytes one of the runner's per-candidate buffers may take, whatever the device allows
/// (WebGPU's default storage binding). [`Gpu`] asks for the adapter's own limits, which are gigabytes
/// on many adapters, and a runner has several such buffers: a caller that asks for the largest
/// capacity must not run the device out of memory.
const MAX_BUFFER_BYTES: u64 = 128 << 20;

/// The error of a checked run on a runner without the Gerbicz state.
const NO_GEC: &str = "checked runs need Runner::enable_gec first";

/// `fp.w` of the primary computation's ladder dispatches.
const ROLE_PRIMARY: u32 = 0;
/// `fp.w` of the tail recomputation's copy.
const ROLE_TAIL_COPY: u32 = 1;
/// `fp.w` of the span check's passes over `A` and `y_prev`.
const ROLE_CHECK: u32 = 2;

/// The extra device state for checked runs ([`Runner::enable_gec_async`]).
struct Gec {
    /// The multiply kernel ([`Mode::Multiply`]).
    mul_kernel: Kernel,
    /// `[count, 1, 0, 0]` for the multiply kernel.
    mul_params: wgpu::Buffer,
    /// `A`, the product of the block starts.
    a_buf: wgpu::Buffer,
    /// `B`, the product of the block ends.
    b_buf: wgpu::Buffer,
    /// `y_prev`, the ladder state at the last block boundary (then the tail copy, then `2^(sum V)`).
    y_buf: wgpu::Buffer,
    /// `[lo, hi]` of `sum V` per candidate.
    sumv: wgpu::Buffer,
    /// `fp` of the tail recomputation's copy (role [`ROLE_TAIL_COPY`]).
    fp_tail: wgpu::Buffer,
    /// Readback for `A` and `B` (or the tail copy).
    staging2: wgpu::Buffer,
    /// Multiply `A <- A * y_prev`.
    bg_mul_a: wgpu::BindGroup,
    /// Multiply `B <- B * x`.
    bg_mul_b: wgpu::BindGroup,
    /// Ladder over `A` with an all-zero exponent (pure squarings).
    bg_lad_a: wgpu::BindGroup,
    /// Ladder over `y_prev` with the `sum V` exponent.
    bg_lad_y: wgpu::BindGroup,
    /// Ladder over `y_prev` with the real exponent (the tail recomputation).
    bg_lad_tail: wgpu::BindGroup,
}

/// A reusable batched Fermat tester for one kernel configuration and bit length.
pub struct Runner {
    cfg: KernelConfig,
    bits: u32,
    cap: u32,
    /// The capacity asked for, before the device's limits clamped it to `cap`.
    asked: u32,
    /// Host threads the candidates' preparation may use, 0 = every core ([`Runner::set_threads`]).
    threads: usize,
    words: u32,
    /// The Fermat ladder kernel ([`Mode::Fermat`]), shared through [`Gpu::kernel_async`].
    kernel: Kernel,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
    fp: wgpu::Buffer,
    n_buf: wgpu::Buffer,
    ninv_buf: wgpu::Buffer,
    x_buf: wgpu::Buffer,
    e_buf: wgpu::Buffer,
    staging: wgpu::Buffer,
    /// Iterations per ladder submission; `None` adapts so one submission takes about
    /// `target_secs`. Applies to plain and checked runs.
    pub segment_override: Option<u32>,
    /// Seconds one ladder dispatch should take when `segment_override` is `None`.
    pub target_secs: f64,
    /// Accumulated timings and counts.
    pub stats: RunStats,
    /// Device state for checked runs; `None` until [`Runner::enable_gec_async`].
    gec: Option<Gec>,
    /// What the plain path's dispatches taught, kept across chunks and calls.
    pace: Pace,
    /// The checked path's own, kept across blocks, passes, chunks and calls.
    checked_pace: Pace,
}

/// The ladder's adapted segment length and the size of the dispatches it was measured on. A new runner
/// starts at one iteration per submission, so a configuration, bit length or device that was never
/// timed always ramps up from the shortest dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pace {
    /// Ladder iterations per submission.
    seg: u32,
    /// Workgroups in the dispatches that `seg` was measured on.
    groups: u32,
}

impl Pace {
    /// Nothing learned yet.
    const NEW: Pace = Pace { seg: 1, groups: 1 };

    /// The segment length to start a dispatch of `groups` workgroups with. A dispatch no larger than the
    /// measured one takes no longer; a larger one takes at most proportionally longer, so its segment
    /// is shortened by that much.
    fn start(self, groups: u32) -> u32 {
        if groups <= self.groups {
            return self.seg;
        }
        let scaled = u64::from(self.seg) * u64::from(self.groups) / u64::from(groups);
        (scaled as u32).max(1)
    }

    /// The pace once a dispatch of `groups` workgroups has moved the segment length to `seg`. What a
    /// smaller dispatch than the measured one says about longer segments is kept out of it, so small
    /// calls between large ones do not send the large ones back up the ramp.
    fn learn(self, seg: u32, groups: u32) -> Pace {
        if groups < self.groups && seg >= self.seg {
            return self;
        }
        Pace { seg, groups }
    }
}

/// The segment length after a submission of `ran` iterations (at most `len`, the current length) took
/// `secs`: what would take `target_secs`, at most double the current length, so one odd measurement
/// cannot overshoot far. The remainder of a range (`ran < len`) is mostly fixed cost, so unless it ran
/// past the target itself it never shortens the segment.
fn next_segment(len: u32, ran: u32, secs: f64, target_secs: f64) -> u32 {
    let ideal = (target_secs * f64::from(ran) / secs) as u32;
    let floor = if ran < len && secs <= target_secs {
        len
    } else {
        1
    };
    ideal.clamp(floor, len.saturating_mul(2).max(2))
}

/// The shape of the host work around a dispatch: a copy of the runner's numbers, so that it can move
/// to another thread while the runner itself is busy with the GPU.
#[derive(Clone, Copy)]
struct Host {
    scheme: LimbScheme,
    limbs: usize,
    words: usize,
    bits: u32,
    /// Threads to use, 0 = every core ([`Runner::set_threads`]).
    threads: usize,
}

/// What a caller does with each chunk's verdicts as soon as they are known: it gets the chunk's
/// candidates and their verdicts, one chunk after another in the candidates' order. Natively, in a run of
/// several chunks, it is called on a host thread while the GPU works on a later chunk.
pub type OnChunk<'a> = &'a mut (dyn FnMut(&[BigUint], &[Verdict]) + Send);

/// What the device computed for one chunk, read back: `count * limbs` words each, empty where the run
/// has no such result.
#[derive(Default)]
struct Outputs {
    /// The ladder's final state.
    x: Vec<u32>,
    /// The tail recomputation's final state (checked runs with a tail).
    tail_copy: Vec<u32>,
    /// `A^(2^GEC_BLOCK) * 2^(sum V)` of every candidate, then `B` of every candidate (checked runs with
    /// at least one block).
    ab: Vec<u32>,
}

/// One ladder pass of a segmented submission: the bind group, the `fp` uniform it reads and that
/// uniform's `[bits, words, role]` (its `fp.x` is each segment's first iteration).
struct LadderPass<'a> {
    bg: &'a wgpu::BindGroup,
    fp: &'a wgpu::Buffer,
    fp_yzw: [u32; 3],
}

/// What [`Runner::ladder_segments`] did.
struct Segmented {
    /// Submit-to-completion wall time of its submissions.
    secs: f64,
    /// Its submissions.
    dispatches: u64,
    /// The pace to start the next range with.
    pace: Pace,
}

/// One dispatch-sized chunk of candidates, prepared on the host: the Montgomery inputs of each
/// (`R mod n`, the start value, `-n^-1`, the exponent). Made by [`Runner::prepare`], which needs no
/// device, and run by [`Runner::fermat_prepared_async`] or [`Runner::fermat_checked_prepared_async`],
/// so a caller can do the host work outside whatever lock guards the GPU.
pub struct Prepared<'a> {
    ns: &'a [BigUint],
    inputs: Inputs,
    /// Seconds the host preparation took (added to the runner's stats when the chunk runs).
    prep_secs: f64,
}

impl Prepared<'_> {
    /// How many candidates.
    pub fn len(&self) -> usize {
        self.ns.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.ns.is_empty()
    }
}

/// The host-side inputs of some candidates, one after another.
#[derive(Default)]
struct Inputs {
    /// The moduli, `limbs` words each.
    n: Vec<u32>,
    /// The start values `2R mod n`, `limbs` words each.
    x0: Vec<u32>,
    /// `-n^-1 mod 2^limb_bits`.
    ninv: Vec<u32>,
    /// The exponents `n - 1`, `words` words each.
    e: Vec<u32>,
    /// `R mod n`, `limbs` words each: the Montgomery form of 1, which the ladder result must equal for
    /// a pass.
    r: Vec<u32>,
}

impl Runner {
    /// Builds the buffers and gets the shared Fermat kernel ([`Gpu::kernel_async`] with
    /// [`Mode::Fermat`]) for `bits`-bit candidates, `bits >= MIN_BITS` (2). `capacity` (the most
    /// candidates per dispatch) is clamped to the dispatch-size and storage-binding limits, and to
    /// 128 MiB a buffer.
    pub async fn new_async(
        gpu: &Gpu,
        cfg: KernelConfig,
        bits: u32,
        capacity: u32,
    ) -> Result<Runner, String> {
        // Checked before the kernel is compiled, so a bad configuration gets the runner's error.
        Self::check_new(gpu, cfg, bits, capacity)?;
        let kernel = gpu.kernel_async(cfg, Mode::Fermat).await?;
        Self::build(gpu, kernel, bits, capacity)
            .await
            .map_err(|e| gpu.explain(e))
    }

    /// [`Runner::new_async`] with a [`Mode::Fermat`] kernel the caller already has, compiled on `gpu`
    /// (from [`Gpu::kernel_async`], or built from a source of their own).
    pub async fn new_with_kernel_async(
        gpu: &Gpu,
        kernel: Kernel,
        bits: u32,
        capacity: u32,
    ) -> Result<Runner, String> {
        Self::check_new(gpu, kernel.config(), bits, capacity)?;
        kernel.expect(gpu, Mode::Fermat)?;
        Self::build(gpu, kernel, bits, capacity)
            .await
            .map_err(|e| gpu.explain(e))
    }

    /// [`Runner::new_async`] with a caller-supplied Fermat ladder source instead of the generated one.
    ///
    /// `fermat_wgsl` must follow the binding contract of [`KernelConfig::try_fermat_wgsl_for`]
    /// for `cfg` (bindings 0 to 5, the same instance layout and `fp` meaning; `fp.w` carries the
    /// pass role described in the module docs). This is a seam for simulating faulty devices in
    /// tests (feature `fault-injection`); production code uses [`Runner::new_async`]. The kernel is
    /// compiled for this runner alone and is not shared.
    #[cfg(feature = "fault-injection")]
    pub async fn new_with_source_async(
        gpu: &Gpu,
        cfg: KernelConfig,
        bits: u32,
        capacity: u32,
        fermat_wgsl: String,
    ) -> Result<Runner, String> {
        Self::check_new(gpu, cfg, bits, capacity)?;
        let kernel = Kernel::compile_with_source_async(gpu, cfg, Mode::Fermat, fermat_wgsl).await?;
        Self::build(gpu, kernel, bits, capacity)
            .await
            .map_err(|e| gpu.explain(e))
    }

    /// The configuration, size and device checks of [`Runner::new_async`].
    fn check_new(gpu: &Gpu, cfg: KernelConfig, bits: u32, capacity: u32) -> Result<(), String> {
        cfg.validate()?;
        if cfg.variant != Variant::Unrolled {
            return Err("the Fermat runner needs the unrolled variant".into());
        }
        // The ladder runs `bits - 1` iterations and reads exponent bit `bits - 2 - iteration`, which
        // needs bits >= 2; below that there is no odd n >= 3 anyway.
        if bits < MIN_BITS {
            return Err(format!(
                "{bits} bits is below the {MIN_BITS}-bit minimum (the smallest odd candidate, n = 3, has {MIN_BITS} bits)"
            ));
        }
        if cfg.r_bits() < bits + 4 {
            return Err(format!(
                "{} limbs give R = 2^{}, which is not above 16n for {bits}-bit n (use KernelConfig::for_bits)",
                cfg.limbs,
                cfg.r_bits()
            ));
        }
        if capacity == 0 {
            return Err("capacity must be at least 1".into());
        }
        cfg.check_caps(gpu.caps())?;
        gpu.check_subgroups(cfg.tpi)?;
        gpu.check_health()
    }

    async fn build(gpu: &Gpu, kernel: Kernel, bits: u32, capacity: u32) -> Result<Runner, String> {
        let cfg = kernel.config();
        let words = bits.div_ceil(32);
        let limits = gpu.device.limits();
        let max_groups = u64::from(limits.max_compute_workgroups_per_dimension.min(65535));
        let by_groups = max_groups * u64::from(cfg.instances_per_workgroup());
        let bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            .min(MAX_BUFFER_BYTES);
        let cap = clamp_capacity(capacity, by_groups, bytes, cfg.limbs, words)?;

        let device = &gpu.device;
        let limb_bytes = u64::from(cap) * u64::from(cfg.limbs) * 4;
        let (params, fp, n_buf, ninv_buf, x_buf, e_buf, staging) =
            guarded(device, "buffer creation", || {
                let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                        mapped_at_creation: false,
                    })
                };
                let uniform = |label: &str| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(label),
                        size: 16,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                };
                let params = uniform("params");
                let fp = uniform("fp");
                let n_buf = storage("n", limb_bytes, wgpu::BufferUsages::empty());
                let ninv_buf = storage("ninv", u64::from(cap) * 4, wgpu::BufferUsages::empty());
                let x_buf = storage("x", limb_bytes, wgpu::BufferUsages::COPY_SRC);
                let e_buf = storage(
                    "e",
                    u64::from(cap) * u64::from(words) * 4,
                    wgpu::BufferUsages::empty(),
                );
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("staging"),
                    size: limb_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (params, fp, n_buf, ninv_buf, x_buf, e_buf, staging)
            })
            .await?;

        let bind_group = guarded(device, "bind group creation", || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fermat"),
                layout: &kernel.pipeline().get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: n_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ninv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: e_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: fp.as_entire_binding(),
                    },
                ],
            })
        })
        .await?;
        Ok(Runner {
            cfg,
            bits,
            cap,
            asked: capacity,
            threads: 0,
            words,
            kernel,
            bind_group,
            params,
            fp,
            n_buf,
            ninv_buf,
            x_buf,
            e_buf,
            staging,
            segment_override: None,
            target_secs: 0.1,
            stats: RunStats::default(),
            gec: None,
            pace: Pace::NEW,
            checked_pace: Pace::NEW,
        })
    }

    /// The kernel configuration it runs.
    pub fn config(&self) -> KernelConfig {
        self.cfg
    }

    /// Most candidates per dispatch (after clamping to the device limits).
    pub fn capacity(&self) -> u32 {
        self.cap
    }

    /// Whether a runner built for `capacity` would take more candidates a dispatch than this one, as far
    /// as what was asked for goes (the device clamps both alike).
    pub(crate) fn outgrown_by(&self, capacity: u32) -> bool {
        capacity > self.asked
    }

    /// Limits the host threads that prepare the candidates (the Montgomery inputs of a chunk) to
    /// `threads`, 0 meaning every core, which is the default. A browser prepares on its one thread.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads;
    }

    /// Base-2 Fermat verdicts for `ns` (each odd with exactly `bits` bits), in order:
    /// [`Verdict::ProbablePrime`] or [`Verdict::Composite`] (this unchecked path never answers
    /// [`Verdict::Retest`]). Any number of candidates; they are processed in chunks of
    /// `capacity()`. A lost device, a timed-out wait or an uncaptured wgpu error is an `Err` (see
    /// `Gpu::check_health`); the runner's buffers are then in an unknown state and it should be
    /// dropped.
    ///
    /// Natively the future blocks the thread that polls it until the run is over, as every GPU wait does
    /// ([`Gpu::wait_async`]), and a call of several chunks runs two more host threads meanwhile. In an async
    /// executor, give it a thread that may block. In a browser it yields while the GPU runs.
    pub async fn fermat_async(
        &mut self,
        gpu: &Gpu,
        ns: &[BigUint],
    ) -> Result<Vec<Verdict>, String> {
        self.run(gpu, ns, false, &mut |_, _| {}).await
    }

    /// [`Runner::fermat_async`], or with `checked` [`Runner::fermat_checked_async`], that hands every
    /// chunk's verdicts to `on_chunk` as well. Host work on them (the policy's CPU re-checks) then
    /// overlaps the GPU's work on the next chunk. When the run fails, `on_chunk` may already have seen
    /// some of its chunks: the caller must drop what it made of them.
    pub async fn fermat_with_async(
        &mut self,
        gpu: &Gpu,
        ns: &[BigUint],
        checked: bool,
        on_chunk: OnChunk<'_>,
    ) -> Result<Vec<Verdict>, String> {
        if checked && self.gec.is_none() {
            return Err(NO_GEC.into());
        }
        self.run(gpu, ns, checked, on_chunk).await
    }

    /// The host work's parameters.
    fn host(&self) -> Host {
        Host {
            scheme: self.cfg.scheme,
            limbs: self.cfg.limbs as usize,
            words: self.words as usize,
            bits: self.bits,
            threads: self.threads,
        }
    }

    /// Verdicts for any number of candidates, in chunks of at most `capacity()`.
    async fn run(
        &mut self,
        gpu: &Gpu,
        ns: &[BigUint],
        checked: bool,
        on_chunk: OnChunk<'_>,
    ) -> Result<Vec<Verdict>, String> {
        gpu.check_health()?;
        let per = chunk_len(ns.len(), self.cap as usize);
        #[cfg(not(target_arch = "wasm32"))]
        if ns.len() > per {
            return self
                .run_overlapped(gpu, ns, per, checked, on_chunk)
                .map_err(|e| gpu.explain(e));
        }
        let host = self.host();
        let mut out = Vec::with_capacity(ns.len());
        for (k, chunk) in ns.chunks(per).enumerate() {
            let verdicts = async {
                let prepared = host.prepare(chunk, k * per)?;
                self.run_prepared(gpu, &prepared, checked).await
            }
            .await
            .map_err(|e| gpu.explain(e))?;
            on_chunk(chunk, &verdicts);
            out.extend(verdicts);
        }
        Ok(out)
    }

    /// Several chunks of `per` candidates, with the host work overlapping the GPU's: while chunk `k`
    /// runs, one thread prepares chunk `k + 1` and another turns the results of chunk `k - 1` into
    /// verdicts and hands them to `on_chunk` (each may split its work over [`Runner::set_threads`]
    /// threads). Both are joined before their successors start, so `on_chunk` sees the chunks in order
    /// and at most two chunks are in memory besides the one that runs.
    ///
    /// It blocks, which changes nothing natively: every GPU wait does ([`Gpu::wait_async`]). An error
    /// stops the run once the host threads have finished the chunk they are on.
    #[cfg(not(target_arch = "wasm32"))]
    fn run_overlapped(
        &mut self,
        gpu: &Gpu,
        ns: &[BigUint],
        per: usize,
        checked: bool,
        on_chunk: OnChunk<'_>,
    ) -> Result<Vec<Verdict>, String> {
        use std::sync::{Mutex, PoisonError};
        use std::thread::ScopedJoinHandle;
        fn join<T>(handle: ScopedJoinHandle<'_, T>) -> T {
            handle
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        }
        let host = self.host();
        let on_chunk = Mutex::new(on_chunk);
        let finish = |prepared: Prepared<'_>, outputs: Outputs| {
            let done = host.finish(&prepared, &outputs);
            let mut on_chunk = on_chunk.lock().unwrap_or_else(PoisonError::into_inner);
            on_chunk(prepared.ns, &done.0);
            done
        };
        let finish = &finish;
        std::thread::scope(|s| {
            let mut out = Vec::with_capacity(ns.len());
            let mut chunks = ns.chunks(per).enumerate();
            let mut prepare_next = || {
                chunks
                    .next()
                    .map(|(k, chunk)| s.spawn(move || host.prepare(chunk, k * per)))
            };
            let mut preparing = prepare_next();
            let mut finishing: Option<ScopedJoinHandle<'_, (Vec<Verdict>, f64)>> = None;
            while let Some(handle) = preparing.take() {
                let prepared = join(handle)?;
                preparing = prepare_next();
                let outputs = pollster::block_on(self.run_on_device(gpu, &prepared, checked))?;
                if let Some(handle) = finishing.take() {
                    self.collect(&mut out, join(handle));
                }
                finishing = Some(s.spawn(move || finish(prepared, outputs)));
            }
            if let Some(handle) = finishing {
                self.collect(&mut out, join(handle));
            }
            Ok(out)
        })
    }

    /// Appends one chunk's verdicts, which took `secs` to work out, to `out`.
    fn collect(&mut self, out: &mut Vec<Verdict>, (verdicts, secs): (Vec<Verdict>, f64)) {
        self.stats.verdict_secs += secs;
        self.stats.tests += verdicts.len() as u64;
        out.extend(verdicts);
    }

    /// One prepared chunk from upload to verdicts.
    async fn run_prepared(
        &mut self,
        gpu: &Gpu,
        prepared: &Prepared<'_>,
        checked: bool,
    ) -> Result<Vec<Verdict>, String> {
        let outputs = self.run_on_device(gpu, prepared, checked).await?;
        let mut out = Vec::new();
        self.collect(&mut out, self.host().finish(prepared, &outputs));
        Ok(out)
    }

    /// The device's part of one prepared chunk: uploads, runs the plain or the checked ladder and reads
    /// the results back.
    async fn run_on_device(
        &mut self,
        gpu: &Gpu,
        prepared: &Prepared<'_>,
        checked: bool,
    ) -> Result<Outputs, String> {
        if prepared.is_empty() {
            return Ok(Outputs::default());
        }
        if checked {
            self.checked_chunk(gpu, prepared).await
        } else {
            self.fermat_chunk(gpu, prepared).await
        }
    }

    /// The host half of a chunk: validates `ns` (at most [`Runner::capacity`] candidates, each odd with
    /// exactly `bits` bits) and computes the Montgomery inputs. It touches no device, so it can run
    /// while another thread holds the GPU, or before a lock on it is taken.
    pub fn prepare<'a>(&self, ns: &'a [BigUint]) -> Result<Prepared<'a>, String> {
        if ns.len() > self.cap as usize {
            return Err(format!(
                "{} candidates exceed the runner's capacity of {} per dispatch",
                ns.len(),
                self.cap
            ));
        }
        self.host().prepare(ns, 0)
    }

    /// The GPU half of [`Runner::fermat_async`] for one prepared chunk: uploads, runs the ladder and
    /// reads the verdicts back. Fails like `fermat_async` (and then the runner should be dropped).
    pub async fn fermat_prepared_async(
        &mut self,
        gpu: &Gpu,
        prepared: &Prepared<'_>,
    ) -> Result<Vec<Verdict>, String> {
        gpu.check_health()?;
        self.run_prepared(gpu, prepared, false)
            .await
            .map_err(|e| gpu.explain(e))
    }

    /// One prepared chunk through the plain ladder.
    async fn fermat_chunk(
        &mut self,
        gpu: &Gpu,
        prepared: &Prepared<'_>,
    ) -> Result<Outputs, String> {
        let count = prepared.ns.len() as u32;
        self.upload_prepared(gpu, prepared);
        self.ladder_range(gpu, count, 0, self.bits - 1).await?;
        Ok(Outputs {
            x: self.read_x(gpu, count).await?,
            ..Outputs::default()
        })
    }

    /// The uploads of `n`, the start values, `ninv` and the exponents of a prepared chunk.
    fn upload_prepared(&mut self, gpu: &Gpu, prepared: &Prepared<'_>) {
        self.stats.host_prep_secs += prepared.prep_secs;
        let t = Instant::now();
        let (queue, inputs) = (&gpu.queue, &prepared.inputs);
        queue.write_buffer(&self.n_buf, 0, bytemuck::cast_slice(&inputs.n));
        queue.write_buffer(&self.x_buf, 0, bytemuck::cast_slice(&inputs.x0));
        queue.write_buffer(&self.ninv_buf, 0, bytemuck::cast_slice(&inputs.ninv));
        queue.write_buffer(&self.e_buf, 0, bytemuck::cast_slice(&inputs.e));
        self.stats.upload_secs += t.elapsed().as_secs_f64();
    }

    /// Ladder iterations `from..to` on the first `count` candidates of `x_buf`, as a sequence of
    /// short dispatches whose length adapts so each takes about `target_secs`. A runner's first
    /// one is a single iteration (cheap even on a CPU adapter); later chunks and calls start at the
    /// length learned so far.
    async fn ladder_range(
        &mut self,
        gpu: &Gpu,
        count: u32,
        from: u32,
        to: u32,
    ) -> Result<(), String> {
        let pass = self.primary_pass();
        let done = self
            .ladder_segments(gpu, count, (from, to), &[pass], false, self.pace)
            .await?;
        self.record(&done);
        self.pace = done.pace;
        Ok(())
    }

    /// The ladder pass over `x` with the real exponent (role [`ROLE_PRIMARY`]).
    fn primary_pass(&self) -> LadderPass<'_> {
        LadderPass {
            bg: &self.bind_group,
            fp: &self.fp,
            fp_yzw: [self.bits, self.words, ROLE_PRIMARY],
        }
    }

    /// Ladder iterations `from..to` of every pass in `passes` on the first `count` candidates, as a
    /// sequence of submissions of at most one segment each; every submission runs all the passes on
    /// the same segment with the same `params`. With `boundary`, the submission of the last segment
    /// ends with `A <- A * y_prev`, `B <- B * x` and `y_prev <- x` (in that order: the multiplies use
    /// the old `y_prev`, the copy comes last).
    ///
    /// The segment length is `segment_override` if set (then `pace` comes back unchanged); otherwise it
    /// starts where `pace` says and after each submission moves toward `target_secs` ([`next_segment`]).
    async fn ladder_segments(
        &self,
        gpu: &Gpu,
        count: u32,
        (from, to): (u32, u32),
        passes: &[LadderPass<'_>],
        boundary: bool,
        pace: Pace,
    ) -> Result<Segmented, String> {
        let (device, queue) = (&gpu.device, &gpu.queue);
        let groups = count.div_ceil(self.cfg.instances_per_workgroup());
        let gec = match boundary {
            true => Some(self.gec.as_ref().ok_or(NO_GEC)?),
            false => None,
        };
        let mut out = Segmented {
            secs: 0.0,
            dispatches: 0,
            pace,
        };
        let mut len = self
            .segment_override
            .unwrap_or_else(|| pace.start(groups))
            .max(1);
        let mut done = from;
        while done < to {
            let this = len.min(to - done);
            queue.write_buffer(
                &self.params,
                0,
                bytemuck::cast_slice(&[count, this, 0u32, 0u32]),
            );
            let mut enc = device.create_command_encoder(&Default::default());
            for p in passes {
                let [y, z, w] = p.fp_yzw;
                queue.write_buffer(p.fp, 0, bytemuck::cast_slice(&[done, y, z, w]));
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(self.kernel.pipeline());
                pass.set_bind_group(0, p.bg, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            if let Some(gec) = gec.filter(|_| done + this == to) {
                for bg in [&gec.bg_mul_a, &gec.bg_mul_b] {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(gec.mul_kernel.pipeline());
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
                let bytes = u64::from(count) * u64::from(self.cfg.limbs) * 4;
                enc.copy_buffer_to_buffer(&self.x_buf, 0, &gec.y_buf, 0, bytes);
            }
            let t = Instant::now();
            queue.submit([enc.finish()]);
            gpu.wait_async().await?;
            let dt = t.elapsed().as_secs_f64();
            out.secs += dt;
            out.dispatches += 1;
            done += this;
            if self.segment_override.is_none() {
                len = next_segment(len, this, dt, self.target_secs);
                out.pace = out.pace.learn(len, groups);
            }
        }
        Ok(out)
    }

    /// Adds a [`Runner::ladder_segments`] result to the stats.
    fn record(&mut self, done: &Segmented) {
        self.stats.gpu_secs += done.secs;
        self.stats.dispatches += done.dispatches;
    }

    /// [`Runner::record`] for the checked path, which also keeps the pace.
    fn record_checked(&mut self, done: &Segmented) {
        self.record(done);
        self.checked_pace = done.pace;
    }

    /// Reads back the ladder state of the first `count` candidates (`count * limbs` words) and
    /// checks that every limb is normalised.
    async fn read_x(&mut self, gpu: &Gpu, count: u32) -> Result<Vec<u32>, String> {
        let t = Instant::now();
        let (device, queue) = (&gpu.device, &gpu.queue);
        let bytes = u64::from(count) * u64::from(self.cfg.limbs) * 4;
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.x_buf, 0, &self.staging, 0, bytes);
        queue.submit([enc.finish()]);
        let x = gpu.read_back_async(&self.staging, bytes).await?;
        self.stats.readback_secs += t.elapsed().as_secs_f64();
        if !self.cfg.scheme.normalised(&x) {
            return Err("kernel returned an unnormalised limb".into());
        }
        Ok(x)
    }

    /// Allocates the state for checked runs ([`Runner::fermat_checked_async`]): the shared multiply
    /// kernel ([`Mode::Multiply`]) and three more numbers per candidate (`A`, `B`, `y_prev`) plus
    /// small buffers. Calling it again does nothing. Errors (including a lost device) are an `Err`.
    pub async fn enable_gec_async(&mut self, gpu: &Gpu) -> Result<(), String> {
        if self.gec.is_some() {
            return Ok(());
        }
        let kernel = gpu.kernel_async(self.cfg, Mode::Multiply).await?;
        self.enable_gec_with_kernel_async(gpu, kernel).await
    }

    /// [`Runner::enable_gec_async`] with a caller-supplied multiply source instead of the generated one.
    ///
    /// `mul_wgsl` must follow the binding contract of [`KernelConfig::try_mul_wgsl_for`] for this
    /// runner's configuration (bindings 0 to 4). This is a seam for simulating faulty devices in
    /// tests (feature `fault-injection`). Does nothing when the check state already exists.
    #[cfg(feature = "fault-injection")]
    pub async fn enable_gec_with_source_async(
        &mut self,
        gpu: &Gpu,
        mul_wgsl: String,
    ) -> Result<(), String> {
        if self.gec.is_some() {
            return Ok(());
        }
        let kernel =
            Kernel::compile_with_source_async(gpu, self.cfg, Mode::Multiply, mul_wgsl).await?;
        self.enable_gec_with_kernel_async(gpu, kernel).await
    }

    /// [`Runner::enable_gec_async`] with a [`Mode::Multiply`] kernel the caller already has,
    /// compiled on `gpu` for this runner's configuration. Does nothing when the check state exists.
    pub async fn enable_gec_with_kernel_async(
        &mut self,
        gpu: &Gpu,
        kernel: Kernel,
    ) -> Result<(), String> {
        if self.gec.is_some() {
            return Ok(());
        }
        gpu.check_health()?;
        kernel.expect(gpu, Mode::Multiply)?;
        if kernel.config() != self.cfg {
            return Err("the multiply kernel was compiled for another configuration".into());
        }
        let gec = self
            .build_gec(gpu, kernel)
            .await
            .map_err(|e| gpu.explain(e))?;
        self.gec = Some(gec);
        Ok(())
    }

    async fn build_gec(&self, gpu: &Gpu, mul_kernel: Kernel) -> Result<Gec, String> {
        let cfg = self.cfg;
        let device = &gpu.device;
        let cap = u64::from(self.cap);
        let limb_bytes = cap * u64::from(cfg.limbs) * 4;
        let (mul_params, fp_tail, a_buf, b_buf, y_buf, zero_e, sumv, staging2) =
            guarded(device, "Gerbicz buffer creation", || {
                let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                        mapped_at_creation: false,
                    })
                };
                let uniform = |label: &str| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(label),
                        size: 16,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                };
                let mul_params = uniform("gec mul params");
                let fp_tail = uniform("gec tail fp");
                // A and B are read back for the comparison; x is copied into y_prev, and y_prev
                // (the tail copy) is read back.
                let a_buf = storage("gec A", limb_bytes, wgpu::BufferUsages::COPY_SRC);
                let b_buf = storage("gec B", limb_bytes, wgpu::BufferUsages::COPY_SRC);
                let y_buf = storage("gec y_prev", limb_bytes, wgpu::BufferUsages::COPY_SRC);
                // Never written: wgpu zero-initialises buffers, so this is an all-zero exponent.
                let zero_e = storage("gec zero exponent", cap * 8, wgpu::BufferUsages::empty());
                let sumv = storage("gec sum V", cap * 8, wgpu::BufferUsages::empty());
                // A and B side by side (or the tail copy alone).
                let staging2 = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gec staging"),
                    size: 2 * limb_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (
                    mul_params, fp_tail, a_buf, b_buf, y_buf, zero_e, sumv, staging2,
                )
            })
            .await?;
        // Bindings 0.. in order: the bind groups keep their buffers (e.g. `zero_e`) alive.
        let group = |layout: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| {
            let entries: Vec<wgpu::BindGroupEntry> = bufs
                .iter()
                .zip(0u32..)
                .map(|(buf, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: buf.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gec"),
                layout,
                entries: &entries,
            })
        };
        let (bg_mul_a, bg_mul_b, bg_lad_a, bg_lad_y, bg_lad_tail) =
            guarded(device, "Gerbicz bind group creation", || {
                let mul = mul_kernel.pipeline().get_bind_group_layout(0);
                let lad = self.kernel.pipeline().get_bind_group_layout(0);
                let (p, n, ninv, fp) = (&self.params, &self.n_buf, &self.ninv_buf, &self.fp);
                (
                    group(&mul, &[&mul_params, n, ninv, &a_buf, &y_buf]),
                    group(&mul, &[&mul_params, n, ninv, &b_buf, &self.x_buf]),
                    group(&lad, &[p, n, ninv, &a_buf, &zero_e, fp]),
                    group(&lad, &[p, n, ninv, &y_buf, &sumv, fp]),
                    group(&lad, &[p, n, ninv, &y_buf, &self.e_buf, &fp_tail]),
                )
            })
            .await?;
        Ok(Gec {
            mul_kernel,
            mul_params,
            fp_tail,
            a_buf,
            b_buf,
            y_buf,
            sumv,
            staging2,
            bg_mul_a,
            bg_mul_b,
            bg_lad_a,
            bg_lad_y,
            bg_lad_tail,
        })
    }

    /// Base-2 Fermat verdicts for `ns` with the Gerbicz check: like [`Runner::fermat_async`], but a
    /// candidate whose computation fails the check gets [`Verdict::Retest`] instead of a verdict.
    /// Needs [`Runner::enable_gec_async`] first (else `Err`).
    pub async fn fermat_checked_async(
        &mut self,
        gpu: &Gpu,
        ns: &[BigUint],
    ) -> Result<Vec<Verdict>, String> {
        self.fermat_with_async(gpu, ns, true, &mut |_, _| {}).await
    }

    /// The GPU half of [`Runner::fermat_checked_async`] for one prepared chunk (see
    /// [`Runner::prepare`]). Needs [`Runner::enable_gec_async`] first.
    pub async fn fermat_checked_prepared_async(
        &mut self,
        gpu: &Gpu,
        prepared: &Prepared<'_>,
    ) -> Result<Vec<Verdict>, String> {
        if self.gec.is_none() {
            return Err(NO_GEC.into());
        }
        gpu.check_health()?;
        self.run_prepared(gpu, prepared, true)
            .await
            .map_err(|e| gpu.explain(e))
    }

    /// One prepared chunk through the checked ladder.
    async fn checked_chunk(
        &mut self,
        gpu: &Gpu,
        prepared: &Prepared<'_>,
    ) -> Result<Outputs, String> {
        let inputs = &prepared.inputs;
        let count = prepared.ns.len() as u32;
        let bits = self.bits;
        let scheme = self.cfg.scheme;
        let nb = gec_blocks(bits, GEC_BLOCK);
        let tail = bits - 1 - nb * GEC_BLOCK;
        let bytes = u64::from(count) * u64::from(self.cfg.limbs) * 4;

        // 1. Upload: the ladder inputs, A = B = 1~, y_prev = x0, and sum V.
        self.upload_prepared(gpu, prepared);
        let t = Instant::now();
        let sums: Vec<u32> = inputs
            .e
            .chunks(self.words as usize)
            .flat_map(|e| {
                let sum = gec_window_sum_words(e, bits, GEC_BLOCK);
                [sum as u32, (sum >> 32) as u32]
            })
            .collect();
        self.stats.host_prep_secs += t.elapsed().as_secs_f64();
        {
            let gec = self.gec.as_ref().ok_or(NO_GEC)?;
            let queue = &gpu.queue;
            queue.write_buffer(&gec.a_buf, 0, bytemuck::cast_slice(&inputs.r));
            queue.write_buffer(&gec.b_buf, 0, bytemuck::cast_slice(&inputs.r));
            queue.write_buffer(&gec.y_buf, 0, bytemuck::cast_slice(&inputs.x0));
            queue.write_buffer(&gec.sumv, 0, bytemuck::cast_slice(&sums));
            queue.write_buffer(
                &gec.mul_params,
                0,
                bytemuck::cast_slice(&[count, 1u32, 0u32, 0u32]),
            );
        }

        // 2. The blocks: ladder, then (at the boundary) A <- A * y_prev, B <- B * x, y_prev <- x.
        for blk in 0..nb {
            self.block_step(gpu, count, blk * GEC_BLOCK).await?;
        }

        // 3. The tail runs on `x` and on its copy in `y_prev` (both equal x0 when nb == 0); the two
        // must agree mod n.
        let mut tail_copy = Vec::new();
        if tail > 0 {
            self.tail_step(gpu, count, nb * GEC_BLOCK, tail).await?;
            let gec = self.gec.as_ref().ok_or(NO_GEC)?;
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&gec.y_buf, 0, &gec.staging2, 0, bytes);
            gpu.queue.submit([enc.finish()]);
            tail_copy = gpu.read_back_async(&gec.staging2, bytes).await?;
            if !scheme.normalised(&tail_copy) {
                return Err("kernel returned an unnormalised limb".into());
            }
        }

        // 4. The span check: A^(2^GEC_BLOCK) * 2^(sum V) == B (mod n).
        let mut ab = Vec::new();
        if nb > 0 {
            // a. A <- A^(2^GEC_BLOCK): exponent bits 40..1 of the all-zero `zero_e`, so no doubling.
            self.check_pass(gpu, count, |g| &g.bg_lad_a, GEC_BLOCK, GEC_BLOCK + 2)
                .await?;
            // b. y_prev <- (2^(sum V))~: from 1~, read the bits L-1..0 of `sumv`, where
            // L = 40 + bitlen(nb) bounds the bit length of sum V < nb * 2^40 (and is at most 64).
            let gec = self.gec.as_ref().ok_or(NO_GEC)?;
            gpu.queue
                .write_buffer(&gec.y_buf, 0, bytemuck::cast_slice(&inputs.r));
            let l = GEC_BLOCK + (32 - nb.leading_zeros());
            self.check_pass(gpu, count, |g| &g.bg_lad_y, l, l + 1)
                .await?;
            let gec = self.gec.as_ref().ok_or(NO_GEC)?;
            // c. A <- A * 2^(sum V).
            let groups = count.div_ceil(self.cfg.instances_per_workgroup());
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(gec.mul_kernel.pipeline());
                pass.set_bind_group(0, &gec.bg_mul_a, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            let t = Instant::now();
            gpu.queue.submit([enc.finish()]);
            gpu.wait_async().await?;
            let dt = t.elapsed().as_secs_f64();
            // d. Read A and B back, to be compared (both are in [0, 2n)).
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&gec.a_buf, 0, &gec.staging2, 0, bytes);
            enc.copy_buffer_to_buffer(&gec.b_buf, 0, &gec.staging2, bytes, bytes);
            gpu.queue.submit([enc.finish()]);
            ab = gpu.read_back_async(&gec.staging2, 2 * bytes).await?;
            if !scheme.normalised(&ab) {
                return Err("kernel returned an unnormalised limb".into());
            }
            self.stats.gpu_secs += dt;
        }

        // 5. The ladder's result; `Host::finish` does the comparisons.
        Ok(Outputs {
            x: self.read_x(gpu, count).await?,
            tail_copy,
            ab,
        })
    }

    /// The [`GEC_BLOCK`] ladder iterations of the block starting at iteration `first` on `x`, then
    /// (in the submission of the block's last segment) `A <- A * y_prev`, `B <- B * x` and
    /// `y_prev <- x`.
    async fn block_step(&mut self, gpu: &Gpu, count: u32, first: u32) -> Result<(), String> {
        let pass = self.primary_pass();
        let range = (first, first + GEC_BLOCK);
        let done = self
            .ladder_segments(gpu, count, range, &[pass], true, self.checked_pace)
            .await?;
        self.record_checked(&done);
        Ok(())
    }

    /// `iters` tail iterations from iteration `first` on both `x` (role [`ROLE_PRIMARY`]) and its
    /// copy in `y_prev` (role [`ROLE_TAIL_COPY`]); each segment's submission runs both.
    async fn tail_step(
        &mut self,
        gpu: &Gpu,
        count: u32,
        first: u32,
        iters: u32,
    ) -> Result<(), String> {
        let gec = self.gec.as_ref().ok_or(NO_GEC)?;
        let copy = LadderPass {
            bg: &gec.bg_lad_tail,
            fp: &gec.fp_tail,
            fp_yzw: [self.bits, self.words, ROLE_TAIL_COPY],
        };
        let passes = [self.primary_pass(), copy];
        let range = (first, first + iters);
        let done = self
            .ladder_segments(gpu, count, range, &passes, false, self.checked_pace)
            .await?;
        self.record_checked(&done);
        Ok(())
    }

    /// `iters` iterations from 0 of one of the span check's passes over `bg` (role
    /// [`ROLE_CHECK`]), as if on a `bits`-bit exponent of two words: it reads exponent bits
    /// `bits - 2` down to `bits - 1 - iters`.
    async fn check_pass(
        &mut self,
        gpu: &Gpu,
        count: u32,
        bg: fn(&Gec) -> &wgpu::BindGroup,
        iters: u32,
        bits: u32,
    ) -> Result<(), String> {
        let gec = self.gec.as_ref().ok_or(NO_GEC)?;
        let pass = LadderPass {
            bg: bg(gec),
            fp: &self.fp,
            fp_yzw: [bits, 2, ROLE_CHECK],
        };
        let done = self
            .ladder_segments(gpu, count, (0, iters), &[pass], false, self.checked_pace)
            .await?;
        self.record_checked(&done);
        Ok(())
    }
}

/// Whether two kernel outputs (both in `[0, 2n)`) are equal mod `n`: equal, or `n` apart.
fn same_mod_n(a: &[u32], b: &[u32], n: &BigUint, scheme: LimbScheme) -> bool {
    if a == b {
        return true;
    }
    let (a, b) = (scheme.unpack(a), scheme.unpack(b));
    let d = if a > b { a - b } else { b - a };
    d == *n
}

/// The most candidates one dispatch can hold: `requested`, clamped to what the dispatch grid
/// (`by_groups`) and a buffer of `bytes` bytes (the smaller of the device's storage-binding and buffer
/// limits) allow for candidates of `limbs` limbs and `words` words. An error when not even one fits.
fn clamp_capacity(
    requested: u32,
    by_groups: u64,
    bytes: u64,
    limbs: u32,
    words: u32,
) -> Result<u32, String> {
    let by_limbs = bytes / (u64::from(limbs) * 4);
    let by_words = bytes / (u64::from(words) * 4);
    let cap = u64::from(requested)
        .min(by_groups)
        .min(by_limbs)
        .min(by_words);
    let cap = u32::try_from(cap).map_err(|_| "capacity overflow".to_string())?;
    if cap == 0 {
        return Err(
            "the device's storage binding or buffer limit is too small for one candidate".into(),
        );
    }
    Ok(cap)
}

/// Host threads for `items` pieces of work: `requested` (0 = every one of the `available` cores), at
/// most one a piece, at least one.
fn host_threads(requested: usize, available: usize, items: usize) -> usize {
    let wanted = if requested == 0 { available } else { requested };
    wanted.min(items).max(1)
}

/// Candidates per chunk when `total` of them go to a runner that takes `cap` a dispatch: as few chunks as
/// possible, evenly filled. A dispatch of a handful of candidates takes nearly as long as one that
/// fills the GPU, so a small last chunk would waste most of its time.
fn chunk_len(total: usize, cap: usize) -> usize {
    let chunks = total.div_ceil(cap).max(1);
    total.div_ceil(chunks).max(1)
}

/// `work` on contiguous ranges that cover `0..items`, on `threads` host threads; the results are in the
/// ranges' order. A browser page has no worker threads here: one range on the thread it has.
fn split_work<T: Send>(
    items: usize,
    threads: usize,
    work: impl Fn(std::ops::Range<usize>) -> T + Sync,
) -> Vec<T> {
    if threads <= 1 || cfg!(target_arch = "wasm32") {
        return vec![work(0..items)];
    }
    let per = items.div_ceil(threads).max(1);
    let work = &work;
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..items)
            .step_by(per)
            .map(|from| s.spawn(move || work(from..(from + per).min(items))))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    })
}

impl Host {
    /// Threads for `items` candidates, at least `per_thread` of them each.
    fn threads_for(self, items: usize, per_thread: usize) -> usize {
        let available = std::thread::available_parallelism().map_or(1, |t| t.get());
        host_threads(self.threads, available, items.div_ceil(per_thread))
    }

    /// Every candidate must be odd with exactly `bits` bits; `base` is the index of `ns[0]` in the
    /// caller's slice (for errors).
    fn validate(self, ns: &[BigUint], base: usize) -> Result<(), String> {
        let bits = self.bits;
        for (i, n) in ns.iter().enumerate() {
            if !n.bit(0) || n.bits() != u64::from(bits) {
                return Err(format!(
                    "candidate {} must be odd with exactly {bits} bits (has {} bits, odd = {})",
                    base + i,
                    n.bits(),
                    n.bit(0)
                ));
            }
        }
        Ok(())
    }

    /// [`Runner::prepare`] for the chunk that starts at index `base` of the caller's slice.
    fn prepare(self, ns: &[BigUint], base: usize) -> Result<Prepared<'_>, String> {
        self.validate(ns, base)?;
        let t = Instant::now();
        let r_pow = BigUint::one() << self.scheme.r_bits(self.limbs as u32);
        let parts = split_work(ns.len(), self.threads_for(ns.len(), 1), |range| {
            self.inputs(&ns[range], &r_pow)
        });
        let mut parts = parts.into_iter();
        let mut inputs = parts.next().unwrap_or_default();
        for part in parts {
            inputs.n.extend_from_slice(&part.n);
            inputs.x0.extend_from_slice(&part.x0);
            inputs.ninv.extend_from_slice(&part.ninv);
            inputs.e.extend_from_slice(&part.e);
            inputs.r.extend_from_slice(&part.r);
        }
        Ok(Prepared {
            ns,
            inputs,
            prep_secs: t.elapsed().as_secs_f64(),
        })
    }

    /// The Montgomery inputs of `ns`; `r_pow` is `R`.
    fn inputs(self, ns: &[BigUint], r_pow: &BigUint) -> Inputs {
        let limb_words = ns.len() * self.limbs;
        let mut out = Inputs {
            n: Vec::with_capacity(limb_words),
            x0: Vec::with_capacity(limb_words),
            ninv: Vec::with_capacity(ns.len()),
            e: Vec::with_capacity(ns.len() * self.words),
            r: Vec::with_capacity(limb_words),
        };
        for n in ns {
            let r = r_pow % n;
            let x0 = (&r << 1u32) % n;
            self.scheme.pack_into(n, self.limbs, &mut out.n);
            self.scheme.pack_into(&x0, self.limbs, &mut out.x0);
            self.scheme.pack_into(&r, self.limbs, &mut out.r);
            out.ninv.push(self.scheme.neg_inv(n));
            let start = out.e.len();
            out.e.extend((n - 1u32).iter_u32_digits());
            out.e.resize(start + self.words, 0);
        }
        out
    }

    /// The verdicts of a chunk from what the device computed for it, and the seconds that took. A
    /// candidate whose check values or tail recomputation disagree (checked runs only) is a
    /// [`Verdict::Retest`]; otherwise it passes when the ladder's state equals `R mod n`, mod n.
    fn finish(self, prepared: &Prepared<'_>, outputs: &Outputs) -> (Vec<Verdict>, f64) {
        let t = Instant::now();
        let (limbs, scheme) = (self.limbs, self.scheme);
        let (a, b) = outputs.ab.split_at(outputs.ab.len() / 2);
        let verdict = |i: usize| {
            let n = &prepared.ns[i];
            let at = i * limbs..(i + 1) * limbs;
            let differ = |a: &[u32], b: &[u32]| {
                !a.is_empty() && !same_mod_n(&a[at.clone()], &b[at.clone()], n, scheme)
            };
            if differ(a, b) || differ(&outputs.tail_copy, &outputs.x) {
                return Verdict::Retest;
            }
            let (x, r) = (&outputs.x[at.clone()], &prepared.inputs.r[at.clone()]);
            Verdict::from_prp(x == r || scheme.unpack(x) % n == scheme.unpack(r))
        };
        let count = prepared.ns.len();
        let threads = self.threads_for(count, VERDICTS_PER_THREAD);
        let parts = split_work(count, threads, |range| {
            range.map(verdict).collect::<Vec<_>>()
        });
        (parts.concat(), t.elapsed().as_secs_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_capacity_is_clamped_by_the_grid_and_by_the_smaller_of_the_binding_and_buffer_limits() {
        // 8 limbs and 7 words a candidate: 32 and 28 bytes.
        assert_eq!(clamp_capacity(16_384, 1 << 30, 1 << 30, 8, 7), Ok(16_384));
        assert_eq!(clamp_capacity(16_384, 100, 1 << 30, 8, 7), Ok(100));
        // A buffer of 3,200 bytes holds 100 candidates' limbs and 114 candidates' words.
        assert_eq!(clamp_capacity(16_384, 1 << 30, 3_200, 8, 7), Ok(100));
        // The word buffer can be the tighter one.
        assert_eq!(clamp_capacity(16_384, 1 << 30, 3_200, 8, 100), Ok(8));
        assert!(clamp_capacity(16_384, 1 << 30, 31, 8, 7).is_err());
        assert!(clamp_capacity(16_384, 0, 1 << 30, 8, 7).is_err());
    }

    #[test]
    fn host_preparation_uses_the_requested_threads_or_every_core() {
        assert_eq!(host_threads(0, 8, 100), 8);
        assert_eq!(host_threads(2, 8, 100), 2);
        assert_eq!(host_threads(64, 8, 100), 64);
        assert_eq!(host_threads(0, 8, 3), 3);
        assert_eq!(host_threads(4, 8, 1), 1);
        assert_eq!(host_threads(0, 8, 0), 1);
    }

    #[test]
    fn a_new_pace_starts_at_one_iteration_and_a_larger_dispatch_shortens_a_learned_one() {
        assert_eq!(Pace::NEW.start(1), 1);
        assert_eq!(Pace::NEW.start(4096), 1);
        let learned = Pace {
            seg: 900,
            groups: 1024,
        };
        assert_eq!(learned.start(1024), 900);
        assert_eq!(learned.start(3), 900, "a smaller dispatch is no slower");
        assert_eq!(learned.start(4096), 225);
        assert_eq!(learned.start(u32::MAX), 1, "never zero");
    }

    #[test]
    fn a_smaller_dispatch_only_ever_shortens_what_a_larger_one_learned() {
        let large = Pace {
            seg: 900,
            groups: 1024,
        };
        assert_eq!(large.learn(1800, 3), large);
        assert_eq!(
            large.learn(100, 3),
            Pace {
                seg: 100,
                groups: 3
            }
        );
        let slower = Pace {
            seg: 700,
            groups: 1024,
        };
        assert_eq!(large.learn(700, 1024), slower);
        let larger = Pace {
            seg: 300,
            groups: 4096,
        };
        assert_eq!(large.learn(300, 4096), larger);
    }

    #[test]
    fn the_segment_moves_to_the_target_at_most_doubling() {
        assert_eq!(next_segment(1, 1, 1e-6, 0.1), 2);
        assert_eq!(next_segment(100, 100, 0.08, 0.1), 125);
        assert_eq!(next_segment(100, 100, 0.4, 0.1), 25, "too slow: shorter");
        assert_eq!(next_segment(8, 8, 60.0, 0.1), 1);
        assert_eq!(next_segment(100, 100, 0.0, 0.1), 200, "a clock too coarse");
    }

    #[test]
    fn a_ranges_remainder_never_shortens_the_segment_unless_it_ran_past_the_target() {
        assert_eq!(next_segment(100, 2, 0.01, 0.1), 100, "mostly fixed cost");
        assert_eq!(next_segment(100, 90, 0.04, 0.1), 200, "it may lengthen it");
        assert_eq!(next_segment(100, 50, 0.2, 0.1), 25);
    }

    #[test]
    fn a_runner_is_sized_for_its_candidates_and_never_above_the_limit() {
        assert_eq!(capacity_for(0, 32_768), 1024);
        assert_eq!(capacity_for(64, 32_768), 1024);
        assert_eq!(capacity_for(1025, 32_768), 2048);
        assert_eq!(capacity_for(20_000, 32_768), 32_768);
        assert_eq!(capacity_for(32_769, 32_768), 32_768);
        assert_eq!(capacity_for(usize::MAX, 32_768), 32_768);
        assert_eq!(capacity_for(20_000, 30_000), 30_000);
        assert_eq!(capacity_for(10, 5), 5);
    }

    #[test]
    fn chunks_are_as_few_as_possible_and_evenly_filled() {
        assert_eq!(chunk_len(0, 16), 1, "no candidates: any positive length");
        assert_eq!(chunk_len(5, 16), 5);
        assert_eq!(chunk_len(16, 16), 16);
        assert_eq!(chunk_len(17, 16), 9);
        assert_eq!(chunk_len(131_075, 65_536), 43_692);
        for total in 1..200usize {
            for cap in 1..20usize {
                let per = chunk_len(total, cap);
                assert!((1..=cap).contains(&per), "{total} over {cap}");
                assert_eq!(
                    total.div_ceil(per),
                    total.div_ceil(cap),
                    "{total} over {cap}"
                );
            }
        }
    }

    #[test]
    fn split_work_covers_every_item_once_in_order() {
        for (items, threads) in [(0, 4), (1, 4), (10, 1), (10, 3), (10, 10)] {
            let got = split_work(items, threads, |r| r.collect::<Vec<_>>()).concat();
            assert_eq!(got, (0..items).collect::<Vec<_>>(), "{items} on {threads}");
        }
    }

    #[test]
    fn preparation_is_the_same_on_any_number_of_threads() {
        let ns: Vec<BigUint> = (0..23u32).map(|i| BigUint::from(0x8001 + 2 * i)).collect();
        for scheme in LimbScheme::ALL.iter().copied() {
            let host = |threads| Host {
                scheme,
                limbs: 4,
                words: 1,
                bits: 16,
                threads,
            };
            let one = host(1).prepare(&ns, 0).unwrap().inputs;
            let many = host(5).prepare(&ns, 0).unwrap().inputs;
            assert_eq!(
                (one.n, one.x0, one.ninv, one.e, one.r),
                (many.n, many.x0, many.ninv, many.e, many.r)
            );
        }
        let bad = [BigUint::from(0x8001u32), BigUint::from(10u32)];
        let host = Host {
            scheme: LimbScheme::Limb13,
            limbs: 4,
            words: 1,
            bits: 16,
            threads: 1,
        };
        let err = host.prepare(&bad, 40).err().unwrap();
        assert!(err.contains("candidate 41 "), "{err}");
    }
}
