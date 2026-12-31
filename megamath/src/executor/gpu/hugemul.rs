//! The multiply of two integers of any size on the GPU: three number-theoretic transforms over 31-bit
//! primes, reconstructed by the Chinese remainder theorem and carried in parallel.
//!
//! The arithmetic is the CPU's [`crate::arith::hugeint::ntt`] step for step; the kernels are
//! [`crate::kernel::multiply`]. One dispatch loads the operands as residues modulo each prime. The
//! forward transforms (decimation in frequency) run their large-stride stages in passes of up to 7
//! stages over tiles of strided rows in workgroup memory, all six transforms (two operands, three
//! primes) in each dispatch, down to blocks of `2^TAIL_LOG2B` points. One dispatch then does the
//! rest per block and prime, also in workgroup memory: the last forward stages of both operands, the
//! pointwise product (in bit-reversed order) and the first inverse stages. The inverse transforms
//! (decimation in time) finish in the same passes reversed, on the three primes. The three residue
//! vectors are then combined position by position, and a hierarchical scan resolves the carries:
//! `2 ceil((log2 n - 11) / 7) + 6` dispatches a product (6 up to `n = 2^11`, 8 up to `2^18`, 10 up
//! to `2^25`, 12 at `2^26`), and one wait, for the result. The twiddles are computed on the host once
//! per plan, in two small tables per root (see [`crate::kernel::multiply::twiddle_tables`]).
//!
//! **Limits.** One transform's result of `la + lb` limbs must fit one storage binding, and the primes
//! have at most 2^26 points ([`ntt::MAX_LEN`]): a device opened by [`Gpu`] has its adapter's own
//! limits, so where they allow a 256 MiB binding two operands of 2^25 limbs each (3.2e8 digits) are one
//! transform, and 2^24 limbs each at 128 MiB ([`HugeMul::max_product_limbs`]). A longer product is
//! split: both operands are cut into pieces whose products fit, the pieces' products run one after the
//! other on the device, and the host adds them at their places.
//!
//! **Memory.** Device memory is about `8 n` words for a transform of `n` points (about 2.1 GB at `n =
//! 2^26`). wgpu does not say how much a device has, so it is not checked up front: when the device
//! refuses the buffers, the multiply is split into transforms of half the points, and again, down to
//! 2^16 points, below which the refusal is an `Err`. [`HugeMul::with_max_piece_limbs`] sets a smaller
//! piece from the start, as a memory budget. Only a refused buffer is retried: a device that runs out
//! of memory later, while it uploads or runs, is lost and the multiply an `Err`.
//!
//! The stages use `SHADER_INT64` where the device has it and pairs of 32-bit words where it does not
//! ([`Int64Mode`]), so the multiply also runs under WebGPU in a browser; both forms give the same
//! product. [`HugeMul::new_async`] picks the faster form, [`HugeMul::new_in_async`] a given one.

use super::compute::Program;
use super::{Gpu, guarded};
use crate::arith::hugeint::check::product_residues_agree;
use crate::arith::hugeint::ntt::{self, Garner, PRIMES};
use crate::arith::hugeint::{HugeInt, Thresholds, add_at};
use crate::kernel::Int64Mode;
use crate::kernel::multiply::{
    CARRY_CHUNK, PARAM_WORDS, Stage, TAIL_LOG2B, TILE_WORDS, WORKGROUP, head_passes, requires,
    twiddle_tables,
};
use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::{Mutex, PoisonError};

/// Parameter blocks are laid out in one uniform buffer at this stride at least (the device's
/// `min_uniform_buffer_offset_alignment` when larger).
const SLOT_BYTES: u64 = 256;

/// The fewest points a multiply retries with after the device refused the buffers of a longer
/// transform (2 MiB of device memory).
const MIN_RETRY_POINTS: usize = 1 << 16;

/// Why a product failed on the device.
enum Failure {
    /// The device refused the buffers, whose sizes are within its limits: it is out of memory.
    Memory(String),
    /// Anything else.
    Other(String),
}

impl Failure {
    /// The same failure with `f` applied to its message.
    fn map(self, f: impl FnOnce(String) -> String) -> Failure {
        match self {
            Failure::Memory(e) => Failure::Memory(f(e)),
            Failure::Other(e) => Failure::Other(f(e)),
        }
    }
}

impl From<String> for Failure {
    fn from(e: String) -> Failure {
        Failure::Other(e)
    }
}

impl From<Failure> for String {
    fn from(e: Failure) -> String {
        match e {
            Failure::Memory(e) | Failure::Other(e) => e,
        }
    }
}

/// The transform length for a product of `width` limbs: a power of two of at least `width - 1` points.
fn points(width: usize) -> usize {
    (width - 1).next_power_of_two().max(2)
}

/// Piece lengths `(pa, pb)` with `pa + pb <= max` that cut operands of `la` and `lb` limbs (at least one
/// each) into the fewest products; `(la, lb)` when one product does. `max` is at least 2. Tries every
/// number of pieces of `a` that can still win, given that `b` takes at least `lb / (max - 1)`.
fn piece_lens(la: usize, lb: usize, max: usize) -> (usize, usize) {
    if la + lb <= max {
        return (la, lb);
    }
    let least_b = lb.div_ceil(max - 1) as u64;
    let mut best = (u64::MAX, 1, 1);
    for ka in la.div_ceil(max - 1)..=la {
        if ka as u64 * least_b >= best.0 {
            break;
        }
        let pa = la.div_ceil(ka);
        let pb = lb.div_ceil(lb.div_ceil(max - pa));
        let products = la.div_ceil(pa) as u64 * lb.div_ceil(pb) as u64;
        if products < best.0 {
            best = (products, pa, pb);
        }
    }
    (best.1, best.2)
}

/// `x` in pieces of exactly `len` limbs, least significant first, the last one zero-extended.
fn pieces(x: &[u32], len: usize) -> Vec<Cow<'_, [u32]>> {
    x.chunks(len)
        .map(|piece| {
            if piece.len() == len {
                return Cow::Borrowed(piece);
            }
            let mut padded = vec![0; len];
            padded[..piece.len()].copy_from_slice(piece);
            Cow::Owned(padded)
        })
        .collect()
}

/// The compiled stages of the huge multiply on one device.
///
/// It keeps the buffers and bind groups of the last product size it ran, so a chain of products of
/// one size (a squaring loop) builds them once. They hold the device memory of that product (about
/// `8 n` words for a transform of `n` points) until a product of another size replaces them or the
/// `HugeMul` is dropped.
pub struct HugeMul {
    stages: Vec<(Stage, Program)>,
    /// The plan of the last product size, taken out by a multiply while it runs.
    cached: Mutex<Option<Plan>>,
    /// How the stages do their 64-bit arithmetic.
    mode: Int64Mode,
    /// Check every GPU product by residues ([`HugeMul::with_check`]).
    check: bool,
    /// The longest product of one transform the caller allows ([`HugeMul::with_max_piece_limbs`]).
    max_piece: usize,
    /// Test only: flip one bit of the next GPU product before it is checked and returned.
    #[cfg(feature = "fault-injection")]
    corrupt_next: std::sync::atomic::AtomicBool,
    /// Test only: how many of the next buffer allocations to refuse.
    #[cfg(feature = "fault-injection")]
    refuse_next: Mutex<usize>,
}

/// A recorded dispatch: the stage, the bindings after the parameters, the parameter slot and the
/// grid.
struct Step<'a> {
    stage: Stage,
    buffers: Vec<&'a wgpu::Buffer>,
    slot: (u64, u64),
    grid: (u32, u32),
}

/// Parameter blocks packed at the device's uniform alignment.
struct Slots {
    stride_words: usize,
    words: Vec<u32>,
}

impl Slots {
    fn new(alignment: u64) -> Slots {
        Slots {
            stride_words: (alignment.max(SLOT_BYTES) / 4) as usize,
            words: Vec::new(),
        }
    }

    /// Adds a block and returns its `(byte offset, byte size)`.
    fn push(&mut self, block: &[u32]) -> (u64, u64) {
        assert!(block.len() <= self.stride_words);
        let offset = (self.words.len() * 4) as u64;
        self.words.extend_from_slice(block);
        self.words.resize(
            self.words.len().div_ceil(self.stride_words).max(1) * self.stride_words,
            0,
        );
        (offset, (block.len() * 4) as u64)
    }
}

/// The workgroup grid for `threads` invocations: at most 65,535 workgroups along `x`.
fn grid(threads: u64) -> (u32, u32) {
    let groups = threads.div_ceil(u64::from(WORKGROUP)).max(1);
    let x = groups.min(65_535);
    (x as u32, groups.div_ceil(x) as u32)
}

impl HugeMul {
    /// Compiles the stages in the faster form the device runs ([`Int64Mode::for_caps`]: native 64-bit
    /// integers with `SHADER_INT64`, emulated ones otherwise, as in every browser).
    pub async fn new_async(gpu: &Gpu) -> Result<HugeMul, String> {
        Self::new_in_async(gpu, Int64Mode::for_caps(gpu.caps())).await
    }

    /// Compiles the stages in `mode`. An error when the device cannot run it ([`Int64Mode::Native`]
    /// without `SHADER_INT64`).
    pub async fn new_in_async(gpu: &Gpu, mode: Int64Mode) -> Result<HugeMul, String> {
        let missing = gpu.caps().missing(requires(mode));
        if !missing.is_empty() {
            return Err(format!(
                "the huge multiply in {} needs {}, which the adapter lacks",
                mode.name(),
                missing.join(" and ")
            ));
        }
        let mut stages = Vec::new();
        for stage in Stage::ALL {
            let program = Program::compile_with_async(
                gpu,
                stage.name(),
                stage.source(mode),
                !stage.writes_workgroup_memory_first(),
            )
            .await?;
            stages.push((stage, program));
        }
        Ok(HugeMul {
            stages,
            cached: Mutex::new(None),
            mode,
            check: false,
            max_piece: ntt::MAX_LEN,
            #[cfg(feature = "fault-injection")]
            corrupt_next: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "fault-injection")]
            refuse_next: Mutex::new(0),
        })
    }

    /// Turns the residue check on or off (off by default). With it on, every product the GPU
    /// computes is checked on the host before it is returned:
    /// [`crate::arith::hugeint::check::product_residues_agree`] compares it with the operands modulo
    /// `2^64 - 1` and `2^61 - 1`, one linear pass over the limbs (against the `n log n` multiply and
    /// the read-back it already pays). A product that fails is an `Err` naming the check, never a
    /// wrong value; a wrong product passes only if its error is a multiple of both moduli. A split
    /// product is checked piece by piece, before the host adds the pieces. Products
    /// [`HugeMul::mul_auto_async`] leaves on the CPU are not checked.
    pub fn with_check(mut self, on: bool) -> HugeMul {
        self.check = on;
        self
    }

    /// Splits products of more than `limbs` limbs (`la + lb`), rounded down to a power of two and at
    /// least 2, even where the device takes longer ones ([`HugeMul::max_product_limbs`]): a budget for
    /// device memory, of which a product of `limbs` limbs takes about `32 limbs` bytes. Small pieces are
    /// slow, as every piece costs the host a round trip.
    pub fn with_max_piece_limbs(mut self, limbs: usize) -> HugeMul {
        self.max_piece = 1 << limbs.max(2).ilog2();
        self
    }

    /// The most limbs (`la + lb`) a product takes without being split: the smaller of the device's limit
    /// ([`HugeMul::max_product_limbs`]) and [`HugeMul::with_max_piece_limbs`].
    pub fn max_piece_limbs(&self, gpu: &Gpu) -> usize {
        self.max_piece.min(Self::max_product_limbs(gpu))
    }

    /// How the stages do their 64-bit arithmetic.
    pub fn int64_mode(&self) -> Int64Mode {
        self.mode
    }

    /// Whether the residue check is on ([`HugeMul::with_check`]).
    pub fn checks(&self) -> bool {
        self.check
    }

    /// Test only: flip one bit of the next product the GPU computes, after it is read back and before
    /// the residue check, as a faulty device would.
    #[cfg(feature = "fault-injection")]
    pub fn corrupt_next_product(&self) {
        self.corrupt_next
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Test only: refuse the next `count` allocations of a product's buffers, as a device without the
    /// memory for them would. Drops the buffers kept from the last product, so the next one allocates.
    #[cfg(feature = "fault-injection")]
    pub fn refuse_next_allocations(&self, count: usize) {
        *self.cached.lock().unwrap_or_else(PoisonError::into_inner) = None;
        *self
            .refuse_next
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = count;
    }

    /// The most limbs a product (`la + lb`) of one transform can have on this device: the largest power
    /// of two whose buffer fits one storage binding and one buffer, at most `ntt::MAX_LEN`. The
    /// transform needs `la + lb - 1` points and the result `la + lb` words, and both must fit one
    /// binding. A longer product is split.
    pub fn max_product_limbs(gpu: &Gpu) -> usize {
        let limits = gpu.device.limits();
        let bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let words = (bytes / 4).min(ntt::MAX_LEN as u64);
        1usize << words.max(1).ilog2()
    }

    fn program(&self, stage: Stage) -> &Program {
        &self
            .stages
            .iter()
            .find(|(s, _)| *s == stage)
            .expect("every stage is compiled")
            .1
    }

    /// The product of two integers, each given as anything that converts to a [`HugeInt`]: a `u32`
    /// or `u64`, a limb slice or vector, a `BigUint` or a `BigInt` (by value or reference).
    ///
    /// ```ignore
    /// let product = huge_mul.mul_async(&gpu, &a_bigint, 12345u32).await?;
    /// ```
    pub async fn mul_async(
        &self,
        gpu: &Gpu,
        a: impl Into<HugeInt>,
        b: impl Into<HugeInt>,
    ) -> Result<HugeInt, String> {
        let (a, b) = (a.into(), b.into());
        let product = self
            .mul_limbs_async(gpu, a.magnitude(), b.magnitude())
            .await?;
        Ok(HugeInt::from_product(
            a.is_negative() != b.is_negative(),
            product,
        ))
    }

    /// [`HugeMul::mul_async`] on the GPU when the shorter operand has at least `thresholds.gpu` limbs,
    /// otherwise [`HugeInt::mul_with`] on the CPU.
    ///
    /// The product's length does not matter: one too long for a transform on the device is split there.
    /// A device failure is an `Err`, so a caller can reopen the device or choose to fall back itself.
    pub async fn mul_auto_async(
        &self,
        gpu: &Gpu,
        a: impl Into<HugeInt>,
        b: impl Into<HugeInt>,
        thresholds: &Thresholds,
    ) -> Result<HugeInt, String> {
        let (a, b) = (a.into(), b.into());
        let shorter = a.magnitude().len().min(b.magnitude().len());
        if shorter < thresholds.gpu {
            return Ok(a.mul_with(&b, thresholds));
        }
        self.mul_async(gpu, a, b).await
    }

    /// The product of `a` and `b` as `a.len() + b.len()` limbs (leading zero limbs kept), like
    /// [`crate::arith::hugeint::mul_limbs`] on the CPU.
    ///
    /// A product of more than [`HugeMul::max_piece_limbs`] limbs is split into pieces that fit, whose
    /// products the host adds. When the device refuses the memory for a transform, the product is
    /// split for one of half the points, and again if need be.
    pub async fn mul_limbs_async(
        &self,
        gpu: &Gpu,
        a: &[u32],
        b: &[u32],
    ) -> Result<Vec<u32>, String> {
        let width = a.len() + b.len();
        if a.is_empty() || b.is_empty() {
            return Ok(vec![0; width]);
        }
        gpu.check_health()?;
        let mut max = self.max_piece_limbs(gpu);
        if max < 2 {
            return Err(
                "the device's storage binding or buffer limit is too small for any product".into(),
            );
        }
        loop {
            let lens = piece_lens(a.len(), b.len(), max);
            let smaller = points(lens.0 + lens.1) / 2;
            match self.mul_pieces(gpu, a, b, lens).await {
                Err(Failure::Memory(_))
                    if smaller >= MIN_RETRY_POINTS && gpu.check_health().is_ok() =>
                {
                    max = smaller;
                }
                done => return Ok(done?),
            }
        }
    }

    /// The product of `a` and `b` from the products of pieces of `lens` limbs, which all share one plan.
    async fn mul_pieces(
        &self,
        gpu: &Gpu,
        a: &[u32],
        b: &[u32],
        lens: (usize, usize),
    ) -> Result<Vec<u32>, Failure> {
        if lens == (a.len(), b.len()) {
            return self.mul_piece(gpu, a, b).await;
        }
        let mut out = vec![0; a.len() + b.len()];
        let b_pieces = pieces(b, lens.1);
        for (i, x) in pieces(a, lens.0).iter().enumerate() {
            for (j, y) in b_pieces.iter().enumerate() {
                let product = self.mul_piece(gpu, x, y).await?;
                if !add_at(&mut out, i * lens.0 + j * lens.1, &product) {
                    return Err(Failure::Other(format!(
                        "the GPU products of {} by {} limbs in pieces of {} by {} sum to more than \
                         the operands allow: the device computed one wrongly",
                        a.len(),
                        b.len(),
                        lens.0,
                        lens.1
                    )));
                }
            }
        }
        Ok(out)
    }

    /// One product on the device, which must fit it, checked if the check is on.
    async fn mul_piece(&self, gpu: &Gpu, a: &[u32], b: &[u32]) -> Result<Vec<u32>, Failure> {
        #[allow(unused_mut)]
        let mut product = self
            .run(gpu, a, b, points(a.len() + b.len()))
            .await
            .map_err(|e| e.map(|e| gpu.explain(e)))?;
        #[cfg(feature = "fault-injection")]
        if self
            .corrupt_next
            .swap(false, std::sync::atomic::Ordering::SeqCst)
        {
            let k = product.len() / 2;
            product[k] ^= 1 << 7;
        }
        if self.check && !product_residues_agree(a, b, &product) {
            return Err(Failure::Other(format!(
                "the GPU product of {} by {} limbs failed its residue check (modulo 2^64 - 1 and \
                 2^61 - 1): the device computed it wrongly",
                a.len(),
                b.len()
            )));
        }
        Ok(product)
    }

    async fn run(&self, gpu: &Gpu, a: &[u32], b: &[u32], n: usize) -> Result<Vec<u32>, Failure> {
        let lens = (a.len(), b.len());
        // A plan of another size is dropped before the new one is built, so the device never holds
        // both. A call that finds the slot empty (another call is using the plan) builds its own.
        let cached = self
            .cached
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let plan = match cached {
            Some(plan) if plan.lens == lens => plan,
            stale => {
                drop(stale);
                self.plan(gpu, lens, n).await?
            }
        };
        let queue = &gpu.queue;
        queue.write_buffer(&plan.buffers.input_a, 0, bytemuck::cast_slice(a));
        queue.write_buffer(&plan.buffers.input_b, 0, bytemuck::cast_slice(b));
        for submission in &plan.submissions {
            self.submit(gpu, &submission.dispatches)
                .map_err(|e| match submission.context {
                    Some(what) => format!("{what}: {e}"),
                    None => e,
                })?;
        }
        let n_pos = a.len() + b.len();
        let bytes = words(n_pos);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&plan.buffers.b[0], 0, &plan.buffers.staging, 0, bytes);
        queue.submit([enc.finish()]);
        let mut out = gpu.read_back_async(&plan.buffers.staging, bytes).await?;
        out.truncate(n_pos);
        // Only a multiply that finished puts its plan back: after an error it is dropped.
        *self.cached.lock().unwrap_or_else(PoisonError::into_inner) = Some(plan);
        Ok(out)
    }

    /// The buffers, parameter blocks and bind groups of a product of `lens` limbs on a transform of
    /// `n` points.
    async fn plan(&self, gpu: &Gpu, lens: (usize, usize), n: usize) -> Result<Plan, Failure> {
        #[cfg(feature = "fault-injection")]
        {
            let mut refuse = self
                .refuse_next
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if *refuse > 0 {
                *refuse -= 1;
                return Err(Failure::Memory(format!(
                    "huge multiply buffers for {n} points refused (injected by a test hook)"
                )));
            }
        }
        let (device, queue) = (&gpu.device, &gpu.queue);
        let log2n = n.trailing_zeros();
        let n_pos = lens.0 + lens.1;
        // The parameter blocks below cast lengths to `u32`: `mul_limbs_async` bounds them by
        // `max_piece_limbs`, at most `ntt::MAX_LEN`.
        debug_assert!(n_pos <= ntt::MAX_LEN && n <= ntt::MAX_LEN);
        let chunks = n_pos.div_ceil(CARRY_CHUNK as usize);
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment);
        let garner = Garner::new();
        let (tables, log2t) = twiddle_tables(log2n);

        // The parameter blocks of every dispatch, in the order the steps are recorded.
        let mut slots = Slots::new(alignment);
        let mut block = |count: usize, log2h: u32, m: u32| {
            let mut b = [0u32; PARAM_WORDS];
            b[..7].copy_from_slice(&[
                count as u32,
                log2n,
                log2h,
                m,
                lens.0 as u32,
                lens.1 as u32,
                log2t,
            ]);
            for (q, prime) in PRIMES.iter().enumerate() {
                b[8 + q] = prime.p;
                b[12 + q] = prime.ninv;
            }
            slots.push(&b)
        };
        let log2b = TAIL_LOG2B.min(log2n);
        let blocks = n >> log2b;
        let load_slot = block(n, 0, 0);
        let tiles = n / TILE_WORDS as usize;
        let passes = head_passes(log2n);
        let dif_slots: Vec<_> = passes.iter().map(|&(lo, m)| block(tiles, lo, m)).collect();
        let tail_slot = block(blocks, log2b, 0);
        let dit_slots: Vec<_> = passes
            .iter()
            .rev()
            .map(|&(lo, m)| block(tiles, lo, m))
            .collect();
        let crt_slot = slots.push(&[
            n_pos as u32,
            n as u32,
            PRIMES[0].p,
            PRIMES[1].p,
            PRIMES[2].p,
            PRIMES[0].ninv,
            PRIMES[1].ninv,
            PRIMES[2].ninv,
            PRIMES[0].scale(log2n),
            PRIMES[1].scale(log2n),
            PRIMES[2].scale(log2n),
            garner.c1m,
            garner.p0m2,
            garner.c2m,
            garner.p01 as u32,
            (garner.p01 >> 32) as u32,
        ]);
        let carry_block = [chunks as u32, n_pos as u32, CARRY_CHUNK, 0];
        let carry_slots = [
            slots.push(&carry_block),
            slots.push(&carry_block),
            slots.push(&carry_block),
        ];

        let storage = wgpu::BufferUsages::STORAGE;
        let buffers = guarded(device, "huge multiply buffers", || {
            let make = |label: &str, w: usize, usage: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: words(w),
                    usage,
                    mapped_at_creation: false,
                })
            };
            let params = make(
                "params",
                slots.words.len(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let twiddles = make(
                "twiddles",
                tables.len(),
                storage | wgpu::BufferUsages::COPY_DST,
            );
            Buffers {
                params,
                input_a: make("a", lens.0, storage | wgpu::BufferUsages::COPY_DST),
                input_b: make("b", lens.1, storage | wgpu::BufferUsages::COPY_DST),
                a: [
                    make("a mod p0", n, storage),
                    make("a mod p1", n, storage),
                    make("a mod p2", n, storage),
                ],
                b: [
                    make(
                        "b mod p0, then the result",
                        n.max(n_pos),
                        storage | wgpu::BufferUsages::COPY_SRC,
                    ),
                    make("b mod p1", n, storage),
                    make("b mod p2", n, storage),
                ],
                twiddles,
                carries: make("carry bits", n_pos.div_ceil(32), storage),
                summaries: make("carry summaries", chunks, storage),
                staging: make(
                    "result staging",
                    n_pos,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                ),
            }
        })
        .await
        .map_err(Failure::Memory)?;
        guarded(device, "huge multiply tables", || {
            queue.write_buffer(&buffers.params, 0, bytemuck::cast_slice(&slots.words));
            queue.write_buffer(&buffers.twiddles, 0, bytemuck::cast_slice(&tables));
        })
        .await?;

        // The steps of every submission, in order: the forward transforms down to the tail, the tail
        // (the last forward stages, the pointwise product and the first inverse ones) with the rest
        // of the inverse transforms, and the reconstruction. Splitting keeps every submission short
        // (no watchdog trips on a slow device) and names the part in an error raised when it is
        // submitted. A fault while the GPU runs a part (a lost device) shows up later, at a later
        // part's health check (under that part's name) or at the wait before the readback.
        let [a0, a1, a2] = &buffers.a;
        let [b0, b1, b2] = &buffers.b;
        let tw = &buffers.twiddles;
        let mut forward = vec![Step {
            stage: Stage::Load,
            buffers: vec![&buffers.input_a, &buffers.input_b, a0, a1, a2, b0, b1, b2],
            slot: load_slot,
            grid: grid(n as u64),
        }];
        let tile_grid = |transforms: u64| grid(transforms * tiles as u64 * u64::from(WORKGROUP));
        forward.extend(dif_slots.iter().map(|&slot| Step {
            stage: Stage::Dif,
            buffers: vec![a0, a1, a2, b0, b1, b2, tw],
            slot,
            grid: tile_grid(6),
        }));
        let mut inverse = vec![Step {
            stage: Stage::Tail,
            buffers: vec![a0, a1, a2, b0, b1, b2, tw],
            slot: tail_slot,
            grid: grid(3 * blocks as u64 * u64::from(WORKGROUP)),
        }];
        inverse.extend(dit_slots.iter().map(|&slot| Step {
            stage: Stage::Dit,
            buffers: vec![a0, a1, a2, tw],
            slot,
            grid: tile_grid(3),
        }));
        let chunk_grid = grid(chunks as u64);
        let reconstruct = vec![
            Step {
                stage: Stage::Crt,
                buffers: vec![a0, a1, a2, b0, &buffers.carries],
                slot: crt_slot,
                grid: grid(n_pos as u64),
            },
            Step {
                stage: Stage::CarryChunks,
                buffers: vec![b0, &buffers.carries, &buffers.summaries],
                slot: carry_slots[0],
                grid: chunk_grid,
            },
            Step {
                stage: Stage::CarryScan,
                buffers: vec![&buffers.summaries],
                slot: carry_slots[1],
                grid: (1, 1),
            },
            Step {
                stage: Stage::CarryApply,
                buffers: vec![b0, &buffers.carries, &buffers.summaries],
                slot: carry_slots[2],
                grid: chunk_grid,
            },
        ];
        let recorded: Vec<(Vec<Step<'_>>, Option<&'static str>)> = vec![
            (forward, Some("forward transforms")),
            (inverse, Some("inverse transforms")),
            (reconstruct, Some("reconstruction")),
        ];

        let submissions = guarded(device, "huge multiply bind groups", || {
            recorded
                .iter()
                .map(|(steps, context)| Submission {
                    dispatches: steps
                        .iter()
                        .map(|step| {
                            (
                                step.stage,
                                self.bind_group(gpu, &buffers.params, step),
                                step.grid,
                            )
                        })
                        .collect(),
                    context: *context,
                })
                .collect::<Vec<_>>()
        })
        .await?;
        drop(recorded);
        Ok(Plan {
            lens,
            buffers,
            submissions,
            params: slots.words,
            stride_words: slots.stride_words,
        })
    }

    /// Timing only, for `examples/hugemul_probe.rs`: records the dispatches of `reps` products of
    /// `lens` limbs back to back, with no wait between them (a multiply waits for its result), and
    /// waits once at the end. Nothing is uploaded or read back, so the result is meaningless. With
    /// `idle`, the first word of every parameter block (the count every stage bounds its work by) is
    /// zero for the run, so every workgroup returns at once: the same dispatches, grids and bind
    /// groups doing no work. Returns the dispatches of one product.
    #[doc(hidden)]
    pub async fn replay_async(
        &self,
        gpu: &Gpu,
        lens: (usize, usize),
        reps: usize,
        idle: bool,
    ) -> Result<usize, String> {
        let width = lens.0 + lens.1;
        if lens.0 == 0 || lens.1 == 0 || width > Self::max_product_limbs(gpu) {
            return Err(format!("no replay of {} by {} limbs", lens.0, lens.1));
        }
        let cached = self
            .cached
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let plan = match cached {
            Some(plan) if plan.lens == lens => plan,
            stale => {
                drop(stale);
                self.plan(gpu, lens, points(width)).await?
            }
        };
        if idle {
            let mut words = plan.params.clone();
            for block in words.chunks_mut(plan.stride_words) {
                block[0] = 0;
            }
            gpu.queue
                .write_buffer(&plan.buffers.params, 0, bytemuck::cast_slice(&words));
        }
        // Wait whenever about REPLAY_QUEUE dispatches are in flight: thousands of queued submissions
        // ran an AMD Vulkan driver (RX 6700 XT, Windows) out of memory. At most one wait per that many
        // dispatches, so a few microseconds a product at the smallest sizes.
        const REPLAY_QUEUE: usize = 4096;
        let per: usize = plan.submissions.iter().map(|s| s.dispatches.len()).sum();
        let mut queued = 0;
        for _ in 0..reps {
            if queued > 0 && queued + per > REPLAY_QUEUE {
                gpu.wait_async().await?;
                queued = 0;
            }
            for submission in &plan.submissions {
                self.submit(gpu, &submission.dispatches)?;
            }
            queued += per;
        }
        if idle {
            gpu.queue
                .write_buffer(&plan.buffers.params, 0, bytemuck::cast_slice(&plan.params));
        }
        gpu.wait_async().await?;
        *self.cached.lock().unwrap_or_else(PoisonError::into_inner) = Some(plan);
        Ok(per)
    }

    /// The bind group of one step: its parameter slot, then its buffers in binding order.
    fn bind_group(&self, gpu: &Gpu, params: &wgpu::Buffer, step: &Step<'_>) -> wgpu::BindGroup {
        let layout = self.program(step.stage).pipeline().get_bind_group_layout(0);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: params,
                offset: step.slot.0,
                size: NonZeroU64::new(step.slot.1),
            }),
        }];
        for (i, buffer) in step.buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: buffer.as_entire_binding(),
            });
        }
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(step.stage.name()),
            layout: &layout,
            entries: &entries,
        })
    }

    /// Records `dispatches` in one compute pass and submits them.
    fn submit(&self, gpu: &Gpu, dispatches: &[Dispatch]) -> Result<(), String> {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (stage, group, grid) in dispatches {
                pass.set_pipeline(self.program(*stage).pipeline());
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(grid.0, grid.1, 1);
            }
        }
        gpu.queue.submit([enc.finish()]);
        gpu.check_health()
    }
}

/// The size in bytes of `w` words (at least one word: a buffer is never empty).
fn words(w: usize) -> u64 {
    (w.max(1) * 4) as u64
}

/// One dispatch of a submission: the stage, its bind group and its grid.
type Dispatch = (Stage, wgpu::BindGroup, (u32, u32));

/// The work of one product size, built once and reused while the size repeats.
///
/// The bind groups are what matters: a multiply records 6 to 10 dispatches (`9 log2 n + 19` before
/// the primes shared their dispatches), each with its own bind group. Creating and freeing that
/// many per product made the NVIDIA Vulkan driver spin at process exit, for longer than linearly in
/// the number of products (16 s after 10,000 products of 679 limbs on an RTX 4070); reused, they
/// cost nothing there.
struct Plan {
    /// The operand lengths the plan was built for.
    lens: (usize, usize),
    buffers: Buffers,
    /// The submissions of one product, in order.
    submissions: Vec<Submission>,
    /// The parameter words as uploaded, every block at a multiple of `stride_words`.
    params: Vec<u32>,
    stride_words: usize,
}

/// One queue submission of a multiply.
struct Submission {
    dispatches: Vec<Dispatch>,
    /// What the submission does, for its error message.
    context: Option<&'static str>,
}

/// Every device buffer of one multiply.
struct Buffers {
    params: wgpu::Buffer,
    input_a: wgpu::Buffer,
    input_b: wgpu::Buffer,
    /// The first operand modulo each prime, transformed, multiplied and transformed back.
    a: [wgpu::Buffer; 3],
    /// The second operand modulo each prime and its transform; the first, after the
    /// reconstruction, holds the result.
    b: [wgpu::Buffer; 3],
    /// [`twiddle_tables`], written once per plan.
    twiddles: wgpu::Buffer,
    carries: wgpu::Buffer,
    summaries: wgpu::Buffer,
    staging: wgpu::Buffer,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pieces_fit_cover_both_operands_and_are_the_fewest() {
        for max in [2usize, 4, 8, 16, 64] {
            for la in 1..=40usize {
                for lb in 1..=40usize {
                    let (pa, pb) = piece_lens(la, lb, max);
                    assert!(pa >= 1 && pb >= 1 && pa + pb <= max, "{la}x{lb} in {max}");
                    assert!(pa <= la && pb <= lb, "{la}x{lb} in {max}: {pa}x{pb}");
                    let fewest = (1..max)
                        .map(|p| la.div_ceil(p) * lb.div_ceil(max - p))
                        .min()
                        .unwrap();
                    assert_eq!(
                        la.div_ceil(pa) * lb.div_ceil(pb),
                        fewest,
                        "{la}x{lb} in {max}: {pa}x{pb}"
                    );
                    assert!(points(pa + pb) <= max);
                }
            }
        }
    }

    #[test]
    fn a_product_that_fits_is_one_piece_and_halving_its_transform_always_splits_it() {
        for (la, lb) in [(1usize, 1usize), (3, 5), (1000, 25), (32_768, 32_769)] {
            assert_eq!(piece_lens(la, lb, 1 << 20), (la, lb));
            let n = points(la + lb);
            if n > 2 {
                assert_ne!(piece_lens(la, lb, n / 2), (la, lb), "{la}x{lb}");
            }
        }
        assert_eq!(piece_lens(1 << 26, 1 << 26, 1 << 26), (1 << 25, 1 << 25));
        assert_eq!(
            piece_lens(10, 1 << 27, 1 << 26),
            (10, (1usize << 27).div_ceil(3))
        );
    }

    #[test]
    fn the_last_piece_is_zero_extended() {
        let got: Vec<Vec<u32>> = pieces(&[1, 2, 3, 4, 5], 2)
            .into_iter()
            .map(Cow::into_owned)
            .collect();
        assert_eq!(got, [vec![1, 2], vec![3, 4], vec![5, 0]]);
    }
}
