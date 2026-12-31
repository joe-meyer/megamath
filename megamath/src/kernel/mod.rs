//! Kernel configuration and WGSL generation.

use crate::arith::montgomery::LIMBS;
use crate::scheme::{Caps, LimbScheme};

mod limb32;
mod limb32sq;
// `limb_ops`: embeddable multi-limb arithmetic (add, subtract, negate, multiply on 1 to 16 limbs).
// `multiply`: the any-size multiply's stage kernels (the three-prime transform, the carry resolve).
// Each documents itself in its own file header.
pub mod limb_ops;
pub mod mersenne;
pub mod multiply;
mod unrolled;
mod unrolledsq;

const TEMPLATE: &str = include_str!("mont.wgsl");

/// The directive every native module that uses `u64` or `i64` must start with: naga accepts 64-bit
/// integer types only after `enable wgpu_int64;` (gfx-rs/wgpu#11155), and only on a device with
/// `wgpu::Features::SHADER_INT64`. Browsers reject it, as they reject 64-bit integers.
pub(crate) const ENABLE_INT64: &str = "enable wgpu_int64;\n";

/// How a kernel that needs 64-bit integer arithmetic gets it: from the device, or from pairs of
/// 32-bit words. The huge multiply ([`multiply`]) and the Mersenne engine ([`mersenne`]) generate
/// both forms; they compute the same values bit for bit, so either form's buffers and results are
/// interchangeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Int64Mode {
    /// `u64` and `i64`. Needs `SHADER_INT64`, which browsers never offer.
    Native,
    /// `vec2<u32>` (low word, high word; two's complement where signed) with 32 x 32 -> 64 products
    /// from 16-bit halves. Needs nothing optional: runs under WebGPU, more slowly.
    Emulated,
}

impl Int64Mode {
    /// Both modes, the faster first.
    pub const ALL: [Int64Mode; 2] = [Int64Mode::Native, Int64Mode::Emulated];

    /// What the mode needs from the device.
    pub fn requires(self) -> Caps {
        match self {
            Int64Mode::Native => Caps {
                subgroups: false,
                int64: true,
            },
            Int64Mode::Emulated => Caps::default(),
        }
    }

    /// The faster mode a device with `caps` runs: [`Int64Mode::Native`] when it has `SHADER_INT64`.
    pub fn for_caps(caps: Caps) -> Int64Mode {
        if caps.int64 {
            Int64Mode::Native
        } else {
            Int64Mode::Emulated
        }
    }

    /// A short name for labels and messages.
    pub fn name(self) -> &'static str {
        match self {
            Int64Mode::Native => "native int64",
            Int64Mode::Emulated => "emulated int64",
        }
    }
}

/// The 64-bit helpers of [`Int64Mode::Emulated`]: `W = vec2<u32>` holds `x + 2^32 y`, unsigned or two's
/// complement. Addition and subtraction wrap modulo 2^64 like `u64`/`i64`; the shifts take `k` in
/// `0..64` (WGSL masks a 32-bit shift amount, so each case keeps its amounts below 32); `wmul` is the
/// full product of two `u32`. `&`, `|` and `==` work on `W` component-wise as they are.
pub(crate) fn wide_wgsl() -> String {
    format!(
        "{}
alias W = vec2<u32>;
fn wmul(a: u32, b: u32) -> W {{ return mm_mul32(a, b); }}
fn wadd(a: W, b: W) -> W {{ let lo = a.x + b.x; return W(lo, a.y + b.y + select(0u, 1u, lo < a.x)); }}
fn wsub(a: W, b: W) -> W {{ return W(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x)); }}
// Unsigned a < b.
fn wlt(a: W, b: W) -> bool {{ return a.y < b.y || (a.y == b.y && a.x < b.x); }}
fn wshl(a: W, k: u32) -> W {{
    if (k == 0u) {{ return a; }}
    if (k < 32u) {{ return W(a.x << k, (a.y << k) | (a.x >> (32u - k))); }}
    return W(0u, a.x << (k - 32u));
}}
// Logical shift right.
fn wshr(a: W, k: u32) -> W {{
    if (k == 0u) {{ return a; }}
    if (k < 32u) {{ return W((a.x >> k) | (a.y << (32u - k)), a.y >> k); }}
    return W(a.y >> (k - 32u), 0u);
}}
// Arithmetic shift right (a signed).
fn wsar(a: W, k: u32) -> W {{
    if (k == 0u) {{ return a; }}
    if (k < 32u) {{ return W((a.x >> k) | (a.y << (32u - k)), u32(i32(a.y) >> k)); }}
    return W(u32(i32(a.y) >> (k - 32u)), u32(i32(a.y) >> 31u));
}}
// A signed 32-bit value, sign-extended.
fn wfromi(v: i32) -> W {{ return W(u32(v), u32(v >> 31u)); }}
fn wnonzero(a: W) -> bool {{ return (a.x | a.y) != 0u; }}
",
        limb_ops::prelude(limb_ops::LimbOpsScheme::Portable16)
    )
}

/// Scalar helpers for TPI = 1: no cross-lane traffic at all.
const SCALAR_HELPERS: &str = "
fn bcast(v: u32, src_lane: u32, base: u32) -> u32 { return v; }
fn down1(v: u32, lane: u32) -> u32 { return 0u; }
fn up1(v: u32, lane: u32) -> u32 { return 0u; }
fn any_nonzero(v: u32) -> bool { return v != 0u; }
";

/// Subgroup helpers for TPI > 1; `base` is the subgroup lane id of this instance's lane 0.
pub(crate) const SUBGROUP_HELPERS: &str = "
fn bcast(v: u32, src_lane: u32, base: u32) -> u32 { return subgroupShuffle(v, base + src_lane); }
fn down1(v: u32, lane: u32) -> u32 { return select(0u, subgroupShuffleDown(v, 1u), lane != TPI - 1u); }
fn up1(v: u32, lane: u32) -> u32 { return select(0u, subgroupShuffleUp(v, 1u), lane != 0u); }
fn any_nonzero(v: u32) -> bool { return subgroupAny(v != 0u); }
";

/// The fewest limbs [`KernelConfig::for_bits`] gives a number: the narrowest cooperative kernel has four
/// lanes of one limb, and one lane per number follows it, so every width shares the smallest size class.
pub(crate) const MIN_LIMBS: u32 = 4;

/// Which code generator produces the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// The `mont.wgsl` template: limb arrays and loops (the Phase 0 baseline).
    Rolled,
    /// Fully unrolled straight-line code with named scalar limbs. TPI 1 (13-bit limbs, fused squaring) is
    /// the form for devices without subgroups.
    Unrolled,
}

/// Where the generated WGSL will run. Browsers require `enable subgroups;`, and Chrome's uniformity
/// analysis cannot prove the loop exits uniform, so the browser prelude also switches that
/// diagnostic off. Native naga (wgpu 31 and the pinned trunk) rejects `enable subgroups;` as unimplemented (the subgroup
/// built-ins need no directive there and are gated by `wgpu::Features::SUBGROUP` at device
/// creation), so native source has no prelude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Native,
    Browser,
}

impl Target {
    /// The target the current build runs on: [`Target::Browser`] for wasm32, otherwise native.
    pub const fn host() -> Target {
        if cfg!(target_arch = "wasm32") {
            Target::Browser
        } else {
            Target::Native
        }
    }

    /// What this target can run: a browser offers no 64-bit integers, native offers everything.
    pub fn offers(self) -> Caps {
        match self {
            Target::Native => Caps {
                subgroups: true,
                int64: true,
            },
            Target::Browser => Caps::BROWSER,
        }
    }

    pub(crate) fn prelude(self) -> &'static str {
        match self {
            Target::Native => "",
            Target::Browser => {
                "enable subgroups;
diagnostic(off, subgroup_uniformity);
"
            }
        }
    }
}

/// How a cooperative (unrolled) kernel squares. `Fused` interleaves the product and the reduction word
/// by word (`unrolled.rs`, `limb32.rs`). `Symmetric` computes `x^2` once, with about three quarters of
/// the limb products (cross terms once, rediagonalised across the lanes), then reduces it
/// (`unrolledsq.rs` for 13-bit limbs, also in the browser; `limb32sq.rs` for 32-bit limbs); the tuner
/// times both and picks per adapter. Multiply mode always uses the fused code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Squaring {
    #[default]
    Fused,
    Symmetric,
}

/// How the 13-bit symmetric squaring holds the operand while it forms `x^2` (`unrolledsq.rs`).
/// `Limbs` keeps one limb per register; `Pairs` packs two 13-bit limbs per 32-bit word, which halves
/// the operand's registers and shuffles but adds an unpack per use. Which is faster depends on the
/// device (measured: `Pairs` on an RTX 4070 Laptop, `Limbs` on an RX 6700 XT), so the tuner times
/// both. Every other configuration uses `Limbs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Packing {
    #[default]
    Limbs,
    Pairs,
}

/// The squaring structure and operand packing named `fused`, `symmetric` or `symmetric-pairs` (the
/// names the examples and the browser pages take), or `None` for any other name.
pub fn parse_squaring(name: &str) -> Option<(Squaring, Packing)> {
    match name {
        "fused" => Some((Squaring::Fused, Packing::Limbs)),
        "symmetric" | "sym" => Some((Squaring::Symmetric, Packing::Limbs)),
        "symmetric-pairs" | "sym-pairs" => Some((Squaring::Symmetric, Packing::Pairs)),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelConfig {
    /// Lanes per number: 1 (one thread per number) or a cooperative width.
    pub tpi: u32,
    /// Workgroup size (invocations).
    pub wg: u32,
    /// Code generator: rolled template or unrolled straight-line generator.
    pub variant: Variant,
    /// Limbs per number; a multiple of `tpi`.
    pub limbs: u32,
    /// The limb representation (radix) of the kernel.
    pub scheme: LimbScheme,
    /// How an unrolled kernel squares (see [`Squaring`]); `Fused` for the rolled variant.
    pub squaring: Squaring,
    /// Operand packing of the 13-bit symmetric squaring (see [`Packing`]); `Limbs` otherwise.
    pub packing: Packing,
}

impl KernelConfig {
    /// The most limbs a configuration may have: 13,308-bit numbers in the 13-bit scheme and
    /// 32,764-bit ones in the 32-bit scheme.
    ///
    /// A policy bound, not one the arithmetic needs: the unrolled sources grow with the limbs per lane
    /// and a squaring's work with the square of the limbs, so this refuses a size out of all proportion
    /// before it reaches a shader compiler. `tests/sizes.rs` checks both schemes at this size with 32
    /// threads an instance. Being accepted does not promise that every driver compiles it: with 8
    /// threads the 32-bit source at this size overflowed the stack of lavapipe's compiler.
    pub const MAX_LIMBS: u32 = 1024;

    /// The Phase 0 size class: 160 limbs (2,029-bit numbers).
    pub const fn new(tpi: u32, wg: u32, variant: Variant) -> Self {
        Self {
            tpi,
            wg,
            variant,
            limbs: LIMBS as u32,
            scheme: LimbScheme::Limb13,
            squaring: Squaring::Fused,
            packing: Packing::Limbs,
        }
    }

    /// The same configuration with the given squaring structure (valid for the unrolled variant only;
    /// see [`KernelConfig::validate`]).
    pub const fn with_squaring(mut self, squaring: Squaring) -> Self {
        self.squaring = squaring;
        self
    }

    /// The same configuration with the given operand packing (valid for the 13-bit symmetric squaring
    /// only; see [`KernelConfig::validate`]).
    pub const fn with_packing(mut self, packing: Packing) -> Self {
        self.packing = packing;
        self
    }

    pub const fn with_limbs(mut self, limbs: u32) -> Self {
        self.limbs = limbs;
        self
    }

    /// Config for numbers of `bits` bits that is safe for the Fermat ladder (R > 16n): the smallest
    /// multiple of `tpi` that is at least `limbs_for_bits(bits)` and at least 4.
    pub fn for_bits(bits: u32, tpi: u32, wg: u32, variant: Variant) -> Self {
        Self::for_bits_scheme(LimbScheme::Limb13, bits, tpi, wg, variant)
    }

    /// [`KernelConfig::for_bits`] for a given limb scheme.
    pub fn for_bits_scheme(
        scheme: LimbScheme,
        bits: u32,
        tpi: u32,
        wg: u32,
        variant: Variant,
    ) -> Self {
        let need = scheme.limbs_for_bits(bits).max(MIN_LIMBS);
        Self {
            scheme,
            ..Self::new(tpi, wg, variant)
        }
        .with_limbs(need.div_ceil(tpi) * tpi)
    }

    /// The same scheme, lane count, workgroup size and variant, with the limb count for `bits`.
    pub fn retarget(&self, bits: u32) -> KernelConfig {
        Self::for_bits_scheme(self.scheme, bits, self.tpi, self.wg, self.variant)
            .with_squaring(self.squaring)
            .with_packing(self.packing)
    }

    /// `log2 R` of this configuration.
    pub fn r_bits(&self) -> u32 {
        self.scheme.r_bits(self.limbs)
    }

    /// What a device must offer to run this kernel.
    pub fn requires(&self) -> Caps {
        Caps {
            subgroups: self.needs_subgroups(),
            int64: self.scheme.requires().int64,
        }
    }

    /// `Ok` when a device offering `have` can run this kernel, else an error naming what is missing
    /// ("needs int64, which the adapter lacks").
    pub fn check_caps(&self, have: Caps) -> Result<(), String> {
        let missing = have.missing(self.requires());
        if missing.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "{self:?} needs {}, which the adapter lacks",
                missing.join(" and ")
            ))
        }
    }

    /// `Err` when `target` cannot run this kernel's scheme (a 32-bit kernel needs int64, which a
    /// browser does not offer).
    fn check_target(&self, target: Target) -> Result<(), String> {
        let missing = target.offers().missing(self.scheme.requires());
        if missing.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "{:?} needs {missing:?}, which the {target:?} target does not offer",
                self.scheme
            ))
        }
    }

    /// `Ok` when the kernels can be generated for this configuration, else an error saying which
    /// field is out of range. Every source generator below checks it first.
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.tpi, 1 | 4 | 8 | 16 | 32) {
            return Err(format!("tpi {} not supported (1, 4, 8, 16, 32)", self.tpi));
        }
        if self.limbs < self.tpi
            || !self.limbs.is_multiple_of(self.tpi)
            || self.limbs > Self::MAX_LIMBS
        {
            return Err(format!(
                "{} limbs must be a multiple of tpi {} and at most {}",
                self.limbs,
                self.tpi,
                Self::MAX_LIMBS
            ));
        }
        if self.wg == 0 || !self.wg.is_multiple_of(self.tpi) || self.wg > 256 {
            return Err(format!(
                "workgroup size {} must be a multiple of tpi {} and at most 256",
                self.wg, self.tpi
            ));
        }
        if self.scheme == LimbScheme::Limb32 && (self.variant != Variant::Unrolled || self.tpi == 1)
        {
            return Err(
                "32-bit limbs are generated for the unrolled variant with tpi 4, 8, 16, 32 only"
                    .to_string(),
            );
        }
        if self.squaring == Squaring::Symmetric && self.variant != Variant::Unrolled {
            return Err(
                "symmetric squaring is generated for the unrolled variant only".to_string(),
            );
        }
        if self.squaring == Squaring::Symmetric && self.tpi == 1 {
            return Err("symmetric squaring is generated for tpi 4, 8, 16, 32 only".to_string());
        }
        if self.packing == Packing::Pairs
            && (self.squaring != Squaring::Symmetric || self.scheme != LimbScheme::Limb13)
        {
            return Err("packed operands exist for the 13-bit symmetric squaring only".to_string());
        }
        Ok(())
    }

    pub fn needs_subgroups(&self) -> bool {
        self.tpi > 1
    }

    pub fn instances_per_workgroup(&self) -> u32 {
        self.wg / self.tpi
    }

    pub fn limbs_per_lane(&self) -> u32 {
        self.limbs / self.tpi
    }

    /// The complete squaring-mode WGSL source for native wgpu. Panics like [`KernelConfig::wgsl_for`].
    pub fn wgsl(&self) -> String {
        self.wgsl_for(Target::Native)
    }

    /// The complete squaring-mode WGSL source for this configuration. Panics when there is none:
    /// an invalid configuration ([`KernelConfig::validate`]), or a scheme `target` cannot run.
    pub fn wgsl_for(&self, target: Target) -> String {
        self.try_wgsl_for(target).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`KernelConfig::wgsl_for`], or the reason this configuration has no source for `target`.
    pub fn try_wgsl_for(&self, target: Target) -> Result<String, String> {
        self.check_target(target)?;
        self.validate()?;
        if self.scheme == LimbScheme::Limb32 {
            if self.squaring == Squaring::Symmetric {
                return limb32sq::wgsl(self, unrolled::Mode::Squarings);
            }
            return limb32::wgsl(self, unrolled::Mode::Squarings);
        }
        if self.variant == Variant::Unrolled {
            if self.squaring == Squaring::Symmetric {
                return unrolledsq::wgsl(self, target, unrolled::Mode::Squarings);
            }
            return Ok(unrolled::wgsl(self, target, unrolled::Mode::Squarings));
        }
        let (enable, sgparam, sglet, helpers) = if self.needs_subgroups() {
            (
                target.prelude(),
                ", @builtin(subgroup_invocation_id) sg_in: u32",
                "let sg = sg_in;",
                SUBGROUP_HELPERS,
            )
        } else {
            ("", "", "let sg = 0u;", SCALAR_HELPERS)
        };
        Ok(TEMPLATE
            .replace("__ENABLE__", enable)
            .replace("__TPI__", &format!("{}u", self.tpi))
            .replace("__LPL__", &format!("{}u", self.limbs_per_lane()))
            .replace("__WG__", &format!("{}u", self.wg))
            .replace("__SGPARAM__", sgparam)
            .replace("__SGLET__", sglet)
            .replace("__SHUFFLES__", helpers))
    }

    /// The complete Fermat-ladder WGSL source (unrolled variant only): bindings 0..3 as in squaring
    /// mode plus `@binding(4) e_words` (`n - 1` as u32 words, read-only storage) and `@binding(5) fp`
    /// (uniform: first iteration, nbits, words per instance). Needs R > 16n (see `for_bits`). Panics
    /// when there is no source, like [`KernelConfig::wgsl_for`].
    pub fn fermat_wgsl_for(&self, target: Target) -> String {
        self.try_fermat_wgsl_for(target)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`KernelConfig::fermat_wgsl_for`], or the reason this configuration has no source for `target`.
    pub fn try_fermat_wgsl_for(&self, target: Target) -> Result<String, String> {
        self.check_target(target)?;
        self.validate()?;
        if self.variant != Variant::Unrolled {
            return Err("the Fermat ladder is generated for the unrolled variant only".to_string());
        }
        if self.scheme == LimbScheme::Limb32 {
            if self.squaring == Squaring::Symmetric {
                return limb32sq::wgsl(self, unrolled::Mode::Fermat);
            }
            return limb32::wgsl(self, unrolled::Mode::Fermat);
        }
        if self.squaring == Squaring::Symmetric {
            return unrolledsq::wgsl(self, target, unrolled::Mode::Fermat);
        }
        Ok(unrolled::wgsl(self, target, unrolled::Mode::Fermat))
    }

    /// The Montgomery multiply source (unrolled variant only): bindings 0..3 as in squaring mode
    /// plus `@binding(4) b_limbs` (read-only). Per instance `x <- x * b * R^-1 mod n`, `params.y`
    /// times, with the result in `[0, 2n)` for `x, b < 4n` (needs R > 16n, see `for_bits`).
    pub fn try_mul_wgsl_for(&self, target: Target) -> Result<String, String> {
        self.check_target(target)?;
        self.validate()?;
        if self.variant != Variant::Unrolled {
            return Err(
                "the multiply kernel is generated for the unrolled variant only".to_string(),
            );
        }
        if self.scheme == LimbScheme::Limb32 {
            return limb32::wgsl(self, unrolled::Mode::Mul);
        }
        Ok(unrolled::wgsl(self, target, unrolled::Mode::Mul))
    }
}
