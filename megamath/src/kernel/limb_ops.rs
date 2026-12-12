//! WGSL generators for plain (non-modular) multi-limb integer arithmetic on little-endian 32-bit limbs.
//!
//! Every function is straight-line code on fixed-size `array<u32, N>` values, with the widths fixed when
//! the source is generated (WGSL has no dynamic register arrays): 1..=[`MAX_LIMBS`] limbs per operand.
//! The only scheme-specific piece is `mm_mul32`, the 32x32 -> 64-bit product: one u64 multiply
//! ([`LimbOpsScheme::Native32`], needs `SHADER_INT64`) or four 16x16 products with explicit carries
//! ([`LimbOpsScheme::Portable16`], runs everywhere, browsers included).

use crate::scheme::Caps;
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// How the 32x32 -> 64-bit limb product is formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LimbOpsScheme {
    /// u64 products. Needs `SHADER_INT64`; never built for browsers.
    Native32,
    /// 16-bit halves in u32 arithmetic. No 64-bit integers: runs under WebGPU too.
    Portable16,
}

impl LimbOpsScheme {
    /// Both schemes.
    pub const ALL: &'static [LimbOpsScheme] = &[LimbOpsScheme::Native32, LimbOpsScheme::Portable16];

    /// What the scheme needs from the device.
    pub fn requires(self) -> Caps {
        match self {
            LimbOpsScheme::Native32 => Caps {
                subgroups: false,
                int64: true,
            },
            LimbOpsScheme::Portable16 => Caps::default(),
        }
    }

    /// A short name for messages.
    pub fn name(self) -> &'static str {
        match self {
            LimbOpsScheme::Native32 => "native32",
            LimbOpsScheme::Portable16 => "portable16",
        }
    }
}

/// The widest operand the per-thread generators accept, in 32-bit limbs.
pub const MAX_LIMBS: u32 = 16;

fn check_width(what: &str, n: u32) -> Result<(), String> {
    if (1..=MAX_LIMBS).contains(&n) {
        Ok(())
    } else {
        Err(format!(
            "{what} must be 1..={MAX_LIMBS} limbs wide, got {n}: the per-thread generators do not cover wider operands"
        ))
    }
}

/// The directives a module that includes this scheme's functions must start with, before any of its
/// own declarations: `enable wgpu_int64;` for [`LimbOpsScheme::Native32`] (naga accepts `u64` only after
/// it), nothing for [`LimbOpsScheme::Portable16`]. [`prelude`] and [`library`] are fragments to paste
/// into a module and cannot carry them, because WGSL allows directives only at the top.
pub fn directives(scheme: LimbOpsScheme) -> &'static str {
    match scheme {
        LimbOpsScheme::Native32 => super::ENABLE_INT64,
        LimbOpsScheme::Portable16 => "",
    }
}

/// Defines `mm_mul32(x, y) -> vec2<u32>`: the low word (`.x`) and high word (`.y`) of the 64-bit
/// product of two 32-bit values. Include it once per module, which must start with [`directives`].
pub fn prelude(scheme: LimbOpsScheme) -> String {
    match scheme {
        LimbOpsScheme::Native32 => "fn mm_mul32(x: u32, y: u32) -> vec2<u32> {
    let p = u64(x) * u64(y);
    return vec2<u32>(u32(p), u32(p >> 32u));
}
"
        .to_string(),
        // With the halves xl, xh, yl, yh (each below 2^16): ll, lh, hl, hh are below 2^32 - 2^17 + 2.
        // mid = lh + (ll >> 16) < 2^32 and mid2 = hl + (mid & 0xffff) < 2^32 cannot wrap, and the high
        // word hh + (mid >> 16) + (mid2 >> 16) is at most 2^32 - 1 because the product is below 2^64.
        LimbOpsScheme::Portable16 => "fn mm_mul32(x: u32, y: u32) -> vec2<u32> {
    let xl = x & 0xffffu;
    let xh = x >> 16u;
    let yl = y & 0xffffu;
    let yh = y >> 16u;
    let ll = xl * yl;
    let lh = xl * yh;
    let hl = xh * yl;
    let hh = xh * yh;
    let mid = lh + (ll >> 16u);
    let mid2 = hl + (mid & 0xffffu);
    return vec2<u32>((mid2 << 16u) | (ll & 0xffffu), hh + (mid >> 16u) + (mid2 >> 16u));
}
"
        .to_string(),
    }
}

/// `fn mm_mul_{a}x{b}(x: array<u32, a>, y: array<u32, b>) -> array<u32, a + b>`: the unsigned full
/// product (schoolbook, row by row; no carry is ever lost because each step adds at most
/// `(2^32 - 1)^2 + 2 (2^32 - 1) = 2^64 - 1`). Needs [`prelude`].
pub fn mul_fn(a: u32, b: u32) -> Result<String, String> {
    check_width("a", a)?;
    check_width("b", b)?;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "fn mm_mul_{a}x{b}(x: array<u32, {a}>, y: array<u32, {b}>) -> array<u32, {}> {{",
        a + b
    );
    let _ = writeln!(s, "    var r = array<u32, {}>();", a + b);
    for i in 0..a {
        let _ = writeln!(s, "    var c{i} = 0u;");
        for j in 0..b {
            let k = i + j;
            let _ = writeln!(
                s,
                "    {{ let p = mm_mul32(x[{i}], y[{j}]); let s0 = p.x + r[{k}]; let k0 = select(0u, 1u, s0 < p.x); let s1 = s0 + c{i}; let k1 = select(0u, 1u, s1 < s0); r[{k}] = s1; c{i} = p.y + k0 + k1; }}"
            );
        }
        let _ = writeln!(s, "    r[{}] = c{i};", i + b);
    }
    let _ = writeln!(s, "    return r;\n}}");
    Ok(s)
}

/// `mm_smul_{a}x{b}`: the signed (two's complement) full product, `a + b` limbs. The unsigned product
/// minus `y << 32a` when `x` is negative and minus `x << 32b` when `y` is negative, modulo
/// `2^(32 (a + b))`. Needs `mm_mul_{a}x{b}`.
pub fn smul_fn(a: u32, b: u32) -> Result<String, String> {
    check_width("a", a)?;
    check_width("b", b)?;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "fn mm_smul_{a}x{b}(x: array<u32, {a}>, y: array<u32, {b}>) -> array<u32, {}> {{",
        a + b
    );
    let _ = writeln!(s, "    var r = mm_mul_{a}x{b}(x, y);");
    let _ = writeln!(s, "    if ((x[{}] & 0x80000000u) != 0u) {{", a - 1);
    let _ = writeln!(s, "        var c = 0u;");
    for j in 0..b {
        let i = a + j;
        let _ = writeln!(
            s,
            "        {{ let d0 = r[{i}] - y[{j}]; let b0 = select(0u, 1u, r[{i}] < y[{j}]); let d1 = d0 - c; let b1 = select(0u, 1u, d0 < c); r[{i}] = d1; c = b0 + b1; }}"
        );
    }
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if ((y[{}] & 0x80000000u) != 0u) {{", b - 1);
    let _ = writeln!(s, "        var c = 0u;");
    for j in 0..a {
        let i = b + j;
        let _ = writeln!(
            s,
            "        {{ let d0 = r[{i}] - x[{j}]; let b0 = select(0u, 1u, r[{i}] < x[{j}]); let d1 = d0 - c; let b1 = select(0u, 1u, d0 < c); r[{i}] = d1; c = b0 + b1; }}"
        );
    }
    let _ = writeln!(s, "    }}\n    return r;\n}}");
    Ok(s)
}

/// `fn mm_add_{n}(x, y) -> array<u32, n>`: wrapping addition at `n` limbs.
pub fn add_fn(n: u32) -> Result<String, String> {
    check_width("n", n)?;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "fn mm_add_{n}(x: array<u32, {n}>, y: array<u32, {n}>) -> array<u32, {n}> {{"
    );
    let _ = writeln!(s, "    var r = array<u32, {n}>();\n    var c = 0u;");
    for i in 0..n {
        let _ = writeln!(
            s,
            "    {{ let s0 = x[{i}] + y[{i}]; let k0 = select(0u, 1u, s0 < x[{i}]); let s1 = s0 + c; let k1 = select(0u, 1u, s1 < s0); r[{i}] = s1; c = k0 + k1; }}"
        );
    }
    let _ = writeln!(s, "    return r;\n}}");
    Ok(s)
}

/// `fn mm_sub_{n}(x, y) -> array<u32, n>`: wrapping subtraction at `n` limbs.
pub fn sub_fn(n: u32) -> Result<String, String> {
    check_width("n", n)?;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "fn mm_sub_{n}(x: array<u32, {n}>, y: array<u32, {n}>) -> array<u32, {n}> {{"
    );
    let _ = writeln!(s, "    var r = array<u32, {n}>();\n    var c = 0u;");
    for i in 0..n {
        let _ = writeln!(
            s,
            "    {{ let d0 = x[{i}] - y[{i}]; let b0 = select(0u, 1u, x[{i}] < y[{i}]); let d1 = d0 - c; let b1 = select(0u, 1u, d0 < c); r[{i}] = d1; c = b0 + b1; }}"
        );
    }
    let _ = writeln!(s, "    return r;\n}}");
    Ok(s)
}

/// `fn mm_neg_{n}(x) -> array<u32, n>`: two's complement negation. Needs `mm_sub_{n}`.
pub fn neg_fn(n: u32) -> Result<String, String> {
    check_width("n", n)?;
    Ok(format!(
        "fn mm_neg_{n}(x: array<u32, {n}>) -> array<u32, {n}> {{\n    return mm_sub_{n}(array<u32, {n}>(), x);\n}}\n"
    ))
}

/// The [`prelude`] and every requested function with its dependencies, each defined once (a fragment:
/// the module it goes into must start with [`directives`]):
/// `muls` are `(a, b)` unsigned products, `smuls` signed ones, `addsubs` widths that get
/// `mm_add_n`, `mm_sub_n` and `mm_neg_n`.
pub fn library(
    scheme: LimbOpsScheme,
    muls: &[(u32, u32)],
    smuls: &[(u32, u32)],
    addsubs: &[u32],
) -> Result<String, String> {
    let mut out = prelude(scheme);
    let unsigned_needed: BTreeSet<(u32, u32)> = muls.iter().chain(smuls).copied().collect();
    for &(a, b) in &unsigned_needed {
        out.push_str(&mul_fn(a, b)?);
    }
    let signed_needed: BTreeSet<(u32, u32)> = smuls.iter().copied().collect();
    for &(a, b) in &signed_needed {
        out.push_str(&smul_fn(a, b)?);
    }
    let widths: BTreeSet<u32> = addsubs.iter().copied().collect();
    for &n in &widths {
        out.push_str(&add_fn(n)?);
        out.push_str(&sub_fn(n)?);
        out.push_str(&neg_fn(n)?);
    }
    Ok(out)
}

/// What a batch kernel computes per candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchOp {
    /// Unsigned `x * y`, `a + b` limbs.
    Mul,
    /// Signed `x * y` (two's complement), `a + b` limbs.
    Smul,
    /// `x + y` wrapping at `a` limbs (`b` must equal `a`).
    Add,
    /// `x - y` wrapping at `a` limbs (`b` must equal `a`).
    Sub,
    /// `-x` at `a` limbs (`y` is ignored; `b` must equal `a`).
    Neg,
}

impl BatchOp {
    /// Limbs of one result.
    pub fn out_limbs(self, a: u32, b: u32) -> u32 {
        match self {
            BatchOp::Mul | BatchOp::Smul => a + b,
            BatchOp::Add | BatchOp::Sub | BatchOp::Neg => a,
        }
    }

    /// A short name for messages.
    pub fn name(self) -> &'static str {
        match self {
            BatchOp::Mul => "mul",
            BatchOp::Smul => "smul",
            BatchOp::Add => "add",
            BatchOp::Sub => "sub",
            BatchOp::Neg => "neg",
        }
    }
}

/// A complete compute shader that applies `op` to each candidate pair: one invocation per candidate,
/// workgroup size 64. Bindings: 0 uniform `{ count, pad, pad, pad }`, 1 `xs` (`count * a` words),
/// 2 `ys` (`count * b` words), 3 `out` (`count * out_limbs` words).
pub fn batch_kernel(scheme: LimbOpsScheme, op: BatchOp, a: u32, b: u32) -> Result<String, String> {
    check_width("a", a)?;
    check_width("b", b)?;
    if matches!(op, BatchOp::Add | BatchOp::Sub | BatchOp::Neg) && a != b {
        return Err(format!("{} needs equal widths, got {a} and {b}", op.name()));
    }
    let lib = match op {
        BatchOp::Mul => library(scheme, &[(a, b)], &[], &[])?,
        BatchOp::Smul => library(scheme, &[], &[(a, b)], &[])?,
        BatchOp::Add | BatchOp::Sub | BatchOp::Neg => library(scheme, &[], &[], &[a])?,
    };
    let call = match op {
        BatchOp::Mul => format!("mm_mul_{a}x{b}(x, y)"),
        BatchOp::Smul => format!("mm_smul_{a}x{b}(x, y)"),
        BatchOp::Add => format!("mm_add_{a}(x, y)"),
        BatchOp::Sub => format!("mm_sub_{a}(x, y)"),
        BatchOp::Neg => format!("mm_neg_{a}(x)"),
    };
    let r = op.out_limbs(a, b);
    let mut s = String::from(directives(scheme));
    let _ = writeln!(
        s,
        "struct Params {{ count: u32, pad0: u32, pad1: u32, pad2: u32 }}"
    );
    let _ = writeln!(s, "@group(0) @binding(0) var<uniform> prm: Params;");
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> xs: array<u32>;"
    );
    let _ = writeln!(
        s,
        "@group(0) @binding(2) var<storage, read> ys: array<u32>;"
    );
    let _ = writeln!(
        s,
        "@group(0) @binding(3) var<storage, read_write> out: array<u32>;"
    );
    s.push_str(&lib);
    let _ = writeln!(s, "@compute @workgroup_size(64)");
    let _ = writeln!(
        s,
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{"
    );
    let _ = writeln!(
        s,
        "    let i = gid.x;\n    if (i >= prm.count) {{ return; }}"
    );
    let _ = writeln!(s, "    var x: array<u32, {a}>;");
    for k in 0..a {
        let _ = writeln!(s, "    x[{k}] = xs[i * {a}u + {k}u];");
    }
    if op == BatchOp::Neg {
        // Keep binding 2 statically used, or the automatic bind group layout drops it.
        let _ = writeln!(s, "    _ = ys[0u];");
    } else {
        let _ = writeln!(s, "    var y: array<u32, {b}>;");
        for k in 0..b {
            let _ = writeln!(s, "    y[{k}] = ys[i * {b}u + {k}u];");
        }
    }
    let _ = writeln!(s, "    let r = {call};");
    for k in 0..r {
        let _ = writeln!(s, "    out[i * {r}u + {k}u] = r[{k}];");
    }
    let _ = writeln!(s, "}}");
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_outside_the_supported_range_are_refused() {
        assert!(mul_fn(0, 1).is_err());
        assert!(mul_fn(1, MAX_LIMBS + 1).is_err());
        assert!(add_fn(MAX_LIMBS + 1).is_err());
        assert!(mul_fn(MAX_LIMBS, MAX_LIMBS).is_ok());
    }

    #[test]
    fn portable_source_has_no_64_bit_integers_and_native_does() {
        let portable = library(LimbOpsScheme::Portable16, &[(4, 4)], &[(3, 5)], &[4]).unwrap();
        assert!(!portable.contains("u64") && !portable.contains("i64"));
        let native = library(LimbOpsScheme::Native32, &[(4, 4)], &[], &[]).unwrap();
        assert!(native.contains("u64"));
    }

    #[test]
    fn library_defines_every_function_once_with_its_dependencies() {
        let src = library(
            LimbOpsScheme::Native32,
            &[(2, 3)],
            &[(2, 3), (4, 4)],
            &[2, 2],
        )
        .unwrap();
        for name in [
            "mm_mul_2x3",
            "mm_smul_2x3",
            "mm_mul_4x4",
            "mm_smul_4x4",
            "mm_add_2",
            "mm_sub_2",
            "mm_neg_2",
        ] {
            assert_eq!(src.matches(&format!("fn {name}(")).count(), 1, "{name}");
        }
        assert_eq!(src.matches("fn mm_mul32(").count(), 1);
    }
}
