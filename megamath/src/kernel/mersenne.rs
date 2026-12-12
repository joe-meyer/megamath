//! WGSL for the Mersenne squaring engine ([`crate::executor::gpu::mersenne`]): an irrational-base
//! discrete weighted transform over GF(M31^2) and GF(M61^2). [`crate::arith::mersenne`] is the CPU twin
//! of every stage and [`crate::arith::gfq`] of the field helpers. Native only: GF(M61) values, the
//! CRT and the carries are 64-bit (`SHADER_INT64`).
//!
//! Storage layout: words are `array<i32>` (`n`); a GF(M31^2) vector is `array<u32>` of `2 n` (real and
//! imaginary parts interleaved), a GF(M61^2) vector `array<u64>` of `2 n`; twiddle tables are the same
//! layouts with `n / 2` elements; the carries are `array<i64>`, one per chunk; the flag one `u32`.

use super::ENABLE_INT64;
use crate::arith::mersenne::CARRY_CHUNK;
use crate::scheme::Caps;

/// Invocations per workgroup in every stage.
pub const WORKGROUP: u32 = 256;

/// [`Stage::Tail`] works on blocks of at most `2^TAIL_LOG2B` points: 1,024 GF(M61^2) points are
/// 16 KiB, the default `max_compute_workgroup_storage_size`, so every adapter can run it.
pub const TAIL_LOG2B: u32 = 10;

/// What the stages need from the device.
pub fn requires() -> Caps {
    Caps {
        subgroups: false,
        int64: true,
    }
}

/// The field helpers: GF(M31), GF(M61), their complex extensions, rotations. No bindings, so a probe
/// or another kernel can include them; they use `u64`, so the module must start with
/// `enable wgpu_int64;`.
pub const FIELD_WGSL: &str = "
const M31: u32 = 0x7fffffffu;
struct C31 { re: u32, im: u32 }
struct C61 { re: u64, im: u64 }

// GF(M31): values in 0..M31. Products are below 2^62, so one fold and one conditional subtraction.
fn add31(a: u32, b: u32) -> u32 { let s = a + b; return select(s, s - M31, s >= M31); }
fn sub31(a: u32, b: u32) -> u32 { return select(a - b, a + M31 - b, a < b); }
fn mul31(a: u32, b: u32) -> u32 {
    let t = u64(a) * u64(b);
    let s = (u32(t) & M31) + u32(t >> 31u);
    return select(s, s - M31, s >= M31);
}
// a 2^k for k in 0..31: a rotation of the 31 bits.
fn shl31(a: u32, k: u32) -> u32 {
    if (k == 0u) { return a; }
    return ((a << k) & M31) | (a >> (31u - k));
}
fn cadd31(a: C31, b: C31) -> C31 { return C31(add31(a.re, b.re), add31(a.im, b.im)); }
fn csub31(a: C31, b: C31) -> C31 { return C31(sub31(a.re, b.re), sub31(a.im, b.im)); }
fn cmul31(a: C31, b: C31) -> C31 {
    return C31(sub31(mul31(a.re, b.re), mul31(a.im, b.im)), add31(mul31(a.re, b.im), mul31(a.im, b.re)));
}
fn csq31(a: C31) -> C31 { return C31(mul31(add31(a.re, a.im), sub31(a.re, a.im)), shl31(mul31(a.re, a.im), 1u)); }

// GF(M61): values in 0..M61 as u64. WGSL has no 64 x 64 -> 128 multiply: four 32 x 32 products, with
// 2^61 = 1 and 2^64 = 8 (mod M61); the sum stays below 2^63.
fn m61() -> u64 { return (u64(1u) << 61u) - u64(1u); }
fn red61(s: u64) -> u64 { let m = m61(); let t = (s & m) + (s >> 61u); return select(t, t - m, t >= m); }
fn add61(a: u64, b: u64) -> u64 { return red61(a + b); }
fn sub61(a: u64, b: u64) -> u64 { return select(a - b, a + m61() - b, a < b); }
fn mul61(a: u64, b: u64) -> u64 {
    let low = u64(0xffffffffu);
    let a0 = a & low;
    let a1 = a >> 32u;
    let b0 = b & low;
    let b1 = b >> 32u;
    let p00 = a0 * b0;
    let mid = a0 * b1 + a1 * b0;
    let p11 = a1 * b1;
    let s = (p11 << 3u) + (mid >> 29u) + ((mid & u64(0x1fffffffu)) << 32u) + red61(p00);
    return red61(s);
}
fn shl61(a: u64, k: u32) -> u64 {
    if (k == 0u) { return a; }
    return ((a << k) & m61()) | (a >> (61u - k));
}
fn cadd61(a: C61, b: C61) -> C61 { return C61(add61(a.re, b.re), add61(a.im, b.im)); }
fn csub61(a: C61, b: C61) -> C61 { return C61(sub61(a.re, b.re), sub61(a.im, b.im)); }
fn cmul61(a: C61, b: C61) -> C61 {
    return C61(sub61(mul61(a.re, b.re), mul61(a.im, b.im)), add61(mul61(a.re, b.im), mul61(a.im, b.re)));
}
fn csq61(a: C61) -> C61 { return C61(mul61(add61(a.re, a.im), sub61(a.re, a.im)), shl61(mul61(a.re, a.im), 1u)); }
";

/// The parameter block, the word layout and weights, the CRT and the split (twins of
/// `Ibdwt::{start, bits, s, weight_shift, unweight_shift}`, `crt` and `split`).
const ENGINE_WGSL: &str = "
struct P { count: u32, n: u32, log2n: u32, log2h: u32, p: u32, e31: u32, e61: u32, crt_inv: u32 }
@group(0) @binding(0) var<uniform> prm: P;

struct HL { hi: i64, lo: i64 }
struct Split { d: i32, carry: i64 }

// Word j starts at bit ceil(j p / n) and has bits(j) bits.
fn start(j: u32) -> u64 { return (u64(j) * u64(prm.p) + u64((1u << prm.log2n) - 1u)) >> prm.log2n; }
fn bits(j: u32) -> u32 { return u32(start(j + 1u) - start(j)); }
// s_j = n start(j) - j p, in 0..n.
fn s_of(j: u32) -> u32 { return u32((start(j) << prm.log2n) - u64(j) * u64(prm.p)); }
fn wshift(j: u32, q: u32, e: u32) -> u32 { return s_of(j) % q * e % q; }
fn unshift(j: u32, q: u32, e: u32) -> u32 { return (2u * q - wshift(j, q, e) - prm.log2n % q) % q; }

// c = r31 (mod M31), c = r61 (mod M61), |c| < M31 M61 / 4, as hi 2^61 + lo. Inputs: r31 < M31 and
// r61 < M61 < 2^62. Then (r61 & M31) + (r61 >> 31) <= 2 M31 (fits a u32), and
// equals 2 M31 only for r61 = M31 (2^31 + 1) > M61, so the fold is below 2 M31 - 1 + 1 and one
// conditional subtraction gives r61 mod M31 exactly, in 0..M31.
fn crt(r31: u32, r61: u64) -> HL {
    let s = (u32(r61) & M31) + u32(r61 >> 31u);
    let r61_31 = select(s, s - M31, s >= M31);
    let k = mul31(sub31(r31, r61_31), prm.crt_inv);
    if (k >= (1u << 30u)) { return HL(i64(k) - i64(M31), i64(r61) - i64(k) + i64(M31)); }
    return HL(i64(k), i64(r61) - i64(k));
}

// The balanced low `b` bits of hi 2^61 + lo and the carry (wrapping, exact while the carry fits).
fn split(hi: i64, lo: i64, b: u32) -> Split {
    let one = i64(1);
    let low = lo & ((one << b) - one);
    var d = low;
    if (low >= (one << (b - 1u))) { d = low - (one << b); }
    return Split(i32(d), (hi << (61u - b)) + ((lo - d) >> b));
}
";

/// One stage of the engine. The transform stages work in both fields in one dispatch: the first half
/// of the invocations (or workgroups, for [`Stage::Tail`]) in GF(M31^2), the second half in
/// GF(M61^2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Words to both fields, weighted. `count = n`. Bindings: `words` (read), `f31`, `f61`.
    Load,
    /// One decimation-in-frequency stage of half-size `2^log2h` in both fields: `n / 2` butterflies
    /// in each, so `count = n`. Bindings: `data31`, `tab31` (read), `data61`, `tab61` (read).
    Dif,
    /// The rest of the forward transform, the square and the start of the inverse transform, in
    /// workgroup memory: each workgroup loads one block of `2^log2b` consecutive points of one field,
    /// runs the decimation-in-frequency stages of half-size `2^(log2b - 1)` down to 1, squares, runs
    /// the decimation-in-time stages of half-size 1 up to `2^(log2b - 1)`, and writes the block
    /// back. `log2b <= min(TAIL_LOG2B, log2 n)` travels in the `log2h` parameter; `count = n /
    /// 2^log2b` blocks per field, so `2 count` workgroups, the first `count` in GF(M31^2).
    /// Bindings: `data31`, `fwd31` (read), `inv31` (read), `data61`, `fwd61` (read), `inv61` (read).
    Tail,
    /// One decimation-in-time stage in both fields. As `Dif`.
    Dit,
    /// Unweight, CRT and carry pass 1, per chunk. `count = chunks`. Bindings: `f31` (read), `f61`
    /// (read), `words`, `carries`.
    Carry1,
    /// Carry pass 2, per chunk; sets `flag[0]` when a carry runs past its chunk. `count = chunks`.
    /// Bindings: `words`, `carries` (read), `flag`.
    Carry2,
}

impl Stage {
    /// Every stage, in the order one squaring first uses them.
    pub const ALL: [Stage; 6] = [
        Stage::Load,
        Stage::Dif,
        Stage::Tail,
        Stage::Dit,
        Stage::Carry1,
        Stage::Carry2,
    ];

    /// A short name for labels and messages.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Load => "mersenne load",
            Stage::Dif => "mersenne dif",
            Stage::Tail => "mersenne tail",
            Stage::Dit => "mersenne dit",
            Stage::Carry1 => "mersenne carry1",
            Stage::Carry2 => "mersenne carry2",
        }
    }

    /// The storage buffers bound after the parameters, in binding order.
    pub fn bindings(self) -> &'static [&'static str] {
        match self {
            Stage::Load => &["words", "f31", "f61"],
            Stage::Dif | Stage::Dit => &["data31", "tab31", "data61", "tab61"],
            Stage::Tail => &["data31", "fwd31", "inv31", "data61", "fwd61", "inv61"],
            Stage::Carry1 => &["f31", "f61", "words", "carries"],
            Stage::Carry2 => &["words", "carries", "flag"],
        }
    }

    /// The complete shader source. It starts with `enable wgpu_int64;`.
    pub fn source(self) -> String {
        let (decls, body) = match self {
            Stage::Load => (
                "@group(0) @binding(1) var<storage, read> words: array<i32>;
@group(0) @binding(2) var<storage, read_write> f31: array<u32>;
@group(0) @binding(3) var<storage, read_write> f61: array<u64>;"
                    .to_string(),
                "    let d = words[i];
    var a31 = u32(d);
    var a61 = u64(u32(d));
    if (d < 0) {
        a31 = M31 - u32(-d);
        a61 = m61() - u64(u32(-d));
    }
    f31[2u * i] = shl31(a31, wshift(i, 31u, prm.e31));
    f31[2u * i + 1u] = 0u;
    f61[2u * i] = shl61(a61, wshift(i, 61u, prm.e61));
    f61[2u * i + 1u] = u64(0u);"
                    .to_string(),
            ),
            Stage::Dif => butterflies(false),
            Stage::Dit => butterflies(true),
            Stage::Tail => return tail(),
            Stage::Carry1 => (
                "@group(0) @binding(1) var<storage, read> f31: array<u32>;
@group(0) @binding(2) var<storage, read> f61: array<u64>;
@group(0) @binding(3) var<storage, read_write> words: array<i32>;
@group(0) @binding(4) var<storage, read_write> carries: array<i64>;"
                    .to_string(),
                format!(
                    "    let j0 = i * {CARRY_CHUNK}u;
    let j1 = min(j0 + {CARRY_CHUNK}u, prm.n);
    var carry = i64(0);
    for (var j = j0; j < j1; j = j + 1u) {{
        let r31 = shl31(f31[2u * j], unshift(j, 31u, prm.e31));
        let r61 = shl61(f61[2u * j], unshift(j, 61u, prm.e61));
        let v = crt(r31, r61);
        let sp = split(v.hi, v.lo + carry, bits(j));
        words[j] = sp.d;
        carry = sp.carry;
    }}
    carries[i] = carry;"
                ),
            ),
            Stage::Carry2 => (
                "@group(0) @binding(1) var<storage, read_write> words: array<i32>;
@group(0) @binding(2) var<storage, read> carries: array<i64>;
@group(0) @binding(3) var<storage, read_write> flag: array<u32>;"
                    .to_string(),
                format!(
                    "    let chunks = (prm.n + {CARRY_CHUNK}u - 1u) / {CARRY_CHUNK}u;
    var carry = carries[(i + chunks - 1u) % chunks];
    let j0 = i * {CARRY_CHUNK}u;
    let j1 = min(j0 + {CARRY_CHUNK}u, prm.n);
    for (var j = j0; j < j1 && carry != i64(0); j = j + 1u) {{
        let sp = split(i64(0), i64(words[j]) + carry, bits(j));
        words[j] = sp.d;
        carry = sp.carry;
    }}
    if (carry != i64(0)) {{ flag[0] = 1u; }}"
                ),
            ),
        };
        format!(
            "{ENABLE_INT64}{FIELD_WGSL}{ENGINE_WGSL}
{decls}

@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.y * (nwg.x * {WORKGROUP}u) + gid.x;
    if (i >= prm.count) {{ return; }}
{body}
}}
"
        )
    }
}

/// Both fields' work in one dispatch of `count` invocations: invocation `i < count / 2` calls
/// `{f}31(i)`, the rest `{f}61(i - count / 2)`. `count / 2` is `n / 2`, a multiple of
/// [`WORKGROUP`] once `n >= 512`, so then every workgroup works in one field and the branch never
/// splits a workgroup (below that it may, which is only slower).
fn by_field(f: &str) -> String {
    format!(
        "    let half = prm.count / 2u;
    if (i < half) {{ {f}31(i); }} else {{ {f}61(i - half); }}"
    )
}

/// A radix-2 stage of half-size `2^log2h` in both fields (twin of `arith::mersenne::{forward,
/// inverse}`): in each, the pair `(i0, i0 + h)`, twiddle `w^(j n / 2h)`.
fn butterflies(dit: bool) -> (String, String) {
    let mut decls = "@group(0) @binding(1) var<storage, read_write> data31: array<u32>;
@group(0) @binding(2) var<storage, read> tab31: array<u32>;
@group(0) @binding(3) var<storage, read_write> data61: array<u64>;
@group(0) @binding(4) var<storage, read> tab61: array<u64>;
"
    .to_string();
    for q in ["31", "61"] {
        let step = if dit {
            format!(
                "    let v = cmul{q}(C{q}(data{q}[2u * i1], data{q}[2u * i1 + 1u]), w);
    let s = cadd{q}(u, v);
    let r = csub{q}(u, v);"
            )
        } else {
            format!(
                "    let v = C{q}(data{q}[2u * i1], data{q}[2u * i1 + 1u]);
    let s = cadd{q}(u, v);
    let r = cmul{q}(csub{q}(u, v), w);"
            )
        };
        decls.push_str(&format!(
            "
fn butterfly{q}(i: u32) {{
    let h = 1u << prm.log2h;
    let j = i & (h - 1u);
    let i0 = ((i >> prm.log2h) << (prm.log2h + 1u)) + j;
    let i1 = i0 + h;
    let t = j << (prm.log2n - 1u - prm.log2h);
    let w = C{q}(tab{q}[2u * t], tab{q}[2u * t + 1u]);
    let u = C{q}(data{q}[2u * i0], data{q}[2u * i0 + 1u]);
{step}
    data{q}[2u * i0] = s.re;
    data{q}[2u * i0 + 1u] = s.im;
    data{q}[2u * i1] = r.re;
    data{q}[2u * i1 + 1u] = r.im;
}}
"
        ));
    }
    (decls, by_field("butterfly"))
}

/// The [`Stage::Tail`] shader (its own entry point: it branches on the workgroup, not the
/// invocation, so every invocation of a workgroup reaches every barrier).
fn tail() -> String {
    let mut fields = String::new();
    for (q, word) in [("31", "u32"), ("61", "u64")] {
        fields.push_str(&format!(
            "
@group(0) @binding({b0}) var<storage, read_write> data{q}: array<{word}>;
@group(0) @binding({b1}) var<storage, read> fwd{q}: array<{word}>;
@group(0) @binding({b2}) var<storage, read> inv{q}: array<{word}>;

// One block of 2^log2b points of GF(M{q}^2), the block-th of the vector, transformed in the tile:
// the same butterflies, twiddles and order as the Dif and Dit stages and the square would apply.
fn tail{q}(block: u32, lid: u32) {{
    let b = 1u << prm.log2h;
    let base = block * b;
    for (var e = lid; e < b; e = e + {WORKGROUP}u) {{
        put{q}(e, C{q}(data{q}[2u * (base + e)], data{q}[2u * (base + e) + 1u]));
    }}
    workgroupBarrier();
    // Decimation in frequency, half-size 2^(s - 1) for s = log2b down to 1.
    for (var s = prm.log2h; s > 0u; s = s - 1u) {{
        let h = 1u << (s - 1u);
        for (var k = lid; k < b / 2u; k = k + {WORKGROUP}u) {{
            let j = k & (h - 1u);
            let i0 = ((k >> (s - 1u)) << s) + j;
            let t = j << (prm.log2n - s);
            let w = C{q}(fwd{q}[2u * t], fwd{q}[2u * t + 1u]);
            let u = get{q}(i0);
            let v = get{q}(i0 + h);
            put{q}(i0, cadd{q}(u, v));
            put{q}(i0 + h, cmul{q}(csub{q}(u, v), w));
        }}
        workgroupBarrier();
    }}
    for (var e = lid; e < b; e = e + {WORKGROUP}u) {{
        put{q}(e, csq{q}(get{q}(e)));
    }}
    workgroupBarrier();
    // Decimation in time, half-size 2^(s - 1) for s = 1 up to log2b.
    for (var s = 1u; s <= prm.log2h; s = s + 1u) {{
        let h = 1u << (s - 1u);
        for (var k = lid; k < b / 2u; k = k + {WORKGROUP}u) {{
            let j = k & (h - 1u);
            let i0 = ((k >> (s - 1u)) << s) + j;
            let t = j << (prm.log2n - s);
            let w = C{q}(inv{q}[2u * t], inv{q}[2u * t + 1u]);
            let u = get{q}(i0);
            let v = cmul{q}(get{q}(i0 + h), w);
            put{q}(i0, cadd{q}(u, v));
            put{q}(i0 + h, csub{q}(u, v));
        }}
        workgroupBarrier();
    }}
    for (var e = lid; e < b; e = e + {WORKGROUP}u) {{
        let c = get{q}(e);
        data{q}[2u * (base + e)] = c.re;
        data{q}[2u * (base + e) + 1u] = c.im;
    }}
}}
",
            b0 = if q == "31" { 1 } else { 4 },
            b1 = if q == "31" { 2 } else { 5 },
            b2 = if q == "31" { 3 } else { 6 },
        ));
    }
    let words = 4u32 << TAIL_LOG2B;
    format!(
        "{ENABLE_INT64}{FIELD_WGSL}{ENGINE_WGSL}
// The block being transformed, as u32 words: one array for both fields, since the workgroup memory
// limit counts every declared array (a GF(M31^2) point is 2 words, re and im; a GF(M61^2) point 4,
// re low and high, im low and high). {words} words = 2^TAIL_LOG2B GF(M61^2) points = 16 KiB.
var<workgroup> tile: array<u32, {words}>;
fn get31(e: u32) -> C31 {{ return C31(tile[2u * e], tile[2u * e + 1u]); }}
fn put31(e: u32, c: C31) {{ tile[2u * e] = c.re; tile[2u * e + 1u] = c.im; }}
fn get61(e: u32) -> C61 {{
    return C61(u64(tile[4u * e]) | (u64(tile[4u * e + 1u]) << 32u),
               u64(tile[4u * e + 2u]) | (u64(tile[4u * e + 3u]) << 32u));
}}
fn put61(e: u32, c: C61) {{
    tile[4u * e] = u32(c.re);
    tile[4u * e + 1u] = u32(c.re >> 32u);
    tile[4u * e + 2u] = u32(c.im);
    tile[4u * e + 3u] = u32(c.im >> 32u);
}}
{fields}
// Workgroup g < count transforms block g of GF(M31^2), count <= g < 2 count block g - count of
// GF(M61^2), the rest (grid rounding) nothing. g depends only on the workgroup, so the branch is
// uniform and every barrier is reached by the whole workgroup.
@compute @workgroup_size({WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let g = wid.y * nwg.x + wid.x;
    if (g < prm.count) {{
        tail31(g, lid);
    }} else if (g < 2u * prm.count) {{
        tail61(g - prm.count, lid);
    }}
}}
"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validates(src: &str, int64: bool) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(src).map_err(|e| e.emit_to_string(src))?;
        let mut caps = naga::valid::Capabilities::empty();
        if int64 {
            caps |= naga::valid::Capabilities::SHADER_INT64;
        }
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn every_stage_validates_with_int64_and_not_without() {
        for stage in Stage::ALL {
            validates(&stage.source(), true).unwrap_or_else(|e| panic!("{}: {e}", stage.name()));
            assert!(
                validates(&stage.source(), false).is_err(),
                "{} should need int64",
                stage.name()
            );
        }
    }

    #[test]
    fn every_stage_binds_what_it_declares() {
        for stage in Stage::ALL {
            let src = stage.source();
            for (i, name) in stage.bindings().iter().enumerate() {
                let decl = format!("@binding({}) var<storage", i + 1);
                assert!(
                    src.contains(&decl),
                    "{}: no binding {}",
                    stage.name(),
                    i + 1
                );
                assert!(
                    src.contains(&format!("> {name}:")),
                    "{}: binding {} is not {name}",
                    stage.name(),
                    i + 1
                );
            }
        }
    }

    #[test]
    fn the_tail_fits_the_default_workgroup_memory() {
        let words = 4u64 << TAIL_LOG2B;
        assert!(4 * words <= u64::from(wgpu::Limits::default().max_compute_workgroup_storage_size));
        assert!(
            Stage::Tail
                .source()
                .contains(&format!("array<u32, {words}>"))
        );
    }

    #[test]
    fn the_carry_chunk_is_the_cpu_twins() {
        assert!(
            Stage::Carry1
                .source()
                .contains(&format!("{}u", crate::arith::mersenne::CARRY_CHUNK))
        );
    }
}
