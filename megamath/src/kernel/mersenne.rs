//! WGSL for the Mersenne squaring engine ([`crate::executor::gpu::mersenne`]): an irrational-base
//! discrete weighted transform over GF(M31^2) and GF(M61^2). [`crate::arith::mersenne`] is the CPU twin
//! of every stage and [`crate::arith::gfq`] of the field helpers. GF(M61) values, the CRT and the
//! carries are 64-bit: every stage comes in two forms ([`Int64Mode`]), one with `u64`/`i64`
//! (`SHADER_INT64`, native only) and one with pairs of `u32` that runs anywhere, browsers included.
//! The two compute the same words bit for bit.
//!
//! The transform is packed: point `k` holds words `2k` and `2k + 1` as its real and imaginary parts,
//! so a vector of `n` words is `m = n / 2` points, and the tail pairs each frequency with its mirror
//! (see [`crate::arith::mersenne`]).
//!
//! Storage layout: words are `array<i32>` (`n`) when every word has at most 31 bits
//! ([`WordWidth::Narrow`]), five bytes in an `array<u32>` up to 40 bits ([`WordWidth::Medium`]), and
//! otherwise `array<i64>` (`array<vec2<u32>>` in the emulated form, [`WordWidth::Wide`]): only [`Stage::Load`], [`Stage::DifLoad`], [`Stage::DifLoad24`],
//! [`Stage::DitCarry`], [`Stage::DitCarry24`], [`Stage::Carry1`] and [`Stage::Carry2`] touch them.
//! A GF(M31^2) vector is `array<u32>` of `2 m = n`
//! (real and imaginary parts interleaved, so element `j` is weighted word `j` before the transform and
//! after the inverse), a GF(M61^2) vector `array<u64>` of `n` (`array<vec2<u32>>`, the same bytes, in
//! the emulated form); twiddle tables are the same layouts with `m / 2` elements; the carries are
//! `array<i64>` (or `vec2<u32>`), one per chunk; the flag one `u32`.

use super::{ENABLE_INT64, Int64Mode, wide_wgsl};
use crate::arith::gfq::{M31, M61, Mersenne};
use crate::arith::mersenne::{CARRY_CHUNK, WordWidth};
use crate::scheme::Caps;

/// Invocations per workgroup in every stage but [`Stage::DitCarry24`] ([`TWO_FIELD_WORKGROUP`]).
pub const WORKGROUP: u32 = 256;

/// Invocations per workgroup of the tails: one a radix-8 butterfly of the [`TAIL_LOG2B`] tile, so
/// none idles in those passes, and fewer registers a workgroup (the eight points of a butterfly
/// take many), so more workgroups fit on a core.
pub const TAIL_WORKGROUP: u32 = 1 << (TAIL_LOG2B - 3);

/// The workgroup tile holds `2^TAIL_LOG2B` points: 1,024 GF(M61^2) points are 16 KiB, the default
/// `max_compute_workgroup_storage_size`, so every adapter can run a stage with one tile
/// ([`Stage::DifLoad24`] and [`Stage::DitCarry24`] have two, [`TWO_FIELD_TILE_BYTES`]). The tails pair blocks, so a
/// tail block is half that ([`tail_log2b`]).
pub const TAIL_LOG2B: u32 = 10;

/// `log2` of a tail block for a transform of `2^log2m` points: the whole transform when it fits the
/// tile alone (`log2m <= TAIL_LOG2B`), else `TAIL_LOG2B - 1`, so a block and its mirror fill the tile.
pub fn tail_log2b(log2m: u32) -> u32 {
    if log2m <= TAIL_LOG2B {
        log2m
    } else {
        TAIL_LOG2B - 1
    }
}

/// The powers of `a` a tail's radix-8 butterfly multiplies its outputs 1 to 7 by (forward), or its
/// inputs 1 to 7 (inverse): `a^(4, 2, 6, 1, 5, 3, 7)`.
pub const TAIL_POWERS: [usize; 7] = [4, 2, 6, 1, 5, 3, 7];

/// The twiddle tables every stage binds, for a transform of `2^log2m` points: the powers `w^t`,
/// `t < 2^(log2m - 1)` (`powers`, the table [`crate::arith::mersenne::twiddles_of`] makes), then the
/// tails' table of `2^b` entries, `b = tail_log2b(log2m)`. A tail's radix-8 pass whose top stage is
/// `S` (`S = b, b - 3, ...` while `S >= 4`; the inverse runs the same passes upwards) multiplies its
/// group `j < 2^(S - 3)` by `a^k` for each `k` of [`TAIL_POWERS`], `a = w^(j 2^(log2m - S))`; power `m`
/// of group `j` is entry `2^b - 2^S + m 2^(S - 3) + j`, so neighbouring invocations (neighbouring `j`)
/// read neighbouring entries, each pass's entries follow the next one's, and the entries before the
/// last pass's are unused. `neg` negates an entry: past the half turn, `w^(t + 2^(log2m - 1)) = -w^t`,
/// stored with its sign.
pub fn tail_twiddles<T: Copy>(powers: &[T], log2m: u32, neg: impl Fn(T) -> T) -> Vec<T> {
    let b = tail_log2b(log2m);
    let half = powers.len();
    assert_eq!(
        half,
        1 << (log2m - 1),
        "the powers of a 2^{log2m}-point transform"
    );
    let pow = |e: usize| {
        if e < half {
            powers[e]
        } else {
            neg(powers[e - half])
        }
    };
    let mut out = powers.to_vec();
    out.resize(half + (1 << b), powers[0]);
    let mut s = b;
    while s >= 4 {
        let q8 = 1usize << (s - 3);
        for (m, &k) in TAIL_POWERS.iter().enumerate() {
            for j in 0..q8 {
                out[half + (1 << b) - (1 << s) + m * q8 + j] = pow(k * (j << (log2m - s)));
            }
        }
        s -= 3;
    }
    out
}

/// The twiddle table of the head pass `(lo, m)` (one of [`head_passes`]) of a transform of
/// `2^log2m` points, from its `powers` (`w^t`, `t < 2^(log2m - 1)`): for each stage `s` from 1 to
/// `m`, the twiddles `w^(j 2^(log2m - lo - s))` of `j = jr 2^lo + c` for `jr < 2^(s - 1)` and every
/// column `c < 2^lo`, so stage `s`'s twiddle `j` is entry `(2^(s - 1) - 1) 2^lo + j`. Neighbouring
/// invocations, at neighbouring columns, read neighbouring entries; in `powers` they lie
/// `2^(log2m - lo - s)` apart, a cache line each. `(2^m - 1) 2^lo` entries, fewer than `2^(lo + m)`.
///
/// The engine builds them for every pass but the first. The first (`lo + m = log2m`) reads `powers`
/// itself, the start of the tails' table: its stage `s` reads entries only `2^(m - s)` apart, and
/// its own table would be twice the bytes (on an RTX 4070 Laptop it made `Stage::DifLoad` slower
/// from `2^19` points up, and `Stage::DifLoad24` slower at 72,000,007: 242 to 264 µs with the stages
/// 1 to `m - 2` dense, 281 µs with all). What helps instead is reading fewer of those twiddles: the
/// two-field first passes read one twiddle `a` of a radix-4 group and multiply out `a^2` and `a^3`
/// ([`DERIVE_POWERS_MIN_LOG2M`]).
pub fn head_twiddles<T: Copy>(powers: &[T], log2m: u32, lo: u32, m: u32) -> Vec<T> {
    assert_eq!(
        powers.len(),
        1 << (log2m - 1),
        "the powers of a 2^{log2m}-point transform"
    );
    assert!(
        m >= 1 && lo + m <= log2m,
        "pass ({lo}, {m}) of 2^{log2m} points"
    );
    let mut out = Vec::with_capacity(((1usize << m) - 1) << lo);
    for s in 1..=m {
        out.extend((0..1usize << (lo + s - 1)).map(|j| powers[j << (log2m - lo - s)]));
    }
    out
}

/// The most butterfly stages one [`Stage::Dif`] or [`Stage::Dit`] pass runs. A pass's tile is
/// `2^m` rows of `2^(TAIL_LOG2B - m)` consecutive points, so `m <= 7` keeps every row at least 8
/// points: 128 bytes of GF(M61^2), 64 of GF(M31^2), whole memory transactions.
pub const HEAD_MAX_STAGES: u32 = 7;

/// The passes of the forward transform of `2^log2m` points before the tail, as `(lo, m)`: `m` stages
/// of half-size `2^(lo + m - 1)` down to `2^lo`, first pass first. They cover half-sizes `2^b` to
/// `2^(log2m - 1)` with `b = tail_log2b(log2m)` in as few passes of at most [`HEAD_MAX_STAGES`] stages
/// as possible, split as evenly as possible (larger passes first). The inverse transform after the
/// tail runs the same passes in reverse order. Empty when `log2m <= TAIL_LOG2B`.
pub fn head_passes(log2m: u32) -> Vec<(u32, u32)> {
    let b = tail_log2b(log2m);
    let stages = log2m - b;
    let passes = stages.div_ceil(HEAD_MAX_STAGES);
    let mut out = Vec::new();
    let mut top = log2m;
    for k in 0..passes {
        // The first `stages % passes` passes take one stage more.
        let m = stages / passes + u32::from(k < stages % passes);
        out.push((top - m, m));
        top -= m;
    }
    debug_assert_eq!(top, b);
    out
}

/// What the stages need from the device in `mode`: `SHADER_INT64` for [`Int64Mode::Native`], nothing
/// for [`Int64Mode::Emulated`].
pub fn requires(mode: Int64Mode) -> Caps {
    mode.requires()
}

/// The field helpers: GF(M31), GF(M61), their complex extensions, rotations. No bindings, so a probe
/// or another kernel can include them; they use `u64`, so the module must start with
/// `enable wgpu_int64;`.
pub const FIELD_WGSL: &str = "
const M31: u32 = 0x7fffffffu;
struct C31 { re: u32, im: u32 }
struct C61 { re: u64, im: u64 }

// A point as stored (re, then im), read or written in one access.
fn ld31(v: vec2<u32>) -> C31 { return C31(v.x, v.y); }
fn st31(c: C31) -> vec2<u32> { return vec2<u32>(c.re, c.im); }
fn ld61(v: vec2<u64>) -> C61 { return C61(v.x, v.y); }
fn st61(c: C61) -> vec2<u64> { return vec2<u64>(c.re, c.im); }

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

// GF(M61): values in 0..M61 as u64. WGSL has no 64 x 64 -> 128 multiply: four 32 x 32 products of the
// halves, with 2^61 = 1 and 2^64 = 8 (mod M61). The high half of p00 joins the middle products, so
// a b = p11 2^64 + mid 2^32 + (p00 mod 2^32), and mid 2^32 = (mid >> 29) 2^61 + (mid mod 2^29) 2^32:
// s = 8 p11 + (mid >> 29) + ((mid mod 2^29) 2^32 | p00 mod 2^32), the last term two halves side by side
// (no add, and no reduction of p00). mul61 takes a, b < 2^62 (a sum of two values, unreduced): then
// a1, b1 < 2^30, 8 p11 < 2^63, mid < 2^63 + 2^32, and s < 2^63 + 2^35 + 2^61 < 2^64; red61 of any u64
// is below M61 (s & M61 + s >> 61 < 2^61 + 8 < 2 M61). The same holds for a < 2^63 when b < 2^61
// (a1 < 2^31, b1 < 2^29: 8 p11 < 2^63, mid < 2^63 + 2^61 + 2^32, s < 2^63 + 2^35 + 2^61); lcmul61 uses
// that. lmul61 stops at the fold, at most M61 + 7: the complex products combine their three in two
// reductions, where each product's own conditional subtraction (a 64-bit compare and select) costs
// about as much as the rest of the reduction.
fn m61() -> u64 { return (u64(1u) << 61u) - u64(1u); }
fn red61(s: u64) -> u64 { let m = m61(); let t = (s & m) + (s >> 61u); return select(t, t - m, t >= m); }
// add61 takes reduced values (every helper here returns them): a + b < 2 M61, one conditional subtraction.
fn add61(a: u64, b: u64) -> u64 { let s = a + b; return select(s, s - m61(), s >= m61()); }
fn sub61(a: u64, b: u64) -> u64 { return select(a - b, a + m61() - b, a < b); }
// The lazy forms the radix-4 and radix-8 butterflies use (see BUTTERFLY_WGSL): no reduction, so each caller states
// the bound of what it passes and gets. ladd61: a + b. lsubm61: a + M - b, for b <= M. lsub2m61:
// a + 2 M - b, for b <= 2 M. lneg2m61: 2 M - a, for a <= 2 M. lfold61: any u64 to at most M + 7, the
// same value mod M. Every result below 2^64 when the operands are below the bounds the callers state.
fn ladd61(a: u64, b: u64) -> u64 { return a + b; }
fn lsubm61(a: u64, b: u64) -> u64 { return a + m61() - b; }
fn lsub2m61(a: u64, b: u64) -> u64 { return a + m61() + m61() - b; }
fn lneg2m61(a: u64) -> u64 { return m61() + m61() - a; }
fn lfold61(a: u64) -> u64 { return (a & m61()) + (a >> 61u); }
// The radix-8 butterflies' wider forms: lsub4m61, a + 4 M - b for b <= 4 M; lneg4m61, 4 M - a for
// a <= 4 M (4 M = 2^63 - 4).
fn lsub4m61(a: u64, b: u64) -> u64 { return a + ((u64(1u) << 63u) - u64(4u)) - b; }
fn lneg4m61(a: u64) -> u64 { return ((u64(1u) << 63u) - u64(4u)) - a; }
fn lmul61(a: u64, b: u64) -> u64 {
    let low = u64(0xffffffffu);
    let a0 = a & low;
    let a1 = a >> 32u;
    let b0 = b & low;
    let b1 = b >> 32u;
    let p00 = a0 * b0;
    let mid = a0 * b1 + a1 * b0 + (p00 >> 32u);
    let p11 = a1 * b1;
    let s = (p11 << 3u) + (mid >> 29u) + (((mid & u64(0x1fffffffu)) << 32u) | (p00 & low));
    return lfold61(s);
}
fn mul61(a: u64, b: u64) -> u64 { let t = lmul61(a, b); return select(t, t - m61(), t >= m61()); }
fn shl61(a: u64, k: u32) -> u64 {
    if (k == 0u) { return a; }
    return ((a << k) & m61()) | (a >> (61u - k));
}
fn cadd61(a: C61, b: C61) -> C61 { return C61(add61(a.re, b.re), add61(a.im, b.im)); }
fn csub61(a: C61, b: C61) -> C61 { return C61(sub61(a.re, b.re), sub61(a.im, b.im)); }
// Three products, not four: re = a.re b.re - a.im b.im, im = (a.re + a.im)(b.re + b.im) - a.re b.re -
// a.im b.im. The parts of a and b must be reduced (below M61, as every helper here returns them), so
// the sums are below 2^62 (see mul61). With M = M61, rr, ii and k are each at most M + 7 (lmul61), so
// rr + 2 M - ii < 3 M + 8 < 2^63 and k + 4 M - (rr + ii) < 5 M + 8 < 2^64, neither below zero, and red61
// of each is reduced: the values are the same.
fn cmul61(a: C61, b: C61) -> C61 {
    let rr = lmul61(a.re, b.re);
    let ii = lmul61(a.im, b.im);
    let k = lmul61(a.re + a.im, b.re + b.im);
    return C61(red61(lsub2m61(rr, ii)), red61(lsub4m61(k, rr + ii)));
}
// a^2 = (re + im)(re - im) + 2 re im i, with unreduced operands: re + im and re + M - im are below
// 2 M, as is 2 re, so every product's operands are below 2^62 (see mul61), and mul61 reduces. The
// values are the same as with reduced sums and a doubling rotation, with no reductions before the
// products.
fn csq61(a: C61) -> C61 { return C61(mul61(ladd61(a.re, a.im), lsubm61(a.re, a.im)), mul61(ladd61(a.re, a.re), a.im)); }
// Products by the twiddles the tails reach without a table, with no field products: a i = -im + re i
// and a (-i) = im - re i (the fourth roots (0, 1) and (0, M - 1)); a r and a r^-1 for the eighth root
// r = 2^k (1 + i), r^-1 = 2^k (1 - i), k = 15 in GF(M31^2) and 30 in GF(M61^2) (r^2 = 2^(2k + 1) i
// = i, as 2^q = 1): a (1 + i) = (re - im) + (re + im) i, then a rotation by k. Each gives the value
// cmul gives. csel(a, b, f) is b when f, else a.
fn cmuli31(a: C31) -> C31 { return C31(sub31(0u, a.im), a.re); }
fn cmulni31(a: C31) -> C31 { return C31(a.im, sub31(0u, a.re)); }
fn cmulr31(a: C31) -> C31 { return C31(shl31(sub31(a.re, a.im), 15u), shl31(add31(a.re, a.im), 15u)); }
fn cmulnr31(a: C31) -> C31 { return C31(shl31(add31(a.re, a.im), 15u), shl31(sub31(a.im, a.re), 15u)); }
fn csel31(a: C31, b: C31, f: bool) -> C31 { return C31(select(a.re, b.re, f), select(a.im, b.im, f)); }
fn cmuli61(a: C61) -> C61 { return C61(sub61(u64(0u), a.im), a.re); }
fn cmulni61(a: C61) -> C61 { return C61(a.im, sub61(u64(0u), a.re)); }
fn cmulr61(a: C61) -> C61 { return C61(shl61(sub61(a.re, a.im), 30u), shl61(add61(a.re, a.im), 30u)); }
fn cmulnr61(a: C61) -> C61 { return C61(shl61(add61(a.re, a.im), 30u), shl61(sub61(a.im, a.re), 30u)); }
fn csel61(a: C61, b: C61, f: bool) -> C61 { return C61(select(a.re, b.re, f), select(a.im, b.im, f)); }
// conj(a) = re - im i (the Frobenius map), and -a.
fn cconj31(a: C31) -> C31 { return C31(a.re, sub31(0u, a.im)); }
fn cneg31(a: C31) -> C31 { return C31(sub31(0u, a.re), sub31(0u, a.im)); }
fn cconj61(a: C61) -> C61 { return C61(a.re, sub61(u64(0u), a.im)); }
fn cneg61(a: C61) -> C61 { return C61(sub61(u64(0u), a.re), sub61(u64(0u), a.im)); }
";

/// The pointwise step of the packed transform for one pair of mirror frequencies, in both fields: twins
/// of `arith::mersenne::{pair_square, pair_mul}`. Only the field helpers, so the same text serves both
/// [`Int64Mode`]s.
fn pair_wgsl() -> String {
    let mut s = String::new();
    for q in ["31", "61"] {
        s.push_str(&format!(
            "
struct Pair{q} {{ lo: C{q}, hi: C{q} }}
// a = Z_j, c = Z_(m - j), w = the forward root to the power j. e = a + conj(c), d = a - conj(c);
// s = e^2 - w d^2, t = 2 e d; 4 W_j = s + t, 4 W_(m - j) = conj(s - t) (the 4 is undone with the
// weights). When j = m - j both are the same value.
fn pairsq{q}(a: C{q}, c: C{q}, w: C{q}) -> Pair{q} {{
    let cc = cconj{q}(c);
    let e = cadd{q}(a, cc);
    let d = csub{q}(a, cc);
    let s = csub{q}(csq{q}(e), cmul{q}(w, csq{q}(d)));
    let ed = cmul{q}(e, d);
    let t = cadd{q}(ed, ed);
    return Pair{q}(cadd{q}(s, t), cconj{q}(csub{q}(s, t)));
}}
// The product of x = (a, c) by y = (ay, cy): s = e_x e_y - w d_x d_y, t = e_x d_y + d_x e_y.
fn pairmul{q}(a: C{q}, c: C{q}, ay: C{q}, cy: C{q}, w: C{q}) -> Pair{q} {{
    let cc = cconj{q}(c);
    let e = cadd{q}(a, cc);
    let d = csub{q}(a, cc);
    let ccy = cconj{q}(cy);
    let ey = cadd{q}(ay, ccy);
    let dy = csub{q}(ay, ccy);
    let s = csub{q}(cmul{q}(e, ey), cmul{q}(w, cmul{q}(d, dy)));
    let t = cadd{q}(cmul{q}(e, dy), cmul{q}(d, ey));
    return Pair{q}(cadd{q}(s, t), cconj{q}(csub{q}(s, t)));
}}
"
        ));
    }
    s
}

/// The parameter block, the word layout and weights, the CRT and the split (twins of
/// `Ibdwt::{start, bits, s, weight_shift, unweight_shift}`, `crt` and `split`). `n` is the number of
/// words, `ROWS 2^log2n` with `ROWS` a constant of the module, 1 or 3 ([`Stage::source_rows`] sets it,
/// `Ibdwt::rows`): a constant, not a field of the block, so the power-of-two form carries no test of
/// it; `log2n` is `log2` of the words in a row, as `Ibdwt::log2n`.
const ENGINE_WGSL: &str = "
const ROWS: u32 = 1u;
struct P { count: u32, n: u32, log2n: u32, log2h: u32, p: u32, e31: u32, e61: u32, crt_inv: u32, m: u32, lp: u32, rounds: u32, derive: u32 }
@group(0) @binding(0) var<uniform> prm: P;

struct HL { hi: i64, lo: i64 }
struct Split { d: i32, carry: i64 }

// Word j starts at bit ceil(j p / n) and has bits(j) bits. n = rows 2^log2n, with rows 1 or 3
// (ROWS): ceil(j p / n) = floor(floor((j p + n - 1) / 2^log2n) / rows).
fn start(j: u32) -> u64 {
    let t = (u64(j) * u64(prm.p) + u64(prm.n) - 1lu) >> prm.log2n;
    if (ROWS != 3u) { return t; }
    return t / 3lu;
}
fn bits(j: u32) -> u32 { return u32(start(j + 1u) - start(j)); }
// s_j = n start(j) - j p, in 0..n.
fn s_of(j: u32) -> u32 {
    var sn = start(j) << prm.log2n;
    if (ROWS == 3u) { sn = sn + (sn << 1u); }
    return u32(sn - u64(j) * u64(prm.p));
}
fn wshift(j: u32, q: u32, e: u32) -> u32 { return s_of(j) % q * e % q; }
// The inverse weight times 1/(2n): the inverse transform of n/2 points and the pairing's 4.
fn unshift(j: u32, q: u32, e: u32) -> u32 { return (2u * q - wshift(j, q, e) - (prm.log2n + 1u) % q) % q; }

// c = r31 (mod M31), c = r61 (mod M61), -(2^30 - 1) M61 <= c < 2^30 M61, as hi 2^61 + lo. Inputs: r31 < M31 and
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

/// [`FIELD_WGSL`] for [`Int64Mode::Emulated`]: the same functions on `W = vec2<u32>` (see
/// `kernel::wide_wgsl`, which must precede it), value for value.
const FIELD_WGSL_EMULATED: &str = "
const M31: u32 = 0x7fffffffu;
struct C31 { re: u32, im: u32 }
struct C61 { re: W, im: W }

// A point as stored (re, then im, each low word first), read or written in one access.
fn ld31(v: vec2<u32>) -> C31 { return C31(v.x, v.y); }
fn st31(c: C31) -> vec2<u32> { return vec2<u32>(c.re, c.im); }
fn ld61(v: vec4<u32>) -> C61 { return C61(v.xy, v.zw); }
fn st61(c: C61) -> vec4<u32> { return vec4<u32>(c.re, c.im); }

// GF(M31): as FIELD_WGSL. t < 2^62, so t >> 31 fits a u32.
fn add31(a: u32, b: u32) -> u32 { let s = a + b; return select(s, s - M31, s >= M31); }
fn sub31(a: u32, b: u32) -> u32 { return select(a - b, a + M31 - b, a < b); }
fn mul31(a: u32, b: u32) -> u32 {
    let t = wmul(a, b);
    let s = (t.x & M31) + ((t.x >> 31u) | (t.y << 1u));
    return select(s, s - M31, s >= M31);
}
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

// GF(M61) on W, as FIELD_WGSL on u64: the same four 32 x 32 products and folds, and the same bounds
// (a, b < 2^62, every sum below 2^64).
fn m61() -> W { return W(0xffffffffu, 0x1fffffffu); }
fn red61(s: W) -> W {
    let m = m61();
    let t = wadd(s & m, W(s.y >> 29u, 0u));
    return select(t, wsub(t, m), !wlt(t, m));
}
fn add61(a: W, b: W) -> W { let s = wadd(a, b); return select(s, wsub(s, m61()), !wlt(s, m61())); }
fn sub61(a: W, b: W) -> W { return select(wsub(a, b), wsub(wadd(a, m61()), b), wlt(a, b)); }
// The lazy forms of FIELD_WGSL, value for value.
fn ladd61(a: W, b: W) -> W { return wadd(a, b); }
fn lsubm61(a: W, b: W) -> W { return wsub(wadd(a, m61()), b); }
fn lsub2m61(a: W, b: W) -> W { return wsub(wadd(wadd(a, m61()), m61()), b); }
fn lneg2m61(a: W) -> W { return wsub(wadd(m61(), m61()), a); }
fn lfold61(a: W) -> W { return wadd(a & m61(), W(a.y >> 29u, 0u)); }
fn lsub4m61(a: W, b: W) -> W { return wsub(wadd(a, W(0xfffffffcu, 0x7fffffffu)), b); }
fn lneg4m61(a: W) -> W { return wsub(W(0xfffffffcu, 0x7fffffffu), a); }
fn lmul61(a: W, b: W) -> W {
    let p00 = wmul(a.x, b.x);
    let mid = wadd(wadd(wmul(a.x, b.y), wmul(a.y, b.x)), W(p00.y, 0u));
    let p11 = wmul(a.y, b.y);
    let s = wadd(wadd(wshl(p11, 3u), wshr(mid, 29u)), W(p00.x, mid.x & 0x1fffffffu));
    return lfold61(s);
}
fn mul61(a: W, b: W) -> W { let t = lmul61(a, b); return select(t, wsub(t, m61()), !wlt(t, m61())); }
fn shl61(a: W, k: u32) -> W {
    if (k == 0u) { return a; }
    return (wshl(a, k) & m61()) | wshr(a, 61u - k);
}
fn cadd61(a: C61, b: C61) -> C61 { return C61(add61(a.re, b.re), add61(a.im, b.im)); }
fn csub61(a: C61, b: C61) -> C61 { return C61(sub61(a.re, b.re), sub61(a.im, b.im)); }
fn cmul61(a: C61, b: C61) -> C61 {
    let rr = lmul61(a.re, b.re);
    let ii = lmul61(a.im, b.im);
    let k = lmul61(wadd(a.re, a.im), wadd(b.re, b.im));
    return C61(red61(lsub2m61(rr, ii)), red61(lsub4m61(k, wadd(rr, ii))));
}
fn csq61(a: C61) -> C61 { return C61(mul61(ladd61(a.re, a.im), lsubm61(a.re, a.im)), mul61(ladd61(a.re, a.re), a.im)); }
fn cmuli31(a: C31) -> C31 { return C31(sub31(0u, a.im), a.re); }
fn cmulni31(a: C31) -> C31 { return C31(a.im, sub31(0u, a.re)); }
fn cmulr31(a: C31) -> C31 { return C31(shl31(sub31(a.re, a.im), 15u), shl31(add31(a.re, a.im), 15u)); }
fn cmulnr31(a: C31) -> C31 { return C31(shl31(add31(a.re, a.im), 15u), shl31(sub31(a.im, a.re), 15u)); }
fn csel31(a: C31, b: C31, f: bool) -> C31 { return C31(select(a.re, b.re, f), select(a.im, b.im, f)); }
fn cmuli61(a: C61) -> C61 { return C61(sub61(W(0u, 0u), a.im), a.re); }
fn cmulni61(a: C61) -> C61 { return C61(a.im, sub61(W(0u, 0u), a.re)); }
fn cmulr61(a: C61) -> C61 { return C61(shl61(sub61(a.re, a.im), 30u), shl61(add61(a.re, a.im), 30u)); }
fn cmulnr61(a: C61) -> C61 { return C61(shl61(add61(a.re, a.im), 30u), shl61(sub61(a.im, a.re), 30u)); }
fn csel61(a: C61, b: C61, f: bool) -> C61 { return C61(select(a.re, b.re, f), select(a.im, b.im, f)); }
fn cconj31(a: C31) -> C31 { return C31(a.re, sub31(0u, a.im)); }
fn cneg31(a: C31) -> C31 { return C31(sub31(0u, a.re), sub31(0u, a.im)); }
fn cconj61(a: C61) -> C61 { return C61(a.re, sub61(W(0u, 0u), a.im)); }
fn cneg61(a: C61) -> C61 { return C61(sub61(W(0u, 0u), a.re), sub61(W(0u, 0u), a.im)); }
";

/// The radix-4 butterflies of the head passes' two-stage groups and the radix-8 ones of the tails'
/// three-stage groups, a pair of each and a product for each field, in both [`Int64Mode`]s: they use
/// only the helpers of [`FIELD_WGSL`] and [`FIELD_WGSL_EMULATED`].
///
/// `dif4_{q}(p0, p1, p2, p3, neg)` is the forward butterfly (outputs `y0 + y1`, `(y0 - y1)`, `(d + e)`
/// and `(d - e)` before their twiddles, with `y0 = p0 + p2`, `d = p0 - p2`, `y1 = p1 + p3`,
/// `e = i (p1 - p3)`, and `d` and `e` swapped in the last when `neg`): `a` is the first output and
/// `b`, `c`, `d` the operands of the three products, to be multiplied with `lcmul_{q}`.
/// `dit4_{q}(p0, bb, cc, dd, neg)` is the inverse one, from the products `bb = p1 w^2`, `cc = p2 w`,
/// `dd = p3 w^3`: its four outputs `a`, `b`, `c`, `d` go to the places of `p0` to `p3`.
/// `dif8_{q}(x0, .., x7)` is the forward eight-point butterfly of three stages with only the twiddles
/// r (an eighth root: r^2 = i, `cmulr`), i and i r inside; output `pm` goes to the place of `xm`,
/// after its product by `a^(0, 4, 2, 6, 1, 5, 3, 7)[m]` (none for `p0`). `dit8_{q}` is the inverse
/// one, with -i and r^-1, from the eight products: its outputs go to the places of its operands.
///
/// GF(M31) keeps every value reduced. GF(M61) does not: with `M` = 2^61 - 1 and every input reduced
/// (below `M`), the sums and differences below stay unreduced, `ladd61` and `lsubm61` giving values below
/// `2 M`, and `lsub2m61` and `ladd61` of those below `4 M` < 2^63. What `lcmul61` takes and what each
/// output is:
///
/// - `lcmul61(a, w)`: the parts of `a` below 2^63 (so below `4 M`), those of `w` below `M`. `mul61`
///   takes `a` below 2^63 when `b` is below 2^61 (its products: `a1 < 2^31`, `b1 < 2^29`, so
///   `p11 8 < 2^63` and the sum of its four terms is below `2^63 + 2^62 + 2^35`), which covers
///   `rr` and `ii`. The third product's operands are `lfold61(a.re + a.im)` (the sum is below 2^64,
///   its fold at most `M + 7` < 2^62) and `w.re + w.im` < 2^62, `mul61`'s own bound. The products are
///   `lmul61`'s, at most `M + 7` each, combined as `cmul61` does: `red61(rr + 2 M - ii)` and
///   `red61(k + 4 M - (rr + ii))`. Every output is reduced, as `cmul61`'s.
/// - `dif4_61`: `y0`, `y1`, `d` and `e` are below `2 M`; `a` is `red61` of a sum below `4 M`, so reduced;
///   `b`, `c` and `d` are below `4 M`.
/// - `dit4_61` takes reduced `p0`, `bb`, `cc`, `dd`: `ab`, `amb`, `s1`, `s2` and so `cd` and the part of
///   `z` that is `zs.im` are below `2 M`, `z.im = 2 M - zs.re` is at most `2 M`; every output is
///   `red61` of a value below `4 M`, so reduced.
/// - `dif8_61` takes reduced values: its first stage's sums are below `2 M` and its differences
///   reduced (`csub61`, then the reduced `cmulr61` and `cmuli61`); the second stage's sums and
///   differences of those are below `4 M` and `2 M`; `p0` is `red61` of a sum below `8 M`, `p1` to `p3`
///   `lfold61` of values below `8 M` (`lsub4m61`: `a + 4 M - b`), at most `M + 7`, and `p4` to `p7` below
///   `4 M`: all below 2^63, as `lcmul61` needs.
/// - `dit8_61` takes reduced values: below `2 M` after its first stage (with `-i` folded into the
///   difference), below `4 M` after its second; `r^-1` is applied to a `red61` of its operand, `-i` by
///   `lneg4m61` (`4 M - a`), and every output is `red61` of a value below `8 M` < 2^64, so reduced.
///
/// Reduced and unreduced values are the same mod `M`, and every output is reduced, so the words are
/// the ones the one-step-at-a-time butterflies give (`the_lazy_butterflies_agree_with_the_reduced_ones`
/// checks the bounds and the values over the extremes).
const BUTTERFLY_WGSL: &str = "
struct Q31 { a: C31, b: C31, c: C31, d: C31 }
struct Q61 { a: C61, b: C61, c: C61, d: C61 }

fn lcmul31(a: C31, w: C31) -> C31 { return cmul31(a, w); }
fn lcmul61(a: C61, w: C61) -> C61 {
    let rr = lmul61(a.re, w.re);
    let ii = lmul61(a.im, w.im);
    let k = lmul61(lfold61(ladd61(a.re, a.im)), ladd61(w.re, w.im));
    return C61(red61(lsub2m61(rr, ii)), red61(lsub4m61(k, ladd61(rr, ii))));
}

fn dif4_31(p0: C31, p1: C31, p2: C31, p3: C31, neg: bool) -> Q31 {
    let y0 = cadd31(p0, p2);
    let d = csub31(p0, p2);
    let y1 = cadd31(p1, p3);
    let e = cmuli31(csub31(p1, p3));
    return Q31(cadd31(y0, y1), csub31(y0, y1), cadd31(d, e), csub31(csel31(d, e, neg), csel31(e, d, neg)));
}
fn dif4_61(p0: C61, p1: C61, p2: C61, p3: C61, neg: bool) -> Q61 {
    let y0 = C61(ladd61(p0.re, p2.re), ladd61(p0.im, p2.im));
    let y1 = C61(ladd61(p1.re, p3.re), ladd61(p1.im, p3.im));
    let d = C61(lsubm61(p0.re, p2.re), lsubm61(p0.im, p2.im));
    // e = i (p1 - p3) = (p3.im - p1.im) + (p1.re - p3.re) i.
    let e = C61(lsubm61(p3.im, p1.im), lsubm61(p1.re, p3.re));
    let ds = csel61(d, e, neg);
    let es = csel61(e, d, neg);
    return Q61(
        C61(red61(ladd61(y0.re, y1.re)), red61(ladd61(y0.im, y1.im))),
        C61(lsub2m61(y0.re, y1.re), lsub2m61(y0.im, y1.im)),
        C61(ladd61(d.re, e.re), ladd61(d.im, e.im)),
        C61(lsub2m61(ds.re, es.re), lsub2m61(ds.im, es.im)));
}

struct E31 { p0: C31, p1: C31, p2: C31, p3: C31, p4: C31, p5: C31, p6: C31, p7: C31 }
struct E61 { p0: C61, p1: C61, p2: C61, p3: C61, p4: C61, p5: C61, p6: C61, p7: C61 }

fn cred31(a: C31) -> C31 { return a; }
fn cred61(a: C61) -> C61 { return C61(red61(a.re), red61(a.im)); }

fn dif8_31(x0: C31, x1: C31, x2: C31, x3: C31, x4: C31, x5: C31, x6: C31, x7: C31) -> E31 {
    let y0 = cadd31(x0, x4);
    let y1 = cadd31(x1, x5);
    let y2 = cadd31(x2, x6);
    let y3 = cadd31(x3, x7);
    let z0 = csub31(x0, x4);
    let z1 = cmulr31(csub31(x1, x5));
    let z2 = cmuli31(csub31(x2, x6));
    let z3 = cmuli31(cmulr31(csub31(x3, x7)));
    let u0 = cadd31(y0, y2);
    let u1 = cadd31(y1, y3);
    let u2 = csub31(y0, y2);
    let u3 = cmuli31(csub31(y1, y3));
    let v0 = cadd31(z0, z2);
    let v1 = cadd31(z1, z3);
    let v2 = csub31(z0, z2);
    let v3 = cmuli31(csub31(z1, z3));
    return E31(cadd31(u0, u1), csub31(u0, u1), cadd31(u2, u3), csub31(u2, u3),
               cadd31(v0, v1), csub31(v0, v1), cadd31(v2, v3), csub31(v2, v3));
}
fn dif8_61(x0: C61, x1: C61, x2: C61, x3: C61, x4: C61, x5: C61, x6: C61, x7: C61) -> E61 {
    // Stage s: the y below 2 M, the z reduced (so that the last four outputs stay below 4 M, as
    // lcmul61 needs).
    let y0 = C61(ladd61(x0.re, x4.re), ladd61(x0.im, x4.im));
    let y1 = C61(ladd61(x1.re, x5.re), ladd61(x1.im, x5.im));
    let y2 = C61(ladd61(x2.re, x6.re), ladd61(x2.im, x6.im));
    let y3 = C61(ladd61(x3.re, x7.re), ladd61(x3.im, x7.im));
    let z0 = csub61(x0, x4);
    let z1 = cmulr61(csub61(x1, x5));
    let z2 = cmuli61(csub61(x2, x6));
    let z3 = cmuli61(cmulr61(csub61(x3, x7)));
    // Stage s - 1: the u below 4 M, the v below 2 M.
    let u0 = C61(ladd61(y0.re, y2.re), ladd61(y0.im, y2.im));
    let u1 = C61(ladd61(y1.re, y3.re), ladd61(y1.im, y3.im));
    let u2 = C61(lsub2m61(y0.re, y2.re), lsub2m61(y0.im, y2.im));
    // i (y1 - y3) = (y3.im - y1.im) + (y1.re - y3.re) i.
    let u3 = C61(lsub2m61(y3.im, y1.im), lsub2m61(y1.re, y3.re));
    let v0 = C61(ladd61(z0.re, z2.re), ladd61(z0.im, z2.im));
    let v1 = C61(ladd61(z1.re, z3.re), ladd61(z1.im, z3.im));
    let v2 = C61(lsubm61(z0.re, z2.re), lsubm61(z0.im, z2.im));
    let v3 = C61(lsubm61(z3.im, z1.im), lsubm61(z1.re, z3.re));
    // Stage s - 2: the first reduced, the next three (below 8 M) folded to at most M + 7, the last
    // four below 4 M.
    return E61(
        C61(red61(ladd61(u0.re, u1.re)), red61(ladd61(u0.im, u1.im))),
        C61(lfold61(lsub4m61(u0.re, u1.re)), lfold61(lsub4m61(u0.im, u1.im))),
        C61(lfold61(ladd61(u2.re, u3.re)), lfold61(ladd61(u2.im, u3.im))),
        C61(lfold61(lsub4m61(u2.re, u3.re)), lfold61(lsub4m61(u2.im, u3.im))),
        C61(ladd61(v0.re, v1.re), ladd61(v0.im, v1.im)),
        C61(lsub2m61(v0.re, v1.re), lsub2m61(v0.im, v1.im)),
        C61(ladd61(v2.re, v3.re), ladd61(v2.im, v3.im)),
        C61(lsub2m61(v2.re, v3.re), lsub2m61(v2.im, v3.im)));
}

fn dit8_31(x0: C31, x1: C31, x2: C31, x3: C31, x4: C31, x5: C31, x6: C31, x7: C31) -> E31 {
    let c0 = cadd31(x0, x1);
    let c1 = csub31(x0, x1);
    let c2 = cadd31(x2, x3);
    let c3 = cmulni31(csub31(x2, x3));
    let c4 = cadd31(x4, x5);
    let c5 = csub31(x4, x5);
    let c6 = cadd31(x6, x7);
    let c7 = cmulni31(csub31(x6, x7));
    let d0 = cadd31(c0, c2);
    let d1 = cadd31(c1, c3);
    let d2 = csub31(c0, c2);
    let d3 = csub31(c1, c3);
    let g0 = cadd31(c4, c6);
    let g1 = cmulnr31(cadd31(c5, c7));
    let g2 = cmulni31(csub31(c4, c6));
    let g3 = cmulni31(cmulnr31(csub31(c5, c7)));
    return E31(cadd31(d0, g0), cadd31(d1, g1), cadd31(d2, g2), cadd31(d3, g3),
               csub31(d0, g0), csub31(d1, g1), csub31(d2, g2), csub31(d3, g3));
}
fn dit8_61(x0: C61, x1: C61, x2: C61, x3: C61, x4: C61, x5: C61, x6: C61, x7: C61) -> E61 {
    // Stage s - 2: below 2 M; -i c = c.im - c.re i, parts at most 2 M.
    let c0 = C61(ladd61(x0.re, x1.re), ladd61(x0.im, x1.im));
    let c1 = C61(lsubm61(x0.re, x1.re), lsubm61(x0.im, x1.im));
    let c2 = C61(ladd61(x2.re, x3.re), ladd61(x2.im, x3.im));
    let c3 = C61(lsubm61(x2.im, x3.im), lsubm61(x3.re, x2.re));
    let c4 = C61(ladd61(x4.re, x5.re), ladd61(x4.im, x5.im));
    let c5 = C61(lsubm61(x4.re, x5.re), lsubm61(x4.im, x5.im));
    let c6 = C61(ladd61(x6.re, x7.re), ladd61(x6.im, x7.im));
    let c7 = C61(lsubm61(x6.im, x7.im), lsubm61(x7.re, x6.re));
    // Stage s - 1: below 4 M.
    let d0 = C61(ladd61(c0.re, c2.re), ladd61(c0.im, c2.im));
    let d1 = C61(ladd61(c1.re, c3.re), ladd61(c1.im, c3.im));
    let d2 = C61(lsub2m61(c0.re, c2.re), lsub2m61(c0.im, c2.im));
    let d3 = C61(lsub2m61(c1.re, c3.re), lsub2m61(c1.im, c3.im));
    let h4 = C61(ladd61(c4.re, c6.re), ladd61(c4.im, c6.im));
    let h5 = C61(ladd61(c5.re, c7.re), ladd61(c5.im, c7.im));
    let h6 = C61(lsub2m61(c4.re, c6.re), lsub2m61(c4.im, c6.im));
    let h7 = C61(lsub2m61(c5.re, c7.re), lsub2m61(c5.im, c7.im));
    // Stage s: g0 below 4 M, g2 = -i h6 with parts at most 4 M, g1 and g3 reduced; every output
    // red61 of a value below 8 M.
    let g1 = cmulnr61(cred61(h5));
    let g2 = C61(h6.im, lneg4m61(h6.re));
    let g3 = cmulni61(cmulnr61(cred61(h7)));
    return E61(
        cred61(C61(ladd61(d0.re, h4.re), ladd61(d0.im, h4.im))),
        cred61(C61(ladd61(d1.re, g1.re), ladd61(d1.im, g1.im))),
        cred61(C61(ladd61(d2.re, g2.re), ladd61(d2.im, g2.im))),
        cred61(C61(ladd61(d3.re, g3.re), ladd61(d3.im, g3.im))),
        cred61(C61(lsub4m61(d0.re, h4.re), lsub4m61(d0.im, h4.im))),
        cred61(C61(lsubm61(d1.re, g1.re), lsubm61(d1.im, g1.im))),
        cred61(C61(lsub4m61(d2.re, g2.re), lsub4m61(d2.im, g2.im))),
        cred61(C61(lsubm61(d3.re, g3.re), lsubm61(d3.im, g3.im))));
}

fn dit4_31(p0: C31, bb: C31, cc: C31, dd: C31, neg: bool) -> Q31 {
    let ab = cadd31(p0, bb);
    let amb = csub31(p0, bb);
    let s1 = cadd31(cc, dd);
    let s2 = csub31(cc, dd);
    let cd = csel31(s1, s2, neg);
    let z = cmulni31(csel31(s2, s1, neg));
    return Q31(cadd31(ab, cd), cadd31(amb, z), csub31(ab, cd), csub31(amb, z));
}
fn dit4_61(p0: C61, bb: C61, cc: C61, dd: C61, neg: bool) -> Q61 {
    let ab = C61(ladd61(p0.re, bb.re), ladd61(p0.im, bb.im));
    let amb = C61(lsubm61(p0.re, bb.re), lsubm61(p0.im, bb.im));
    let s1 = C61(ladd61(cc.re, dd.re), ladd61(cc.im, dd.im));
    let s2 = C61(lsubm61(cc.re, dd.re), lsubm61(cc.im, dd.im));
    let cd = csel61(s1, s2, neg);
    let zs = csel61(s2, s1, neg);
    // z = -i zs = zs.im - zs.re i.
    let z = C61(zs.im, lneg2m61(zs.re));
    return Q61(
        C61(red61(ladd61(ab.re, cd.re)), red61(ladd61(ab.im, cd.im))),
        C61(red61(ladd61(amb.re, z.re)), red61(ladd61(amb.im, z.im))),
        C61(red61(lsub2m61(ab.re, cd.re)), red61(lsub2m61(ab.im, cd.im))),
        C61(red61(lsub2m61(amb.re, z.re)), red61(lsub2m61(amb.im, z.im))));
}
";

/// `ENGINE_WGSL` for [`Int64Mode::Emulated`]: `HL` and the carry are signed `W`.
const ENGINE_WGSL_EMULATED: &str = "
const ROWS: u32 = 1u;
struct P { count: u32, n: u32, log2n: u32, log2h: u32, p: u32, e31: u32, e61: u32, crt_inv: u32, m: u32, lp: u32, rounds: u32, derive: u32 }
@group(0) @binding(0) var<uniform> prm: P;

struct HL { hi: W, lo: W }
struct Split { d: i32, carry: W }

// start(j) <= p < 2^32, so it is returned as a u32; j p is formed in W. With three rows the shifted
// j p + n - 1 is at most 3 p + 2 (j <= n), below 2^32 for every p the transform takes (at most
// 427,819,008: `the_three_row_exponents_keep_start_in_a_u32` checks), so it fits a u32 before its
// division by 3.
fn start(j: u32) -> u32 {
    let t = wshr(wadd(wmul(j, prm.p), W(prm.n - 1u, 0u)), prm.log2n).x;
    if (ROWS != 3u) { return t; }
    return t / 3u;
}
fn bits(j: u32) -> u32 { return start(j + 1u) - start(j); }
fn s_of(j: u32) -> u32 {
    var sn = wshl(W(start(j), 0u), prm.log2n);
    if (ROWS == 3u) { sn = wadd(sn, wshl(sn, 1u)); }
    return wsub(sn, wmul(j, prm.p)).x;
}
fn wshift(j: u32, q: u32, e: u32) -> u32 { return s_of(j) % q * e % q; }
// The inverse weight times 1/(2n): the inverse transform of n/2 points and the pairing's 4.
fn unshift(j: u32, q: u32, e: u32) -> u32 { return (2u * q - wshift(j, q, e) - (prm.log2n + 1u) % q) % q; }

// As ENGINE_WGSL's crt, with r61 >> 31 < 2^31 formed from the two words.
fn crt(r31: u32, r61: W) -> HL {
    let s = (r61.x & M31) + ((r61.x >> 31u) | (r61.y << 1u));
    let r61_31 = select(s, s - M31, s >= M31);
    let k = mul31(sub31(r31, r61_31), prm.crt_inv);
    if (k >= (1u << 30u)) {
        return HL(wfromi(i32(k) - i32(M31)), wadd(wsub(r61, W(k, 0u)), W(M31, 0u)));
    }
    return HL(W(k, 0u), wsub(r61, W(k, 0u)));
}

// As ENGINE_WGSL's split. low < 2^b, so d = low or low - 2^b fits an i32.
fn split(hi: W, lo: W, b: u32) -> Split {
    let one = W(1u, 0u);
    let low = lo & wsub(wshl(one, b), one);
    var d = low;
    if (!wlt(low, wshl(one, b - 1u))) { d = wsub(low, wshl(one, b)); }
    return Split(i32(d.x), wadd(wshl(hi, 61u - b), wsar(wsub(lo, d), b)));
}
";

/// The field helpers in `mode`'s form, with what they need before them: [`FIELD_WGSL`] after
/// `enable wgpu_int64;`, or its twin on pairs of `u32` after the wide-word helpers. A GF(M61) value
/// is a `u64` in the first and a `W` (`vec2<u32>`, low word first) in the second; the functions and
/// their values are the same.
pub fn field_wgsl(mode: Int64Mode) -> String {
    match mode {
        Int64Mode::Native => format!("{ENABLE_INT64}{FIELD_WGSL}{BUTTERFLY_WGSL}"),
        Int64Mode::Emulated => format!("{}{FIELD_WGSL_EMULATED}{BUTTERFLY_WGSL}", wide_wgsl()),
    }
}

/// The module prefix of every stage in `mode`: directives, then the field and engine helpers.
fn prefix(mode: Int64Mode) -> String {
    let engine = match mode {
        Int64Mode::Native => ENGINE_WGSL,
        Int64Mode::Emulated => ENGINE_WGSL_EMULATED,
    };
    format!(
        "{}{}{engine}{}",
        field_wgsl(mode),
        pair_wgsl(),
        row_wgsl(mode)
    )
}

/// The constants of the three-row transform ([`Stage::source_rows`]), which the stages that run it
/// use and the others carry unused: the cube root of unity `c` of each field
/// ([`Mersenne::cube_root_of_unity`]) and `fw{q}(e) = c^e`, the row's twiddle scale and the forward
/// 3-point DFT's weights, `bw{q}(e) = c^e / 3`, the inverse DFT's (the `1/3` of the scale
/// [`crate::arith::mersenne`] describes is in it).
fn row_wgsl(mode: Int64Mode) -> String {
    let one = |f: Mersenne| -> [[u64; 3]; 2] {
        let c = f.cube_root_of_unity();
        let c2 = f.mul(c, c);
        let third = f.inv(3);
        [[1, c, c2], [third, f.mul(c, third), f.mul(c2, third)]]
    };
    let lit = |v: u64, wide: bool| match (wide, mode) {
        (false, _) => format!("{v}u"),
        (true, Int64Mode::Native) => format!("{v}lu"),
        (true, Int64Mode::Emulated) => format!("W({}u, {}u)", v as u32, (v >> 32) as u32),
    };
    let mut out = String::new();
    for (q, f, wide) in [("31", M31, false), ("61", M61, true)] {
        let ty = if !wide {
            "u32"
        } else if mode == Int64Mode::Native {
            "u64"
        } else {
            "W"
        };
        let [fw, bw] = one(f);
        for (name, v) in [("fw", fw), ("bw", bw)] {
            out.push_str(&format!(
                "
fn {name}{q}(e: u32) -> {ty} {{ return select(select({a}, {b}, e == 1u), {c}, e == 2u); }}",
                a = lit(v[0], wide),
                b = lit(v[1], wide),
                c = lit(v[2], wide),
            ));
        }
    }
    out
}

/// The WGSL type of one GF(M61) value in `mode`.
fn word61(mode: Int64Mode) -> &'static str {
    match mode {
        Int64Mode::Native => "u64",
        Int64Mode::Emulated => "W",
    }
}

/// The WGSL type of one GF(M31^2) point in a storage array (re, then im), read and written whole
/// (`ld31`, `st31`): one 8-byte access a point instead of two 4-byte ones.
fn point31() -> &'static str {
    "vec2<u32>"
}

/// The WGSL type of one GF(M61^2) point in a storage array in `mode` (re, then im, each low word
/// first), read and written whole (`ld61`, `st61`): one 16-byte access a point instead of two 8-byte
/// ones. The bytes are those of two `word61` values, so the buffers are laid out as before.
fn point61(mode: Int64Mode) -> &'static str {
    match mode {
        Int64Mode::Native => "vec2<u64>",
        Int64Mode::Emulated => "vec4<u32>",
    }
}

/// The parameter block's size in bytes (`P` in the shaders: twelve `u32`).
pub const PARAM_BYTES: u64 = 48;

/// One stage of the engine. The transform stages work in both fields in one dispatch: the first half
/// of the workgroups in GF(M31^2), the second half in GF(M61^2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Words to both fields, weighted: word `j` to element `j` of each vector (point `j / 2`, its real
    /// part for even `j`, imaginary for odd). `count = n`. Bindings: `words` (read), `f31`, `f61`.
    Load,
    /// [`Stage::Load`] of three rows of at least [`DFT3_CARRY_WORDS`] words each, with the previous
    /// squaring's [`Stage::Carry2`] folded in, as [`Stage::DifLoad`] folds it for one row: a workgroup
    /// takes that many words of each row at the same place into workgroup memory, one invocation per
    /// chunk of them settles the carry out of the previous chunk into the chunk's first words, as
    /// `Carry2` would (setting the flag if it runs past the chunk), and then each invocation weighs its
    /// column's three words and runs the forward 3-point DFT across them, as `Load` would. It neither
    /// writes the settled words back nor clears the carries: the [`Stage::Dft3Carry`] that ends the
    /// squaring overwrites both. Grid and parameters as `Dft3Carry`. Bindings: `words` (read),
    /// `carries` (read), `flag`, `f31`, `f61`.
    LoadCarry,
    /// One pass of the forward transform of `m = 2^lp` points before the tail ([`head_passes`]), in
    /// workgroup memory: the `m` decimation-in-frequency stages of half-size `2^(lo + m - 1)` down to
    /// `2^lo` only combine points that agree outside index bits `lo..lo + m`, so each workgroup loads a
    /// tile of `2^m` rows (stride `2^lo`) of `2^(TAIL_LOG2B - m)` consecutive points, runs the `m`
    /// stages, and writes it back. `lo` travels in `log2h`, `m` in `m`; `count = 2^lp / 2^TAIL_LOG2B`
    /// tiles per field, so `2 count` workgroups, the first `count` in GF(M31^2). Needs `lp >
    /// TAIL_LOG2B`. Bindings: `data31`, `tab31` (read), `data61`, `tab61` (read).
    Dif,
    /// The first [`Stage::Dif`] pass of a squaring, with [`Stage::Load`] and the previous squaring's
    /// [`Stage::Carry2`] folded in: its tile comes from the words, not from `data`, in two steps.
    /// First every word is weighted into the field as it stands, as `Load` would. Then one invocation
    /// per chunk of the tile (a row holds whole chunks) takes the carry out of the previous chunk, as
    /// `Carry2` would (setting the flag if it runs past the chunk), and weighs again only the words
    /// that carry changed. It neither writes the settled words back nor clears the carries: the
    /// [`Stage::Carry1`] that ends the squaring overwrites both. Needs a multiple of [`CARRY_CHUNK`]
    /// words. Grid and parameters as `Dif`. Bindings: `words` (read), `carries` (read), `flag`, then
    /// `Dif`'s.
    DifLoad,
    /// [`Stage::DifLoad`] with both fields' tiles in workgroup memory at once ([`TWO_FIELD_TILE_BYTES`],
    /// 24 KiB) and [`TWO_FIELD_WORKGROUP`] (512) invocations, half in each field: one workgroup a tile
    /// reads each word once for both fields and settles each chunk's carry once, where `DifLoad`'s
    /// two workgroups do both twice, and the two fields' passes run in parallel. Needs those device
    /// limits, above WebGPU's defaults. `count` tiles, one workgroup each (half `DifLoad`'s grid);
    /// parameters and bindings as `DifLoad`.
    DifLoad24,
    /// The rest of the forward transform, the pointwise square and the start of the inverse transform,
    /// in workgroup memory, on blocks of `2^log2b` consecutive points ([`tail_log2b`], in `log2h`).
    /// After the forward stages, block `g` holds the frequencies `j = bitrev(g) (mod nb)`, `nb =
    /// 2^(lp - log2b)` blocks, and their mirrors `m - j` lie in the block of `bitrev(-bitrev(g) mod
    /// nb)`. So workgroup `w` loads two blocks: for `w >= 1` those of `r = w` and `r = nb - w`, whose
    /// elements pair `e` with `2^log2b - 1 - e`; for `w = 0` those of `r = 0` and `r = nb / 2`, each
    /// paired with itself; when `nb = 1`, only the one block. It runs the decimation-in-frequency
    /// stages of half-size `2^(log2b - 1)` down to 1 on both, the pair step (`pairsq`) on every pair,
    /// the decimation-in-time stages of half-size 1 up to `2^(log2b - 1)`, and writes both back. `count
    /// = max(nb / 2, 1)` workgroups per field, the first `count` in GF(M31^2). Bindings: `data31`,
    /// `fwd31` (read), `inv31` (read), `data61`, `fwd61` (read), `inv61` (read).
    Tail,
    /// One pass of the inverse transform after the tail: the `m` decimation-in-time stages of
    /// half-size `2^lo` up to `2^(lo + m - 1)`, tiled as `Dif`. As `Dif`.
    Dit,
    /// The end of a forward transform only: [`Stage::Tail`]'s decimation-in-frequency stages, and the
    /// blocks written back, with no pair step and no inverse stages. Prepares the second operand of a
    /// multiply. Grid and parameters as `Tail`. Bindings: `data31`, `fwd31` (read), `data61`, `fwd61`
    /// (read).
    TailFwd,
    /// [`Stage::Tail`] with the pair step for a product (`pairmul`) against `other`, a vector a
    /// `TailFwd` pass left fully forward-transformed (same bit-reversed order). Grid and parameters
    /// as `Tail`. Bindings: `Tail`'s, then `other31` (read), `other61` (read): eight storage buffers,
    /// the default per-stage limit.
    TailMul,
    /// Unweight, CRT and carry pass 1, per chunk. `count = chunks`. Bindings: `f31` (read), `f61`
    /// (read), `words`, `carries`.
    Carry1,
    /// The last [`Stage::Dit`] pass of a squaring (the pass at the top of the transform) with
    /// [`Stage::Carry1`] folded in, both fields in one workgroup: the GF(M31^2) pass runs in the tile
    /// and each invocation below `2^TAIL_LOG2B / 8` keeps the 8 points of one carry chunk in
    /// registers, then the GF(M61^2) pass runs in the tile, then those invocations run carry pass 1 of
    /// their chunk from both. Neither field is written back. `count` tiles, one workgroup each (half
    /// `Dit`'s grid); parameters as `Dit`. Needs a multiple of [`CARRY_CHUNK`] words. Bindings:
    /// `Dit`'s, then `words`, `carries`. The engine runs it where the device does not allow
    /// [`Stage::DitCarry24`] and the transform has enough tiles to fill the GPU.
    DitCarry,
    /// [`Stage::DitCarry`] with both tiles in workgroup memory at once
    /// ([`DIT_CARRY24_BYTES`], 24 KiB and 4 bytes) and [`TWO_FIELD_WORKGROUP`] (512) invocations,
    /// half in each field, so the two fields' passes run in parallel, then carry pass 1 on all of
    /// them, four a chunk. Needs those device limits, above WebGPU's defaults. Grid, parameters and bindings as
    /// `DitCarry`.
    DitCarry24,
    /// The inverse 3-point DFT across the three rows of a transform of `3 * 2^lp` points
    /// ([`Stage::source_rows`] with 3 rows), both fields, in place on `f31` and `f61`: the output of
    /// row `i` from the three rows' words at the same place, with the weights of the column's
    /// points (their index mod 3 is `(R i + r) mod 3`, `R = 2^lp`) and the `1/3` of the scale. The
    /// forward one is in [`Stage::Load`]. `count = 2 * 2R` invocations, a word of a row each, the first
    /// `2R` in GF(M31^2). Bindings: `f31`, `f61`.
    Dft3,
    /// [`Stage::Dft3`] and [`Stage::Carry1`] in one pass, for three rows of at least
    /// [`DFT3_CARRY_WORDS`] words each: a workgroup takes that many words of each row at the same
    /// place (coalesced reads of both fields), runs the inverse 3-point DFT on them into workgroup
    /// memory (nothing is written back), and then each of its invocations runs carry pass 1 of one
    /// chunk of those words, as `Carry1` does. `count = groups` workgroups, [`DFT3_CARRY_WORKGROUP`]
    /// invocations each. Bindings as `Carry1`: `f31` (read), `f61` (read), `words`, `carries`.
    Dft3Carry,
    /// Carry pass 2, per chunk; sets `flag[0]` when a carry runs past its chunk, and zeroes the carry
    /// it took, so the words are settled and the carries all zero after it. `count = chunks`.
    /// Bindings: `words`, `carries`, `flag`.
    Carry2,
}

impl Stage {
    /// Every stage: those one squaring uses, in the order it first uses them, then the two only a
    /// multiply uses.
    pub const ALL: [Stage; 15] = [
        Stage::Load,
        Stage::LoadCarry,
        Stage::DifLoad,
        Stage::DifLoad24,
        Stage::Dif,
        Stage::Tail,
        Stage::Dit,
        Stage::DitCarry,
        Stage::DitCarry24,
        Stage::Carry1,
        Stage::Carry2,
        Stage::TailFwd,
        Stage::TailMul,
        Stage::Dft3,
        Stage::Dft3Carry,
    ];

    /// A short name for labels and messages.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Load => "mersenne load",
            Stage::LoadCarry => "mersenne load carry",
            Stage::Dif => "mersenne dif",
            Stage::DifLoad => "mersenne dif load",
            Stage::DifLoad24 => "mersenne dif load 24k",
            Stage::Tail => "mersenne tail",
            Stage::Dit => "mersenne dit",
            Stage::DitCarry => "mersenne dit carry",
            Stage::DitCarry24 => "mersenne dit carry 24k",
            Stage::Carry1 => "mersenne carry1",
            Stage::Carry2 => "mersenne carry2",
            Stage::Dft3 => "mersenne dft3",
            Stage::Dft3Carry => "mersenne dft3 carry",
            Stage::TailFwd => "mersenne tail forward",
            Stage::TailMul => "mersenne tail multiply",
        }
    }

    /// Whether the stage reads its workgroup memory only after writing it: true for the tile stages
    /// ([`Stage::Dif`], [`Stage::DifLoad`], [`Stage::Dit`] and the three tails), whose first loop
    /// stores every tile element they later read. A runner may then skip the zero-fill WGSL otherwise
    /// requires.
    pub fn writes_workgroup_memory_first(self) -> bool {
        matches!(
            self,
            Stage::Dif
                | Stage::DifLoad
                | Stage::DifLoad24
                | Stage::Dit
                | Stage::DitCarry
                | Stage::DitCarry24
                | Stage::Dft3Carry
                | Stage::LoadCarry
                | Stage::Tail
                | Stage::TailFwd
                | Stage::TailMul
        )
    }

    /// The storage buffers bound after the parameters, in binding order.
    pub fn bindings(self) -> &'static [&'static str] {
        match self {
            Stage::Load => &["words", "f31", "f61"],
            Stage::LoadCarry => &["words", "carries", "flag", "f31", "f61"],
            Stage::Dif | Stage::Dit => &["data31", "tab31", "data61", "tab61"],
            Stage::DifLoad | Stage::DifLoad24 => &[
                "words", "carries", "flag", "data31", "tab31", "data61", "tab61",
            ],
            Stage::Tail => &["data31", "fwd31", "inv31", "data61", "fwd61", "inv61"],
            Stage::TailFwd => &["data31", "fwd31", "data61", "fwd61"],
            Stage::TailMul => &[
                "data31", "fwd31", "inv31", "data61", "fwd61", "inv61", "other31", "other61",
            ],
            Stage::DitCarry | Stage::DitCarry24 => {
                &["data31", "tab31", "data61", "tab61", "words", "carries"]
            }
            Stage::Carry1 | Stage::Dft3Carry => &["f31", "f61", "words", "carries"],
            Stage::Carry2 => &["words", "carries", "flag"],
            Stage::Dft3 => &["f31", "f61"],
        }
    }

    /// The complete shader source in `mode`, for words stored as `words`. In [`Int64Mode::Native`] it
    /// starts with `enable wgpu_int64;`; in [`Int64Mode::Emulated`] it uses no optional feature. Only
    /// the stages that touch the words (see the module docs) depend on `words`.
    pub fn source(self, mode: Int64Mode, words: WordWidth) -> String {
        self.source_rows(mode, words, 1)
    }

    /// [`Stage::source`] for words laid out in `rows` rows, `rows` 1 or 3: the transform of `n = rows
    /// 2^log2n` words, whose word boundaries and weights (`start`, `s_of`) the stages that touch the
    /// words compute for that `n`. `rows` is a constant of the source, so one row has the code it always
    /// had. The transform stages run one row only: a transform of three rows is the word layout of
    /// this and a 3-point DFT that is not in them yet.
    ///
    /// # Panics
    ///
    /// If `rows` is not 1 or 3.
    pub fn source_rows(self, mode: Int64Mode, words: WordWidth, rows: u32) -> String {
        assert!(matches!(rows, 1 | 3), "{rows} rows: the layout has 1 or 3");
        self.source_text(mode, words).replace(
            "const ROWS: u32 = 1u;",
            &format!("const ROWS: u32 = {rows}u;"),
        )
    }

    fn source_text(self, mode: Int64Mode, words: WordWidth) -> String {
        let w61 = word61(mode);
        let forms = Words::new(mode, words);
        let (decls, body) = match self {
            Stage::Load => (
                format!(
                    "@group(0) @binding(1) var<storage, read> words: array<{word}>;
@group(0) @binding(2) var<storage, read_write> f31: array<u32>;
@group(0) @binding(3) var<storage, read_write> f61: array<{w61}>;
{access}{weigh}",
                    word = forms.stored,
                    access = forms.access(),
                    weigh = forms.weigh(),
                ),
                load_body(&forms, &forms.read("j")),
            ),
            Stage::LoadCarry => return load_carry(&forms),
            Stage::Carry2 => carry2(&forms),
            Stage::Dft3 => dft3(mode),
            Stage::Carry1 if words != WordWidth::Narrow => wide_carry1(&forms),
            Stage::Dif => return head(Head::Dif, &forms),
            Stage::DifLoad => return head(Head::DifLoad, &forms),
            Stage::DifLoad24 => return dif_load24(&forms),
            Stage::Dit => return head(Head::Dit, &forms),
            Stage::DitCarry => return head(Head::DitCarry, &forms),
            Stage::DitCarry24 => return dit_carry24(&forms),
            Stage::Tail => return tail(Middle::Square, mode),
            Stage::TailFwd => return tail(Middle::None, mode),
            Stage::TailMul => return tail(Middle::Product, mode),
            Stage::Carry1 => carry1(mode),
            Stage::Dft3Carry => return dft3_carry(&forms),
        };
        format!(
            "{prefix}
{decls}

@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.y * (nwg.x * {WORKGROUP}u) + gid.x;
    if (i >= prm.count) {{ return; }}
{body}
}}
",
            prefix = prefix(mode)
        )
    }
}

/// [`ENGINE_WGSL`]'s `split` with the digit kept as an `i64`, for [`WordWidth::Wide`] words (at most
/// 44 bits, [`crate::arith::mersenne::max_bits`]).
const SPLIT_WIDE_WGSL: &str = "
struct SplitW { d: i64, carry: i64 }
// The balanced low `b` bits of hi 2^61 + lo and the carry. Wide words have 31 <= b <= 44 (max_bits),
// and |hi 2^61 + lo| < 2^91 (a coefficient, at most 2^90 by max_exponent, plus an incoming carry), so
// |d| <= 2^(b - 1) and the carry is below 2^(91 - b) <= 2^60: both fit an i64.
fn splitw(hi: i64, lo: i64, b: u32) -> SplitW {
    let one = i64(1);
    let low = lo & ((one << b) - one);
    var d = low;
    if (low >= (one << (b - 1u))) { d = low - (one << b); }
    return SplitW(d, (hi << (61u - b)) + ((lo - d) >> b));
}
";

/// [`SPLIT_WIDE_WGSL`] for [`Int64Mode::Emulated`]: the digit and the carry are signed `W`.
const SPLIT_WIDE_WGSL_EMULATED: &str = "
struct SplitW { d: W, carry: W }
// As SPLIT_WIDE_WGSL's splitw, in signed W: 31 <= b <= 44, |d| <= 2^(b - 1), |carry| < 2^60.
fn splitw(hi: W, lo: W, b: u32) -> SplitW {
    let one = W(1u, 0u);
    let low = lo & wsub(wshl(one, b), one);
    var d = low;
    if (!wlt(low, wshl(one, b - 1u))) { d = wsub(low, wshl(one, b)); }
    return SplitW(d, wadd(wshl(hi, 61u - b), wsar(wsub(lo, d), b)));
}
";

/// The five-byte words of [`WordWidth::Medium`]: word `j` has its low 32 bits at `words[j]` and its
/// top byte, sign included, in byte `j mod 4` of `words[n + j / 4]`.
///
/// The halves widen as `u64`: naga's SPIR-V for `i64(x)` of a `u32` sign-extends `x`.
const MEDIUM_WGSL: &str = "
fn join_word(low: u32, tops: u32, j: u32) -> i64 {
    let top = bitcast<u32>(extractBits(bitcast<i32>(tops), 8u * (j & 3u), 8u));
    return i64((u64(top) << 32u) | u64(low));
}
fn word_at(j: u32) -> i64 { return join_word(words[j], words[prm.n + (j >> 2u)], j); }
fn low_of(d: i64) -> u32 { return u32(u64(d)); }
fn top_of(d: i64) -> u32 { return u32(u64(d) >> 32u); }
fn with_top(tops: u32, d: i64, j: u32) -> u32 { return insertBits(tops, top_of(d), 8u * (j & 3u), 8u); }
";

/// [`MEDIUM_WGSL`] for [`Int64Mode::Emulated`].
const MEDIUM_WGSL_EMULATED: &str = "
fn join_word(low: u32, tops: u32, j: u32) -> W {
    return W(low, bitcast<u32>(extractBits(bitcast<i32>(tops), 8u * (j & 3u), 8u)));
}
fn word_at(j: u32) -> W { return join_word(words[j], words[prm.n + (j >> 2u)], j); }
fn low_of(d: W) -> u32 { return d.x; }
fn top_of(d: W) -> u32 { return d.y; }
fn with_top(tops: u32, d: W, j: u32) -> u32 { return insertBits(tops, top_of(d), 8u * (j & 3u), 8u); }
";

/// The WGSL forms of the words and carries in one [`Int64Mode`] and [`WordWidth`].
struct Words {
    mode: Int64Mode,
    width: WordWidth,
    /// A word in arithmetic: `i32`, `i64` or `W`.
    word: &'static str,
    /// An element of the `words` buffer: `word`, or `u32` for [`WordWidth::Medium`].
    stored: &'static str,
    /// A carry: `i64` or `W`.
    carry: &'static str,
    /// The carry zero.
    zero: &'static str,
}

impl Words {
    fn new(mode: Int64Mode, width: WordWidth) -> Words {
        let emulated = mode == Int64Mode::Emulated;
        let word = match (width, emulated) {
            (WordWidth::Narrow, _) => "i32",
            (_, false) => "i64",
            (_, true) => "W",
        };
        Words {
            mode,
            width,
            word,
            stored: if width == WordWidth::Medium {
                "u32"
            } else {
                word
            },
            carry: if emulated { "W" } else { "i64" },
            zero: if emulated { "W(0u, 0u)" } else { "i64(0)" },
        }
    }

    fn emulated(&self) -> bool {
        self.mode == Int64Mode::Emulated
    }

    /// The functions the expressions below call: nothing but for [`WordWidth::Medium`].
    fn access(&self) -> &'static str {
        match (self.width, self.emulated()) {
            (WordWidth::Medium, false) => MEDIUM_WGSL,
            (WordWidth::Medium, true) => MEDIUM_WGSL_EMULATED,
            _ => "",
        }
    }

    /// Word `j` of the buffer.
    fn read(&self, j: &str) -> String {
        match self.width {
            WordWidth::Medium => format!("word_at({j})"),
            _ => format!("words[{j}]"),
        }
    }

    /// Declares `d0` and `d1`, words `2 i` and `2 i + 1`: both words of point `i`.
    fn read_point(&self) -> &'static str {
        match self.width {
            WordWidth::Medium => {
                "let tops = words[prm.n + (i >> 1u)];
        let d0 = join_word(words[2u * i], tops, 2u * i);
        let d1 = join_word(words[2u * i + 1u], tops, 2u * i + 1u);"
            }
            _ => {
                "let d0 = words[2u * i];
        let d1 = words[2u * i + 1u];"
            }
        }
    }

    /// Declares what [`Words::write_next`] keeps between words.
    fn write_start(&self) -> &'static str {
        match self.width {
            WordWidth::Medium => "var tops = 0u;",
            _ => "",
        }
    }

    /// Stores `d` as word `j`, from an invocation that stores whole fours of words in order.
    fn write_next(&self, d: &str) -> String {
        match self.width {
            WordWidth::Medium => format!(
                "words[j] = low_of({d});
        tops = with_top(tops, {d}, j);
        if ((j & 3u) == 3u) {{ words[prm.n + (j >> 2u)] = tops; }}"
            ),
            _ => format!("words[j] = {d};"),
        }
    }

    /// Stores `d` over word `j`, from the one invocation that writes to its four words.
    fn write_over(&self, d: &str) -> String {
        match self.width {
            WordWidth::Medium => format!(
                "words[j] = low_of({d});
        words[prm.n + (j >> 2u)] = with_top(words[prm.n + (j >> 2u)], {d}, j);"
            ),
            _ => format!("words[j] = {d};"),
        }
    }

    /// Whether the carry variable `c` is nonzero.
    fn nonzero(&self, c: &str) -> String {
        if self.emulated() {
            format!("wnonzero({c})")
        } else {
            format!("{c} != i64(0)")
        }
    }

    /// The split of word `d` (a stored word) plus `carry` at word `j`: a `Split` or `SplitW` whose
    /// `d` is a stored word again and whose `carry` the next word takes.
    fn carried(&self, d: &str, j: &str) -> String {
        match (self.width, self.emulated()) {
            (WordWidth::Narrow, false) => format!("split(i64(0), i64({d}) + carry, bits({j}))"),
            (WordWidth::Narrow, true) => {
                format!("split(W(0u, 0u), wadd(wfromi({d}), carry), bits({j}))")
            }
            (_, false) => format!("splitw(i64(0), {d} + carry, bits({j}))"),
            (_, true) => format!("splitw(W(0u, 0u), wadd({d}, carry), bits({j}))"),
        }
    }

    /// `splitw` where words have more than 31 bits, else nothing (`split` is in the prefix).
    fn split(&self) -> &'static str {
        match (self.width, self.emulated()) {
            (WordWidth::Narrow, _) => "",
            (_, false) => SPLIT_WIDE_WGSL,
            (_, true) => SPLIT_WIDE_WGSL_EMULATED,
        }
    }

    /// `weigh31(d, j)` and `weigh61(d, j)`: balanced word `d` at position `j` as an element of
    /// GF(M31) and of GF(M61), times its weight.
    fn weigh(&self) -> String {
        let shifts = "
// Times the weight of word j: a rotation by wshift(j).
fn weigh31(d: WORD, j: u32) -> u32 { return shl31(residue31(d), wshift(j, 31u, prm.e31)); }
fn weigh61(d: WORD, j: u32) -> W61 { return shl61(residue61(d), wshift(j, 61u, prm.e61)); }
";
        let residues = match (self.width, self.emulated()) {
            (WordWidth::Narrow, false) => {
                "
// A balanced narrow word, |d| < 2^30, as an element of GF(M31) and of GF(M61).
fn residue31(d: i32) -> u32 { if (d < 0) { return M31 - u32(-d); } return u32(d); }
fn residue61(d: i32) -> u64 { if (d < 0) { return m61() - u64(u32(-d)); } return u64(u32(d)); }"
            }
            (WordWidth::Narrow, true) => {
                "
// As the native form: a balanced narrow word, |d| < 2^30, in GF(M31) and GF(M61).
fn residue31(d: i32) -> u32 { if (d < 0) { return M31 - u32(-d); } return u32(d); }
fn residue61(d: i32) -> W { if (d < 0) { return wsub(m61(), W(u32(-d), 0u)); } return W(u32(d), 0u); }"
            }
            (_, false) => {
                "
// A balanced wide word, |d| <= 2^43 (max_bits <= 44): u = |d| has (u >> 31) < 2^13, so
// (u & M31) + (u >> 31) < 2 M31 and one conditional subtraction gives u mod M31; u < M61 already.
fn residue31(d: i64) -> u32 {
    let u = u64(select(d, -d, d < i64(0)));
    let s = u32(u & u64(M31)) + u32(u >> 31u);
    let a = select(s, s - M31, s >= M31);
    return select(a, sub31(0u, a), d < i64(0));
}
fn residue61(d: i64) -> u64 {
    let u = u64(select(d, -d, d < i64(0)));
    return select(u, m61() - u, d < i64(0));
}"
            }
            (_, true) => {
                "
// As the native form, in signed W: |d| <= 2^43, so u = |d| has u.y < 2^12, (u >> 31) < 2^13 and
// (u & M31) + (u >> 31) < 2 M31: one conditional subtraction gives u mod M31; u < M61 already.
fn residue31(d: W) -> u32 {
    let neg = (d.y >> 31u) != 0u;
    let u = select(d, wsub(W(0u, 0u), d), neg);
    let s = (u.x & M31) + ((u.x >> 31u) | (u.y << 1u));
    let a = select(s, s - M31, s >= M31);
    return select(a, sub31(0u, a), neg);
}
fn residue61(d: W) -> W {
    let neg = (d.y >> 31u) != 0u;
    let u = select(d, wsub(W(0u, 0u), d), neg);
    return select(u, wsub(m61(), u), neg);
}"
            }
        };
        format!("{residues}{shifts}")
            .replace("WORD", self.word)
            .replace("W61", word61(self.mode))
    }
}

/// The three-row forms of [`Stage::Load`] and [`Stage::Dft3`] ([`Stage::source_rows`]): the 3-point DFT
/// across the rows is done by them, a word at a time (its weights are real constants, so the real
/// and imaginary parts of a point never mix and the word is the unit). Word `w` of a row is at
/// `row 2^(lp + 1) + w`, in the point `r = w / 2` of the row, whose index mod 3 is `(R i + r) mod 3`
/// for row `i` (`R = 2^lp`): the root of output row `j3` from input row `i` is `c^(j3 t)` with
/// `t = (R i + r) mod 3` forward, and `c^-(i t') / 3` inverse (`t' = (R j3 + r) mod 3`, `j3` the input
/// row, `i` the output row). `c^2 = -1 - c`, so each output is a sum of differences of the three
/// words and at most one product by `c` (`c / 3`, with the `1/3`, in the inverse):
///
/// - forward, with `x[m]` the word of the row whose `t` is `m` (`t` runs through 0, 1, 2 over the
///   rows, as `R` is a unit mod 3): output row 0 is `x[0] + x[1] + x[2]`, row 1 is
///   `(x[0] - x[2]) + c (x[1] - x[2])`, row 2 is `(x[0] - x[1]) + c (x[2] - x[1])`;
/// - inverse, with `x[k]` the word of row `k`, and output row `i`'s `t'` as above: `t' = 0` gives
///   `(x[0] + x[1] + x[2]) / 3`, `t' = 1` gives `((x[0] - x[1]) + c (x[2] - x[1])) / 3` and `t' = 2`
///   gives `((x[0] - x[2]) + c (x[1] - x[2])) / 3`.
///
/// This is the body of [`Stage::Load`]: one invocation a column word `w < 2 R`, loading the word of
/// each row, weighing it and writing the three outputs. With one row it is the plain
/// `f[i] = weigh(words[i], i)`, one invocation a word.
///
/// `word` is the WGSL expression for the stored word of row `k` at `j` (`words[j]` for `Load`).
fn load_body(w: &Words, word: &str) -> String {
    let ty61 = if w.emulated() { "W" } else { "u64" };
    // The outputs of one field: rows 0, 1 and 2 from the words `x{q}` (`kk` orders them by t).
    let mut sums = String::new();
    for q in ["31", "61"] {
        sums.push_str(&format!(
            "
    {{
        let a = add{q}(add{q}(x{q}[0], x{q}[1]), x{q}[2]);
        let b = add{q}(sub{q}(x{q}[kk[0]], x{q}[kk[2]]), mul{q}(sub{q}(x{q}[kk[1]], x{q}[kk[2]]), fw{q}(1u)));
        let c = add{q}(sub{q}(x{q}[kk[0]], x{q}[kk[1]]), mul{q}(sub{q}(x{q}[kk[2]], x{q}[kk[1]]), fw{q}(1u)));
        f{q}[i] = a;
        f{q}[step + i] = b;
        f{q}[2u * step + i] = c;
    }}"
        ));
    }
    format!(
        "    if (ROWS != 3u) {{
        let d = {one};
        f31[i] = weigh31(d, i);
        f61[i] = weigh61(d, i);
        return;
    }}
    let step = 2u << prm.lp;
    let t0 = ((1u << prm.lp) % 3u);
    let r = (i >> 1u) % 3u;
    // kk[m]: the row whose t is m (t = (t0 k + r) mod 3, and t0 is its own inverse mod 3).
    var kk: array<u32, 3>;
    for (var m = 0u; m < 3u; m = m + 1u) {{ kk[m] = ((m + 3u - r) % 3u * t0) % 3u; }}
    var x31: array<u32, 3>;
    var x61: array<{ty61}, 3>;
    for (var k = 0u; k < 3u; k = k + 1u) {{
        let j = k * step + i;
        let d = {word};
        x31[k] = weigh31(d, j);
        x61[k] = weigh61(d, j);
    }}{sums}",
        one = w.read("i"),
    )
}

/// [`Stage::LoadCarry`]: [`DFT3_CARRY_WORDS`] words of each row into workgroup memory, carry pass 2
/// of their chunks there (one invocation a chunk, as [`Stage::Carry2`] runs it), then
/// [`load_body`] from the tile. Each chunk of 16 words sits in 17 slots, as in [`Stage::Dft3Carry`], so
/// the chunk invocations, a chunk apart, fall in different banks.
fn load_carry(w: &Words) -> String {
    let l = DFT3_CARRY_WORDS;
    let chunk = CARRY_CHUNK as u32;
    let per_row = l / chunk;
    let chunks = 3 * per_row;
    let stride = chunk + 1;
    let body = load_body(w, "tw[slot_of(k, lid)]");
    format!(
        "{prefix}
@group(0) @binding(1) var<storage, read> words: array<{stored}>;
@group(0) @binding(2) var<storage, read> carries: array<{carry}>;
@group(0) @binding(3) var<storage, read_write> flag: array<u32>;
@group(0) @binding(4) var<storage, read_write> f31: array<u32>;
@group(0) @binding(5) var<storage, read_write> f61: array<{w61}>;
{split}{access}{weigh}
var<workgroup> tw: array<{word}, {slots}>;

// Where word `e` of row `o` of the group's words sits in the tile: chunk `{per_row} o + e / {chunk}`, {stride} slots each.
fn slot_of(o: u32, e: u32) -> u32 {{ return (o * {per_row}u + e / {chunk}u) * {stride}u + e % {chunk}u; }}

@compute @workgroup_size({DFT3_CARRY_WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let g = wid.y * nwg.x + wid.x;
    if (g >= prm.count) {{ return; }}
    let step = 2u << prm.lp;
    let w0 = g * {l}u;
    // 1: word w0 + lid of each row, as it stands.
    for (var k = 0u; k < 3u; k = k + 1u) {{ tw[slot_of(k, lid)] = {read}; }}
    workgroupBarrier();
    // 2: carry pass 2 of the previous squaring, as Stage::Carry2 runs it: one invocation a chunk
    // settles the carry out of the previous chunk into this chunk's first words, while it is
    // nonzero; the flag is set if it runs past the chunk. Each chunk's slots belong to its
    // invocation alone. The settled words are not written back: the next Dft3Carry overwrites them.
    if (lid < {chunks}u) {{
        let o = lid / {per_row}u;
        let e0 = (lid % {per_row}u) * {chunk}u;
        let j0 = o * step + w0 + e0;
        let all = (prm.n + {chunk}u - 1u) / {chunk}u;
        var carry = carries[(j0 / {chunk}u + all - 1u) % all];
        for (var k = 0u; k < {chunk}u && {nonzero}; k = k + 1u) {{
            let s = slot_of(o, e0 + k);
            let j = j0 + k;
            let sp = {carried};
            tw[s] = sp.d;
            carry = sp.carry;
        }}
        if ({nonzero}) {{ flag[0] = 1u; }}
    }}
    workgroupBarrier();
    // 3: the load of column word i from the tile, as Stage::Load.
    {{
    let i = w0 + lid;
{body}
    }}
}}
",
        prefix = prefix(w.mode),
        word = w.word,
        stored = w.stored,
        access = w.access(),
        read = w.read("k * step + w0 + lid"),
        carry = w.carry,
        w61 = word61(w.mode),
        split = w.split(),
        weigh = w.weigh(),
        slots = chunks * stride,
        nonzero = w.nonzero("carry"),
        carried = w.carried("tw[s]", "j"),
    )
}

/// [`Stage::Dft3`]: the inverse 3-point DFT across the rows of the field vectors ([`load_body`] has
/// the forward one), in place, a word of a row an invocation: the first `2 R` in GF(M31^2), the rest
/// in GF(M61^2). It reads the three rows' words `x[k]` at the same place and writes the three
/// outputs, row `i` being, with `t = (R i + r) mod 3`: `t = 0`: `(x[0] + x[1] + x[2]) / 3`; `t = 1`:
/// `((x[0] - x[1]) + c (x[2] - x[1])) / 3`; `t = 2`: `((x[0] - x[2]) + c (x[1] - x[2])) / 3`
/// (`c^2 = -1 - c`; the `bw` weights have the `1/3`).
fn dft3(mode: Int64Mode) -> (String, String) {
    let ty = word61(mode);
    let mut decls = format!(
        "@group(0) @binding(1) var<storage, read_write> f31: array<u32>;
@group(0) @binding(2) var<storage, read_write> f61: array<{ty}>;
"
    );
    for q in ["31", "61"] {
        decls.push_str(&format!(
            "
// Word w of the rows of field {q}.
fn dft3_{q}(w: u32) {{
    let step = 2u << prm.lp;
    let t0 = (1u << prm.lp) % 3u;
    let r = (w >> 1u) % 3u;
    let x0 = f{q}[w];
    let x1 = f{q}[step + w];
    let x2 = f{q}[2u * step + w];
    for (var o = 0u; o < 3u; o = o + 1u) {{
        let t = (t0 * o + r) % 3u;
        var out = mul{q}(add{q}(add{q}(x0, x1), x2), bw{q}(0u));
        if (t != 0u) {{
            var a = sub{q}(x0, x1);
            var b = sub{q}(x2, x1);
            if (t == 2u) {{ a = sub{q}(x0, x2); b = sub{q}(x1, x2); }}
            out = add{q}(mul{q}(a, bw{q}(0u)), mul{q}(b, bw{q}(1u)));
        }}
        f{q}[o * step + w] = out;
    }}
}}
"
        ));
    }
    (
        decls,
        "    let words = 2u << prm.lp;
    if (i < words) { dft3_31(i); } else { dft3_61(i - words); }"
            .to_string(),
    )
}

/// [`Stage::Carry2`]: the carry out of the previous chunk settles into this chunk's first words. It
/// also zeroes that carry (only this invocation reads it), so a [`Stage::DifLoad`] after it adds
/// nothing twice.
fn carry2(w: &Words) -> (String, String) {
    (
        format!(
            "@group(0) @binding(1) var<storage, read_write> words: array<{word}>;
@group(0) @binding(2) var<storage, read_write> carries: array<{carry}>;
@group(0) @binding(3) var<storage, read_write> flag: array<u32>;
{split}{access}",
            word = w.stored,
            access = w.access(),
            carry = w.carry,
            split = w.split(),
        ),
        format!(
            "    let chunks = (prm.n + {CARRY_CHUNK}u - 1u) / {CARRY_CHUNK}u;
    let prev = (i + chunks - 1u) % chunks;
    var carry = carries[prev];
    carries[prev] = {zero};
    let j0 = i * {CARRY_CHUNK}u;
    let j1 = min(j0 + {CARRY_CHUNK}u, prm.n);
    for (var j = j0; j < j1 && {nonzero}; j = j + 1u) {{
        let sp = {carried};
        {store}
        carry = sp.carry;
    }}
    if ({nonzero}) {{ flag[0] = 1u; }}",
            zero = w.zero,
            nonzero = w.nonzero("carry"),
            carried = w.carried(&w.read("j"), "j"),
            store = w.write_over("sp.d"),
        ),
    )
}

/// The declarations and body of [`Stage::Carry1`] for narrow (`i32`) words.
fn carry1(mode: Int64Mode) -> (String, String) {
    let emulated = mode == Int64Mode::Emulated;
    let (f61, carry, zero, add, split) = if emulated {
        ("W", "W", "W(0u, 0u)", "wadd(v.lo, carry)", "split")
    } else {
        ("u64", "i64", "i64(0)", "v.lo + carry", "split")
    };
    (
        format!(
            "@group(0) @binding(1) var<storage, read> f31: array<u32>;
@group(0) @binding(2) var<storage, read> f61: array<{f61}>;
@group(0) @binding(3) var<storage, read_write> words: array<i32>;
@group(0) @binding(4) var<storage, read_write> carries: array<{carry}>;"
        ),
        format!(
            "    let j0 = i * {CARRY_CHUNK}u;
    let j1 = min(j0 + {CARRY_CHUNK}u, prm.n);
    var carry = {zero};
    for (var j = j0; j < j1; j = j + 1u) {{
        let r31 = shl31(f31[j], unshift(j, 31u, prm.e31));
        let r61 = shl61(f61[j], unshift(j, 61u, prm.e61));
        let v = crt(r31, r61);
        let sp = {split}(v.hi, {add}, bits(j));
        words[j] = sp.d;
        carry = sp.carry;
    }}
    carries[i] = carry;"
        ),
    )
}

/// Words of each row a workgroup of [`Stage::Dft3Carry`] takes.
pub const DFT3_CARRY_WORDS: u32 = 256;

/// Invocations a workgroup of [`Stage::Dft3Carry`] has, [`WORKGROUP`] like most stages: one a word of
/// the DFT and, of those, one a chunk of the `3 * DFT3_CARRY_WORDS` words it holds (48) for the carry.
pub const DFT3_CARRY_WORKGROUP: u32 = 256;

const _: () = assert!(
    DFT3_CARRY_WORKGROUP == DFT3_CARRY_WORDS
        && 3 * DFT3_CARRY_WORDS / CARRY_CHUNK as u32 <= DFT3_CARRY_WORKGROUP,
    "Stage::LoadCarry has one invocation a column word, and one a chunk for carry pass 2"
);

/// [`Stage::Dft3Carry`]: the inverse 3-point DFT ([`dft3`]) of [`DFT3_CARRY_WORDS`] words of each
/// row at the same place, into workgroup memory, and carry pass 1 ([`carry1`] or [`wide_carry1`]) of
/// each chunk of them from there. Each chunk of 16 words sits in 17 slots (one spare, so the
/// invocations, a chunk apart, fall in different banks).
///
/// Carry pass 1 runs in three steps, so that only what depends on the carry runs one word after
/// another: every invocation turns words of the tile into their CRT value `hi 2^61 + lo` and bit
/// count (the unweighting and the CRT do not depend on the carry), in place; then one invocation a
/// chunk runs the chunk's carry through `split`, leaving the digits in the tile; then every
/// invocation writes the digits out, neighbouring invocations to neighbouring words. The top bytes of
/// [`WordWidth::Medium`] words follow, one invocation to four words.
fn dft3_carry(w: &Words) -> String {
    let mode = w.mode;
    let wide = w.width != WordWidth::Narrow;
    let ty61 = word61(mode);
    let emulated = mode == Int64Mode::Emulated;
    let (decls, _) = if wide { wide_carry1(w) } else { carry1(mode) };
    let l = DFT3_CARRY_WORDS;
    let chunk = CARRY_CHUNK as u32;
    let chunks = 3 * l / chunk;
    let slots = chunks * (chunk + 1);
    // |hi| < 2^30 (see `crt`), so it keeps its value as an i32 in the GF(M31) slot; lo goes in the
    // GF(M61) slot, which holds 64 bits.
    let (zero, put_hi, get_hi, put_lo, get_lo, add) = if emulated {
        (
            "W(0u, 0u)",
            "bitcast<u32>(bitcast<i32>(v.hi.x))",
            "wfromi(bitcast<i32>(s31[s]))",
            "v.lo",
            "s61[s]",
            "wadd(lo, carry)",
        )
    } else {
        (
            "i64(0)",
            "bitcast<u32>(i32(v.hi))",
            "i64(bitcast<i32>(s31[s]))",
            "u64(v.lo)",
            "i64(s61[s])",
            "lo + carry",
        )
    };
    // The digit: an i32 (narrow words) into the GF(M31) slot, a 64-bit one (wide) into the GF(M61) slot.
    let (split, put_d, get_d) = match (wide, emulated) {
        (false, _) => (
            "split",
            "s31[s] = bitcast<u32>(sp.d);",
            "bitcast<i32>(s31[s])",
        ),
        (true, false) => ("splitw", "s61[s] = u64(sp.d);", "i64(s61[s])"),
        (true, true) => ("splitw", "s61[s] = sp.d;", "s61[s]"),
    };
    let (store, pack) = match w.width {
        WordWidth::Medium => {
            let tops = (0..4).fold("0u".to_string(), |t, q| {
                let d = get_d.replace("[s]", &format!("[s + {q}u]"));
                format!("with_top({t}, {d}, {q}u)")
            });
            let pack = format!(
                "
    if (lid < {fours}u) {{
        let c = lid / {per_chunk}u;
        let k = (lid % {per_chunk}u) * 4u;
        let s = c * {stride}u + k;
        let j = word_of(c, k, w0, step);
        if (j < prm.n) {{ words[prm.n + (j >> 2u)] = {tops}; }}
    }}",
                fours = chunks * chunk / 4,
                per_chunk = chunk / 4,
                stride = chunk + 1,
            );
            (format!("words[j] = low_of({get_d});"), pack)
        }
        _ => (format!("words[j] = {get_d};"), String::new()),
    };
    let body = format!(
        "    // 1: the CRT value and bit count of every word of the tile, in place.
    for (var x = lid; x < {chunks}u * {chunk}u; x = x + {DFT3_CARRY_WORKGROUP}u) {{
        let c = x / {chunk}u;
        let s = c * {stride}u + x % {chunk}u;
        let j = word_of(c, x % {chunk}u, w0, step);
        if (j < prm.n) {{
            let r31 = shl31(s31[s], unshift(j, 31u, prm.e31));
            let r61 = shl61(s61[s], unshift(j, 61u, prm.e61));
            let v = crt(r31, r61);
            s31[s] = {put_hi};
            s61[s] = {put_lo};
            sb[s] = bits(j);
        }}
    }}
    workgroupBarrier();
    // 2: each chunk's carry, word after word; the digits replace the values.
    if (lid < {chunks}u) {{
        let i = word_of(lid, 0u, w0, step) / {chunk}u;
        var carry = {zero};
        for (var k = 0u; k < {chunk}u; k = k + 1u) {{
            let s = lid * {stride}u + k;
            if (word_of(lid, k, w0, step) < prm.n) {{
                let lo = {get_lo};
                let sp = {split}({get_hi}, {add}, sb[s]);
                {put_d}
                carry = sp.carry;
            }}
        }}
        carries[i] = carry;
    }}
    workgroupBarrier();
    // 3: the digits out.
    for (var x = lid; x < {chunks}u * {chunk}u; x = x + {DFT3_CARRY_WORKGROUP}u) {{
        let c = x / {chunk}u;
        let s = c * {stride}u + x % {chunk}u;
        let j = word_of(c, x % {chunk}u, w0, step);
        if (j < prm.n) {{ {store} }}
    }}{pack}",
        stride = chunk + 1,
    );
    let mut fill = String::new();
    for q in ["31", "61"] {
        fill.push_str(&format!(
            "
// Word w of the rows of field {q}, inverse DFT'd into the tile (see `dft3_{q}`'s twin in Stage::Dft3).
fn dft3_tile_{q}(w: u32, e: u32) {{
    let step = 2u << prm.lp;
    let t0 = (1u << prm.lp) % 3u;
    let r = (w >> 1u) % 3u;
    let x0 = f{q}[w];
    let x1 = f{q}[step + w];
    let x2 = f{q}[2u * step + w];
    for (var o = 0u; o < 3u; o = o + 1u) {{
        let t = (t0 * o + r) % 3u;
        var out = mul{q}(add{q}(add{q}(x0, x1), x2), bw{q}(0u));
        if (t != 0u) {{
            var a = sub{q}(x0, x1);
            var b = sub{q}(x2, x1);
            if (t == 2u) {{ a = sub{q}(x0, x2); b = sub{q}(x1, x2); }}
            out = add{q}(mul{q}(a, bw{q}(0u)), mul{q}(b, bw{q}(1u)));
        }}
        s{q}[slot_of(o, e)] = out;
    }}
}}
"
        ));
    }
    format!(
        "{prefix}{decls}
var<workgroup> s31: array<u32, {slots}>;
var<workgroup> s61: array<{ty61}, {slots}>;

// Where word `e` of row `o` of the group's words sits in the tile: chunk `16 o + e / 16`, 17 slots each.
fn slot_of(o: u32, e: u32) -> u32 {{ return (o * {per_row}u + (e >> 4u)) * {stride}u + (e & 15u); }}
// The word at offset `k` of the tile's chunk `c` (row `c / 16`) of the group whose words start at `w0`.
fn word_of(c: u32, k: u32, w0: u32, step: u32) -> u32 {{ return (c / {per_row}u) * step + w0 + (c % {per_row}u) * {CARRY_CHUNK}u + k; }}
var<workgroup> sb: array<u32, {slots}>;
{fill}
@compute @workgroup_size({DFT3_CARRY_WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let g = wid.y * nwg.x + wid.x;
    if (g >= prm.count) {{ return; }}
    let step = 2u << prm.lp;
    let w0 = g * {l}u;
    // The DFT of the group's words: the first 2R words are field 31's, the rest field 61's, as in Dft3.
    for (var e = lid; e < {l}u; e = e + {DFT3_CARRY_WORKGROUP}u) {{
        dft3_tile_31(w0 + e, e);
        dft3_tile_61(w0 + e, e);
    }}
    workgroupBarrier();
{body}
}}
",
        prefix = prefix(mode),
        per_row = l / chunk,
        stride = chunk + 1,
    )
}

/// The declarations and body of [`Stage::Carry1`] for words of more than 31 bits: as the narrow one,
/// with 64-bit arithmetic and `splitw`.
fn wide_carry1(w: &Words) -> (String, String) {
    let emulated = w.emulated();
    let w61 = word61(w.mode);
    let (zero, add) = if emulated {
        ("W(0u, 0u)", "wadd(v.lo, carry)")
    } else {
        ("i64(0)", "v.lo + carry")
    };
    (
        format!(
            "@group(0) @binding(1) var<storage, read> f31: array<u32>;
@group(0) @binding(2) var<storage, read> f61: array<{w61}>;
@group(0) @binding(3) var<storage, read_write> words: array<{stored}>;
@group(0) @binding(4) var<storage, read_write> carries: array<{carry}>;
{split}{access}",
            stored = w.stored,
            carry = w.carry,
            split = w.split(),
            access = w.access(),
        ),
        format!(
            "    let j0 = i * {CARRY_CHUNK}u;
    let j1 = min(j0 + {CARRY_CHUNK}u, prm.n);
    var carry = {zero};{start}
    for (var j = j0; j < j1; j = j + 1u) {{
        let r31 = shl31(f31[j], unshift(j, 31u, prm.e31));
        let r61 = shl61(f61[j], unshift(j, 61u, prm.e61));
        let v = crt(r31, r61);
        let sp = splitw(v.hi, {add}, bits(j));
        {store}
        carry = sp.carry;
    }}
    carries[i] = carry;",
            start = w.write_start(),
            store = w.write_next("sp.d"),
        ),
    )
}

/// What a tail does between its forward and inverse stages.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Middle {
    /// [`Stage::Tail`]: the pointwise square.
    Square,
    /// [`Stage::TailMul`]: the pointwise product with `other`.
    Product,
    /// [`Stage::TailFwd`]: nothing, and no inverse stages either.
    None,
}

/// The [`Stage::Tail`], [`Stage::TailFwd`] or [`Stage::TailMul`] shader (its own entry point: it
/// branches on the workgroup, not the invocation, so every invocation of a workgroup reaches every
/// barrier).
fn tail(middle: Middle, mode: Int64Mode) -> String {
    let mut fields = String::new();
    for (q, word) in [("31", point31()), ("61", point61(mode))] {
        // Bindings in `Stage::bindings()` order: GF(M31^2)'s, then GF(M61^2)'s, then the operands.
        let (decls, inner) = match middle {
            Middle::None => {
                let b0 = if q == "31" { 1 } else { 3 };
                (
                    format!(
                        "@group(0) @binding({b0}) var<storage, read_write> data{q}: array<{word}>;
@group(0) @binding({b1}) var<storage, read> fwd{q}: array<{word}>;",
                        b1 = b0 + 1
                    ),
                    String::new(),
                )
            }
            Middle::Square | Middle::Product => {
                let b0 = if q == "31" { 1 } else { 4 };
                let mut decls = format!(
                    "@group(0) @binding({b0}) var<storage, read_write> data{q}: array<{word}>;
@group(0) @binding({b1}) var<storage, read> fwd{q}: array<{word}>;
@group(0) @binding({b2}) var<storage, read> inv{q}: array<{word}>;

// Entry i of the inverse table's tail part (`ftw{q}`).
fn itw{q}(i: u32) -> C{q} {{
    let t = (1u << (prm.lp - 1u)) + i;
    return ld{q}(inv{q}[t]);
}}",
                    b1 = b0 + 1,
                    b2 = b0 + 2
                );
                let step = if middle == Middle::Square {
                    format!("pairsq{q}(get{q}(pa), get{q}(pb), w)")
                } else {
                    decls.push_str(&format!(
                        "
@group(0) @binding({b}) var<storage, read> other{q}: array<{word}>;

// Element `e` of the tile, in `other{q}`: the same point of the same block.
fn other_at{q}(e: u32, ga: u32, gb: u32, lb: u32) -> C{q} {{
    let b = 1u << lb;
    let i = select(ga, gb, e >= b) * b + (e & (b - 1u));
    return ld{q}(other{q}[i]);
}}",
                        b = if q == "31" { 7 } else { 8 }
                    ));
                    format!(
                        "pairmul{q}(get{q}(pa), get{q}(pb), other_at{q}(pa, ga, gb, lb), \
                         other_at{q}(pb, ga, gb, lb), w)"
                    )
                };
                (
                    decls,
                    format!(
                        "
    // The pair step. Slot k of workgroup g >= 1: tile element pa = k of block A (frequency j = g +
    // nb bitrev(k)) and its mirror pb = 2b - 1 - k in block B. Workgroup 0: slots k <= b/2 pair the
    // frequencies nb k and nb (b - k) of block A (k = 0 and b/2 with themselves); slots k > b/2 pair
    // the frequencies nb/2 + nb t and nb/2 + nb (b - 1 - t) of block B, t = k - b/2 - 1 < b/2.
    // Every point is in exactly one pair, so the slots touch disjoint elements.
    for (var k = lid; k <= b; k = k + {TAIL_WORKGROUP}u) {{
        var pa = 0u;
        var pb = 0u;
        var j = 0u;
        var ok = true;
        if (g > 0u) {{
            if (k < b) {{
                pa = k;
                pb = 2u * b - 1u - k;
                j = g + ((reverseBits(k) >> (32u - lb)) << lnb);
            }} else {{
                ok = false;
            }}
        }} else if (k <= b / 2u) {{
            pa = reverseBits(k) >> (32u - lb);
            pb = reverseBits((b - k) & (b - 1u)) >> (32u - lb);
            j = k << lnb;
        }} else if (lnb > 0u) {{
            let t = k - b / 2u - 1u;
            pa = b + (reverseBits(t) >> (32u - lb));
            pb = b + (reverseBits(b - 1u - t) >> (32u - lb));
            j = nb / 2u + (t << lnb);
        }} else {{
            ok = false;
        }}
        if (ok) {{
            let w = rscale{q}(row, tw{q}(j));
            let r = {step};
            put{q}(pa, r.lo);
            put{q}(pb, r.hi);
        }}
    }}
    workgroupBarrier();
    // Decimation in time on each block, half-size 2^(s - 1) for s = 1 up to lb, the forward stages'
    // order reversed: stage 1 alone (radix 2) when lb = 1 mod 3, stages 1 and 2 (radix 4, twiddles 1,
    // 1 and -i) when lb = 2 mod 3, then three stages s, s + 1 and s + 2 between barriers (`s` is the
    // forward stages', reused). The three are one radix-8 butterfly, the forward one mirrored: with
    // a = v^j (v the inverse root of stage s + 2, `itw` entry j 2^(lb - s - 2)), point m of the eight
    // at i0 + m q8 (q8 = 2^(s - 1)) is first multiplied by a^(0, 4, 2, 6, 1, 5, 3, 7)[m], then `dit8`
    // runs the stages with -i and r^-1 (`cmulni`, `cmulnr`). the seven a^k are entries b - 2^(s + 2) +
    // m q8 + j of the tail table (`tail_twiddles`), signs included. Stages 1, 2 and 3 have j = 0, no
    // products at all.
    s = 1u;
    if (lb % 3u == 1u) {{
        for (var k = lid; k < size / 2u; k = k + {TAIL_WORKGROUP}u) {{
            let u = get{q}(2u * k);
            let v = get{q}(2u * k + 1u);
            put{q}(2u * k, cadd{q}(u, v));
            put{q}(2u * k + 1u, csub{q}(u, v));
        }}
        workgroupBarrier();
        s = 2u;
    }} else if (lb % 3u == 2u) {{
        // Stages 1 and 2: twiddles 1, 1 and (stage 2, j = 1) -i.
        for (var k = lid; k < size / 4u; k = k + {TAIL_WORKGROUP}u) {{
            let i0 = 4u * k;
            let x0 = get{q}(i0);
            let x1 = get{q}(i0 + 1u);
            let x2 = get{q}(i0 + 2u);
            let x3 = get{q}(i0 + 3u);
            let y0 = cadd{q}(x0, x1);
            let y1 = csub{q}(x0, x1);
            let y2 = cadd{q}(x2, x3);
            let y3 = csub{q}(x2, x3);
            put{q}(i0, cadd{q}(y0, y2));
            put{q}(i0 + 2u, csub{q}(y0, y2));
            let vb = cmulni{q}(y3);
            put{q}(i0 + 1u, cadd{q}(y1, vb));
            put{q}(i0 + 3u, csub{q}(y1, vb));
        }}
        workgroupBarrier();
        s = 3u;
    }}
    for (; s < lb; s = s + 3u) {{
        if (s == 1u) {{
            for (var k = lid; k < size / 8u; k = k + {TAIL_WORKGROUP}u) {{
                let i0 = 8u * k;
                let o = dit8_{q}(get{q}(i0), get{q}(i0 + 1u), get{q}(i0 + 2u), get{q}(i0 + 3u),
                                get{q}(i0 + 4u), get{q}(i0 + 5u), get{q}(i0 + 6u), get{q}(i0 + 7u));
                put{q}(i0, o.p0);
                put{q}(i0 + 1u, o.p1);
                put{q}(i0 + 2u, o.p2);
                put{q}(i0 + 3u, o.p3);
                put{q}(i0 + 4u, o.p4);
                put{q}(i0 + 5u, o.p5);
                put{q}(i0 + 6u, o.p6);
                put{q}(i0 + 7u, o.p7);
            }}
        }} else {{
            let q8 = 1u << (s - 1u);
            for (var k = lid; k < size / 8u; k = k + {TAIL_WORKGROUP}u) {{
                let kk = k & (b / 8u - 1u);
                let j = kk & (q8 - 1u);
                let i0 = ((k >> (lb - 3u)) << lb) + ((kk >> (s - 1u)) << (s + 2u)) + j;
                let o = dit8_{q}(get{q}(i0),
                                lcmul{q}(get{q}(i0 + q8), itw{q}(b - (4u << s) + j)),
                                lcmul{q}(get{q}(i0 + 2u * q8), itw{q}(b - (4u << s) + 1u * q8 + j)),
                                lcmul{q}(get{q}(i0 + 3u * q8), itw{q}(b - (4u << s) + 2u * q8 + j)),
                                lcmul{q}(get{q}(i0 + 4u * q8), itw{q}(b - (4u << s) + 3u * q8 + j)),
                                lcmul{q}(get{q}(i0 + 5u * q8), itw{q}(b - (4u << s) + 4u * q8 + j)),
                                lcmul{q}(get{q}(i0 + 6u * q8), itw{q}(b - (4u << s) + 5u * q8 + j)),
                                lcmul{q}(get{q}(i0 + 7u * q8), itw{q}(b - (4u << s) + 6u * q8 + j)));
                put{q}(i0, o.p0);
                put{q}(i0 + q8, o.p1);
                put{q}(i0 + 2u * q8, o.p2);
                put{q}(i0 + 3u * q8, o.p3);
                put{q}(i0 + 4u * q8, o.p4);
                put{q}(i0 + 5u * q8, o.p5);
                put{q}(i0 + 6u * q8, o.p6);
                put{q}(i0 + 7u * q8, o.p7);
            }}
        }}
        workgroupBarrier();
    }}"
                    ),
                )
            }
        };
        fields.push_str(&format!(
            "
{decls}

// Entry i of the tail part of the forward table, after its 2^(lp - 1) powers (see
// `tail_twiddles`): the radix-8 pass with top stage S multiplies group j by power m of its a at entry
// b - 2^S + m 2^(S - 3) + j, sign included, so a warp reads neighbouring entries of a few KiB.
fn ftw{q}(i: u32) -> C{q} {{
    let t = (1u << (prm.lp - 1u)) + i;
    return ld{q}(fwd{q}[t]);
}}

// The pointwise twiddle of row `row` of three (ROWS): c^row times the row's table entry, a real constant
// (c is in GF(M)); the other rows and the one-row transform use the entry as it is.
fn rscale{q}(row: u32, w: C{q}) -> C{q} {{
    if (ROWS != 3u || row == 0u) {{ return w; }}
    let k = fw{q}(row);
    return C{q}(mul{q}(w.re, k), mul{q}(w.im, k));
}}

// w^j for any j < 2^lp, from the table of w^j, j < 2^(lp - 1): w^(j + 2^(lp - 1)) = -w^j.
fn tw{q}(j: u32) -> C{q} {{
    let half = 1u << (prm.lp - 1u);
    let t = j & (half - 1u);
    let w = ld{q}(fwd{q}[t]);
    if (j >= half) {{ return cneg{q}(w); }}
    return w;
}}

// Workgroup g of GF(M{q}^2): the blocks of 2^lb points (lb = log2h) of the frequencies r = g and
// r = nb - g (mod nb, nb = 2^lnb blocks; r = 0 and nb / 2 for g = 0), at tile elements 0..b and
// b..2b; with one block (lnb = 0) only the first. Block g holds r = bitrev(g), so block A is
// bitrev(g) and block B bitrev(nb - g). The same butterflies, twiddles and order as the Dif and Dit
// stages would apply to each block.
fn tail{q}(gw: u32, lid: u32) {{
    let lb = prm.log2h;
    let b = 1u << lb;
    let lnb = prm.lp - lb;
    let nb = 1u << lnb;
    // With three rows (ROWS) the workgroups are those of row 0, then row 1, then row 2, each
    // max(nb / 2, 1) of them: g is the one within its row, and the blocks are at row nb + block.
    var g = gw;
    var row = 0u;
    if (ROWS == 3u) {{
        let per_row = max(nb / 2u, 1u);
        row = gw / per_row;
        g = gw % per_row;
    }}
    var ga = 0u;
    var gb = 0u;
    if (lnb > 0u) {{
        ga = reverseBits(g) >> (32u - lnb);
        gb = reverseBits(select(nb - g, nb / 2u, g == 0u)) >> (32u - lnb);
    }}
    if (ROWS == 3u) {{
        ga = ga + row * nb;
        gb = gb + row * nb;
    }}
    let size = select(b, 2u * b, lnb > 0u);
    for (var e = lid; e < size; e = e + {TAIL_WORKGROUP}u) {{
        let i = select(ga, gb, e >= b) * b + (e & (b - 1u));
        put{q}(e, ld{q}(data{q}[i]));
    }}
    workgroupBarrier();
    // Decimation in frequency on each block, half-size 2^(s - 1) for s = lb down to 1, three stages
    // between barriers (radix 8): each invocation takes the eight points x0..x7 at i0 + m q8
    // (q8 = 2^(s - 3)) of a group of 2^s and runs stages s, s - 1 and s - 2 on them. With a = w^j (w
    // the root of stage s, `ftw` entry j 2^(lb - s)), stage s's twiddles are a r^m (r = w^q8, the
    // eighth root `cmulr` multiplies by), stage s - 1's a^2 i^m and stage s - 2's a^4: the eight-point
    // butterfly with only r, i and i r (`dif8`), then output m times a^(0, 4, 2, 6, 1, 5, 3, 7)[m]:
    // seven products for eight points and three stages, where radix 4 takes nine (three for four
    // points and two stages), and a full tile's nine stages in three passes, barriers and tile round
    // trips where radix 4 takes five. The seven a^k are entries b - 2^s + m q8 + j of the
    // tail table (`tail_twiddles`), signs included. Stages 3, 2 and 1 have j = 0, no products at all. When 3 does not divide lb, the
    // last stage or two are the radix-4 (stages 2 and 1) or radix-2 (stage 1) steps below.
    var s = lb;
    for (; s >= 3u; s = s - 3u) {{
        if (s == 3u) {{
            for (var k = lid; k < size / 8u; k = k + {TAIL_WORKGROUP}u) {{
                let i0 = 8u * k;
                let o = dif8_{q}(get{q}(i0), get{q}(i0 + 1u), get{q}(i0 + 2u), get{q}(i0 + 3u),
                                get{q}(i0 + 4u), get{q}(i0 + 5u), get{q}(i0 + 6u), get{q}(i0 + 7u));
                put{q}(i0, o.p0);
                put{q}(i0 + 1u, cred{q}(o.p1));
                put{q}(i0 + 2u, cred{q}(o.p2));
                put{q}(i0 + 3u, cred{q}(o.p3));
                put{q}(i0 + 4u, cred{q}(o.p4));
                put{q}(i0 + 5u, cred{q}(o.p5));
                put{q}(i0 + 6u, cred{q}(o.p6));
                put{q}(i0 + 7u, cred{q}(o.p7));
            }}
        }} else {{
            let q8 = 1u << (s - 3u);
            for (var k = lid; k < size / 8u; k = k + {TAIL_WORKGROUP}u) {{
                let kk = k & (b / 8u - 1u);
                let j = kk & (q8 - 1u);
                let i0 = ((k >> (lb - 3u)) << lb) + ((kk >> (s - 3u)) << s) + j;
                let o = dif8_{q}(get{q}(i0), get{q}(i0 + q8), get{q}(i0 + 2u * q8), get{q}(i0 + 3u * q8),
                                get{q}(i0 + 4u * q8), get{q}(i0 + 5u * q8), get{q}(i0 + 6u * q8),
                                get{q}(i0 + 7u * q8));
                put{q}(i0, o.p0);
                put{q}(i0 + q8, lcmul{q}(o.p1, ftw{q}(b - (1u << s) + j)));
                put{q}(i0 + 2u * q8, lcmul{q}(o.p2, ftw{q}(b - (1u << s) + 1u * q8 + j)));
                put{q}(i0 + 3u * q8, lcmul{q}(o.p3, ftw{q}(b - (1u << s) + 2u * q8 + j)));
                put{q}(i0 + 4u * q8, lcmul{q}(o.p4, ftw{q}(b - (1u << s) + 3u * q8 + j)));
                put{q}(i0 + 5u * q8, lcmul{q}(o.p5, ftw{q}(b - (1u << s) + 4u * q8 + j)));
                put{q}(i0 + 6u * q8, lcmul{q}(o.p6, ftw{q}(b - (1u << s) + 5u * q8 + j)));
                put{q}(i0 + 7u * q8, lcmul{q}(o.p7, ftw{q}(b - (1u << s) + 6u * q8 + j)));
            }}
        }}
        workgroupBarrier();
    }}
    if (s == 2u) {{
        // Stages 2 and 1: twiddles 1, (stage 2, j = 1) i, and 1.
        for (var k = lid; k < size / 4u; k = k + {TAIL_WORKGROUP}u) {{
            let i0 = 4u * k;
            let x0 = get{q}(i0);
            let x1 = get{q}(i0 + 1u);
            let x2 = get{q}(i0 + 2u);
            let x3 = get{q}(i0 + 3u);
            let y0 = cadd{q}(x0, x2);
            let y2 = csub{q}(x0, x2);
            let y1 = cadd{q}(x1, x3);
            let y3 = cmuli{q}(csub{q}(x1, x3));
            put{q}(i0, cadd{q}(y0, y1));
            put{q}(i0 + 1u, csub{q}(y0, y1));
            put{q}(i0 + 2u, cadd{q}(y2, y3));
            put{q}(i0 + 3u, csub{q}(y2, y3));
        }}
        workgroupBarrier();
    }}
    if (s == 1u) {{
        for (var k = lid; k < size / 2u; k = k + {TAIL_WORKGROUP}u) {{
            let u = get{q}(2u * k);
            let v = get{q}(2u * k + 1u);
            put{q}(2u * k, cadd{q}(u, v));
            put{q}(2u * k + 1u, csub{q}(u, v));
        }}
        workgroupBarrier();
    }}{inner}
    for (var e = lid; e < size; e = e + {TAIL_WORKGROUP}u) {{
        let i = select(ga, gb, e >= b) * b + (e & (b - 1u));
        let c = get{q}(e);
        data{q}[i] = st{q}(c);
    }}
}}
"
        ));
    }
    format!(
        "{prefix}{tile}{fields}{main}",
        prefix = prefix(mode),
        tile = tile_wgsl(mode),
        main = by_workgroup("tail", TAIL_WORKGROUP),
    )
}

/// The tile both workgroup-memory stages work in, as `u32` words: one array for both fields, since
/// the workgroup memory limit counts every declared array (a GF(M31^2) point is 2 words, re and im;
/// a GF(M61^2) point 4, re low and high, im low and high; see [`tile_access`] for where they go).
/// `4 2^TAIL_LOG2B` words = `2^TAIL_LOG2B` GF(M61^2) points = 16 KiB.
fn tile_wgsl(mode: Int64Mode) -> String {
    format!(
        "
var<workgroup> tile: array<u32, {words}>;{access}",
        words = 4u32 << TAIL_LOG2B,
        access = tile_access(mode, "tile", "tile"),
    )
}

/// The tile accessors `get31`/`put31` on the `u32` array `t31` and `get61`/`put61` on `t61`, which
/// may be the same array. Planar, `P = 2^TAIL_LOG2B` words a plane: GF(M31^2) point `e` is re at
/// `e` and im at `P + e`; GF(M61^2) point `e` is re low, re high, im low, im high at `e`, `P + e`,
/// `2P + e` and `3P + e`. So invocations reading consecutive points read consecutive words, one
/// bank each, where interleaved points (`2e`, `4e`) would share banks
/// (`docs/results/2026-12-13-mersenne-stage-times.md` has the measurements).
fn tile_access(mode: Int64Mode, t31: &str, t61: &str) -> String {
    let p = 1u32 << TAIL_LOG2B;
    let (p2, p3) = (2 * p, 3 * p);
    let (get61, put61) = if mode == Int64Mode::Emulated {
        (
            format!("C61(W({t61}[e], {t61}[e + {p}u]), W({t61}[e + {p2}u], {t61}[e + {p3}u]))"),
            format!(
                "{t61}[e] = c.re.x;
    {t61}[e + {p}u] = c.re.y;
    {t61}[e + {p2}u] = c.im.x;
    {t61}[e + {p3}u] = c.im.y;"
            ),
        )
    } else {
        (
            format!(
                "C61(u64({t61}[e]) | (u64({t61}[e + {p}u]) << 32u),
               u64({t61}[e + {p2}u]) | (u64({t61}[e + {p3}u]) << 32u))"
            ),
            format!(
                "{t61}[e] = u32(c.re);
    {t61}[e + {p}u] = u32(c.re >> 32u);
    {t61}[e + {p2}u] = u32(c.im);
    {t61}[e + {p3}u] = u32(c.im >> 32u);"
            ),
        )
    };
    format!(
        "
fn get31(e: u32) -> C31 {{ return C31({t31}[e], {t31}[e + {p}u]); }}
fn put31(e: u32, c: C31) {{ {t31}[e] = c.re; {t31}[e + {p}u] = c.im; }}
fn get61(e: u32) -> C61 {{
    return {get61};
}}
fn put61(e: u32, c: C61) {{
    {put61}
}}
"
    )
}

/// The entry point of a workgroup-memory stage: workgroup `g < count` works on tile `g` of
/// GF(M31^2) (`{f}31`), `count <= g < 2 count` on tile `g - count` of GF(M61^2), the rest (grid
/// rounding) on nothing. `g` depends only on the workgroup, so the branch is uniform and every
/// barrier is reached by the whole workgroup.
fn by_workgroup(f: &str, size: u32) -> String {
    format!(
        "
@compute @workgroup_size({size})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let g = wid.y * nwg.x + wid.x;
    if (g < prm.count) {{
        {f}31(g, lid);
    }} else if (g < 2u * prm.count) {{
        {f}61(g - prm.count, lid);
    }}
}}
"
    )
}

/// Which head pass [`head`] generates.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Head {
    /// [`Stage::Dif`].
    Dif,
    /// [`Stage::DifLoad`]: [`Stage::Dif`] whose tile comes from the words.
    DifLoad,
    /// [`Stage::Dit`].
    Dit,
    /// [`Stage::DitCarry`]: [`Stage::Dit`] in both fields in one workgroup, then carry pass 1.
    DitCarry,
}

/// Points of one carry chunk: [`CARRY_CHUNK`] words, two a point.
const CHUNK_POINTS: u32 = CARRY_CHUNK as u32 / 2;

// A head pass's tile rows are at least 2^(TAIL_LOG2B - HEAD_MAX_STAGES) points and start at a
// multiple of that, so each row holds whole carry chunks ([`Stage::DifLoad`]).
const _: () = assert!(
    CARRY_CHUNK.is_multiple_of(2)
        && CHUNK_POINTS.is_power_of_two()
        && CHUNK_POINTS <= 1 << (TAIL_LOG2B - HEAD_MAX_STAGES)
);

/// Stages a head pass runs in registers between two barriers: an invocation loads `2^HEAD_RADIX_LOG2`
/// tile points, runs that many stages on them, and stores them back, so a pass of `m` stages needs
/// `ceil(m / HEAD_RADIX_LOG2)` rounds of tile traffic and barriers instead of `m`. Two stages (four
/// points, one work item for each of the 256 invocations) was fastest on an RTX 4070 Laptop; three
/// (eight points) left half the invocations idle and was slower than one stage at a time.
pub const HEAD_RADIX_LOG2: u32 = 2;

/// The functions `grp{q}_{r}` for `r` in `1..=HEAD_RADIX_LOG2`, and the `if` chain that calls the one
/// for `r` stages, for one field `q` of a head pass ([`head_run`] loops over the groups):
/// [`HEAD_RADIX_LOG2`] stages at a time, fewer for the last group. A group of `r` stages with lowest stage `sl` works on `2^r` rows `hl =
/// 2^(sl - 1)` apart (so on `2^(m - r) 2^lw` independent sets of rows, one per work item `k`), and
/// stage `t` of the group pairs the elements `d = 2^(t - sl)` (DIT) or `2^(sl + r - 1 - t)` (DIF)
/// apart in its set. The twiddle of the stage is that of the radix-2 pass: the pair's lower row `r`
/// has `jr = r mod 2^(t - 1) = ((i mod d) hl) + jl`, `jl` the row within `hl`; so only `d` twiddles
/// are read per stage, each used by all pairs that share `i mod d`. `index` is the WGSL that makes
/// the table index `t` from `jr`, `x`, `hr` and the stage `st`. The two-stage group is not made
/// from this loop: [`radix4_group`] writes it as one radix-4 butterfly with three products, so the
/// generic code below runs for one stage and for three.
fn head_groups(q: &str, dit: bool, index: &str, lane: &str, powers: Powers) -> (String, String) {
    let mut funcs = String::new();
    for r in 1..=HEAD_RADIX_LOG2 {
        if r == 2 {
            funcs.push_str(&radix4_group(q, dit, index, powers));
            continue;
        }
        let n = 1u32 << r;
        let mut code = String::new();
        for i in 0..n {
            code.push_str(&format!(
                "
        var p{i} = get{q}(eb + {i}u * es);"
            ));
        }
        for u in 0..r {
            let d = if dit { 1u32 << u } else { 1u32 << (r - 1 - u) };
            let st = if dit {
                format!("sl + {u}u")
            } else {
                format!("sl + {}u", r - 1 - u)
            };
            code.push_str(&format!(
                "
        {{
            let st = {st};
            let hr = 1u << (st - 1u);"
            ));
            for jj in 0..d {
                code.push_str(&format!(
                    "
            var w{jj}: C{q};
            {{
                let jr = ({jj}u << (sl - 1u)) + jl;
                {index}
                w{jj} = ld{q}(tab{q}[t]);
            }}"
                ));
            }
            for i in 0..n {
                if i & d != 0 {
                    continue;
                }
                let (a, b, w) = (i, i + d, i & (d - 1));
                if dit {
                    code.push_str(&format!(
                        "
            {{ let u = p{a}; let v = cmul{q}(p{b}, w{w}); p{a} = cadd{q}(u, v); p{b} = csub{q}(u, v); }}"
                    ));
                } else {
                    code.push_str(&format!(
                        "
            {{ let u = p{a}; let v = p{b}; p{a} = cadd{q}(u, v); p{b} = cmul{q}(csub{q}(u, v), w{w}); }}"
                    ));
                }
            }
            code.push_str("\n        }");
        }
        for i in 0..n {
            code.push_str(&format!(
                "
        put{q}(eb + {i}u * es, p{i});"
            ));
        }
        funcs.push_str(&format!(
            "
fn grp{q}_{r}(sl: u32, lid: u32, lo: u32, lw: u32, c0: u32, m: u32) {{
    let s = sl + {rm1}u;
    let hl = 1u << (sl - 1u);
    let es = hl << lw;
    for (var k = lid; k < {items}u; k = k + {WORKGROUP}u) {{
        let x = k & ((1u << lw) - 1u);
        let rk = k >> lw;
        let jl = rk & (hl - 1u);
        let eb = ((((rk >> (sl - 1u)) << s) + jl) << lw) + x;{code}
    }}
}}
",
            rm1 = r - 1,
            items = (1u32 << TAIL_LOG2B) >> r,
        ));
    }
    let mut pick = String::new();
    for r in 1..=HEAD_RADIX_LOG2 {
        let kw = if r == 1 { "if" } else { "else if" };
        pick.push_str(&format!(
            "{kw} (r == {r}u) {{ grp{q}_{r}(sl, {lane}, lo, lw, c0, m); }} "
        ));
    }
    (funcs, pick)
}

/// Where a first head pass's radix-4 group gets its twiddles `a^2` and `a^3` ([`radix4_group`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Powers {
    /// From the table, as every other pass does.
    Read,
    /// By multiplying: two field products in place of two table reads. The first pass reads the
    /// powers `2^(m - s)` entries apart, so a warp's read of one twiddle touches up to 32 sectors, and
    /// the reads cost more than the products from 2^20 points.
    Compute,
    /// By multiplying when the pass's parameter block has `derive` nonzero ([`DERIVE_POWERS_MIN_LOG2M`]),
    /// else from the table.
    ByParam,
}

/// The smallest `log2` of the points of a transform whose inverse first pass multiplies out its
/// twiddles `a^2` and `a^3` (by `prm.derive`) instead of reading them. The forward first pass
/// ([`Stage::DifLoad24`]) always does.
pub const DERIVE_POWERS_MIN_LOG2M: u32 = 21;

/// The function `grp{q}_2` of [`head_groups`]: two stages as one radix-4 butterfly with three complex
/// products where one stage at a time takes four, the same values (the field arithmetic is exact).
///
/// The group's first top-stage twiddle is `a = w0`, the entry at `jr = jl`; the second pair's is
/// `a` times a quarter turn (`i` going forward, `-i` coming back: `cmuli`, `cmulni`), and the low
/// stage's is `a^2`. Going forward, with `d = x0 - x2` and `e = i (x1 - x3)`, the outputs are
/// `y0 + y1`, `(y0 - y1) a^2`, `(d + e) a` and `(d - e) a^3`, with `y0 = x0 + x2`, `y1 = x1 + x3`;
/// going back, with `b = a^2 x1`, `c = a x2` and `dd = a^3 x3`, they are `(x0 + b) + (c + dd)`,
/// `(x0 - b) - i (c - dd)`, `(x0 + b) - (c + dd)` and `(x0 - b) + i (c - dd)`. `a^3` is not read
/// from a table of its own: it is the entry at `3 J` of the same stage, `J = (jl 2^lo) + c0 + x`
/// the position of `a`, and `J < H / 2` (`H` the half-length of the stage in points, a power of two),
/// so `3 J < 3 H / 2` wraps at most once; past the half turn the entry is `-a^3`, and the sign is
/// taken by swapping the operands of the subtraction (`csel`), as the tail does. `index` makes the
/// table index `t` from `jr`, `c0` and `x`, so reading entry `3 J` is `index` with those three
/// replaced by the row, column and zero of the wrapped position.
fn radix4_group(q: &str, dit: bool, index: &str, powers: Powers) -> String {
    let tw = |name: &str, st: &str, jr: &str, declare: bool| {
        let decl = if declare {
            format!("var {name}: C{q};")
        } else {
            String::new()
        };
        format!(
            "
        {decl}
        {{
            let st = {st};
            let hr = 1u << (st - 1u);
            let jr = {jr};
            {index}
            {name} = ld{q}(tab{q}[t]);
        }}"
        )
    };
    // `a^2` and `a^3` read from the table (the entry at `3 J` for `a^3`, up to its sign `neg`).
    let read = |declare: bool| {
        let (wc_decl, neg_decl) = if declare {
            (format!("var wc: C{q};"), "let ")
        } else {
            (String::new(), "")
        };
        format!(
            "{}
        let hh = 1u << (sl + lo);
        let j3 = 3u * ((jl << lo) + c0 + x);
        {neg_decl}neg = j3 >= hh;
        let j3w = j3 & (hh - 1u);
        {wc_decl}
        {{
            let st = sl + 1u;
            let hr = 1u << (st - 1u);
            let jr = j3w >> lo;
            let c0 = j3w & ((1u << lo) - 1u);
            let x = 0u;
            {index}
            wc = ld{q}(tab{q}[t]);
        }}",
            tw("wb", "sl", "jl", declare)
        )
    };
    // `a^2` and `a^3` by multiplication: exactly `a a` and `a (a a)`, with no sign to take.
    let compute = format!(
        "
        wb = cmul{q}(wa, wa);
        wc = cmul{q}(wa, wb);"
    );
    let mut code = String::new();
    for i in 0..4 {
        code.push_str(&format!(
            "
        var p{i} = get{q}(eb + {i}u * es);"
        ));
    }
    code.push_str(&tw("wa", "sl + 1u", "jl", true));
    match powers {
        Powers::Read => code.push_str(&read(true)),
        Powers::Compute => code.push_str(&format!(
            "
        var wb: C{q};
        var wc: C{q};
        let neg = false;{compute}"
        )),
        Powers::ByParam => code.push_str(&format!(
            "
        var wb: C{q};
        var wc: C{q};
        var neg = false;
        if (prm.derive != 0u) {{{compute}
        }} else {{{}
        }}",
            read(false)
        )),
    }
    if dit {
        code.push_str(&format!(
            "
        let o = dit4_{q}(p0, cmul{q}(p1, wb), cmul{q}(p2, wa), cmul{q}(p3, wc), neg);
        p0 = o.a;
        p1 = o.b;
        p2 = o.c;
        p3 = o.d;"
        ));
    } else {
        code.push_str(&format!(
            "
        let o = dif4_{q}(p0, p1, p2, p3, neg);
        p0 = o.a;
        p1 = lcmul{q}(o.b, wb);
        p2 = lcmul{q}(o.c, wa);
        p3 = lcmul{q}(o.d, wc);"
        ));
    }
    for i in 0..4 {
        code.push_str(&format!(
            "
        put{q}(eb + {i}u * es, p{i});"
        ));
    }
    format!(
        "
fn grp{q}_2(sl: u32, lid: u32, lo: u32, lw: u32, c0: u32, m: u32) {{
    let s = sl + 1u;
    let hl = 1u << (sl - 1u);
    let es = hl << lw;
    for (var k = lid; k < {items}u; k = k + {WORKGROUP}u) {{
        let x = k & ((1u << lw) - 1u);
        let rk = k >> lw;
        let jl = rk & (hl - 1u);
        let eb = ((((rk >> (sl - 1u)) << s) + jl) << lw) + x;{code}
    }}
}}
",
        items = (1u32 << TAIL_LOG2B) >> 2,
    )
}

/// The loop that runs a head pass's stages, [`HEAD_RADIX_LOG2`] at a time, calling `pick` (from
/// [`head_groups`], using `sl` and `r`) for each group and then waiting at a barrier. The loop and
/// its barriers must be reached by the whole workgroup, so a pass that splits its invocations between
/// two fields puts the branch inside `pick`.
fn head_run(dit: bool, pick: &str) -> String {
    let radix = HEAD_RADIX_LOG2;
    if dit {
        format!(
            "var sl = 1u;
    while (sl <= m) {{
        let r = min(m + 1u - sl, {radix}u);
        {pick}
        workgroupBarrier();
        sl = sl + r;
    }}"
        )
    } else {
        format!(
            "var top = m;
    while (top > 0u) {{
        let r = min(top, {radix}u);
        let sl = top + 1u - r;
        {pick}
        workgroupBarrier();
        top = top - r;
    }}"
        )
    }
}

/// The [`Stage::Dif`], [`Stage::DifLoad`] or [`Stage::Dit`] shader: one pass of `m` stages over tiles
/// of strided rows.
fn head(kind: Head, w: &Words) -> String {
    let mode = w.mode;
    let fused = kind == Head::DitCarry;
    let dit = kind == Head::Dit || fused;
    let load = kind == Head::DifLoad;
    // DifLoad and DitCarry only ever run the first pass, which reads the powers; Dif and Dit run
    // any pass, and choose by the uniform `lo + m == lp`.
    let index = if load || fused {
        "let t = ((jr << lo) + c0 + x) << (m - st);"
    } else {
        "var t = ((hr - 1u + jr) << lo) + c0 + x;
                if (lo + m == prm.lp) { t = ((jr << lo) + c0 + x) << (m - st); }"
    };
    let mut fields = String::new();
    if fused {
        fields.push_str(&format!(
            "
@group(0) @binding(5) var<storage, read_write> words: array<{stored}>;
@group(0) @binding(6) var<storage, read_write> carries: array<{carry}>;
{split}{access}
// The GF(M31^2) results of the chunk this invocation carries (invocations below {tile_chunks}).
var<private> keep: array<C31, {CHUNK_POINTS}>;",
            stored = w.stored,
            carry = w.carry,
            split = w.split(),
            access = w.access(),
            tile_chunks = (1u32 << TAIL_LOG2B) / CHUNK_POINTS,
        ));
    }
    if load {
        fields.push_str(&format!(
            "
@group(0) @binding(1) var<storage, read> words: array<{stored}>;
@group(0) @binding(2) var<storage, read> carries: array<{carry}>;
@group(0) @binding(3) var<storage, read_write> flag: array<u32>;
{split}{access}{weigh}",
            stored = w.stored,
            carry = w.carry,
            split = w.split(),
            access = w.access(),
            weigh = w.weigh(),
        ));
    }
    for (q, word, b0) in [("31", point31(), 1), ("61", point61(mode), 3)] {
        let b0 = if load { b0 + 3 } else { b0 };
        let (group_fns, pick) = head_groups(q, dit, index, "lid", Powers::Read);
        let run = head_run(dit, &pick);
        let order = if dit {
            "half-size 2^lo up to 2^(lo + m - 1)"
        } else {
            "half-size 2^(lo + m - 1) down to 2^lo"
        };
        let fill = if load {
            format!(
                "
    // The tile from the words, in two steps. First every invocation weighs whole points, as
    // Stage::Load would (words 2i and 2i + 1 of point i, as the words stand).
    for (var e = lid; e < {points}u; e = e + {WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        {point}
        put{q}(e, C{q}(weigh{q}(d0, 2u * i), weigh{q}(d1, 2u * i + 1u)));
    }}
    workgroupBarrier();
    // Then carry pass 2 of the previous squaring, as Stage::Carry2 runs it: one invocation per
    // chunk (CARRY_CHUNK words, {CHUNK_POINTS} points; a row of 2^lw points holds 2^lc whole chunks)
    // settles the carry out of the previous chunk into this chunk's first words, while it is
    // nonzero, and weighs those words again; the flag is set if it runs past the chunk. The settled
    // words are not written back: the next Carry1 overwrites them. Each chunk's elements belong to
    // its invocation alone.
    let lc = lw - {lcp}u;
    let chunks = (prm.n + {CARRY_CHUNK}u - 1u) / {CARRY_CHUNK}u;
    for (var c = lid; c < {tile_chunks}u; c = c + {WORKGROUP}u) {{
        let x0 = (c & ((1u << lc) - 1u)) << {lcp}u;
        let e0 = ((c >> lc) << lw) + x0;
        let j0 = 2u * (hi + ((c >> lc) << lo) + c0 + x0);
        var carry = carries[(j0 / {CARRY_CHUNK}u + chunks - 1u) % chunks];
        for (var k = 0u; k < {CARRY_CHUNK}u && {nonzero}; k = k + 1u) {{
            let j = j0 + k;
            let sp = {carried};
            carry = sp.carry;
            var v = get{q}(e0 + k / 2u);
            if ((k & 1u) == 0u) {{ v.re = weigh{q}(sp.d, j); }} else {{ v.im = weigh{q}(sp.d, j); }}
            put{q}(e0 + k / 2u, v);
        }}
        if ({nonzero}) {{ flag[0] = 1u; }}
    }}",
                points = 1u32 << TAIL_LOG2B,
                lcp = CHUNK_POINTS.trailing_zeros(),
                tile_chunks = (1u32 << TAIL_LOG2B) / CHUNK_POINTS,
                nonzero = w.nonzero("carry"),
                carried = w.carried(&w.read("j"), "j"),
                point = w.read_point(),
            )
        } else {
            format!(
                "
    for (var e = lid; e < {points}u; e = e + {WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        put{q}(e, ld{q}(data{q}[i]));
    }}",
                points = 1u32 << TAIL_LOG2B,
            )
        };
        let store = if !fused {
            format!(
                "
    for (var e = lid; e < {points}u; e = e + {WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        let c = get{q}(e);
        data{q}[i] = st{q}(c);
    }}",
                points = 1u32 << TAIL_LOG2B,
            )
        } else if q == "31" {
            let mut s = format!(
                "
    // Keep the chunk this invocation carries: the tile holds GF(M61^2) next.
    if (lid < {tile_chunks}u) {{
        {chunk}",
                tile_chunks = (1u32 << TAIL_LOG2B) / CHUNK_POINTS,
                chunk = chunk_of("lid"),
            );
            for e in 0..CHUNK_POINTS {
                s.push_str(&format!("\n        keep[{e}] = get31(e0 + {e}u);"));
            }
            s.push_str("\n    }");
            s
        } else {
            String::new()
        };
        fields.push_str(&format!(
            "
@group(0) @binding({b0}) var<storage, read_write> data{q}: array<{word}>;
@group(0) @binding({b1}) var<storage, read> tab{q}: array<{word}>;

// Tile g of GF(M{q}^2): rows r < 2^m at stride 2^lo, each 2^lw consecutive points from column c0;
// tile element e = r 2^lw + x is point hi + r 2^lo + c0 + x. A row is lw >= 3 bits wide and starts
// at a multiple of 2^lw, and lo >= TAIL_LOG2B - 1 >= lw (m >= 1), so c0 + x < 2^lo. The {order}
// stages only pair rows r0 and r0 + 2^(s - 1) of one column, with the twiddle of the separate stage:
// j = (point index) mod 2^(lo + s - 1) = jr 2^lo + c0 + x, w^(j 2^lp / 2^(lo + s)), entry
// (2^(s - 1) - 1) 2^lo + j = (hr - 1 + jr) 2^lo + c0 + x of the pass's table (`head_twiddles`), or
// in the first pass (lo + m = lp: entries 2^(m - s) apart) entry j 2^(lp - lo - s) of the powers.
{group_fns}
fn head{q}(g: u32, lid: u32) {{
    let m = prm.m;
    let lo = prm.log2h;
    let lw = {TAIL_LOG2B}u - m;
    let cols = lo - lw;
    let c0 = (g & ((1u << cols) - 1u)) << lw;
    let hi = (g >> cols) << (lo + m);{fill}
    workgroupBarrier();
    {run}{store}
}}
",
            b1 = b0 + 1,
        ));
    }
    if fused {
        fields.push_str(&dit_carry(w));
        return format!(
            "{prefix}{tile}{fields}",
            prefix = prefix(mode),
            tile = tile_wgsl(mode),
        );
    }
    format!(
        "{prefix}{tile}{fields}{main}",
        prefix = prefix(mode),
        tile = tile_wgsl(mode),
        main = by_workgroup("head", WORKGROUP),
    )
}

/// The chunk of a head tile that invocation `c` handles in [`Stage::DifLoad`] and
/// [`Stage::DitCarry`]: its first tile element `e0` and first word `j0`. Needs `lw`, `lo`, `c0` and
/// `hi` in scope.
fn chunk_of(c: &str) -> String {
    let lcp = CHUNK_POINTS.trailing_zeros();
    format!(
        "let lc = lw - {lcp}u;
        let x0 = ({c} & ((1u << lc) - 1u)) << {lcp}u;
        let e0 = (({c} >> lc) << lw) + x0;
        let j0 = 2u * (hi + (({c} >> lc) << lo) + c0 + x0);"
    )
}

/// The rest of [`Stage::DitCarry`] after `head31` and `head61`: carry pass 1 of each chunk of the
/// tile, as [`Stage::Carry1`] runs it, from the GF(M31^2) results kept in registers and the
/// GF(M61^2) results still in the tile; and the entry point, which runs both fields' passes in one
/// workgroup, one after the other in the tile.
fn dit_carry(w: &Words) -> String {
    let steps = carry_steps(w, |e| format!("keep[{e}]"));
    format!(
        "
// Carry pass 1 of the chunks of tile g, one invocation each, as Stage::Carry1 runs it.
fn carry1(g: u32, lid: u32) {{
    let m = prm.m;
    let lo = prm.log2h;
    let lw = {TAIL_LOG2B}u - m;
    let cols = lo - lw;
    let c0 = (g & ((1u << cols) - 1u)) << lw;
    let hi = (g >> cols) << (lo + m);
    if (lid < {tile_chunks}u) {{
        {chunk}
        var carry = {zero};{start}{steps}
        carries[j0 / {CARRY_CHUNK}u] = carry;
    }}
}}

@compute @workgroup_size({WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let g = wid.y * nwg.x + wid.x;
    if (g >= prm.count) {{ return; }}
    head31(g, lid);
    workgroupBarrier();
    head61(g, lid);
    workgroupBarrier();
    carry1(g, lid);
}}
",
        tile_chunks = (1u32 << TAIL_LOG2B) / CHUNK_POINTS,
        chunk = chunk_of("lid"),
        start = w.write_start(),
        zero = w.zero,
    )
}

/// Carry pass 1 of one chunk, unrolled: word `j0 + k` from the GF(M31^2) point `r31(k / 2)` (a WGSL
/// expression) and the GF(M61^2) point `e0 + k / 2` of the tile, as [`Stage::Carry1`] does it.
/// Needs `j0`, `e0` and `var carry` in scope.
fn carry_steps(w: &Words, r31: impl Fn(u32) -> String) -> String {
    let add = if w.emulated() {
        "wadd(v.lo, carry)"
    } else {
        "v.lo + carry"
    };
    let split = match w.width {
        WordWidth::Narrow => "split",
        _ => "splitw",
    };
    let mut steps = String::new();
    for k in 0..CARRY_CHUNK as u32 {
        let (e, part) = (k / 2, if k % 2 == 0 { "re" } else { "im" });
        steps.push_str(&format!(
            "
        {{
            let j = j0 + {k}u;
            let r31 = shl31({p31}.{part}, unshift(j, 31u, prm.e31));
            let r61 = shl61(get61(e0 + {e}u).{part}, unshift(j, 61u, prm.e61));
            let v = crt(r31, r61);
            let sp = {split}(v.hi, {add}, bits(j));
            {store}
            carry = sp.carry;
        }}",
            p31 = r31(e),
            store = w.write_next("sp.d"),
        ));
    }
    steps
}

/// Invocations of [`Stage::DitCarry24`]: [`WORKGROUP`] in each field.
pub const TWO_FIELD_WORKGROUP: u32 = 2 * WORKGROUP;

/// Workgroup memory of both fields' tiles, [`Stage::DifLoad24`]'s: a tile of `2^TAIL_LOG2B` points in
/// each field, 8 bytes a GF(M31^2) point and 16 a GF(M61^2) point.
pub const TWO_FIELD_TILE_BYTES: u32 = 24 << TAIL_LOG2B;

/// Workgroup memory of [`Stage::DitCarry24`]: [`TWO_FIELD_TILE_BYTES`] and a `u32` counter, which
/// lets a workgroup whose carries all settle by speculation skip the rounds that settle the rest.
pub const DIT_CARRY24_BYTES: u32 = TWO_FIELD_TILE_BYTES + 4;

/// [`Stage::DitCarry24`]: [`Stage::DitCarry`] with both fields' tiles in workgroup memory at once,
/// so both passes run in parallel, half the invocations in each field.
fn dit_carry24(w: &Words) -> String {
    let mode = w.mode;
    let p61 = point61(mode);
    // One tile per field: 2 u32 a GF(M31^2) point, 4 a GF(M61^2) point.
    let tiles = format!(
        "
var<workgroup> t31: array<u32, {w31}>;
var<workgroup> t61: array<u32, {w61}>;
// The invocations of the carry whose speculation did not settle their carry (see parallel_carry).
var<workgroup> unsettled: atomic<u32>;{access}",
        w31 = 2u32 << TAIL_LOG2B,
        w61 = 4u32 << TAIL_LOG2B,
        access = tile_access(mode, "t31", "t61"),
    );
    let carry1 = parallel_carry(w);
    // Only ever the first pass: the powers, as in Stage::Dit.
    let index = "let t = ((jr << lo) + c0 + x) << (m - st);";
    let (fns31, pick31) = head_groups("31", true, index, "l", Powers::ByParam);
    let (fns61, pick61) = head_groups("61", true, index, "l", Powers::ByParam);
    let run = head_run(
        true,
        &format!("if (in61) {{ {pick61} }} else {{ {pick31} }}"),
    );
    format!(
        "{prefix}{tiles}
@group(0) @binding(1) var<storage, read> data31: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> tab31: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> data61: array<{p61}>;
@group(0) @binding(4) var<storage, read> tab61: array<{p61}>;
@group(0) @binding(5) var<storage, read_write> words: array<{stored}>;
@group(0) @binding(6) var<storage, read_write> carries: array<{carry}>;
{split}{access}
// Tile g as in Stage::Dit, in both fields at once: invocations below {WORKGROUP} in GF(M31^2), the
// rest in GF(M61^2). Then carry pass 1 of each chunk from both tiles, four invocations a chunk.
{fns31}{fns61}
@compute @workgroup_size({TWO_FIELD_WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let g = wid.y * nwg.x + wid.x;
    if (g >= prm.count) {{ return; }}
    let in61 = lid >= {WORKGROUP}u;
    let l = lid % {WORKGROUP}u;
    let m = prm.m;
    let lo = prm.log2h;
    let lw = {TAIL_LOG2B}u - m;
    let cols = lo - lw;
    let c0 = (g & ((1u << cols) - 1u)) << lw;
    let hi = (g >> cols) << (lo + m);
    for (var e = l; e < {points}u; e = e + {WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        if (in61) {{
            put61(e, ld61(data61[i]));
        }} else {{
            put31(e, ld31(data31[i]));
        }}
    }}
    if (lid == 0u) {{ atomicStore(&unsettled, 0u); }}
    workgroupBarrier();
    {run}{carry1}
}}
",
        prefix = prefix(mode),
        stored = w.stored,
        access = w.access(),
        carry = w.carry,
        split = w.split(),
        points = 1u32 << TAIL_LOG2B,
    )
}

/// [`Stage::DifLoad24`]: [`Stage::DifLoad`] with both fields' tiles in workgroup memory at once, so
/// each word is read once for both fields, each chunk's carry is settled once for both, and the two
/// fields' passes run in parallel, half the invocations in each.
fn dif_load24(w: &Words) -> String {
    let mode = w.mode;
    let p61 = point61(mode);
    let tiles = format!(
        "
var<workgroup> t31: array<u32, {w31}>;
var<workgroup> t61: array<u32, {w61n}>;{access}",
        w31 = 2u32 << TAIL_LOG2B,
        w61n = 4u32 << TAIL_LOG2B,
        access = tile_access(mode, "t31", "t61"),
    );
    // Only ever the first pass: the powers, as in Stage::DifLoad.
    let index = "let t = ((jr << lo) + c0 + x) << (m - st);";
    let (fns31, pick31) = head_groups("31", false, index, "l", Powers::Compute);
    let (fns61, pick61) = head_groups("61", false, index, "l", Powers::Compute);
    let run = head_run(
        false,
        &format!("if (in61) {{ {pick61} }} else {{ {pick31} }}"),
    );
    format!(
        "{prefix}{tiles}
@group(0) @binding(1) var<storage, read> words: array<{stored}>;
@group(0) @binding(2) var<storage, read> carries: array<{carry}>;
@group(0) @binding(3) var<storage, read_write> flag: array<u32>;
@group(0) @binding(4) var<storage, read_write> data31: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> tab31: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> data61: array<{p61}>;
@group(0) @binding(7) var<storage, read> tab61: array<{p61}>;
{split}{access}{weigh}
{fns31}{fns61}
// Tile g as in Stage::DifLoad, in both fields at once: invocations below {WORKGROUP} in GF(M31^2), the
// rest in GF(M61^2) for the transform; the load and the carry settle serve both.
@compute @workgroup_size({TWO_FIELD_WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let g = wid.y * nwg.x + wid.x;
    if (g >= prm.count) {{ return; }}
    let in61 = lid >= {WORKGROUP}u;
    let l = lid % {WORKGROUP}u;
    let m = prm.m;
    let lo = prm.log2h;
    let lw = {TAIL_LOG2B}u - m;
    let cols = lo - lw;
    let c0 = (g & ((1u << cols) - 1u)) << lw;
    let hi = (g >> cols) << (lo + m);
    // The tile from the words, in two steps. First every invocation weighs whole points into both
    // fields, as Stage::Load would (words 2i and 2i + 1 of point i, as the words stand).
    for (var e = lid; e < {points}u; e = e + {TWO_FIELD_WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        {point}
        put31(e, C31(weigh31(d0, 2u * i), weigh31(d1, 2u * i + 1u)));
        put61(e, C61(weigh61(d0, 2u * i), weigh61(d1, 2u * i + 1u)));
    }}
    workgroupBarrier();
    // Then carry pass 2 of the previous squaring, as Stage::DifLoad runs it, once for both fields:
    // one invocation per chunk ({CHUNK_POINTS} points) settles the carry out of the previous chunk into
    // this chunk's first words, while it is nonzero, and weighs those words again in both tiles; the
    // flag is set if it runs past the chunk. Each chunk's elements belong to its invocation alone.
    let lc = lw - {lcp}u;
    let chunks = (prm.n + {CARRY_CHUNK}u - 1u) / {CARRY_CHUNK}u;
    for (var c = lid; c < {tile_chunks}u; c = c + {TWO_FIELD_WORKGROUP}u) {{
        let x0 = (c & ((1u << lc) - 1u)) << {lcp}u;
        let e0 = ((c >> lc) << lw) + x0;
        let j0 = 2u * (hi + ((c >> lc) << lo) + c0 + x0);
        var carry = carries[(j0 / {CARRY_CHUNK}u + chunks - 1u) % chunks];
        for (var k = 0u; k < {CARRY_CHUNK}u && {nonzero}; k = k + 1u) {{
            let j = j0 + k;
            let sp = {carried};
            carry = sp.carry;
            var a = get31(e0 + k / 2u);
            var b = get61(e0 + k / 2u);
            if ((k & 1u) == 0u) {{
                a.re = weigh31(sp.d, j);
                b.re = weigh61(sp.d, j);
            }} else {{
                a.im = weigh31(sp.d, j);
                b.im = weigh61(sp.d, j);
            }}
            put31(e0 + k / 2u, a);
            put61(e0 + k / 2u, b);
        }}
        if ({nonzero}) {{ flag[0] = 1u; }}
    }}
    workgroupBarrier();
    {run}
    for (var e = l; e < {points}u; e = e + {WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        if (in61) {{
            let c = get61(e);
            data61[i] = st61(c);
        }} else {{
            let c = get31(e);
            data31[i] = st31(c);
        }}
    }}
}}
",
        prefix = prefix(mode),
        stored = w.stored,
        access = w.access(),
        carry = w.carry,
        split = w.split(),
        weigh = w.weigh(),
        points = 1u32 << TAIL_LOG2B,
        lcp = CHUNK_POINTS.trailing_zeros(),
        tile_chunks = (1u32 << TAIL_LOG2B) / CHUNK_POINTS,
        nonzero = w.nonzero("carry"),
        carried = w.carried(&w.read("j"), "j"),
        point = w.read_point(),
    )
}

/// Invocations of [`Stage::DitCarry24`] that share one carry chunk: each takes
/// `CARRY_CHUNK / CARRY_LANES` consecutive words of it.
const CARRY_LANES: u32 = 4;

/// The end of [`Stage::DitCarry24`]: carry pass 1 of the tile's chunks, [`CARRY_LANES`] invocations
/// a chunk, each on [`CARRY_CHUNK`]` / CARRY_LANES` consecutive words, with the same words and carries
/// as [`Stage::Carry1`]'s one invocation a chunk.
///
/// Carry pass 1 is `(d_j, c_j) = split(hi_j, lo_j + c_(j-1), b_j)` from `c = 0` at the chunk's start.
/// As `lo_j - d0_j` is a multiple of `2^b_j` for `(d0_j, k_j) = split(hi_j, lo_j, b_j)`, the digit
/// `d_j` is that of `split(0, d0_j + c_(j-1), b_j)` and `c_j` is `k_j` plus its carry (every term
/// fits an `i64`: `|lo| < 2^62`, and `|d0|`, `|c|` are far smaller). So every invocation first splits
/// its words from a zero carry, the costly part (unweighting, CRT, split), all in parallel; then, in
/// `CARRY_LANES` rounds, the invocations of each chunk in turn take the carry left by the one before
/// (in `t31`, free once the tiles are read), re-split only `d0 + c`, and pass the carry on; the last
/// stores it in `carries`. The words are written at the end, all invocations at once.
///
/// The rounds are the costly part that is left: a chain of `CARRY_CHUNK` re-splits, one invocation
/// of a chunk at a time. But an invocation's carry out hardly depends on its carry in, whose weight
/// shrinks by `2^b` a word. The carry out is a nondecreasing function of the carry
/// in (each re-split's carry is `floor((x + 2^(b - 1)) / 2^b)`, and each step adds it to `k`), and
/// every carry in is below `B = 2^62` in size (as above; with `±B` in its place every term still
/// fits an `i64`). So each invocation also runs its words' chain from a carry of `-B` and of `B`: when
/// the two carries out agree, its carry out is the same for every carry in it can get, and equals the
/// one from a zero carry, which it shares in `t61`. When that holds for every invocation of a chunk
/// but its first and last (the first's carry in is zero, and nothing depends on the last's carry
/// out), each invocation takes the carry out of the one before as its carry in, exactly, and runs its
/// chain once, all at the same time. A chunk where it does not hold runs the rounds, and only then
/// does the workgroup wait for them (`unsettled`). At 31 bits a word or more that is rare: the two
/// chains' carries are within 2 of each other after two words, and their ends differ about once in
/// `2^60` invocations. With few bits a word it is common, slower but as exact. A nonzero
/// `prm.rounds` (a test hook) sends every chunk through the rounds.
fn parallel_carry(w: &Words) -> String {
    let per = CARRY_CHUNK as u32 / CARRY_LANES;
    let emulated = w.emulated();
    let (split, digit) = match w.width {
        WordWidth::Narrow => ("split", "i32"),
        _ => ("splitw", w.word),
    };
    // `d0 + c` in the carry's type, and `k + carry`.
    let widen = match (emulated, w.width) {
        (false, WordWidth::Narrow) => "i64(d[I])",
        (true, WordWidth::Narrow) => "wfromi(d[I])",
        _ => "d[I]",
    };
    let (add, plus) = if emulated {
        (format!("wadd({widen}, carry)"), "wadd(k[I], s.carry)")
    } else {
        (format!("{widen} + carry"), "k[I] + s.carry")
    };
    // The carry between rounds, as two u32 in `t31`.
    let (stash, unstash) = if emulated {
        (
            "t31[2u * ci] = carry.x; t31[2u * ci + 1u] = carry.y;",
            "carry = W(t31[2u * ci], t31[2u * ci + 1u]);",
        )
    } else {
        (
            "t31[2u * ci] = u32(u64(carry)); t31[2u * ci + 1u] = u32(u64(carry) >> 32u);",
            "carry = i64(u64(t31[2u * ci]) | (u64(t31[2u * ci + 1u]) << 32u));",
        )
    };
    let mut first = String::new();
    let mut fix = String::new();
    for i in 0..per {
        let (pt, part) = (i / 2, if i % 2 == 0 { "re" } else { "im" });
        first.push_str(&format!(
            "
    {{
        let j = j1 + {i}u;
        let r31 = shl31(get31(e1 + {pt}u).{part}, unshift(j, 31u, prm.e31));
        let r61 = shl61(get61(e1 + {pt}u).{part}, unshift(j, 61u, prm.e61));
        let v = crt(r31, r61);
        nb[{i}] = bits(j);
        let s = {split}(v.hi, v.lo, nb[{i}]);
        d[{i}] = s.d;
        k[{i}] = s.carry;
    }}"
        ));
        fix.push_str(&format!(
            "
            {{
                let s = {split}({zero}, {add}, nb[{i}]);
                dd[{i}] = s.d;
                carry = {plus};
            }}",
            zero = w.zero,
            add = add.replace('I', &i.to_string()),
            plus = plus.replace('I', &i.to_string()),
        ));
    }
    // The chain of re-splits from carry `cin`, its carry out into `out`, and its digits into `dd`
    // when `digits`.
    let chain = |cin: &str, out: &str, digits: bool| -> String {
        let mut c = format!(
            "
    {{
        var carry = {cin};"
        );
        for i in 0..per {
            c.push_str(&format!(
                "
        {{
            let s = {split}({zero}, {add}, nb[{i}]);{put}
            carry = {plus};
        }}",
                zero = w.zero,
                add = add.replace('I', &i.to_string()),
                plus = plus.replace('I', &i.to_string()),
                put = if digits {
                    format!(" dd[{i}] = s.d;")
                } else {
                    String::new()
                },
            ));
        }
        c.push_str(&format!(
            "
        {out} = carry;
    }}"
        ));
        c
    };
    // `B` and `-B` in the carry's type; equality; a carry as two u32 at `t61[q]` and back.
    let (big, minus_big, same, share, take) = if emulated {
        (
            "W(0u, 0x40000000u)",
            "W(0u, 0xc0000000u)",
            "hi_out.x == lo_out.x && hi_out.y == lo_out.y",
            "t61[q] = out0.x; t61[q + 1u] = out0.y;",
            "W(t61[q], t61[q + 1u])",
        )
    } else {
        (
            "(i64(1) << 62u)",
            "-(i64(1) << 62u)",
            "hi_out == lo_out",
            "t61[q] = u32(u64(out0)); t61[q + 1u] = u32(u64(out0) >> 32u);",
            "i64(u64(t61[q]) | (u64(t61[q + 1u]) << 32u))",
        )
    };
    let speculate = format!(
        "
    var out0: {carry_t};
    var lo_out: {carry_t};
    var hi_out: {carry_t};{c0}{cm}{cp}",
        carry_t = w.carry,
        c0 = chain(w.zero, "out0", false),
        cm = chain(minus_big, "lo_out", false),
        cp = chain(big, "hi_out", false),
    );
    let certain: String = (1..CARRY_LANES - 1)
        .map(|l| format!(" && t61[3u * (ci * {CARRY_LANES}u + {l}u) + 2u] != 0u"))
        .collect();
    let store: String = match w.width {
        WordWidth::Medium => {
            let low: String = (0..per)
                .map(|i| format!("\n    words[j1 + {i}u] = low_of(dd[{i}]);"))
                .collect();
            let tops = (0..per).fold("0u".to_string(), |t, i| {
                format!("with_top({t}, dd[{i}], {i}u)")
            });
            format!("{low}\n    words[prm.n + (j1 >> 2u)] = {tops};")
        }
        _ => (0..per)
            .map(|i| format!("\n    words[j1 + {i}u] = dd[{i}];"))
            .collect(),
    };
    format!(
        "
    // Carry pass 1: chunk ci of the tile, words {per} r .. {per} r + {last} of it (see parallel_carry).
    let ci = lid / {CARRY_LANES}u;
    let r = lid % {CARRY_LANES}u;
    {chunk}
    let e1 = e0 + {pts_per}u * r;
    let j1 = j0 + {per}u * r;
    var d: array<{digit}, {per}>;
    var k: array<{carry_t}, {per}>;
    var nb: array<u32, {per}>;
    var dd: array<{digit}, {per}>;{first}
    // The carry out from a zero carry in, and from -B and B (see parallel_carry); `unsettled` counts
    // the middle invocations whose two carries out differ.{speculate}
    let settled = {same};
    if (!settled && r > 0u && r < {lanes_last}u) {{ atomicAdd(&unsettled, 1u); }}
    // The tiles are read: t61 takes each invocation's carry out and whether it is settled.
    workgroupBarrier();
    {{
        let q = 3u * lid;
        {share}
        t61[q + 2u] = select(0u, 1u, settled);
    }}
    let rounds = workgroupUniformLoad(&unsettled) != 0u || prm.rounds != 0u;
    let sure = prm.rounds == 0u{certain};
    if (sure) {{
        var cin = {zero};
        if (r > 0u) {{
            let q = 3u * (lid - 1u);
            cin = {take};
        }}
        var cout: {carry_t};{fin}
        if (r == {lanes_last}u) {{
            carries[j0 / {CARRY_CHUNK}u] = cout;
        }}
    }}
    // The chunks whose carries the speculation did not settle: the rounds, when there are any.
    if (rounds) {{
    for (var turn = 0u; turn < {CARRY_LANES}u; turn = turn + 1u) {{
        if (!sure && r == turn) {{
            var carry = {zero};
            if (r > 0u) {{ {unstash} }}{fix}
            if (r == {lanes_last}u) {{
                carries[j0 / {CARRY_CHUNK}u] = carry;
            }} else {{
                {stash}
            }}
        }}
        workgroupBarrier();
    }}
    }}{store}",
        last = per - 1,
        pts_per = per / 2,
        lanes_last = CARRY_LANES - 1,
        chunk = chunk_of("ci"),
        carry_t = w.carry,
        zero = w.zero,
        fin = chain("cin", "cout", true),
    )
}

const _: () = assert!(
    CARRY_CHUNK as u32 == 4 * CARRY_LANES,
    "an invocation of parallel_carry writes the top bytes of its four words as one u32"
);

const _: () = assert!(
    3 * TWO_FIELD_WORKGROUP <= 4 << TAIL_LOG2B,
    "parallel_carry shares three u32 an invocation in the GF(M61^2) tile"
);

const _: () = assert!(
    (CARRY_CHUNK as u32).is_multiple_of(2 * CARRY_LANES)
        && CARRY_LANES * (1u32 << TAIL_LOG2B) / CHUNK_POINTS == TWO_FIELD_WORKGROUP,
    "the two-field pass has one invocation per CARRY_LANES-th of a chunk, whole points each"
);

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

    const N: Int64Mode = Int64Mode::Native;
    const NARROW: WordWidth = WordWidth::Narrow;
    const WIDTHS: [WordWidth; 3] = [WordWidth::Narrow, WordWidth::Medium, WordWidth::Wide];

    /// Every stage in every word width, once for the stages that do not depend on it.
    fn stages_and_widths() -> Vec<(Stage, WordWidth)> {
        Stage::ALL
            .into_iter()
            .flat_map(|s| {
                match s {
                    Stage::Load
                    | Stage::LoadCarry
                    | Stage::DifLoad
                    | Stage::DifLoad24
                    | Stage::DitCarry
                    | Stage::DitCarry24
                    | Stage::Carry1
                    | Stage::Dft3Carry
                    | Stage::Carry2 => WIDTHS.to_vec(),
                    _ => vec![NARROW],
                }
                .into_iter()
                .map(move |w| (s, w))
            })
            .collect()
    }

    /// Rust models of the GF(M61) helpers and the lazy radix-4 and radix-8 butterflies of [`BUTTERFLY_WGSL`],
    /// expression for expression, in checked `u64` arithmetic: an overflow or an underflow panics, so a
    /// bound the WGSL relies on that fails shows here. Reference values are exact (`u128`).
    mod lazy {
        pub const M: u64 = (1 << 61) - 1;
        pub type C = (u64, u64);

        fn add(a: u64, b: u64) -> u64 {
            a.checked_add(b).expect("u64 add overflows")
        }
        fn sub(a: u64, b: u64) -> u64 {
            a.checked_sub(b).expect("u64 sub underflows")
        }
        pub fn red61(s: u64) -> u64 {
            let t = (s & M) + (s >> 61);
            if t >= M { t - M } else { t }
        }
        pub fn sub61(a: u64, b: u64) -> u64 {
            if a < b { a + M - b } else { a - b }
        }
        /// `lmul61`: the fold of the product's sum, at most `M + 7`.
        pub fn lmul61(a: u64, b: u64) -> u64 {
            let (a0, a1, b0, b1) = (a & 0xffff_ffff, a >> 32, b & 0xffff_ffff, b >> 32);
            let p00 = a0 * b0;
            let mid = add(add(a0 * b1, a1 * b0), p00 >> 32);
            let p11 = a1.checked_mul(8 * b1).expect("p11 8 overflows");
            let s = add(
                add(p11, mid >> 29),
                ((mid & 0x1fff_ffff) << 32) | (p00 & 0xffff_ffff),
            );
            let t = lfold(s);
            assert!(t <= M + 7, "lmul61's fold");
            t
        }
        pub fn mul61(a: u64, b: u64) -> u64 {
            let t = lmul61(a, b);
            if t >= M { t - M } else { t }
        }
        /// The two reductions that combine the three products of `cmul61` and `lcmul61`.
        fn combine(rr: u64, ii: u64, k: u64) -> C {
            (red61(lsub2m(rr, ii)), red61(lsub4m(k, ladd(rr, ii))))
        }
        /// `cmul61`: both operands reduced.
        pub fn cmul(a: C, b: C) -> C {
            assert!(a.0 < M && a.1 < M && b.0 < M && b.1 < M);
            let rr = lmul61(a.0, b.0);
            let ii = lmul61(a.1, b.1);
            let k = lmul61(ladd(a.0, a.1), ladd(b.0, b.1));
            combine(rr, ii, k)
        }
        /// `csq61`: `a` reduced; the products' operands unreduced sums.
        pub fn csq(a: C) -> C {
            assert!(a.0 < M && a.1 < M);
            (
                mul61(ladd(a.0, a.1), lsubm(a.0, a.1)),
                mul61(ladd(a.0, a.0), a.1),
            )
        }
        fn ladd(a: u64, b: u64) -> u64 {
            add(a, b)
        }
        fn lsubm(a: u64, b: u64) -> u64 {
            assert!(b <= M);
            sub(add(a, M), b)
        }
        fn lsub2m(a: u64, b: u64) -> u64 {
            assert!(b <= 2 * M);
            sub(add(add(a, M), M), b)
        }
        fn lneg2m(a: u64) -> u64 {
            assert!(a <= 2 * M);
            2 * M - a
        }
        fn lfold(a: u64) -> u64 {
            (a & M) + (a >> 61)
        }
        /// `lcmul61`: `a` below 2^63 a part, `w` reduced.
        pub fn lcmul(a: C, w: C) -> C {
            assert!(a.0 < 1 << 63 && a.1 < 1 << 63 && w.0 < M && w.1 < M);
            let rr = lmul61(a.0, w.0);
            let ii = lmul61(a.1, w.1);
            let (x, y) = (lfold(ladd(a.0, a.1)), ladd(w.0, w.1));
            assert!(x < 1 << 62 && y < 1 << 62, "the third product's operands");
            let k = lmul61(x, y);
            combine(rr, ii, k)
        }
        fn csel(a: C, b: C, f: bool) -> C {
            if f { b } else { a }
        }
        fn cc(f: fn(u64, u64) -> u64, a: C, b: C) -> C {
            (f(a.0, b.0), f(a.1, b.1))
        }
        /// `dif4_61`: `(a, b, c, d)` as the WGSL gives them.
        pub fn dif4(p: [C; 4], neg: bool) -> [C; 4] {
            let y0 = cc(ladd, p[0], p[2]);
            let y1 = cc(ladd, p[1], p[3]);
            let d = cc(lsubm, p[0], p[2]);
            let e = (lsubm(p[3].1, p[1].1), lsubm(p[1].0, p[3].0));
            let (ds, es) = (csel(d, e, neg), csel(e, d, neg));
            [
                (red61(ladd(y0.0, y1.0)), red61(ladd(y0.1, y1.1))),
                cc(lsub2m, y0, y1),
                cc(ladd, d, e),
                cc(lsub2m, ds, es),
            ]
        }
        /// `dit4_61`: the four outputs.
        pub fn dit4(p0: C, bb: C, c: C, dd: C, neg: bool) -> [C; 4] {
            let ab = cc(ladd, p0, bb);
            let amb = cc(lsubm, p0, bb);
            let s1 = cc(ladd, c, dd);
            let s2 = cc(lsubm, c, dd);
            let cd = csel(s1, s2, neg);
            let zs = csel(s2, s1, neg);
            let z = (zs.1, lneg2m(zs.0));
            let r = |v: C| (red61(v.0), red61(v.1));
            [
                r(cc(ladd, ab, cd)),
                r(cc(ladd, amb, z)),
                r(cc(lsub2m, ab, cd)),
                r(cc(lsub2m, amb, z)),
            ]
        }
        const M4: u64 = (1 << 63) - 4;
        fn lsub4m(a: u64, b: u64) -> u64 {
            assert!(b <= M4);
            sub(add(a, M4), b)
        }
        fn lneg4m(a: u64) -> u64 {
            assert!(a <= M4);
            M4 - a
        }
        fn red(a: C) -> C {
            (red61(a.0), red61(a.1))
        }
        fn rot30(a: u64) -> u64 {
            ((u128::from(a) << 30) % u128::from(M)) as u64
        }
        /// The reduced helpers the butterflies call on reduced values: `csub61`, `cmuli61`,
        /// `cmulr61` (times r = 2^30 (1 + i)) and `cmulnr61` (times r^-1 = 2^30 (1 - i)).
        fn rcsub(a: C, b: C) -> C {
            assert!(a.0 < M && a.1 < M && b.0 < M && b.1 < M);
            (sub61(a.0, b.0), sub61(a.1, b.1))
        }
        fn rcmuli(a: C) -> C {
            assert!(a.0 < M && a.1 < M);
            (sub61(0, a.1), a.0)
        }
        fn rcmulni(a: C) -> C {
            assert!(a.0 < M && a.1 < M);
            (a.1, sub61(0, a.0))
        }
        fn rcmulr(a: C) -> C {
            assert!(a.0 < M && a.1 < M);
            (rot30(sub61(a.0, a.1)), rot30((a.0 + a.1) % M))
        }
        fn rcmulnr(a: C) -> C {
            assert!(a.0 < M && a.1 < M);
            (rot30((a.0 + a.1) % M), rot30(sub61(a.1, a.0)))
        }
        /// `dif8_61`: the eight outputs, before their twiddles.
        pub fn dif8(x: [C; 8]) -> [C; 8] {
            assert!(x.iter().all(|c| c.0 < M && c.1 < M));
            let y: Vec<C> = (0..4).map(|m| cc(ladd, x[m], x[m + 4])).collect();
            let z0 = rcsub(x[0], x[4]);
            let z1 = rcmulr(rcsub(x[1], x[5]));
            let z2 = rcmuli(rcsub(x[2], x[6]));
            let z3 = rcmuli(rcmulr(rcsub(x[3], x[7])));
            let u0 = cc(ladd, y[0], y[2]);
            let u1 = cc(ladd, y[1], y[3]);
            let u2 = cc(lsub2m, y[0], y[2]);
            let u3 = (lsub2m(y[3].1, y[1].1), lsub2m(y[1].0, y[3].0));
            let v0 = cc(ladd, z0, z2);
            let v1 = cc(ladd, z1, z3);
            let v2 = cc(lsubm, z0, z2);
            let v3 = (lsubm(z3.1, z1.1), lsubm(z1.0, z3.0));
            let f = |c: C| (lfold(c.0), lfold(c.1));
            [
                red(cc(ladd, u0, u1)),
                f(cc(lsub4m, u0, u1)),
                f(cc(ladd, u2, u3)),
                f(cc(lsub4m, u2, u3)),
                cc(ladd, v0, v1),
                cc(lsub2m, v0, v1),
                cc(ladd, v2, v3),
                cc(lsub2m, v2, v3),
            ]
        }
        /// `dit8_61`: from the eight products, reduced.
        pub fn dit8(x: [C; 8]) -> [C; 8] {
            assert!(x.iter().all(|c| c.0 < M && c.1 < M));
            let c0 = cc(ladd, x[0], x[1]);
            let c1 = cc(lsubm, x[0], x[1]);
            let c2 = cc(ladd, x[2], x[3]);
            let c3 = (lsubm(x[2].1, x[3].1), lsubm(x[3].0, x[2].0));
            let c4 = cc(ladd, x[4], x[5]);
            let c5 = cc(lsubm, x[4], x[5]);
            let c6 = cc(ladd, x[6], x[7]);
            let c7 = (lsubm(x[6].1, x[7].1), lsubm(x[7].0, x[6].0));
            let d0 = cc(ladd, c0, c2);
            let d1 = cc(ladd, c1, c3);
            let d2 = cc(lsub2m, c0, c2);
            let d3 = cc(lsub2m, c1, c3);
            let h4 = cc(ladd, c4, c6);
            let h5 = cc(ladd, c5, c7);
            let h6 = cc(lsub2m, c4, c6);
            let h7 = cc(lsub2m, c5, c7);
            let g1 = rcmulnr(red(h5));
            let g2 = (h6.1, lneg4m(h6.0));
            let g3 = rcmulni(rcmulnr(red(h7)));
            [
                red(cc(ladd, d0, h4)),
                red(cc(ladd, d1, g1)),
                red(cc(ladd, d2, g2)),
                red(cc(ladd, d3, g3)),
                red(cc(lsub4m, d0, h4)),
                red(cc(lsubm, d1, g1)),
                red(cc(lsub4m, d2, g2)),
                red(cc(lsubm, d3, g3)),
            ]
        }
    }

    fn rm(x: i128) -> u64 {
        x.rem_euclid(i128::from(lazy::M)) as u64
    }
    fn cadd(a: lazy::C, b: lazy::C) -> lazy::C {
        (
            rm(i128::from(a.0) + i128::from(b.0)),
            rm(i128::from(a.1) + i128::from(b.1)),
        )
    }
    fn csub(a: lazy::C, b: lazy::C) -> lazy::C {
        (
            rm(i128::from(a.0) - i128::from(b.0)),
            rm(i128::from(a.1) - i128::from(b.1)),
        )
    }
    fn cmuli(a: lazy::C) -> lazy::C {
        (rm(-i128::from(a.1)), a.0)
    }
    fn cmulni(a: lazy::C) -> lazy::C {
        (a.1, rm(-i128::from(a.0)))
    }
    fn cmul(a: lazy::C, b: lazy::C) -> lazy::C {
        let (ar, ai, br, bi) = (
            i128::from(a.0),
            i128::from(a.1),
            i128::from(b.0),
            i128::from(b.1),
        );
        (rm(ar * br - ai * bi), rm(ar * bi + ai * br))
    }

    /// Values that stress the bounds, then pseudo-random ones, all reduced.
    fn reduced_values() -> Vec<u64> {
        let m = lazy::M;
        let mut v = vec![
            0,
            1,
            2,
            m - 1,
            m - 2,
            m / 2,
            m / 2 + 1,
            1 << 60,
            (1 << 60) - 1,
        ];
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..40 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.push(x % m);
        }
        v
    }

    #[test]
    fn the_lazy_butterflies_agree_with_the_reduced_ones() {
        let vals = reduced_values();
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            vals[(x % vals.len() as u64) as usize]
        };
        for round in 0..60_000 {
            let mut c = || (next(), next());
            // Rounds that use only the extremes make the sums as large as they get.
            let ext = round % 3 == 0;
            let pick = |c: &mut dyn FnMut() -> lazy::C| {
                let v = c();
                if ext {
                    let e = |a: u64| if a & 1 == 0 { 0 } else { lazy::M - 1 };
                    (e(v.0), e(v.1))
                } else {
                    v
                }
            };
            let p = [pick(&mut c), pick(&mut c), pick(&mut c), pick(&mut c)];
            let w = c();
            for neg in [false, true] {
                // Forward: reference outputs, then the products by the twiddles.
                let y0 = cadd(p[0], p[2]);
                let d = csub(p[0], p[2]);
                let y1 = cadd(p[1], p[3]);
                let e = cmuli(csub(p[1], p[3]));
                let (dn, en) = if neg { (e, d) } else { (d, e) };
                let want = [
                    cadd(y0, y1),
                    cmul(csub(y0, y1), w),
                    cmul(cadd(d, e), w),
                    cmul(csub(dn, en), w),
                ];
                let o = lazy::dif4(p, neg);
                assert_eq!(o[0], want[0], "dif4 out0 {p:?} {neg}");
                for i in 1..4 {
                    let got = lazy::lcmul(o[i], w);
                    assert_eq!(got, want[i], "dif4 product {i} {p:?} {neg}");
                }
                // Inverse, from reduced products.
                let (bb, cc, dd) = (p[1], p[2], p[3]);
                let ab = cadd(p[0], bb);
                let amb = csub(p[0], bb);
                let s1 = cadd(cc, dd);
                let s2 = csub(cc, dd);
                let (cd, zs) = if neg { (s2, s1) } else { (s1, s2) };
                let z = cmulni(zs);
                let want = [cadd(ab, cd), cadd(amb, z), csub(ab, cd), csub(amb, z)];
                assert_eq!(lazy::dit4(p[0], bb, cc, dd, neg), want, "dit4 {p:?} {neg}");
            }
        }
    }

    /// The radix-8 butterflies against three radix-2 stages one at a time, each with its own
    /// twiddles (forward: a r^m, a^2 i^m, a^4; inverse: a^4, a^2 (-i)^m, a r^-m), for any `a`: the
    /// lazy sums stay in range and the outputs, times their twiddles a^(0, 4, 2, 6, 1, 5, 3, 7), are
    /// the reduced ones.
    #[test]
    fn the_radix_8_butterflies_agree_with_three_radix_2_stages() {
        let m = lazy::M;
        let vals = reduced_values();
        let mut x = 0x5851_f42d_4c95_7f2du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            vals[(x % vals.len() as u64) as usize]
        };
        let r: lazy::C = (1 << 30, 1 << 30);
        let rn: lazy::C = (1 << 30, m - (1 << 30));
        let i: lazy::C = (0, 1);
        let ni: lazy::C = (0, m - 1);
        let one: lazy::C = (1, 0);
        let pow = |a: lazy::C, k: usize| (0..k).fold(one, |p, _| cmul(p, a));
        const E: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
        for round in 0..20_000 {
            let ext = round % 3 == 0;
            let mut pick = || {
                let v = (next(), next());
                if ext {
                    let e = |a: u64| if a & 1 == 0 { 0 } else { m - 1 };
                    (e(v.0), e(v.1))
                } else {
                    v
                }
            };
            let p: [lazy::C; 8] = std::array::from_fn(|_| pick());
            let a = (next(), next());
            // Forward, one stage at a time: pairs (m, m + 4), (m, m + 2), (m, m + 1).
            let mut f = p;
            for (half, tw) in [
                (4, [one, r, i, cmul(i, r)]),
                (2, [one, i, one, i]),
                (1, [one; 4]),
            ] {
                let a_k = pow(a, 4 / half);
                let mut t = 0;
                for base in (0..8).step_by(2 * half) {
                    for j in base..base + half {
                        let (u, v) = (f[j], f[j + half]);
                        f[j] = cadd(u, v);
                        f[j + half] = cmul(csub(u, v), cmul(a_k, tw[t % 4]));
                        t += 1;
                    }
                }
            }
            let o = lazy::dif8(p);
            assert_eq!(o[0], f[0], "dif8 out 0 {p:?}");
            for k in 1..8 {
                assert_eq!(lazy::lcmul(o[k], pow(a, E[k])), f[k], "dif8 out {k} {p:?}");
            }
            // Inverse: pairs (m, m + 1), (m, m + 2), (m, m + 4), the twiddle on the second.
            let mut g = p;
            for (half, tw) in [
                (1, [one; 4]),
                (2, [one, ni, one, ni]),
                (4, [one, rn, ni, cmul(ni, rn)]),
            ] {
                let a_k = pow(a, 4 / half);
                let mut t = 0;
                for base in (0..8).step_by(2 * half) {
                    for j in base..base + half {
                        let (u, v) = (g[j], cmul(g[j + half], cmul(a_k, tw[t % 4])));
                        g[j] = cadd(u, v);
                        g[j + half] = csub(u, v);
                        t += 1;
                    }
                }
            }
            let q: [lazy::C; 8] = std::array::from_fn(|k| cmul(p[k], pow(a, E[k])));
            assert_eq!(lazy::dit8(q), g, "dit8 {p:?}");
        }
    }

    /// `cmul61`, its three products left at their folds and combined in two reductions, against the
    /// exact product, over the extremes and pseudo-random reduced values.
    #[test]
    fn the_complex_product_with_folded_products_is_exact() {
        let vals = reduced_values();
        for &a0 in &vals {
            for &a1 in &vals {
                for (b0, b1) in [
                    (a1, a0),
                    (lazy::M - 1, lazy::M - 1),
                    (0, lazy::M - 1),
                    (1, 0),
                ] {
                    let (a, b) = ((a0, a1), (b0, b1));
                    assert_eq!(lazy::cmul(a, b), cmul(a, b), "{a:?} {b:?}");
                }
            }
        }
    }

    /// `csq61`, its products' operands left as unreduced sums, against the exact square, over the
    /// extremes and pseudo-random reduced values.
    #[test]
    fn the_complex_square_with_unreduced_operands_is_exact() {
        let vals = reduced_values();
        for &a0 in &vals {
            for &a1 in &vals {
                let a = (a0, a1);
                assert_eq!(lazy::csq(a), cmul(a, a), "{a:?}");
            }
        }
    }

    #[test]
    fn mul61_takes_a_below_2_63_when_b_is_below_2_61() {
        let m = lazy::M;
        let big = [
            0,
            1,
            m - 1,
            m,
            2 * m - 1,
            4 * m - 1,
            (1 << 63) - 1,
            1 << 62,
            (1 << 62) - 1,
        ];
        let small = [0, 1, 2, m - 1, m / 2, 1 << 60, (1 << 60) + 12345];
        for &a in &big {
            for &b in &small {
                let want = (u128::from(a) * u128::from(b) % u128::from(m)) as u64;
                assert_eq!(lazy::mul61(a, b), want, "{a} * {b}");
            }
        }
        // The third product: a folded sum of two parts below 2^63 (at most M + 7) times a twiddle
        // sum (at most 2 M - 2), and the largest operands `mul61` was written for.
        for (x, y) in [
            (m + 7, 2 * (m - 1)),
            ((1 << 62) - 1, (1 << 62) - 1),
            (m + 7, (1 << 62) - 1),
        ] {
            assert!(x < 1 << 62 && y < 1 << 62);
            let want = (u128::from(x) * u128::from(y) % u128::from(m)) as u64;
            assert_eq!(lazy::mul61(x, y), want, "{x} * {y}");
        }
        for a in [0u64, 1, (1 << 63) - 1, 4 * m - 1] {
            assert!(((a & m) + (a >> 61)) <= m + 7);
        }
    }

    #[test]
    fn every_native_stage_validates_with_int64_and_not_without() {
        for (stage, w) in stages_and_widths() {
            validates(&stage.source(N, w), true)
                .unwrap_or_else(|e| panic!("{} {w:?}: {e}", stage.name()));
            assert!(
                validates(&stage.source(N, w), false).is_err(),
                "{} {w:?} should need int64",
                stage.name()
            );
        }
    }

    #[test]
    fn every_emulated_stage_validates_without_int64_and_has_no_64_bit_types() {
        for (stage, w) in stages_and_widths() {
            let src = stage.source(Int64Mode::Emulated, w);
            validates(&src, false).unwrap_or_else(|e| panic!("{} {w:?}: {e}", stage.name()));
            // Outside comments, no 64-bit type and no directive.
            let code: String = src
                .lines()
                .map(|l| l.split("//").next().unwrap_or(""))
                .collect();
            for word in ["u64", "i64", "enable"] {
                assert!(!code.contains(word), "{} {w:?}: has {word}", stage.name());
            }
        }
    }

    #[test]
    fn three_rows_change_only_the_word_layout() {
        for (stage, w) in stages_and_widths() {
            for mode in Int64Mode::ALL {
                let one = stage.source(mode, w);
                assert_eq!(one, stage.source_rows(mode, w, 1), "{}", stage.name());
                let three = stage.source_rows(mode, w, 3);
                assert_eq!(
                    one.replace("const ROWS: u32 = 1u;", "const ROWS: u32 = 3u;"),
                    three,
                    "{} {w:?} {}",
                    stage.name(),
                    mode.name()
                );
                assert_eq!(three.matches("const ROWS: u32 = 3u;").count(), 1);
                validates(&three, mode == N)
                    .unwrap_or_else(|e| panic!("{} {w:?} {}: {e}", stage.name(), mode.name()));
            }
        }
    }

    #[test]
    #[should_panic(expected = "2 rows")]
    fn two_rows_are_refused() {
        let _ = Stage::Load.source_rows(N, NARROW, 2);
    }

    #[test]
    fn every_stage_binds_what_it_declares() {
        for (stage, mode, w) in stages_and_widths()
            .into_iter()
            .flat_map(|(s, w)| Int64Mode::ALL.map(|m| (s, m, w)))
        {
            let src = stage.source(mode, w);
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
    fn the_head_passes_cover_every_stage_above_the_tail() {
        let words = crate::arith::mersenne::MIN_LOG2N..=crate::arith::mersenne::MAX_LOG2N;
        for log2m in words.map(|log2n| log2n - 1) {
            let passes = head_passes(log2m);
            let b = tail_log2b(log2m);
            // A block, or a block and its mirror, fill at most the tile.
            assert!(b <= TAIL_LOG2B && (log2m <= TAIL_LOG2B || b < TAIL_LOG2B));
            assert_eq!(passes.len() as u32, (log2m - b).div_ceil(HEAD_MAX_STAGES));
            let mut top = log2m;
            for &(lo, m) in &passes {
                assert!((1..=HEAD_MAX_STAGES).contains(&m), "2^{log2m}: m = {m}");
                assert_eq!(lo + m, top, "2^{log2m}: passes not contiguous");
                // A row is at least 8 points and fits below the pass's lowest stage bit.
                assert!(TAIL_LOG2B - m >= 3 && lo >= TAIL_LOG2B - m);
                top = lo;
            }
            assert_eq!(top, b, "2^{log2m}: passes stop at {top}, not {b}");
        }
        assert_eq!(head_passes(16), vec![(9, 7)]);
        assert_eq!(head_passes(23), vec![(16, 7), (9, 7)]);
        assert!(head_passes(10).is_empty());
        assert_eq!(head_passes(11), vec![(9, 2)]);
    }

    #[test]
    fn every_stage_fits_the_default_storage_buffer_limit() {
        let limit = wgpu::Limits::default().max_storage_buffers_per_shader_stage as usize;
        for stage in Stage::ALL {
            assert!(stage.bindings().len() <= limit, "{}", stage.name());
            assert_eq!(
                stage.source(N, NARROW).matches("var<storage").count(),
                stage.bindings().len(),
                "{} declares other storage buffers than it binds",
                stage.name()
            );
        }
        assert_eq!(
            Stage::TailMul.bindings().len(),
            limit,
            "TailMul uses all eight"
        );
    }

    #[test]
    fn the_tails_differ_only_where_they_should() {
        let (sq, fwd, mul) = (
            Stage::Tail.source(N, NARROW),
            Stage::TailFwd.source(N, NARROW),
            Stage::TailMul.source(N, NARROW),
        );
        assert!(sq.contains("= pairsq31(get31(pa)") && sq.contains("= pairsq61(get61(pa)"));
        assert!(!fwd.contains("= pairsq31(") && !fwd.contains("= pairmul31("));
        assert!(!fwd.contains("inv31") && !fwd.contains("Decimation in time"));
        assert!(
            mul.contains("= pairmul31(get31(pa), get31(pb), other_at31(pa")
                && mul.contains("= pairmul61(get61(pa), get61(pb), other_at61(pa")
        );
        assert!(!mul.contains("= pairsq31("));
    }

    /// Power `m` of group `j` of the tails' radix-8 pass with top stage `S` is `w^(k j 2^(lp - S))`,
    /// `k` = [`TAIL_POWERS`]`[m]`, at `2^(lp - 1) + 2^b - 2^S + m 2^(S - 3) + j` in the tables
    /// [`tail_twiddles`] makes, past the half turn with its sign, at every length, with the powers
    /// before it unchanged. Entries are exponents of `w` here; `neg` adds the half turn.
    #[test]
    fn the_tail_twiddles_are_the_powers_each_tail_pass_uses() {
        for lp in 1..=23u32 {
            let half = 1usize << (lp - 1);
            let powers: Vec<usize> = (0..half).collect();
            let table = tail_twiddles(&powers, lp, |e| e + half);
            let b = tail_log2b(lp);
            assert_eq!(table.len(), half + (1 << b), "lp {lp}");
            assert_eq!(table[..half], powers[..], "lp {lp}");
            let mut s = b;
            while s >= 4 {
                let q8 = 1usize << (s - 3);
                for (m, &k) in TAIL_POWERS.iter().enumerate() {
                    for j in 0..q8 {
                        let at = half + (1 << b) - (1 << s) + m * q8 + j;
                        assert_eq!(table[at], k * (j << (lp - s)), "lp {lp} s {s} m {m} j {j}");
                    }
                }
                s -= 3;
            }
        }
    }

    /// The tails multiply by stages 1 to 3's twiddles without field products: in the powers,
    /// `w^(2^(lp - 2))` is `i` in the forward table and `-i` in the inverse one, and `w^(2^(lp - 3))`
    /// is `r = 2^k (1 + i)` and `r^-1 = 2^k (1 - i)` (`k` = 15 in GF(M31^2), 30 in GF(M61^2)). Checked
    /// from 8 to 2^14 points, at 2^18 and at the largest, 2^23: the roots are one generator squared
    /// down, so these are the same roots at every `lp`. And the tail table's entries past the half turn
    /// are the negated powers.
    #[test]
    fn the_tails_cheap_twiddles_are_one_i_and_r() {
        use crate::arith::gfq::{M31, M61};
        use crate::arith::mersenne::twiddles_of;
        for f in [M31, M61] {
            let m = f.m();
            let neg = |(re, im): (u64, u64)| ((m - re) % m, (m - im) % m);
            for lp in (3..=14).chain([18, 23]) {
                let t = twiddles_of(f, lp);
                let (fwd, inv) = (&t.forward, &t.inverse);
                assert_eq!((fwd[0], inv[0]), ((1, 0), (1, 0)), "lp {lp}");
                let q = 1usize << (lp - 2);
                assert_eq!(fwd[q], (0, 1), "M{} lp {lp}: i", f.q());
                assert_eq!(inv[q], (0, m - 1), "M{} lp {lp}: -i", f.q());
                // r = 2^k (1 + i), k = 15 or 30: the rotation `cmulr` and `cmulnr` use.
                let e = 1usize << (lp - 3);
                let k = 1u64 << (f.q() / 2);
                assert_eq!(fwd[e], (k, k), "M{} lp {lp}: r", f.q());
                assert_eq!(inv[e], (k, m - k), "M{} lp {lp}: r^-1", f.q());
                assert_eq!(neg(fwd[q]), inv[q], "M{} lp {lp}: neg i", f.q());
                let b = tail_log2b(lp);
                if b >= 4 {
                    // The top pass's last entry, power k = 7 of group j = 2^(b - 3) - 1: past the
                    // half turn from 2^5 points, so the negated power there.
                    let table = tail_twiddles(fwd, lp, neg);
                    let e = 7 * (((1usize << (b - 3)) - 1) << (lp - b));
                    let half = 1usize << (lp - 1);
                    let want = if e >= half {
                        neg(fwd[e - half])
                    } else {
                        fwd[e]
                    };
                    let at = half + (1 << b) - (1 << (b - 3)) - 1;
                    assert_eq!(
                        table[at],
                        want,
                        "M{} lp {lp}: the top pass's last entry",
                        f.q()
                    );
                }
            }
        }
    }

    /// Every head pass's twiddle `w^(j 2^(lp - lo - s))` of stage `s` is entry
    /// `(2^(s - 1) - 1) 2^lo + j` of its [`head_twiddles`] table, at every length, and the passes'
    /// tables hold `2^lp - 2^b` entries in all.
    #[test]
    fn the_head_twiddles_are_the_powers_each_head_stage_uses() {
        for lp in 1..=23u32 {
            let powers: Vec<u32> = (0..1u32 << (lp - 1)).collect();
            let mut total = 0;
            for (lo, m) in head_passes(lp) {
                let table = head_twiddles(&powers, lp, lo, m);
                assert_eq!(
                    table.len(),
                    ((1 << m) - 1) << lo,
                    "lp {lp} pass ({lo}, {m})"
                );
                total += table.len();
                for s in 1..=m {
                    for j in 0..1u32 << (lo + s - 1) {
                        let t = (((1usize << (s - 1)) - 1) << lo) + j as usize;
                        assert_eq!(
                            table[t],
                            j << (lp - lo - s),
                            "lp {lp} ({lo}, {m}) s {s} j {j}"
                        );
                    }
                }
            }
            if lp > TAIL_LOG2B {
                assert_eq!(total, (1 << lp) - (1 << tail_log2b(lp)), "lp {lp}");
            }
        }
    }

    #[test]
    fn the_two_field_pass_declares_exactly_its_workgroup_memory() {
        assert_eq!(TWO_FIELD_TILE_BYTES, 24 * 1024);
        assert_eq!(DIT_CARRY24_BYTES, 24 * 1024 + 4);
        for mode in [Int64Mode::Native, Int64Mode::Emulated] {
            let src = Stage::DitCarry24.source(mode, NARROW);
            let declared: u32 = src
                .lines()
                .filter(|l| l.starts_with("var<workgroup>"))
                .map(|l| {
                    if l.ends_with(": atomic<u32>;") {
                        return 4;
                    }
                    let n = l.rsplit(", ").next().unwrap().trim_end_matches(">;");
                    assert!(l.contains("array<u32, "), "{l}");
                    4 * n.parse::<u32>().unwrap()
                })
                .sum();
            assert_eq!(declared, DIT_CARRY24_BYTES, "{mode:?}");
            assert!(src.contains(&format!("@workgroup_size({TWO_FIELD_WORKGROUP})")));
        }
    }

    #[test]
    fn only_the_two_field_first_passes_multiply_out_their_twiddle_powers() {
        // `a^3` is read as the entry at `3 J` of the table (`j3w`) or computed as `a (a a)`.
        for mode in [Int64Mode::Native, Int64Mode::Emulated] {
            let read = |stage: Stage| stage.source(mode, NARROW).contains("j3w");
            let product = |stage: Stage| stage.source(mode, NARROW).contains("wc = cmul31(wa, wb)");
            // The forward first pass always computes them; the inverse one has both, by `derive`.
            assert!(
                !read(Stage::DifLoad24) && product(Stage::DifLoad24),
                "{mode:?}"
            );
            let carry = Stage::DitCarry24.source(mode, NARROW);
            assert!(
                read(Stage::DitCarry24) && product(Stage::DitCarry24),
                "{mode:?}"
            );
            assert!(carry.contains("prm.derive != 0u"), "{mode:?}");
            // Every other head pass reads them.
            for stage in [Stage::Dif, Stage::Dit, Stage::DifLoad, Stage::DitCarry] {
                assert!(read(stage) && !product(stage), "{}", stage.name());
            }
        }
    }

    #[test]
    fn the_tail_fits_the_default_workgroup_memory() {
        let words = 4u64 << TAIL_LOG2B;
        assert!(4 * words <= u64::from(wgpu::Limits::default().max_compute_workgroup_storage_size));
        assert!(
            Stage::Tail
                .source(N, NARROW)
                .contains(&format!("array<u32, {words}>"))
        );
    }

    #[test]
    fn the_dft3_carry_tile_fits_the_default_workgroup_memory() {
        // 3 DFT3_CARRY_WORDS words a field, in chunks of CARRY_CHUNK words with one spare slot each:
        // 4 bytes a slot of s31, 8 of s61 and 4 of the bit counts.
        let chunks = 3 * u64::from(DFT3_CARRY_WORDS) / CARRY_CHUNK as u64;
        let slots = chunks * (CARRY_CHUNK as u64 + 1);
        assert!(
            16 * slots <= u64::from(wgpu::Limits::default().max_compute_workgroup_storage_size)
        );
        assert!(chunks <= u64::from(DFT3_CARRY_WORKGROUP));
        for mode in Int64Mode::ALL {
            // The carry reads the tile, not the field vectors, and only split runs word after word.
            for width in WIDTHS {
                let src = Stage::Dft3Carry.source_rows(mode, width, 3);
                assert!(src.contains("shl31(s31[s]") && src.contains("shl61(s61[s]"));
                assert!(!src.contains("f31[j]") && !src.contains("f61[j]"));
                assert!(src.contains("sb[s] = bits(j);") && src.contains("words[j] = "));
            }
            let src = Stage::Dft3Carry.source_rows(mode, NARROW, 3);
            assert!(
                src.contains(&format!("array<u32, {slots}>")),
                "{}",
                mode.name()
            );
            assert!(
                src.contains(&format!("@workgroup_size({DFT3_CARRY_WORKGROUP})")),
                "{}",
                mode.name()
            );
        }
    }

    #[test]
    fn the_load_carry_tile_fits_the_default_workgroup_memory() {
        // 3 DFT3_CARRY_WORDS words, in chunks of CARRY_CHUNK words with one spare slot each, of at
        // most 8 bytes.
        let slots = 3 * u64::from(DFT3_CARRY_WORDS) / CARRY_CHUNK as u64 * (CARRY_CHUNK as u64 + 1);
        assert!(8 * slots <= u64::from(wgpu::Limits::default().max_compute_workgroup_storage_size));
        for mode in Int64Mode::ALL {
            let wide = if mode == N { "i64" } else { "W" };
            for (width, word) in [
                (NARROW, "i32"),
                (WordWidth::Medium, wide),
                (WordWidth::Wide, wide),
            ] {
                let src = Stage::LoadCarry.source_rows(mode, width, 3);
                assert!(
                    src.contains(&format!("var<workgroup> tw: array<{word}, {slots}>")),
                    "{}",
                    mode.name()
                );
                // The load reads the tile, not the words, after carry pass 2.
                assert!(
                    src.contains("let d = tw[slot_of(k, lid)];")
                        && !src.contains("let d = words[j];")
                );
                assert!(src.contains(&format!("@workgroup_size({DFT3_CARRY_WORKGROUP})")));
            }
        }
    }

    #[test]
    fn only_the_word_stages_depend_on_the_word_width() {
        for (stage, mode) in Stage::ALL
            .into_iter()
            .flat_map(|s| Int64Mode::ALL.map(|m| (s, m)))
        {
            let (narrow, wide) = (
                stage.source(mode, NARROW),
                stage.source(mode, WordWidth::Wide),
            );
            let word_stage = matches!(
                stage,
                Stage::Load
                    | Stage::LoadCarry
                    | Stage::DifLoad
                    | Stage::DifLoad24
                    | Stage::DitCarry
                    | Stage::DitCarry24
                    | Stage::Carry1
                    | Stage::Dft3Carry
                    | Stage::Carry2
            );
            assert_eq!(
                narrow != wide,
                word_stage,
                "{} {}",
                stage.name(),
                mode.name()
            );
            let medium = stage.source(mode, WordWidth::Medium);
            assert_eq!(medium != narrow, word_stage, "{}", stage.name());
            assert!(medium.contains("words: array<u32>") == word_stage);
            assert!(narrow.contains("words: array<i32>") == word_stage);
            assert!(!narrow.contains("splitw"));
            if matches!(
                stage,
                Stage::DifLoad
                    | Stage::DifLoad24
                    | Stage::DitCarry
                    | Stage::DitCarry24
                    | Stage::Carry1
                    | Stage::Dft3Carry
                    | Stage::LoadCarry
                    | Stage::Carry2
            ) {
                assert!(wide.contains("splitw"));
            }
        }
    }

    #[test]
    fn the_carry_chunk_is_the_cpu_twins() {
        assert!(
            Stage::Carry1
                .source(N, NARROW)
                .contains(&format!("{}u", crate::arith::mersenne::CARRY_CHUNK))
        );
    }
}
