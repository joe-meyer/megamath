//! Throughput of the modular multiplies a Mersenne transform could use, on one GPU. Every invocation
//! runs a dependent chain of `k` multiplies; timing two chain lengths and taking the difference
//! removes the fixed cost of a dispatch. Prints millions of multiplies per second (best of 5).
//!
//!   MEGAMATH_ADAPTER=4070 MEGAMATH_BACKEND=Vulkan cargo run --release -p megamath --example field_probe

#[path = "../tests/common/gpu_env.rs"]
mod gpu_env;

use megamath::arith::hugeint::ntt::PRIMES;
use megamath::executor::gpu::compute::Program;
use megamath::kernel::mersenne::FIELD_WGSL;
use std::time::Instant;

const GROUPS: u32 = 4096;
const WG: u32 = 256;

/// One multiply scheme to time: `x` and `y` are per-invocation `u32` seeds.
struct Scheme {
    name: &'static str,
    helpers: String,
    init: &'static str,
    step: &'static str,
    fold: &'static str,
}

fn scheme(
    name: &'static str,
    helpers: String,
    init: &'static str,
    step: &'static str,
    fold: &'static str,
) -> Scheme {
    Scheme {
        name,
        helpers,
        init,
        step,
        fold,
    }
}

fn schemes() -> Vec<Scheme> {
    let mont = format!(
        "const MP: u32 = {p}u;
const MNINV: u32 = {ninv}u;
fn mmul(a: u32, b: u32) -> u32 {{
    let t = u64(a) * u64(b);
    let m = u32(t) * MNINV;
    var u = u32((t + u64(m) * u64(MP)) >> 32u);
    if (u >= MP) {{ u = u - MP; }}
    return u;
}}",
        p = PRIMES[0].p,
        ninv = PRIMES[0].ninv
    );
    vec![
        scheme(
            "Montgomery 31-bit (today's multiply)",
            mont,
            "var a = x % MP; let b = (y % MP) | 1u;",
            "a = mmul(a, b);",
            "a",
        ),
        scheme(
            "GF(M31)",
            String::new(),
            "var a = x & M31; let b = (y & M31) | 1u;",
            "a = mul31(a, b);",
            "a",
        ),
        scheme(
            "GF(M61)",
            String::new(),
            "var a = ((u64(x) << 29u) ^ u64(y)) & m61(); let b = (((u64(y) << 30u) ^ u64(x)) & m61()) | u64(1u);",
            "a = mul61(a, b);",
            "u32(a) ^ u32(a >> 32u)",
        ),
        scheme(
            "GF(M31^2) complex multiply",
            String::new(),
            "var a = C31(x & M31, y & M31); let b = C31((y & M31) | 1u, x & M31);",
            "a = cmul31(a, b);",
            "a.re ^ a.im",
        ),
        scheme(
            "GF(M61^2) complex multiply",
            String::new(),
            "var a = C61(u64(x) & m61(), u64(y)); let b = C61(u64(y) | u64(1u), u64(x));",
            "a = cmul61(a, b);",
            "u32(a.re) ^ u32(a.im)",
        ),
    ]
}

fn source(helpers: &str, init: &str, step: &str, fold: &str) -> String {
    // naga accepts `u64` only after `enable wgpu_int64;`, which must open the module.
    format!(
        "enable wgpu_int64;
{FIELD_WGSL}
{helpers}
struct Q {{ k: u32, s0: u32, s1: u32, s2: u32 }}
@group(0) @binding(0) var<uniform> prm: Q;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size({WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let x = gid.x * 2654435761u + prm.s0;
    let y = gid.x ^ prm.s1;
    {init}
    for (var r = 0u; r < prm.k; r = r + 1u) {{
        {step}
    }}
    out[gid.x] = {fold};
}}"
    )
}

fn main() {
    let gpu = gpu_env::open().expect("no adapter (MEGAMATH_ADAPTER / MEGAMATH_BACKEND pick one)");
    println!("adapter: {}", gpu.describe());
    let invocations = (GROUPS * WG) as f64;
    let (k1, k2) = (64u32, 1088u32);
    for Scheme {
        name,
        helpers,
        init,
        step,
        fold,
    } in schemes()
    {
        let program = pollster::block_on(Program::compile_async(
            &gpu,
            name,
            source(&helpers, init, step, fold),
        ))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let time = |k: u32| {
            (0..5)
                .map(|_| {
                    let t = Instant::now();
                    pollster::block_on(program.run_async(
                        &gpu,
                        &[k, 7, 11, 0],
                        &[],
                        (GROUPS * WG) as usize,
                        GROUPS,
                    ))
                    .unwrap();
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::INFINITY, f64::min)
        };
        let (t1, t2) = (time(k1), time(k2));
        let rate = invocations * f64::from(k2 - k1) / (t2 - t1);
        println!("{name:<40} {:>10.0} M multiplies/s", rate / 1e6);
    }
}
