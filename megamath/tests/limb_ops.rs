mod common;
use megamath::arith::hugeint::limbs as host;
use megamath::executor::gpu::limb_ops::run_batch_async;
use megamath::kernel::limb_ops::{BatchOp, LimbOpsScheme, batch_kernel, directives, library};
use megamath::scheme::Caps;
use megamath_support::XorShift64;
use num_bigint::{BigInt, BigUint};

fn unsigned(l: &[u32]) -> BigUint {
    BigUint::from_slice(l)
}

fn signed(l: &[u32]) -> BigInt {
    let u = BigInt::from(unsigned(l));
    if l.last().is_some_and(|t| t & 0x8000_0000 != 0) {
        u - (BigInt::from(1) << (32 * l.len()))
    } else {
        u
    }
}

fn wrap(v: &BigInt, limbs: usize) -> Vec<u32> {
    let m = BigInt::from(1) << (32 * limbs);
    let r = ((v % &m) + &m) % &m;
    let mut d = r.to_biguint().expect("non-negative").to_u32_digits();
    d.resize(limbs, 0);
    d
}

/// Operands that stress carries and signs, then random ones.
fn operand(rng: &mut XorShift64, limbs: usize, kind: usize) -> Vec<u32> {
    let mut v = vec![0u32; limbs];
    match kind % 8 {
        0 => {}
        1 => v.fill(u32::MAX),
        2 => v[limbs - 1] = 0x8000_0000,
        3 => v[0] = 1,
        4 => v[0] = u32::MAX,
        5 => {
            for (i, l) in v.iter_mut().enumerate() {
                *l = if i % 2 == 0 { u32::MAX } else { 0 };
            }
        }
        6 => {
            v.fill(u32::MAX);
            v[limbs - 1] = 0x7fff_ffff;
        }
        _ => {
            for l in v.iter_mut() {
                *l = rng.next_u64() as u32;
            }
        }
    }
    v
}

struct Cases {
    xs: Vec<u32>,
    ys: Vec<u32>,
    pairs: Vec<(Vec<u32>, Vec<u32>)>,
}

fn cases(seed: u64, a: usize, b: usize) -> Cases {
    let mut rng = XorShift64::new(seed);
    let mut pairs = Vec::new();
    for t in 0..64 {
        pairs.push((operand(&mut rng, a, t % 8), operand(&mut rng, b, t / 8)));
    }
    for _ in 0..136 {
        pairs.push((operand(&mut rng, a, 7), operand(&mut rng, b, 7)));
    }
    let xs = pairs.iter().flat_map(|(x, _)| x.iter().copied()).collect();
    let ys = pairs.iter().flat_map(|(_, y)| y.iter().copied()).collect();
    Cases { xs, ys, pairs }
}

fn expected(op: BatchOp, x: &[u32], y: &[u32]) -> Vec<u32> {
    let (a, b) = (x.len(), y.len());
    match op {
        BatchOp::Mul => wrap(&BigInt::from(unsigned(x) * unsigned(y)), a + b),
        BatchOp::Smul => wrap(&(signed(x) * signed(y)), a + b),
        BatchOp::Add => wrap(&BigInt::from(unsigned(x) + unsigned(y)), a),
        BatchOp::Sub => wrap(&(BigInt::from(unsigned(x)) - BigInt::from(unsigned(y))), a),
        BatchOp::Neg => wrap(&(-BigInt::from(unsigned(x))), a),
    }
}

/// The host functions agree with the oracle too, so a GPU failure and a host failure are told apart.
fn host_result(op: BatchOp, x: &[u32], y: &[u32]) -> Vec<u32> {
    match op {
        BatchOp::Mul => host::mul(x, y),
        BatchOp::Smul => host::smul(x, y),
        BatchOp::Add => host::add(x, y).0,
        BatchOp::Sub => host::sub(x, y).0,
        BatchOp::Neg => host::neg(x),
    }
}

fn check(scheme: LimbOpsScheme, op: BatchOp, a: u32, b: u32) {
    let Some(gpu) = common::open_gpu_caps(
        &format!("{} {} {a}x{b}", scheme.name(), op.name()),
        scheme.requires(),
    ) else {
        return;
    };
    let c = cases(u64::from(a) * 1000 + u64::from(b), a as usize, b as usize);
    let out = pollster::block_on(run_batch_async(&gpu, scheme, op, a, b, &c.xs, &c.ys))
        .expect("run_batch");
    let r = op.out_limbs(a, b) as usize;
    assert_eq!(out.len(), c.pairs.len() * r);
    for (i, (x, y)) in c.pairs.iter().enumerate() {
        let want = expected(op, x, y);
        assert_eq!(
            host_result(op, x, y),
            want,
            "host {} {a}x{b} case {i}",
            op.name()
        );
        assert_eq!(
            &out[i * r..(i + 1) * r],
            &want[..],
            "{} {} {a}x{b} case {i}: x = {x:x?}, y = {y:x?}",
            scheme.name(),
            op.name()
        );
    }
}

const PRODUCT_WIDTHS: &[(u32, u32)] = &[
    (1, 1),
    (1, 2),
    (2, 1),
    (2, 2),
    (3, 5),
    (4, 4),
    (5, 3),
    (7, 9),
    (8, 8),
    (13, 16),
    (16, 1),
    (1, 16),
    (16, 16),
];
const ADD_WIDTHS: &[u32] = &[1, 2, 3, 4, 8, 16];

fn run_scheme(scheme: LimbOpsScheme) {
    for &(a, b) in PRODUCT_WIDTHS {
        check(scheme, BatchOp::Mul, a, b);
        check(scheme, BatchOp::Smul, a, b);
    }
    for &n in ADD_WIDTHS {
        for op in [BatchOp::Add, BatchOp::Sub, BatchOp::Neg] {
            check(scheme, op, n, n);
        }
    }
}

#[test]
fn native32_matches_the_oracle() {
    run_scheme(LimbOpsScheme::Native32);
}

#[test]
fn portable16_matches_the_oracle() {
    run_scheme(LimbOpsScheme::Portable16);
}

#[test]
fn a_batch_larger_than_one_dispatch_is_chunked() {
    let Some(gpu) = common::open_gpu_caps("chunked batch", LimbOpsScheme::Portable16.requires())
    else {
        return;
    };
    let count = 65_535 * 64 + 1000;
    let xs: Vec<u32> = (0..count as u32).collect();
    let ys: Vec<u32> = (0..count as u32)
        .map(|v| v.wrapping_mul(2_654_435_761))
        .collect();
    let out = pollster::block_on(run_batch_async(
        &gpu,
        LimbOpsScheme::Portable16,
        BatchOp::Mul,
        1,
        1,
        &xs,
        &ys,
    ))
    .expect("run_batch");
    assert_eq!(out.len(), count * 2);
    for i in [0usize, 1, 4_194_239, 4_194_240, count - 1] {
        let p = u64::from(xs[i]) * u64::from(ys[i]);
        assert_eq!(
            (out[2 * i], out[2 * i + 1]),
            (p as u32, (p >> 32) as u32),
            "element {i}"
        );
    }
}

#[test]
fn bad_arguments_are_errors() {
    let Some(gpu) = common::open_gpu_caps("bad arguments", LimbOpsScheme::Portable16.requires())
    else {
        return;
    };
    let run = |op, a, b, xs: &[u32], ys: &[u32]| {
        pollster::block_on(run_batch_async(
            &gpu,
            LimbOpsScheme::Portable16,
            op,
            a,
            b,
            xs,
            ys,
        ))
    };
    assert!(run(BatchOp::Mul, 2, 2, &[], &[]).is_err(), "empty batch");
    assert!(
        run(BatchOp::Mul, 2, 2, &[1, 2, 3], &[1, 2]).is_err(),
        "ragged xs"
    );
    assert!(
        run(BatchOp::Mul, 2, 2, &[1, 2], &[1, 2, 3, 4]).is_err(),
        "ys length"
    );
    assert!(
        run(BatchOp::Mul, 17, 1, &[0; 17], &[0]).is_err(),
        "too wide"
    );
    assert!(
        run(BatchOp::Add, 2, 3, &[0; 2], &[0; 3]).is_err(),
        "add needs equal widths"
    );
}

fn validates(src: &str, caps: Caps) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(src).map_err(|e| e.emit_to_string(src))?;
    let mut c = naga::valid::Capabilities::empty();
    if caps.int64 {
        c |= naga::valid::Capabilities::SHADER_INT64;
    }
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), c)
        .validate(&module)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

#[test]
fn every_generated_source_validates_with_exactly_its_schemes_capabilities() {
    for &scheme in LimbOpsScheme::ALL {
        for &(a, b) in PRODUCT_WIDTHS {
            for op in [BatchOp::Mul, BatchOp::Smul] {
                let src = batch_kernel(scheme, op, a, b).unwrap();
                validates(&src, scheme.requires())
                    .unwrap_or_else(|e| panic!("{} {} {a}x{b}: {e}", scheme.name(), op.name()));
            }
        }
        for &n in ADD_WIDTHS {
            for op in [BatchOp::Add, BatchOp::Sub, BatchOp::Neg] {
                let src = batch_kernel(scheme, op, n, n).unwrap();
                validates(&src, scheme.requires())
                    .unwrap_or_else(|e| panic!("{} {} {n}: {e}", scheme.name(), op.name()));
            }
        }
        let lib = library(scheme, &[(4, 4)], &[(3, 5)], &[4]).unwrap();
        // A library on its own has no entry point; wrap it so the validator sees a complete module.
        validates(
            &format!(
                "{}{lib}\n@compute @workgroup_size(1) fn main() {{}}\n",
                directives(scheme)
            ),
            scheme.requires(),
        )
        .unwrap();
    }
    // The portable scheme must validate with no 64-bit capability at all (what a browser offers).
    let src = batch_kernel(LimbOpsScheme::Portable16, BatchOp::Smul, 8, 8).unwrap();
    validates(&src, Caps::BROWSER).unwrap();
    assert!(!src.contains("u64"));
}
