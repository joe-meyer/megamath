//! The WGSL the browser pages compile, generated on request from `megamath`'s kernel generators.
//!
//! The pages ask for `kernels/NAME.wgsl` and `kernels/matrix/NAME.wgsl`; nothing is committed under
//! those names any more, so a page can never run a kernel that the generators no longer produce.
//! [`generate`] maps a requested name to the kernel it stands for:
//!
//! | name | kernel |
//! |---|---|
//! | `rolled_tpi8_wg64`, `unrolled_tpi4_wg64` | the squaring-mode kernel of `KernelConfig::new`, native form (the page adds the browser prelude itself) |
//! | `fermat_tpi8_wg64` | the Fermat ladder, 13-bit, browser form, 2,029 bits |
//! | `matrix/fermat_b2029_tpi8_wg64` | the Fermat ladder at `b` bits, 13-bit, browser form (`tpi1` is the one without subgroups) |
//! | `matrix/sym_fermat_...`, `matrix/sympairs_fermat_...` | the same with the symmetric squaring, without and with packed operands |
//! | `matrix/squarings_b2029_tpi8_wg64` | the squaring-chain kernel, 13-bit, browser form |
//! | `matrix/limb32_native_fermat_...`, `matrix/limb32_native_squarings_...` | the native-only 32-bit kernels (a negative control: a browser must reject them) |
//! | `limb_ops/mul_portable16_4x4`, `limb_ops/smul_portable16_3x5` | the per-thread fixed-width arithmetic batch shaders (see `pages/limb_ops.html`); `limb_ops/mul_native32_4x4` is a negative control |

use megamath::kernel::limb_ops::{BatchOp, LimbOpsScheme};
use megamath::kernel::{KernelConfig, Target, Variant, parse_squaring};
use megamath::scheme::LimbScheme;

/// The generated source for a kernel name as the pages request it (without the `.wgsl` suffix), or
/// the reason there is none.
pub fn generate(name: &str) -> Result<String, String> {
    if let Some(rest) = name.strip_prefix("limb_ops/") {
        return generate_limb_ops(rest);
    }
    let (matrix, name) = match name.strip_prefix("matrix/") {
        Some(rest) => (true, rest),
        None => (false, name),
    };
    let parts: Vec<&str> = name.split('_').collect();
    let unknown = || format!("no kernel is called {name:?}");
    let number = |part: &str, prefix: &str| -> Option<u32> {
        part.strip_prefix(prefix).and_then(|n| n.parse().ok())
    };
    if !matrix {
        // `rolled_tpi8_wg64`, `unrolled_tpi4_wg64`, `fermat_tpi8_wg64`.
        let [kind, tpi, wg] = parts[..] else {
            return Err(unknown());
        };
        let (tpi, wg) = (
            number(tpi, "tpi").ok_or_else(unknown)?,
            number(wg, "wg").ok_or_else(unknown)?,
        );
        return match kind {
            "rolled" | "unrolled" => {
                let variant = if kind == "rolled" {
                    Variant::Rolled
                } else {
                    Variant::Unrolled
                };
                let cfg = KernelConfig::new(tpi, wg, variant);
                cfg.validate()?;
                Ok(cfg.wgsl())
            }
            "fermat" => {
                let cfg = KernelConfig::for_bits_scheme(
                    LimbScheme::Limb13,
                    2029,
                    tpi,
                    wg,
                    Variant::Unrolled,
                );
                cfg.validate()?;
                cfg.try_fermat_wgsl_for(Target::Browser)
            }
            _ => Err(unknown()),
        };
    }
    // `[sym_|sympairs_|limb32_native_]fermat_b2029_tpi8_wg64`, `[limb32_native_]squarings_b2029_tpi8_wg64`.
    let (prefix, rest) = match parts.as_slice() {
        ["sym", rest @ ..] => ("sym", rest),
        ["sympairs", rest @ ..] => ("sympairs", rest),
        ["limb32", "native", rest @ ..] => ("limb32_native", rest),
        rest => ("", rest),
    };
    let [kernel, bits, tpi, wg] = rest[..] else {
        return Err(unknown());
    };
    let bits = number(bits, "b").ok_or_else(unknown)?;
    let tpi = number(tpi, "tpi").ok_or_else(unknown)?;
    let wg = number(wg, "wg").ok_or_else(unknown)?;
    if kernel != "fermat" && kernel != "squarings" {
        return Err(unknown());
    }
    if prefix.starts_with("sym") && kernel != "fermat" {
        return Err(unknown());
    }
    let native = prefix == "limb32_native";
    let scheme = if native {
        LimbScheme::Limb32
    } else {
        LimbScheme::Limb13
    };
    let squaring = match prefix {
        "sym" => "symmetric",
        "sympairs" => "symmetric-pairs",
        _ => "fused",
    };
    let (squaring, packing) = parse_squaring(squaring).ok_or_else(unknown)?;
    let cfg = KernelConfig::for_bits_scheme(scheme, bits, tpi, wg, Variant::Unrolled)
        .with_squaring(squaring)
        .with_packing(packing);
    cfg.validate()?;
    let target = if native {
        Target::Native
    } else {
        Target::Browser
    };
    if kernel == "fermat" {
        cfg.try_fermat_wgsl_for(target)
    } else {
        cfg.try_wgsl_for(target)
    }
}

/// `mul_portable16_4x4`, `smul_native32_3x5`.
fn generate_limb_ops(name: &str) -> Result<String, String> {
    let unknown = || format!("no kernel is called limb_ops/{name:?}");
    let parts: Vec<&str> = name.split('_').collect();
    let scheme = |s: &str| match s {
        "portable16" => Some(LimbOpsScheme::Portable16),
        "native32" => Some(LimbOpsScheme::Native32),
        _ => None,
    };
    match parts[..] {
        [op, s, widths] => {
            let op = match op {
                "mul" => BatchOp::Mul,
                "smul" => BatchOp::Smul,
                _ => return Err(unknown()),
            };
            let (a, b) = widths.split_once('x').ok_or_else(unknown)?;
            let (a, b) = (
                a.parse::<u32>().map_err(|_| unknown())?,
                b.parse::<u32>().map_err(|_| unknown())?,
            );
            megamath::kernel::limb_ops::batch_kernel(scheme(s).ok_or_else(unknown)?, op, a, b)
        }
        _ => Err(unknown()),
    }
}

/// Every name the pages in `pages/` ask for, with what each was committed as before the kernels were
/// generated: the squaring-mode kernels, the Fermat kernel, and the matrix over 4 sizes, 4 lane counts
/// and the three squaring structures, the same sizes with one lane per number, plus the 32-bit negative
/// controls.
pub fn all_names() -> Vec<String> {
    let mut names: Vec<String> = ["rolled_tpi8_wg64"]
        .into_iter()
        .map(String::from)
        .chain([4, 8, 16, 32].map(|t| format!("unrolled_tpi{t}_wg64")))
        .collect();
    names.push("fermat_tpi8_wg64".into());
    for bits in [64, 254, 1019, 2029] {
        for tpi in [4, 8, 16, 32] {
            for prefix in ["", "sym_", "sympairs_"] {
                names.push(format!("matrix/{prefix}fermat_b{bits}_tpi{tpi}_wg64"));
            }
        }
    }
    for bits in [64, 254, 1019, 2029] {
        names.push(format!("matrix/fermat_b{bits}_tpi1_wg64"));
    }
    names.push("matrix/squarings_b2029_tpi8_wg64".into());
    names.push("matrix/limb32_native_fermat_b2029_tpi8_wg64".into());
    names.push("matrix/limb32_native_squarings_b2029_tpi8_wg64".into());
    for n in [
        "limb_ops/mul_portable16_4x4",
        "limb_ops/smul_portable16_3x5",
        "limb_ops/mul_portable16_16x16",
        "limb_ops/mul_native32_4x4",
    ] {
        names.push(n.into());
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limb_ops_kernels_are_generated_and_portable_ones_have_no_64_bit_integers() {
        for name in [
            "limb_ops/mul_portable16_4x4",
            "limb_ops/smul_portable16_3x5",
            "limb_ops/mul_portable16_16x16",
        ] {
            let src = generate(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(src.contains("@compute"), "{name}");
            assert!(!src.contains("u64") && !src.contains("i64"), "{name}");
        }
        let native = generate("limb_ops/mul_native32_4x4").unwrap();
        assert!(native.contains("u64"));
        for bad in [
            "limb_ops/",
            "limb_ops/mul_portable16_0x4",
            "limb_ops/mul_portable16_4",
            "limb_ops/div_portable16_4x4",
            "limb_ops/prime_portable16",
        ] {
            assert!(generate(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn every_name_the_pages_use_generates_a_kernel() {
        for name in all_names() {
            let src = generate(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(src.contains("@compute"), "{name} has no entry point");
        }
    }

    #[test]
    fn browser_forms_start_with_the_prelude_and_native_forms_use_u64() {
        let fermat = generate("matrix/fermat_b254_tpi8_wg64").unwrap();
        assert!(fermat.starts_with("enable subgroups;"), "{}", &fermat[..60]);
        assert!(!fermat.contains("u64"));
        let one_lane = generate("matrix/fermat_b254_tpi1_wg64").unwrap();
        assert!(!one_lane.contains("subgroup") && !one_lane.contains("u64"));
        let native = generate("matrix/limb32_native_fermat_b2029_tpi8_wg64").unwrap();
        assert!(native.contains("u64"));
        assert!(
            native.starts_with("enable wgpu_int64;"),
            "{}",
            &native[..60]
        );
    }

    #[test]
    fn the_squaring_structures_differ() {
        let fused = generate("matrix/fermat_b254_tpi8_wg64").unwrap();
        let sym = generate("matrix/sym_fermat_b254_tpi8_wg64").unwrap();
        let pairs = generate("matrix/sympairs_fermat_b254_tpi8_wg64").unwrap();
        assert_ne!(fused, sym);
        assert_ne!(sym, pairs);
    }

    #[test]
    fn unknown_or_invalid_names_are_refused_with_a_reason() {
        for bad in [
            "",
            "nonsense",
            "unrolled_tpi8",
            "unrolled_tpi7_wg64",
            "matrix/fermat_b254_tpi8",
            "matrix/sym_squarings_b254_tpi8_wg64",
            "matrix/fermat_bX_tpi8_wg64",
            "../kernels/fermat_tpi8_wg64",
        ] {
            assert!(generate(bad).is_err(), "{bad:?} should be refused");
        }
    }
}
