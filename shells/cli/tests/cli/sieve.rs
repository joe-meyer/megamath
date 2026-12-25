//! `--sieve B`.

use crate::early_exit::*;
use crate::support::*;
use megamath_cli::formats;
use num_bigint::BigUint;

fn numbers(ns: &[u32]) -> Vec<BigUint> {
    ns.iter().copied().map(BigUint::from).collect()
}

fn stderr(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn a_bad_sieve_bound_is_a_usage_error_naming_the_flag() {
    for bad in ["1", "2", "-3", "16777217", "4294967296", "many", ""] {
        let out = run(megamath(&["a", "b", "--sieve", bad]));
        assert_eq!(code(&out), Some(2), "--sieve {bad:?}");
        assert!(stderr(&out).contains("--sieve"), "--sieve {bad:?}");
    }
    let out = run(megamath(&["--help"]));
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("--sieve B"),
        "the usage text documents the flag"
    );
}

#[test]
fn the_sieve_keeps_the_verdicts_of_random_candidates_and_is_counted_in_the_summary() {
    let dir = tmp_dir("sieve-cpu");
    let cand = candidates(&dir);
    let file = formats::read_candidates(&cand).unwrap();
    let sieved = file
        .numbers
        .iter()
        .filter(|n| (3u32..=1000).step_by(2).any(|d| *n % d == BigUint::ZERO))
        .count();
    assert!(sieved > 0 && sieved < 80);
    let mut files = Vec::new();
    for (name, extra, counts) in [
        (
            "off.bin",
            &[][..],
            "(gpu 0, cpu 80), sieved 0 |".to_string(),
        ),
        (
            "zero.bin",
            &["--sieve", "0"],
            "(gpu 0, cpu 80), sieved 0 |".to_string(),
        ),
        (
            "on.bin",
            &["--sieve=1000"],
            format!("(gpu 0, cpu {}), sieved {sieved} |", 80 - sieved),
        ),
        (
            "gec.bin",
            &["--sieve", "1000", "--gec"],
            format!("(gpu 0, cpu {}), sieved {sieved} |", 80 - sieved),
        ),
    ] {
        let out = ee_run(&dir, name, extra);
        ok(&out);
        assert!(stderr(&out).contains(&counts), "{counts}: {}", stderr(&out));
        files.push(formats::read_verdicts(&dir.join(name)).unwrap().codes);
    }
    assert!(files.iter().all(|f| f == &files[0]));
    let _ = std::fs::remove_dir_all(dir);
}

/// 341 = 11 * 31 passes the Fermat test, so without the sieve it retires its k; with the sieve it is
/// composite and the k goes on to the prime behind it.
#[test]
fn a_sieved_pseudoprime_no_longer_retires_its_k() {
    let dir = tmp_dir("sieve-ee");
    let ns = numbers(&[15, 341, 97, 21, 33, 35, 1387]);
    formats::write_candidates(&dir.join("cand.bin"), &ns).unwrap();
    formats::write_sizes(&dir.join("sizes.bin"), &[4, 3]).unwrap();
    let sizes = s(&dir.join("sizes.bin")).to_string();
    let ee = ["--ee", &sizes, "--chunk", "1", "--growth", "1.0"];
    for (extra, want, tested, sieved) in [
        (&[][..], [0, 1, 3, 3, 0, 0, 1], "5", 0),
        (&["--sieve", "11"], [0, 0, 1, 3, 0, 0, 1], "6", 4),
    ] {
        let out = ee_run(&dir, "o.bin", &[&ee[..], extra].concat());
        ok(&out);
        assert_eq!(verdicts_of(&dir.join("o.bin")), want, "{extra:?}");
        let sum = summary(&out);
        assert_eq!(field(&sum, "tested"), tested, "{extra:?}");
        assert_eq!(field(&sum, "prp"), "2", "{extra:?}");
        assert!(
            stderr(&out).contains(&format!("sieved {sieved} |")),
            "{}",
            stderr(&out)
        );
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// A canary's expected verdicts hold for the sieve bound they were made with.
#[test]
fn a_canary_with_the_sieve_differs_on_a_pseudoprime_only() {
    let dir = tmp_dir("sieve-canary");
    let (cand, expected) = (dir.join("cand.bin"), dir.join("expected.bin"));
    for (ns, want, status) in [
        (&[15u32, 97, 1387][..], &[0u8, 1, 1][..], Some(0)),
        (&[15, 97, 341], &[0, 1, 1], Some(1)),
        (&[15, 97, 341], &[0, 1, 0], Some(0)),
    ] {
        let ns = numbers(ns);
        formats::write_candidates(&cand, &ns).unwrap();
        formats::write_verdicts(&expected, formats::candidates_hash(&ns), want).unwrap();
        let out = run(megamath(&[
            "canary",
            s(&cand),
            s(&expected),
            "--backend",
            "cpu",
            "--no-cache",
            "--sieve",
            "11",
        ]));
        assert_eq!(code(&out), status, "{want:?}: {}", stderr(&out));
    }
    let _ = std::fs::remove_dir_all(dir);
}
