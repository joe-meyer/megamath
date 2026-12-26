//! `--capacity N`.

use crate::support::*;
use megamath_cli::formats;

#[test]
fn a_bad_capacity_is_a_usage_error_naming_the_flag() {
    for bad in ["0", "-1", "many", ""] {
        let out = run(megamath(&["a", "b", "--capacity", bad]));
        assert_eq!(code(&out), Some(2), "--capacity {bad:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("--capacity"), "--capacity {bad:?}: {err}");
    }
    let out = run(megamath(&["--help"]));
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("--capacity"),
        "the usage text documents the flag"
    );
}

#[test]
fn a_small_capacity_runs_a_candidate_file_in_many_dispatches_with_the_same_verdicts() {
    if !gpu_available() {
        return;
    }
    let dir = tmp_dir("capacity");
    let cand = candidates(&dir);
    let verdict = dir.join("v.bin");
    let cache = dir.join("tune.cache");
    let out = run(megamath(&[
        cand.to_str().unwrap(),
        verdict.to_str().unwrap(),
        "--backend",
        "gpu",
        "--capacity",
        "7",
        "--cache",
        cache.to_str().unwrap(),
    ]));
    assert_eq!(
        code(&out),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let file = formats::read_candidates(&cand).unwrap();
    let got = formats::read_verdicts(&verdict).unwrap().codes;
    let want: Vec<u8> = file
        .numbers
        .iter()
        .map(|n| u8::from(megamath::ntheory::modexp::fermat_base2(n)))
        .collect();
    assert_eq!(got, want);
    let _ = std::fs::remove_dir_all(dir);
}
