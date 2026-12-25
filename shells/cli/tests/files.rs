use megamath_cli::formats::*;
use megamath_support::{XorShift64, random_odd_modulus};
use num_bigint::BigUint;
use std::path::PathBuf;

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("megamath-files-{}-{name}", std::process::id()))
}

#[test]
fn candidate_file_round_trips_as_a_megamath_batch() {
    let mut rng = XorShift64::new(1);
    let ns: Vec<BigUint> = (0..5).map(|_| random_odd_modulus(&mut rng, 2029)).collect();
    let p = tmp("cand.bin");
    write_candidates(&p, &ns).unwrap();
    let raw = std::fs::read(&p).unwrap();
    assert_eq!(&raw[0..8], b"MEGAMATH");
    let batch = megamath::io::Batch::decode(&raw).unwrap();
    assert_eq!(raw, batch.encode(), "the file is the record, nothing else");
    assert_eq!(batch.numbers(), ns);
    let back = read_candidates(&p).unwrap();
    assert_eq!(back.bits, 2048, "64 limbs of 32 bits hold 2029 bits");
    assert_eq!(back.numbers, ns);
    assert_eq!(back.hash, batch.hash());
    assert_eq!(back.hash, candidates_hash(&ns));
    std::fs::remove_file(p).unwrap();
}

#[test]
fn verdict_file_is_a_results_record_linked_to_its_candidates_and_written_atomically() {
    let p = tmp("verdict.bin");
    let hash = [9u8; 32];
    write_verdicts(&p, hash, &[0, 1, 0, 2, SKIPPED_BYTE]).unwrap();
    let raw = std::fs::read(&p).unwrap();
    assert_eq!(&raw[0..8], b"MEGAMATH");
    assert!(!std::path::Path::new(&format!("{}.tmp", p.display())).exists());
    let back = read_verdicts(&p).unwrap();
    assert_eq!(back.batch_hash, hash);
    assert_eq!(back.codes, vec![0, 1, 0, 2, 254]);
    std::fs::remove_file(p).unwrap();
}

#[test]
fn a_verdict_byte_that_is_not_a_verdict_is_not_written() {
    let p = tmp("badbyte.bin");
    for byte in [3u8, 7, 255] {
        let err = write_verdicts(&p, [0; 32], &[0, byte]).unwrap_err();
        assert!(err.contains("cannot be written"), "{byte}: {err}");
    }
    assert!(!p.exists(), "nothing is written for a bad verdict");
}

#[test]
fn malformed_files_are_errors_that_name_the_file() {
    let p = tmp("bad.bin");
    std::fs::write(&p, [0u8; 20]).unwrap();
    let err = read_candidates(&p).unwrap_err();
    assert!(
        err.contains(&p.display().to_string()) && err.contains("bad magic"),
        "{err}"
    );
    // A flipped bit in a good file is a checksum error, not wrong data.
    let mut good = std::fs::read({
        write_candidates(&p, &[BigUint::from(7u32)]).unwrap();
        &p
    })
    .unwrap();
    let last = good.len() - 1;
    good[last] ^= 1;
    std::fs::write(&p, &good).unwrap();
    assert!(read_candidates(&p).unwrap_err().contains("checksum"));
    std::fs::remove_file(p).unwrap();
}

#[test]
fn the_older_g2c1_and_g2v1_files_are_recognised_and_refused_with_an_explanation() {
    let p = tmp("legacy.bin");
    let mut c = Vec::new();
    c.extend_from_slice(&0x3143_3247u32.to_le_bytes()); // "G2C1"
    c.extend_from_slice(&64u32.to_le_bytes());
    c.extend_from_slice(&1u64.to_le_bytes());
    c.extend_from_slice(&[7, 0, 0, 0, 0, 0, 0, 0]);
    std::fs::write(&p, &c).unwrap();
    let err = read_candidates(&p).unwrap_err();
    assert!(
        err.contains("G2C1 candidate file") && err.contains("MEGAMATH"),
        "{err}"
    );
    let mut v = Vec::new();
    v.extend_from_slice(&0x3156_3247u32.to_le_bytes()); // "G2V1"
    v.extend_from_slice(&64u32.to_le_bytes());
    v.extend_from_slice(&1u64.to_le_bytes());
    v.push(1);
    std::fs::write(&p, &v).unwrap();
    let err = read_verdicts(&p).unwrap_err();
    assert!(
        err.contains("G2V1 verdict file") && err.contains("MEGAMATH"),
        "{err}"
    );
    std::fs::remove_file(p).unwrap();
}

#[test]
fn a_candidate_file_is_not_a_verdict_file_and_the_other_way_round() {
    let (pc, pv) = (tmp("kind-c.bin"), tmp("kind-v.bin"));
    write_candidates(&pc, &[BigUint::from(7u32)]).unwrap();
    write_verdicts(&pv, [0; 32], &[1]).unwrap();
    assert!(read_verdicts(&pc).unwrap_err().contains("record kind"));
    assert!(read_candidates(&pv).unwrap_err().contains("record kind"));
    std::fs::remove_file(pc).unwrap();
    std::fs::remove_file(pv).unwrap();
}

fn sizes_bytes(magic: u32, nk: u32, counts: &[u32]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&magic.to_le_bytes());
    v.extend_from_slice(&nk.to_le_bytes());
    for c in counts {
        v.extend_from_slice(&c.to_le_bytes());
    }
    v
}

#[test]
fn sizes_file_round_trips_and_has_the_beacon_layout() {
    let p = tmp("sizes.bin");
    write_sizes(&p, &[3, 0, 7, 1]).unwrap();
    let raw = std::fs::read(&p).unwrap();
    assert_eq!(raw, sizes_bytes(0x3153_3247, 4, &[3, 0, 7, 1]));
    assert_eq!(SIZES_MAGIC, 0x3153_3247);
    assert_eq!(read_sizes(&p).unwrap(), vec![3, 0, 7, 1]);
    write_sizes(&p, &[]).unwrap();
    assert_eq!(read_sizes(&p).unwrap(), Vec::<u32>::new());
    std::fs::remove_file(p).unwrap();
}

#[test]
fn malformed_sizes_files_are_errors() {
    let p = tmp("badsizes.bin");
    assert!(read_sizes(&p).is_err()); // missing
    std::fs::write(&p, []).unwrap();
    assert!(read_sizes(&p).is_err()); // empty
    std::fs::write(&p, &sizes_bytes(0x3153_3247, 0, &[])[..7]).unwrap();
    assert!(read_sizes(&p).is_err()); // header cut short
    std::fs::write(&p, sizes_bytes(0x3143_3247, 1, &[5])).unwrap();
    assert!(read_sizes(&p).is_err()); // wrong magic
    let mut cut = sizes_bytes(0x3153_3247, 3, &[1, 2, 3]);
    cut.pop();
    std::fs::write(&p, &cut).unwrap();
    assert!(read_sizes(&p).is_err()); // body truncated mid-entry
    std::fs::write(&p, sizes_bytes(0x3153_3247, 3, &[1, 2])).unwrap();
    assert!(read_sizes(&p).is_err()); // fewer entries than claimed
    std::fs::write(&p, sizes_bytes(0x3153_3247, u32::MAX, &[1])).unwrap();
    assert!(read_sizes(&p).is_err()); // absurd count, rejected before any allocation
    std::fs::remove_file(p).unwrap();
}

#[test]
fn sizes_file_one_entry_short_of_its_claim_is_an_error() {
    let p = tmp("shortsizes.bin");
    std::fs::write(&p, sizes_bytes(0x3153_3247, 3, &[1, 2])).unwrap();
    let err = read_sizes(&p).unwrap_err();
    assert!(
        err.contains("claims 3 entries but only has 8 bytes"),
        "{err}"
    );
    std::fs::remove_file(p).unwrap();
}

#[test]
fn sizes_file_ignores_bytes_after_the_declared_entries() {
    let p = tmp("trailing.bin");
    std::fs::write(&p, sizes_bytes(0x3153_3247, 1, &[1, 2])).unwrap(); // a whole extra entry
    assert_eq!(read_sizes(&p).unwrap(), vec![1]);
    let mut v = sizes_bytes(0x3153_3247, 2, &[4, 5]);
    v.extend_from_slice(&[9, 9, 9]); // stray bytes, not a multiple of 4
    std::fs::write(&p, &v).unwrap();
    assert_eq!(read_sizes(&p).unwrap(), vec![4, 5]);
    std::fs::write(&p, sizes_bytes(0x3153_3247, 0, &[7])).unwrap();
    assert_eq!(read_sizes(&p).unwrap(), Vec::<u32>::new());
    std::fs::remove_file(p).unwrap();
}

#[test]
fn bin_list_strips_line_endings_and_trailing_spaces_and_skips_blanks() {
    let p = tmp("list.txt");
    std::fs::write(&p, "a.bin\r\n\r\n  \nb dir/b.bin  \n\nc.bin").unwrap();
    let got = read_bin_list(&p).unwrap();
    assert_eq!(
        got,
        vec![
            PathBuf::from("a.bin"),
            PathBuf::from("b dir/b.bin"),
            PathBuf::from("c.bin")
        ]
    );
    std::fs::remove_file(p).unwrap();
}

#[test]
fn bin_list_keeps_a_leading_space() {
    let p = tmp("leadlist.txt");
    std::fs::write(&p, " lead.bin \n").unwrap();
    assert_eq!(read_bin_list(&p).unwrap(), vec![PathBuf::from(" lead.bin")]);
    std::fs::remove_file(p).unwrap();
}

#[test]
fn bin_list_without_paths_or_missing_is_an_error() {
    let p = tmp("emptylist.txt");
    std::fs::write(&p, "").unwrap();
    assert!(read_bin_list(&p).is_err());
    std::fs::write(&p, "\r\n  \n\n").unwrap();
    assert!(read_bin_list(&p).is_err());
    std::fs::remove_file(&p).unwrap();
    let err = read_bin_list(&p).unwrap_err();
    assert!(err.contains(&p.display().to_string()), "{err}");
}

#[test]
fn candidate_files_concatenate_in_listed_order_and_link_to_the_combined_numbers() {
    let mut rng = XorShift64::new(7);
    let a: Vec<BigUint> = (0..3).map(|_| random_odd_modulus(&mut rng, 500)).collect();
    let b: Vec<BigUint> = (0..2).map(|_| random_odd_modulus(&mut rng, 500)).collect();
    let (pa, pb) = (tmp("cat-a.bin"), tmp("cat-b.bin"));
    write_candidates(&pa, &a).unwrap();
    write_candidates(&pb, &b).unwrap();
    let ab = read_candidate_files(&[pa.clone(), pb.clone()]).unwrap();
    assert_eq!(ab.bits, 512);
    assert_eq!(ab.numbers, [a.clone(), b.clone()].concat());
    assert_eq!(
        ab.hash,
        candidates_hash(&ab.numbers),
        "several files link to the combined batch"
    );
    let ba = read_candidate_files(&[pb.clone(), pa.clone()]).unwrap();
    assert_eq!(ba.numbers, [b, a].concat());
    assert_ne!(ab.hash, ba.hash, "the order is part of the identity");
    let one = read_candidate_files(std::slice::from_ref(&pa)).unwrap();
    assert_eq!(one, read_candidates(&pa).unwrap());
    std::fs::remove_file(pa).unwrap();
    std::fs::remove_file(pb).unwrap();
}

#[test]
fn candidate_files_of_different_widths_concatenate() {
    let mut rng = XorShift64::new(8);
    let a = vec![random_odd_modulus(&mut rng, 500)];
    let b = vec![random_odd_modulus(&mut rng, 1000)];
    let (pa, pb) = (tmp("mix-a.bin"), tmp("mix-b.bin"));
    write_candidates(&pa, &a).unwrap();
    write_candidates(&pb, &b).unwrap();
    let both = read_candidate_files(&[pa.clone(), pb.clone()]).unwrap();
    assert_eq!(both.numbers, [a, b].concat());
    assert_eq!(both.bits, 1024, "the widest file's container");
    std::fs::remove_file(pa).unwrap();
    std::fs::remove_file(pb).unwrap();
}

#[test]
fn candidate_files_name_a_missing_file_and_reject_an_empty_list() {
    let mut rng = XorShift64::new(9);
    let pa = tmp("miss-a.bin");
    write_candidates(&pa, &[random_odd_modulus(&mut rng, 500)]).unwrap();
    let missing = tmp("miss-gone.bin");
    let err = read_candidate_files(&[pa.clone(), missing.clone()]).unwrap_err();
    assert!(err.contains(&missing.display().to_string()), "{err}");
    assert!(read_candidate_files(&[]).is_err());
    std::fs::remove_file(pa).unwrap();
}
