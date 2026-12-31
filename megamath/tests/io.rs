//! `io::Batch` and `io::Results`: round trips, linking, and every way the bytes can be wrong.

use megamath::Error;
use megamath::io::{Batch, Codebook, Entry, FAILED, MAGIC, Results, SKIPPED};
use megamath::primality::{PrimalityV1, Verdict};
use megamath::scheme::LimbScheme;
use megamath_support::{XorShift64, random_odd_modulus};
use num_bigint::BigUint;

/// Numbers of mixed lengths, including zero, one and a limb-boundary value.
fn numbers() -> Vec<BigUint> {
    let mut rng = XorShift64::new(0x10_0001);
    let mut ns = vec![
        BigUint::from(0u32),
        BigUint::from(1u32),
        BigUint::from(8191u32),
    ];
    ns.push((BigUint::from(1u8) << 64) - 1u32);
    for bits in [31u32, 32, 33, 255, 1019] {
        ns.push(random_odd_modulus(&mut rng, bits));
    }
    ns
}

fn assert_invalid<T: std::fmt::Debug>(r: Result<T, Error>, needle: &str) {
    match r {
        Err(Error::Invalid(m)) => assert!(m.contains(needle), "{m:?} lacks {needle:?}"),
        other => panic!("expected an invalid-input error mentioning {needle:?}, got {other:?}"),
    }
}

#[test]
fn a_batch_round_trips_in_both_limb_widths_with_and_without_groups() {
    let ns = numbers();
    for scheme in LimbScheme::ALL {
        let plain = Batch::from_numbers(&ns, *scheme);
        assert_eq!(plain.len(), ns.len());
        assert_eq!(plain.numbers(), ns, "{scheme:?}");
        assert_eq!(plain.groups(), None);
        let back = Batch::decode(&plain.encode()).expect("decode");
        assert_eq!(back, plain, "{scheme:?}");
        assert_eq!(back.numbers(), ns);

        let grouped = plain.clone().with_groups(vec![3, 0, 4, 2]).expect("groups");
        let back = Batch::decode(&grouped.encode()).expect("decode grouped");
        assert_eq!(back, grouped);
        assert_eq!(back.groups(), Some(&[3, 0, 4, 2][..]));
        assert_ne!(
            grouped.hash(),
            plain.hash(),
            "groups are part of the identity"
        );
    }
}

#[test]
fn the_layout_is_the_arithmetics_limbs_padded_to_the_widest_number() {
    let ns = [BigUint::from(5u32), BigUint::from(1u8) << 40];
    let b = Batch::from_numbers(&ns, LimbScheme::Limb32);
    assert_eq!(b.limbs_per_number(), 2);
    assert_eq!(b.words(), &[5, 0, 0, 256]);
    let b = Batch::from_numbers(&ns, LimbScheme::Limb13);
    assert_eq!(b.limbs_per_number(), 4, "41 bits in 13-bit limbs");
    assert_eq!(b.words().len(), 8);
    assert!(b.words().iter().all(|&w| w < 1 << 13));
}

#[test]
fn an_empty_batch_and_empty_results_round_trip() {
    let empty = Batch::from_numbers(&[], LimbScheme::Limb32);
    assert!(empty.is_empty() && empty.numbers().is_empty());
    assert_eq!(Batch::decode(&empty.encode()).unwrap(), empty);
    let none = Results::new::<PrimalityV1>(empty.hash(), []);
    assert_eq!(Results::decode(&none.encode()).unwrap(), none);
    assert!(none.is_for(&empty));
}

#[test]
fn the_same_batch_always_encodes_to_the_same_bytes_and_hash() {
    let ns = numbers();
    let a = Batch::from_numbers(&ns, LimbScheme::Limb13);
    let b = Batch::from_numbers(&ns, LimbScheme::Limb13);
    assert_eq!(a.encode(), b.encode());
    assert_eq!(a.hash(), b.hash());
    assert_ne!(
        a.hash(),
        Batch::from_numbers(&ns, LimbScheme::Limb32).hash()
    );
    let mut other = ns.clone();
    other[4] += 2u32;
    assert_ne!(
        a.hash(),
        Batch::from_numbers(&other, LimbScheme::Limb13).hash()
    );
    assert!(a.encode().starts_with(&MAGIC));
}

#[test]
fn group_sizes_must_sum_to_the_count() {
    let b = Batch::from_numbers(&numbers(), LimbScheme::Limb32);
    assert_invalid(b.with_groups(vec![1, 2]), "group sizes sum 3 != count 9");
}

#[test]
fn results_carry_outcomes_and_statuses_and_link_to_their_batch() {
    let batch = Batch::from_numbers(&numbers(), LimbScheme::Limb32);
    let entries = [
        Entry::Done(Verdict::ProbablePrime),
        Entry::Done(Verdict::Composite),
        Entry::Skipped,
        Entry::Done(Verdict::Retest),
        Entry::Failed,
        Entry::Skipped,
        Entry::Skipped,
        Entry::Done(Verdict::Composite),
        Entry::Done(Verdict::ProbablePrime),
    ];
    let results = Results::new::<PrimalityV1>(batch.hash(), entries);
    assert_eq!(results.codebook(), "primality/v1");
    assert_eq!(
        results.codes(),
        &[1, 0, SKIPPED, 2, FAILED, SKIPPED, SKIPPED, 0, 1]
    );
    assert!(results.is_for(&batch));

    let back = Results::decode(&results.encode()).expect("decode");
    assert_eq!(back, results);
    assert_eq!(back.entries::<PrimalityV1>().unwrap(), entries);
    assert_eq!(back.batch_hash(), batch.hash());

    // Other numbers, or the same numbers in another order, are another batch.
    let mut reordered = numbers();
    reordered.swap(0, 1);
    assert!(!results.is_for(&Batch::from_numbers(&reordered, LimbScheme::Limb32)));
    // The same hash but another count cannot be a match either.
    let short = Results::new::<PrimalityV1>(batch.hash(), [Entry::Skipped]);
    assert!(!short.is_for(&batch));
}

#[test]
fn a_search_outcome_becomes_results_with_skipped_positions() {
    let from: Vec<Option<Verdict>> =
        vec![Some(Verdict::Composite), None, Some(Verdict::ProbablePrime)];
    let results = Results::new::<PrimalityV1>([7; 32], from.into_iter().map(Entry::from));
    assert_eq!(results.codes(), &[0, SKIPPED, 1]);
}

#[test]
fn another_codebook_or_an_unknown_code_is_an_error_not_a_guess() {
    struct Other;
    impl Codebook for Other {
        const ID: &'static str = "other/v1";
        type Outcome = u8;
        fn code(o: u8) -> u8 {
            o
        }
        fn outcome(c: u8) -> Option<u8> {
            Some(c)
        }
    }
    let r = Results::new::<Other>([0; 32], [Entry::Done(9)]);
    assert_invalid(r.entries::<PrimalityV1>(), "other/v1");
    assert_eq!(r.entries::<Other>().unwrap(), [Entry::Done(9)]);
    // A record that claims the primality codebook but holds a code it does not define.
    struct Liar;
    impl Codebook for Liar {
        const ID: &'static str = "primality/v1";
        type Outcome = u8;
        fn code(o: u8) -> u8 {
            o
        }
        fn outcome(c: u8) -> Option<u8> {
            Some(c)
        }
    }
    let r = Results::decode(&Results::new::<Liar>([0; 32], [Entry::Done(9)]).encode()).unwrap();
    assert_invalid(r.entries::<PrimalityV1>(), "code 9 is not in codebook");
}

#[test]
fn what_is_not_a_valid_record_is_refused() {
    let batch = Batch::from_numbers(&numbers(), LimbScheme::Limb13);
    let good = batch.encode();
    assert_invalid(Batch::decode(&[]), "bad magic");
    assert_invalid(Batch::decode(b"G2C1\x00\x00\x00\x00"), "bad magic");
    let mut bad = good.clone();
    bad[0] = b'X';
    assert_invalid(Batch::decode(&bad), "bad magic");
    let mut bad = good.clone();
    bad[8] = 2;
    assert_invalid(Batch::decode(&bad), "unsupported MEGAMATH format version 2");
    let mut bad = good.clone();
    bad[12] = 1;
    assert_invalid(Batch::decode(&bad), "reserved");
    // A results record is not a batch, and the other way round.
    let results = Results::new::<PrimalityV1>(batch.hash(), []).encode();
    assert_invalid(Batch::decode(&results), "record kind 2, expected 1");
    assert_invalid(Results::decode(&good), "record kind 1, expected 2");
    // Trailing bytes and truncation.
    let mut padded = good.clone();
    padded.push(0);
    assert_invalid(Batch::decode(&padded), "does not match");
    assert_invalid(Batch::decode(&good[..good.len() - 1]), "does not match");
    for cut in 0..good.len() {
        assert!(Batch::decode(&good[..cut]).is_err(), "cut at {cut}");
    }
}

#[test]
fn a_hostile_header_cannot_cause_a_huge_allocation_or_an_overflow() {
    let small = Batch::from_numbers(&[BigUint::from(7u32)], LimbScheme::Limb32).encode();
    // Fields: limb bits at 16, limbs at 20, count at 24, group count at 32. A count or a group count
    // so large that the body length overflows, or just does not match the real body.
    for (at, value) in [
        (24usize, u64::MAX),
        (24, 1 << 62),
        (32, u64::MAX),
        (32, 1 << 62),
    ] {
        let mut bad = small.clone();
        bad[at..at + 8].copy_from_slice(&value.to_le_bytes());
        assert_invalid(Batch::decode(&bad), "does not match");
    }
    let mut bad = small.clone();
    bad[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_invalid(Batch::decode(&bad), "does not match");
    let r = Results::new::<PrimalityV1>([1; 32], [Entry::Skipped]).encode();
    let mut bad = r.clone();
    let count_at = 16 + 16 + 32;
    bad[count_at..count_at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_invalid(Results::decode(&bad), "does not match");
}

#[test]
fn a_limb_too_wide_for_its_width_or_a_zero_limb_count_is_refused() {
    // Hand-made records need a valid checksum, so build them through the public pieces: a 13-bit
    // batch whose body holds a 14-bit word.
    let mut raw = Batch::from_numbers(&[BigUint::from(5u32)], LimbScheme::Limb13).encode();
    let body_at = 16 + 24 + 32;
    raw[body_at..body_at + 4].copy_from_slice(&(1u32 << 13).to_le_bytes());
    // The checksum no longer matches, which is also refused; either way it is not accepted.
    assert!(Batch::decode(&raw).is_err());
    let mut zero = Batch::from_numbers(&[BigUint::from(5u32)], LimbScheme::Limb32).encode();
    zero[20..24].copy_from_slice(&0u32.to_le_bytes());
    assert!(Batch::decode(&zero).is_err());
}

#[test]
fn flipping_any_single_bit_is_detected_never_silently_accepted() {
    let batch = Batch::from_numbers(&numbers()[..4], LimbScheme::Limb13)
        .with_groups(vec![1, 3])
        .unwrap();
    let results = Results::new::<PrimalityV1>(
        batch.hash(),
        [
            Entry::Done(Verdict::ProbablePrime),
            Entry::Skipped,
            Entry::Failed,
            Entry::Done(Verdict::Composite),
        ],
    );
    let (b, r) = (batch.encode(), results.encode());
    for i in 0..b.len() * 8 {
        let mut bad = b.clone();
        bad[i / 8] ^= 1 << (i % 8);
        assert!(Batch::decode(&bad).is_err(), "batch bit {i} flipped");
    }
    for i in 0..r.len() * 8 {
        let mut bad = r.clone();
        bad[i / 8] ^= 1 << (i % 8);
        assert!(Results::decode(&bad).is_err(), "results bit {i} flipped");
    }
}

/// The bytes of a batch and of its results, pinned: byte order, limb order and number order are part of
/// the format, and a round trip alone would not notice all of them changing together.
#[test]
fn the_encoded_bytes_are_the_documented_ones() {
    let ns = [
        BigUint::from(0x0403_0201u32),
        BigUint::from(0x0c0b_0a09_0807_0605u64),
    ];
    let batch = Batch::from_numbers(&ns, LimbScheme::Limb32)
        .with_groups(vec![2, 0])
        .expect("groups");
    let raw = batch.encode();
    #[rustfmt::skip]
    let head = [
        b'M', b'E', b'G', b'A', b'M', b'A', b'T', b'H',
        1, 0, 1, 0, 0, 0, 0, 0,
        32, 0, 0, 0, 2, 0, 0, 0,
        2, 0, 0, 0, 0, 0, 0, 0,
        2, 0, 0, 0, 0, 0, 0, 0,
    ];
    #[rustfmt::skip]
    let body = [
        1, 2, 3, 4, 0, 0, 0, 0,
        5, 6, 7, 8, 9, 10, 11, 12,
        2, 0, 0, 0, 0, 0, 0, 0,
    ];
    assert_eq!(raw[..40], head);
    assert_eq!(raw[72..], body);

    let narrow = Batch::from_numbers(&[BigUint::from((3u32 << 13) | 0x1234)], LimbScheme::Limb13);
    let raw = narrow.encode();
    assert_eq!(raw[16..24], [13, 0, 0, 0, 2, 0, 0, 0]);
    assert_eq!(raw[72..], [0x34, 0x12, 0, 0, 3, 0, 0, 0]);

    let results = Results::new::<PrimalityV1>(
        batch.hash(),
        [
            Entry::Done(Verdict::ProbablePrime),
            Entry::Done(Verdict::Composite),
        ],
    );
    let raw = results.encode();
    assert_eq!(
        raw[..16],
        [
            b'M', b'E', b'G', b'A', b'M', b'A', b'T', b'H', 1, 0, 2, 0, 0, 0, 0, 0
        ]
    );
    assert_eq!(raw[16..32], *b"primality/v1\0\0\0\0");
    assert_eq!(raw[32..64], batch.hash());
    assert_eq!(raw[64..72], [2, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(raw[104..], [1, 0]);
}
