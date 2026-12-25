//! [`Checkpoint`]: a verified point of a checked Mersenne test, as a value and as bytes.

use super::CheckOptions;
use num_bigint::BigUint;

const MAGIC: [u8; 8] = *b"MGPRP3CK";
const HEADER_BYTES: usize = 48;
const HASH_BYTES: usize = 32;

/// A verified point of a Gerbicz-Li checked base-3 test of `2^p - 1`, to continue from later, on this
/// device or another one ([`super::prp3_run_async`]).
///
/// A run makes one only from a state that has just passed a verification, and the fields cannot be
/// changed from outside, so a `Checkpoint` is either such a state or bytes that
/// [`Checkpoint::from_bytes`] accepted. The numbers are stored as residues modulo `2^p - 1`, not as the
/// words of a transform, so a checkpoint moves between transform lengths, between the two forms of the
/// 64-bit arithmetic, and between native code and a browser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    pub(super) p: u32,
    pub(super) iterations: u64,
    pub(super) block: u32,
    pub(super) blocks_per_verify: u32,
    pub(super) max_consecutive_errors: u32,
    pub(super) errors: u32,
    pub(super) verifications: u64,
    pub(super) residue: BigUint,
    pub(super) check: BigUint,
}

impl Checkpoint {
    /// The version of the byte format that [`Checkpoint::to_bytes`] writes and
    /// [`Checkpoint::from_bytes`] reads.
    pub const FORMAT_VERSION: u32 = 1;

    /// The exponent `p` of the number `2^p - 1` under test.
    pub fn p(&self) -> u32 {
        self.p
    }

    /// Squarings done: a multiple of [`Checkpoint::block`], above 0 and below `p`.
    pub fn iterations(&self) -> u64 {
        self.iterations
    }

    /// Squarings per Gerbicz-Li block ([`CheckOptions::block`]), which a resumed run must keep.
    pub fn block(&self) -> u32 {
        self.block
    }

    /// Failed verifications, and reads that disagreed, in the whole test so far.
    pub fn errors(&self) -> u32 {
        self.errors
    }

    /// Verifications passed in the whole test so far.
    pub fn verifications(&self) -> u64 {
        self.verifications
    }

    /// The state: `3^(2^iterations) mod 2^p - 1`.
    pub fn residue(&self) -> &BigUint {
        &self.residue
    }

    /// The Gerbicz-Li check product: the product modulo `2^p - 1` of 3 and the states after every block
    /// so far.
    pub fn check_product(&self) -> &BigUint {
        &self.check
    }

    /// The block size and verify settings of the run that made this checkpoint, for resuming it. The
    /// form of the arithmetic ([`CheckOptions::int64`]) is left to the device.
    pub fn options(&self) -> CheckOptions {
        CheckOptions {
            block: self.block,
            blocks_per_verify: self.blocks_per_verify,
            max_consecutive_errors: self.max_consecutive_errors,
            ..CheckOptions::default()
        }
    }

    /// The checkpoint as bytes, the same on every platform: a tag, the format version, the settings and
    /// counts, the two residues as `p.div_ceil(8)` little-endian bytes each, then the BLAKE3 hash of
    /// everything before it. About `p / 4` bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let width = self.p.div_ceil(8) as usize;
        let mut out = Vec::with_capacity(HEADER_BYTES + 2 * width + HASH_BYTES);
        out.extend(MAGIC);
        out.extend(Self::FORMAT_VERSION.to_le_bytes());
        out.extend(self.p.to_le_bytes());
        out.extend(self.iterations.to_le_bytes());
        out.extend(self.verifications.to_le_bytes());
        out.extend(self.block.to_le_bytes());
        out.extend(self.blocks_per_verify.to_le_bytes());
        out.extend(self.max_consecutive_errors.to_le_bytes());
        out.extend(self.errors.to_le_bytes());
        for (k, v) in [&self.residue, &self.check].into_iter().enumerate() {
            out.extend(v.to_bytes_le());
            out.resize(HEADER_BYTES + (k + 1) * width, 0);
        }
        let hash = blake3::hash(&out);
        out.extend(hash.as_bytes());
        out
    }

    /// Reads what [`Checkpoint::to_bytes`] wrote. `Err` for bytes that are not a checkpoint, another
    /// format version, a wrong length, a hash that does not match, or fields that no run can have.
    ///
    /// The hash finds damage, not forgery: anyone can compute it. The resumed run verifies the two
    /// residues against each other before it returns anything, but no check can tell a changed
    /// iteration count whose hash was recomputed.
    pub fn from_bytes(bytes: &[u8]) -> Result<Checkpoint, String> {
        if bytes.len() < HEADER_BYTES || bytes[..8] != MAGIC {
            return Err("not a Mersenne test checkpoint".to_string());
        }
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
        let version = u32_at(8);
        if version != Self::FORMAT_VERSION {
            return Err(format!(
                "checkpoint format version {version}; this build reads version {}",
                Self::FORMAT_VERSION
            ));
        }
        let p = u32_at(12);
        let width = p.div_ceil(8) as usize;
        let want = (HEADER_BYTES + HASH_BYTES) as u64 + 2 * width as u64;
        if bytes.len() as u64 != want {
            return Err(format!(
                "a checkpoint of p = {p} takes {want} bytes, not {}",
                bytes.len()
            ));
        }
        let (body, hash) = bytes.split_at(bytes.len() - HASH_BYTES);
        if blake3::hash(body).as_bytes()[..] != *hash {
            return Err("the checkpoint's hash does not match its contents".to_string());
        }
        let (residue, check) = body[HEADER_BYTES..].split_at(width);
        let out = Checkpoint {
            p,
            iterations: u64_at(16),
            verifications: u64_at(24),
            block: u32_at(32),
            blocks_per_verify: u32_at(36),
            max_consecutive_errors: u32_at(40),
            errors: u32_at(44),
            residue: BigUint::from_bytes_le(residue),
            check: BigUint::from_bytes_le(check),
        };
        out.possible()?;
        Ok(out)
    }

    /// `Err` for fields no run can have.
    fn possible(&self) -> Result<(), String> {
        let (block, p) = (u64::from(self.block), u64::from(self.p));
        if block == 0 || self.blocks_per_verify == 0 {
            return Err("the checkpoint has a zero block or verify interval".to_string());
        }
        if self.iterations == 0 || self.iterations >= p || !self.iterations.is_multiple_of(block) {
            return Err(format!(
                "the checkpoint's {} squarings are not a block boundary inside a run of {p} in \
                 blocks of {block}",
                self.iterations
            ));
        }
        let modulus = (BigUint::from(1u32) << self.p) - 1u32;
        for (name, v) in [("residue", &self.residue), ("check product", &self.check)] {
            if *v == BigUint::ZERO || *v >= modulus {
                return Err(format!(
                    "the checkpoint's {name} is not a nonzero residue modulo 2^{p} - 1"
                ));
            }
        }
        Ok(())
    }

    /// `Err` unless a run of exponent `p` with `opts` can continue from this checkpoint.
    pub(super) fn fits(&self, p: u32, opts: &CheckOptions) -> Result<(), String> {
        if self.p != p {
            return Err(format!(
                "the checkpoint is of p = {}, not of p = {p}",
                self.p
            ));
        }
        if self.block != opts.block {
            return Err(format!(
                "the checkpoint was made with blocks of {} squarings, not {}; take the settings \
                 from Checkpoint::options",
                self.block, opts.block
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Checkpoint {
        Checkpoint {
            p: 89,
            iterations: 30,
            block: 10,
            blocks_per_verify: 4,
            max_consecutive_errors: 3,
            errors: 2,
            verifications: 5,
            residue: BigUint::from(7u32),
            check: (BigUint::from(1u32) << 89) - 2u32,
        }
    }

    fn rehash(bytes: &mut [u8]) {
        let at = bytes.len() - HASH_BYTES;
        let hash = blake3::hash(&bytes[..at]);
        bytes[at..].copy_from_slice(hash.as_bytes());
    }

    #[test]
    fn bytes_round_trip() {
        let c = sample();
        let bytes = c.to_bytes();
        assert_eq!(bytes.len(), HEADER_BYTES + 2 * 12 + HASH_BYTES);
        assert_eq!(Checkpoint::from_bytes(&bytes), Ok(c));
    }

    /// The layout is a file format: changing it needs a new version.
    #[test]
    fn the_layout_of_version_1_is_fixed() {
        let bytes = sample().to_bytes();
        let mut want = b"MGPRP3CK".to_vec();
        want.extend([1, 0, 0, 0, 89, 0, 0, 0]);
        want.extend([30, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0]);
        want.extend([10, 0, 0, 0, 4, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0]);
        want.extend([7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        want.extend([0xfe, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1]);
        assert_eq!(bytes[..bytes.len() - HASH_BYTES], want);
    }

    #[test]
    fn every_damaged_byte_and_every_shorter_length_is_refused() {
        let good = sample().to_bytes();
        for at in 0..good.len() {
            let mut bad = good.clone();
            bad[at] ^= 0x10;
            assert!(Checkpoint::from_bytes(&bad).is_err(), "byte {at}");
            assert!(Checkpoint::from_bytes(&good[..at]).is_err(), "length {at}");
        }
        let mut long = good;
        long.push(0);
        assert!(Checkpoint::from_bytes(&long).is_err());
    }

    #[test]
    fn impossible_fields_are_refused_even_with_a_matching_hash() {
        let refused = |change: &dyn Fn(&mut Checkpoint), what: &str| {
            let mut c = sample();
            change(&mut c);
            let err = Checkpoint::from_bytes(&c.to_bytes()).unwrap_err();
            assert!(err.contains(what), "{err}");
        };
        refused(&|c| c.block = 0, "zero block");
        refused(&|c| c.blocks_per_verify = 0, "zero block");
        refused(&|c| c.iterations = 0, "block boundary");
        refused(&|c| c.iterations = 90, "block boundary");
        refused(&|c| c.iterations = 31, "block boundary");
        refused(&|c| c.residue = BigUint::ZERO, "residue");
        refused(&|c| c.check = BigUint::ZERO, "check product");
        refused(&|c| c.check += 1u32, "check product");
        let mut other = sample().to_bytes();
        other[8] = 2;
        rehash(&mut other);
        let err = Checkpoint::from_bytes(&other).unwrap_err();
        assert!(err.contains("version 2"), "{err}");
    }

    #[test]
    fn a_checkpoint_fits_only_its_exponent_and_block() {
        let c = sample();
        let opts = c.options();
        assert_eq!(
            (
                opts.block,
                opts.blocks_per_verify,
                opts.max_consecutive_errors
            ),
            (10, 4, 3)
        );
        assert_eq!(c.fits(89, &opts), Ok(()));
        assert!(c.fits(107, &opts).unwrap_err().contains("p = 89"));
        let other = CheckOptions { block: 11, ..opts };
        assert!(c.fits(89, &other).unwrap_err().contains("blocks of 10"));
    }
}
