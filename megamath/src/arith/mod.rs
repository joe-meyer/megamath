//! Number representations and the arithmetic on them: [`montgomery`] (modular, for the Fermat
//! test), [`hugeint`] (integers of any size, multiplied up to a hundred million digits; its `limbs`
//! module is plain arithmetic on fixed-width multi-limb values, the reference for the generated kernel
//! functions in `kernel::limb_ops`), [`gfq`] (the fields GF(M31^2) and GF(M61^2)) and [`mersenne`]
//! (squaring modulo `2^p - 1` by a weighted transform over those fields, the CPU twin of the stages in
//! `kernel::mersenne`).

pub mod gfq;
pub mod hugeint;
pub mod mersenne;
pub mod montgomery;
