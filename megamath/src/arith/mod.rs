//! Number representations and the arithmetic on them: [`montgomery`] (modular, for the Fermat
//! test), [`hugeint`] (integers of any size, multiplied up to a hundred million digits; its `limbs`
//! module is plain arithmetic on fixed-width multi-limb values, the reference for the generated kernel
//! functions in `kernel::limb_ops`).

pub mod gfq;
pub mod hugeint;
pub mod mersenne;
pub mod montgomery;
