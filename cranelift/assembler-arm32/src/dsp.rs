//! DSP (ARMv5TE / ARMv6) multiply instructions.

use crate::{COND_AL, Gpr, impl_encode};

/// DSP multiplies with a single result (`op rd, rn, rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum Dsp3Op {
    Smulbb,
    Smulbt,
    Smultb,
    Smultt,
    Smulwb,
    Smulwt,
    Smmul,
    Smuad,
    Smusd,
}

/// `smulxy`/`smulwy`/`smmul`/`smuad`/`smusd rd, rn, rm` -- SMUL<x><y>,
/// SMULW<y>, SMMUL, SMUAD, SMUSD, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Dsp3 {
    /// The operation.
    pub op: Dsp3Op,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand.
    pub rn: Gpr,
    /// The second operand.
    pub rm: Gpr,
}

impl Dsp3 {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        // The half-select (M/N) and pre-select bits are baked into the template.
        let template = match self.op {
            Dsp3Op::Smulbb => 0x0160_0080,
            Dsp3Op::Smulbt => 0x0160_00c0,
            Dsp3Op::Smultb => 0x0160_00a0,
            Dsp3Op::Smultt => 0x0160_00e0,
            Dsp3Op::Smulwb => 0x0120_00a0,
            Dsp3Op::Smulwt => 0x0120_00e0,
            Dsp3Op::Smmul => 0x0750_f010,
            Dsp3Op::Smuad => 0x0700_f010,
            Dsp3Op::Smusd => 0x0700_f050,
        };
        COND_AL | template | (self.rd.bits() << 16) | (self.rm.bits() << 8) | self.rn.bits()
    }
}
impl_encode!(Dsp3, a1);

/// DSP multiply-accumulates (`op rd, rn, rm, ra`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum Dsp4Op {
    Smlabb,
    Smlabt,
    Smlatb,
    Smlatt,
    Smlawb,
    Smlawt,
    Smmla,
    Smmls,
    Smlad,
    Smlsd,
}

/// `smlaxy`/`smlawy`/`smmla`/`smmls`/`smlad`/`smlsd rd, rn, rm, ra` -- SMLA<x><y>,
/// SMLAW<y>, SMMLA, SMMLS, SMLAD, SMLSD, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Dsp4 {
    /// The operation.
    pub op: Dsp4Op,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand.
    pub rn: Gpr,
    /// The second operand.
    pub rm: Gpr,
    /// The accumulator.
    pub ra: Gpr,
}

impl Dsp4 {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let template = match self.op {
            Dsp4Op::Smlabb => 0x0100_0080,
            Dsp4Op::Smlabt => 0x0100_00c0,
            Dsp4Op::Smlatb => 0x0100_00a0,
            Dsp4Op::Smlatt => 0x0100_00e0,
            Dsp4Op::Smlawb => 0x0120_0080,
            Dsp4Op::Smlawt => 0x0120_00c0,
            Dsp4Op::Smmla => 0x0750_0010,
            Dsp4Op::Smmls => 0x0750_00d0,
            Dsp4Op::Smlad => 0x0700_0010,
            Dsp4Op::Smlsd => 0x0700_0050,
        };
        COND_AL
            | template
            | (self.rd.bits() << 16)
            | (self.ra.bits() << 12)
            | (self.rm.bits() << 8)
            | self.rn.bits()
    }
}
impl_encode!(Dsp4, a1);

/// DSP long multiply-accumulates (`op rd_lo, rd_hi, rn, rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum DspLongOp {
    Smlalbb,
    Smlalbt,
    Smlaltb,
    Smlaltt,
    Smlald,
    Smlsld,
    Umaal,
}

/// `smlalxy`/`smlald`/`smlsld`/`umaal rd_lo, rd_hi, rn, rm` -- SMLAL<x><y>,
/// SMLALD, SMLSLD, UMAAL, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct DspLong {
    /// The operation.
    pub op: DspLongOp,
    /// The low half of the accumulator/result.
    pub rd_lo: Gpr,
    /// The high half of the accumulator/result.
    pub rd_hi: Gpr,
    /// The first operand.
    pub rn: Gpr,
    /// The second operand.
    pub rm: Gpr,
}

impl DspLong {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let template = match self.op {
            DspLongOp::Smlalbb => 0x0140_0080,
            DspLongOp::Smlalbt => 0x0140_00c0,
            DspLongOp::Smlaltb => 0x0140_00a0,
            DspLongOp::Smlaltt => 0x0140_00e0,
            DspLongOp::Smlald => 0x0740_0010,
            DspLongOp::Smlsld => 0x0740_0050,
            DspLongOp::Umaal => 0x0040_0090,
        };
        COND_AL
            | template
            | (self.rd_hi.bits() << 16)
            | (self.rd_lo.bits() << 12)
            | (self.rm.bits() << 8)
            | self.rn.bits()
    }
}
impl_encode!(DspLong, a1);
