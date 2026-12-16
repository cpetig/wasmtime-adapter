//! Parallel (SIMD-within-a-register) add and subtract, ARMv6.

use crate::{COND_AL, Gpr, impl_encode};

/// A parallel add/subtract operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum ParOp {
    Sadd16,
    Sasx,
    Ssax,
    Ssub16,
    Sadd8,
    Ssub8,
    Qadd16,
    Qasx,
    Qsax,
    Qsub16,
    Qadd8,
    Qsub8,
    Shadd16,
    Shasx,
    Shsax,
    Shsub16,
    Shadd8,
    Shsub8,
    Uadd16,
    Uasx,
    Usax,
    Usub16,
    Uadd8,
    Usub8,
    Uqadd16,
    Uqasx,
    Uqsax,
    Uqsub16,
    Uqadd8,
    Uqsub8,
    Uhadd16,
    Uhasx,
    Uhsax,
    Uhsub16,
    Uhadd8,
    Uhsub8,
}

impl ParOp {
    /// The `(op1, op2)` fields: `op1` (bits 22:20) selects the prefix
    /// (signedness/saturation) and `op2` (bits 7:5) selects the operation.
    fn parts(self) -> (u32, u32) {
        // Prefixes: S=1, Q=2, SH=3, U=5, UQ=6, UH=7.
        // Ops: ADD16=0, ASX=1, SAX=2, SUB16=3, ADD8=4, SUB8=7.
        match self {
            ParOp::Sadd16 => (1, 0),
            ParOp::Sasx => (1, 1),
            ParOp::Ssax => (1, 2),
            ParOp::Ssub16 => (1, 3),
            ParOp::Sadd8 => (1, 4),
            ParOp::Ssub8 => (1, 7),
            ParOp::Qadd16 => (2, 0),
            ParOp::Qasx => (2, 1),
            ParOp::Qsax => (2, 2),
            ParOp::Qsub16 => (2, 3),
            ParOp::Qadd8 => (2, 4),
            ParOp::Qsub8 => (2, 7),
            ParOp::Shadd16 => (3, 0),
            ParOp::Shasx => (3, 1),
            ParOp::Shsax => (3, 2),
            ParOp::Shsub16 => (3, 3),
            ParOp::Shadd8 => (3, 4),
            ParOp::Shsub8 => (3, 7),
            ParOp::Uadd16 => (5, 0),
            ParOp::Uasx => (5, 1),
            ParOp::Usax => (5, 2),
            ParOp::Usub16 => (5, 3),
            ParOp::Uadd8 => (5, 4),
            ParOp::Usub8 => (5, 7),
            ParOp::Uqadd16 => (6, 0),
            ParOp::Uqasx => (6, 1),
            ParOp::Uqsax => (6, 2),
            ParOp::Uqsub16 => (6, 3),
            ParOp::Uqadd8 => (6, 4),
            ParOp::Uqsub8 => (6, 7),
            ParOp::Uhadd16 => (7, 0),
            ParOp::Uhasx => (7, 1),
            ParOp::Uhsax => (7, 2),
            ParOp::Uhsub16 => (7, 3),
            ParOp::Uhadd8 => (7, 4),
            ParOp::Uhsub8 => (7, 7),
        }
    }
}

/// `<op> rd, rn, rm` for the parallel add/subtract family -- SADD16, SASX,
/// ..., UHSUB8, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct ParallelAddSub {
    /// The operation.
    pub op: ParOp,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand.
    pub rn: Gpr,
    /// The second operand.
    pub rm: Gpr,
}

impl ParallelAddSub {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (op1, op2) = self.op.parts();
        COND_AL
            | 0x0600_0000
            | (op1 << 20)
            | 0x0000_0f00
            | (op2 << 5)
            | 0x10
            | (self.rn.bits() << 16)
            | (self.rd.bits() << 12)
            | self.rm.bits()
    }
}
impl_encode!(ParallelAddSub, a1);
