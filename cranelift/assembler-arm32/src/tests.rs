//! Encoding tests: each form is assembled and then disassembled with capstone
//! (in ARM mode); the disassembly must match the expected text.

extern crate std;

use crate::bits::*;
use crate::branch::*;
use crate::div::*;
use crate::dp::*;
use crate::dsp::*;
use crate::ext::*;
use crate::mem::*;
use crate::mov::*;
use crate::mul::*;
use crate::parallel::*;
use crate::sat::*;
use crate::sync::*;
use crate::vfp::*;
use crate::*;
use capstone::arch::{self, BuildsCapstone, BuildsCapstoneEndian, BuildsCapstoneExtraMode};
use capstone::{Capstone, Endian};
use std::string::{String, ToString};
use std::vec::Vec;
use std::{format, vec};

/// A sink collecting words.
#[derive(Default)]
struct Words(Vec<u32>);

impl CodeSink for Words {
    fn put4(&mut self, word: u32) {
        self.0.push(word);
    }
    fn put2(&mut self, _half: u16) {
        panic!("unexpected T32 halfword");
    }
}

fn capstone() -> Capstone {
    Capstone::new()
        .arm()
        .mode(arch::arm::ArchMode::Arm)
        .extra_mode([arch::arm::ArchExtraMode::V8].iter().copied())
        .endian(Endian::Little)
        .build()
        .unwrap()
}

macro_rules! define_check {
    ($name:ident) => {
        fn $name(inst: impl Into<Encodable>, expected: &str) {
            let mut sink = Words::default();
            inst.into().encode(&mut sink);
            assert_eq!(sink.0.len(), 1);
            let word = sink.0[0];
            let cs = capstone();
            let insns = cs.disasm_all(&word.to_le_bytes(), 0x1000).unwrap();
            assert_eq!(insns.len(), 1, "{word:#010x} did not disassemble");
            let insn = insns.iter().next().unwrap();
            let text = format!(
                "{} {}",
                insn.mnemonic().unwrap(),
                insn.op_str().unwrap_or("")
            );
            assert_eq!(
                text.trim(),
                expected,
                "encoding {word:#010x} disassembled unexpectedly"
            );
        }
    };
}

/// Type-erased A32 encoding via the public `encode`.
struct Encodable(std::boxed::Box<dyn Fn(Mode, &mut Words)>);

impl Encodable {
    fn encode(&self, sink: &mut Words) {
        (self.0)(Mode::A32, sink)
    }
}

macro_rules! encodable {
    ($($ty:ident),* $(,)?) => {$(
        impl From<$ty> for Encodable {
            fn from(i: $ty) -> Encodable {
                Encodable(std::boxed::Box::new(move |m, s| i.encode(m, s)))
            }
        }
    )*};
}
encodable!(
    DpImm,
    DpReg,
    DpRegShiftedReg,
    MovRegCond,
    Nop,
    Udf,
    Movw,
    Movt,
    B,
    BCond,
    Bl,
    Bx,
    Blx,
    LdrImm,
    StrImm,
    LdrReg,
    StrReg,
    HalfImm,
    LdmStm,
    Push,
    Pop,
    Mul,
    Mla,
    Mls,
    Mull,
    Mlal,
    Div,
    BitUnary,
    Bfc,
    Bfi,
    Bfx,
    Pkh,
    Sel,
    Qarith,
    Sat,
    ParallelAddSub,
    Extend,
    ExtendAdd,
    Dsp3,
    Dsp4,
    DspLong,
    LoadEx,
    StoreEx,
    Lda,
    Stl,
    Barrier,
    Vfp3,
    Vfp2,
    Vldr,
    Vstr,
    VmovToS,
    VmovFromS,
    VmovToD,
    VmovFromD,
    VmrsApsr,
    Vcmp,
    VcvtF32ToF64,
    VcvtF64ToF32,
    VcvtToInt,
    VcvtFromInt,
    VmovF64Cond,
    VminmaxNm,
);

define_check!(check);

const fn r(n: u8) -> Gpr {
    Gpr(n)
}
const fn s(n: u8) -> FReg {
    FReg::S(SReg(n))
}
const fn d(n: u8) -> FReg {
    FReg::D(DReg(n))
}

#[test]
fn data_processing() {
    for (op, name) in [
        (DpOp::And, "and"),
        (DpOp::Eor, "eor"),
        (DpOp::Sub, "sub"),
        (DpOp::Rsb, "rsb"),
        (DpOp::Add, "add"),
        (DpOp::Adc, "adc"),
        (DpOp::Sbc, "sbc"),
        (DpOp::Rsc, "rsc"),
        (DpOp::Orr, "orr"),
        (DpOp::Bic, "bic"),
    ] {
        check(
            DpReg {
                op,
                s: false,
                rd: r(1),
                rn: r(2),
                rm: r(3),
                shift: Shift::NONE,
            },
            &format!("{name} r1, r2, r3"),
        );
        check(
            DpImm {
                op,
                s: true,
                rd: r(4),
                rn: r(5),
                imm12: 0x1ff,
            },
            &format!("{name}s r4, r5, #0xc000003f"),
        );
    }
    for (op, name) in [
        (DpOp::Tst, "tst"),
        (DpOp::Teq, "teq"),
        (DpOp::Cmp, "cmp"),
        (DpOp::Cmn, "cmn"),
    ] {
        check(
            DpReg {
                op,
                s: true,
                rd: r(0),
                rn: r(6),
                rm: r(7),
                shift: Shift::NONE,
            },
            &format!("{name} r6, r7"),
        );
        check(
            DpImm {
                op,
                s: true,
                rd: r(0),
                rn: r(6),
                imm12: 0,
            },
            &format!("{name} r6, #0"),
        );
    }
    check(
        DpReg {
            op: DpOp::Mov,
            s: false,
            rd: r(8),
            rn: r(0),
            rm: r(9),
            shift: Shift::NONE,
        },
        "mov r8, sb",
    );
    check(
        DpReg {
            op: DpOp::Mvn,
            s: false,
            rd: r(8),
            rn: r(0),
            rm: r(9),
            shift: Shift::NONE,
        },
        "mvn r8, sb",
    );
    check(
        DpImm {
            op: DpOp::Mov,
            s: false,
            rd: r(0),
            rn: r(0),
            imm12: 0x4ff,
        },
        "mov r0, #0xff000000",
    );
    // `add pc, pc, r2, lsl #2` (jump-table dispatch).
    check(
        DpReg {
            op: DpOp::Add,
            s: false,
            rd: Gpr::PC,
            rn: Gpr::PC,
            rm: r(2),
            shift: Shift {
                kind: ShiftKind::Lsl,
                amount: 2,
            },
        },
        "add pc, pc, r2, lsl #2",
    );
    // Shifts and rrx are `mov` with a shifted operand.
    for (kind, name) in [
        (ShiftKind::Lsl, "lsl"),
        (ShiftKind::Lsr, "lsr"),
        (ShiftKind::Asr, "asr"),
        (ShiftKind::Ror, "ror"),
    ] {
        check(
            DpReg {
                op: DpOp::Mov,
                s: false,
                rd: r(1),
                rn: r(0),
                rm: r(2),
                shift: Shift { kind, amount: 5 },
            },
            &format!("{name} r1, r2, #5"),
        );
        check(
            DpRegShiftedReg {
                op: DpOp::Mov,
                s: false,
                rd: r(1),
                rn: r(0),
                rm: r(2),
                kind,
                rs: r(3),
            },
            &format!("{name} r1, r2, r3"),
        );
    }
    check(
        DpReg {
            op: DpOp::Mov,
            s: false,
            rd: r(1),
            rn: r(0),
            rm: r(2),
            shift: Shift::RRX,
        },
        "rrx r1, r2",
    );
    check(
        MovRegCond {
            cond: Cond::Lt,
            rd: r(1),
            rm: r(2),
        },
        "movlt r1, r2",
    );
    check(Nop, "nop");
    check(Udf { imm16: 0 }, "udf #0");
    check(Udf { imm16: 0x1234 }, "udf #0x1234");
}

#[test]
fn moves() {
    check(
        Movw {
            rd: r(3),
            imm16: 0xabcd,
        },
        "movw r3, #0xabcd",
    );
    check(
        Movt {
            rd: r(3),
            imm16: 0x1234,
        },
        "movt r3, #0x1234",
    );
}

#[test]
fn branches() {
    check(B { imm24: 4 }, "b #0x1018");
    check(Bl { imm24: 0 }, "bl #0x1008");
    check(
        BCond {
            cond: Cond::Ne,
            imm24: 1,
        },
        "bne #0x100c",
    );
    check(
        BCond {
            cond: Cond::Hs,
            imm24: 0,
        },
        "bhs #0x1008",
    );
    check(Bx { rm: Gpr::LR }, "bx lr");
    check(Blx { rm: r(4) }, "blx r4");
}

#[test]
fn loads_and_stores() {
    for (byte, ldr, str) in [(false, "ldr", "str"), (true, "ldrb", "strb")] {
        check(
            LdrImm {
                byte,
                rt: r(1),
                rn: r(2),
                offset: 8,
            },
            &format!("{ldr} r1, [r2, #8]"),
        );
        check(
            LdrImm {
                byte,
                rt: r(1),
                rn: r(2),
                offset: -4,
            },
            &format!("{ldr} r1, [r2, #-4]"),
        );
        check(
            StrImm {
                byte,
                rt: r(1),
                rn: r(2),
                offset: 4095,
            },
            &format!("{str} r1, [r2, #0xfff]"),
        );
        check(
            LdrReg {
                byte,
                rt: r(1),
                rn: r(2),
                rm: r(3),
            },
            &format!("{ldr} r1, [r2, r3]"),
        );
        check(
            StrReg {
                byte,
                rt: r(1),
                rn: r(2),
                rm: r(3),
            },
            &format!("{str} r1, [r2, r3]"),
        );
    }
    check(
        LdrImm {
            byte: false,
            rt: r(0),
            rn: Gpr::PC,
            offset: 0,
        },
        "ldr r0, [pc]",
    );
    for (op, text) in [
        (HalfOp::Strh, "strh r1, [r2, #6]"),
        (HalfOp::Ldrh, "ldrh r1, [r2, #6]"),
        (HalfOp::Ldrsb, "ldrsb r1, [r2, #6]"),
        (HalfOp::Ldrsh, "ldrsh r1, [r2, #6]"),
    ] {
        check(
            HalfImm {
                op,
                rt: r(1),
                rn: r(2),
                offset: 6,
            },
            text,
        );
    }
    check(
        HalfImm {
            op: HalfOp::Ldrh,
            rt: r(1),
            rn: r(2),
            offset: -255,
        },
        "ldrh r1, [r2, #-0xff]",
    );
    check(
        LdmStm {
            load: true,
            rn: r(0),
            writeback: true,
            reg_list: 0b110,
        },
        "ldm r0!, {r1, r2}",
    );
    check(
        LdmStm {
            load: false,
            rn: r(0),
            writeback: false,
            reg_list: 0b110,
        },
        "stm r0, {r1, r2}",
    );
    check(
        Push { reg_list: 0x4ff0 },
        "push {r4, r5, r6, r7, r8, sb, sl, fp, lr}",
    );
    check(Pop { reg_list: 0x8010 }, "pop {r4, pc}");
}

#[test]
fn multiplies() {
    check(
        Mul {
            rd: r(1),
            rn: r(2),
            rm: r(3),
        },
        "mul r1, r2, r3",
    );
    check(
        Mla {
            rd: r(1),
            rn: r(2),
            rm: r(3),
            ra: r(4),
        },
        "mla r1, r2, r3, r4",
    );
    check(
        Mls {
            rd: r(1),
            rn: r(2),
            rm: r(3),
            ra: r(4),
        },
        "mls r1, r2, r3, r4",
    );
    for (signed, name) in [(false, "umull"), (true, "smull")] {
        check(
            Mull {
                signed,
                rd_lo: r(1),
                rd_hi: r(2),
                rn: r(3),
                rm: r(4),
            },
            &format!("{name} r1, r2, r3, r4"),
        );
    }
    for (signed, name) in [(false, "umlal"), (true, "smlal")] {
        check(
            Mlal {
                signed,
                rd_lo: r(1),
                rd_hi: r(2),
                rn: r(3),
                rm: r(4),
            },
            &format!("{name} r1, r2, r3, r4"),
        );
    }
    check(
        Div {
            signed: true,
            rd: r(1),
            rn: r(2),
            rm: r(3),
        },
        "sdiv r1, r2, r3",
    );
    check(
        Div {
            signed: false,
            rd: r(1),
            rn: r(2),
            rm: r(3),
        },
        "udiv r1, r2, r3",
    );
}

#[test]
fn bit_manipulation() {
    for (op, name) in [
        (BitOp::Clz, "clz"),
        (BitOp::Rev, "rev"),
        (BitOp::Rev16, "rev16"),
        (BitOp::Rbit, "rbit"),
        (BitOp::Revsh, "revsh"),
    ] {
        check(
            BitUnary {
                op,
                rd: r(1),
                rm: r(2),
            },
            &format!("{name} r1, r2"),
        );
    }
    check(
        Bfc {
            rd: r(1),
            lsb: 4,
            width: 8,
        },
        "bfc r1, #4, #8",
    );
    check(
        Bfi {
            rd: r(1),
            rn: r(2),
            lsb: 4,
            width: 8,
        },
        "bfi r1, r2, #4, #8",
    );
    check(
        Bfx {
            op: BfxOp::Sbfx,
            rd: r(1),
            rn: r(2),
            lsb: 3,
            width: 5,
        },
        "sbfx r1, r2, #3, #5",
    );
    check(
        Bfx {
            op: BfxOp::Ubfx,
            rd: r(1),
            rn: r(2),
            lsb: 3,
            width: 5,
        },
        "ubfx r1, r2, #3, #5",
    );
    check(
        Pkh {
            op: PkhOp::Pkhbt,
            rd: r(1),
            rn: r(2),
            rm: r(3),
        },
        "pkhbt r1, r2, r3",
    );
    check(
        Pkh {
            op: PkhOp::Pkhtb,
            rd: r(1),
            rn: r(2),
            rm: r(3),
        },
        "pkhtb r1, r2, r3, asr #0x20",
    );
    check(
        Sel {
            rd: r(1),
            rn: r(2),
            rm: r(3),
        },
        "sel r1, r2, r3",
    );
}

#[test]
fn saturating() {
    for (op, name) in [
        (QOp::Qadd, "qadd"),
        (QOp::Qsub, "qsub"),
        (QOp::Qdadd, "qdadd"),
        (QOp::Qdsub, "qdsub"),
    ] {
        check(
            Qarith {
                op,
                rd: r(1),
                rm: r(2),
                rn: r(3),
            },
            &format!("{name} r1, r2, r3"),
        );
    }
    check(
        Sat {
            op: SatOp::Ssat,
            rd: r(1),
            sat_bits: 8,
            rm: r(2),
        },
        "ssat r1, #8, r2",
    );
    check(
        Sat {
            op: SatOp::Usat,
            rd: r(1),
            sat_bits: 8,
            rm: r(2),
        },
        "usat r1, #8, r2",
    );
    check(
        Sat {
            op: SatOp::Ssat16,
            rd: r(1),
            sat_bits: 8,
            rm: r(2),
        },
        "ssat16 r1, #8, r2",
    );
    check(
        Sat {
            op: SatOp::Usat16,
            rd: r(1),
            sat_bits: 8,
            rm: r(2),
        },
        "usat16 r1, #8, r2",
    );
}

#[test]
fn parallel() {
    use ParOp::*;
    let all = [
        (Sadd16, "sadd16"),
        (Sasx, "sasx"),
        (Ssax, "ssax"),
        (Ssub16, "ssub16"),
        (Sadd8, "sadd8"),
        (Ssub8, "ssub8"),
        (Qadd16, "qadd16"),
        (Qasx, "qasx"),
        (Qsax, "qsax"),
        (Qsub16, "qsub16"),
        (Qadd8, "qadd8"),
        (Qsub8, "qsub8"),
        (Shadd16, "shadd16"),
        (Shasx, "shasx"),
        (Shsax, "shsax"),
        (Shsub16, "shsub16"),
        (Shadd8, "shadd8"),
        (Shsub8, "shsub8"),
        (Uadd16, "uadd16"),
        (Uasx, "uasx"),
        (Usax, "usax"),
        (Usub16, "usub16"),
        (Uadd8, "uadd8"),
        (Usub8, "usub8"),
        (Uqadd16, "uqadd16"),
        (Uqasx, "uqasx"),
        (Uqsax, "uqsax"),
        (Uqsub16, "uqsub16"),
        (Uqadd8, "uqadd8"),
        (Uqsub8, "uqsub8"),
        (Uhadd16, "uhadd16"),
        (Uhasx, "uhasx"),
        (Uhsax, "uhsax"),
        (Uhsub16, "uhsub16"),
        (Uhadd8, "uhadd8"),
        (Uhsub8, "uhsub8"),
    ];
    assert_eq!(all.len(), 36);
    for (op, name) in all {
        check(
            ParallelAddSub {
                op,
                rd: r(1),
                rn: r(2),
                rm: r(3),
            },
            &format!("{name} r1, r2, r3"),
        );
    }
}

#[test]
fn extends() {
    for (op, name) in [
        (ExtOp::Sxtb, "sxtb"),
        (ExtOp::Sxth, "sxth"),
        (ExtOp::Uxtb, "uxtb"),
        (ExtOp::Uxth, "uxth"),
        (ExtOp::Sxtb16, "sxtb16"),
        (ExtOp::Uxtb16, "uxtb16"),
    ] {
        check(
            Extend {
                op,
                rd: r(1),
                rm: r(2),
            },
            &format!("{name} r1, r2"),
        );
    }
    for (op, name) in [
        (ExtAddOp::Sxtab, "sxtab"),
        (ExtAddOp::Sxtah, "sxtah"),
        (ExtAddOp::Sxtab16, "sxtab16"),
        (ExtAddOp::Uxtab, "uxtab"),
        (ExtAddOp::Uxtah, "uxtah"),
        (ExtAddOp::Uxtab16, "uxtab16"),
    ] {
        check(
            ExtendAdd {
                op,
                rd: r(1),
                rn: r(2),
                rm: r(3),
            },
            &format!("{name} r1, r2, r3"),
        );
    }
}

#[test]
fn dsp() {
    for (op, name) in [
        (Dsp3Op::Smulbb, "smulbb"),
        (Dsp3Op::Smulbt, "smulbt"),
        (Dsp3Op::Smultb, "smultb"),
        (Dsp3Op::Smultt, "smultt"),
        (Dsp3Op::Smulwb, "smulwb"),
        (Dsp3Op::Smulwt, "smulwt"),
        (Dsp3Op::Smmul, "smmul"),
        (Dsp3Op::Smuad, "smuad"),
        (Dsp3Op::Smusd, "smusd"),
    ] {
        check(
            Dsp3 {
                op,
                rd: r(1),
                rn: r(2),
                rm: r(3),
            },
            &format!("{name} r1, r2, r3"),
        );
    }
    for (op, name) in [
        (Dsp4Op::Smlabb, "smlabb"),
        (Dsp4Op::Smlabt, "smlabt"),
        (Dsp4Op::Smlatb, "smlatb"),
        (Dsp4Op::Smlatt, "smlatt"),
        (Dsp4Op::Smlawb, "smlawb"),
        (Dsp4Op::Smlawt, "smlawt"),
        (Dsp4Op::Smmla, "smmla"),
        (Dsp4Op::Smmls, "smmls"),
        (Dsp4Op::Smlad, "smlad"),
        (Dsp4Op::Smlsd, "smlsd"),
    ] {
        check(
            Dsp4 {
                op,
                rd: r(1),
                rn: r(2),
                rm: r(3),
                ra: r(4),
            },
            &format!("{name} r1, r2, r3, r4"),
        );
    }
    for (op, name) in [
        (DspLongOp::Smlalbb, "smlalbb"),
        (DspLongOp::Smlalbt, "smlalbt"),
        (DspLongOp::Smlaltb, "smlaltb"),
        (DspLongOp::Smlaltt, "smlaltt"),
        (DspLongOp::Smlald, "smlald"),
        (DspLongOp::Smlsld, "smlsld"),
        (DspLongOp::Umaal, "umaal"),
    ] {
        check(
            DspLong {
                op,
                rd_lo: r(1),
                rd_hi: r(2),
                rn: r(3),
                rm: r(4),
            },
            &format!("{name} r1, r2, r3, r4"),
        );
    }
}

#[test]
fn synchronization() {
    for (size, sfx) in [
        (Size::Byte, "b"),
        (Size::Half, "h"),
        (Size::Word, ""),
        (Size::DWord, "d"),
    ] {
        let (t, t2) = if size == Size::DWord {
            (r(2), ", r3")
        } else {
            (r(2), "")
        };
        check(
            LoadEx {
                acquire: false,
                size,
                rt: t,
                rn: r(1),
            },
            &format!("ldrex{sfx} r2{t2}, [r1]"),
        );
        check(
            LoadEx {
                acquire: true,
                size,
                rt: t,
                rn: r(1),
            },
            &format!("ldaex{sfx} r2{t2}, [r1]"),
        );
        check(
            StoreEx {
                release: false,
                size,
                rd: r(4),
                rt: t,
                rn: r(1),
            },
            &format!("strex{sfx} r4, r2{t2}, [r1]"),
        );
        check(
            StoreEx {
                release: true,
                size,
                rd: r(4),
                rt: t,
                rn: r(1),
            },
            &format!("stlex{sfx} r4, r2{t2}, [r1]"),
        );
    }
    for (size, sfx) in [(Size::Byte, "b"), (Size::Half, "h"), (Size::Word, "")] {
        check(
            Lda {
                size,
                rt: r(2),
                rn: r(1),
            },
            &format!("lda{sfx} r2, [r1]"),
        );
        check(
            Stl {
                size,
                rt: r(2),
                rn: r(1),
            },
            &format!("stl{sfx} r2, [r1]"),
        );
    }
    check(Barrier { op: BarrierOp::Dmb }, "dmb sy");
    check(Barrier { op: BarrierOp::Dsb }, "dsb sy");
    check(Barrier { op: BarrierOp::Isb }, "isb sy");
    check(
        Barrier {
            op: BarrierOp::Clrex,
        },
        "clrex",
    );
}

#[test]
fn vfp() {
    for (op, name) in [
        (Vfp3Op::Vadd, "vadd"),
        (Vfp3Op::Vsub, "vsub"),
        (Vfp3Op::Vmul, "vmul"),
        (Vfp3Op::Vdiv, "vdiv"),
    ] {
        check(
            Vfp3 {
                op,
                d: s(1),
                n: s(2),
                m: s(31),
            },
            &format!("{name}.f32 s1, s2, s31"),
        );
        check(
            Vfp3 {
                op,
                d: d(1),
                n: d(2),
                m: d(31),
            },
            &format!("{name}.f64 d1, d2, d31"),
        );
    }
    for (op, name) in [
        (Vfp2Op::Vmov, "vmov"),
        (Vfp2Op::Vneg, "vneg"),
        (Vfp2Op::Vabs, "vabs"),
        (Vfp2Op::Vsqrt, "vsqrt"),
    ] {
        check(
            Vfp2 {
                op,
                d: s(3),
                m: s(4),
            },
            &format!("{name}.f32 s3, s4"),
        );
        check(
            Vfp2 {
                op,
                d: d(3),
                m: d(20),
            },
            &format!("{name}.f64 d3, d20"),
        );
    }
    check(
        Vldr {
            d: s(5),
            rn: r(1),
            offset: 8,
        },
        "vldr s5, [r1, #8]",
    );
    check(
        Vldr {
            d: d(5),
            rn: r(1),
            offset: -8,
        },
        "vldr d5, [r1, #-8]",
    );
    check(
        Vstr {
            d: s(5),
            rn: r(1),
            offset: 1020,
        },
        "vstr s5, [r1, #0x3fc]",
    );
    check(
        Vstr {
            d: d(5),
            rn: r(1),
            offset: 0,
        },
        "vstr d5, [r1]",
    );
    check(
        VmovToS {
            sn: SReg(3),
            rt: r(2),
        },
        "vmov s3, r2",
    );
    check(
        VmovFromS {
            rt: r(2),
            sn: SReg(3),
        },
        "vmov r2, s3",
    );
    check(
        VmovToD {
            dm: DReg(3),
            rt: r(1),
            rt2: r(2),
        },
        "vmov d3, r1, r2",
    );
    check(
        VmovFromD {
            rt: r(1),
            rt2: r(2),
            dm: DReg(3),
        },
        "vmov r1, r2, d3",
    );
    check(VmrsApsr, "vmrs apsr_nzcv, fpscr");
    check(Vcmp { d: s(1), m: s(2) }, "vcmp.f32 s1, s2");
    check(Vcmp { d: d(1), m: d(2) }, "vcmp.f64 d1, d2");
    check(
        VcvtF32ToF64 {
            d: DReg(1),
            m: SReg(3),
        },
        "vcvt.f64.f32 d1, s3",
    );
    check(
        VcvtF64ToF32 {
            d: SReg(1),
            m: DReg(3),
        },
        "vcvt.f32.f64 s1, d3",
    );
    for (signed, sfx) in [(true, "s32"), (false, "u32")] {
        check(
            VcvtToInt {
                signed,
                d: SReg(1),
                m: s(2),
            },
            &format!("vcvt.{sfx}.f32 s1, s2"),
        );
        check(
            VcvtToInt {
                signed,
                d: SReg(1),
                m: d(2),
            },
            &format!("vcvt.{sfx}.f64 s1, d2"),
        );
        check(
            VcvtFromInt {
                signed,
                d: s(1),
                m: SReg(2),
            },
            &format!("vcvt.f32.{sfx} s1, s2"),
        );
        check(
            VcvtFromInt {
                signed,
                d: d(1),
                m: SReg(2),
            },
            &format!("vcvt.f64.{sfx} d1, s2"),
        );
    }
    check(
        VmovF64Cond {
            cond: Cond::Eq,
            d: DReg(1),
            m: DReg(2),
        },
        "vmoveq.f64 d1, d2",
    );
    for (max, name) in [(false, "vminnm"), (true, "vmaxnm")] {
        check(
            VminmaxNm {
                max,
                d: s(1),
                n: s(2),
                m: s(3),
            },
            &format!("{name}.f32 s1, s2, s3"),
        );
        check(
            VminmaxNm {
                max,
                d: d(1),
                n: d(2),
                m: d(3),
            },
            &format!("{name}.f64 d1, d2, d3"),
        );
    }
}

#[test]
fn modified_immediates() {
    assert_eq!(encode_modified_imm(0xff), Some(0xff));
    assert_eq!(encode_modified_imm(0xff00_0000), Some(0x4ff));
    assert_eq!(encode_modified_imm(0x101), None);
    for v in [0u32, 1, 0xff, 0x3fc, 0xf000_000f, 0x8000_0000] {
        let enc = encode_modified_imm(v).unwrap();
        assert_eq!(decode_modified_imm(enc), v);
    }
}

#[test]
#[should_panic(expected = "T32 encoding of Nop")]
fn t32_is_unimplemented() {
    let mut sink = Words::default();
    Nop.encode(Mode::T32, &mut sink);
}

#[test]
fn word_sink() {
    let mut sink = WordSink::default();
    Bx { rm: Gpr::LR }.encode(Mode::A32, &mut sink);
    assert_eq!(sink.word, 0xe12f_ff1e);
    let _ = (String::new(), vec![0u8], 0.to_string());
}
