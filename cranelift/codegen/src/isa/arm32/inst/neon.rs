//! NEON instructions: operands, emission and printing.

use super::emit::{machreg_to_dreg, machreg_to_gpr, put};
use super::*;
use crate::isa::arm32::lower::isle::generated_code::NeonInst;
use crate::machinst::{MachBuffers, OperandVisitor, Reg};
use alloc::string::String;
use cranelift_assembler_arm32::neon as asm;
use cranelift_assembler_arm32::{DReg, FReg, Mode, vfp};

/// The first of the registers for operands that have to be in consecutive registers:
/// all cores with NEON have `d16` to `d31`, which the register allocator doesn't know
/// and no call preserves.
const SCRATCH: u8 = 16;

fn scratch(index: u8) -> DReg {
    DReg(SCRATCH + index)
}

fn move_d(sink: &mut MachBuffers<Inst>, mode: Mode, d: DReg, m: DReg) {
    let inst = vfp::Vfp2 {
        op: vfp::Vfp2Op::Vmov,
        d: FReg::D(d),
        m: FReg::D(m),
    };
    put(sink, mode, inst);
}

impl NeonInst {
    pub(crate) fn get_operands(&mut self, collector: &mut impl OperandVisitor) {
        match self {
            NeonInst::Rrr { rd, rn, rm, .. }
            | NeonInst::VshlReg { rd, rn, rm, .. }
            | NeonInst::Vext { rd, rn, rm, .. } => {
                collector.reg_use(rn);
                collector.reg_use(rm);
                collector.reg_def(rd);
            }
            NeonInst::Vbsl { rd, mask, rn, rm } => {
                collector.reg_use(mask);
                collector.reg_use(rn);
                collector.reg_use(rm);
                collector.reg_reuse_def(rd, 0);
            }
            NeonInst::Rr { rd, rm, .. }
            | NeonInst::ShiftImm { rd, rm, .. }
            | NeonInst::VdupLane { rd, rm, .. } => {
                collector.reg_use(rm);
                collector.reg_def(rd);
            }
            // The operands are read before any result is written.
            NeonInst::Vmovl {
                rd_lo, rd_hi, rm, ..
            } => {
                collector.reg_use(rm);
                collector.reg_def(rd_lo);
                collector.reg_def(rd_hi);
            }
            NeonInst::Vmull {
                rd_lo,
                rd_hi,
                rn,
                rm,
                ..
            }
            | NeonInst::Permute {
                rd_n: rd_lo,
                rd_m: rd_hi,
                rn,
                rm,
                ..
            } => {
                collector.reg_use(rn);
                collector.reg_use(rm);
                collector.reg_def(rd_lo);
                collector.reg_def(rd_hi);
            }
            NeonInst::Narrow {
                rd, rm_lo, rm_hi, ..
            } => {
                collector.reg_use(rm_lo);
                collector.reg_use(rm_hi);
                collector.reg_def(rd);
            }
            NeonInst::Vtbl {
                len: _,
                rd,
                rn0,
                rn1,
                rn2,
                rn3,
                rm,
            } => {
                for reg in [rn0, rn1, rn2, rn3, rm] {
                    collector.reg_use(reg);
                }
                collector.reg_def(rd);
            }
            NeonInst::Vdup { rd, rt, .. } => {
                collector.reg_use(rt);
                collector.reg_def(rd);
            }
            NeonInst::GetLane { rt, rn, .. } => {
                collector.reg_use(rn);
                collector.reg_def(rt);
            }
            NeonInst::SetLane { rd, ri, rt, .. } => {
                collector.reg_use(ri);
                collector.reg_use(rt);
                collector.reg_reuse_def(rd, 0);
            }
            NeonInst::Imm { rd, .. } => collector.reg_def(rd),
            NeonInst::Load { rd, rn } => {
                collector.reg_use(rn);
                collector.reg_def(rd);
            }
            NeonInst::Store { rt, rn } => {
                collector.reg_use(rt);
                collector.reg_use(rn);
            }
        }
    }

    pub(crate) fn emit(&self, sink: &mut MachBuffers<Inst>, mode: Mode) {
        let dreg = |reg: &Reg| machreg_to_dreg(*reg);
        let def = |reg: &Writable<Reg>| machreg_to_dreg(reg.to_reg());
        match self {
            NeonInst::Rrr {
                op,
                size,
                rd,
                rn,
                rm,
            } => {
                let inst = asm::Neon3 {
                    op: *op,
                    size: *size,
                    d: def(rd),
                    n: dreg(rn),
                    m: dreg(rm),
                };
                put(sink, mode, inst);
            }
            NeonInst::Vbsl {
                rd,
                mask: _,
                rn,
                rm,
            } => {
                let inst = asm::NeonVbsl {
                    d: def(rd),
                    n: dreg(rn),
                    m: dreg(rm),
                };
                put(sink, mode, inst);
            }
            NeonInst::VshlReg {
                unsigned,
                size,
                rd,
                rm,
                rn,
            } => {
                let inst = asm::NeonVshl {
                    unsigned: *unsigned,
                    size: *size,
                    d: def(rd),
                    m: dreg(rm),
                    n: dreg(rn),
                };
                put(sink, mode, inst);
            }
            NeonInst::Rr { op, size, rd, rm } => {
                let inst = asm::Neon2 {
                    op: *op,
                    size: *size,
                    d: def(rd),
                    m: dreg(rm),
                };
                put(sink, mode, inst);
            }
            NeonInst::ShiftImm {
                op,
                size,
                rd,
                rm,
                amount,
            } => {
                let inst = asm::NeonShiftImm {
                    op: *op,
                    size: *size,
                    d: def(rd),
                    m: dreg(rm),
                    amount: *amount,
                };
                put(sink, mode, inst);
            }
            NeonInst::Vmovl {
                unsigned,
                size,
                rd_lo,
                rd_hi,
                rm,
            } => {
                let inst = asm::NeonVmovl {
                    unsigned: *unsigned,
                    size: *size,
                    qd: scratch(0),
                    m: dreg(rm),
                };
                put(sink, mode, inst);
                move_d(sink, mode, def(rd_lo), scratch(0));
                move_d(sink, mode, def(rd_hi), scratch(1));
            }
            NeonInst::Vmull {
                unsigned,
                size,
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => {
                let inst = asm::NeonVmull {
                    unsigned: *unsigned,
                    size: *size,
                    qd: scratch(0),
                    n: dreg(rn),
                    m: dreg(rm),
                };
                put(sink, mode, inst);
                move_d(sink, mode, def(rd_lo), scratch(0));
                move_d(sink, mode, def(rd_hi), scratch(1));
            }
            NeonInst::Narrow {
                op,
                size,
                rd,
                rm_lo,
                rm_hi,
            } => {
                move_d(sink, mode, scratch(0), dreg(rm_lo));
                move_d(sink, mode, scratch(1), dreg(rm_hi));
                let inst = asm::NeonNarrow {
                    op: *op,
                    size: *size,
                    d: def(rd),
                    qm: scratch(0),
                };
                put(sink, mode, inst);
            }
            NeonInst::Vtbl {
                len,
                rd,
                rn0,
                rn1,
                rn2,
                rn3,
                rm,
            } => {
                // A single register needs no copy.
                let n = if *len == 1 {
                    dreg(rn0)
                } else {
                    let table = [rn0, rn1, rn2, rn3];
                    for (i, reg) in (0..*len).zip(table) {
                        move_d(sink, mode, scratch(i), dreg(reg));
                    }
                    scratch(0)
                };
                let inst = asm::NeonVtbl {
                    d: def(rd),
                    n,
                    len: *len,
                    m: dreg(rm),
                };
                put(sink, mode, inst);
            }
            NeonInst::Permute {
                op,
                size,
                rd_n,
                rd_m,
                rn,
                rm,
            } => {
                move_d(sink, mode, scratch(0), dreg(rn));
                move_d(sink, mode, scratch(1), dreg(rm));
                let inst = asm::NeonPermute {
                    op: *op,
                    size: *size,
                    d: scratch(0),
                    m: scratch(1),
                };
                put(sink, mode, inst);
                move_d(sink, mode, def(rd_n), scratch(0));
                move_d(sink, mode, def(rd_m), scratch(1));
            }
            NeonInst::Vext { rd, rn, rm, amount } => {
                let inst = asm::NeonVext {
                    d: def(rd),
                    n: dreg(rn),
                    m: dreg(rm),
                    amount: *amount,
                };
                put(sink, mode, inst);
            }
            NeonInst::Vdup { size, rd, rt } => {
                let inst = asm::NeonVdup {
                    size: *size,
                    d: def(rd),
                    rt: machreg_to_gpr(*rt),
                };
                put(sink, mode, inst);
            }
            NeonInst::VdupLane { size, rd, rm, lane } => {
                let inst = asm::NeonVdupLane {
                    size: *size,
                    d: def(rd),
                    m: dreg(rm),
                    lane: *lane,
                };
                put(sink, mode, inst);
            }
            NeonInst::GetLane {
                unsigned,
                size,
                rt,
                rn,
                lane,
            } => {
                let inst = asm::NeonGetLane {
                    unsigned: *unsigned,
                    size: *size,
                    rt: machreg_to_gpr(rt.to_reg()),
                    n: dreg(rn),
                    lane: *lane,
                };
                put(sink, mode, inst);
            }
            NeonInst::SetLane {
                size,
                rd,
                ri: _,
                lane,
                rt,
            } => {
                let inst = asm::NeonSetLane {
                    size: *size,
                    d: def(rd),
                    lane: *lane,
                    rt: machreg_to_gpr(*rt),
                };
                put(sink, mode, inst);
            }
            NeonInst::Imm { rd, value } => {
                let inst = asm::NeonVmovImm {
                    d: def(rd),
                    value: *value,
                };
                put(sink, mode, inst);
            }
            NeonInst::Load { rd, rn } => {
                let inst = asm::NeonVld1 {
                    d: def(rd),
                    rn: machreg_to_gpr(*rn),
                };
                put(sink, mode, inst);
            }
            NeonInst::Store { rt, rn } => {
                let inst = asm::NeonVst1 {
                    d: dreg(rt),
                    rn: machreg_to_gpr(*rn),
                };
                put(sink, mode, inst);
            }
        }
    }

    pub(crate) fn print(&self) -> String {
        let r = |reg: &Reg| reg_name(*reg);
        let w = |reg: &Writable<Reg>| reg_name(reg.to_reg());
        // `VqaddS` with 8-bit lanes is `vqadd.s8`.
        let name = |op: &dyn core::fmt::Debug, size: &asm::NeonSize| {
            let op = alloc::format!("{op:?}");
            let bits = size.bits();
            for (variant, suffix) in [("S", "s"), ("U", "u"), ("F", "f")] {
                if let Some(op) = op.strip_suffix(variant) {
                    return alloc::format!("{}.{suffix}{bits}", op.to_lowercase());
                }
            }
            alloc::format!("{}.{bits}", op.to_lowercase())
        };
        let sign = |unsigned: &bool| if *unsigned { "u" } else { "s" };
        match self {
            NeonInst::Rrr {
                op,
                size,
                rd,
                rn,
                rm,
            } => alloc::format!("{} {}, {}, {}", name(op, size), w(rd), r(rn), r(rm)),
            NeonInst::Vbsl { rd, mask, rn, rm } => {
                alloc::format!("vbsl {}, {}, {}, {}", w(rd), r(mask), r(rn), r(rm))
            }
            NeonInst::VshlReg {
                unsigned,
                size,
                rd,
                rm,
                rn,
            } => alloc::format!(
                "vshl.{}{} {}, {}, {}",
                sign(unsigned),
                size.bits(),
                w(rd),
                r(rm),
                r(rn)
            ),
            NeonInst::Rr { op, size, rd, rm } => {
                alloc::format!("{} {}, {}", name(op, size), w(rd), r(rm))
            }
            NeonInst::ShiftImm {
                op,
                size,
                rd,
                rm,
                amount,
            } => alloc::format!("{} {}, {}, #{amount}", name(op, size), w(rd), r(rm)),
            NeonInst::Vmovl {
                unsigned,
                size,
                rd_lo,
                rd_hi,
                rm,
            } => alloc::format!(
                "vmovl.{}{} {{{}, {}}}, {}",
                sign(unsigned),
                size.bits(),
                w(rd_lo),
                w(rd_hi),
                r(rm)
            ),
            NeonInst::Vmull {
                unsigned,
                size,
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => alloc::format!(
                "vmull.{}{} {{{}, {}}}, {}, {}",
                sign(unsigned),
                size.bits(),
                w(rd_lo),
                w(rd_hi),
                r(rn),
                r(rm)
            ),
            NeonInst::Narrow {
                op,
                size,
                rd,
                rm_lo,
                rm_hi,
            } => alloc::format!(
                "{} {}, {{{}, {}}}",
                name(op, size),
                w(rd),
                r(rm_lo),
                r(rm_hi)
            ),
            NeonInst::Vtbl {
                len,
                rd,
                rn0,
                rn1,
                rn2,
                rn3,
                rm,
            } => {
                let table = [rn0, rn1, rn2, rn3];
                let table: alloc::vec::Vec<_> =
                    table[..usize::from(*len)].iter().map(|n| r(n)).collect();
                alloc::format!("vtbl.8 {}, {{{}}}, {}", w(rd), table.join(", "), r(rm))
            }
            NeonInst::Permute {
                op,
                size,
                rd_n,
                rd_m,
                rn,
                rm,
            } => alloc::format!(
                "{} {{{}, {}}}, {}, {}",
                name(op, size),
                w(rd_n),
                w(rd_m),
                r(rn),
                r(rm)
            ),
            NeonInst::Vext { rd, rn, rm, amount } => {
                alloc::format!("vext.8 {}, {}, {}, #{amount}", w(rd), r(rn), r(rm))
            }
            NeonInst::Vdup { size, rd, rt } => {
                alloc::format!("vdup.{} {}, {}", size.bits(), w(rd), r(rt))
            }
            NeonInst::VdupLane { size, rd, rm, lane } => {
                alloc::format!("vdup.{} {}, {}[{lane}]", size.bits(), w(rd), r(rm))
            }
            NeonInst::GetLane {
                unsigned,
                size,
                rt,
                rn,
                lane,
            } => alloc::format!(
                "vmov.{}{} {}, {}[{lane}]",
                sign(unsigned),
                size.bits(),
                w(rt),
                r(rn)
            ),
            NeonInst::SetLane {
                size,
                rd,
                ri,
                lane,
                rt,
            } => alloc::format!(
                "vmov.{} {}[{lane}], {}, {}",
                size.bits(),
                w(rd),
                r(ri),
                r(rt)
            ),
            NeonInst::Imm { rd, value } => alloc::format!("vmov {}, #{value:#x}", w(rd)),
            NeonInst::Load { rd, rn } => alloc::format!("vld1.8 {{{}}}, [{}]", w(rd), r(rn)),
            NeonInst::Store { rt, rn } => alloc::format!("vst1.8 {{{}}}, [{}]", r(rt), r(rn)),
        }
    }
}
