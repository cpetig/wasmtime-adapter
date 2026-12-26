//! Implementation of a standard Arm32 ABI.

use crate::CodegenResult;
use crate::ir;
use crate::ir::types::*;
use crate::ir::{Signature, Type};
use crate::isa;
use crate::isa::arm32::inst::*;
use crate::isa::arm32::settings::Flags as Arm32Flags;
use crate::isa::unwind::UnwindInst;
use crate::machinst::*;
use crate::settings;
use alloc::{boxed::Box, vec::Vec};
use regalloc2::{MachineEnv, PReg, PRegSet};
use smallvec::{SmallVec, smallvec};

/// Support for the arm32 ABI from the callee side (within a function body).
pub(crate) type Arm32Callee = Callee<Arm32MachineDeps>;

/// arm32-specific ABI behavior. This struct just serves as an implementation
/// point for the trait; it is never actually instantiated.
pub struct Arm32MachineDeps;

impl IsaFlags for Arm32Flags {}

impl ABIMachineSpec for Arm32MachineDeps {
    type I = Inst;
    type F = Arm32Flags;

    /// 128 MB, as with the other backends, to avoid overflow with 32-bit
    /// arithmetic on stack offsets.
    const STACK_ARG_RET_SIZE_LIMIT: u32 = 128 * 1024 * 1024;

    fn word_bits() -> u32 {
        32
    }

    fn stack_align(_call_conv: isa::CallConv) -> u32 {
        // AAPCS requires 8-byte stack alignment at public interfaces.
        8
    }

    fn compute_arg_locs(
        call_conv: isa::CallConv,
        flags: &settings::Flags,
        params: &[ir::AbiParam],
        args_or_rets: ArgsOrRets,
        add_ret_area_ptr: bool,
        mut args: ArgsAccumulator,
    ) -> CodegenResult<(u32, Option<usize>)> {
        if call_conv == isa::CallConv::Winch {
            return Err(crate::CodegenError::Unsupported(
                "the Winch calling convention on arm32".into(),
            ));
        }

        // Integer arguments/returns go in r0-r3 (r0-r1 for most returns), the rest on
        // the stack. This is a simplified AAPCS.
        let (x_start, x_end, d_end): (u8, u8, u8) = match args_or_rets {
            ArgsOrRets::Args => (0, 3, 7),
            // LLVM returns an i128 or f128 in r0-r3.
            ArgsOrRets::Rets if matches!(params, [ret] if matches!(ret.value_type, I128 | F128)) => {
                (0, 3, 1)
            }
            ArgsOrRets::Rets => (0, 1, 1),
        };
        let mut next_x_reg = x_start;
        // Float arguments follow AAPCS-VFP, through staging registers (see
        // `VfpArgs`). Float return values go in d0 and d1 (`s0` for a single
        // `f32`, as AAPCS-VFP requires).
        let mut vfp_args = AapcsVfpAllocator::default();
        let mut next_d_reg = 0u8;
        let mut next_stack: u32 = 0;

        // The pointer to the return area comes first, except for tail calls, where
        // it follows the arguments: a stack limit handler expects the first ones
        // in the same place in all functions.
        let is_tail = call_conv == isa::CallConv::Tail;
        let ret_area_ptr = if add_ret_area_ptr && !is_tail {
            assert!(ArgsOrRets::Args == args_or_rets);
            let reg = xreg(next_x_reg);
            next_x_reg += 1;
            Some(ABIArg::reg(
                reg.to_real_reg().unwrap(),
                I32,
                ir::ArgumentExtension::None,
                ir::ArgumentPurpose::Normal,
            ))
        } else {
            None
        };

        for param in params {
            if let ir::ArgumentPurpose::StructArgument(_) = param.purpose {
                panic!("StructArgument parameters are not supported on arm32.");
            }

            let (rcs, reg_tys) = Inst::rc_for_type(&param.value_type)?;

            // AAPCS: a 64-bit value passed in registers must start in an
            // even-numbered register (an r0:r1 / r2:r3 pair). If the aligned
            // pair would not fully fit, it goes entirely on the (8-aligned)
            // stack, so bump `next_x_reg` past the argument registers.
            if rcs == [RegClass::Int, RegClass::Int] {
                next_x_reg = align_to(u32::from(next_x_reg), 2) as u8;
                if next_x_reg + 1 > x_end {
                    next_x_reg = x_end + 1;
                    next_stack = align_to(next_stack, 8);
                }
            }

            // LLVM passes an i128 as four words, of which only the first is
            // aligned: the value can be split between r2, r3 and the stack. The
            // words of an f128 are not aligned at all.
            if param.value_type == I128 {
                next_x_reg = align_to(u32::from(next_x_reg), 2) as u8;
                if next_x_reg > x_end {
                    next_stack = align_to(next_stack, 8);
                }
            }

            let mut slots = ABIArgSlotVec::new();
            for (rc, reg_ty) in rcs.iter().zip(reg_tys.iter()) {
                let reg = match rc {
                    RegClass::Float if args_or_rets == ArgsOrRets::Args => {
                        vfp_args.alloc(*reg_ty == F64).map(dreg)
                    }
                    RegClass::Float if next_d_reg <= d_end => {
                        let r = dreg(next_d_reg);
                        next_d_reg += 1;
                        Some(r)
                    }
                    RegClass::Int if next_x_reg <= x_end => {
                        let r = xreg(next_x_reg);
                        next_x_reg += 1;
                        Some(r)
                    }
                    RegClass::Int | RegClass::Float => None,
                    RegClass::Vector => unreachable!("arm32 has no vector registers"),
                };
                if let Some(reg) = reg {
                    slots.push(ABIArgSlot::Reg {
                        reg: reg.to_real_reg().unwrap(),
                        ty: *reg_ty,
                        extension: param.extension,
                    });
                } else {
                    if args_or_rets == ArgsOrRets::Rets && !flags.enable_multi_ret_implicit_sret() {
                        return Err(crate::CodegenError::Unsupported(
                            "Too many return values to fit in registers.".into(),
                        ));
                    }
                    let size = core::cmp::max(reg_ty.bytes(), 4);
                    next_stack = align_to(next_stack, size);
                    slots.push(ABIArgSlot::Stack {
                        offset: next_stack as i64,
                        ty: *reg_ty,
                        extension: param.extension,
                    });
                    next_stack += size;
                }
            }
            args.push(ABIArg::Slots {
                slots,
                purpose: param.purpose,
            });
        }

        let ret_area_ptr = if add_ret_area_ptr && is_tail {
            assert!(ArgsOrRets::Args == args_or_rets);
            Some(if next_x_reg <= x_end {
                ABIArg::reg(
                    xreg(next_x_reg).to_real_reg().unwrap(),
                    I32,
                    ir::ArgumentExtension::None,
                    ir::ArgumentPurpose::Normal,
                )
            } else {
                let offset = i64::from(next_stack);
                next_stack += 4;
                ABIArg::stack(
                    offset,
                    I32,
                    ir::ArgumentExtension::None,
                    ir::ArgumentPurpose::Normal,
                )
            })
        } else {
            ret_area_ptr
        };

        let pos = if let Some(ret_area_ptr) = ret_area_ptr {
            args.push_non_formal(ret_area_ptr);
            Some(args.args().len() - 1)
        } else {
            None
        };

        next_stack = align_to(next_stack, Self::stack_align(call_conv));
        Ok((next_stack, pos))
    }

    fn gen_load_stack(mem: StackAMode, into_reg: Writable<Reg>, ty: Type) -> Inst {
        if into_reg.to_reg().class() == RegClass::Float {
            Inst::FpuLoad {
                size: stack_fpu_size(ty),
                rd: into_reg,
                mem: amode_from_stack(mem),
            }
        } else {
            Inst::Load {
                rt: into_reg,
                mem: amode_from_stack(mem),
                kind: LoadKind::Word,
            }
        }
    }

    fn gen_store_stack(mem: StackAMode, from_reg: Reg, ty: Type) -> Inst {
        if from_reg.class() == RegClass::Float {
            Inst::FpuStore {
                size: stack_fpu_size(ty),
                rt: from_reg,
                mem: amode_from_stack(mem),
            }
        } else {
            Inst::Store {
                rt: from_reg,
                mem: amode_from_stack(mem),
                kind: StoreKind::Word,
            }
        }
    }

    fn gen_move(to_reg: Writable<Reg>, from_reg: Reg, ty: Type) -> Inst {
        Inst::gen_move(to_reg, from_reg, ty)
    }

    fn gen_extend(
        to_reg: Writable<Reg>,
        from_reg: Reg,
        signed: bool,
        from_bits: u8,
        to_bits: u8,
    ) -> Inst {
        let op = match (signed, from_bits, to_bits) {
            (false, 8, 32) => ExtOp::Uxtb,
            (false, 16, 32) => ExtOp::Uxth,
            (true, 8, 32) => ExtOp::Sxtb,
            (true, 16, 32) => ExtOp::Sxth,
            _ => unimplemented!("cannot extend {from_bits} to {to_bits} as signed? {signed}"),
        };
        Inst::ExtRR {
            op,
            rd: to_reg,
            rm: from_reg,
            rotation: 0,
        }
    }

    fn get_ext_mode(
        _call_conv: isa::CallConv,
        specified: ir::ArgumentExtension,
        _location: ABIArgLocation,
    ) -> ir::ArgumentExtension {
        specified
    }

    fn gen_args(args: Box<[ArgPair]>) -> Inst {
        Inst::Args { args }
    }

    fn gen_rets(rets: Box<[RetPair]>) -> Inst {
        Inst::Rets { rets }
    }

    fn get_stacklimit_reg(_call_conv: isa::CallConv) -> Reg {
        spilltmp_reg()
    }

    fn gen_add_imm(
        _call_conv: isa::CallConv,
        into_reg: Writable<Reg>,
        from_reg: Reg,
        imm: u32,
    ) -> SmallInstVec<Inst> {
        // The stack-limit register (`ip`) is both source and destination here
        // and there is no second scratch register, so the addend is split into
        // byte-sized pieces: each is encodable as an immediate in both A32 and
        // T32.
        let mut insts = smallvec![];
        let mut from = from_reg;
        for k in 0..4 {
            let chunk = imm & (0xff << (8 * k));
            if chunk != 0 {
                insts.push(Inst::AluRRImm {
                    op: ALUOp::Add,
                    rd: into_reg,
                    rn: from,
                    imm: chunk,
                });
                from = into_reg.to_reg();
            }
        }
        if insts.is_empty() && from_reg != into_reg.to_reg() {
            insts.push(Inst::gen_move(into_reg, from_reg, I32));
        }
        insts
    }

    fn gen_stack_lower_bound_trap(limit_reg: Reg) -> SmallInstVec<Inst> {
        smallvec![
            Inst::CmpRR {
                op: CmpOp::Cmp,
                rn: stack_reg(),
                rm: limit_reg,
            },
            Inst::TrapIf {
                cond: Cond::Lo,
                code: ir::TrapCode::STACK_OVERFLOW,
            },
        ]
    }

    fn gen_stack_lower_bound_jump(
        limit_reg: Reg,
        handler: &ir::ExternalName,
    ) -> SmallInstVec<Inst> {
        smallvec![Inst::StackLimitJump {
            limit: limit_reg,
            handler: Box::new(handler.clone()),
        }]
    }

    fn gen_get_stack_addr(mem: StackAMode, into_reg: Writable<Reg>) -> Inst {
        Inst::LoadAddr {
            rd: into_reg,
            mem: amode_from_stack(mem),
        }
    }

    fn gen_load_base_offset(
        into_reg: Writable<Reg>,
        base: Reg,
        offset: i32,
        ty: Type,
    ) -> SmallInstVec<Inst> {
        let mem = AMode::RegOffset { rn: base, offset };
        smallvec![if into_reg.to_reg().class() == RegClass::Float {
            Inst::FpuLoad {
                size: stack_fpu_size(ty),
                rd: into_reg,
                mem,
            }
        } else {
            Inst::Load {
                rt: into_reg,
                mem,
                kind: LoadKind::Word,
            }
        }]
    }

    fn gen_store_base_offset(
        base: Reg,
        offset: i32,
        from_reg: Reg,
        ty: Type,
    ) -> SmallInstVec<Inst> {
        let mem = AMode::RegOffset { rn: base, offset };
        smallvec![if from_reg.class() == RegClass::Float {
            Inst::FpuStore {
                size: stack_fpu_size(ty),
                rt: from_reg,
                mem,
            }
        } else {
            Inst::Store {
                rt: from_reg,
                mem,
                kind: StoreKind::Word,
            }
        }]
    }

    fn gen_sp_reg_adjust(amount: i32) -> SmallInstVec<Inst> {
        if amount == 0 {
            smallvec![]
        } else {
            smallvec![Inst::AdjustSp { amount }]
        }
    }

    fn gen_prologue_frame_setup(
        _call_conv: isa::CallConv,
        flags: &settings::Flags,
        isa_flags: &Arm32Flags,
        frame_layout: &FrameLayout,
    ) -> SmallInstVec<Inst> {
        let mut insts = smallvec![];
        if frame_layout.setup_area_size > 0 {
            // push {callee-saved registers, fp, lr}; fp = address of the saved
            // fp (`sp` when no register is pushed with it), which is where
            // the unwinder expects the `{fp, lr}` record.
            let thumb = isa_flags.thumb_mode();
            let saved = gprs_saved_with_setup(thumb, frame_layout);
            insts.push(Inst::Push {
                reg_list: saved | fp_lr_reg_list(thumb),
            });
            if flags.unwind_info() {
                insts.push(Inst::Unwind {
                    inst: UnwindInst::PushFrameRegs {
                        offset_upward_to_caller_sp: 8 + 4 * saved.count_ones(),
                    },
                });
            }
            if saved == 0 {
                insts.push(Inst::MovReg {
                    rd: writable_fp_reg(thumb),
                    rm: stack_reg(),
                });
            } else {
                insts.push(Inst::AluRRImm {
                    op: ALUOp::Add,
                    rd: writable_fp_reg(thumb),
                    rn: stack_reg(),
                    imm: 4 * saved.count_ones(),
                });
            }
        }
        insts
    }

    fn gen_epilogue_frame_restore(
        call_conv: isa::CallConv,
        _flags: &settings::Flags,
        isa_flags: &Arm32Flags,
        frame_layout: &FrameLayout,
    ) -> SmallInstVec<Inst> {
        let mut insts = smallvec![];
        if frame_layout.setup_area_size > 0 {
            // pop {callee-saved registers, fp, lr}, or `pc` instead of `lr`
            // where nothing is left to do after that (see `pops_pc`).
            let thumb = isa_flags.thumb_mode();
            let saved = gprs_saved_with_setup(thumb, frame_layout);
            let ret = if pops_pc(call_conv, frame_layout) {
                (1 << fp_enc(thumb)) | (1 << 15)
            } else {
                fp_lr_reg_list(thumb)
            };
            insts.push(Inst::Pop {
                reg_list: saved | ret,
            });
        }
        // The `tail` convention has the callee pop its incoming stack
        // arguments (including the space `return_call`s grew them by).
        if call_conv == isa::CallConv::Tail && frame_layout.tail_args_size > 0 {
            insts.extend(Self::gen_sp_reg_adjust(
                frame_layout.tail_args_size.try_into().unwrap(),
            ));
        }
        insts
    }

    fn gen_return(
        call_conv: isa::CallConv,
        _isa_flags: &Arm32Flags,
        frame_layout: &FrameLayout,
    ) -> SmallInstVec<Inst> {
        if pops_pc(call_conv, frame_layout) {
            // The epilogue's `pop` already returned.
            smallvec![]
        } else {
            smallvec![Inst::Ret]
        }
    }

    fn gen_probestack(_insts: &mut SmallInstVec<Self::I>, _frame_size: u32) {
        unimplemented!("arm32: probestack not yet implemented")
    }

    fn gen_inline_probestack(
        insts: &mut SmallInstVec<Self::I>,
        _call_conv: isa::CallConv,
        frame_size: u32,
        guard_size: u32,
    ) {
        // Up to this many probes the unrolled code isn't bigger than the loop.
        const PROBE_MAX_UNROLL: u32 = 3;

        // Round down, as only whole guard regions could be skipped.
        let probe_count = frame_size / guard_size;
        if probe_count == 0 {
            return;
        }

        // Valgrind expects no writes below the stack pointer, so move it along
        // with the probes and restore it at the end. This also means that a
        // single temporary is enough. That matters because the arguments are
        // live and callee-saved registers may not have been saved yet, which
        // only leaves `ip`.
        if probe_count <= PROBE_MAX_UNROLL {
            for _ in 0..probe_count {
                insts.extend(Self::gen_sp_reg_adjust(-(guard_size as i32)));
                insts.push(Inst::Store {
                    // The value doesn't matter.
                    rt: spilltmp_reg(),
                    mem: AMode::SPOffset { offset: 0 },
                    kind: StoreKind::Word,
                });
            }
        } else {
            let limit = Writable::from_reg(spilltmp_reg());
            let probed = guard_size * probe_count;
            insts.push(Inst::Movw {
                rd: limit,
                imm16: probed & 0xffff,
            });
            if probed >> 16 != 0 {
                insts.push(Inst::Movt {
                    rd: limit,
                    imm16: probed >> 16,
                });
            }
            insts.push(Inst::AluRRR {
                op: ALUOp::Sub,
                rd: limit,
                rn: stack_reg(),
                rm: limit.to_reg(),
            });
            insts.push(Inst::StackProbeLoop {
                limit: limit.to_reg(),
                guard_size,
            });
        }
        insts.extend(Self::gen_sp_reg_adjust((guard_size * probe_count) as i32));
    }

    fn gen_clobber_save(
        _call_conv: isa::CallConv,
        flags: &settings::Flags,
        isa_flags: &Self::F,
        frame_layout: &FrameLayout,
    ) -> SmallVec<[Inst; 16]> {
        let mut insts = smallvec![];

        if flags.unwind_info() && frame_layout.setup_area_size > 0 {
            insts.push(Inst::Unwind {
                inst: UnwindInst::DefineNewFrame {
                    offset_upward_to_caller_sp: frame_layout.setup_area_size,
                    offset_downward_to_clobbers: frame_layout.clobber_size,
                },
            });
        }

        // When a `return_call` in this function needs more stack arguments
        // than we were called with, grow the incoming argument area downwards
        // and move the saved fp/lr (and fp itself) down below it.
        let incoming_args_diff = frame_layout.tail_args_size - frame_layout.incoming_args_size;
        if incoming_args_diff > 0 {
            insts.extend(Self::gen_sp_reg_adjust(-(incoming_args_diff as i32)));
            if frame_layout.setup_area_size > 0 {
                let old_fp = Writable::from_reg(spilltmp_reg());
                insts.push(Inst::Load {
                    rt: old_fp,
                    mem: AMode::SPOffset {
                        offset: i64::from(incoming_args_diff),
                    },
                    kind: LoadKind::Word,
                });
                insts.push(Inst::Store {
                    rt: old_fp.to_reg(),
                    mem: AMode::SPOffset { offset: 0 },
                    kind: StoreKind::Word,
                });
                insts.push(Inst::Store {
                    rt: link_reg(),
                    mem: AMode::SPOffset { offset: 4 },
                    kind: StoreKind::Word,
                });
                insts.push(Inst::MovReg {
                    rd: writable_fp_reg(isa_flags.thumb_mode()),
                    rm: stack_reg(),
                });
                if flags.unwind_info() {
                    insts.push(Inst::Unwind {
                        inst: UnwindInst::FrameRecordMoved {
                            size: incoming_args_diff,
                        },
                    });
                }
            }
        }

        // Callee-saved registers are saved at the top of the frame (below the
        // `{fp, lr}` record): the general registers with `push` (those that
        // aren't saved together with fp and lr), then
        // the VFP registers with `vpush`; the rest of the frame (alignment
        // padding, fixed stack slots, outgoing arguments) follows.
        let gprs = clobbered_gprs(frame_layout)
            & !gprs_saved_with_setup(isa_flags.thumb_mode(), frame_layout);
        if gprs != 0 {
            insts.push(Inst::Push { reg_list: gprs });
        }
        for (first, count) in clobbered_dreg_runs(frame_layout) {
            insts.push(Inst::FpuPush { first, count });
        }
        if flags.unwind_info() {
            for (reg, clobber_offset) in save_locations(isa_flags.thumb_mode(), frame_layout) {
                insts.push(Inst::Unwind {
                    inst: UnwindInst::SaveReg {
                        clobber_offset,
                        reg: Reg::from(reg).to_real_reg().unwrap(),
                    },
                });
            }
        }
        insts.extend(Self::gen_sp_reg_adjust(
            -(frame_below_pushes(frame_layout) as i32),
        ));
        insts
    }

    fn gen_clobber_restore(
        _call_conv: isa::CallConv,
        _flags: &settings::Flags,
        isa_flags: &Self::F,
        frame_layout: &FrameLayout,
    ) -> SmallVec<[Inst; 16]> {
        let mut insts = smallvec![];
        // Mirror `gen_clobber_save`.
        insts.extend(Self::gen_sp_reg_adjust(
            frame_below_pushes(frame_layout) as i32
        ));
        for (first, count) in clobbered_dreg_runs(frame_layout).into_iter().rev() {
            insts.push(Inst::FpuPop { first, count });
        }
        let gprs = clobbered_gprs(frame_layout)
            & !gprs_saved_with_setup(isa_flags.thumb_mode(), frame_layout);
        if gprs != 0 {
            insts.push(Inst::Pop { reg_list: gprs });
        }
        insts
    }

    fn gen_memcpy<F: FnMut(Type) -> Writable<Reg>>(
        _call_conv: isa::CallConv,
        _dst: Reg,
        _src: Reg,
        _size: usize,
        _alloc_tmp: F,
    ) -> SmallVec<[Self::I; 8]> {
        unimplemented!("arm32: memcpy not yet implemented")
    }

    fn get_number_of_spillslots_for_value(
        rc: RegClass,
        _target_vector_bytes: u32,
        _isa_flags: &Arm32Flags,
    ) -> u32 {
        match rc {
            RegClass::Int => 1,
            // A D register is 8 bytes = two 4-byte spill slots.
            RegClass::Float => 2,
            RegClass::Vector => unimplemented!("arm32 has no vector registers"),
        }
    }

    fn get_machine_env<'a>(
        _flags: &'a settings::Flags,
        isa_flags: &'a Self::F,
        _call_conv: isa::CallConv,
    ) -> &'a MachineEnv {
        static A32_MACHINE_ENV: MachineEnv = create_reg_environment(false);
        static THUMB_MACHINE_ENV: MachineEnv = create_reg_environment(true);
        if isa_flags.thumb_mode() {
            &THUMB_MACHINE_ENV
        } else {
            &A32_MACHINE_ENV
        }
    }

    fn get_regs_clobbered_by_call(
        _call_conv_of_callee: isa::CallConv,
        is_exception: bool,
    ) -> PRegSet {
        if is_exception {
            // Wasmtime's unwinder restores only sp, fp and pc when it resumes
            // at an exception handler, so no register survives a `try_call`.
            ALL_CLOBBERS
        } else {
            DEFAULT_CLOBBERS
        }
    }

    fn compute_frame_layout(
        call_conv: isa::CallConv,
        flags: &settings::Flags,
        isa_flags: &Self::F,
        _sig: &Signature,
        regs: &[Writable<RealReg>],
        function_calls: FunctionCalls,
        incoming_args_size: u32,
        tail_args_size: u32,
        stackslots_size: u32,
        fixed_frame_storage_size: u32,
        outgoing_args_size: u32,
    ) -> FrameLayout {
        // `lr` is saved together with `fp`.
        let fp = fp_reg(isa_flags.thumb_mode()).to_real_reg().unwrap();
        let lr = link_reg().to_real_reg().unwrap();
        let is_callee_saved = |reg: &Writable<RealReg>| match call_conv {
            _ if reg.to_reg() == fp || reg.to_reg() == lr => false,
            isa::CallConv::PreserveAll => true,
            _ => DEFAULT_CALLEE_SAVES.contains(reg.to_reg().into()),
        };
        let mut regs: Vec<Writable<RealReg>> =
            regs.iter().cloned().filter(is_callee_saved).collect();
        regs.sort_unstable();

        let clobber_size = compute_clobber_size(&regs);

        let setup_area_size = if flags.preserve_frame_pointers()
            || function_calls != FunctionCalls::None
            || incoming_args_size > 0
            || tail_args_size > incoming_args_size
            || clobber_size > 0
            || fixed_frame_storage_size > 0
        {
            8 // FP, LR
        } else {
            0
        };

        FrameLayout {
            word_bytes: 4,
            incoming_args_size,
            tail_args_size,
            setup_area_size,
            clobber_size,
            fixed_frame_storage_size,
            stackslots_size,
            outgoing_args_size,
            clobbered_callee_saves: regs,
            function_calls,
        }
    }

    fn retval_temp_reg(_call_conv_of_callee: isa::CallConv) -> Writable<Reg> {
        // The call has overwritten lr, which never holds a return value. r12
        // (ip) would not do: storing the temporary to a distant spill slot
        // computes the slot's address in r12.
        writable_link_reg()
    }

    fn exception_payload_regs(call_conv: isa::CallConv) -> &'static [Reg] {
        const PAYLOAD_REGS: &[Reg] = &[xreg(0), xreg(1)];
        match call_conv {
            isa::CallConv::SystemV | isa::CallConv::Tail | isa::CallConv::PreserveAll => {
                PAYLOAD_REGS
            }
            _ => &[],
        }
    }
}

/// The access size for a floating-point value of type `ty` in memory. Arguments
/// and return values narrower than 64 bits have slots of only 4 bytes.
fn stack_fpu_size(ty: Type) -> FpuSize {
    if ty.bytes() <= 4 {
        FpuSize::F32
    } else {
        FpuSize::F64
    }
}

/// Register-list mask for `{fp, lr}`, as used by push/pop.
fn fp_lr_reg_list(thumb: bool) -> u32 {
    (1 << fp_enc(thumb)) | (1 << 14)
}

/// The callee-saved general registers this function saves, as a register
/// list (bit `n` for `rn`).
fn clobbered_gprs(frame_layout: &FrameLayout) -> u32 {
    let mut list = 0;
    for reg in &frame_layout.clobbered_callee_saves {
        if reg.to_reg().class() == RegClass::Int {
            list |= 1 << reg.to_reg().hw_enc();
        }
    }
    debug_assert_eq!(list & ((1 << 13) | (1 << 14) | (1 << 15)), 0);
    list
}

/// The callee-saved VFP registers this function saves, as maximal runs of
/// consecutive D registers `(first, count)`, each a single `vpush`.
fn clobbered_dreg_runs(frame_layout: &FrameLayout) -> SmallVec<[(u8, u8); 4]> {
    let mut mask = 0u32;
    for reg in &frame_layout.clobbered_callee_saves {
        if reg.to_reg().class() == RegClass::Float {
            mask |= 1 << (reg.to_reg().hw_enc() & 0xf);
        }
    }
    let mut runs = SmallVec::new();
    let mut d = 0u8;
    while d < 16 {
        if mask & (1 << d) == 0 {
            d += 1;
            continue;
        }
        let first = d;
        while d < 16 && mask & (1 << d) != 0 {
            d += 1;
        }
        runs.push((first, d - first));
    }
    runs
}

/// Where the prologue saves each callee-saved register, relative to the lowest
/// address of the clobber area that ends at `fp`.
fn save_locations(thumb: bool, frame_layout: &FrameLayout) -> SmallVec<[(PReg, u32); 16]> {
    let with_setup = gprs_saved_with_setup(thumb, frame_layout);
    let separately = clobbered_gprs(frame_layout) & !with_setup;
    let mut locations = smallvec![];
    let mut offset = frame_layout.clobber_size;
    // Each push stores the registers in ascending order below the previous one.
    for list in [with_setup, separately] {
        offset -= 4 * list.count_ones();
        let regs = (0..16).filter(|n| list & (1 << n) != 0).map(preg);
        locations.extend(regs.zip((offset..).step_by(4)));
    }
    for (first, count) in clobbered_dreg_runs(frame_layout) {
        offset -= 8 * u32::from(count);
        let regs = (first..first + count).map(pdreg);
        locations.extend(regs.zip((offset..).step_by(8)));
    }
    locations
}

/// The callee-saved general registers that are pushed by the same `push` as `fp`
/// and `lr` (with `fp` pointing at the saved `fp` in the middle of it), rather
/// than by a `push` of their own below the `{fp, lr}` record.
///
/// `push` stores the registers in the order of their numbers, and `fp` and `lr`
/// have to be next to each other. So these are the registers below `fp`: all of
/// them in A32, but not r8-r11 in Thumb code.
///
/// There are none when a `return_call` here needs more incoming argument space
/// than we were called with: then the record is moved down right after being
/// pushed, which has to be the only thing above it.
fn gprs_saved_with_setup(thumb: bool, frame_layout: &FrameLayout) -> u32 {
    if frame_layout.setup_area_size > 0
        && frame_layout.tail_args_size == frame_layout.incoming_args_size
    {
        clobbered_gprs(frame_layout) & ((1 << fp_enc(thumb)) - 1)
    } else {
        0
    }
}

/// The register list of the `pop` that tears down the frame record, for a
/// `return_call` (which jumps to the callee with the return address in `lr`
/// rather than returning): the callee-saved general registers that are part of
/// it, `fp` and `lr`.
pub(crate) fn frame_record_pop_list(thumb: bool, frame_layout: &FrameLayout) -> u32 {
    gprs_saved_with_setup(thumb, frame_layout) | fp_lr_reg_list(thumb)
}

/// Whether the epilogue returns by popping the return address into `pc`
/// instead of into `lr` followed by `bx lr`. Not possible when the stack
/// pointer still has to be adjusted afterwards (the `tail` convention pops
/// the arguments).
fn pops_pc(call_conv: isa::CallConv, frame_layout: &FrameLayout) -> bool {
    frame_layout.setup_area_size > 0
        && !(call_conv == isa::CallConv::Tail && frame_layout.tail_args_size > 0)
}

/// The size of the part of the frame that the prologue allocates with a
/// separate stack pointer adjustment after pushing the callee-saved
/// registers: alignment padding, the fixed stack slots and the outgoing
/// arguments.
fn frame_below_pushes(frame_layout: &FrameLayout) -> u32 {
    let pushed = 4 * clobbered_gprs(frame_layout).count_ones()
        + clobbered_dreg_runs(frame_layout)
            .iter()
            .map(|&(_, count)| 8 * u32::from(count))
            .sum::<u32>();
    frame_layout.clobber_size - pushed
        + frame_layout.fixed_frame_storage_size
        + frame_layout.outgoing_args_size
}

/// Convert a `StackAMode` (a nominal stack reference) into an `AMode` that is
/// resolved against the frame layout at emit time.
fn amode_from_stack(mem: StackAMode) -> AMode {
    match mem {
        StackAMode::IncomingArg(off, stack_args_size) => AMode::IncomingArg {
            offset: i64::from(stack_args_size) - off,
        },
        StackAMode::Slot(off) => AMode::SlotOffset { offset: off },
        StackAMode::OutgoingArg(off) => AMode::SPOffset { offset: off },
    }
}

/// Callee-saved registers under AAPCS: GPRs r4-r11 and VFP D8-D15.
const DEFAULT_CALLEE_SAVES: PRegSet = PRegSet::empty()
    .with(preg(4))
    .with(preg(5))
    .with(preg(6))
    .with(preg(7))
    .with(preg(8))
    .with(preg(9))
    .with(preg(10))
    .with(preg(11))
    .with(pdreg(8))
    .with(pdreg(9))
    .with(pdreg(10))
    .with(pdreg(11))
    .with(pdreg(12))
    .with(pdreg(13))
    .with(pdreg(14))
    .with(pdreg(15));

/// Caller-saved (clobbered) registers: GPRs r0-r3, r12 and VFP D0-D7.
const DEFAULT_CLOBBERS: PRegSet = PRegSet::empty()
    .with(preg(0))
    .with(preg(1))
    .with(preg(2))
    .with(preg(3))
    .with(preg(12))
    .with(preg(14))
    .with(pdreg(0))
    .with(pdreg(1))
    .with(pdreg(2))
    .with(pdreg(3))
    .with(pdreg(4))
    .with(pdreg(5))
    .with(pdreg(6))
    .with(pdreg(7));

/// All registers a `try_call` may clobber: everything but `sp` and `pc` (the
/// unwinder restores `sp`, `fp` and `pc` only). This includes both r7 and r11;
/// the one that is the frame pointer isn't allocatable, and
/// `compute_frame_layout` ignores it.
const ALL_CLOBBERS: PRegSet = PRegSet::empty()
    .with(preg(0))
    .with(preg(1))
    .with(preg(2))
    .with(preg(3))
    .with(preg(4))
    .with(preg(5))
    .with(preg(6))
    .with(preg(7))
    .with(preg(8))
    .with(preg(9))
    .with(preg(10))
    .with(preg(11))
    .with(preg(12))
    .with(preg(14))
    .with(pdreg(0))
    .with(pdreg(1))
    .with(pdreg(2))
    .with(pdreg(3))
    .with(pdreg(4))
    .with(pdreg(5))
    .with(pdreg(6))
    .with(pdreg(7))
    .with(pdreg(8))
    .with(pdreg(9))
    .with(pdreg(10))
    .with(pdreg(11))
    .with(pdreg(12))
    .with(pdreg(13))
    .with(pdreg(14))
    .with(pdreg(15));

fn compute_clobber_size(clobbers: &[Writable<RealReg>]) -> u32 {
    let mut size = 0;
    for reg in clobbers {
        match reg.to_reg().class() {
            RegClass::Int => size += 4,
            RegClass::Float => size += 8,
            RegClass::Vector => unreachable!("arm32 has no vector registers"),
        }
    }
    align_to(size, 8)
}
