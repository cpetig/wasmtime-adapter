//! arm32 (A32 and Thumb-2) ISA: binary code emission.

use crate::binemit::Reloc;
use crate::ir::{AtomicRmwOp, ExternalName, LibCall};
use crate::isa::CallConv;
use crate::isa::arm32::inst::*;
use crate::settings;
use alloc::boxed::Box;
use alloc::rc::Rc;
use asm::dp::DpOp;
use asm::{DReg, FReg, Gpr, SReg};
use cranelift_assembler_arm32 as asm;
use cranelift_control::ControlPlane;
use smallvec::SmallVec;

/// Information carried along during emission, derived from the shared and ISA
/// flags.
pub struct EmitInfo {
    shared_flags: settings::Flags,
    isa_flags: super::super::settings::Flags,
    /// The instruction set to emit: A32 or Thumb-2 (T32).
    mode: asm::Mode,
}

impl EmitInfo {
    pub(crate) fn new(
        shared_flags: settings::Flags,
        isa_flags: super::super::settings::Flags,
        mode: asm::Mode,
    ) -> Self {
        Self {
            shared_flags,
            isa_flags,
            // Thumb code uses the 16-bit encodings wherever they behave the
            // same as the 32-bit ones.
            mode: if mode.is_t32() {
                asm::Mode::T32Narrow
            } else {
                mode
            },
        }
    }
}

impl EmitInfo {
    /// Whether double-precision data-processing instructions may be emitted.
    fn has_fp64(&self) -> bool {
        self.isa_flags.has_fp64()
    }
}

/// State carried between emissions of a sequence of instructions.
#[derive(Default, Clone, Debug)]
pub struct EmitState {
    /// Tracks user stack maps for safepoint instructions.
    stack_maps: StackMapEmitter<Inst>,
    /// Only used during fuzz-testing.
    ctrl_plane: ControlPlane,
    frame_layout: FrameLayout,
    post_call_debug_tag_offset: Option<CodeOffset>,
    /// The AAPCS-VFP layout of this function's own float arguments and return
    /// values.
    vfp: VfpSig,
    /// Whether the condition flags may hold a value that a later instruction
    /// of the current block still reads (see [`Inst::sets_live_flags`]).
    ///
    /// Thumb code uses the 16-bit data-processing encodings (`movs`, `adds`,
    /// ...) for instructions that do not ask for flags, because those
    /// encodings clobber NZCV. That is only correct while no flag value is
    /// live. The register allocator and the lowering never keep a flag value
    /// across a block boundary (a flag consumer is in the block of its
    /// producer), but the lowering may emit arbitrary instructions between a
    /// producer and its consumers (operands of a `select`, ...), and
    /// regalloc may insert moves and spills there. So every flag producer
    /// sets this, and it is only cleared when the next block starts:
    /// instructions that clobber flags are used in a block only before its
    /// first flag producer. Consumers do not clear it, since a producer can
    /// have several of them (the two halves of an `i64` select).
    flags_live: bool,
    /// The sizes of the function's Thumb branches.
    branches: BranchSizes,
}

impl MachInstEmitState<Inst> for EmitState {
    fn new(
        abi: &Callee<crate::isa::arm32::abi::Arm32MachineDeps>,
        ctrl_plane: ControlPlane,
    ) -> Self {
        EmitState {
            stack_maps: StackMapEmitter::default(),
            ctrl_plane,
            frame_layout: abi.frame_layout().clone(),
            post_call_debug_tag_offset: None,
            vfp: VfpSig::new(abi.signature()),
            flags_live: false,
            branches: BranchSizes::default(),
        }
    }

    fn on_new_block(&mut self) {
        // Flag values never live across a block boundary.
        self.flags_live = false;
    }

    fn emit_again(&mut self, code: &MachBuffer<Inst>) -> bool {
        if self.branches.short.is_some() {
            return false;
        }
        let Some(short) = self.branches.shorten(code) else {
            return false;
        };
        // Apart from the branch sizes, the state has to be as it was initially.
        *self = EmitState {
            stack_maps: StackMapEmitter::default(),
            ctrl_plane: ControlPlane::default(),
            frame_layout: core::mem::take(&mut self.frame_layout),
            post_call_debug_tag_offset: None,
            vfp: self.vfp,
            flags_live: false,
            branches: BranchSizes {
                count: 0,
                short: Some(short),
                aligned: Vec::new(),
            },
        };
        true
    }

    fn stack_map_emitter(&mut self) -> &mut StackMapEmitter<Inst> {
        &mut self.stack_maps
    }

    fn ctrl_plane_mut(&mut self) -> &mut ControlPlane {
        &mut self.ctrl_plane
    }

    fn take_ctrl_plane(self) -> ControlPlane {
        self.ctrl_plane
    }

    fn frame_layout(&self) -> &FrameLayout {
        &self.frame_layout
    }

    fn post_call_debug_tag_offset_mut(&mut self) -> &mut Option<CodeOffset> {
        &mut self.post_call_debug_tag_offset
    }
}

/// The kinds of Thumb branches that have a shorter form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchKind {
    /// `b.w`, or `b` in reach of +/-2 KiB.
    Always,
    /// `b<cond>.w`, or `b<cond>` in reach of -256 to +254 bytes.
    Conditional,
    /// The `b.w` stub of a jump table entry, or no stub if the entry reaches
    /// the target itself.
    Table,
}

impl BranchKind {
    fn of(cond: Option<Cond>) -> BranchKind {
        match cond {
            None => BranchKind::Always,
            Some(_) => BranchKind::Conditional,
        }
    }

    /// How many bytes shorter the short form is.
    fn savings(self) -> u32 {
        match self {
            BranchKind::Always | BranchKind::Conditional => 2,
            BranchKind::Table => 4,
        }
    }
}

/// The largest jump table that uses `tbh`: its 16-bit entries must reach the end
/// of the table, plus a `b.w` for each entry.
const MAX_TBH_ENTRIES: u32 = u16::MAX as u32 / 3;

/// Identifies a Thumb branch of a function: its number in the order of
/// emission, which is the same each time that the function is emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BranchId(u32);

impl BranchId {
    /// A branch that always has the 32-bit encoding.
    pub(crate) const FIXED: BranchId = BranchId(u32::MAX);
}

/// Chooses between the 16-bit and the 32-bit encodings of Thumb branches.
///
/// The distance of a forward branch isn't known when it is emitted. So a
/// function is emitted with 32-bit branches first, and if some of them turn
/// out to be in reach of the 16-bit encoding, it is emitted again with those
/// shortened (see [`MachInstEmitState::emit_again`]).
#[derive(Clone, Debug, Default)]
struct BranchSizes {
    /// The number of branches emitted so far.
    count: u32,
    /// Whether a branch is short, indexed by [`BranchId`]. `None` during the
    /// first emission. Shared, as the emission state is cloned a lot when
    /// printing the instructions.
    short: Option<Rc<[bool]>>,
    /// The offsets of code that is aligned to 4 bytes, by a 16-bit `nop` in
    /// front of it if necessary.
    aligned: Vec<CodeOffset>,
}

impl BranchSizes {
    /// Functions larger than this are not emitted again. In smaller ones, jump
    /// table entries reach every target that comes after them. The limit is
    /// also well below the range of the 32-bit conditional branch, so there
    /// are no islands, which would add a different number of branches each
    /// time.
    const MAX_CODE_SIZE: CodeOffset = 1 << 17;

    /// The label use of the next branch, and whether it is short. (For a short
    /// [`BranchKind::Table`], the caller makes the label use of the entry.)
    fn next(&mut self, mode: asm::Mode, kind: BranchKind) -> (LabelUse, bool) {
        if let asm::Isa::A32 = mode.isa() {
            return (LabelUse::Branch26, false);
        }
        let id = BranchId(self.count);
        self.count += 1;
        let short = self.short.as_ref().is_some_and(|s| s[id.0 as usize]);
        let kind = match (kind, short) {
            (BranchKind::Conditional, false) => LabelUse::T32BranchCond20(id),
            (BranchKind::Conditional, true) => LabelUse::T32BranchCond8,
            (_, false) => LabelUse::T32Branch24(id, kind),
            (_, true) => LabelUse::T32Branch11,
        };
        (kind, short)
    }

    /// Given the state and code of the first emission, find the branches that
    /// can be short. Returns `None` if there are none.
    fn shorten(&self, code: &MachBuffer<Inst>) -> Option<Rc<[bool]>> {
        if self.count == 0 || code.cur_offset() > Self::MAX_CODE_SIZE {
            return None;
        }

        struct Branch {
            id: BranchId,
            kind: BranchKind,
            start: CodeOffset,
            target: CodeOffset,
            short: bool,
        }
        let mut branches: Vec<Branch> = code
            .pending_label_uses()
            .filter_map(|(start, target, kind)| {
                let (id, kind) = match kind {
                    LabelUse::T32Branch24(BranchId::FIXED, _) => return None,
                    LabelUse::T32Branch24(id, kind) => (id, kind),
                    LabelUse::T32BranchCond20(id) => (id, BranchKind::Conditional),
                    _ => return None,
                };
                Some(Branch {
                    id,
                    kind,
                    start,
                    target: target?,
                    short: false,
                })
            })
            .collect();
        debug_assert!(branches.is_sorted_by_key(|b| b.start));

        // Each branch that becomes short brings the code around it closer
        // together, so repeat until nothing changes.
        let mut any = false;
        loop {
            // The number of bytes saved before each branch.
            let mut saved = 0;
            let mut before = Vec::with_capacity(branches.len() + 1);
            before.push(saved);
            for b in &branches {
                saved += if b.short { b.kind.savings() } else { 0 };
                before.push(saved);
            }
            let new_offset = |offset: CodeOffset| {
                let i = branches.partition_point(|b| b.start < offset);
                i64::from(offset) - i64::from(before[i])
            };
            let reaches = |b: &Branch| {
                let distance = new_offset(b.target) - (new_offset(b.start) + 4);
                // Aligned code may need a `nop` in front of it that it didn't
                // need before.
                let aligned_before =
                    |offset| self.aligned.partition_point(|&aligned| aligned < offset) as i64;
                let slack = 2 * (aligned_before(b.target) - aligned_before(b.start));
                i32::try_from(distance + slack).is_ok_and(|d| {
                    match b.kind {
                        BranchKind::Always => asm::branch::BShort::reaches(d),
                        BranchKind::Conditional => asm::branch::BCondShort::reaches(d),
                        // See `MAX_CODE_SIZE`.
                        BranchKind::Table => d >= 0,
                    }
                })
            };
            let more: Vec<usize> = (0..branches.len())
                .filter(|&i| !branches[i].short && reaches(&branches[i]))
                .collect();
            if more.is_empty() {
                break;
            }
            any = true;
            for i in more {
                branches[i].short = true;
            }
        }

        any.then(|| {
            let mut short = vec![false; self.count as usize];
            for b in branches {
                short[b.id.0 as usize] = b.short;
            }
            short.into()
        })
    }
}

/// A `CodeSink` writing into the machine-code buffer.
struct BufSink<'a, 'b>(&'a mut MachBuffers<'b, Inst>);

impl asm::CodeSink for BufSink<'_, '_> {
    fn put4(&mut self, word: u32) {
        for b in word.to_le_bytes() {
            self.0.put1(b);
        }
    }
    fn put2(&mut self, half: u16) {
        for b in half.to_le_bytes() {
            self.0.put1(b);
        }
    }
}

/// Encode one instruction into the buffer, in the given instruction set.
pub(super) fn put(sink: &mut MachBuffers<Inst>, mode: asm::Mode, inst: impl asm::Encode) {
    inst.encode(mode, &mut BufSink(sink));
}

/// A `CodeSink` collecting the bytes of an instruction.
#[derive(Default)]
struct BytesSink(SmallVec<[u8; 4]>);

impl asm::CodeSink for BytesSink {
    fn put4(&mut self, word: u32) {
        self.0.extend_from_slice(&word.to_le_bytes());
    }
    fn put2(&mut self, half: u16) {
        self.0.extend_from_slice(&half.to_le_bytes());
    }
}

/// The machine code bytes of an instruction in the given instruction set.
fn bytes_of(mode: asm::Mode, inst: impl asm::Encode) -> SmallVec<[u8; 4]> {
    let mut sink = BytesSink::default();
    inst.encode(mode, &mut sink);
    sink.0
}

/// Emit the `it` instruction that Thumb-2 needs in front of an instruction
/// that is executed conditionally. A32 has a condition field in every
/// instruction, so nothing is needed there.
fn put_it(sink: &mut MachBuffers<Inst>, mode: asm::Mode, cond: asm::Cond) {
    if mode.is_t32() {
        put(sink, mode, asm::branch::It::new(cond));
    }
}

/// Emit an instruction conditionally. `inst` is given the condition to put in
/// the instruction itself: `cond` in A32, and `Al` in T32, where the
/// condition comes from the `it` instruction emitted here.
fn put_cond<I: asm::Encode>(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    cond: asm::Cond,
    inst: impl FnOnce(asm::Cond) -> I,
) {
    put_it(sink, mode, cond);
    let inline_cond = match mode.isa() {
        asm::Isa::A32 => cond,
        asm::Isa::T32 => asm::Cond::Al,
    };
    put(sink, mode, inst(inline_cond));
}

/// Emit a branch to `target`, conditional if `cond` is given.
fn put_branch(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    cond: Option<Cond>,
    target: MachLabel,
) {
    let (kind, short) = state.branches.next(mode, BranchKind::of(cond));
    let cur = sink.cur_offset();
    sink.use_label_at_offset(cur, target, kind);
    sink.put_data(&branch_bytes(mode, short, cond));
}

/// Like [`put_branch`], for a branch at the end of a block, which the buffer
/// may then remove, invert or redirect.
fn put_block_branch(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    cond: Option<Cond>,
    target: MachLabel,
) {
    let (kind, short) = state.branches.next(mode, BranchKind::of(cond));
    let bytes = branch_bytes(mode, short, cond);
    let start = sink.cur_offset();
    let end = start + bytes.len() as u32;
    sink.use_label_at_offset(start, target, kind);
    match cond {
        Some(cond) => {
            let inverted = branch_bytes(mode, short, Some(cond.invert()));
            sink.add_cond_branch(start, end, target, &inverted);
        }
        None => sink.add_uncond_branch(start, end, target),
    }
    sink.put_data(&bytes);
}

/// The machine code of a branch whose offset is filled in later.
fn branch_bytes(mode: asm::Mode, short: bool, cond: Option<Cond>) -> SmallVec<[u8; 4]> {
    let offset = 0;
    match (cond.map(Cond::to_asm), short) {
        (None, false) => bytes_of(mode, asm::branch::B { offset }),
        (None, true) => bytes_of(mode, asm::branch::BShort { offset }),
        (Some(cond), false) => bytes_of(mode, asm::branch::BCond { cond, offset }),
        (Some(cond), true) => bytes_of(mode, asm::branch::BCondShort { cond, offset }),
    }
}

/// Emit a raw 32-bit data word (a literal or placeholder).
fn put_u32(sink: &mut MachBuffers<Inst>, word: u32) {
    asm::CodeSink::put4(&mut BufSink(sink), word);
}

/// Emit the inline 32-bit unsigned divide/remainder (see `Inst::UDivRem32`).
///
/// `q` holds the dividend on entry and the quotient on exit; `r` receives the
/// remainder. The divisor `d` is non-zero. This is the classic restoring
/// shift-subtract loop over the 64-bit value `r:q`, using the carry flag to
/// carry the previous iteration's quotient bit into the next shift:
///
/// ```text
///   cmp d, #0; blt big                ; d >= 2^31: the quotient is 0 or 1
///   mov r, #0; mov cnt, #32
/// lp:
///   adcs q, q, q; adc r, r, r         ; shift in the last quotient bit,
///                                     ; shift out the dividend's top bit
///   subs tmp, r, d; movcs r, tmp      ; carry set iff r >= d
///   sub cnt, cnt, #1; teq cnt, #0; bne lp   ; (teq #0 preserves carry)
///   adc q, q, q                       ; shift in the final bit
///   b done
/// big:
///   subs tmp, q, d; mov r, q; movcs r, tmp
///   mov q, #0; adc q, q, #0
/// done:
/// ```
///
/// Because `r < d < 2^31` before every shift, `r` never overflows 32 bits.
/// The bit shifted into `q` by the first `adcs` (the carry left by `cmp`) is
/// shifted out again by the 33rd shift.
fn emit_udivrem32(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    q: Gpr,
    r: Gpr,
    d: Gpr,
    cnt: Gpr,
    tmp: Gpr,
) {
    let done = sink.get_label();
    let big = sink.get_label();
    let lp = sink.get_label();

    let dp = |sink: &mut MachBuffers<Inst>, op: DpOp, s: bool, rd: Gpr, rn: Gpr, rm: Gpr| {
        put(
            sink,
            mode,
            asm::dp::DpReg {
                op,
                s,
                rd,
                rn,
                rm,
                shift: asm::dp::Shift::NONE,
            },
        );
    };
    let dp_imm = |sink: &mut MachBuffers<Inst>, op: DpOp, s: bool, rd: Gpr, rn: Gpr, imm: u32| {
        put(sink, mode, asm::dp::DpImm { op, s, rd, rn, imm });
    };
    let movcs = |sink: &mut MachBuffers<Inst>, rd: Gpr, rm: Gpr| {
        put_cond(sink, mode, asm::Cond::Hs, |cond| asm::dp::MovRegCond {
            cond,
            rd,
            rm,
        });
    };

    dp_imm(sink, DpOp::Cmp, true, Gpr(0), d, 0);
    put_branch(sink, mode, state, Some(Cond::Lt), big);
    dp_imm(sink, DpOp::Mov, false, r, Gpr(0), 0);
    dp_imm(sink, DpOp::Mov, false, cnt, Gpr(0), 32);
    sink.bind_label(lp, state.ctrl_plane_mut());
    dp(sink, DpOp::Adc, true, q, q, q);
    dp(sink, DpOp::Adc, false, r, r, r);
    dp(sink, DpOp::Sub, true, tmp, r, d);
    movcs(sink, r, tmp);
    dp_imm(sink, DpOp::Sub, false, cnt, cnt, 1);
    dp_imm(sink, DpOp::Teq, true, Gpr(0), cnt, 0);
    put_branch(sink, mode, state, Some(Cond::Ne), lp);
    dp(sink, DpOp::Adc, false, q, q, q);
    put_branch(sink, mode, state, None, done);

    // `d >= 2^31`: the quotient is `n >= d`, and the remainder `n - d` or `n`.
    sink.bind_label(big, state.ctrl_plane_mut());
    dp(sink, DpOp::Sub, true, tmp, q, d);
    dp(sink, DpOp::Mov, false, r, Gpr(0), q);
    movcs(sink, r, tmp);
    dp_imm(sink, DpOp::Mov, false, q, Gpr(0), 0);
    dp_imm(sink, DpOp::Adc, false, q, q, 0);
    sink.bind_label(done, state.ctrl_plane_mut());
}

/// The core register of a real register.
pub(super) fn machreg_to_gpr(reg: Reg) -> Gpr {
    Gpr(reg.to_real_reg().unwrap().hw_enc() & 0xf)
}

/// The hardware number (0-15) of a VFP register's D register. An f32 lives in
/// the low S-half of its D register.
fn vfp_num(reg: Reg) -> u8 {
    reg.to_real_reg().unwrap().hw_enc() & 0xf
}

fn machreg_to_sreg(reg: Reg) -> SReg {
    SReg(2 * vfp_num(reg))
}

pub(super) fn machreg_to_dreg(reg: Reg) -> DReg {
    DReg(vfp_num(reg))
}

/// A VFP register viewed with the given precision.
fn machreg_to_freg(reg: Reg, size: FpuSize) -> FReg {
    match size {
        FpuSize::F32 => FReg::S(machreg_to_sreg(reg)),
        FpuSize::F64 => FReg::D(machreg_to_dreg(reg)),
    }
}

/// `vmov dd, dm` (or `vmov sd, sm`). Moving a D register is a double-precision
/// data-processing instruction, which a single-precision-only FPU (no
/// `has_fp64`) doesn't have: there the two S halves are moved instead.
fn put_vfp_mov(sink: &mut MachBuffers<Inst>, mode: asm::Mode, fp64: bool, d: FReg, m: FReg) {
    match (d, m) {
        (FReg::D(d), FReg::D(m)) if !fp64 => {
            for half in 0..2 {
                put(
                    sink,
                    mode,
                    asm::vfp::Vfp2 {
                        op: asm::vfp::Vfp2Op::Vmov,
                        d: FReg::S(SReg(2 * d.0 + half)),
                        m: FReg::S(SReg(2 * m.0 + half)),
                    },
                );
            }
        }
        _ => put(
            sink,
            mode,
            asm::vfp::Vfp2 {
                op: asm::vfp::Vfp2Op::Vmov,
                d,
                m,
            },
        ),
    }
}

/// `add`/`sub sp, sp, #imm`, which may not be encodable (see
/// `asm::dp::DpImm::can_encode`).
fn sp_adjust(amount: i32) -> asm::dp::DpImm {
    let (op, mag) = if amount < 0 {
        (ALUOp::Sub, amount.unsigned_abs())
    } else {
        (ALUOp::Add, amount as u32)
    };
    asm::dp::DpImm {
        op: op.to_asm(),
        s: false,
        rd: Gpr::SP,
        rn: Gpr::SP,
        imm: mag,
    }
}

/// Common post-call sequence: record the safepoint/call site, pop callee stack
/// args, load any stack-carried return values, and for a `try_call` jump to
/// the normal-return continuation.
fn emit_call_epilogue<T>(
    sink: &mut MachBuffers<Inst>,
    emit_info: &EmitInfo,
    state: &mut EmitState,
    info: &crate::machinst::CallInfo<T>,
    vfp_rets: VfpArgs,
) {
    use crate::isa::arm32::abi::Arm32MachineDeps;
    use crate::machinst::ABIMachineSpec;

    if let Some(s) = state.stack_maps.take(sink) {
        let offset = sink.cur_offset();
        state.stack_maps.push(sink, &state.frame_layout, offset, s);
    }
    if let Some(try_call) = info.try_call_info.as_ref() {
        sink.add_try_call_site(
            Some(state.frame_layout.sp_to_fp()),
            try_call.exception_handlers(&state.frame_layout),
        );
    } else {
        sink.add_call_site();
    }
    state.post_call_debug_tag_offset = Some(sink.cur_offset());

    let callee_pop_size = i32::try_from(info.callee_pop_size).unwrap();
    if callee_pop_size > 0 {
        for inst in Arm32MachineDeps::gen_sp_reg_adjust(-callee_pop_size) {
            inst.emit(sink, emit_info, state);
        }
    }

    emit_vfp_unpack(sink, emit_info, vfp_rets);

    info.emit_retval_loads::<Arm32MachineDeps, _, _>(
        state.frame_layout().stackslots_size,
        |inst| inst.emit(sink, emit_info, state),
        |_needed_space| None,
    );

    // A `try_call` is a block terminator: continue at its normal-return block.
    if let Some(try_call) = info.try_call_info.as_ref() {
        Inst::Jump {
            dest: try_call.continuation,
        }
        .emit(sink, emit_info, state);
    }
}

/// `add sp, sp, #amount` using no scratch register (so that `ip` may hold a
/// live value): an amount that is not a single encodable immediate is split
/// into byte-sized pieces, each of which is.
fn emit_sp_add_without_scratch(sink: &mut MachBuffers<Inst>, mode: asm::Mode, amount: u32) {
    let add = |imm| asm::dp::DpImm {
        op: DpOp::Add,
        s: false,
        rd: Gpr::SP,
        rn: Gpr::SP,
        imm,
    };
    if add(amount).can_encode(mode) {
        put(sink, mode, add(amount));
        return;
    }
    for k in 0..4 {
        let chunk = amount & (0xff << (8 * k));
        if chunk != 0 {
            put(sink, mode, add(chunk));
        }
    }
}

/// The common sequence of `return_call` and `return_call_indirect`: restore
/// the callee-saved registers, `fp` and `lr`, and free this frame (except for
/// the caller's incoming stack arguments, resized to the callee's), leaving
/// the stack as the tail-callee expects it. Returns the register holding the
/// indirect target, if any.
fn emit_return_call_common_sequence<T>(
    sink: &mut MachBuffers<Inst>,
    emit_info: &EmitInfo,
    state: &mut EmitState,
    info: &ReturnCallInfo<T>,
    vfp: VfpArgs,
    dest: Option<Reg>,
) -> Option<Gpr> {
    use crate::isa::arm32::abi::Arm32MachineDeps;
    use crate::machinst::ABIMachineSpec;
    let mode = emit_info.mode;

    emit_vfp_pack(sink, emit_info, vfp);

    let setup_area_size = state.frame_layout().setup_area_size;
    let restores = Arm32MachineDeps::gen_clobber_restore(
        info.call_conv,
        &emit_info.shared_flags,
        &emit_info.isa_flags,
        state.frame_layout(),
    );
    // The restores may use `ip` as a scratch register, and `fp`/`lr` are
    // reloaded last, so the target waits in `lr` (or in `ip` right away when
    // there is nothing to restore).
    let mut target = None;
    if let Some(dest) = dest {
        let holder = if setup_area_size > 0 && !restores.is_empty() {
            Gpr::LR
        } else {
            ADDR_SCRATCH
        };
        put(
            sink,
            mode,
            asm::dp::DpReg {
                op: DpOp::Mov,
                s: false,
                rd: holder,
                rn: Gpr(0),
                rm: machreg_to_gpr(dest),
                shift: asm::dp::Shift::NONE,
            },
        );
        target = Some(holder);
    }

    for inst in restores {
        inst.emit(sink, emit_info, state);
    }

    if setup_area_size > 0 {
        if target == Some(Gpr::LR) {
            put(
                sink,
                mode,
                asm::dp::DpReg {
                    op: DpOp::Mov,
                    s: false,
                    rd: ADDR_SCRATCH,
                    rn: Gpr(0),
                    rm: Gpr::LR,
                    shift: asm::dp::Shift::NONE,
                },
            );
            target = Some(ADDR_SCRATCH);
        }
        // `pop {callee-saved registers pushed with fp, fp, lr}`
        Inst::Pop {
            reg_list: crate::isa::arm32::abi::frame_record_pop_list(
                mode.is_t32(),
                state.frame_layout(),
            ),
        }
        .emit(sink, emit_info, state);
    }

    // Adjust SP to account for the possible over-allocation in the prologue.
    let incoming_args_diff = state.frame_layout().tail_args_size - info.new_stack_arg_size;
    if incoming_args_diff > 0 {
        emit_sp_add_without_scratch(sink, mode, incoming_args_diff);
    }
    target
}

/// Moves a call's float arguments, or a function's float return values, from
/// their staging registers into their AAPCS-VFP registers, in increasing order (see `VfpArgs`).
fn emit_vfp_pack(sink: &mut MachBuffers<Inst>, emit_info: &EmitInfo, vfp: VfpArgs) {
    for m in vfp.moves().iter().filter(|m| !m.is_nop()) {
        let (d, m) = vfp_move_regs(m);
        put_vfp_mov(sink, emit_info.mode, emit_info.has_fp64(), d, m);
    }
}

/// Moves a function's incoming float arguments, or the float return values of a
/// call, from their AAPCS-VFP registers into their staging registers, in decreasing order (see `VfpArgs`).
fn emit_vfp_unpack(sink: &mut MachBuffers<Inst>, emit_info: &EmitInfo, vfp: VfpArgs) {
    for m in vfp.moves().iter().rev().filter(|m| !m.is_nop()) {
        let (d, m) = vfp_move_regs(m);
        put_vfp_mov(sink, emit_info.mode, emit_info.has_fp64(), m, d);
    }
}

/// The (AAPCS-VFP, staging) registers of a float argument.
fn vfp_move_regs(m: &VfpArgMove) -> (FReg, FReg) {
    if m.is_f64 {
        (FReg::D(DReg(m.target_s / 2)), FReg::D(DReg(m.staging)))
    } else {
        (FReg::S(SReg(m.target_s)), FReg::S(SReg(2 * m.staging)))
    }
}

impl MachInstEmit for Inst {
    type State = EmitState;
    type Info = EmitInfo;

    fn emit(&self, sink: &mut MachBuffers<Inst>, emit_info: &Self::Info, state: &mut EmitState) {
        let start = sink.cur_offset();
        let mut mode = emit_info.mode;
        // Instructions that don't read the flags and that are emitted as a
        // single instruction may be encoded by one that clobbers them, if
        // the flags are dead.
        if mode == asm::Mode::T32Narrow && self.may_clobber_flags() && !state.flags_live {
            mode = asm::Mode::T32NarrowFlagsDead;
        }
        if self.sets_live_flags() {
            state.flags_live = true;
        }
        match self {
            Inst::Nop0 | Inst::DummyUse { .. } => {}
            Inst::Unwind { inst } => sink.add_unwind(inst.clone()),
            Inst::Nop4 => put(sink, mode, asm::dp::Nop),
            Inst::Neon { inst } => inst.emit(sink, mode),
            Inst::Ret => {
                emit_vfp_pack(sink, emit_info, state.vfp.rets);
                put(sink, mode, asm::branch::Bx { rm: Gpr::LR })
            }

            Inst::MovImm { rd, imm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                put(
                    sink,
                    mode,
                    asm::mov::Movw {
                        rd,
                        imm16: (imm & 0xffff) as u32,
                    },
                );
                if imm >> 16 != 0 {
                    put(
                        sink,
                        mode,
                        asm::mov::Movt {
                            rd,
                            imm16: (imm >> 16) as u32,
                        },
                    );
                }
            }
            Inst::MovRotImm { rd, imm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                put(
                    sink,
                    mode,
                    asm::dp::DpImm {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd,
                        rn: Gpr(0),
                        imm: *imm,
                    },
                );
            }
            Inst::MvnRotImm { rd, imm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                put(
                    sink,
                    mode,
                    asm::dp::DpImm {
                        op: asm::dp::DpOp::Mvn,
                        s: false,
                        rd,
                        rn: Gpr(0),
                        imm: *imm,
                    },
                );
            }
            Inst::Movw { rd, imm16 } => {
                put(
                    sink,
                    mode,
                    asm::mov::Movw {
                        rd: machreg_to_gpr(rd.to_reg()),
                        imm16: *imm16,
                    },
                );
            }
            Inst::Movt { rd, imm16 } => {
                put(
                    sink,
                    mode,
                    asm::mov::Movt {
                        rd: machreg_to_gpr(rd.to_reg()),
                        imm16: *imm16,
                    },
                );
            }
            Inst::MovReg { rd, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd,
                        rn: Gpr(0),
                        rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }
            Inst::MvnReg { rd, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mvn,
                        s: false,
                        rd,
                        rn: Gpr(0),
                        rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }

            Inst::AluRRR { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: op.to_asm(),
                        s: false,
                        rd,
                        rn,
                        rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }
            Inst::AluRRImm { op, rd, rn, imm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    mode,
                    asm::dp::DpImm {
                        op: op.to_asm(),
                        s: false,
                        rd,
                        rn,
                        imm: *imm,
                    },
                );
            }
            Inst::AluRRRFlags { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: op.to_asm(),
                        s: true,
                        rd,
                        rn,
                        rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }
            Inst::ShiftImm { op, rd, rm, amount } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd,
                        rn: Gpr(0),
                        rm,
                        shift: asm::dp::Shift {
                            kind: op.to_asm(),
                            amount: *amount,
                        },
                    },
                );
            }
            Inst::ShiftReg { op, rd, rm, rs } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                let rs = machreg_to_gpr(*rs);
                put(
                    sink,
                    mode,
                    asm::dp::DpRegShiftedReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd,
                        rn: Gpr(0),
                        rm,
                        kind: op.to_asm(),
                        rs,
                    },
                );
            }
            Inst::Mul { rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(sink, mode, asm::mul::Mul { rd, rn, rm });
            }
            Inst::Mla { rd, rn, rm, ra } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                let ra = machreg_to_gpr(*ra);
                put(sink, mode, asm::mul::Mla { rd, rn, rm, ra });
            }
            Inst::Bfx {
                op,
                rd,
                rn,
                lsb,
                width,
            } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    mode,
                    asm::bits::Bfx {
                        op: op.to_asm(),
                        rd,
                        rn,
                        lsb: *lsb,
                        width: *width,
                    },
                );
            }
            Inst::Umull {
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => {
                let rd_lo = machreg_to_gpr(rd_lo.to_reg());
                let rd_hi = machreg_to_gpr(rd_hi.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::mul::Mull {
                        signed: false,
                        rd_lo,
                        rd_hi,
                        rn,
                        rm,
                    },
                );
            }
            Inst::Smull {
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => {
                let rd_lo = machreg_to_gpr(rd_lo.to_reg());
                let rd_hi = machreg_to_gpr(rd_hi.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::mul::Mull {
                        signed: true,
                        rd_lo,
                        rd_hi,
                        rn,
                        rm,
                    },
                );
            }
            Inst::Mls { rd, rn, rm, ra } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                let ra = machreg_to_gpr(*ra);
                put(sink, mode, asm::mul::Mls { rd, rn, rm, ra });
            }
            Inst::SDiv { rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::div::Div {
                        signed: true,
                        rd,
                        rn,
                        rm,
                    },
                );
            }
            Inst::UDivRem32 {
                q,
                r,
                n,
                d,
                cnt,
                tmp,
            } => {
                debug_assert_eq!(q.to_reg(), *n);
                emit_udivrem32(
                    sink,
                    mode,
                    state,
                    machreg_to_gpr(q.to_reg()),
                    machreg_to_gpr(r.to_reg()),
                    machreg_to_gpr(*d),
                    machreg_to_gpr(cnt.to_reg()),
                    machreg_to_gpr(tmp.to_reg()),
                )
            }
            Inst::UDiv { rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::div::Div {
                        signed: false,
                        rd,
                        rn,
                        rm,
                    },
                );
            }
            Inst::BitRR { op, rd, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::bits::BitUnary {
                        op: op.to_asm(),
                        rd,
                        rm,
                    },
                );
            }
            Inst::ExtRR {
                op,
                rd,
                rm,
                rotation,
            } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::ext::Extend {
                        op: op.to_asm(),
                        rd,
                        rm,
                        rotation: *rotation,
                    },
                );
            }
            Inst::CSet { cond, rd } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let mov = |cond, imm| asm::dp::MovImmCond { cond, rd, imm };
                match mode.isa() {
                    asm::Isa::A32 => {
                        put(sink, mode, mov(asm::Cond::Al, 0));
                        put(sink, mode, mov(cond.to_asm(), 1));
                    }
                    asm::Isa::T32 => {
                        // `ite`: the first move under `cond`, the second
                        // under its inverse.
                        put(sink, mode, asm::branch::It::ite(cond.to_asm()));
                        put(sink, mode, mov(asm::Cond::Al, 1));
                        put(sink, mode, mov(asm::Cond::Al, 0));
                    }
                }
            }
            Inst::CSel { cond, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                // Default to the "false" value, then conditionally overwrite.
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd,
                        rn: Gpr(0),
                        rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put_cond(sink, mode, cond.to_asm(), |cond| asm::dp::MovRegCond {
                    cond,
                    rd,
                    rm: rn,
                });
            }
            Inst::Bfi {
                rd,
                ri,
                rn,
                lsb,
                width,
            } => {
                debug_assert_eq!(rd.to_reg(), *ri);
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    mode,
                    asm::bits::Bfi {
                        rd,
                        rn,
                        lsb: *lsb,
                        width: *width,
                    },
                );
            }
            Inst::QAlu { op, rd, rm, rn } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    mode,
                    asm::sat::Qarith {
                        op: op.to_asm(),
                        rd,
                        rm,
                        rn,
                    },
                );
            }
            Inst::Sat {
                op,
                rd,
                sat_bits,
                rm,
            } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::sat::Sat {
                        op: op.to_asm(),
                        rd,
                        sat_bits: *sat_bits,
                        rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }
            Inst::ParAlu { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::parallel::ParallelAddSub {
                        op: op.to_asm(),
                        rd,
                        rn,
                        rm,
                    },
                );
            }
            Inst::ExtAdd {
                op,
                rd,
                rn,
                rm,
                rotation,
            } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::ext::ExtendAdd {
                        op: op.to_asm(),
                        rd,
                        rn,
                        rm,
                        rotation: *rotation,
                    },
                );
            }
            Inst::DspMul3 { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::dsp::Dsp3 {
                        op: op.to_asm(),
                        rd,
                        rn,
                        rm,
                    },
                );
            }
            Inst::Sel { rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(sink, mode, asm::bits::Sel { rd, rn, rm });
            }
            Inst::Pkh {
                op,
                rd,
                rn,
                rm,
                shift,
            } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::bits::Pkh {
                        op: op.to_asm(),
                        rd,
                        rn,
                        rm,
                        shift: *shift,
                    },
                );
            }
            Inst::Udf { code } => {
                sink.add_trap(*code);
                put(sink, mode, asm::dp::Udf { imm16: 0 });
            }
            Inst::Bkpt => put(sink, mode, asm::dp::Bkpt { imm: 0 }),
            Inst::SequencePoint => {}
            Inst::TrapIf { cond, code } => {
                // Branch over the trap when the condition does not hold.
                let skip = sink.get_label();
                put_branch(sink, mode, state, Some(cond.invert()), skip);
                sink.add_trap(*code);
                put(sink, mode, asm::dp::Udf { imm16: 0 });
                sink.bind_label(skip, state.ctrl_plane_mut());
            }
            Inst::LoadEx { size, rt, rn } => {
                let rt = machreg_to_gpr(rt.to_reg());
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    mode,
                    asm::sync::LoadEx {
                        size: size.to_asm(),
                        rt,
                        rn,
                    },
                );
            }
            Inst::StoreEx { size, rd, rt, rn } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rt = machreg_to_gpr(*rt);
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    mode,
                    asm::sync::StoreEx {
                        size: size.to_asm(),
                        rd,
                        rt,
                        rn,
                    },
                );
            }
            Inst::Barrier { op } => put(sink, mode, asm::sync::Barrier { op: op.to_asm() }),
            Inst::UDivRem64 {
                q_lo,
                q_hi,
                r_lo,
                r_hi,
                n_lo,
                n_hi,
                d_lo,
                d_hi,
                cnt,
                tmp,
                fast,
            } => {
                debug_assert_eq!(q_lo.to_reg(), *n_lo);
                debug_assert_eq!(q_hi.to_reg(), *n_hi);
                emit_udivrem64(
                    sink,
                    mode,
                    state,
                    *fast,
                    [machreg_to_gpr(q_lo.to_reg()), machreg_to_gpr(q_hi.to_reg())],
                    [machreg_to_gpr(r_lo.to_reg()), machreg_to_gpr(r_hi.to_reg())],
                    [machreg_to_gpr(*d_lo), machreg_to_gpr(*d_hi)],
                    machreg_to_gpr(cnt.to_reg()),
                    machreg_to_gpr(tmp.to_reg()),
                )
            }
            Inst::AtomicRmw {
                op,
                size,
                rd,
                addr,
                operand,
                tmp1,
                tmp2,
            } => emit_atomic_rmw(
                sink,
                mode,
                state,
                *op,
                *size,
                machreg_to_gpr(rd.to_reg()),
                machreg_to_gpr(*addr),
                machreg_to_gpr(*operand),
                machreg_to_gpr(tmp1.to_reg()),
                machreg_to_gpr(tmp2.to_reg()),
            ),
            Inst::AtomicCas {
                size,
                rd,
                addr,
                expected,
                new,
                tmp,
            } => emit_atomic_cas(
                sink,
                mode,
                state,
                *size,
                machreg_to_gpr(rd.to_reg()),
                machreg_to_gpr(*addr),
                machreg_to_gpr(*expected),
                machreg_to_gpr(*new),
                machreg_to_gpr(tmp.to_reg()),
            ),
            Inst::AtomicRmw64 {
                op,
                rd_lo,
                rd_hi,
                addr,
                operand_lo,
                operand_hi,
                tmp_new_lo,
                tmp_new_hi,
                tmp_res,
            } => emit_atomic_rmw64(
                sink,
                mode,
                state,
                *op,
                machreg_to_gpr(rd_lo.to_reg()),
                machreg_to_gpr(rd_hi.to_reg()),
                machreg_to_gpr(*addr),
                machreg_to_gpr(*operand_lo),
                machreg_to_gpr(*operand_hi),
                machreg_to_gpr(tmp_new_lo.to_reg()),
                machreg_to_gpr(tmp_new_hi.to_reg()),
                machreg_to_gpr(tmp_res.to_reg()),
            ),
            Inst::AtomicCas64 {
                rd_lo,
                rd_hi,
                addr,
                expected_lo,
                expected_hi,
                new_lo,
                new_hi,
                tmp_res,
            } => emit_atomic_cas64(
                sink,
                mode,
                state,
                machreg_to_gpr(rd_lo.to_reg()),
                machreg_to_gpr(rd_hi.to_reg()),
                machreg_to_gpr(*addr),
                machreg_to_gpr(*expected_lo),
                machreg_to_gpr(*expected_hi),
                machreg_to_gpr(*new_lo),
                machreg_to_gpr(*new_hi),
                machreg_to_gpr(tmp_res.to_reg()),
            ),
            Inst::AtomicLoad64 { rd_lo, rd_hi, addr } => {
                let rd_lo = machreg_to_gpr(rd_lo.to_reg());
                debug_assert_eq!(machreg_to_gpr(rd_hi.to_reg()).0, rd_lo.0 + 1);
                let addr = machreg_to_gpr(*addr);
                // ldrexd rd_lo, rd_hi, [addr]; clrex
                put(
                    sink,
                    mode,
                    asm::sync::LoadEx {
                        size: asm::sync::Size::DWord,
                        rt: rd_lo,
                        rn: addr,
                    },
                );
                put(
                    sink,
                    mode,
                    asm::sync::Barrier {
                        op: asm::sync::BarrierOp::Clrex,
                    },
                );
            }
            Inst::AtomicStore64 {
                addr,
                src_lo,
                src_hi,
                scratch_lo,
                scratch_hi,
                tmp_res,
            } => emit_atomic_store64(
                sink,
                mode,
                state,
                machreg_to_gpr(*addr),
                machreg_to_gpr(*src_lo),
                machreg_to_gpr(*src_hi),
                machreg_to_gpr(scratch_lo.to_reg()),
                machreg_to_gpr(scratch_hi.to_reg()),
                machreg_to_gpr(tmp_res.to_reg()),
            ),

            Inst::FpuRRR {
                op,
                size,
                rd,
                rn,
                rm,
            } => {
                debug_assert!(*size == FpuSize::F32 || emit_info.has_fp64());
                put(
                    sink,
                    mode,
                    asm::vfp::Vfp3 {
                        op: op.to_asm(),
                        d: machreg_to_freg(rd.to_reg(), *size),
                        n: machreg_to_freg(*rn, *size),
                        m: machreg_to_freg(*rm, *size),
                    },
                );
            }
            Inst::FpuRRRPair { op, rd, rn, rm } => {
                let (d, n, m) = (vfp_num(rd.to_reg()), vfp_num(*rn), vfp_num(*rm));
                // Each half only reads its own halves, so `rd` may be `rn`
                // or `rm`.
                for half in 0..2 {
                    put(
                        sink,
                        mode,
                        asm::vfp::Vfp3 {
                            op: op.to_asm(),
                            d: FReg::S(SReg(2 * d + half)),
                            n: FReg::S(SReg(2 * n + half)),
                            m: FReg::S(SReg(2 * m + half)),
                        },
                    );
                }
            }
            Inst::FpuRRPair { op, rd, rm } => {
                let (d, m) = (vfp_num(rd.to_reg()), vfp_num(*rm));
                for half in 0..2 {
                    put(
                        sink,
                        mode,
                        asm::vfp::Vfp2 {
                            op: op.to_asm(),
                            d: FReg::S(SReg(2 * d + half)),
                            m: FReg::S(SReg(2 * m + half)),
                        },
                    );
                }
            }
            Inst::VcvtPair {
                to_int,
                signed,
                rd,
                rm,
            } => {
                let (d, m) = (vfp_num(rd.to_reg()), vfp_num(*rm));
                for half in 0..2 {
                    let (d, m) = (SReg(2 * d + half), SReg(2 * m + half));
                    if *to_int {
                        let m = FReg::S(m);
                        put(
                            sink,
                            mode,
                            asm::vfp::VcvtToInt {
                                signed: *signed,
                                d,
                                m,
                            },
                        );
                    } else {
                        let d = FReg::S(d);
                        put(
                            sink,
                            mode,
                            asm::vfp::VcvtFromInt {
                                signed: *signed,
                                d,
                                m,
                            },
                        );
                    }
                }
            }
            Inst::FpuMovHiLo { rd, rm } => {
                put(
                    sink,
                    mode,
                    asm::vfp::Vfp2 {
                        op: asm::vfp::Vfp2Op::Vmov,
                        d: FReg::S(SReg(2 * vfp_num(rd.to_reg()))),
                        m: FReg::S(SReg(2 * vfp_num(*rm) + 1)),
                    },
                );
            }
            Inst::FpuInsHi { rd, ri, rn } => {
                debug_assert_eq!(rd.to_reg(), *ri);
                put(
                    sink,
                    mode,
                    asm::vfp::Vfp2 {
                        op: asm::vfp::Vfp2Op::Vmov,
                        d: FReg::S(SReg(2 * vfp_num(rd.to_reg()) + 1)),
                        m: FReg::S(SReg(2 * vfp_num(*rn))),
                    },
                );
            }
            Inst::FpuRR { op, size, rd, rm } => {
                let d = machreg_to_freg(rd.to_reg(), *size);
                let m = machreg_to_freg(*rm, *size);
                if *op == FpuOp2::Vmov {
                    put_vfp_mov(sink, mode, emit_info.has_fp64(), d, m);
                } else {
                    debug_assert!(*size == FpuSize::F32 || emit_info.has_fp64());
                    put(
                        sink,
                        mode,
                        asm::vfp::Vfp2 {
                            op: op.to_asm(),
                            d,
                            m,
                        },
                    );
                }
            }
            Inst::FpuLoad { size, rd, mem } => {
                let d = machreg_to_freg(rd.to_reg(), *size);
                let (rn, offset) = resolve_fpu_amode(sink, mode, mem, state);
                put(sink, mode, asm::vfp::Vldr { d, rn, offset });
            }
            Inst::FpuStore { size, rt, mem } => {
                let d = machreg_to_freg(*rt, *size);
                let (rn, offset) = resolve_fpu_amode(sink, mode, mem, state);
                put(sink, mode, asm::vfp::Vstr { d, rn, offset });
            }
            Inst::MovToFpu32 { rd, rt } => {
                let sn = machreg_to_sreg(rd.to_reg());
                let rt = machreg_to_gpr(*rt);
                put(sink, mode, asm::vfp::VmovToS { sn, rt });
            }
            Inst::MovToFpu64 { rd, rt_lo, rt_hi } => {
                let dm = machreg_to_dreg(rd.to_reg());
                let rt = machreg_to_gpr(*rt_lo);
                let rt2 = machreg_to_gpr(*rt_hi);
                put(sink, mode, asm::vfp::VmovToD { dm, rt, rt2 });
            }
            Inst::MovFromFpu32 { rt, rm } => {
                let rt = machreg_to_gpr(rt.to_reg());
                let sn = machreg_to_sreg(*rm);
                put(sink, mode, asm::vfp::VmovFromS { rt, sn });
            }
            Inst::MovFromFpu64 { rt_lo, rt_hi, rm } => {
                let rt = machreg_to_gpr(rt_lo.to_reg());
                let rt2 = machreg_to_gpr(rt_hi.to_reg());
                let dm = machreg_to_dreg(*rm);
                put(sink, mode, asm::vfp::VmovFromD { rt, rt2, dm });
            }
            Inst::VcmpMrs { size, rn, rm } => {
                debug_assert!(*size == FpuSize::F32 || emit_info.has_fp64());
                let d = machreg_to_freg(*rn, *size);
                let m = machreg_to_freg(*rm, *size);
                put(sink, mode, asm::vfp::Vcmp { d, m });
                put(sink, mode, asm::vfp::VmrsApsr);
            }
            Inst::VcvtFF { to_f64, rd, rm } => {
                debug_assert!(emit_info.has_fp64());
                if *to_f64 {
                    put(
                        sink,
                        mode,
                        asm::vfp::VcvtF32ToF64 {
                            d: machreg_to_dreg(rd.to_reg()),
                            m: machreg_to_sreg(*rm),
                        },
                    );
                } else {
                    put(
                        sink,
                        mode,
                        asm::vfp::VcvtF64ToF32 {
                            d: machreg_to_sreg(rd.to_reg()),
                            m: machreg_to_dreg(*rm),
                        },
                    );
                }
            }
            Inst::VcvtToInt {
                signed,
                size,
                rd,
                rm,
            } => {
                debug_assert!(*size == FpuSize::F32 || emit_info.has_fp64());
                put(
                    sink,
                    mode,
                    asm::vfp::VcvtToInt {
                        signed: *signed,
                        d: machreg_to_sreg(rd.to_reg()),
                        m: machreg_to_freg(*rm, *size),
                    },
                );
            }
            Inst::VcvtFromInt {
                signed,
                size,
                rd,
                rm,
            } => {
                debug_assert!(*size == FpuSize::F32 || emit_info.has_fp64());
                put(
                    sink,
                    mode,
                    asm::vfp::VcvtFromInt {
                        signed: *signed,
                        d: machreg_to_freg(rd.to_reg(), *size),
                        m: machreg_to_sreg(*rm),
                    },
                );
            }
            Inst::FpuCSel {
                size,
                cond,
                rd,
                rn,
                rm,
            } => {
                let rd = machreg_to_dreg(rd.to_reg());
                let rn = machreg_to_dreg(*rn);
                let rm = machreg_to_dreg(*rm);
                // Default to `if_false`, then conditionally overwrite.
                if emit_info.has_fp64() {
                    put_vfp_mov(sink, mode, true, FReg::D(rd), FReg::D(rm));
                    put_cond(sink, mode, cond.to_asm(), |cond| asm::vfp::VmovF64Cond {
                        cond,
                        d: rd,
                        m: rn,
                    });
                } else {
                    // No double-precision move: move the S halves (just the
                    // low one for an `f32`).
                    let halves = if *size == FpuSize::F32 { 1 } else { 2 };
                    for half in 0..halves {
                        put_vfp_mov(
                            sink,
                            mode,
                            false,
                            FReg::S(SReg(2 * rd.0 + half)),
                            FReg::S(SReg(2 * rm.0 + half)),
                        );
                    }
                    for half in 0..halves {
                        put_cond(sink, mode, cond.to_asm(), |cond| asm::vfp::VmovF32Cond {
                            cond,
                            d: SReg(2 * rd.0 + half),
                            m: SReg(2 * rn.0 + half),
                        });
                    }
                }
            }
            Inst::CmpRR { op, rn, rm } => {
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: op.to_asm(),
                        s: true,
                        rd: Gpr(0),
                        rn,
                        rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }
            Inst::CmpRImm { op, rn, imm } => {
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    mode,
                    asm::dp::DpImm {
                        op: op.to_asm(),
                        s: true,
                        rd: Gpr(0),
                        rn,
                        imm: *imm,
                    },
                );
            }

            Inst::AdjustSp { amount } => {
                let inst = sp_adjust(*amount);
                if inst.can_encode(mode) {
                    put(sink, mode, inst);
                } else {
                    // A big frame: add the amount via the scratch register.
                    let value = inst.imm;
                    put(
                        sink,
                        mode,
                        asm::mov::Movw {
                            rd: ADDR_SCRATCH,
                            imm16: value & 0xffff,
                        },
                    );
                    if value >> 16 != 0 {
                        put(
                            sink,
                            mode,
                            asm::mov::Movt {
                                rd: ADDR_SCRATCH,
                                imm16: value >> 16,
                            },
                        );
                    }
                    put(
                        sink,
                        mode,
                        asm::dp::DpReg {
                            op: inst.op,
                            s: false,
                            rd: Gpr::SP,
                            rn: Gpr::SP,
                            rm: ADDR_SCRATCH,
                            shift: asm::dp::Shift::NONE,
                        },
                    );
                }
            }

            Inst::Load { rt, mem, kind } => {
                let rt = machreg_to_gpr(rt.to_reg());
                emit_load_store(sink, mode, rt, mem, state, LoadStore::Load(*kind));
            }
            Inst::Store { rt, mem, kind } => {
                let rt = machreg_to_gpr(*rt);
                emit_load_store(sink, mode, rt, mem, state, LoadStore::Store(*kind));
            }

            Inst::LoadAddr { rd, mem } => {
                let rd = machreg_to_gpr(rd.to_reg());
                match mem.resolve(state) {
                    ResolvedAMode::Imm { base, offset } => {
                        let add = |base, offset: i32| {
                            let (op, mag) = if offset < 0 {
                                (ALUOp::Sub, offset.unsigned_abs())
                            } else {
                                (ALUOp::Add, offset as u32)
                            };
                            asm::dp::DpImm {
                                op: op.to_asm(),
                                s: false,
                                rd,
                                rn: base,
                                imm: mag,
                            }
                        };
                        let (rn, offset) =
                            legalize_offset(sink, mode, machreg_to_gpr(base), offset, |offset| {
                                add(Gpr(0), offset).can_encode(mode)
                            });
                        put(sink, mode, add(rn, offset));
                    }
                    ResolvedAMode::Reg { base, index } => put(
                        sink,
                        mode,
                        asm::dp::DpReg {
                            op: DpOp::Add,
                            s: false,
                            rd,
                            rn: machreg_to_gpr(base),
                            rm: machreg_to_gpr(index),
                            shift: asm::dp::Shift::NONE,
                        },
                    ),
                }
            }

            Inst::Push { reg_list } => put(
                sink,
                mode,
                asm::mem::Push {
                    reg_list: (*reg_list) as u16,
                },
            ),
            Inst::Pop { reg_list } => {
                if reg_list & (1 << 15) != 0 {
                    // This pops `pc`, so it returns.
                    emit_vfp_pack(sink, emit_info, state.vfp.rets);
                }
                put(
                    sink,
                    mode,
                    asm::mem::Pop {
                        reg_list: (*reg_list) as u16,
                    },
                )
            }
            Inst::FpuPush { first, count } => put(
                sink,
                mode,
                asm::vfp::Vpush {
                    first: DReg(*first),
                    count: *count,
                },
            ),
            Inst::FpuPop { first, count } => put(
                sink,
                mode,
                asm::vfp::Vpop {
                    first: DReg(*first),
                    count: *count,
                },
            ),

            Inst::ReturnCall { info, vfp } => {
                emit_return_call_common_sequence(sink, emit_info, state, info, vfp.args, None);
                // A plain branch (with the call's relocation) to the callee.
                let reloc = match mode.isa() {
                    asm::Isa::A32 => Reloc::Arm32Call,
                    asm::Isa::T32 => Reloc::Arm32ThumbCall,
                };
                sink.add_reloc(reloc, &info.dest, 0);
                put(sink, mode, asm::branch::B { offset: 0 });
                sink.add_call_site();
            }
            Inst::ReturnCallInd { info, vfp } => {
                let target = emit_return_call_common_sequence(
                    sink,
                    emit_info,
                    state,
                    info,
                    vfp.args,
                    Some(info.dest),
                )
                .expect("an indirect tail call has a target");
                put(sink, mode, asm::branch::Bx { rm: target });
                sink.add_call_site();
            }
            Inst::StackLimitJump { limit, handler } => {
                // cmp sp, limit ; blo handler (A32), or `it lo ; b.w handler`
                // in Thumb, where the conditional branch to the handler's
                // relocation is a wide `b` in an IT block: it reaches as far as
                // an unconditional branch (`b<cond>.w` could not be relocated
                // that far), and costs a no-op instead of a taken branch when
                // the stack is fine.
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: DpOp::Cmp,
                        s: true,
                        rd: Gpr(0),
                        rn: Gpr::SP,
                        rm: machreg_to_gpr(*limit),
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put_it(sink, mode, Cond::Lo.to_asm());
                let reloc = match mode.isa() {
                    asm::Isa::A32 => Reloc::Arm32Call,
                    asm::Isa::T32 => Reloc::Arm32ThumbCall,
                };
                sink.add_reloc(reloc, &**handler, 0);
                match mode.isa() {
                    asm::Isa::A32 => put(
                        sink,
                        mode,
                        asm::branch::BCond {
                            cond: Cond::Lo.to_asm(),
                            offset: 0,
                        },
                    ),
                    asm::Isa::T32 => put(sink, mode, asm::branch::B { offset: 0 }),
                }
            }
            Inst::StackProbeLoop { limit, guard_size } => {
                // loop: sub sp, sp, #guard_size
                //       str limit, [sp]
                //       cmp sp, limit
                //       bne loop
                let limit = *limit;
                let loop_start = sink.get_label();
                sink.bind_label(loop_start, state.ctrl_plane_mut());
                put(sink, mode, sp_adjust(-(*guard_size as i32)));
                emit_load_store(
                    sink,
                    mode,
                    machreg_to_gpr(limit),
                    &AMode::SPOffset { offset: 0 },
                    state,
                    LoadStore::Store(StoreKind::Word),
                );
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: DpOp::Cmp,
                        s: true,
                        rd: Gpr(0),
                        rn: Gpr::SP,
                        rm: machreg_to_gpr(limit),
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put_branch(sink, mode, state, Some(Cond::Ne), loop_start);
            }
            Inst::LabelAddress { dst, label } => {
                let rd = machreg_to_gpr(dst.to_reg());
                let cur = sink.cur_offset();
                let kind = match mode.isa() {
                    asm::Isa::A32 => LabelUse::A32LabelAddress,
                    asm::Isa::T32 => LabelUse::T32LabelAddress,
                };
                sink.use_label_at_offset(cur, *label, kind);
                put(sink, mode, asm::mov::Movw { rd, imm16: 0 });
                put(sink, mode, asm::mov::Movt { rd, imm16: 0 });
                put(sink, mode, asm::dp::AddPc { rd });
            }
            Inst::Call { info, vfp } => {
                emit_vfp_pack(sink, emit_info, vfp.args);
                let reloc = match mode.isa() {
                    asm::Isa::A32 => Reloc::Arm32Call,
                    asm::Isa::T32 => Reloc::Arm32ThumbCall,
                };
                sink.add_reloc(reloc, &info.dest, 0);
                put(sink, mode, asm::branch::Bl { offset: 0 });
                if info.patchable {
                    // The `bl` has 4 bytes in both modes.
                    sink.add_patchable_call_site(4);
                }
                emit_call_epilogue(sink, emit_info, state, info, vfp.rets);
            }
            Inst::CallInd { info, vfp } => {
                emit_vfp_pack(sink, emit_info, vfp.args);
                let rm = machreg_to_gpr(info.dest);
                put(sink, mode, asm::branch::Blx { rm });
                emit_call_epilogue(sink, emit_info, state, info, vfp.rets);
            }
            Inst::LoadExtName { rd, name, offset } => {
                let rd = machreg_to_gpr(rd.to_reg());
                if i16::try_from(*offset).is_ok() {
                    let reloc = match mode.isa() {
                        asm::Isa::A32 => Reloc::Arm32AbsAddr,
                        asm::Isa::T32 => Reloc::Arm32ThumbAbsAddr,
                    };
                    sink.add_reloc(reloc, name.as_ref(), *offset);
                    put(sink, mode, asm::mov::Movw { rd, imm16: 0 });
                    put(sink, mode, asm::mov::Movt { rd, imm16: 0 });
                } else {
                    // The relocations of `movw` and `movt` have no room for the
                    // offset, those of a literal have.
                    emit_load_literal(sink, mode, state, rd);
                    sink.add_reloc(Reloc::Abs4, name.as_ref(), *offset);
                    put_u32(sink, 0);
                }
            }

            Inst::LoadExtNameNear { rd, name } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let reloc = match mode.isa() {
                    asm::Isa::A32 => Reloc::Arm32PCRelAddr,
                    asm::Isa::T32 => Reloc::Arm32ThumbPCRelAddr,
                };
                sink.add_reloc(reloc, &**name, 0);
                put(sink, mode, asm::mov::Movw { rd, imm16: 0 });
                put(sink, mode, asm::mov::Movt { rd, imm16: 0 });
                put(sink, mode, asm::dp::AddPc { rd });
            }

            Inst::LoadExtNameGot { rd, name } => {
                let rd = machreg_to_gpr(rd.to_reg());
                emit_pcrel_literal(sink, mode, state, rd, Reloc::Arm32GotPCRel, name);
                put(
                    sink,
                    mode,
                    asm::mem::LdrImm {
                        byte: false,
                        rt: rd,
                        rn: rd,
                        offset: 0,
                    },
                );
            }

            Inst::ElfTlsGetAddr { rd, name } => {
                let rd = machreg_to_gpr(rd.to_reg());
                debug_assert_eq!(rd, Gpr(0));
                emit_pcrel_literal(sink, mode, state, rd, Reloc::Arm32TlsGd32, name);
                Inst::Call {
                    info: Box::new(CallInfo::empty(
                        ExternalName::LibCall(LibCall::ElfTlsGetAddr),
                        CallConv::SystemV,
                    )),
                    vfp: VfpSig::default(),
                }
                .emit(sink, emit_info, state);
            }

            Inst::Jump { dest } => put_block_branch(sink, mode, state, None, *dest),
            Inst::BrTable {
                index,
                tmp,
                targets,
            } => {
                let (default, entries) = targets.split_first().unwrap();
                let index = machreg_to_gpr(*index);
                let n = entries.len() as u32;

                // Bounds check: branch to the default block if `index >=u n`.
                let cmp_imm = asm::dp::DpImm {
                    op: CmpOp::Cmp.to_asm(),
                    s: true,
                    rd: Gpr(0),
                    rn: index,
                    imm: n,
                };
                if asm::encodable(n, mode) {
                    put(sink, mode, cmp_imm);
                } else {
                    let tmp = machreg_to_gpr(tmp.to_reg());
                    put(
                        sink,
                        mode,
                        asm::mov::Movw {
                            rd: tmp,
                            imm16: n & 0xffff,
                        },
                    );
                    if n >> 16 != 0 {
                        put(
                            sink,
                            mode,
                            asm::mov::Movt {
                                rd: tmp,
                                imm16: n >> 16,
                            },
                        );
                    }
                    put(
                        sink,
                        mode,
                        asm::dp::DpReg {
                            op: CmpOp::Cmp.to_asm(),
                            s: true,
                            rd: Gpr(0),
                            rn: index,
                            rm: tmp,
                            shift: asm::dp::Shift::NONE,
                        },
                    );
                }
                put_branch(sink, mode, state, Some(Cond::Hs), *default);

                match mode.isa() {
                    asm::Isa::A32 => {
                        // Jump into the inline table: `pc` reads as this
                        // instruction's address + 8, so the table begins one
                        // slot after the filler.
                        put(
                            sink,
                            mode,
                            asm::dp::DpReg {
                                op: DpOp::Add,
                                s: false,
                                rd: Gpr::PC,
                                rn: Gpr::PC,
                                rm: index,
                                shift: asm::dp::Shift {
                                    kind: asm::dp::ShiftKind::Lsl,
                                    amount: 2,
                                },
                            },
                        ); // add pc, pc, index, lsl #2
                        put(sink, mode, asm::dp::Nop); // nop (filler)
                        for target in entries {
                            let cur = sink.cur_offset();
                            sink.use_label_at_offset(cur, *target, LabelUse::Branch26);
                            put(sink, mode, asm::branch::B { offset: 0 });
                        }
                    }
                    asm::Isa::T32 if n > MAX_TBH_ENTRIES => {
                        // Jump into a table of `b.w`, 4 bytes each. `pc` reads
                        // as the address of the `add` plus 4, which is the start
                        // of the table. `bx` needs bit 0 set to stay in Thumb
                        // mode.
                        let tmp = machreg_to_gpr(tmp.to_reg());
                        put(sink, mode, asm::mov::Movw { rd: tmp, imm16: 1 });
                        put(
                            sink,
                            mode,
                            asm::dp::DpReg {
                                op: DpOp::Add,
                                s: false,
                                rd: tmp,
                                rn: tmp,
                                rm: index,
                                shift: asm::dp::Shift {
                                    kind: asm::dp::ShiftKind::Lsl,
                                    amount: 2,
                                },
                            },
                        ); // add tmp, tmp, index, lsl #2
                        put(sink, mode, asm::dp::AddPc { rd: tmp });
                        put(sink, mode, asm::branch::Bx { rm: tmp });
                        for target in entries {
                            let cur = sink.cur_offset();
                            let kind = LabelUse::T32Branch24(BranchId::FIXED, BranchKind::Always);
                            sink.use_label_at_offset(cur, *target, kind);
                            put(sink, mode, asm::branch::B { offset: 0 });
                        }
                    }
                    asm::Isa::T32 => {
                        // `tbh [pc, index, lsl #1]` reads a halfword from the
                        // table right after it and branches forward by that
                        // many halfwords from the table start (= this
                        // instruction's address + 4). A target that is not
                        // (known to be) in reach gets a `b.w` stub after the
                        // table, and the entry leads there.
                        put(sink, mode, asm::branch::TableBranch::tbh(Gpr::PC, index));
                        let mut stubs: SmallVec<[(MachLabel, LabelUse); 8]> = smallvec![];
                        for (i, target) in (0..n).zip(entries) {
                            let (kind, direct) = state.branches.next(mode, BranchKind::Table);
                            let entry = if direct {
                                let cur = sink.cur_offset();
                                sink.use_label_at_offset(cur, *target, LabelUse::T32TableEntry(i));
                                0
                            } else {
                                stubs.push((*target, kind));
                                // Skip the table (n halfwords) and the earlier
                                // stubs of two halfwords each.
                                u16::try_from(n as usize + 2 * (stubs.len() - 1))
                                    .expect("arm32: br_table too large for a Thumb tbh table")
                            };
                            asm::CodeSink::put2(&mut BufSink(sink), entry);
                        }
                        for (target, kind) in stubs {
                            let cur = sink.cur_offset();
                            sink.use_label_at_offset(cur, target, kind);
                            put(sink, mode, asm::branch::B { offset: 0 });
                        }
                    }
                }
            }
            Inst::CondBr {
                cond,
                taken,
                not_taken,
            } => {
                put_block_branch(sink, mode, state, Some(*cond), *taken);
                put_block_branch(sink, mode, state, None, *not_taken);
            }

            Inst::Args { .. } => {
                // Move the incoming float arguments from their AAPCS-VFP
                // registers into the staging registers the register allocator
                // expects them in (see `VfpArgs`).
                emit_vfp_unpack(sink, emit_info, state.vfp.args);
            }
            Inst::Rets { .. } => {
                // Pseudo-instruction: no machine code.
            }
        }

        // `BrTable` and calls emit variable-length sequences, so they are
        // exempt from the per-instruction worst-case-size check.
        let variable_length = matches!(
            self,
            Inst::BrTable { .. }
                | Inst::Args { .. }
                | Inst::Call { .. }
                | Inst::CallInd { .. }
                | Inst::UDivRem32 { .. }
                | Inst::ReturnCall { .. }
                | Inst::ReturnCallInd { .. }
                | Inst::LabelAddress { .. }
                | Inst::StackLimitJump { .. }
                | Inst::UDivRem64 { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::AtomicRmw64 { .. }
                | Inst::AtomicCas64 { .. }
                | Inst::AtomicStore64 { .. }
                | Inst::LoadExtName { .. }
                | Inst::LoadExtNameNear { .. }
                | Inst::LoadExtNameGot { .. }
                | Inst::ElfTlsGetAddr { .. }
        );
        let end = sink.cur_offset();
        debug_assert!(
            variable_length || (end - start) <= Inst::worst_case_size(),
            "instruction {self:?} exceeded worst-case size"
        );
    }

    fn pretty_print_inst(&self, state: &mut Self::State) -> String {
        self.print_with_state(state)
    }
}

/// Emit a load of the inline literal that the caller emits right after this into
/// `rd`, and a branch over it.
fn emit_load_literal(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    rd: Gpr,
) {
    match mode.isa() {
        asm::Isa::A32 => {
            // `ldr rd, [pc]` reads `pc` as this instruction's
            // address + 8, i.e. the inline literal placed two
            // slots ahead.
            put(
                sink,
                mode,
                asm::mem::LdrImm {
                    byte: false,
                    rt: rd,
                    rn: Gpr::PC,
                    offset: 0,
                },
            );
            // `b .+8` branches over the literal (its `pc` is
            // already the instruction just past the `.word`, so
            // the offset is 0).
            put(sink, mode, asm::branch::B { offset: 0 });
        }
        asm::Isa::T32 => {
            // The base of a T32 `ldr` (literal) is `Align(pc, 4)`
            // with `pc` = this instruction's address + 4: make
            // the `ldr` 4-byte aligned (functions are) so the
            // literal two wide instructions ahead is at a
            // known offset.
            state.branches.aligned.push(sink.cur_offset());
            if sink.cur_offset() % 4 == 2 {
                asm::CodeSink::put2(&mut BufSink(sink), 0xbf00); // nop
            }
            // ldr.w rd, [pc, #4]: the literal is after the `b.w`.
            put(sink, mode, asm::mem::LdrLit { rt: rd, offset: 4 });
            // b.w .+8 over the literal (pc = address + 4).
            put(sink, mode, asm::branch::B { offset: 4 });
        }
    }
}

/// Compute `pc + literal` into `rd`, where `reloc` makes the literal the offset
/// of something belonging to `name` (a GOT entry).
fn emit_pcrel_literal(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    rd: Gpr,
    reloc: Reloc,
    name: &ExternalName,
) {
    emit_load_literal(sink, mode, state, rd);
    // The relocation is relative to the literal, while the `pc` read by the
    // `add` after it is the address of the `add` plus 8 (A32) or 4 (T32).
    let literal_to_pc = match mode.isa() {
        asm::Isa::A32 => 4 + 8,
        asm::Isa::T32 => 4 + 4,
    };
    sink.add_reloc(reloc, name, -literal_to_pc);
    put_u32(sink, 0);
    put(sink, mode, asm::dp::AddPc { rd });
}

/// The scratch register for materializing out-of-range address offsets. It is
/// never allocated (`ip`, r12).
const ADDR_SCRATCH: Gpr = Gpr(12);

/// If `offset` does not fit the addressing mode (as decided by `encodable`),
/// compute `base + offset` into the scratch register and return it with a zero
/// offset, else return `base` and `offset` unchanged.
fn legalize_offset(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    base: Gpr,
    offset: i32,
    encodable: impl FnOnce(i32) -> bool,
) -> (Gpr, i32) {
    if encodable(offset) {
        return (base, offset);
    }
    let value = offset as u32;
    put(
        sink,
        mode,
        asm::mov::Movw {
            rd: ADDR_SCRATCH,
            imm16: value & 0xffff,
        },
    );
    if value >> 16 != 0 {
        put(
            sink,
            mode,
            asm::mov::Movt {
                rd: ADDR_SCRATCH,
                imm16: value >> 16,
            },
        );
    }
    put(
        sink,
        mode,
        asm::dp::DpReg {
            op: DpOp::Add,
            s: false,
            rd: ADDR_SCRATCH,
            rn: base,
            rm: ADDR_SCRATCH,
            shift: asm::dp::Shift::NONE,
        },
    );
    (ADDR_SCRATCH, 0)
}

/// Resolve an `AMode` for a VFP access, which only supports an immediate
/// offset (a multiple of 4 below 1024). Returns the base GPR and the byte
/// offset, after legalizing the offset if needed.
fn resolve_fpu_amode(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    mem: &AMode,
    state: &EmitState,
) -> (Gpr, i32) {
    match mem.resolve(state) {
        ResolvedAMode::Imm { base, offset } => {
            legalize_offset(sink, mode, machreg_to_gpr(base), offset, |offset| {
                offset % 4 == 0 && offset.unsigned_abs() < 1024
            })
        }
        ResolvedAMode::Reg { .. } => {
            unimplemented!("arm32: register-offset VFP addressing is not supported")
        }
    }
}

/// Emit the inline 64-bit unsigned divide/remainder (see `Inst::UDivRem64`).
///
/// `q` holds the dividend on entry and the quotient on exit; `r` receives the
/// remainder. The divisor `d` is non-zero. This is the classic restoring
/// shift-subtract loop over the 128-bit value `r:q`, using the carry flag to
/// carry the previous iteration's quotient bit into the next shift:
///
/// ```text
///   [fast: orrs ip, nhi, dhi; bne slow; udiv/mls on the low words; b done]
///   cmp dhi, #0; blt big          ; d >= 2^63: the quotient is 0 or 1
///   mov r, #0; mov cnt, #64
/// lp:
///   adcs qlo, qlo, qlo; adcs qhi, qhi, qhi   ; shift in last quotient bit,
///   adcs rlo, rlo, rlo; adc  rhi, rhi, rhi   ; shift out the dividend's top
///   subs tmp, rlo, dlo; sbcs ip, rhi, dhi    ; carry set iff r >= d
///   movcs rlo, tmp; movcs rhi, ip
///   sub cnt, cnt, #1; teq cnt, #0; bne lp    ; (teq #0 preserves carry)
///   adcs qlo, qlo, qlo; adc qhi, qhi, qhi    ; shift in the final bit
///   b done
/// big: ...
/// done:
/// ```
///
/// Because `r < d < 2^63` before every shift, `r` never overflows 64 bits.
fn emit_udivrem64(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    fast: bool,
    [qlo, qhi]: [Gpr; 2],
    [rlo, rhi]: [Gpr; 2],
    [dlo, dhi]: [Gpr; 2],
    cnt: Gpr,
    tmp: Gpr,
) {
    let t1 = Gpr(12);
    let done = sink.get_label();
    let slow = sink.get_label();
    let big = sink.get_label();
    let lp = sink.get_label();

    let dp = |sink: &mut MachBuffers<Inst>, op: DpOp, s: bool, rd: Gpr, rn: Gpr, rm: Gpr| {
        put(
            sink,
            mode,
            asm::dp::DpReg {
                op,
                s,
                rd,
                rn,
                rm,
                shift: asm::dp::Shift::NONE,
            },
        );
    };
    let dp_imm = |sink: &mut MachBuffers<Inst>, op: DpOp, s: bool, rd: Gpr, rn: Gpr, imm: u32| {
        put(sink, mode, asm::dp::DpImm { op, s, rd, rn, imm });
    };
    let mov = |sink: &mut MachBuffers<Inst>, rd: Gpr, rm: Gpr| {
        dp(sink, DpOp::Mov, false, rd, Gpr(0), rm);
    };
    let movcs = |sink: &mut MachBuffers<Inst>, rd: Gpr, rm: Gpr| {
        put_cond(sink, mode, asm::Cond::Hs, |cond| asm::dp::MovRegCond {
            cond,
            rd,
            rm,
        });
    };

    if fast {
        // Both operands fit in 32 bits: a single hardware divide.
        dp(sink, DpOp::Orr, true, t1, qhi, dhi);
        put_branch(sink, mode, state, Some(Cond::Ne), slow);
        put(
            sink,
            mode,
            asm::div::Div {
                signed: false,
                rd: t1,
                rn: qlo,
                rm: dlo,
            },
        );
        put(
            sink,
            mode,
            asm::mul::Mls {
                rd: rlo,
                rn: t1,
                rm: dlo,
                ra: qlo,
            },
        );
        mov(sink, qlo, t1);
        dp_imm(sink, DpOp::Mov, false, qhi, Gpr(0), 0);
        dp_imm(sink, DpOp::Mov, false, rhi, Gpr(0), 0);
        put_branch(sink, mode, state, None, done);
        sink.bind_label(slow, state.ctrl_plane_mut());
    }

    dp_imm(sink, DpOp::Cmp, true, Gpr(0), dhi, 0);
    put_branch(sink, mode, state, Some(Cond::Lt), big);
    dp_imm(sink, DpOp::Mov, false, rlo, Gpr(0), 0);
    dp_imm(sink, DpOp::Mov, false, rhi, Gpr(0), 0);
    dp_imm(sink, DpOp::Mov, false, cnt, Gpr(0), 64);
    sink.bind_label(lp, state.ctrl_plane_mut());
    dp(sink, DpOp::Adc, true, qlo, qlo, qlo);
    dp(sink, DpOp::Adc, true, qhi, qhi, qhi);
    dp(sink, DpOp::Adc, true, rlo, rlo, rlo);
    dp(sink, DpOp::Adc, false, rhi, rhi, rhi);
    dp(sink, DpOp::Sub, true, tmp, rlo, dlo);
    dp(sink, DpOp::Sbc, true, t1, rhi, dhi);
    movcs(sink, rlo, tmp);
    movcs(sink, rhi, t1);
    dp_imm(sink, DpOp::Sub, false, cnt, cnt, 1);
    dp_imm(sink, DpOp::Teq, true, Gpr(0), cnt, 0);
    put_branch(sink, mode, state, Some(Cond::Ne), lp);
    dp(sink, DpOp::Adc, true, qlo, qlo, qlo);
    dp(sink, DpOp::Adc, false, qhi, qhi, qhi);
    put_branch(sink, mode, state, None, done);

    // `d >= 2^63`: the quotient is `n >= d`, and the remainder `n - d` or `n`.
    sink.bind_label(big, state.ctrl_plane_mut());
    dp(sink, DpOp::Sub, true, tmp, qlo, dlo);
    dp(sink, DpOp::Sbc, true, t1, qhi, dhi);
    mov(sink, rlo, qlo);
    mov(sink, rhi, qhi);
    movcs(sink, rlo, tmp);
    movcs(sink, rhi, t1);
    dp_imm(sink, DpOp::Mov, false, qhi, Gpr(0), 0);
    dp(sink, DpOp::Adc, false, qlo, qhi, qhi);
    sink.bind_label(done, state.ctrl_plane_mut());
}

/// Emit the LDREX/op/STREX retry loop for an atomic read-modify-write.
///
/// The load zero-extends a sub-word value into `rd`; the store truncates. For
/// add/sub/and/or/xor/nand/xchg the low byte/halfword of the arithmetic is
/// correct regardless of the operand's upper bits, so no extension is needed.
/// The min/max comparisons do extend both inputs to the access width.
fn emit_atomic_rmw(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    op: AtomicRmwOp,
    size: AtomicSize,
    rd: Gpr,
    addr: Gpr,
    operand: Gpr,
    tmp1: Gpr,
    tmp2: Gpr,
) {
    let loop_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        mode,
        asm::sync::LoadEx {
            size: size.to_asm(),
            rt: rd,
            rn: addr,
        },
    ); // ldrex{,b,h} rd, [addr]

    // Compute the new value into tmp1.
    let alu = |sink: &mut MachBuffers<Inst>, op: ALUOp| {
        put(
            sink,
            mode,
            asm::dp::DpReg {
                op: op.to_asm(),
                s: false,
                rd: tmp1,
                rn: rd,
                rm: operand,
                shift: asm::dp::Shift::NONE,
            },
        );
    };
    match op {
        AtomicRmwOp::Add => alu(sink, ALUOp::Add),
        AtomicRmwOp::Sub => alu(sink, ALUOp::Sub),
        AtomicRmwOp::And => alu(sink, ALUOp::And),
        AtomicRmwOp::Or => alu(sink, ALUOp::Orr),
        AtomicRmwOp::Xor => alu(sink, ALUOp::Eor),
        AtomicRmwOp::Nand => {
            alu(sink, ALUOp::And);
            put(
                sink,
                mode,
                asm::dp::DpReg {
                    op: asm::dp::DpOp::Mvn,
                    s: false,
                    rd: tmp1,
                    rn: Gpr(0),
                    rm: tmp1,
                    shift: asm::dp::Shift::NONE,
                },
            ); // mvn tmp1, tmp1
        }
        AtomicRmwOp::Xchg => {
            put(
                sink,
                mode,
                asm::dp::DpReg {
                    op: asm::dp::DpOp::Mov,
                    s: false,
                    rd: tmp1,
                    rn: Gpr(0),
                    rm: operand,
                    shift: asm::dp::Shift::NONE,
                },
            ); // mov tmp1, operand
        }
        AtomicRmwOp::Umin | AtomicRmwOp::Umax | AtomicRmwOp::Smin | AtomicRmwOp::Smax => {
            let signed = matches!(op, AtomicRmwOp::Smin | AtomicRmwOp::Smax);
            let cond = match op {
                AtomicRmwOp::Umin => Cond::Lo,
                AtomicRmwOp::Umax => Cond::Hi,
                AtomicRmwOp::Smin => Cond::Lt,
                _ => Cond::Gt,
            };
            if size.is_subword() {
                // Extend both inputs to 32 bits so the comparison is correct,
                // using tmp1/tmp2 as scratch before selecting the result.
                let ext = size.extend_op(signed).to_asm();
                put(
                    sink,
                    mode,
                    asm::ext::Extend {
                        op: ext,
                        rd: tmp1,
                        rm: rd,
                        rotation: 0,
                    },
                ); // ext tmp1, rd
                put(
                    sink,
                    mode,
                    asm::ext::Extend {
                        op: ext,
                        rd: tmp2,
                        rm: operand,
                        rotation: 0,
                    },
                ); // ext tmp2, operand
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: CmpOp::Cmp.to_asm(),
                        s: true,
                        rd: Gpr(0),
                        rn: tmp1,
                        rm: tmp2,
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: tmp1,
                        rn: Gpr(0),
                        rm: operand,
                        shift: asm::dp::Shift::NONE,
                    },
                ); // mov tmp1, operand
                put_cond(sink, mode, cond.to_asm(), |cond| asm::dp::MovRegCond {
                    cond,
                    rd: tmp1,
                    rm: rd,
                }); // tmp1 = rd if cond
            } else {
                // tmp1 = operand; cmp rd, operand; tmp1 = rd if `cond`.
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: tmp1,
                        rn: Gpr(0),
                        rm: operand,
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put(
                    sink,
                    mode,
                    asm::dp::DpReg {
                        op: CmpOp::Cmp.to_asm(),
                        s: true,
                        rd: Gpr(0),
                        rn: rd,
                        rm: operand,
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put_cond(sink, mode, cond.to_asm(), |cond| asm::dp::MovRegCond {
                    cond,
                    rd: tmp1,
                    rm: rd,
                });
            }
        }
    }

    put(
        sink,
        mode,
        asm::sync::StoreEx {
            size: size.to_asm(),
            rd: tmp2,
            rt: tmp1,
            rn: addr,
        },
    ); // strex{,b,h} tmp2, tmp1, [addr]
    put(
        sink,
        mode,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: tmp2,
            imm: 0,
        },
    ); // cmp tmp2, #0
    put_branch(sink, mode, state, Some(Cond::Ne), loop_lbl); // bne loop
}

/// Emit the LDREX/compare/STREX retry loop for an atomic compare-and-swap.
fn emit_atomic_cas(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    size: AtomicSize,
    rd: Gpr,
    addr: Gpr,
    expected: Gpr,
    new: Gpr,
    tmp: Gpr,
) {
    let loop_lbl = sink.get_label();
    let done_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        mode,
        asm::sync::LoadEx {
            size: size.to_asm(),
            rt: rd,
            rn: addr,
        },
    ); // ldrex{,b,h} rd, [addr]
    // `rd` is zero-extended; compare it against a zero-extended `expected` so
    // only the accessed byte/halfword participates.
    if size.is_subword() {
        let ext = size.extend_op(false).to_asm();
        put(
            sink,
            mode,
            asm::ext::Extend {
                op: ext,
                rd: tmp,
                rm: expected,
                rotation: 0,
            },
        ); // uxt tmp, expected
        put(
            sink,
            mode,
            asm::dp::DpReg {
                op: CmpOp::Cmp.to_asm(),
                s: true,
                rd: Gpr(0),
                rn: rd,
                rm: tmp,
                shift: asm::dp::Shift::NONE,
            },
        ); // cmp rd, tmp
    } else {
        put(
            sink,
            mode,
            asm::dp::DpReg {
                op: CmpOp::Cmp.to_asm(),
                s: true,
                rd: Gpr(0),
                rn: rd,
                rm: expected,
                shift: asm::dp::Shift::NONE,
            },
        ); // cmp rd, expected
    }
    put_branch(sink, mode, state, Some(Cond::Ne), done_lbl); // bne done
    put(
        sink,
        mode,
        asm::sync::StoreEx {
            size: size.to_asm(),
            rd: tmp,
            rt: new,
            rn: addr,
        },
    ); // strex{,b,h} tmp, new, [addr]
    put(
        sink,
        mode,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: tmp,
            imm: 0,
        },
    ); // cmp tmp, #0
    put_branch(sink, mode, state, Some(Cond::Ne), loop_lbl); // bne loop
    sink.bind_label(done_lbl, state.ctrl_plane_mut());
}

/// Emit the LDREXD/op/STREXD retry loop for a 64-bit atomic read-modify-write.
/// The old value is loaded into (rd_lo, rd_hi) and the new value computed into
/// (nl, nh) before the paired store-exclusive.
fn emit_atomic_rmw64(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    op: AtomicRmwOp,
    rd_lo: Gpr,
    rd_hi: Gpr,
    addr: Gpr,
    op_lo: Gpr,
    op_hi: Gpr,
    nl: Gpr,
    nh: Gpr,
    res: Gpr,
) {
    debug_assert_eq!(rd_hi.0, rd_lo.0 + 1, "ldrexd needs a consecutive pair");
    debug_assert_eq!(nh.0, nl.0 + 1, "strexd needs a consecutive pair");
    const MOV: DpOp = DpOp::Mov;
    const MVN: DpOp = DpOp::Mvn;
    let loop_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        mode,
        asm::sync::LoadEx {
            size: asm::sync::Size::DWord,
            rt: rd_lo,
            rn: addr,
        },
    ); // ldrexd rd_lo,rd_hi,[addr]

    // Compute the new 64-bit value into (nl, nh).
    let dp = |sink: &mut MachBuffers<Inst>, op: DpOp, s: bool, rd: Gpr, rn: Gpr, rm: Gpr| {
        put(
            sink,
            mode,
            asm::dp::DpReg {
                op,
                s,
                rd,
                rn,
                rm,
                shift: asm::dp::Shift::NONE,
            },
        );
    };
    match op {
        AtomicRmwOp::Add => {
            dp(sink, ALUOp::Add.to_asm(), true, nl, rd_lo, op_lo); // adds nl, rd_lo, op_lo
            dp(sink, ALUOp::Adc.to_asm(), false, nh, rd_hi, op_hi); // adc  nh, rd_hi, op_hi
        }
        AtomicRmwOp::Sub => {
            dp(sink, ALUOp::Sub.to_asm(), true, nl, rd_lo, op_lo); // subs nl, rd_lo, op_lo
            dp(sink, ALUOp::Sbc.to_asm(), false, nh, rd_hi, op_hi); // sbc  nh, rd_hi, op_hi
        }
        AtomicRmwOp::And | AtomicRmwOp::Nand => {
            dp(sink, ALUOp::And.to_asm(), false, nl, rd_lo, op_lo);
            dp(sink, ALUOp::And.to_asm(), false, nh, rd_hi, op_hi);
            if let AtomicRmwOp::Nand = op {
                dp(sink, MVN, false, nl, Gpr(0), nl); // mvn nl, nl
                dp(sink, MVN, false, nh, Gpr(0), nh); // mvn nh, nh
            }
        }
        AtomicRmwOp::Or => {
            dp(sink, ALUOp::Orr.to_asm(), false, nl, rd_lo, op_lo);
            dp(sink, ALUOp::Orr.to_asm(), false, nh, rd_hi, op_hi);
        }
        AtomicRmwOp::Xor => {
            dp(sink, ALUOp::Eor.to_asm(), false, nl, rd_lo, op_lo);
            dp(sink, ALUOp::Eor.to_asm(), false, nh, rd_hi, op_hi);
        }
        AtomicRmwOp::Xchg => {
            dp(sink, MOV, false, nl, Gpr(0), op_lo); // mov nl, op_lo
            dp(sink, MOV, false, nh, Gpr(0), op_hi); // mov nh, op_hi
        }
        AtomicRmwOp::Umin | AtomicRmwOp::Umax | AtomicRmwOp::Smin | AtomicRmwOp::Smax => {
            // Set flags for `old - operand` (64-bit) via subs/sbcs, using
            // (nl, nh) as scratch. The chosen condition is Z-independent (the
            // sbcs Z flag reflects only the high word), so equality never
            // affects the result — which is correct, since min/max of equal
            // values is that value either way.
            let cond = match op {
                AtomicRmwOp::Umin => Cond::Lo, // old <u operand
                AtomicRmwOp::Umax => Cond::Hs, // old >=u operand
                AtomicRmwOp::Smin => Cond::Lt, // old <s operand
                _ => Cond::Ge,                 // old >=s operand
            };
            dp(sink, ALUOp::Sub.to_asm(), true, nl, rd_lo, op_lo); // subs nl, rd_lo, op_lo
            dp(sink, ALUOp::Sbc.to_asm(), true, nh, rd_hi, op_hi); // sbcs nh, rd_hi, op_hi
            dp(sink, MOV, false, nl, Gpr(0), op_lo); // nl = operand (default)
            dp(sink, MOV, false, nh, Gpr(0), op_hi);
            // nl = rd_lo if cond; nh = rd_hi if cond
            if mode.is_t32() {
                put(sink, mode, asm::branch::It::itt(cond.to_asm()));
            }
            let cond_in_inst = match mode.isa() {
                asm::Isa::A32 => cond.to_asm(),
                asm::Isa::T32 => asm::Cond::Al,
            };
            put(
                sink,
                mode,
                asm::dp::MovRegCond {
                    cond: cond_in_inst,
                    rd: nl,
                    rm: rd_lo,
                },
            );
            put(
                sink,
                mode,
                asm::dp::MovRegCond {
                    cond: cond_in_inst,
                    rd: nh,
                    rm: rd_hi,
                },
            );
        }
    }

    put(
        sink,
        mode,
        asm::sync::StoreEx {
            size: asm::sync::Size::DWord,
            rd: res,
            rt: nl,
            rn: addr,
        },
    ); // strexd res, nl,nh,[addr]
    put(
        sink,
        mode,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: res,
            imm: 0,
        },
    ); // cmp res, #0
    put_branch(sink, mode, state, Some(Cond::Ne), loop_lbl); // bne loop
}

/// Emit the LDREXD/compare/STREXD retry loop for a 64-bit compare-and-swap.
fn emit_atomic_cas64(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    rd_lo: Gpr,
    rd_hi: Gpr,
    addr: Gpr,
    exp_lo: Gpr,
    exp_hi: Gpr,
    new_lo: Gpr,
    new_hi: Gpr,
    res: Gpr,
) {
    debug_assert_eq!(rd_hi.0, rd_lo.0 + 1, "ldrexd needs a consecutive pair");
    debug_assert_eq!(new_hi.0, new_lo.0 + 1, "strexd needs a consecutive pair");
    let loop_lbl = sink.get_label();
    let done_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        mode,
        asm::sync::LoadEx {
            size: asm::sync::Size::DWord,
            rt: rd_lo,
            rn: addr,
        },
    ); // ldrexd rd_lo,rd_hi,[addr]
    // Both halves must match `expected`.
    put(
        sink,
        mode,
        asm::dp::DpReg {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: rd_lo,
            rm: exp_lo,
            shift: asm::dp::Shift::NONE,
        },
    ); // cmp rd_lo, exp_lo
    put_branch(sink, mode, state, Some(Cond::Ne), done_lbl); // bne done
    put(
        sink,
        mode,
        asm::dp::DpReg {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: rd_hi,
            rm: exp_hi,
            shift: asm::dp::Shift::NONE,
        },
    ); // cmp rd_hi, exp_hi
    put_branch(sink, mode, state, Some(Cond::Ne), done_lbl); // bne done
    put(
        sink,
        mode,
        asm::sync::StoreEx {
            size: asm::sync::Size::DWord,
            rd: res,
            rt: new_lo,
            rn: addr,
        },
    ); // strexd res,new_lo,new_hi
    put(
        sink,
        mode,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: res,
            imm: 0,
        },
    ); // cmp res, #0
    put_branch(sink, mode, state, Some(Cond::Ne), loop_lbl); // bne loop
    sink.bind_label(done_lbl, state.ctrl_plane_mut());
}

/// Emit the LDREXD/STREXD retry loop for a 64-bit atomic store. The load is
/// required to arm the exclusive monitor; its result is discarded.
fn emit_atomic_store64(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    state: &mut EmitState,
    addr: Gpr,
    src_lo: Gpr,
    src_hi: Gpr,
    scratch_lo: Gpr,
    scratch_hi: Gpr,
    res: Gpr,
) {
    debug_assert_eq!(
        scratch_hi.0,
        scratch_lo.0 + 1,
        "ldrexd needs a consecutive pair"
    );
    debug_assert_eq!(src_hi.0, src_lo.0 + 1, "strexd needs a consecutive pair");
    let loop_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        mode,
        asm::sync::LoadEx {
            size: asm::sync::Size::DWord,
            rt: scratch_lo,
            rn: addr,
        },
    ); // ldrexd scratch,[addr]
    put(
        sink,
        mode,
        asm::sync::StoreEx {
            size: asm::sync::Size::DWord,
            rd: res,
            rt: src_lo,
            rn: addr,
        },
    ); // strexd res, src,[addr]
    put(
        sink,
        mode,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: res,
            imm: 0,
        },
    ); // cmp res, #0
    put_branch(sink, mode, state, Some(Cond::Ne), loop_lbl); // bne loop
}

enum LoadStore {
    Load(LoadKind),
    Store(StoreKind),
}

fn emit_load_store(
    sink: &mut MachBuffers<Inst>,
    mode: asm::Mode,
    rt: Gpr,
    mem: &AMode,
    state: &EmitState,
    op: LoadStore,
) {
    use asm::mem::{HalfImm, HalfOp, LdrImm, LdrReg, StrImm, StrReg};
    match mem.resolve(state) {
        ResolvedAMode::Imm { base, offset } => {
            // Sub-word signed loads and halfword accesses have a narrower
            // offset range than word and byte ones.
            let wide = matches!(
                op,
                LoadStore::Load(LoadKind::Word | LoadKind::UByte)
                    | LoadStore::Store(StoreKind::Word | StoreKind::Byte)
            );
            let (rn, offset) =
                legalize_offset(sink, mode, machreg_to_gpr(base), offset, |offset| {
                    if wide {
                        asm::mem::ldr_offset_encodable(offset, mode)
                    } else {
                        asm::mem::half_offset_encodable(offset, mode)
                    }
                });
            let half = |op| HalfImm { op, rt, rn, offset };
            match op {
                LoadStore::Load(LoadKind::Word) => put(
                    sink,
                    mode,
                    LdrImm {
                        byte: false,
                        rt,
                        rn,
                        offset,
                    },
                ),
                LoadStore::Load(LoadKind::UByte) => put(
                    sink,
                    mode,
                    LdrImm {
                        byte: true,
                        rt,
                        rn,
                        offset,
                    },
                ),
                LoadStore::Load(LoadKind::SByte) => put(sink, mode, half(HalfOp::Ldrsb)),
                LoadStore::Load(LoadKind::UHalf) => put(sink, mode, half(HalfOp::Ldrh)),
                LoadStore::Load(LoadKind::SHalf) => put(sink, mode, half(HalfOp::Ldrsh)),
                LoadStore::Store(StoreKind::Word) => put(
                    sink,
                    mode,
                    StrImm {
                        byte: false,
                        rt,
                        rn,
                        offset,
                    },
                ),
                LoadStore::Store(StoreKind::Byte) => put(
                    sink,
                    mode,
                    StrImm {
                        byte: true,
                        rt,
                        rn,
                        offset,
                    },
                ),
                LoadStore::Store(StoreKind::Half) => put(sink, mode, half(HalfOp::Strh)),
            }
        }
        ResolvedAMode::Reg { base, index } => {
            let rn = machreg_to_gpr(base);
            let rm = machreg_to_gpr(index);
            match op {
                LoadStore::Load(LoadKind::Word) => put(
                    sink,
                    mode,
                    LdrReg {
                        byte: false,
                        rt,
                        rn,
                        rm,
                        shift: 0,
                    },
                ),
                LoadStore::Load(LoadKind::UByte) => put(
                    sink,
                    mode,
                    LdrReg {
                        byte: true,
                        rt,
                        rn,
                        rm,
                        shift: 0,
                    },
                ),
                LoadStore::Store(StoreKind::Word) => put(
                    sink,
                    mode,
                    StrReg {
                        byte: false,
                        rt,
                        rn,
                        rm,
                        shift: 0,
                    },
                ),
                LoadStore::Store(StoreKind::Byte) => put(
                    sink,
                    mode,
                    StrReg {
                        byte: true,
                        rt,
                        rn,
                        rm,
                        shift: 0,
                    },
                ),
                _ => unimplemented!("arm32: register-offset sub-word access not yet implemented"),
            }
        }
    }
}
