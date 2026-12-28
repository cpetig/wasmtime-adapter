//! DWARF call frame information for 32-bit Arm.
//!
//! This is for debuggers (`.debug_frame`). Exceptions are unwound with the tables
//! of the Arm EHABI instead, see `isa/unwind/arm_ehabi.rs`.

use crate::isa::arm32::inst::regs;
use crate::isa::unwind::systemv::RegisterMappingError;
use crate::machinst::{Reg, RegClass};
use gimli::{Encoding, Format, Register, write::CommonInformationEntry};

/// Creates a new arm32 common information entry (CIE).
pub fn create_cie() -> CommonInformationEntry {
    use gimli::write::CallFrameInstruction;

    let mut entry = CommonInformationEntry::new(
        Encoding {
            address_size: 4,
            format: Format::Dwarf32,
            version: 1,
        },
        2,  // Code alignment factor: the size of the smallest Thumb instruction
        -4, // Data alignment factor
        Register(hw_enc(regs::link_reg())),
    );

    // Every frame will start with the call frame address (CFA) at SP
    let sp = Register(hw_enc(regs::stack_reg()));
    entry.add_instruction(CallFrameInstruction::Cfa(sp, 0));

    entry
}

fn hw_enc(reg: Reg) -> u16 {
    reg.to_real_reg().unwrap().hw_enc().into()
}

/// Map Cranelift registers to their corresponding Gimli registers.
///
/// See <https://github.com/ARM-software/abi-aa/blob/main/aadwarf32/aadwarf32.rst#dwarf-register-names>.
pub fn map_reg(reg: Reg) -> Result<Register, RegisterMappingError> {
    match reg.class() {
        RegClass::Int => Ok(Register(hw_enc(reg))),
        // d0-d31
        RegClass::Float => Ok(Register(256 + hw_enc(reg))),
        RegClass::Vector => Err(RegisterMappingError::UnsupportedRegisterBank("Vector")),
    }
}

pub(crate) struct RegisterMapper {
    /// Whether this is for Thumb code, which has another frame pointer.
    pub(crate) thumb: bool,
}

impl crate::isa::unwind::systemv::RegisterMapper<Reg> for RegisterMapper {
    fn map(&self, reg: Reg) -> Result<u16, RegisterMappingError> {
        Ok(map_reg(reg)?.0)
    }
    fn fp(&self) -> Option<u16> {
        Some(regs::fp_enc(self.thumb).into())
    }
    fn lr(&self) -> Option<u16> {
        Some(hw_enc(regs::link_reg()))
    }
    fn lr_offset(&self) -> Option<u32> {
        Some(4)
    }
    fn frame_move_lr_and_offset(&self) -> Option<(u16, i32)> {
        Some((self.lr()?, self.lr_offset()? as i32))
    }
    fn frame_record_size(&self) -> Option<u32> {
        // The same `push` can store other registers below `{fp, lr}`.
        Some(8)
    }
}
