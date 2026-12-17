use crate::cdsl::isa::TargetIsa;
use crate::cdsl::settings::SettingGroupBuilder;

pub(crate) fn define() -> TargetIsa {
    let mut settings = SettingGroupBuilder::new("arm32");

    settings.add_bool(
        "has_idiv",
        "Has hardware integer divide (the `sdiv`/`udiv` instructions, present \
         on ARMv7-R/M, ARMv7VE and ARMv8); when disabled, division is an \
         inline shift-subtract loop.",
        "",
        false,
    );

    settings.add_bool(
        "thumb_mode",
        "Emit Thumb-2 (T32) instead of A32 code. Implied by `thumb*` target \
         triples, which Cortex-M requires. Functions are called through \
         addresses with bit 0 set.",
        "",
        false,
    );

    TargetIsa::new("arm32", settings.build())
}
