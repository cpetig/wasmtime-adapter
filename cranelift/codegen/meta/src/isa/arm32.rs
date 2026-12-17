use crate::cdsl::isa::TargetIsa;
use crate::cdsl::settings::SettingGroupBuilder;

pub(crate) fn define() -> TargetIsa {
    let mut settings = SettingGroupBuilder::new("arm32");

    settings.add_bool(
        "has_neon",
        "Has Advanced SIMD (NEON) support; does not have an effect on code \
         generation by itself yet, reserved for future use.",
        "",
        false,
    );

    settings.add_bool(
        "has_idiv",
        "Has hardware integer divide (the `sdiv`/`udiv` instructions, present \
         on ARMv7-R/M and ARMv7VE); when disabled, division must go through a \
         runtime library call.",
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

    settings.add_bool(
        "has_fp64",
        "Has double-precision floating-point data-processing instructions; \
         disable for single-precision-only FPUs such as the Cortex-M4F's \
         FPv4-SP-D16. When disabled f64 values are still held in D registers, \
         but f64 arithmetic is unsupported in the backend; embedders must \
         lower it to calls (Wasmtime does).",
        "",
        true,
    );

    TargetIsa::new("arm32", settings.build())
}
