//! The A32 "modified immediate" constant encoding.

/// Decode a 12-bit A32 modified immediate (`rot:imm8`) to its value.
pub fn decode_modified_imm(enc: u32) -> u32 {
    let rot = (enc >> 8) & 0xf;
    let imm8 = enc & 0xff;
    imm8.rotate_right(2 * rot)
}

/// Encode `val` as an A32 modified immediate: an 8-bit value rotated right by
/// an even amount. Returns the 12-bit field (`rot << 8 | imm8`) if `val` is
/// representable.
pub fn encode_modified_imm(val: u32) -> Option<u32> {
    if val <= 0xff {
        return Some(val);
    }
    for rot in 1..16u32 {
        // The immediate is `imm8` rotated right by `2 * rot`; to recover imm8
        // we rotate `val` left by the same amount.
        let rotated = val.rotate_left(2 * rot);
        if rotated <= 0xff {
            return Some((rot << 8) | rotated);
        }
    }
    None
}
