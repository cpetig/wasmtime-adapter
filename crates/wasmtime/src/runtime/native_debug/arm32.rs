//! Debug images for 32-bit Arm.
//!
//! Wasmtime writes its compiled code for 32-bit Arm to a 64-bit ELF file that
//! pretends to be for riscv64 (see `EF_WASMTIME_ARM32`). Debuggers want a real
//! 32-bit Arm file, so this creates one with the code, the symbols and the DWARF
//! sections.

use crate::prelude::*;
use object::elf::*;
use object::read::elf::ElfFile64;
use object::{NativeEndian, Object, ObjectSection, ObjectSymbol, SymbolKind};
use wasmtime_environ::obj;

const HEADER_SIZE: u32 = 52;
const PROGRAM_HEADER_SIZE: u32 = 32;
const SECTION_HEADER_SIZE: u32 = 40;
const SYMBOL_SIZE: u32 = 16;

/// The index of `.text`, which is the first section after the null section.
const TEXT_INDEX: u16 = 1;

/// Whether `bytes` is an artifact with code for 32-bit Arm.
pub(super) fn is_arm32_artifact(bytes: &[u8]) -> bool {
    file_flags(bytes).is_some_and(|flags| flags & obj::EF_WASMTIME_ARM32.0 != 0)
}

fn file_flags(bytes: &[u8]) -> Option<u32> {
    let file = ElfFile64::<NativeEndian>::parse(bytes).ok()?;
    Some(file.elf_header().e_flags.get(NativeEndian).0)
}

struct Section {
    name: &'static [u8],
    kind: u32,
    flags: u32,
    address: u32,
    link: u32,
    info: u32,
    align: u32,
    entry_size: u32,
    data: Vec<u8>,
}

impl Section {
    fn new(name: &'static [u8], kind: SectionType, data: Vec<u8>) -> Section {
        Section {
            name,
            kind: kind.0,
            flags: 0,
            address: 0,
            link: 0,
            info: 0,
            align: 1,
            entry_size: 0,
            data,
        }
    }
}

/// Creates the image from an artifact with DWARF sections that are relocated
/// already. The code was loaded at `text_address`.
pub(super) fn create_image(bytes: &[u8], text_address: u32) -> Result<Vec<u8>> {
    let thumb = file_flags(bytes).unwrap_or(0) & obj::EF_WASMTIME_ARM32_THUMB.0 != 0;
    let file = ElfFile64::<NativeEndian>::parse(bytes).map_err(obj::ObjectCrateErrorWrapper)?;

    let mut text = Vec::new();
    let mut dwarf = Vec::new();
    for section in file.sections() {
        let name = section.name().map_err(obj::ObjectCrateErrorWrapper)?;
        let data = || section.data().map_err(obj::ObjectCrateErrorWrapper);
        if name == ".text" {
            text = data()?.to_vec();
        } else if let Some(name) = DWARF_SECTIONS.iter().find(|n| **n == name) {
            dwarf.push(Section::new(
                name.as_bytes(),
                SHT_PROGBITS,
                data()?.to_vec(),
            ));
        }
    }

    // A "mapping symbol" at the start of the code tells whether it is A32 or
    // Thumb code. Debuggers need this to set breakpoints.
    let mut strings = b"\0".to_vec();
    let mut symbols = vec![0; SYMBOL_SIZE as usize];
    let mut add_symbol = |name: &[u8], value: u32, size: u32, kind: SymbolType| {
        let name_offset = strings.len() as u32;
        strings.extend_from_slice(name);
        strings.push(0);
        push_u32s(&mut symbols, &[name_offset, value, size]);
        // `STB_LOCAL` is zero.
        symbols.extend_from_slice(&[kind.0, 0]);
        push_u16s(&mut symbols, &[TEXT_INDEX]);
    };
    let mapping_symbol: &[u8] = if thumb { b"$t" } else { b"$a" };
    add_symbol(mapping_symbol, text_address, 0, STT_NOTYPE);
    for symbol in file.symbols().filter(|s| s.kind() == SymbolKind::Text) {
        let name = symbol.name_bytes().map_err(obj::ObjectCrateErrorWrapper)?;
        let address = text_address + u32::try_from(symbol.address())?;
        let size = u32::try_from(symbol.size())?;
        add_symbol(name, address | u32::from(thumb), size, STT_FUNC);
    }

    let mut sections = vec![Section {
        flags: u32::try_from((SHF_ALLOC | SHF_EXECINSTR).0)?,
        address: text_address,
        align: 4,
        ..Section::new(b".text", SHT_PROGBITS, text)
    }];
    sections.append(&mut dwarf);
    sections.push(Section {
        // The string table is the next section. Section 0 isn't in the list.
        link: sections.len() as u32 + 2,
        // All symbols are local.
        info: symbols.len() as u32 / SYMBOL_SIZE,
        align: 4,
        entry_size: SYMBOL_SIZE,
        ..Section::new(b".symtab", SHT_SYMTAB, symbols)
    });
    sections.push(Section::new(b".strtab", SHT_STRTAB, strings));

    let mut section_names = b"\0.shstrtab\0".to_vec();
    let mut section_headers = vec![0; SECTION_HEADER_SIZE as usize];
    let mut body = Vec::new();
    let mut text_range = (0, 0);
    let mut add_section = |section: &Section, name_offset: u32, body: &mut Vec<u8>| {
        body.resize(body.len().next_multiple_of(4), 0);
        let offset = HEADER_SIZE + PROGRAM_HEADER_SIZE + body.len() as u32;
        let size = section.data.len() as u32;
        body.extend_from_slice(&section.data);
        push_u32s(
            &mut section_headers,
            &[
                name_offset,
                section.kind,
                section.flags,
                section.address,
                offset,
                size,
                section.link,
                section.info,
                section.align,
                section.entry_size,
            ],
        );
        (offset, size)
    };
    for (i, section) in sections.iter().enumerate() {
        let name_offset = section_names.len() as u32;
        section_names.extend_from_slice(section.name);
        section_names.push(0);
        let range = add_section(section, name_offset, &mut body);
        if i == 0 {
            text_range = range;
        }
    }
    let section_names = Section::new(b".shstrtab", SHT_STRTAB, section_names);
    add_section(&section_names, 1, &mut body);
    body.resize(body.len().next_multiple_of(4), 0);
    let section_count = u16::try_from(sections.len())? + 2;

    let mut image = Vec::new();
    image.extend_from_slice(&ELFMAG);
    image.extend_from_slice(&[ELFCLASS32.0, native_data_encoding(), EV_CURRENT.0]);
    image.resize(16, 0);
    push_u16s(&mut image, &[ET_DYN.0, EM_ARM.0]);
    push_u32s(
        &mut image,
        &[
            EV_CURRENT.0.into(),
            0,
            HEADER_SIZE,
            HEADER_SIZE + PROGRAM_HEADER_SIZE + u32::try_from(body.len())?,
            EF_ARM_EABI_VER5.0,
        ],
    );
    push_u16s(
        &mut image,
        &[
            HEADER_SIZE as u16,
            PROGRAM_HEADER_SIZE as u16,
            1,
            SECTION_HEADER_SIZE as u16,
            section_count,
            section_count - 1,
        ],
    );
    let (offset, size) = text_range;
    push_u32s(
        &mut image,
        &[
            PT_LOAD.0,
            offset,
            text_address,
            text_address,
            size,
            size,
            (PF_R | PF_X).0,
            4,
        ],
    );
    image.append(&mut body);
    image.append(&mut section_headers);
    Ok(image)
}

/// The names of the sections that Wasmtime writes for debuggers.
const DWARF_SECTIONS: &[&str] = &[
    ".debug_abbrev",
    ".debug_addr",
    ".debug_aranges",
    ".debug_frame",
    ".debug_info",
    ".debug_line",
    ".debug_line_str",
    ".debug_loc",
    ".debug_loclists",
    ".debug_ranges",
    ".debug_rnglists",
    ".debug_str",
    ".debug_str_offsets",
];

fn native_data_encoding() -> u8 {
    if cfg!(target_endian = "big") {
        ELFDATA2MSB.0
    } else {
        ELFDATA2LSB.0
    }
}

fn push_u32s(out: &mut Vec<u8>, values: &[u32]) {
    out.extend(values.iter().flat_map(|v| v.to_ne_bytes()));
}

fn push_u16s(out: &mut Vec<u8>, values: &[u16]) {
    out.extend(values.iter().flat_map(|v| v.to_ne_bytes()));
}

#[cfg(all(test, feature = "cranelift", feature = "wat"))]
mod tests {
    use super::*;
    use crate::runtime::native_debug::create_gdbjit_image;
    use crate::{Config, Engine};
    use object::Architecture;

    const TEXT_ADDRESS: usize = 0x10_0000;

    /// Returns `None` if this build has no compiler for 32-bit Arm.
    fn image(target: &str) -> Result<Option<Vec<u8>>> {
        let mut config = Config::new();
        config.debug_info(true);
        if config.target(target).is_err() {
            return Ok(None);
        }
        let Ok(engine) = Engine::new(&config) else {
            return Ok(None);
        };
        let artifact = engine.precompile_module(
            br#"(module
                (func $callee (import "" ""))
                (func (export "a") (call $callee))
                (func (export "b") (call $callee) (call $callee)))"#,
        )?;
        let text = core::ptr::without_provenance(TEXT_ADDRESS);
        Ok(Some(create_gdbjit_image(artifact, (text, 0))?))
    }

    fn check(target: &str, mapping_symbol: &str, thumb_bit: u64) -> Result<()> {
        let Some(image) = image(target)? else {
            return Ok(());
        };
        let file = object::File::parse(&image[..])?;
        assert_eq!(file.architecture(), Architecture::Arm);
        assert!(!file.is_64());

        let text = file.section_by_name(".text").unwrap();
        assert_eq!(text.address(), TEXT_ADDRESS as u64);
        for name in [".debug_info", ".debug_abbrev", ".debug_frame"] {
            assert!(!file.section_by_name(name).unwrap().data()?.is_empty());
        }

        let mapping = file.symbol_by_name(mapping_symbol).unwrap();
        assert_eq!(mapping.address(), TEXT_ADDRESS as u64);
        let functions = file.symbols().filter(|s| s.kind() == SymbolKind::Text);
        let addresses = functions.map(|s| s.address()).collect::<Vec<_>>();
        assert!(addresses.len() >= 2);

        // A frame description starts with its length, the offset of the CIE and
        // the function's address, which never has the Thumb bit.
        let frames = file.section_by_name(".debug_frame").unwrap().data()?;
        let word = |i: usize| u32::from_ne_bytes(frames[i..][..4].try_into().unwrap());
        let fde = 4 + word(0) as usize;
        let start = u64::from(word(fde + 8));
        assert!(addresses.iter().all(|a| a & 1 == thumb_bit));
        assert!(addresses.contains(&(start | thumb_bit)), "{start:#x}");
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a32_image() -> Result<()> {
        check("armv7-unknown-linux-gnueabihf", "$a", 0)
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn thumb_image() -> Result<()> {
        check("thumbv7em-none-eabihf", "$t", 1)
    }
}
