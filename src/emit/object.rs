use std::collections::HashMap;

use crate::x86::encode::{Reloc, RelocKind};

use super::debug_info::{DebugFields, DebugInfo, DebugTarget, debug_info};
use super::elf::{
    ELFCLASS64, ELFDATA2LSB, EM_X86_64, ET_REL, EV_CURRENT, Elf64Ehdr, Elf64Shdr, R_X86_64_32,
    R_X86_64_32S, R_X86_64_64, R_X86_64_PC32, R_X86_64_PLT32, RelocationTable, SHF_ALLOC,
    SHF_EXECINSTR, SHF_INFO_LINK, SHF_WRITE, SHT_NOBITS, SHT_NULL, SHT_PROGBITS, SHT_RELA,
    SHT_STRTAB, SHT_SYMTAB, StringTable, SymbolTable,
};
use super::lines::{SourceMap, debug_line};
use super::unwind::{UnwindStep, eh_frame};
use crate::emit::align::FETCH_LINE;
use crate::ir::source::{Line, ModuleSource};

fn reloc_kind_to_elf(kind: &RelocKind) -> u32 {
    match kind {
        RelocKind::PLT32 => R_X86_64_PLT32,
        RelocKind::PC32 => R_X86_64_PC32,
        RelocKind::Abs64 => R_X86_64_64,
        RelocKind::Abs32S => R_X86_64_32S,
        RelocKind::Abs32 => R_X86_64_32,
    }
}

// ── Public types ──────────────────────────────────────────────────────────────

pub struct FunctionInfo {
    pub name: String,
    pub offset: usize,
    pub size: usize,
    /// How to leave the function from each of its instructions. None when nobody knows, and
    /// a debugger then finds no caller.
    pub unwind: Option<Vec<UnwindStep>>,
    /// Which source line each part of the function is for.
    pub source: SourceMap,
}

pub struct GlobalInfo {
    pub name: String,
    pub size: usize,
    pub align: usize,
    /// `None` -> .bss (zero-initialized), `Some(bytes)` -> .data (initialized)
    pub init: Option<Vec<u8>>,
}

#[derive(Default)]
pub struct ObjectFile {
    /// .text section content
    pub code: Vec<u8>,
    /// Relocations from the encoder
    pub relocations: Vec<Reloc>,
    pub functions: Vec<FunctionInfo>,
    /// Names the code refers to. Those that nothing here defines are for the linker.
    pub externals: Vec<String>,
    /// Global variable definitions
    pub globals: Vec<GlobalInfo>,
    /// Read-only data (.rodata) entries (e.g. string literals)
    pub rodata: Vec<GlobalInfo>,
    /// What it was compiled from. With it, the object has debug sections.
    pub module_source: Option<ModuleSource>,
}

const ELF64_EHDR_SIZE: usize = 64;
const ELF64_SHDR_SIZE: u16 = 64;

// ── Alignment helpers ─────────────────────────────────────────────────────────

fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    let new_len = align_up(buf.len(), align);
    buf.resize(new_len, 0);
}

// ── Sections ─────────────────────────────────────────────────────────────────

struct Section {
    name: &'static str,
    header: Elf64Shdr,
    /// Empty for `.bss`, whose header alone gives its size.
    content: Vec<u8>,
}

/// The sections of the file, each known by its index in the section header table.
struct Sections(Vec<Section>);

impl Sections {
    /// Section 0 is reserved and has a header of zeros.
    fn new() -> Self {
        let mut sections = Sections(Vec::new());
        sections.add("", SHT_NULL, 0, 0, Vec::new());
        sections
    }

    fn add(
        &mut self,
        name: &'static str,
        sh_type: u32,
        sh_flags: u64,
        align: usize,
        content: Vec<u8>,
    ) -> u16 {
        let header = Elf64Shdr {
            sh_name: 0,
            sh_type,
            sh_flags,
            sh_addr: 0,
            sh_offset: 0,
            sh_size: content.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: align as u64,
            sh_entsize: 0,
        };
        self.0.push(Section {
            name,
            header,
            content,
        });
        (self.0.len() - 1) as u16
    }

    fn header(&mut self, section: u16) -> &mut Elf64Shdr {
        &mut self.0[section as usize].header
    }

    /// Adds the relocations of section `of`, unless there are none.
    fn add_relocations(
        &mut self,
        name: &'static str,
        of: u16,
        symtab: u16,
        table: &RelocationTable,
    ) {
        if table.is_empty() {
            return;
        }
        let section = self.add(name, SHT_RELA, SHF_INFO_LINK, 8, table.to_bytes());
        let header = self.header(section);
        header.sh_link = symtab.into();
        header.sh_info = of.into();
        header.sh_entsize = 24;
    }

    /// Lays the file out: the ELF header, every section, the section headers.
    fn into_file(mut self) -> Vec<u8> {
        let shstrndx = self.add(".shstrtab", SHT_STRTAB, 0, 1, Vec::new());
        let mut names = StringTable::new();
        for section in &mut self.0[1..] {
            section.header.sh_name = names.add(section.name);
        }
        self.header(shstrndx).sh_size = names.to_bytes().len() as u64;
        self.0[shstrndx as usize].content = names.to_bytes().to_vec();

        let mut buf: Vec<u8> = vec![0; ELF64_EHDR_SIZE];
        for Section {
            header, content, ..
        } in &mut self.0[1..]
        {
            pad_to(&mut buf, header.sh_addralign as usize);
            header.sh_offset = buf.len() as u64;
            buf.extend_from_slice(content);
        }
        pad_to(&mut buf, 8);
        let ehdr = elf_header(buf.len() as u64, self.0.len() as u16, shstrndx);
        for section in &self.0 {
            buf.extend_from_slice(&section.header.to_bytes());
        }
        buf[..ELF64_EHDR_SIZE].copy_from_slice(&ehdr.to_bytes());
        buf
    }
}

fn elf_header(e_shoff: u64, e_shnum: u16, e_shstrndx: u16) -> Elf64Ehdr {
    let mut e_ident = [0u8; 16];
    e_ident[..4].copy_from_slice(b"\x7fELF");
    e_ident[4] = ELFCLASS64;
    e_ident[5] = ELFDATA2LSB;
    e_ident[6] = EV_CURRENT as u8;
    Elf64Ehdr {
        e_ident,
        e_type: ET_REL,
        e_machine: EM_X86_64,
        e_version: EV_CURRENT,
        e_entry: 0,
        e_phoff: 0,
        e_shoff,
        e_flags: 0,
        e_ehsize: ELF64_EHDR_SIZE as u16,
        e_phentsize: 0,
        e_phnum: 0,
        e_shentsize: ELF64_SHDR_SIZE,
        e_shnum,
        e_shstrndx,
    }
}

// ── Data ─────────────────────────────────────────────────────────────────────

/// Globals placed one after another in a section of their own.
struct Placed<'a> {
    globals: Vec<(&'a GlobalInfo, usize)>,
    size: usize,
    align: usize,
}

impl<'a> Placed<'a> {
    fn new(globals: impl Iterator<Item = &'a GlobalInfo>) -> Self {
        let mut placed = Placed {
            globals: Vec::new(),
            size: 0,
            align: 1,
        };
        for global in globals {
            let offset = align_up(placed.size, global.align.max(1));
            placed.globals.push((global, offset));
            placed.size = offset + global.size;
            placed.align = placed.align.max(global.align);
        }
        placed
    }

    /// The initial bytes of every global, with zeros where one gives fewer than its
    /// size.
    fn content(&self) -> Vec<u8> {
        let mut content = vec![0; self.size];
        for &(global, offset) in &self.globals {
            let init = global.init.as_ref().expect("a global with initial bytes");
            content[offset..offset + init.len()].copy_from_slice(init);
        }
        content
    }

    /// Adds the section, unless nothing is in it. `.bss` has a size and no bytes.
    fn add_to(&self, sections: &mut Sections, name: &'static str, flags: u64) -> Option<u16> {
        if self.globals.is_empty() {
            return None;
        }
        let flags = SHF_ALLOC | flags;
        if self.globals[0].0.init.is_some() {
            return Some(sections.add(name, SHT_PROGBITS, flags, self.align, self.content()));
        }
        let section = sections.add(name, SHT_NOBITS, flags, self.align, Vec::new());
        sections.header(section).sh_size = self.size as u64;
        Some(section)
    }
}

// ── ObjectFile impl ───────────────────────────────────────────────────────────

/// The symbol table's index of each name a relocation can refer to.
type SymbolIndices<'a> = HashMap<&'a str, u32>;

/// The symbol of `.text`, the first after the null symbol.
const TEXT_SYMBOL: u32 = 1;

/// The debug sections by index, and what the linker fills in in two of them.
struct DebugSections {
    info: u16,
    abbrev: u16,
    line: u16,
    ranges: u16,
    info_fields: DebugFields,
    line_fields: DebugFields,
}

impl DebugSections {
    fn relocations(&self, fields: &DebugFields, indices: &SymbolIndices<'_>) -> RelocationTable {
        let mut table = RelocationTable::new();
        for (at, target, offset) in fields {
            let (symbol, kind) = match target {
                DebugTarget::Text => (TEXT_SYMBOL, R_X86_64_64),
                DebugTarget::Abbrev => (TEXT_SYMBOL + 1, R_X86_64_32),
                DebugTarget::Line => (TEXT_SYMBOL + 2, R_X86_64_32),
                DebugTarget::Ranges => (TEXT_SYMBOL + 3, R_X86_64_32),
                DebugTarget::Global(name) => (indices[name.as_str()], R_X86_64_64),
            };
            table.add(*at as u64, symbol, kind, *offset as i64);
        }
        table
    }
}

impl ObjectFile {
    /// Puts what `other` defines behind what is here. A constant both have
    /// is kept once.
    pub fn append(&mut self, other: ObjectFile) {
        // Every function starts on a `FETCH_LINE` boundary, which loop placement counts
        // from (`emit::align`). How far a loop is from one is then up to its function, and
        // not to the length of everything in front of it. `docs/MEASURED.md` has what
        // that is worth.
        const FUNC_ALIGN: usize = FETCH_LINE;
        self.code
            .resize(self.code.len().next_multiple_of(FUNC_ALIGN), 0x90);
        let base = self.code.len();
        self.code.extend(other.code);
        self.relocations
            .extend(other.relocations.into_iter().map(|reloc| Reloc {
                offset: reloc.offset + base,
                ..reloc
            }));
        self.functions
            .extend(other.functions.into_iter().map(|func| FunctionInfo {
                offset: func.offset + base,
                ..func
            }));
        self.globals.extend(other.globals);
        for constant in other.rodata {
            if !self.rodata.iter().any(|known| known.name == constant.name) {
                self.rodata.push(constant);
            }
        }
        for name in other.externals {
            if !self.externals.contains(&name) {
                self.externals.push(name);
            }
        }
    }

    /// Adds a function that is machine code already, such as one written in assembly. It
    /// has no frame, no unwind table and nothing around it, not even a return.
    pub fn append_code(&mut self, name: &str, code: Vec<u8>, relocations: Vec<Reloc>, line: Line) {
        let mut externals: Vec<String> = Vec::new();
        for reloc in &relocations {
            if !externals.contains(&reloc.symbol) {
                externals.push(reloc.symbol.clone());
            }
        }
        let mut source = SourceMap::default();
        source.source.header.line = line;
        self.append(ObjectFile {
            functions: vec![FunctionInfo {
                name: name.to_string(),
                offset: 0,
                size: code.len(),
                unwind: None,
                source,
            }],
            code,
            relocations,
            externals,
            ..Default::default()
        });
    }

    pub fn finalize(&self) -> Vec<u8> {
        let mut sections = Sections::new();
        let text = sections.add(
            ".text",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            super::align::FETCH_LINE,
            self.code.clone(),
        );
        let rodata = Placed::new(self.rodata.iter());
        let data = Placed::new(self.globals.iter().filter(|g| g.init.is_some()));
        let bss = Placed::new(self.globals.iter().filter(|g| g.init.is_none()));
        let placed = [
            (rodata.add_to(&mut sections, ".rodata", 0), rodata),
            (data.add_to(&mut sections, ".data", SHF_WRITE), data),
            (bss.add_to(&mut sections, ".bss", SHF_WRITE), bss),
        ];
        let unwind = eh_frame(&self.functions);
        let eh_frame = sections.add(".eh_frame", SHT_PROGBITS, SHF_ALLOC, 8, unwind.bytes);

        let debug = self
            .module_source
            .as_ref()
            .map(|s| self.add_debug(s, &mut sections));

        let mut names = StringTable::new();
        let (symbols, indices) = self.symbols(text, &placed, debug.as_ref(), &mut names);
        let strtab = sections.add(".strtab", SHT_STRTAB, 0, 1, names.to_bytes().to_vec());
        let symtab = sections.add(".symtab", SHT_SYMTAB, 0, 8, symbols.to_bytes());
        let header = sections.header(symtab);
        header.sh_link = strtab.into();
        header.sh_info = symbols.sh_info();
        header.sh_entsize = 24;

        let code = self.code_relocations(&indices);
        sections.add_relocations(".rela.text", text, symtab, &code);
        let mut functions = RelocationTable::new();
        for (field, function) in unwind.addresses {
            functions.add(field as u64, TEXT_SYMBOL, R_X86_64_PC32, function as i64);
        }
        sections.add_relocations(".rela.eh_frame", eh_frame, symtab, &functions);

        if let Some(debug) = &debug {
            for (name, section, fields) in [
                (".rela.debug_info", debug.info, &debug.info_fields),
                (".rela.debug_line", debug.line, &debug.line_fields),
            ] {
                sections.add_relocations(
                    name,
                    section,
                    symtab,
                    &debug.relocations(fields, &indices),
                );
            }
        }

        // Says the code needs no executable stack.
        sections.add(".note.GNU-stack", SHT_PROGBITS, 0, 1, Vec::new());
        sections.into_file()
    }

    fn add_debug(&self, source: &ModuleSource, sections: &mut Sections) -> DebugSections {
        let mut add = |name, bytes| sections.add(name, SHT_PROGBITS, 0, 1, bytes);
        let DebugInfo {
            info,
            ranges,
            abbrev,
        } = debug_info(source, &self.functions, self.code.len());
        let line = debug_line(source, &self.functions);
        DebugSections {
            info: add(".debug_info", info.bytes),
            abbrev: add(".debug_abbrev", abbrev),
            line: add(".debug_line", line.bytes),
            ranges: add(".debug_rnglists", ranges),
            info_fields: info.fields,
            line_fields: line.fields,
        }
    }

    fn symbols<'a>(
        &'a self,
        text: u16,
        placed: &[(Option<u16>, Placed<'a>)],
        debug: Option<&DebugSections>,
        names: &mut StringTable,
    ) -> (SymbolTable, SymbolIndices<'a>) {
        let mut symtab = SymbolTable::new();
        let mut indices = SymbolIndices::new();
        symtab.add_section(text);
        // Right behind `.text`, where `DebugSections::relocations` expects them.
        if let Some(debug) = debug {
            symtab.add_section(debug.abbrev);
            symtab.add_section(debug.line);
            symtab.add_section(debug.ranges);
        }
        for section in placed.iter().filter_map(|&(section, _)| section) {
            symtab.add_section(section);
        }
        let [(rodata_section, rodata), writable @ ..] = placed else {
            unreachable!("the read-only data comes first");
        };
        for &(global, offset) in &rodata.globals {
            let section = rodata_section.expect("a section that holds something exists");
            let (offset, size) = (offset as u64, global.size as u64);
            let index = symtab.add_local_object(names.add(&global.name), section, offset, size);
            indices.insert(&global.name, index);
        }
        for func in &self.functions {
            let (offset, size) = (func.offset as u64, func.size as u64);
            indices.insert(&func.name, symtab.len() as u32);
            symtab.add_function(names.add(&func.name), text, offset, size);
        }
        for (section, placed) in writable {
            for &(global, offset) in &placed.globals {
                let section = section.expect("a section that holds something exists");
                let (offset, size) = (offset as u64, global.size as u64);
                indices.insert(&global.name, symtab.len() as u32);
                symtab.add_object(names.add(&global.name), section, offset, size);
            }
        }
        for name in &self.externals {
            if !indices.contains_key(name.as_str()) {
                indices.insert(name, symtab.len() as u32);
                symtab.add_external(names.add(name));
            }
        }
        (symtab, indices)
    }

    fn code_relocations(&self, indices: &SymbolIndices<'_>) -> RelocationTable {
        let mut table = RelocationTable::new();
        for reloc in &self.relocations {
            let symbol = *indices
                .get(reloc.symbol.as_str())
                .unwrap_or_else(|| panic!("a relocation names `{}`, no symbol", reloc.symbol));
            let kind = reloc_kind_to_elf(&reloc.kind);
            table.add(reloc.offset as u64, symbol, kind, reloc.addend);
        }
        table
    }

    pub fn write_to(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.finalize())
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::process::Command;

    use crate::test_utils::has_tool;
    use crate::x86::encode::{Reloc, RelocKind};

    use super::*;

    fn simple_add_obj() -> ObjectFile {
        // mov rax, rdi; add rax, rsi; ret
        let code = vec![0x48, 0x89, 0xf8, 0x48, 0x01, 0xf0, 0xc3];
        let size = code.len();
        ObjectFile {
            code,
            relocations: vec![],
            functions: vec![FunctionInfo {
                name: "add_two".into(),
                offset: 0,
                size,
                unwind: Some(vec![]),
                source: SourceMap::default(),
            }],
            externals: vec![],
            globals: vec![],
            rodata: vec![],
            module_source: None,
        }
    }

    #[test]
    fn elf_magic_bytes() {
        let obj = simple_add_obj();
        let bytes = obj.finalize();
        assert_eq!(&bytes[0..4], b"\x7fELF", "ELF magic mismatch");
        assert_eq!(bytes[4], 2, "ELFCLASS64");
        assert_eq!(bytes[5], 1, "ELFDATA2LSB");
    }

    #[test]
    fn elf_section_count() {
        let obj = simple_add_obj();
        let bytes = obj.finalize();
        // e_shnum is at offset 60 (2 bytes LE)
        let e_shnum = u16::from_le_bytes([bytes[60], bytes[61]]);
        // null, .text, .eh_frame, .strtab, .symtab, .rela.eh_frame, .note.GNU-stack,
        // .shstrtab: no globals and no relocations in the code.
        assert_eq!(e_shnum, 8);
    }

    #[test]
    fn elf_machine_and_type() {
        let obj = simple_add_obj();
        let bytes = obj.finalize();
        let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
        let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
        assert_eq!(e_type, ET_REL, "e_type should be ET_REL");
        assert_eq!(e_machine, EM_X86_64, "e_machine should be EM_X86_64");
    }

    #[test]
    fn readelf_header() {
        if !has_tool("readelf") {
            return;
        }
        let obj = simple_add_obj();
        let tmp = std::env::temp_dir().join("blitz_test_elf.o");
        obj.write_to(&tmp).expect("write failed");

        let out = Command::new("readelf")
            .args(["-h", tmp.to_str().unwrap()])
            .output()
            .expect("readelf failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "readelf -h failed:\n{stdout}");
        assert!(stdout.contains("ELF64"), "expected ELF64 in readelf output");
        assert!(
            stdout.contains("X86-64"),
            "expected X86-64 in readelf output"
        );
        assert!(
            stdout.contains("REL"),
            "expected REL type in readelf output"
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn readelf_sections() {
        if !has_tool("readelf") {
            return;
        }
        let obj = simple_add_obj();
        let tmp = std::env::temp_dir().join("blitz_test_elf_sections.o");
        obj.write_to(&tmp).expect("write failed");

        let out = Command::new("readelf")
            .args(["-S", tmp.to_str().unwrap()])
            .output()
            .expect("readelf -S failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "readelf -S failed:\n{stdout}");
        assert!(stdout.contains(".text"), "missing .text section");
        assert!(stdout.contains(".symtab"), "missing .symtab section");
        assert!(stdout.contains(".strtab"), "missing .strtab section");
        assert!(stdout.contains(".shstrtab"), "missing .shstrtab section");

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn link_and_run_with_c_main() {
        if !has_tool("cc") {
            return;
        }
        let code = vec![0x48, 0x89, 0xf8, 0x48, 0x01, 0xf0, 0xc3];
        let size = code.len();
        let obj = ObjectFile {
            code,
            relocations: vec![],
            functions: vec![FunctionInfo {
                name: "add_two".into(),
                offset: 0,
                size,
                unwind: Some(vec![]),
                source: SourceMap::default(),
            }],
            externals: vec![],
            globals: vec![],
            rodata: vec![],
            module_source: None,
        };

        let dir = std::env::temp_dir();
        let obj_path = dir.join("blitz_link_test.o");
        let main_path = dir.join("blitz_link_test_main.c");
        let bin_path = dir.join("blitz_link_test_bin");

        obj.write_to(&obj_path).expect("write .o failed");

        std::fs::write(
            &main_path,
            b"#include <stdint.h>\n\
              int64_t add_two(int64_t a, int64_t b);\n\
              int main(void) {\n\
              return (int)(add_two(3, 4) == 7 ? 0 : 1);\n\
              }\n",
        )
        .expect("write main.c failed");

        let compile = Command::new("cc")
            .args([
                main_path.to_str().unwrap(),
                obj_path.to_str().unwrap(),
                "-o",
                bin_path.to_str().unwrap(),
            ])
            .output()
            .expect("cc failed");
        assert!(
            compile.status.success(),
            "linking failed:\n{}",
            String::from_utf8_lossy(&compile.stderr)
        );

        let run = Command::new(&bin_path).output().expect("run failed");
        assert_eq!(run.status.code(), Some(0), "program returned non-zero");

        let _ = std::fs::remove_file(&obj_path);
        let _ = std::fs::remove_file(&main_path);
        let _ = std::fs::remove_file(&bin_path);
    }

    #[test]
    fn relocation_table_populated() {
        let code = vec![0xe8, 0x00, 0x00, 0x00, 0x00, 0xc3];
        let obj = ObjectFile {
            code,
            relocations: vec![Reloc {
                offset: 1,
                kind: RelocKind::PLT32,
                symbol: "printf".into(),
                addend: -4,
            }],
            functions: vec![FunctionInfo {
                name: "call_printf".into(),
                offset: 0,
                size: 6,
                unwind: Some(vec![]),
                source: SourceMap::default(),
            }],
            externals: vec!["printf".into()],
            globals: vec![],
            rodata: vec![],
            module_source: None,
        };
        let bytes = obj.finalize();
        assert_eq!(&bytes[0..4], b"\x7fELF");

        if has_tool("readelf") {
            let tmp = std::env::temp_dir().join("blitz_rela_test.o");
            obj.write_to(&tmp).expect("write failed");
            let out = Command::new("readelf")
                .args(["-r", tmp.to_str().unwrap()])
                .output()
                .expect("readelf -r");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "readelf -r failed:\n{stdout}");
            assert!(
                stdout.contains("PLT32") || stdout.contains("plt32"),
                "expected PLT32 reloc"
            );
            let _ = std::fs::remove_file(&tmp);
        }
    }
}
