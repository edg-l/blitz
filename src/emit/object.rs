use std::collections::{BTreeSet, HashMap};

use crate::x86::encode::{Reloc, RelocKind};

use super::debug_info::{DebugFields, DebugInfo, DebugSection, DebugTarget, debug_info};
use super::elf::{
    ELFCLASS64, ELFDATA2LSB, EM_X86_64, ET_REL, EV_CURRENT, Elf64Ehdr, Elf64Shdr, Elf64Sym,
    R_X86_64_32, R_X86_64_32S, R_X86_64_64, R_X86_64_DTPOFF64, R_X86_64_GOTTPOFF, R_X86_64_PC32,
    R_X86_64_PLT32, R_X86_64_REX_GOTPCRELX, R_X86_64_TLSGD, R_X86_64_TPOFF32, RelocationTable,
    SHF_ALLOC, SHF_EXECINSTR, SHF_INFO_LINK, SHF_TLS, SHF_WRITE, SHT_FINI_ARRAY, SHT_INIT_ARRAY,
    SHT_NOBITS, SHT_NOTE, SHT_NULL, SHT_PROGBITS, SHT_RELA, SHT_STRTAB, SHT_SYMTAB, STB_GLOBAL,
    STB_LOCAL, STB_WEAK, STT_FUNC, STT_NOTYPE, STT_OBJECT, STT_TLS, STV_DEFAULT, STV_HIDDEN,
    StringTable, SymbolTable,
};
use super::lines::{SourceMap, debug_line};
use super::placement::{Contents, Layout, PlacedSection};
use super::unwind::{UnwindTable, eh_frame};
use crate::ir::function::{Linkage, Placement};
use crate::ir::source::{Line, ModuleSource};

fn reloc_kind_to_elf(kind: &RelocKind) -> u32 {
    match kind {
        RelocKind::PLT32 => R_X86_64_PLT32,
        RelocKind::PC32 => R_X86_64_PC32,
        RelocKind::Abs64 => R_X86_64_64,
        RelocKind::Abs32S => R_X86_64_32S,
        RelocKind::Abs32 => R_X86_64_32,
        RelocKind::TpOff32 => R_X86_64_TPOFF32,
        RelocKind::GotTpOff => R_X86_64_GOTTPOFF,
        RelocKind::RexGotPcRelX => R_X86_64_REX_GOTPCRELX,
        RelocKind::TlsGd => R_X86_64_TLSGD,
    }
}

// ── Public types ──────────────────────────────────────────────────────────────

pub struct FunctionInfo {
    pub name: String,
    /// Where it is in [`ObjectFile::code`].
    pub offset: usize,
    pub size: usize,
    pub linkage: Linkage,
    pub placement: Placement,
    /// How to leave the function from each of its instructions. None when nobody knows, and
    /// a debugger then finds no caller.
    pub unwind: Option<UnwindTable>,
    /// Which source line each part of the function is for.
    pub source: SourceMap,
}

/// A place in a global that holds an address, which the linker writes there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalAddress {
    /// Where in the global its eight bytes are.
    pub offset: usize,
    /// The global or function it is the address of.
    pub symbol: String,
    /// How far behind the start of that one.
    pub addend: i64,
}

#[derive(Debug, Clone, Default)]
pub struct GlobalInfo {
    pub name: String,
    pub size: usize,
    pub linkage: Linkage,
    pub placement: Placement,
    /// Whether every thread has its own, which code finds with
    /// [`thread_local_addr`](crate::ir::builder::FunctionBuilder::thread_local_addr).
    pub thread_local: bool,
    /// Its initial bytes. None when they are all zero.
    pub init: Option<Vec<u8>>,
    /// The addresses among them. A global that has any needs initial bytes.
    pub addresses: Vec<GlobalAddress>,
}

#[derive(Default)]
pub struct ObjectFile {
    /// The machine code of the functions, one after another.
    pub code: Vec<u8>,
    /// Relocations from the encoder
    pub relocations: Vec<Reloc>,
    pub functions: Vec<FunctionInfo>,
    /// Global variable definitions
    pub globals: Vec<GlobalInfo>,
    /// Read-only data, such as string literals. All of it is [`Linkage::Local`], whatever it says.
    pub rodata: Vec<GlobalInfo>,
    /// What the code or the data names and may be defined nowhere. Its address is then 0, which
    /// code sees that asks for it with
    /// [`SymbolModel::Got`](crate::ir::op::SymbolModel::Got).
    pub weak_references: BTreeSet<String>,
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
    name: String,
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
        name: &str,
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
            name: name.to_string(),
            header,
            content,
        });
        (self.0.len() - 1) as u16
    }

    /// Adds a section of code or data.
    fn add_placed(&mut self, placed: PlacedSection) -> u16 {
        let flags = match placed.contents {
            Contents::Code => SHF_EXECINSTR,
            Contents::ReadOnly => 0,
            Contents::Writable => SHF_WRITE,
            Contents::ThreadLocal => SHF_WRITE | SHF_TLS,
        };
        let kind = match &placed.bytes {
            None if placed.contents != Contents::Code => SHT_NOBITS,
            // Which a linker gathers by their type (gABI, "Special Sections").
            _ if placed.name.starts_with(".note") => SHT_NOTE,
            _ if placed.name.starts_with(".init_array") => SHT_INIT_ARRAY,
            _ if placed.name.starts_with(".fini_array") => SHT_FINI_ARRAY,
            _ => SHT_PROGBITS,
        };
        let content = placed.bytes.unwrap_or_default();
        let section = self.add(placed.name, kind, SHF_ALLOC | flags, placed.align, content);
        self.header(section).sh_size = placed.size as u64;
        section
    }

    fn header(&mut self, section: u16) -> &mut Elf64Shdr {
        &mut self.0[section as usize].header
    }

    /// Adds the relocations of section `of`, unless there are none.
    fn add_relocations(&mut self, of: u16, symtab: u16, table: &RelocationTable) {
        if table.is_empty() {
            return;
        }
        let name = format!(".rela{}", self.0[of as usize].name);
        let section = self.add(&name, SHT_RELA, SHF_INFO_LINK, 8, table.to_bytes());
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
            section.header.sh_name = names.add(&section.name);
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

// ── ObjectFile impl ───────────────────────────────────────────────────────────

/// The symbol table's index of each name a relocation can refer to.
type SymbolIndices<'a> = HashMap<&'a str, u32>;

/// The symbol of section `index` of a [`Layout`]. Those come first, behind the null symbol.
fn section_symbol(index: usize) -> u32 {
    index as u32 + 1
}

/// The debug sections by index, and what the linker fills in in them.
struct DebugSections {
    abbrev: u16,
    line: u16,
    ranges: u16,
    fields: Vec<(u16, DebugFields)>,
    /// The symbol of `.debug_abbrev`. Those of the line table and the ranges follow.
    first_symbol: u32,
}

impl DebugSections {
    fn relocations(&self, fields: &DebugFields, indices: &SymbolIndices<'_>) -> RelocationTable {
        let mut table = RelocationTable::new();
        for (at, target, offset) in fields {
            let (symbol, kind) = match target {
                DebugTarget::Section(index) => (section_symbol(*index), R_X86_64_64),
                DebugTarget::Abbrev => (self.first_symbol, R_X86_64_32),
                DebugTarget::Line => (self.first_symbol + 1, R_X86_64_32),
                DebugTarget::Ranges => (self.first_symbol + 2, R_X86_64_32),
                DebugTarget::Global(name) => (indices[name.as_str()], R_X86_64_64),
                DebugTarget::ThreadLocal(name) => (indices[name.as_str()], R_X86_64_DTPOFF64),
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
        self.weak_references.extend(other.weak_references);
        for constant in other.rodata {
            if !self.rodata.iter().any(|known| known.name == constant.name) {
                self.rodata.push(constant);
            }
        }
    }

    /// Adds a function that is machine code already, such as one written in assembly. It
    /// has no frame, no unwind table and nothing around it, not even a return.
    pub fn append_code(
        &mut self,
        name: &str,
        linkage: Linkage,
        placement: Placement,
        code: Vec<u8>,
        relocations: Vec<Reloc>,
        line: Line,
    ) {
        let mut source = SourceMap::default();
        source.source.header.line = line;
        self.append(ObjectFile {
            functions: vec![FunctionInfo {
                name: name.to_string(),
                offset: 0,
                size: code.len(),
                linkage,
                placement,
                unwind: None,
                source,
            }],
            code,
            relocations,
            ..Default::default()
        });
    }

    /// The bytes of the object file.
    ///
    /// # Panics
    ///
    /// When a placement's alignment is not a power of two.
    pub fn finalize(&self) -> Vec<u8> {
        let mut layout = Layout::new(&self.code, &self.functions, &self.rodata, &self.globals);
        let mut tables = Vec::new();
        tables.resize_with(layout.sections.len(), RelocationTable::new);
        let mut sections = Sections::new();
        let unwind = eh_frame(&layout.functions);
        let debug = self.module_source.as_ref().map(|s| debug_info(s, &layout));
        let lines = self
            .module_source
            .as_ref()
            .map(|s| debug_line(s, &layout.functions));
        // The section of each of the layout's, which has the same order.
        let placed: Vec<u16> = std::mem::take(&mut layout.sections)
            .into_iter()
            .map(|section| sections.add_placed(section))
            .collect();
        let eh_frame = sections.add(".eh_frame", SHT_PROGBITS, SHF_ALLOC, 8, unwind.bytes);
        let debug = debug
            .zip(lines)
            .map(|(info, lines)| add_debug(info, lines, placed.len(), &mut sections));

        let mut names = StringTable::new();
        let (symbols, indices) = self.symbols(&placed, &layout, debug.as_ref(), &mut names);
        let strtab = sections.add(".strtab", SHT_STRTAB, 0, 1, names.to_bytes().to_vec());
        let symtab = sections.add(".symtab", SHT_SYMTAB, 0, 8, symbols.to_bytes());
        let header = sections.header(symtab);
        header.sh_link = strtab.into();
        header.sh_info = symbols.sh_info();
        header.sh_entsize = 24;

        self.add_relocations(&layout, &indices, &mut tables);
        for (&section, table) in placed.iter().zip(tables) {
            sections.add_relocations(section, symtab, &table);
        }
        let mut functions = RelocationTable::new();
        for (field, section, offset) in unwind.addresses {
            let symbol = section_symbol(section);
            functions.add(field as u64, symbol, R_X86_64_PC32, offset as i64);
        }
        sections.add_relocations(eh_frame, symtab, &functions);
        if let Some(debug) = &debug {
            for (section, fields) in &debug.fields {
                sections.add_relocations(*section, symtab, &debug.relocations(fields, &indices));
            }
        }

        // Says the code needs no executable stack.
        sections.add(".note.GNU-stack", SHT_PROGBITS, 0, 1, Vec::new());
        sections.into_file()
    }

    /// The symbol table, for a layout whose sections are `placed` in the file.
    fn symbols<'a>(
        &'a self,
        placed: &[u16],
        layout: &Layout<'a>,
        debug: Option<&DebugSections>,
        names: &mut StringTable,
    ) -> (SymbolTable, SymbolIndices<'a>) {
        let mut symtab = SymbolTable::new();
        let mut indices = SymbolIndices::new();
        for &section in placed {
            symtab.add_section(section);
        }
        if let Some(debug) = debug {
            symtab.add_section(debug.abbrev);
            symtab.add_section(debug.line);
            symtab.add_section(debug.ranges);
        }
        let constants = layout.rodata.iter().map(|constant| {
            let GlobalInfo { name, size, .. } = constant.item;
            (
                name,
                Linkage::Local,
                STT_OBJECT,
                constant.section,
                constant.offset,
                *size,
            )
        });
        let functions = layout.functions.iter().map(|func| {
            let FunctionInfo {
                name,
                size,
                linkage,
                ..
            } = func.item;
            (name, *linkage, STT_FUNC, func.section, func.offset, *size)
        });
        let globals = layout.globals.iter().map(|global| {
            let GlobalInfo {
                name,
                size,
                linkage,
                thread_local,
                ..
            } = global.item;
            let kind = if *thread_local { STT_TLS } else { STT_OBJECT };
            (name, *linkage, kind, global.section, global.offset, *size)
        });
        let defined: Vec<_> = constants.chain(functions).chain(globals).collect();
        // The local ones of a symbol table come first.
        for (linkage, binding, visibility) in [
            (Linkage::Local, STB_LOCAL, STV_DEFAULT),
            (Linkage::Global, STB_GLOBAL, STV_DEFAULT),
            (Linkage::Hidden, STB_GLOBAL, STV_HIDDEN),
            (Linkage::Weak, STB_WEAK, STV_DEFAULT),
        ] {
            for (name, _, kind, section, offset, size) in defined.iter().filter(|d| d.1 == linkage)
            {
                let index = symtab.add_defined(Elf64Sym {
                    st_name: names.add(name),
                    st_info: (binding << 4) | kind,
                    st_other: visibility,
                    st_shndx: placed[*section],
                    st_value: *offset as u64,
                    st_size: *size as u64,
                });
                indices.insert(name, index);
            }
        }
        // What the code or the data names and nothing here defines is for the linker to find.
        let in_code = self.relocations.iter().map(|reloc| {
            let kind = match reloc.kind {
                RelocKind::TpOff32 | RelocKind::GotTpOff | RelocKind::TlsGd => STT_TLS,
                _ => STT_NOTYPE,
            };
            (&reloc.symbol, kind)
        });
        let in_data = [&self.rodata, &self.globals]
            .into_iter()
            .flatten()
            .flat_map(|global| &global.addresses)
            .map(|address| (&address.symbol, STT_NOTYPE));
        for (symbol, kind) in in_code.chain(in_data) {
            if !indices.contains_key(symbol.as_str()) {
                indices.insert(symbol, symtab.len() as u32);
                let binding = if self.weak_references.contains(symbol) {
                    STB_WEAK
                } else {
                    STB_GLOBAL
                };
                symtab.add_external(names.add(symbol), kind, binding);
            }
        }
        (symtab, indices)
    }

    /// Puts the relocations of each of the layout's sections in its table.
    fn add_relocations(
        &self,
        layout: &Layout<'_>,
        indices: &SymbolIndices<'_>,
        tables: &mut [RelocationTable],
    ) {
        for reloc in &self.relocations {
            let behind = layout
                .functions
                .partition_point(|func| func.item.offset <= reloc.offset);
            let func = &layout.functions[behind - 1];
            let at = func.offset + reloc.offset - func.item.offset;
            let symbol = indices[reloc.symbol.as_str()];
            let kind = reloc_kind_to_elf(&reloc.kind);
            tables[func.section].add(at as u64, symbol, kind, reloc.addend);
        }
        let functions: HashMap<&str, _> = layout
            .functions
            .iter()
            .map(|func| (func.item.name.as_str(), func))
            .collect();
        for global in layout.rodata.iter().chain(&layout.globals) {
            for address in &global.item.addresses {
                let at = (global.offset + address.offset) as u64;
                // An address inside of a function is for this function's own code, as in a jump
                // table, also where another library's of the same name takes its place.
                if let Some(func) = functions.get(address.symbol.as_str())
                    && address.addend != 0
                {
                    let addend = func.offset as i64 + address.addend;
                    let symbol = section_symbol(func.section);
                    tables[global.section].add(at, symbol, R_X86_64_64, addend);
                    continue;
                }
                let symbol = indices[address.symbol.as_str()];
                tables[global.section].add(at, symbol, R_X86_64_64, address.addend);
            }
        }
    }

    pub fn write_to(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.finalize())
    }
}

/// Adds the debug sections. `placed` sections have their symbols in front of theirs.
fn add_debug(
    debug: DebugInfo,
    lines: DebugSection,
    placed: usize,
    sections: &mut Sections,
) -> DebugSections {
    let mut add = |name, bytes| sections.add(name, SHT_PROGBITS, 0, 1, bytes);
    let info = add(".debug_info", debug.info.bytes);
    let abbrev = add(".debug_abbrev", debug.abbrev);
    let line = add(".debug_line", lines.bytes);
    let ranges = add(".debug_rnglists", debug.ranges.bytes);
    DebugSections {
        abbrev,
        line,
        ranges,
        fields: vec![
            (info, debug.info.fields),
            (line, lines.fields),
            (ranges, debug.ranges.fields),
        ],
        first_symbol: section_symbol(placed),
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::process::Command;

    use crate::test_utils::has_tool;
    use crate::x86::encode::{Reloc, RelocKind};

    use super::*;
    use crate::ir::call_conv::CallConv;

    fn simple_add_obj() -> ObjectFile {
        // mov rax, rdi; add rax, rsi; ret
        let code = vec![0x48, 0x89, 0xf8, 0x48, 0x01, 0xf0, 0xc3];
        let size = code.len();
        ObjectFile {
            code,
            relocations: vec![],
            weak_references: BTreeSet::new(),
            functions: vec![FunctionInfo {
                name: "add_two".into(),
                offset: 0,
                size,
                linkage: Linkage::default(),
                placement: Placement::default(),
                unwind: Some(UnwindTable {
                    conv: CallConv::SysV,
                    steps: vec![],
                }),
                source: SourceMap::default(),
            }],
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
            weak_references: BTreeSet::new(),
            functions: vec![FunctionInfo {
                name: "add_two".into(),
                offset: 0,
                size,
                linkage: Linkage::default(),
                placement: Placement::default(),
                unwind: Some(UnwindTable {
                    conv: CallConv::SysV,
                    steps: vec![],
                }),
                source: SourceMap::default(),
            }],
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

    /// The linker writes the addresses a global holds, of its own module or of another.
    #[test]
    fn a_global_holds_addresses() {
        if !has_tool("cc") {
            return;
        }
        let address = |offset, symbol: &str, addend| GlobalAddress {
            offset,
            symbol: symbol.into(),
            addend,
        };
        let obj = ObjectFile {
            globals: vec![
                GlobalInfo {
                    name: "bytes".into(),
                    size: 4,
                    init: Some(vec![1, 2, 3, 4]),
                    ..Default::default()
                },
                GlobalInfo {
                    name: "table".into(),
                    size: 24,
                    init: Some(vec![0; 24]),
                    addresses: vec![address(0, "bytes", 2), address(16, "answer", 0)],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let dir = std::env::temp_dir().join(format!("blitz_addresses_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        obj.write_to(&dir.join("table.o")).unwrap();
        std::fs::write(
            dir.join("main.c"),
            "extern void *table[3];
             int answer(void) { return 42; }
             int main(void) {
                 int (*call)(void) = table[2];
                 return *(char *)table[0] != 3 || table[1] != 0 || call() != 42;
             }",
        )
        .unwrap();
        let linked = Command::new("cc")
            .current_dir(&dir)
            .args(["main.c", "table.o", "-o", "main"])
            .status()
            .unwrap();
        assert!(linked.success());
        let ran = Command::new(dir.join("main")).status().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(ran.success());
    }

    #[test]
    fn relocation_table_populated() {
        let code = vec![0xe8, 0x00, 0x00, 0x00, 0x00, 0xc3];
        let obj = ObjectFile {
            weak_references: BTreeSet::new(),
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
                linkage: Linkage::default(),
                placement: Placement::default(),
                unwind: Some(UnwindTable {
                    conv: CallConv::SysV,
                    steps: vec![],
                }),
                source: SourceMap::default(),
            }],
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
