//! Source lines for debuggers: the line table of `.debug_line` (DWARF 5, section 6.2)
//! and the compilation unit in `.debug_info` that leads to it (section 3.1.1).

use super::object::FunctionInfo;
use super::unwind::{sleb, uleb};
use crate::ir::effectful::Line;
use crate::x86::inst::MachInst;

/// An instruction and the source line it is for.
pub type LinedInst = (MachInst, Line);

/// The file a module was compiled from, as debuggers are to find it.
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub directory: String,
    pub name: String,
    /// One of the `DW_LANG` codes (DWARF 5, table 7.17).
    pub language: u16,
}

/// The code from the byte `at` of its function onwards is for `line`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineRow {
    pub at: usize,
    pub line: Line,
}

/// Appends the row for an instruction that starts at byte `at`.
///
/// One that is for no line, such as a spill, goes with the code in front of it: a row
/// of its own would have a debugger stop at every reload.
pub fn push_row(rows: &mut Vec<LineRow>, at: usize, line: Line) {
    if line == Line::NONE || rows.last().is_some_and(|last| last.line == line) {
        return;
    }
    if rows.last().is_some_and(|last| last.at == at) {
        rows.pop();
    }
    rows.push(LineRow { at, line });
}

/// What a field of a debug section is an address or an offset into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugTarget {
    Text,
    Abbrev,
    Line,
}

/// The fields the linker fills in: where each is, what it points into and how far.
pub type DebugFields = Vec<(usize, DebugTarget, usize)>;

/// A debug section and its fields.
#[derive(Default)]
pub struct DebugSection {
    pub bytes: Vec<u8>,
    pub fields: DebugFields,
}

impl DebugSection {
    fn address(&mut self, offset: usize) {
        self.fields
            .push((self.bytes.len(), DebugTarget::Text, offset));
        self.bytes.extend([0; 8]);
    }

    fn section_start(&mut self, target: DebugTarget) {
        self.fields.push((self.bytes.len(), target, 0));
        self.bytes.extend([0; 4]);
    }

    fn string(&mut self, text: &str) {
        self.bytes.extend(text.bytes());
        self.bytes.push(0);
    }

    /// Appends a 32-bit length and what `body` writes, which it counts.
    fn counted(&mut self, body: impl FnOnce(&mut Self)) {
        let at = self.bytes.len();
        self.bytes.extend([0; 4]);
        body(self);
        let length = (self.bytes.len() - at - 4) as u32;
        self.bytes[at..at + 4].copy_from_slice(&length.to_le_bytes());
    }
}

const DWARF_VERSION: [u8; 2] = 5u16.to_le_bytes();
const ADDRESS_SIZE: u8 = 8;

// Attribute forms (DWARF 5, table 7.6).
const DW_FORM_ADDR: u8 = 0x01;
const DW_FORM_DATA2: u8 = 0x05;
const DW_FORM_DATA8: u8 = 0x07;
const DW_FORM_STRING: u8 = 0x08;
const DW_FORM_UDATA: u8 = 0x0f;
const DW_FORM_SEC_OFFSET: u8 = 0x17;

/// The columns of the file and directory lists (DWARF 5, table 7.27).
const DW_LNCT_PATH: u8 = 0x01;
const DW_LNCT_DIRECTORY_INDEX: u8 = 0x02;

// Line number opcodes (DWARF 5, tables 7.25 and 7.26).
const DW_LNS_COPY: u8 = 0x01;
const DW_LNS_ADVANCE_PC: u8 = 0x02;
const DW_LNS_ADVANCE_LINE: u8 = 0x03;
const DW_LNE_END_SEQUENCE: u8 = 0x01;
const DW_LNE_SET_ADDRESS: u8 = 0x02;

/// How many operands each standard opcode takes, from the first.
const STANDARD_OPERANDS: [u8; 12] = [0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1];

/// The `.debug_line` section: each function's rows as a sequence of its own.
pub fn debug_line(source: &SourceFile, functions: &[FunctionInfo]) -> DebugSection {
    let mut out = DebugSection::default();
    out.counted(|out| {
        out.bytes.extend(DWARF_VERSION);
        out.bytes.extend([ADDRESS_SIZE, 0]); // No segment selector.
        out.counted(|out| line_header(out, source));
        for func in functions.iter().filter(|func| !func.lines.is_empty()) {
            line_sequence(out, func);
        }
    });
    out
}

fn line_header(out: &mut DebugSection, source: &SourceFile) {
    // One-byte instruction units, one operation each, and every row a statement.
    out.bytes.extend([1, 1, 1]);
    // Special opcodes advance the line by -5 to 8. No row here uses one.
    out.bytes.extend([-5i8 as u8, 14]);
    out.bytes.push(STANDARD_OPERANDS.len() as u8 + 1);
    out.bytes.extend(STANDARD_OPERANDS);
    out.bytes.extend([1, DW_LNCT_PATH, DW_FORM_STRING]);
    out.bytes.push(1);
    out.string(&source.directory);
    out.bytes.push(2);
    out.bytes.extend([DW_LNCT_PATH, DW_FORM_STRING]);
    out.bytes.extend([DW_LNCT_DIRECTORY_INDEX, DW_FORM_UDATA]);
    // File 0 is the unit's own, and rows start out in file 1.
    out.bytes.push(2);
    for _ in 0..2 {
        out.string(&source.name);
        out.bytes.push(0);
    }
}

fn line_sequence(out: &mut DebugSection, func: &FunctionInfo) {
    out.bytes.extend([0, 1 + ADDRESS_SIZE, DW_LNE_SET_ADDRESS]);
    out.address(func.offset);
    let (mut at, mut line) = (0, 1);
    for row in &func.lines {
        out.bytes.push(DW_LNS_ADVANCE_PC);
        uleb(&mut out.bytes, (row.at - at) as u32);
        out.bytes.push(DW_LNS_ADVANCE_LINE);
        sleb(&mut out.bytes, row.line.0 as i32 - line);
        out.bytes.push(DW_LNS_COPY);
        (at, line) = (row.at, row.line.0 as i32);
    }
    out.bytes.push(DW_LNS_ADVANCE_PC);
    uleb(&mut out.bytes, (func.size - at) as u32);
    out.bytes.extend([0, 1, DW_LNE_END_SEQUENCE]);
}

/// The attributes of the one entry in `.debug_info` and their forms, in the order
/// [`debug_info`] writes them (DWARF 5, tables 7.3 and 7.5).
const UNIT: [u8; 21] = [
    1,    // This abbreviation's number.
    0x11, // DW_TAG_compile_unit
    0,    // No children.
    0x25, // DW_AT_producer
    DW_FORM_STRING,
    0x13, // DW_AT_language
    DW_FORM_DATA2,
    0x03, // DW_AT_name
    DW_FORM_STRING,
    0x1b, // DW_AT_comp_dir
    DW_FORM_STRING,
    0x10, // DW_AT_stmt_list
    DW_FORM_SEC_OFFSET,
    0x11, // DW_AT_low_pc
    DW_FORM_ADDR,
    0x12, // DW_AT_high_pc
    DW_FORM_DATA8,
    0,
    0, // The last attribute.
    0, // The last abbreviation.
    0,
];

/// The `.debug_abbrev` section.
pub fn debug_abbrev() -> Vec<u8> {
    UNIT.to_vec()
}

/// The `.debug_info` section of a module with `code_size` bytes of code.
pub fn debug_info(source: &SourceFile, code_size: usize) -> DebugSection {
    const DW_UT_COMPILE: u8 = 0x01;
    let mut out = DebugSection::default();
    out.counted(|out| {
        out.bytes.extend(DWARF_VERSION);
        out.bytes.extend([DW_UT_COMPILE, ADDRESS_SIZE]);
        out.section_start(DebugTarget::Abbrev);
        out.bytes.push(UNIT[0]);
        out.string(concat!("blitzgen ", env!("CARGO_PKG_VERSION")));
        out.bytes.extend(source.language.to_le_bytes());
        out.string(&source.name);
        out.string(&source.directory);
        out.section_start(DebugTarget::Line);
        out.address(0);
        out.bytes.extend((code_size as u64).to_le_bytes());
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_starts_where_the_line_changes() {
        let mut rows = Vec::new();
        for (at, line) in [(0, 4), (3, 4), (5, 0), (8, 6), (8, 7), (9, 4)] {
            push_row(&mut rows, at, Line(line));
        }
        let row = |at, line| LineRow {
            at,
            line: Line(line),
        };
        assert_eq!(rows, [row(0, 4), row(8, 7), row(9, 4)]);
    }
}
