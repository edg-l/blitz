//! Source lines for debuggers: the line table of `.debug_line` (DWARF 5, section 6.2).

use super::debug_info::{
    ADDRESS_SIZE, DW_FORM_STRING, DW_FORM_UDATA, DWARF_VERSION, DebugSection, SourceFile,
};
use super::object::FunctionInfo;
use super::unwind::{sleb, uleb};
use crate::ir::effectful::{InlinedCall, Line};
use crate::x86::inst::MachInst;

/// An instruction and the source line it is for.
pub type LinedInst = (MachInst, Line);

/// The code from the byte `at` of its function onwards is for `line`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineRow {
    pub at: usize,
    pub line: Line,
}

/// What a function's code was written as.
#[derive(Debug, Clone, Default)]
pub struct SourceMap {
    /// Where the function starts.
    pub line: Line,
    pub rows: Vec<LineRow>,
    /// The inlined calls that a [`Line`] of the rows can name.
    pub inlined: Vec<InlinedCall>,
}

/// Appends the row for an instruction that starts at byte `at`.
///
/// One that is for no line, such as a spill, goes with the code in front of it: a row
/// of its own would have a debugger stop at every reload.
pub fn push_row(rows: &mut Vec<LineRow>, at: usize, line: Line) {
    if line != Line::NONE {
        start_row(rows, at, line);
    }
}

/// Appends a row at byte `at`, where control can arrive from elsewhere than the code in
/// front of it. With no line it says that there is none.
pub fn start_row(rows: &mut Vec<LineRow>, at: usize, line: Line) {
    if rows.last().is_some_and(|last| last.line == line) {
        return;
    }
    if rows.last().is_some_and(|last| last.at == at) {
        rows.pop();
    }
    rows.push(LineRow { at, line });
}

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
        for func in functions.iter().filter(|func| !func.source.rows.is_empty()) {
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
    for row in &func.source.rows {
        out.bytes.push(DW_LNS_ADVANCE_PC);
        uleb(&mut out.bytes, (row.at - at) as u32);
        out.bytes.push(DW_LNS_ADVANCE_LINE);
        sleb(&mut out.bytes, row.line.number as i32 - line);
        out.bytes.push(DW_LNS_COPY);
        (at, line) = (row.at, row.line.number as i32);
    }
    out.bytes.push(DW_LNS_ADVANCE_PC);
    uleb(&mut out.bytes, (func.size - at) as u32);
    out.bytes.extend([0, 1, DW_LNE_END_SEQUENCE]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_starts_where_the_line_changes() {
        let mut rows = Vec::new();
        for (at, line) in [(0, 4), (3, 4), (5, 0), (8, 6), (8, 7), (9, 4)] {
            push_row(&mut rows, at, Line::new(line));
        }
        let row = |at, line| LineRow {
            at,
            line: Line::new(line),
        };
        assert_eq!(rows, [row(0, 4), row(8, 7), row(9, 4)]);
    }
}
