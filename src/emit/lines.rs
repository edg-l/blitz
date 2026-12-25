//! Source lines for debuggers: the line table of `.debug_line` (DWARF 5, section 6.2).

use std::collections::HashSet;

use super::debug_info::{
    ADDRESS_SIZE, DW_FORM_STRING, DW_FORM_UDATA, DWARF_VERSION, DebugSection, DebugTarget,
};
use super::mem_fold::writes_memory;
use super::object::FunctionInfo;
use super::placement::Placed;
use super::unwind::{sleb, uleb};
use crate::ir::source::{FunctionSource, Line, ModuleSource};
use crate::x86::inst::MachInst;

/// An instruction and the source line it is for.
pub type LinedInst = (MachInst, Line);

/// What a debugger makes of an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub line: Line,
    /// Whether it is a place to stop at. Code that runs before the statement in front of
    /// its own is done is not: the variables there are not yet what the line starts with.
    pub is_statement: bool,
}

/// The code from the byte `at` of its function onwards is for `place`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineRow {
    pub at: usize,
    pub place: Place,
}

/// What a function's code was written as.
#[derive(Debug, Clone, Default)]
pub struct SourceMap {
    pub source: FunctionSource,
    pub rows: Vec<LineRow>,
    /// How far each of the source's variables is from the canonical frame address.
    pub variable_offsets: Vec<i32>,
}

/// Appends the row for an instruction that starts at byte `at`.
///
/// One that is for no line, such as a spill, goes with the code in front of it: a row
/// of its own would have a debugger stop at every reload.
pub fn push_row(rows: &mut Vec<LineRow>, at: usize, place: Place) {
    if place.line != Line::NONE {
        start_row(rows, at, place);
    }
}

/// Appends a row at byte `at`, where control can arrive from elsewhere than the code in
/// front of it. With no line it says that there is none.
pub fn start_row(rows: &mut Vec<LineRow>, at: usize, place: Place) {
    let continues = |last: &LineRow| {
        last.place.line == place.line && (last.place.is_statement || !place.is_statement)
    };
    if rows.last().is_some_and(continues) {
        return;
    }
    if rows.last().is_some_and(|last| last.at == at) {
        rows.pop();
    }
    rows.push(LineRow { at, place });
}

/// The place of each instruction of a function, given by block.
///
/// What a statement does, as opposed to computes, is still in the order it was written in.
/// An instruction is ahead of its statement when the next thing its block does is for
/// another line, and something elsewhere is done for its own.
pub fn places(blocks: &[Vec<(&MachInst, Line)>]) -> Vec<Place> {
    let acting = |&&(inst, line): &&(&MachInst, Line)| line != Line::NONE && acts(inst);
    let done: HashSet<Line> = blocks
        .iter()
        .flatten()
        .filter(acting)
        .map(|&(_, line)| line)
        .collect();
    let mut places = Vec::new();
    for block in blocks {
        let start = places.len();
        let mut next = Line::NONE;
        for lined in block.iter().rev() {
            let line = lined.1;
            if acting(&lined) {
                next = line;
            }
            places.push(Place {
                line,
                is_statement: line == next || !done.contains(&line),
            });
        }
        places[start..].reverse();
    }
    places
}

/// Whether the instruction does something that a debugger can see happen.
fn acts(inst: &MachInst) -> bool {
    writes_memory(inst)
        || matches!(
            inst,
            MachInst::Jmp { .. }
                | MachInst::Jcc { .. }
                | MachInst::TableJmp { .. }
                | MachInst::Ret
                | MachInst::TailCallDirect { .. }
                | MachInst::TailCallIndirect { .. }
        )
}

/// The columns of the file and directory lists (DWARF 5, table 7.27).
const DW_LNCT_PATH: u8 = 0x01;
const DW_LNCT_DIRECTORY_INDEX: u8 = 0x02;

// Line number opcodes (DWARF 5, tables 7.25 and 7.26).
const DW_LNS_COPY: u8 = 0x01;
const DW_LNS_ADVANCE_PC: u8 = 0x02;
const DW_LNS_ADVANCE_LINE: u8 = 0x03;
const DW_LNS_NEGATE_STMT: u8 = 0x06;
const DW_LNE_END_SEQUENCE: u8 = 0x01;
const DW_LNE_SET_ADDRESS: u8 = 0x02;

/// How many operands each standard opcode takes, from the first.
const STANDARD_OPERANDS: [u8; 12] = [0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1];

/// The `.debug_line` section: each function's rows as a sequence of its own.
pub(super) fn debug_line(
    source: &ModuleSource,
    functions: &[Placed<FunctionInfo>],
) -> DebugSection {
    let mut out = DebugSection::default();
    out.counted(|out| {
        out.bytes.extend(DWARF_VERSION);
        out.bytes.extend([ADDRESS_SIZE, 0]); // No segment selector.
        out.counted(|out| line_header(out, source));
        let has_rows = |func: &&Placed<FunctionInfo>| !func.item.source.rows.is_empty();
        for func in functions.iter().filter(has_rows) {
            line_sequence(out, func);
        }
    });
    out
}

fn line_header(out: &mut DebugSection, source: &ModuleSource) {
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

fn line_sequence(out: &mut DebugSection, placed: &Placed<FunctionInfo>) {
    let func = placed.item;
    out.bytes.extend([0, 1 + ADDRESS_SIZE, DW_LNE_SET_ADDRESS]);
    out.address(DebugTarget::Section(placed.section), placed.offset);
    let (mut at, mut line, mut is_statement) = (0, 1, true);
    for row in &func.source.rows {
        out.bytes.push(DW_LNS_ADVANCE_PC);
        uleb(&mut out.bytes, (row.at - at) as u32);
        let number = row.place.line.number as i32;
        out.bytes.push(DW_LNS_ADVANCE_LINE);
        sleb(&mut out.bytes, number - line);
        if row.place.is_statement != is_statement {
            out.bytes.push(DW_LNS_NEGATE_STMT);
        }
        out.bytes.push(DW_LNS_COPY);
        (at, line, is_statement) = (row.at, number, row.place.is_statement);
    }
    out.bytes.push(DW_LNS_ADVANCE_PC);
    uleb(&mut out.bytes, (func.size - at) as u32);
    out.bytes.extend([0, 1, DW_LNE_END_SEQUENCE]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86::addr::Addr;
    use crate::x86::inst::{OpSize, Operand};
    use crate::x86::reg::Reg;

    fn statement(line: u32) -> Place {
        Place {
            line: Line::new(line),
            is_statement: true,
        }
    }

    #[test]
    fn a_row_starts_where_the_line_changes() {
        let mut rows = Vec::new();
        for (at, line) in [(0, 4), (3, 4), (5, 0), (8, 6), (8, 7), (9, 4)] {
            push_row(&mut rows, at, statement(line));
        }
        let expected = [(0, 4), (8, 7), (9, 4)].map(|(at, line)| LineRow {
            at,
            place: statement(line),
        });
        assert_eq!(rows, expected);
    }

    #[test]
    fn code_ahead_of_its_statement_is_no_place_to_stop() {
        let reg = Operand::Reg(Reg::RAX);
        let compute = MachInst::Neg {
            size: OpSize::S32,
            dst: reg.clone(),
        };
        let store = MachInst::MovMR {
            size: OpSize::S32,
            addr: Addr::new(Some(Reg::RSP), None, 1, 8),
            src: reg,
        };
        let insts = vec![
            (&compute, Line::new(9)),
            (&compute, Line::new(5)),
            (&store, Line::new(5)),
            (&compute, Line::new(7)),
            (&compute, Line::new(9)),
            (&store, Line::new(9)),
        ];
        let stops: Vec<bool> = places(&[insts]).iter().map(|p| p.is_statement).collect();
        assert_eq!(stops, [false, true, true, true, true, true]);
    }
}
