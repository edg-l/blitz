//! What the code is, for debuggers: `.debug_info` with the file, its functions and the
//! calls inlined into them (DWARF 5, sections 3.1 and 3.3), and the sections it needs.

use std::collections::BTreeMap;

use super::object::FunctionInfo;
use super::unwind::uleb;
use crate::ir::effectful::{InlinedCallId, Line};

/// The file a module was compiled from, as debuggers are to find it.
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub directory: String,
    pub name: String,
    /// One of the `DW_LANG` codes (DWARF 5, table 7.17).
    pub language: u16,
}

/// What a field of a debug section is an address or an offset into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugTarget {
    Text,
    Abbrev,
    Line,
    Ranges,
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
    pub(super) fn address(&mut self, offset: usize) {
        self.fields
            .push((self.bytes.len(), DebugTarget::Text, offset));
        self.bytes.extend([0; 8]);
    }

    pub(super) fn section_offset(&mut self, target: DebugTarget, offset: usize) {
        self.fields.push((self.bytes.len(), target, offset));
        self.bytes.extend([0; 4]);
    }

    pub(super) fn string(&mut self, text: &str) {
        self.bytes.extend(text.bytes());
        self.bytes.push(0);
    }

    /// Appends a 32-bit length and what `body` writes, which it counts.
    pub(super) fn counted(&mut self, body: impl FnOnce(&mut Self)) {
        let at = self.bytes.len();
        self.bytes.extend([0; 4]);
        body(self);
        let length = (self.bytes.len() - at - 4) as u32;
        self.bytes[at..at + 4].copy_from_slice(&length.to_le_bytes());
    }
}

pub(super) const DWARF_VERSION: [u8; 2] = 5u16.to_le_bytes();
pub(super) const ADDRESS_SIZE: u8 = 8;

// Attribute forms (DWARF 5, table 7.6).
const DW_FORM_ADDR: u8 = 0x01;
const DW_FORM_DATA2: u8 = 0x05;
pub(super) const DW_FORM_STRING: u8 = 0x08;
const DW_FORM_DATA1: u8 = 0x0b;
pub(super) const DW_FORM_UDATA: u8 = 0x0f;
const DW_FORM_REF4: u8 = 0x13;
const DW_FORM_SEC_OFFSET: u8 = 0x17;
const DW_FORM_FLAG_PRESENT: u8 = 0x19;

// Attributes (DWARF 5, table 7.5).
const DW_AT_NAME: u8 = 0x03;
const DW_AT_STMT_LIST: u8 = 0x10;
const DW_AT_LOW_PC: u8 = 0x11;
const DW_AT_HIGH_PC: u8 = 0x12;
const DW_AT_LANGUAGE: u8 = 0x13;
const DW_AT_COMP_DIR: u8 = 0x1b;
const DW_AT_INLINE: u8 = 0x20;
const DW_AT_PRODUCER: u8 = 0x25;
const DW_AT_ABSTRACT_ORIGIN: u8 = 0x31;
const DW_AT_DECL_FILE: u8 = 0x3a;
const DW_AT_DECL_LINE: u8 = 0x3b;
const DW_AT_EXTERNAL: u8 = 0x3f;
const DW_AT_RANGES: u8 = 0x55;
const DW_AT_CALL_FILE: u8 = 0x58;
const DW_AT_CALL_LINE: u8 = 0x59;

// Tags (DWARF 5, table 7.3).
const DW_TAG_COMPILE_UNIT: u8 = 0x11;
const DW_TAG_INLINED_SUBROUTINE: u8 = 0x1d;
const DW_TAG_SUBPROGRAM: u8 = 0x2e;

/// The kinds of entry in `.debug_info`. Each has the abbreviation of its number.
#[derive(Clone, Copy)]
enum Entry {
    Unit = 1,
    /// A function in general, which the copies of its code refer to.
    Inlinable,
    /// A function that was inlined nowhere.
    Function,
    /// The code of an [`Entry::Inlinable`] as a function of its own.
    OutOfLine,
    InlinedCall,
}

/// A kind of entry, its tag, and its attributes with their forms in the order they are
/// written.
type Abbreviation = (Entry, u8, &'static [(u8, u8)]);

const ENTRIES: [Abbreviation; 5] = [
    (
        Entry::Unit,
        DW_TAG_COMPILE_UNIT,
        &[
            (DW_AT_PRODUCER, DW_FORM_STRING),
            (DW_AT_LANGUAGE, DW_FORM_DATA2),
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_COMP_DIR, DW_FORM_STRING),
            (DW_AT_STMT_LIST, DW_FORM_SEC_OFFSET),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_UDATA),
        ],
    ),
    (
        Entry::Inlinable,
        DW_TAG_SUBPROGRAM,
        &[
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_DECL_FILE, DW_FORM_DATA1),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
            (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
            (DW_AT_INLINE, DW_FORM_DATA1),
        ],
    ),
    (
        Entry::Function,
        DW_TAG_SUBPROGRAM,
        &[
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_DECL_FILE, DW_FORM_DATA1),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
            (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_UDATA),
        ],
    ),
    (
        Entry::OutOfLine,
        DW_TAG_SUBPROGRAM,
        &[
            (DW_AT_ABSTRACT_ORIGIN, DW_FORM_REF4),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_UDATA),
        ],
    ),
    (
        Entry::InlinedCall,
        DW_TAG_INLINED_SUBROUTINE,
        &[
            (DW_AT_ABSTRACT_ORIGIN, DW_FORM_REF4),
            (DW_AT_RANGES, DW_FORM_SEC_OFFSET),
            (DW_AT_CALL_FILE, DW_FORM_DATA1),
            (DW_AT_CALL_LINE, DW_FORM_UDATA),
        ],
    ),
];

/// The module's only file, in the numbering of the line table.
const FILE: u8 = 1;

/// The `.debug_abbrev` section.
fn debug_abbrev() -> Vec<u8> {
    let mut bytes = Vec::new();
    for (entry, tag, attributes) in ENTRIES {
        // Every kind says it has children, whose list may be empty.
        bytes.extend([entry as u8, tag, 1]);
        bytes.extend(attributes.iter().flat_map(|&(name, form)| [name, form]));
        bytes.extend([0, 0]);
    }
    bytes.push(0);
    bytes
}

/// A stretch of the module's code: its first byte and the one behind its last.
type Range = (usize, usize);

/// The code each inlined call of `func` brought, by the call's number. A call within
/// one is part of it.
fn inlined_ranges(func: &FunctionInfo) -> Vec<Vec<Range>> {
    let source = &func.source;
    let mut ranges = vec![Vec::<Range>::new(); source.inlined.len()];
    let ends = source.rows.iter().skip(1).map(|row| row.at);
    for (row, end) in source.rows.iter().zip(ends.chain([func.size])) {
        let (start, end) = (func.offset + row.at, func.offset + end);
        let mut through = row.line.through;
        while let Some(InlinedCallId(call)) = through {
            match ranges[call as usize].last_mut() {
                Some(last) if last.1 == start => last.1 = end,
                _ => ranges[call as usize].push((start, end)),
            }
            through = source.inlined[call as usize].call.through;
        }
    }
    ranges
}

/// The debug sections that describe the functions.
pub struct DebugInfo {
    pub info: DebugSection,
    pub ranges: Vec<u8>,
    pub abbrev: Vec<u8>,
}

/// Describes a module with `code_size` bytes of code.
pub fn debug_info(source: &SourceFile, functions: &[FunctionInfo], code_size: usize) -> DebugInfo {
    const DW_UT_COMPILE: u8 = 0x01;
    let mut info = DebugSection::default();
    let mut lists = RangeLists::default();
    info.counted(|info| {
        info.bytes.extend(DWARF_VERSION);
        info.bytes.extend([DW_UT_COMPILE, ADDRESS_SIZE]);
        info.section_offset(DebugTarget::Abbrev, 0);
        info.bytes.push(Entry::Unit as u8);
        info.string(concat!("blitzgen ", env!("CARGO_PKG_VERSION")));
        info.bytes.extend(source.language.to_le_bytes());
        info.string(&source.name);
        info.string(&source.directory);
        info.section_offset(DebugTarget::Line, 0);
        info.address(0);
        uleb(&mut info.bytes, code_size as u32);
        write_functions(info, &mut lists, functions);
        info.bytes.push(END_OF_CHILDREN);
    });
    DebugInfo {
        info,
        ranges: lists.into_section(),
        abbrev: debug_abbrev(),
    }
}

const END_OF_CHILDREN: u8 = 0;

/// The lists of `.debug_rnglists` (DWARF 5, section 7.28), whose addresses count from
/// the unit's own.
#[derive(Default)]
struct RangeLists(Vec<u8>);

impl RangeLists {
    /// The length, the version, the sizes of an address and a segment selector, and the
    /// number of offsets that follow.
    const HEADER_SIZE: usize = 4 + 2 + 1 + 1 + 4;

    /// Adds a list and returns where in the section it is.
    fn add(&mut self, ranges: &[Range]) -> usize {
        const DW_RLE_END_OF_LIST: u8 = 0x00;
        const DW_RLE_OFFSET_PAIR: u8 = 0x04;
        let at = Self::HEADER_SIZE + self.0.len();
        for &(start, end) in ranges {
            self.0.push(DW_RLE_OFFSET_PAIR);
            uleb(&mut self.0, start as u32);
            uleb(&mut self.0, end as u32);
        }
        self.0.push(DW_RLE_END_OF_LIST);
        at
    }

    fn into_section(self) -> Vec<u8> {
        let mut section = DebugSection::default();
        section.counted(|section| {
            section.bytes.extend(DWARF_VERSION);
            section.bytes.extend([ADDRESS_SIZE, 0, 0, 0, 0, 0]);
            section.bytes.extend(self.0);
        });
        section.bytes
    }
}

/// Where in `.debug_info` each function that was inlined is described.
type Origins<'a> = BTreeMap<&'a str, u32>;

fn write_functions(info: &mut DebugSection, lists: &mut RangeLists, functions: &[FunctionInfo]) {
    let ranges: Vec<_> = functions.iter().map(inlined_ranges).collect();
    let mut origins = Origins::new();
    for (func, ranges) in functions.iter().zip(&ranges) {
        for (call, ranges) in func.source.inlined.iter().zip(ranges) {
            if !ranges.is_empty() && !origins.contains_key(call.callee.as_str()) {
                const DW_INL_INLINED: u8 = 1;
                origins.insert(&call.callee, info.bytes.len() as u32);
                info.bytes.push(Entry::Inlinable as u8);
                write_declaration(info, &call.callee, call.callee_line);
                info.bytes.push(DW_INL_INLINED);
                info.bytes.push(END_OF_CHILDREN);
            }
        }
    }
    for (func, ranges) in functions.iter().zip(&ranges) {
        if let Some(origin) = origins.get(func.name.as_str()) {
            info.bytes.push(Entry::OutOfLine as u8);
            info.bytes.extend(origin.to_le_bytes());
        } else {
            info.bytes.push(Entry::Function as u8);
            write_declaration(info, &func.name, func.source.line);
        }
        info.address(func.offset);
        uleb(&mut info.bytes, func.size as u32);
        write_inlined_calls(info, lists, func, ranges, &origins, None);
        info.bytes.push(END_OF_CHILDREN);
    }
}

/// Writes a function's name, file and line. That it is external takes no bytes.
fn write_declaration(info: &mut DebugSection, name: &str, line: Line) {
    info.string(name);
    info.bytes.push(FILE);
    uleb(&mut info.bytes, line.number);
}

/// Writes the inlined calls of `func` that were written in the code `caller` brought,
/// each with those in its own code inside it.
fn write_inlined_calls(
    info: &mut DebugSection,
    lists: &mut RangeLists,
    func: &FunctionInfo,
    ranges: &[Vec<Range>],
    origins: &Origins,
    caller: Option<InlinedCallId>,
) {
    for (id, call) in func.source.inlined.iter().enumerate() {
        if call.call.through != caller || ranges[id].is_empty() {
            continue;
        }
        info.bytes.push(Entry::InlinedCall as u8);
        info.bytes
            .extend(origins[call.callee.as_str()].to_le_bytes());
        info.section_offset(DebugTarget::Ranges, lists.add(&ranges[id]));
        info.bytes.push(FILE);
        uleb(&mut info.bytes, call.call.number);
        let here = Some(InlinedCallId(id as u32));
        write_inlined_calls(info, lists, func, ranges, origins, here);
        info.bytes.push(END_OF_CHILDREN);
    }
}
