//! What the code is, for debuggers: `.debug_info` with the file, its types, its global
//! variables and its functions with their scopes and variables (DWARF 5, chapters 3 to
//! 5), and the sections it needs.

use std::collections::{BTreeMap, HashSet};

use super::lines::SourceMap;
use super::object::{FunctionInfo, GlobalInfo};
use super::placement::{Layout, Placed};
use super::unwind::{sleb, uleb};
use crate::ir::function::Linkage;
use crate::ir::source::{
    Encoding, GlobalVariable, Header, ModuleSource, Scope, ScopeId, ScopeKind, SourceType,
    SourceTypeId,
};

/// What a field of a debug section is an address or an offset into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DebugTarget {
    /// The section of that index in the [`Layout`].
    Section(usize),
    Abbrev,
    Line,
    Ranges,
    /// The global variable of that name.
    Global(String),
    /// The thread-local variable of that name, from the start of its module's.
    ThreadLocal(String),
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
    /// Appends the address `offset` bytes into `target`.
    pub(super) fn address(&mut self, target: DebugTarget, offset: usize) {
        self.fields.push((self.bytes.len(), target, offset));
        self.bytes.extend([0; 8]);
    }

    /// Appends where in the linked section `target` the byte `offset` of this one is.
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
pub(super) const DW_FORM_STRING: u8 = 0x08;
pub(super) const DW_FORM_UDATA: u8 = 0x0f;
const DW_FORM_REF4: u8 = 0x13;
const DW_FORM_SEC_OFFSET: u8 = 0x17;
const DW_FORM_EXPRLOC: u8 = 0x18;
const DW_FORM_FLAG_PRESENT: u8 = 0x19;

// Attributes (DWARF 5, table 7.5).
const DW_AT_LOCATION: u8 = 0x02;
const DW_AT_NAME: u8 = 0x03;
const DW_AT_BYTE_SIZE: u8 = 0x0b;
const DW_AT_BIT_SIZE: u8 = 0x0d;
const DW_AT_STMT_LIST: u8 = 0x10;
const DW_AT_LOW_PC: u8 = 0x11;
const DW_AT_HIGH_PC: u8 = 0x12;
const DW_AT_LANGUAGE: u8 = 0x13;
const DW_AT_COMP_DIR: u8 = 0x1b;
const DW_AT_INLINE: u8 = 0x20;
const DW_AT_PRODUCER: u8 = 0x25;
const DW_AT_ABSTRACT_ORIGIN: u8 = 0x31;
const DW_AT_COUNT: u8 = 0x37;
const DW_AT_DATA_MEMBER_LOCATION: u8 = 0x38;
const DW_AT_DECL_FILE: u8 = 0x3a;
const DW_AT_DECL_LINE: u8 = 0x3b;
const DW_AT_ENCODING: u8 = 0x3e;
const DW_AT_PROTOTYPED: u8 = 0x27;
const DW_AT_EXTERNAL: u8 = 0x3f;
const DW_AT_FRAME_BASE: u8 = 0x40;
const DW_AT_TYPE: u8 = 0x49;
const DW_AT_RANGES: u8 = 0x55;
const DW_AT_CALL_FILE: u8 = 0x58;
const DW_AT_CALL_LINE: u8 = 0x59;
const DW_AT_DATA_BIT_OFFSET: u8 = 0x6b;

// Tags (DWARF 5, table 7.3).
const DW_TAG_ARRAY_TYPE: u8 = 0x01;
const DW_TAG_FORMAL_PARAMETER: u8 = 0x05;
const DW_TAG_LEXICAL_BLOCK: u8 = 0x0b;
const DW_TAG_MEMBER: u8 = 0x0d;
const DW_TAG_POINTER_TYPE: u8 = 0x0f;
const DW_TAG_COMPILE_UNIT: u8 = 0x11;
const DW_TAG_STRUCTURE_TYPE: u8 = 0x13;
const DW_TAG_SUBROUTINE_TYPE: u8 = 0x15;
const DW_TAG_UNION_TYPE: u8 = 0x17;
const DW_TAG_UNSPECIFIED_PARAMETERS: u8 = 0x18;
const DW_TAG_INLINED_SUBROUTINE: u8 = 0x1d;
const DW_TAG_SUBRANGE_TYPE: u8 = 0x21;
const DW_TAG_BASE_TYPE: u8 = 0x24;
const DW_TAG_SUBPROGRAM: u8 = 0x2e;
const DW_TAG_VARIABLE: u8 = 0x34;
const DW_TAG_VOLATILE_TYPE: u8 = 0x35;

// Operations of a location (DWARF 5, table 7.9).
const DW_OP_ADDR: u8 = 0x03;
const DW_OP_CONST8U: u8 = 0x0e;
const DW_OP_FBREG: u8 = 0x91;
const DW_OP_FORM_TLS_ADDRESS: u8 = 0x9b;
const DW_OP_CALL_FRAME_CFA: u8 = 0x9c;

/// The module's only file, in the numbering of the line table.
const FILE: u32 = 1;
const POINTER_SIZE: u32 = 8;

/// The value of an attribute, which decides its form.
enum Value<'a> {
    Text(&'a str),
    Number(u32),
    /// That the attribute is there says it all.
    Flag,
    /// An address in a section of code.
    Code(usize, usize),
    SectionOffset(DebugTarget, usize),
    /// Another entry, by where it is.
    Entry(u32),
    Type(SourceTypeId),
    Expression(Vec<u8>),
    /// A location that is a global variable's address.
    GlobalAddress(&'a str),
    /// The same of a thread-local one.
    ThreadLocalAddress(&'a str),
}

impl Value<'_> {
    fn form(&self) -> u8 {
        match self {
            Value::Text(_) => DW_FORM_STRING,
            Value::Number(_) => DW_FORM_UDATA,
            Value::Flag => DW_FORM_FLAG_PRESENT,
            Value::Code(..) => DW_FORM_ADDR,
            Value::SectionOffset(..) => DW_FORM_SEC_OFFSET,
            Value::Entry(_) | Value::Type(_) => DW_FORM_REF4,
            Value::Expression(_) | Value::GlobalAddress(_) | Value::ThreadLocalAddress(_) => {
                DW_FORM_EXPRLOC
            }
        }
    }
}

type Attributes<'a> = Vec<(u8, Value<'a>)>;

/// Writes a tree of entries, and the abbreviation of each shape among them.
#[derive(Default)]
struct Entries {
    info: DebugSection,
    /// The bytes of each abbreviation behind its number, which is its index and one.
    shapes: Vec<Vec<u8>>,
    /// Where a type is referred to. Types refer to one another in both directions, so
    /// these are filled in at the end.
    type_fields: Vec<(usize, SourceTypeId)>,
    /// Where each type is.
    types: Vec<u32>,
}

impl Entries {
    /// Writes an entry without children and returns where it is.
    fn leaf(&mut self, tag: u8, attributes: Attributes) -> u32 {
        self.entry(tag, false, attributes)
    }

    /// Writes an entry whose children come next, until [`Self::close`].
    fn open(&mut self, tag: u8, attributes: Attributes) -> u32 {
        self.entry(tag, true, attributes)
    }

    fn close(&mut self) {
        self.info.bytes.push(0);
    }

    fn entry(&mut self, tag: u8, has_children: bool, attributes: Attributes) -> u32 {
        let at = self.info.bytes.len() as u32;
        let mut shape = vec![tag, has_children.into()];
        shape.extend(
            attributes
                .iter()
                .flat_map(|(name, value)| [*name, value.form()]),
        );
        shape.extend([0, 0]);
        let known = self.shapes.iter().position(|other| *other == shape);
        let index = known.unwrap_or_else(|| {
            self.shapes.push(shape);
            self.shapes.len() - 1
        });
        uleb(&mut self.info.bytes, index as u32 + 1);
        for (_, value) in attributes {
            self.value(value);
        }
        at
    }

    fn value(&mut self, value: Value) {
        let info = &mut self.info;
        match value {
            Value::Text(text) => info.string(text),
            Value::Number(number) => uleb(&mut info.bytes, number),
            Value::Flag => {}
            Value::Code(section, offset) => info.address(DebugTarget::Section(section), offset),
            Value::SectionOffset(target, offset) => info.section_offset(target, offset),
            Value::Entry(at) => info.bytes.extend(at.to_le_bytes()),
            Value::Type(ty) => {
                self.type_fields.push((info.bytes.len(), ty));
                info.bytes.extend([0; 4]);
            }
            Value::Expression(operations) => {
                uleb(&mut info.bytes, operations.len() as u32);
                info.bytes.extend(operations);
            }
            Value::GlobalAddress(name) => {
                info.bytes.extend([1 + ADDRESS_SIZE, DW_OP_ADDR]);
                info.address(DebugTarget::Global(name.to_string()), 0);
            }
            Value::ThreadLocalAddress(name) => {
                info.bytes.extend([1 + ADDRESS_SIZE + 1, DW_OP_CONST8U]);
                info.address(DebugTarget::ThreadLocal(name.to_string()), 0);
                info.bytes.push(DW_OP_FORM_TLS_ADDRESS);
            }
        }
    }

    fn fill_in_types(&mut self) {
        for (field, SourceTypeId(ty)) in std::mem::take(&mut self.type_fields) {
            let at = self.types[ty as usize].to_le_bytes();
            self.info.bytes[field..field + 4].copy_from_slice(&at);
        }
    }

    /// The `.debug_abbrev` section.
    fn abbreviations(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for (index, shape) in self.shapes.iter().enumerate() {
            uleb(&mut bytes, index as u32 + 1);
            bytes.extend(shape);
        }
        bytes.push(0);
        bytes
    }
}

/// A stretch of a section: its first byte and the one behind its last.
type Range = (usize, usize);

/// The code that is in each scope of `func`, by the scope's number. A scope within one is
/// part of it.
fn scope_ranges(placed: &Placed<FunctionInfo>) -> Vec<Vec<Range>> {
    let func = placed.item;
    let SourceMap { source, rows, .. } = &func.source;
    let mut ranges = vec![Vec::<Range>::new(); source.scopes.len()];
    let ends = rows.iter().skip(1).map(|row| row.at);
    for (row, end) in rows.iter().zip(ends.chain([func.size])) {
        let (start, end) = (placed.offset + row.at, placed.offset + end);
        let mut scope = row.place.line.scope;
        while let Some(ScopeId(id)) = scope {
            match ranges[id as usize].last_mut() {
                Some(last) if last.1 == start => last.1 = end,
                _ => ranges[id as usize].push((start, end)),
            }
            scope = source.scopes[id as usize].at.scope;
        }
    }
    ranges
}

/// The debug sections that describe the module.
pub struct DebugInfo {
    pub info: DebugSection,
    pub ranges: DebugSection,
    pub abbrev: Vec<u8>,
}

/// Describes a module.
pub(super) fn debug_info(source: &ModuleSource, layout: &Layout) -> DebugInfo {
    const DW_UT_COMPILE: u8 = 0x01;
    let mut entries = Entries::default();
    let mut lists = RangeLists::default();
    let code = layout
        .code_sections()
        .map(|(index, section)| (index, vec![(0, section.size)]))
        .collect::<Vec<_>>();
    let unit = lists.add(&code);
    let mut info = DebugSection::default();
    info.counted(|info| {
        info.bytes.extend(DWARF_VERSION);
        info.bytes.extend([DW_UT_COMPILE, ADDRESS_SIZE]);
        info.section_offset(DebugTarget::Abbrev, 0);
        entries.info = std::mem::take(info);
        entries.open(
            DW_TAG_COMPILE_UNIT,
            vec![
                (DW_AT_PRODUCER, Value::Text(PRODUCER)),
                (DW_AT_LANGUAGE, Value::Number(source.language.into())),
                (DW_AT_NAME, Value::Text(&source.name)),
                (DW_AT_COMP_DIR, Value::Text(&source.directory)),
                (DW_AT_STMT_LIST, Value::SectionOffset(DebugTarget::Line, 0)),
                (
                    DW_AT_RANGES,
                    Value::SectionOffset(DebugTarget::Ranges, unit),
                ),
            ],
        );
        write_types(&mut entries, &source.types);
        write_globals(&mut entries, source, layout, None, None);
        write_functions(&mut entries, &mut lists, source, layout);
        entries.close();
        entries.fill_in_types();
        *info = std::mem::take(&mut entries.info);
    });
    DebugInfo {
        info,
        ranges: lists.into_section(),
        abbrev: entries.abbreviations(),
    }
}

const PRODUCER: &str = concat!("blitzgen ", env!("CARGO_PKG_VERSION"));

fn write_types(entries: &mut Entries, types: &[SourceType]) {
    for ty in types {
        let at = match ty {
            SourceType::Base {
                name,
                size,
                encoding,
            } => entries.leaf(
                DW_TAG_BASE_TYPE,
                vec![
                    (DW_AT_NAME, Value::Text(name)),
                    (DW_AT_BYTE_SIZE, Value::Number(*size)),
                    (DW_AT_ENCODING, Value::Number(encoding_code(*encoding))),
                ],
            ),
            SourceType::Pointer(target) => {
                let mut attributes = vec![(DW_AT_BYTE_SIZE, Value::Number(POINTER_SIZE))];
                attributes.extend(target.map(|ty| (DW_AT_TYPE, Value::Type(ty))));
                entries.leaf(DW_TAG_POINTER_TYPE, attributes)
            }
            SourceType::Volatile(ty) => {
                entries.leaf(DW_TAG_VOLATILE_TYPE, vec![(DW_AT_TYPE, Value::Type(*ty))])
            }
            SourceType::Function {
                ret,
                params,
                variadic,
            } => {
                let mut attributes = vec![(DW_AT_PROTOTYPED, Value::Flag)];
                attributes.extend(ret.map(|ty| (DW_AT_TYPE, Value::Type(ty))));
                let at = entries.open(DW_TAG_SUBROUTINE_TYPE, attributes);
                for &param in params {
                    let ty = vec![(DW_AT_TYPE, Value::Type(param))];
                    entries.leaf(DW_TAG_FORMAL_PARAMETER, ty);
                }
                if *variadic {
                    entries.leaf(DW_TAG_UNSPECIFIED_PARAMETERS, Vec::new());
                }
                entries.close();
                at
            }
            SourceType::Array { element, count } => {
                let element = vec![(DW_AT_TYPE, Value::Type(*element))];
                let at = entries.open(DW_TAG_ARRAY_TYPE, element);
                let count = vec![(DW_AT_COUNT, Value::Number(*count))];
                entries.leaf(DW_TAG_SUBRANGE_TYPE, count);
                entries.close();
                at
            }
            SourceType::Struct {
                name,
                is_union,
                size,
                members,
            } => {
                let mut attributes = vec![(DW_AT_BYTE_SIZE, Value::Number(*size))];
                attributes.extend(name_attribute(name));
                let tag = if *is_union {
                    DW_TAG_UNION_TYPE
                } else {
                    DW_TAG_STRUCTURE_TYPE
                };
                let at = entries.open(tag, attributes);
                for member in members {
                    let mut attributes = vec![(DW_AT_TYPE, Value::Type(member.ty))];
                    match member.bits {
                        None => attributes
                            .push((DW_AT_DATA_MEMBER_LOCATION, Value::Number(member.offset))),
                        Some(bits) => attributes.extend([
                            (DW_AT_BIT_SIZE, Value::Number(bits.width)),
                            (
                                DW_AT_DATA_BIT_OFFSET,
                                Value::Number(member.offset * 8 + bits.start),
                            ),
                        ]),
                    }
                    attributes.extend(name_attribute(&member.name));
                    entries.leaf(DW_TAG_MEMBER, attributes);
                }
                entries.close();
                at
            }
        };
        entries.types.push(at);
    }
}

/// What names a struct or a member, unless it has no name.
fn name_attribute(name: &str) -> Option<(u8, Value<'_>)> {
    (!name.is_empty()).then_some((DW_AT_NAME, Value::Text(name)))
}

/// The `DW_ATE` code of a base type (DWARF 5, table 7.11).
fn encoding_code(encoding: Encoding) -> u32 {
    match encoding {
        Encoding::Float => 0x04,
        Encoding::Signed => 0x05,
        Encoding::SignedChar => 0x06,
        Encoding::Unsigned => 0x07,
        Encoding::UnsignedChar => 0x08,
    }
}

/// Writes the global variables declared in a scope of `function`, or outside of functions.
fn write_globals(
    entries: &mut Entries,
    source: &ModuleSource,
    layout: &Layout,
    function: Option<&FunctionInfo>,
    scope: Option<ScopeId>,
) {
    let named = |holds: fn(&GlobalInfo) -> bool| -> HashSet<&str> {
        let globals = layout.globals.iter().map(|placed| placed.item);
        let such = globals.filter(|global| holds(global));
        such.map(|global| global.name.as_str()).collect()
    };
    let thread_local = named(|global| global.thread_local);
    let local = named(|global| global.linkage == Linkage::Local);
    let declared = |global: &&GlobalVariable| {
        let Some(func) = function else {
            return global.function.is_none();
        };
        let mut statics = func.source.source.statics.iter();
        let within = statics.find(|variable| variable.symbol == global.symbol);
        global.function.as_ref() == Some(&func.name)
            && within.and_then(|variable| variable.scope) == scope
    };
    for global in source.globals.iter().filter(declared) {
        let location = if thread_local.contains(global.symbol.as_str()) {
            Value::ThreadLocalAddress(&global.symbol)
        } else {
            Value::GlobalAddress(&global.symbol)
        };
        let mut attributes = vec![
            (DW_AT_NAME, Value::Text(&global.name)),
            (DW_AT_DECL_FILE, Value::Number(FILE)),
            (DW_AT_DECL_LINE, Value::Number(global.line)),
            (DW_AT_TYPE, Value::Type(global.ty)),
            (DW_AT_LOCATION, location),
        ];
        if function.is_none() && !local.contains(global.symbol.as_str()) {
            attributes.push((DW_AT_EXTERNAL, Value::Flag));
        }
        entries.leaf(DW_TAG_VARIABLE, attributes);
    }
}

/// Where each function that was inlined is described in general, for the copies of its
/// code to refer to.
type Origins<'a> = BTreeMap<&'a str, u32>;

fn write_functions(
    entries: &mut Entries,
    lists: &mut RangeLists,
    module: &ModuleSource,
    layout: &Layout,
) {
    let functions = &layout.functions;
    let ranges: Vec<_> = functions.iter().map(scope_ranges).collect();
    // One that is not here was removed, which only a function of this module's own can be.
    let external: HashSet<&str> = functions
        .iter()
        .filter(|placed| placed.item.linkage != Linkage::Local)
        .map(|placed| placed.item.name.as_str())
        .collect();
    let declaration = |name, header| declaration(name, header, external.contains(name));
    let mut origins = Origins::new();
    for (func, ranges) in functions.iter().zip(&ranges) {
        for (scope, ranges) in func.item.source.source.scopes.iter().zip(ranges) {
            let ScopeKind::InlinedCall { callee, header } = &scope.kind else {
                continue;
            };
            if ranges.is_empty() || origins.contains_key(callee.as_str()) {
                continue;
            }
            const DW_INL_INLINED: u32 = 1;
            let mut attributes = declaration(callee, header);
            attributes.push((DW_AT_INLINE, Value::Number(DW_INL_INLINED)));
            origins.insert(callee, entries.leaf(DW_TAG_SUBPROGRAM, attributes));
        }
    }
    for (placed, ranges) in functions.iter().zip(&ranges) {
        let func = placed.item;
        let mut attributes = match origins.get(func.name.as_str()) {
            Some(&origin) => vec![(DW_AT_ABSTRACT_ORIGIN, Value::Entry(origin))],
            None => declaration(&func.name, &func.source.source.header),
        };
        attributes.extend([
            (DW_AT_LOW_PC, Value::Code(placed.section, placed.offset)),
            (DW_AT_HIGH_PC, Value::Number(func.size as u32)),
            (
                DW_AT_FRAME_BASE,
                Value::Expression(vec![DW_OP_CALL_FRAME_CFA]),
            ),
        ]);
        entries.open(DW_TAG_SUBPROGRAM, attributes);
        let mut writer = ScopeWriter {
            entries: &mut *entries,
            lists: &mut *lists,
            module,
            layout,
            func,
            section: placed.section,
            ranges,
            origins: &origins,
        };
        writer.contents(None);
        entries.close();
    }
}

fn declaration<'a>(name: &'a str, header: &Header, external: bool) -> Attributes<'a> {
    let mut attributes = vec![
        (DW_AT_NAME, Value::Text(name)),
        (DW_AT_DECL_FILE, Value::Number(FILE)),
        (DW_AT_DECL_LINE, Value::Number(header.line.number)),
    ];
    if external {
        attributes.push((DW_AT_EXTERNAL, Value::Flag));
    }
    attributes.extend(header.return_type.map(|ty| (DW_AT_TYPE, Value::Type(ty))));
    attributes
}

/// Writes what is in the scopes of one function.
struct ScopeWriter<'a> {
    entries: &'a mut Entries,
    lists: &'a mut RangeLists,
    module: &'a ModuleSource,
    layout: &'a Layout<'a>,
    func: &'a FunctionInfo,
    /// The section the function is in.
    section: usize,
    /// The code of each scope.
    ranges: &'a [Vec<Range>],
    origins: &'a Origins<'a>,
}

impl ScopeWriter<'_> {
    /// Writes the variables of `scope`, or of the function itself, and the scopes in it.
    fn contents(&mut self, scope: Option<ScopeId>) {
        write_globals(
            self.entries,
            self.module,
            self.layout,
            Some(self.func),
            scope,
        );
        let SourceMap {
            source,
            variable_offsets,
            ..
        } = &self.func.source;
        for (variable, &offset) in source.variables.iter().zip(variable_offsets) {
            if variable.declared.scope != scope {
                continue;
            }
            let mut location = vec![DW_OP_FBREG];
            sleb(&mut location, offset);
            let attributes = vec![
                (DW_AT_NAME, Value::Text(&variable.name)),
                (DW_AT_DECL_FILE, Value::Number(FILE)),
                (DW_AT_DECL_LINE, Value::Number(variable.declared.number)),
                (DW_AT_TYPE, Value::Type(variable.ty)),
                (DW_AT_LOCATION, Value::Expression(location)),
            ];
            let tag = if variable.is_parameter {
                DW_TAG_FORMAL_PARAMETER
            } else {
                DW_TAG_VARIABLE
            };
            self.entries.leaf(tag, attributes);
        }
        for (id, inner) in source.scopes.iter().enumerate() {
            if inner.at.scope == scope && !self.ranges[id].is_empty() {
                self.scope(ScopeId(id as u32), inner);
            }
        }
    }

    fn scope(&mut self, id: ScopeId, scope: &Scope) {
        let list = self
            .lists
            .add(&[(self.section, self.ranges[id.0 as usize].clone())]);
        let ranges = (
            DW_AT_RANGES,
            Value::SectionOffset(DebugTarget::Ranges, list),
        );
        match &scope.kind {
            ScopeKind::Block => self.entries.open(DW_TAG_LEXICAL_BLOCK, vec![ranges]),
            ScopeKind::InlinedCall { callee, .. } => {
                let origin = self.origins[callee.as_str()];
                let attributes = vec![
                    (DW_AT_ABSTRACT_ORIGIN, Value::Entry(origin)),
                    ranges,
                    (DW_AT_CALL_FILE, Value::Number(FILE)),
                    (DW_AT_CALL_LINE, Value::Number(scope.at.number)),
                ];
                self.entries.open(DW_TAG_INLINED_SUBROUTINE, attributes)
            }
        };
        self.contents(Some(id));
        self.entries.close();
    }
}

/// The lists of `.debug_rnglists` (DWARF 5, section 7.28).
#[derive(Default)]
struct RangeLists(DebugSection);

impl RangeLists {
    /// The length, the version, the sizes of an address and a segment selector, and the
    /// number of offsets that follow.
    const HEADER_SIZE: usize = 4 + 2 + 1 + 1 + 4;

    /// Adds a list of the ranges in each of some sections, and returns where it is.
    fn add(&mut self, sections: &[(usize, Vec<Range>)]) -> usize {
        const DW_RLE_END_OF_LIST: u8 = 0x00;
        const DW_RLE_OFFSET_PAIR: u8 = 0x04;
        const DW_RLE_BASE_ADDRESS: u8 = 0x05;
        let lists = &mut self.0;
        let at = Self::HEADER_SIZE + lists.bytes.len();
        for (section, ranges) in sections {
            lists.bytes.push(DW_RLE_BASE_ADDRESS);
            lists.address(DebugTarget::Section(*section), 0);
            for &(start, end) in ranges {
                lists.bytes.push(DW_RLE_OFFSET_PAIR);
                uleb(&mut lists.bytes, start as u32);
                uleb(&mut lists.bytes, end as u32);
            }
        }
        lists.bytes.push(DW_RLE_END_OF_LIST);
        at
    }

    fn into_section(self) -> DebugSection {
        let mut section = DebugSection::default();
        section.counted(|section| {
            section.bytes.extend(DWARF_VERSION);
            section.bytes.extend([ADDRESS_SIZE, 0, 0, 0, 0, 0]);
            section.bytes.extend(self.0.bytes);
        });
        let moved = |(at, target, offset)| (at + Self::HEADER_SIZE, target, offset);
        section.fields = self.0.fields.into_iter().map(moved).collect();
        section
    }
}
