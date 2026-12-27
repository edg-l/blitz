//! The source a function was written as, for debuggers: the line each operation is on,
//! the scopes it is in, and the variables kept in stack slots with their types.

use super::function::StackSlot;

/// One of the scopes of a function: an index into [`FunctionSource::scopes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScopeId(pub u32);

/// A line of the source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Line {
    /// Counted from 1. 0 is for code no line accounts for, as in the DWARF line table
    /// (DWARF 5, section 6.2.2).
    pub number: u32,
    /// The innermost scope the code was written in, when that is not the function's own.
    pub scope: Option<ScopeId>,
}

impl Line {
    pub const NONE: Line = Line::new(0);

    /// A line in the function's own scope.
    pub const fn new(number: u32) -> Line {
        Line {
            number,
            scope: None,
        }
    }

    /// This line, or `other` when there is none here.
    pub fn or(self, other: Line) -> Line {
        if self == Line::NONE { other } else { self }
    }
}

/// A part of a function's code that is a scope of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scope {
    pub kind: ScopeKind,
    /// Where it opens, or where the call was written. This says which scope it is in.
    pub at: Line,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopeKind {
    /// A block that declares variables.
    Block,
    /// A call of the function whose code stands in its place.
    InlinedCall { callee: String, header: Header },
}

/// What a debugger is told about a function apart from its code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Header {
    /// Where the function starts.
    pub line: Line,
    /// None for a function that returns nothing, or that was not described.
    pub return_type: Option<SourceTypeId>,
}

/// A variable that is in one stack slot for as long as its scope lasts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalVariable {
    pub name: String,
    pub ty: SourceTypeId,
    pub slot: StackSlot,
    /// Where it is declared, and in which scope.
    pub declared: Line,
    pub is_parameter: bool,
}

/// Where one of the function's own [`GlobalVariable`]s is declared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticVariable {
    /// [`GlobalVariable::symbol`].
    pub symbol: String,
    /// The innermost scope around it, when that is not the function's own.
    pub scope: Option<ScopeId>,
}

/// The source of a function.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FunctionSource {
    pub header: Header,
    /// The scopes that a [`Line`] of its code can name.
    pub scopes: Vec<Scope>,
    pub variables: Vec<LocalVariable>,
    /// Those of the module's variables with this for their function that are in a scope of it.
    pub statics: Vec<StaticVariable>,
}

/// A type of the source language: an index into [`ModuleSource::types`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SourceTypeId(pub u32);

/// How the bytes of a base type are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Signed,
    Unsigned,
    SignedChar,
    UnsignedChar,
    Float,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceType {
    Base {
        name: String,
        size: u32,
        encoding: Encoding,
    },
    /// A pointer, to nothing in particular when there is no type.
    Pointer(Option<SourceTypeId>),
    Array {
        element: SourceTypeId,
        count: u32,
    },
    /// A struct or a union. One without a name has an empty one, and so does a member
    /// whose own members count as the struct's.
    Struct {
        name: String,
        is_union: bool,
        size: u32,
        members: Vec<Member>,
    },
    Volatile(SourceTypeId),
    /// A function, which a pointer can point to.
    Function {
        /// None when it returns nothing.
        ret: Option<SourceTypeId>,
        params: Vec<SourceTypeId>,
        /// Whether `...` follows the parameters.
        variadic: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Member {
    pub name: String,
    pub ty: SourceTypeId,
    pub offset: u32,
    /// Which bits from the byte at `offset` on it has, for a bit-field.
    pub bits: Option<BitRange>,
}

/// Bits in memory, counted from the lowest of a byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitRange {
    pub start: u32,
    pub width: u32,
}

/// A global variable of the module, or one of a function that keeps its value between calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalVariable {
    /// The name in the source.
    pub name: String,
    /// The name of its [`GlobalInfo`](crate::emit::object::GlobalInfo).
    pub symbol: String,
    /// The function it is declared in, which is where a debugger shows it.
    pub function: Option<String>,
    pub ty: SourceTypeId,
    pub line: u32,
}

/// The file a module was compiled from, and what its functions share.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModuleSource {
    /// Where the compiler ran, which `name` is relative to.
    pub directory: String,
    pub name: String,
    /// One of the `DW_LANG` codes (DWARF 5, table 7.17).
    pub language: u16,
    pub types: Vec<SourceType>,
    pub globals: Vec<GlobalVariable>,
}
