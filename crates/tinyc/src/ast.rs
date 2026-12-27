use crate::asm::AsmStmt;
use crate::initializer::Item;
use crate::layout::StructRegistry;
use crate::lexer::Span;
use blitzgen::ir::call_conv::CallConv;
use blitzgen::ir::function::{Inlining, Linkage, Placement};
use blitzgen::ir::types::Type;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CType {
    Void,
    Char,   // i8, signed
    Short,  // i16
    Int,    // i32
    Long,   // i64
    UChar,  // u8
    UShort, // u16
    UInt,   // u32
    ULong,  // u64
    /// `__int128`.
    Int128,
    UInt128,
    Float,  // f32
    Double, // f64
    Ptr(Box<CType>),
    Struct(String),
    Array(Box<CType>, usize),
    Function(Box<FunctionType>),
    /// A volatile scalar. Only an object has this type, as a declaration or a
    /// pointer's target: reading it yields the unqualified type (C17 6.3.2.1p2).
    Volatile(Box<CType>),
}

/// What the callers of a function have to know of it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FunctionType {
    pub ret: CType,
    pub params: Vec<CType>,
    /// Declared with a trailing `...`, for whose arguments there is no type to convert to.
    pub variadic: bool,
    pub conv: CallConv,
}

impl CType {
    /// The type of the value an object of this type holds.
    pub fn unqualified(&self) -> &CType {
        match self {
            CType::Volatile(inner) => inner,
            _ => self,
        }
    }

    pub fn is_volatile(&self) -> bool {
        matches!(self, CType::Volatile(_))
    }

    pub fn to_ir_type(&self) -> Option<Type> {
        match self {
            CType::Volatile(inner) => inner.to_ir_type(),
            CType::Void => None,
            CType::Char | CType::UChar => Some(Type::I8),
            CType::Short | CType::UShort => Some(Type::I16),
            CType::Int | CType::UInt => Some(Type::I32),
            CType::Long | CType::ULong => Some(Type::I64),
            CType::Float => Some(Type::F32),
            CType::Double => Some(Type::F64),
            CType::Ptr(_) => Some(Type::I64),
            CType::Int128 | CType::UInt128 => None,
            CType::Struct(_) => None,
            CType::Array(_, _) | CType::Function(_) => None,
        }
    }

    pub fn bit_width(&self) -> u32 {
        match self {
            CType::Volatile(inner) => inner.bit_width(),
            CType::Void => panic!("bit_width called on Void"),
            CType::Char | CType::UChar => 8,
            CType::Short | CType::UShort => 16,
            CType::Int | CType::UInt | CType::Float => 32,
            CType::Long | CType::ULong | CType::Double | CType::Ptr(_) => 64,
            CType::Int128 | CType::UInt128 => 128,
            CType::Struct(_) => panic!("use StructRegistry::byte_size()"),
            CType::Array(_, _) => panic!("use array_total_byte_size()"),
            CType::Function(_) => panic!("a function has no size"),
        }
    }

    /// The width of a scalar, and `None` for anything else.
    pub fn bit_width_if_scalar(&self) -> Option<u32> {
        let is_scalar = !matches!(
            self,
            CType::Void | CType::Struct(_) | CType::Array(..) | CType::Function(_)
        );
        is_scalar.then(|| self.bit_width())
    }

    pub fn is_unsigned(&self) -> bool {
        matches!(
            self,
            CType::UChar
                | CType::UShort
                | CType::UInt
                | CType::ULong
                | CType::UInt128
                | CType::Ptr(_)
        )
    }

    pub fn is_signed(&self) -> bool {
        matches!(
            self,
            CType::Char | CType::Short | CType::Int | CType::Long | CType::Int128
        )
    }

    /// Whether it has 128 bits, more than the IR has integers of.
    pub fn is_wide(&self) -> bool {
        matches!(self, CType::Int128 | CType::UInt128)
    }

    pub fn is_float(&self) -> bool {
        matches!(self, CType::Float | CType::Double)
    }

    pub fn is_integer(&self) -> bool {
        !matches!(
            self,
            CType::Void
                | CType::Float
                | CType::Double
                | CType::Ptr(_)
                | CType::Struct(_)
                | CType::Array(_, _)
                | CType::Function(_)
                | CType::Volatile(_)
        )
    }

    pub fn is_pointer(&self) -> bool {
        matches!(self, CType::Ptr(_))
    }

    pub fn is_struct(&self) -> bool {
        matches!(self, CType::Struct(_))
    }

    pub fn struct_name(&self) -> Option<&str> {
        match self {
            CType::Struct(name) => Some(name),
            _ => None,
        }
    }

    pub fn is_array(&self) -> bool {
        matches!(self, CType::Array(_, _))
    }

    pub fn is_function(&self) -> bool {
        matches!(self, CType::Function(_))
    }

    pub fn array_element(&self) -> &CType {
        match self {
            CType::Array(elem, _) => elem,
            _ => panic!("array_element() called on non-array type {:?}", self),
        }
    }

    pub fn array_len(&self) -> usize {
        match self {
            CType::Array(_, count) => *count,
            _ => panic!("array_len() called on non-array type {:?}", self),
        }
    }

    /// The type of the value of an expression of this type: an array gives a pointer to its
    /// first element and a function a pointer to itself (C17 6.3.2.1p3-4).
    pub fn decay(&self) -> CType {
        match self {
            CType::Array(elem, _) => CType::Ptr(elem.clone()),
            CType::Function(_) => CType::Ptr(Box::new(self.clone())),
            other => other.clone(),
        }
    }

    pub fn pointee(&self) -> &CType {
        match self {
            CType::Ptr(inner) => inner,
            _ => panic!("pointee() called on non-pointer type {:?}", self),
        }
    }

    pub fn pointee_size(&self) -> u32 {
        match self {
            CType::Ptr(inner) => {
                if *inner.as_ref() == CType::Void {
                    panic!("pointee_size() called on void*");
                }
                if inner.is_struct() {
                    panic!("pointee_size() on struct pointer: use StructRegistry");
                }
                if inner.is_array() {
                    panic!("pointee_size() on array pointer: use array_total_byte_size");
                }
                inner.bit_width() / 8
            }
            _ => panic!("pointee_size() called on non-pointer type {:?}", self),
        }
    }

    /// Integer conversion rank per C standard.
    pub fn rank(&self) -> u8 {
        match self {
            CType::Volatile(_) => panic!("rank() called on a volatile object type"),
            CType::Void => 0,
            CType::Char | CType::UChar => 1,
            CType::Short | CType::UShort => 2,
            CType::Int | CType::UInt => 3,
            CType::Long | CType::ULong => 4,
            CType::Int128 | CType::UInt128 => 5,
            CType::Ptr(_) => 6,
            CType::Float => panic!("rank() called on float type"),
            CType::Double => panic!("rank() called on double type"),
            CType::Struct(_) => panic!("rank() called on struct type"),
            CType::Array(_, _) => panic!("rank() called on array type"),
            CType::Function(_) => panic!("rank() called on function type"),
        }
    }

    /// Integer promotion per C standard 6.3.1.1: Char/Short/UChar/UShort -> Int.
    /// Float/Double pass through unchanged.
    pub fn promoted(&self) -> CType {
        match self {
            CType::Char | CType::Short | CType::UChar | CType::UShort => CType::Int,
            CType::Struct(_) => panic!("promoted() called on struct type"),
            CType::Array(_, _) => panic!("promoted() called on array type"),
            other => other.clone(),
        }
    }

    /// Usual arithmetic conversion per C standard 6.3.1.8.
    /// Both inputs should already be promoted.
    pub fn usual_arithmetic_conversion(a: &CType, b: &CType) -> CType {
        // If either operand is a pointer, return the pointer type unchanged.
        if a.is_pointer() {
            return a.clone();
        }
        if b.is_pointer() {
            return b.clone();
        }

        // Float promotions take priority: double > float > integer types.
        if matches!(a, CType::Double) || matches!(b, CType::Double) {
            return CType::Double;
        }
        if matches!(a, CType::Float) || matches!(b, CType::Float) {
            return CType::Float;
        }

        if a == b {
            return a.clone();
        }
        if a.is_unsigned() == b.is_unsigned() {
            // Same signedness: return higher rank.
            if a.rank() >= b.rank() {
                a.clone()
            } else {
                b.clone()
            }
        } else {
            let (unsigned, signed) = if a.is_unsigned() { (a, b) } else { (b, a) };
            if unsigned.rank() >= signed.rank() {
                unsigned.clone()
            } else if signed.bit_width() > unsigned.bit_width() {
                // Signed type can represent all values of unsigned type.
                signed.clone()
            } else {
                // Return unsigned version of the signed type.
                match signed {
                    CType::Int => CType::UInt,
                    CType::Long => CType::ULong,
                    // Char/Short are already handled by promotion before this call.
                    _ => unreachable!(),
                }
            }
        }
    }
}

/// An integer constant and the type C gives it.
///
/// `bits` is the value as the type's bits, sign-extended to 128 when the type is
/// signed and zero-extended when it is not: `0xFFFFFFFFu` is `UInt` with bits
/// `0xFFFF_FFFF`, `'\x80'` is `Int` with bits `-128`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntConst {
    pub bits: i128,
    pub ty: CType,
}

impl IntConst {
    pub fn int(value: i32) -> Self {
        Self {
            bits: value.into(),
            ty: CType::Int,
        }
    }

    /// The type of an integer literal (C17 6.4.4.1p5): the first entry of the
    /// list its suffix and base select that can represent the value. A decimal
    /// constant without `u` never becomes unsigned, so one past `LONG_MAX` has
    /// no type and this returns `None`.
    pub fn from_literal(value: u64, decimal: bool, unsigned: bool, long: bool) -> Option<Self> {
        use CType::{Int, Long, UInt, ULong};
        let candidates = match (decimal, unsigned, long) {
            (true, false, false) => vec![Int, Long],
            (true, false, true) => vec![Long],
            (false, false, false) => vec![Int, UInt, Long, ULong],
            (false, false, true) => vec![Long, ULong],
            (_, true, false) => vec![UInt, ULong],
            (_, true, true) => vec![ULong],
        };
        let fits = |ty: &CType| match ty {
            Int => value <= i32::MAX as u64,
            UInt => value <= u64::from(u32::MAX),
            Long => value <= i64::MAX as u64,
            ULong => true,
            _ => unreachable!("not an integer constant type"),
        };
        let ty = candidates.into_iter().find(fits)?;
        Some(Self {
            bits: value.into(),
            ty,
        })
    }

    /// A character constant: type `int`, and the value of the byte read as a
    /// `char`, which is signed here (6.4.4.4p10), so `'\xff'` is -1 as gcc has it.
    pub fn char_constant(byte: u8) -> Self {
        Self::int(i32::from(byte as i8))
    }
}

pub struct ExternDecl {
    pub name: String,
    pub ty: FunctionType,
    pub span: Span,
}

pub struct GlobalVar {
    pub name: String,
    /// For a `static` variable of a function, that function and the variable's own name.
    pub declared_in: Option<(String, String)>,
    pub ty: CType,
    pub init: Option<Vec<Item>>,
    pub linkage: Linkage,
    pub placement: Placement,
    pub thread_local: bool,
    pub span: Span,
}

pub struct ExternGlobalVar {
    pub name: String,
    pub ty: CType,
    pub thread_local: bool,
    pub span: Span,
}

#[derive(Default)]
pub struct Program {
    pub functions: Vec<FnDef>,
    pub naked_functions: Vec<NakedFn>,
    pub extern_decls: Vec<ExternDecl>,
    pub extern_globals: Vec<ExternGlobalVar>,
    pub structs: StructRegistry,
    pub global_vars: Vec<GlobalVar>,
    /// The functions that are `__attribute__((returns_twice))`.
    pub returning_twice: HashSet<String>,
    /// The names declared `__attribute__((weak))`.
    pub weak: HashSet<String>,
    /// The names declared `__attribute__((visibility("hidden")))`.
    pub hidden: HashSet<String>,
    pub start_functions: Vec<StartFunction>,
}

/// A function that runs before `main` or after it: `__attribute__((constructor))` or
/// `destructor`.
pub struct StartFunction {
    pub name: String,
    /// The section whose addresses the loader calls, which orders them by the priority in its
    /// name.
    pub section: String,
}

/// A function whose body is only assembly: `__attribute__((naked))`.
pub struct NakedFn {
    pub name: String,
    /// The text of its `asm` statements, a line each.
    pub text: String,
    pub linkage: Linkage,
    pub placement: Placement,
    pub span: Span,
}

pub struct FnDef {
    pub name: String,
    pub return_type: CType,
    pub params: Vec<(CType, String)>,
    pub variadic: bool,
    pub body: Vec<Stmt>,
    pub inlining: Inlining,
    pub linkage: Linkage,
    pub conv: CallConv,
    pub placement: Placement,
    pub span: Span,
    /// Where the body opens.
    pub body_span: Span,
    pub jumps: Jumps,
}

/// The labels and switches of a function, for what a jump to one of them passes by.
#[derive(Default)]
pub struct Jumps {
    /// Whether there are any.
    pub has_targets: bool,
    /// How many arrays of variable length are in scope at each label.
    pub varying: HashMap<String, usize>,
    /// The labels whose address is taken. That address is the label's number here, from 1.
    pub addressed: Vec<(String, Span)>,
    /// How many `goto *` there are.
    pub computed: usize,
    /// The `static` arrays of label addresses, by the name of the global.
    pub tables: HashMap<String, LabelTable>,
}

/// A `static` array whose elements are all addresses of labels.
pub struct LabelTable {
    /// The number of each element's label, and 0 for one without.
    pub labels: Vec<usize>,
    /// How often the function names it.
    pub mentions: Cell<usize>,
    /// How many of those are the table of a `goto *table[index]`.
    pub jumps: usize,
}

impl Jumps {
    /// The table every `goto *` goes through. Nothing else names it, so that nothing writes it.
    pub fn only_table(&self) -> Option<&LabelTable> {
        let is_only = |table: &&LabelTable| {
            table.jumps == self.computed && table.mentions.get() == table.jumps
        };
        self.tables
            .values()
            .find(is_only)
            .filter(|_| self.computed > 0)
    }
}

#[derive(Clone)]
pub enum Stmt {
    Return(Option<SpannedExpr>, Span),
    /// `__attribute__((musttail)) return f(...);`
    TailCall(SpannedExpr, Span),
    If {
        cond: SpannedExpr,
        then_body: Vec<Stmt>,
        else_body: Option<Vec<Stmt>>,
        span: Span,
    },
    While {
        cond: SpannedExpr,
        body: Vec<Stmt>,
        span: Span,
    },
    For {
        cond: SpannedExpr,
        update: Option<SpannedExpr>,
        body: Vec<Stmt>,
        span: Span,
    },
    DoWhile {
        body: Vec<Stmt>,
        cond: SpannedExpr,
        span: Span,
    },
    VarDecl {
        ty: CType,
        name: String,
        /// What `_Alignas` or `aligned` asks for past the alignment of the type, or zero.
        align: u32,
        init: Option<Vec<Item>>,
        span: Span,
    },
    /// Its body holds the `Case` and `Default` that are not in a switch of their own.
    Switch {
        value: SpannedExpr,
        body: Vec<Stmt>,
        span: Span,
    },
    Case(i64, Span),
    Default(Span),
    Label(String, Span),
    Goto(String, Span),
    /// `goto *label;`, where `label` is the address of one.
    GotoAddress(SpannedExpr, Span),
    /// Points the variable `name` at `size` bytes of stack, which are freed at the end of the
    /// block.
    Allocate {
        name: String,
        size: SpannedExpr,
        span: Span,
    },
    Break(Span),
    Continue(Span),
    ExprStmt(SpannedExpr, Span),
    Asm(AsmStmt, Span),
    /// Where the variable of the program with this name is declared in a function.
    Static(String, Span),
    /// A bare compound statement, `{ ... }`. Its own scope, so a declaration
    /// inside it shadows for the block and no longer.
    Block(Vec<Stmt>, Span),
}

impl Stmt {
    /// The statements inside it.
    pub fn bodies(&self) -> Vec<&[Stmt]> {
        match self {
            Stmt::Block(body, _)
            | Stmt::While { body, .. }
            | Stmt::For { body, .. }
            | Stmt::DoWhile { body, .. }
            | Stmt::Switch { body, .. } => vec![body],
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                let mut bodies: Vec<&[Stmt]> = vec![then_body];
                bodies.extend(else_body.as_deref());
                bodies
            }
            _ => Vec::new(),
        }
    }

    /// Whether a jump from outside can lead into it.
    pub fn holds_label(&self) -> bool {
        self.holds(|stmt| matches!(stmt, Stmt::Label(..))) || self.holds_case()
    }

    fn holds(&self, is_wanted: fn(&Stmt) -> bool) -> bool {
        let inside = |body: &[Stmt]| body.iter().any(|stmt| stmt.holds(is_wanted));
        is_wanted(self) || self.bodies().into_iter().any(inside)
    }

    /// Whether it holds a case of the switch around it.
    fn holds_case(&self) -> bool {
        let inside = |body: &[Stmt]| body.iter().any(Stmt::holds_case);
        match self {
            Stmt::Case(..) | Stmt::Default(_) => true,
            Stmt::Switch { .. } => false,
            _ => self.bodies().into_iter().any(inside),
        }
    }

    pub fn span(&self) -> Span {
        match self {
            Stmt::If { span, .. }
            | Stmt::While { span, .. }
            | Stmt::For { span, .. }
            | Stmt::DoWhile { span, .. }
            | Stmt::VarDecl { span, .. }
            | Stmt::Switch { span, .. }
            | Stmt::Case(_, span)
            | Stmt::Default(span)
            | Stmt::Label(_, span)
            | Stmt::Goto(_, span)
            | Stmt::GotoAddress(_, span)
            | Stmt::Allocate { span, .. }
            | Stmt::Return(_, span)
            | Stmt::TailCall(_, span)
            | Stmt::Break(span)
            | Stmt::Continue(span)
            | Stmt::ExprStmt(_, span)
            | Stmt::Asm(_, span)
            | Stmt::Static(_, span)
            | Stmt::Block(_, span) => *span,
        }
    }
}

#[derive(Clone)]
pub struct SpannedExpr {
    pub expr: Expr,
    pub span: Span,
}

impl SpannedExpr {
    pub fn new(expr: Expr, span: Span) -> Self {
        Self { expr, span }
    }
}

#[derive(Clone)]
pub enum Expr {
    IntLit(IntConst),
    /// Float literal: (bits as u64, has_f_suffix). If has_f_suffix, type is float; otherwise double.
    FloatLit(u64, bool),
    StringLit(Vec<u8>),
    Var(String),
    BinOp {
        op: BinOp,
        lhs: Box<SpannedExpr>,
        rhs: Box<SpannedExpr>,
    },
    UnaryOp {
        op: UnaryOp,
        expr: Box<SpannedExpr>,
    },
    /// A call of a function, or of what the compiler has built in under a function's name.
    Call {
        callee: Box<SpannedExpr>,
        args: Vec<SpannedExpr>,
    },
    /// `__builtin_va_arg(list, ty)`.
    VaArg {
        list: Box<SpannedExpr>,
        ty: CType,
    },
    Cast {
        ty: CType,
        expr: Box<SpannedExpr>,
    },
    Sizeof(CType),
    /// `(type){...}`: an object of its own with what is in the braces (C17 6.5.2.5).
    CompoundLiteral {
        ty: CType,
        init: Vec<Item>,
    },
    Index {
        base: Box<SpannedExpr>,
        index: Box<SpannedExpr>,
    },
    FieldAccess {
        expr: Box<SpannedExpr>,
        field: String,
    },
    Ternary {
        cond: Box<SpannedExpr>,
        then_expr: Box<SpannedExpr>,
        else_expr: Box<SpannedExpr>,
    },
    PreIncrement(Box<SpannedExpr>),
    PreDecrement(Box<SpannedExpr>),
    PostIncrement(Box<SpannedExpr>),
    PostDecrement(Box<SpannedExpr>),
    /// `target = value`, or `target op= value` with `op` set (C17 6.5.16).
    /// `target` is evaluated once, which is what makes `a[i++] += 1` differ
    /// from `a[i++] = a[i++] + 1`. Its value is the target's after the store.
    Assign {
        target: Box<SpannedExpr>,
        op: Option<BinOp>,
        value: Box<SpannedExpr>,
    },
    /// Comma operator: evaluates left operand (discarding result), then right operand.
    /// Returns the value of the right operand. Left-to-right associativity.
    /// Example: `(a = 1, b = 2, a + b)` returns `a + b` after both assignments.
    Comma(Box<SpannedExpr>, Box<SpannedExpr>),
    /// `({ ... })`, gcc's statement expression. Its value is that of the last statement, when
    /// that is an expression.
    Block {
        body: Vec<Stmt>,
        /// The type of the value, where it is known without compiling it.
        ty: Option<CType>,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Debug, Clone, Copy)]
pub enum UnaryOp {
    /// Only promotes its operand (6.5.3.3p2).
    Plus,
    Neg,
    Not,
    BitNot,
    Deref,
    AddrOf,
}
