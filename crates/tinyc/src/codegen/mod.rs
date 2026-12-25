use std::collections::{BTreeMap, HashMap, HashSet};

use blitzgen::emit::object::{GlobalAddress, GlobalInfo};
use blitzgen::ir::builder::{FunctionBuilder, Value, Variable};
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::effectful::BlockId;
use blitzgen::ir::function::{Function, Linkage, Placement, StackSlot};
use blitzgen::ir::op::{SymbolModel, TlsModel};
use blitzgen::ir::source::{GlobalVariable, SourceType};
use blitzgen::ir::types::Type;

use crate::ast::{CType, FunctionType, Jumps, NakedFn, Program, StartFunction};
use crate::error::TinyErr;
use crate::layout::StructRegistry;
use crate::lexer::Span;

pub(super) fn err(span: Span, msg: impl Into<String>) -> TinyErr {
    TinyErr {
        line: span.line,
        col: span.col,
        msg: msg.into(),
    }
}

mod asm;
mod atomics;
pub(crate) mod builtins;
mod convention;
mod describe;
mod instructions;
mod int128;
use convention::Returning;
use describe::SourceTypes;
use variadic::Unnamed;
pub(crate) use variadic::VA_LIST_TAG;
mod initialize;
use initialize::Statics;
mod structs;
mod switch;
use switch::Switch;
mod stmts;
use stmts::compile_fn;
mod expr;
mod place;
mod variadic;

/// A global variable, as the code that uses it has to know it.
pub(super) struct Global {
    pub(super) ty: CType,
    /// How to find it, when every thread has its own.
    pub(super) thread_local: Option<ThreadLocal>,
}

/// How the code finds a variable that every thread has its own of.
#[derive(Clone, Copy)]
pub(super) enum ThreadLocal {
    /// By a distance from the thread's block, which the program's loading settles.
    InProgram(TlsModel),
    /// By a call, wherever the module that holds it was loaded from.
    InLibrary,
}

/// What the code is for.
#[derive(Clone, Copy)]
pub struct Target {
    /// Its functions may use SSE registers.
    pub sse: bool,
    /// It can be in a shared library: it finds what another module can define by the global
    /// offset table.
    pub pic: bool,
}

pub struct Codegen {
    pub functions: Vec<Function>,
    pub globals: Vec<GlobalInfo>,
    pub rodata: Vec<GlobalInfo>,
    pub naked_functions: Vec<NakedFn>,
    /// The names that may be left without a definition.
    pub weak: HashSet<String>,
    /// What debuggers are told of the variables, when [`Variables::Described`].
    pub source_types: Vec<SourceType>,
    pub source_globals: Vec<GlobalVariable>,
}

/// Where a function's variables live.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Variables {
    /// In registers when nothing takes their address, which no debugger can follow.
    Undescribed,
    /// Each in a stack slot of its own, which debuggers are told of.
    Described,
}

/// The string literals emitted so far, and the numbering that names the next.
///
/// One value rather than three because the three only mean anything together:
/// `labels` answers whether a literal already has storage, and `next` names the
/// `.rodata` entry that is created when it does not.
#[derive(Default)]
pub(super) struct StringPool {
    pub(super) rodata: Vec<GlobalInfo>,
    pub(super) labels: HashMap<Vec<u8>, String>,
    pub(super) next: usize,
}

impl StringPool {
    /// The symbol of the string `bytes`, which is kept once with a null behind it.
    pub(super) fn label(&mut self, bytes: &[u8]) -> String {
        let mut data = bytes.to_vec();
        data.push(0);
        if let Some(known) = self.labels.get(&data) {
            return known.clone();
        }
        let label = format!(".L.str.{}", self.next);
        self.next += 1;
        self.rodata.push(GlobalInfo {
            name: label.clone(),
            size: data.len(),
            init: Some(data.clone()),
            ..Default::default()
        });
        self.labels.insert(data, label.clone());
        label
    }
}

impl Codegen {
    pub fn generate(
        program: Program,
        variables: Variables,
        target: Target,
    ) -> Result<Codegen, TinyErr> {
        let elsewhere = found_by_table(&program, target.pic);
        let struct_registry = program.structs;
        let mut source_types = (variables == Variables::Described).then(SourceTypes::default);
        let mut source_globals = Vec::new();

        // Pre-scan all function signatures before codegen.
        let mut fn_signatures: HashMap<String, FunctionType> = HashMap::new();

        // Register extern declarations so they are callable with type-checking.
        for ext in &program.extern_decls {
            fn_signatures.insert(ext.name.clone(), ext.ty.clone());
        }

        for func in &program.functions {
            let declared = fn_signatures.get(&func.name).map(|sig| sig.conv);
            if declared.is_some_and(|conv| conv != func.conv) {
                return Err(err(
                    func.span,
                    format!(
                        "function '{}' was declared with another calling convention",
                        func.name
                    ),
                ));
            }
            let param_types: Vec<CType> = func.params.iter().map(|(ty, _)| ty.clone()).collect();
            fn_signatures.insert(
                func.name.clone(),
                FunctionType {
                    ret: func.return_type.clone(),
                    params: param_types,
                    variadic: func.variadic,
                    conv: func.conv,
                },
            );
        }

        let mut functions = Vec::new();
        let mut globals = Vec::new();
        let mut strings = StringPool::default();
        let mut global_types: HashMap<String, Global> = HashMap::new();

        // An extern declaration makes no storage, and says nothing new of a variable that is
        // defined here as well.
        for ext_gvar in &program.extern_globals {
            let global = Global {
                ty: ext_gvar.ty.clone(),
                thread_local: ext_gvar
                    .thread_local
                    .then_some(target.thread_local(TlsModel::InitialExec)),
            };
            global_types.insert(ext_gvar.name.clone(), global);
        }

        let mut defined = HashSet::new();
        for gvar in &program.global_vars {
            // Check for duplicate global names.
            if fn_signatures.contains_key(&gvar.name) {
                return Err(err(
                    gvar.span,
                    format!(
                        "global variable '{}' conflicts with function name",
                        gvar.name
                    ),
                ));
            }
            if !defined.insert(&gvar.name) {
                return Err(err(
                    gvar.span,
                    format!("duplicate global variable '{}'", gvar.name),
                ));
            }

            let global = Global {
                ty: gvar.ty.clone(),
                thread_local: gvar
                    .thread_local
                    .then_some(target.thread_local(TlsModel::LocalExec)),
            };
            global_types.insert(gvar.name.clone(), global);
        }

        // An initializer can hold the address of any of them, its own variable's too.
        for gvar in &program.global_vars {
            let size = struct_registry.size_of(&gvar.ty) as usize;
            let align = struct_registry.alignment_of(&gvar.ty) as usize;
            let value = gvar
                .init
                .as_ref()
                .map(|items| {
                    let mut statics = Statics {
                        structs: &struct_registry,
                        strings: &mut strings,
                        globals: &global_types,
                        functions: &fn_signatures,
                    };
                    statics.value(&gvar.ty, items)
                })
                .transpose()?;
            let (init, addresses) = match value {
                Some(value) => (Some(value.bytes), value.addresses),
                None => (None, Vec::new()),
            };

            globals.push(GlobalInfo {
                name: gvar.name.clone(),
                size,
                linkage: gvar.linkage,
                placement: Placement {
                    align: align.max(gvar.placement.align),
                    ..gvar.placement.clone()
                },
                thread_local: gvar.thread_local,
                init,
                addresses,
            });
            // A compound literal has a name that no program can write, and none for a debugger.
            if let Some(types) = source_types
                .as_mut()
                .filter(|_| !gvar.name.starts_with('<'))
            {
                let (function, name) = gvar.declared_in.clone().unzip();
                source_globals.push(GlobalVariable {
                    name: name.unwrap_or_else(|| gvar.name.clone()),
                    symbol: gvar.name.clone(),
                    function,
                    ty: types.id(&gvar.ty, &struct_registry),
                    line: gvar.span.line,
                });
            }
        }

        globals.extend(program.start_functions.iter().map(called_by_loader));

        let declared = Declared {
            functions: &fn_signatures,
            structs: &struct_registry,
            globals: &global_types,
            returning_twice: &program.returning_twice,
            elsewhere: &elsewhere,
        };
        for func in &program.functions {
            functions.push(compile_fn(
                func,
                declared,
                &mut strings,
                source_types.as_mut(),
                target.sse,
            )?);
        }
        Ok(Codegen {
            functions,
            globals,
            rodata: strings.rodata,
            naked_functions: program.naked_functions,
            weak: program.weak,
            source_types: source_types.map(|types| types.types).unwrap_or_default(),
            source_globals,
        })
    }
}

impl Target {
    fn thread_local(self, in_program: TlsModel) -> ThreadLocal {
        if self.pic {
            ThreadLocal::InLibrary
        } else {
            ThreadLocal::InProgram(in_program)
        }
    }
}

/// The functions and variables whose addresses the code reads from the global offset table: the
/// weak ones that nothing may define, and in a library (`pic`) those another module can.
fn found_by_table(program: &Program, pic: bool) -> HashSet<String> {
    let variables = program.global_vars.iter().map(|g| (&g.name, g.linkage));
    let functions = program.functions.iter().map(|f| (&f.name, f.linkage));
    let naked = program.naked_functions.iter().map(|f| (&f.name, f.linkage));
    let defined: HashMap<&String, Linkage> = variables.chain(functions).chain(naked).collect();

    let declared = program.extern_decls.iter().map(|f| &f.name);
    let declared = declared.chain(program.extern_globals.iter().map(|g| &g.name));
    let names = defined.keys().copied().chain(declared);
    let is_elsewhere = |name: &&String| match defined.get(name) {
        Some(Linkage::Local | Linkage::Hidden) => false,
        Some(Linkage::Global | Linkage::Weak) => pic,
        None if program.weak.contains(*name) => true,
        None => pic && !program.hidden.contains(*name),
    };
    names.filter(is_elsewhere).cloned().collect()
}

/// The entry of the loader's list that makes it call `function`.
fn called_by_loader(function: &StartFunction) -> GlobalInfo {
    let StartFunction { name, section } = function;
    GlobalInfo {
        name: format!("{section}.{name}"),
        size: 8,
        linkage: Linkage::Local,
        placement: Placement {
            align: 8,
            section: Some(section.clone()),
        },
        init: Some(vec![0; 8]),
        addresses: vec![GlobalAddress {
            offset: 0,
            symbol: name.clone(),
            addend: 0,
        }],
        ..Default::default()
    }
}

pub(super) struct LoopContext {
    /// Where `continue` goes. None in a switch that no loop is around.
    pub(super) continue_block: Option<BlockId>,
    pub(super) exit_block: BlockId,
    /// How many arrays of variable length are in scope there.
    pub(super) varying: usize,
}

/// What a whole file declares.
#[derive(Clone, Copy)]
pub(super) struct Declared<'b> {
    pub(super) functions: &'b HashMap<String, FunctionType>,
    pub(super) structs: &'b StructRegistry,
    pub(super) globals: &'b HashMap<String, Global>,
    /// The functions that can return a second time.
    pub(super) returning_twice: &'b HashSet<String>,
    /// What [`found_by_table`] returns.
    pub(super) elsewhere: &'b HashSet<String>,
}

/// Where a variable in memory is.
#[derive(Debug, Clone, Copy)]
pub(super) enum Storage {
    Slot(StackSlot),
    /// At the address the caller passed a parameter at.
    Passed(Value),
}

pub(super) struct FnCtx<'b> {
    pub(super) builder: &'b mut FunctionBuilder,
    pub(super) locals: HashMap<String, Variable>,
    pub(super) local_types: HashMap<String, CType>,
    /// The variables that are in memory.
    pub(super) in_memory: HashMap<String, (Storage, CType)>,
    pub(super) addressed_vars: HashSet<String>,
    pub(super) fn_return_type: CType,
    returning: Returning,
    /// The arguments behind `...`, where the function takes some.
    unnamed: Option<Unnamed>,
    /// Where a struct that is returned in memory goes.
    pub(super) result_address: Option<Value>,
    pub(super) fn_signatures: &'b HashMap<String, FunctionType>,
    pub(super) struct_registry: &'b StructRegistry,
    pub(super) global_types: &'b HashMap<String, Global>,
    pub(super) loop_stack: Vec<LoopContext>,
    switches: Vec<Switch>,
    /// The block of each label a `goto` or the label itself has named, and where.
    pub(super) labels: BTreeMap<String, (BlockId, Span)>,
    pub(super) defined_labels: HashSet<String>,
    pub(super) entry: BlockId,
    pub(super) jumps: &'b Jumps,
    /// The block that jumps to a label by its number, and the variable with that.
    dispatch: Option<(BlockId, Variable)>,
    /// The halves of the 128-bit integers, by the values that stand for them.
    halves: HashMap<Value, [Value; 2]>,
    /// The variable with the high half of each local that is one, by that with the low half.
    high_halves: HashMap<Variable, Variable>,
    /// Where the stack ended before each array of variable length that is in scope.
    pub(super) varying: Vec<Variable>,
    pub(super) strings: &'b mut StringPool,
    /// The types described to debuggers, when variables are.
    source_types: Option<&'b mut SourceTypes>,
    returning_twice: &'b HashSet<String>,
    elsewhere: &'b HashSet<String>,
    /// Whether the next call is a `musttail` one.
    must_tail: bool,
    /// Whether one of those is called.
    pub(super) calls_returning_twice: bool,
}

impl<'b> FnCtx<'b> {
    fn new(
        builder: &'b mut FunctionBuilder,
        fn_return_type: CType,
        returning: Returning,
        declared: Declared<'b>,
        addressed_vars: HashSet<String>,
        jumps: &'b Jumps,
        strings: &'b mut StringPool,
    ) -> Self {
        let entry = builder
            .current_block()
            .expect("a builder starts in the entry");
        FnCtx {
            builder,
            locals: HashMap::new(),
            local_types: HashMap::new(),
            in_memory: HashMap::new(),
            addressed_vars,
            fn_return_type,
            returning,
            unnamed: None,
            result_address: None,
            fn_signatures: declared.functions,
            struct_registry: declared.structs,
            global_types: declared.globals,
            returning_twice: declared.returning_twice,
            elsewhere: declared.elsewhere,
            must_tail: false,
            calls_returning_twice: false,
            loop_stack: Vec::new(),
            switches: Vec::new(),
            labels: BTreeMap::new(),
            defined_labels: HashSet::new(),
            entry,
            jumps,
            dispatch: None,
            halves: HashMap::new(),
            high_halves: HashMap::new(),
            varying: Vec::new(),
            strings,
            source_types: None,
        }
    }

    /// The address of the function or variable `name`.
    pub(super) fn symbol_address(&mut self, name: &str) -> Value {
        let model = if self.elsewhere.contains(name) {
            SymbolModel::Got
        } else {
            SymbolModel::Direct
        };
        self.builder.symbol_addr(name, model)
    }

    /// Whether the variable `name` has to be in a stack slot.
    pub(super) fn lives_in_memory(&self, name: &str) -> bool {
        self.source_types.is_some() || self.addressed_vars.contains(name)
    }

    /// Makes `name` the object of type `ty` in `slot`.
    pub(super) fn bind_slot(&mut self, name: &str, ty: &CType, slot: StackSlot, param: bool) {
        self.in_memory
            .insert(name.to_string(), (Storage::Slot(slot), ty.clone()));
        // A name with a dot is one the parser made up.
        if let Some(types) = self.source_types.as_mut().filter(|_| !name.contains('.')) {
            let ty = types.id(ty, self.struct_registry);
            self.builder.describe_variable(name, ty, slot, param);
        }
    }

    pub(super) fn is_terminated(&self) -> bool {
        self.builder.is_current_block_terminated()
    }

    /// Sign-extend, zero-extend, or truncate `val` from `from` to `to`.
    pub(super) fn emit_convert(&mut self, val: Value, from: &CType, to: &CType) -> Value {
        if from == to {
            return val;
        }
        if from.is_struct() || to.is_struct() {
            panic!("emit_convert() called with struct type");
        }
        if from.is_wide() || to.is_wide() {
            return self.convert_wide(val, from, to);
        }

        // Pointer <-> float: compile error (caught at codegen level).
        if (from.is_pointer() && to.is_float()) || (from.is_float() && to.is_pointer()) {
            panic!("cannot convert between pointer and float types");
        }

        // Float <-> float conversions.
        if from.is_float() && to.is_float() {
            return if *from == CType::Float && *to == CType::Double {
                self.builder.float_ext(val)
            } else {
                // Double -> Float
                self.builder.float_trunc(val)
            };
        }

        // Integer -> float conversion.
        if from.is_integer() && to.is_float() {
            let target = to.to_ir_type().unwrap();
            return if from.is_unsigned() {
                self.builder.uint_to_float(val, target)
            } else {
                self.builder.int_to_float(val, target)
            };
        }

        // Float -> integer conversion.
        if from.is_float() && to.is_integer() {
            let target = to.to_ir_type().unwrap();
            return if to.is_unsigned() {
                self.builder.float_to_uint(val, target)
            } else {
                self.builder.float_to_int(val, target)
            };
        }

        // Pointer-to-pointer: identity (both I64).
        if from.is_pointer() && to.is_pointer() {
            return val;
        }
        // As gcc has it, an integer that becomes a pointer is extended by its own sign.
        if to.is_pointer() && from.is_integer() {
            let long = if from.is_signed() {
                CType::Long
            } else {
                CType::ULong
            };
            return self.emit_convert(val, from, &long);
        }
        // Pointer-to-integer: truncate or reinterpret as needed.
        if from.is_pointer() && to.is_integer() {
            let to_w = to.bit_width();
            if to_w < 64 {
                return self.builder.trunc(val, to.to_ir_type().unwrap());
            }
            return val;
        }
        let from_w = from.bit_width();
        let to_w = to.bit_width();
        let target = to.to_ir_type().unwrap();
        if to_w > from_w {
            if from.is_signed() {
                self.builder.sext(val, target)
            } else {
                self.builder.zext(val, target)
            }
        } else if to_w < from_w {
            self.builder.trunc(val, target)
        } else {
            // Same width, different signedness: reinterpret, no IR op.
            val
        }
    }

    /// Apply integer promotion (Char/Short/UChar/UShort -> Int).
    pub(super) fn emit_promote(&mut self, val: Value, ty: &CType) -> (Value, CType) {
        let promoted = ty.promoted();
        if promoted != *ty {
            let val = self.emit_convert(val, ty, &promoted);
            (val, promoted)
        } else {
            (val, promoted)
        }
    }

    /// Promote both operands then convert to their usual arithmetic common type.
    pub(super) fn emit_usual_conversion(
        &mut self,
        lv: Value,
        lt: &CType,
        rv: Value,
        rt: &CType,
    ) -> (Value, Value, CType) {
        let (lv, lt) = self.emit_promote(lv, lt);
        let (rv, rt) = self.emit_promote(rv, rt);
        let common = CType::usual_arithmetic_conversion(&lt, &rt);
        let lv = self.emit_convert(lv, &lt, &common);
        let rv = self.emit_convert(rv, &rt, &common);
        (lv, rv, common)
    }

    /// Emit icmp+select yielding an I32 0/1 value (C standard: comparison yields int).
    pub(super) fn emit_icmp_val(&mut self, cc: CondCode, a: Value, b: Value) -> Value {
        // The comparison canonicalizes its operands and flips the condition
        // with them, so the select has to test what was emitted.
        let (flags, cc) = self.builder.icmp_canonical(cc, a, b);
        let one = self.builder.iconst(1, Type::I32);
        let zero = self.builder.iconst(0, Type::I32);
        self.builder.select(cc, flags, one, zero)
    }

    /// Emit fcmp+select yielding an I32 0/1 value for float comparisons.
    /// Handles NaN correctly per IEEE 754 using only NaN-safe Ugt/Uge CCs:
    /// - Eq: (a >= b) AND (b >= a) -- both NaN-safe, true iff equal and ordered
    /// - Ne: NOT((a >= b) AND (b >= a)) -- true iff unequal or NaN
    /// - Lt/Le: swap operands and use Ugt/Uge
    /// - Gt/Ge: already NaN-safe with Ugt/Uge
    pub(super) fn emit_fcmp_val(&mut self, cc: CondCode, a: Value, b: Value) -> Value {
        let one = self.builder.iconst(1, Type::I32);
        let zero = self.builder.iconst(0, Type::I32);
        match cc {
            CondCode::Eq => {
                // ordered-equal: use fcmp_to_int with OrdEq (Setcc path, no Cmov)
                self.builder.fcmp_to_int(CondCode::OrdEq, a, b)
            }
            CondCode::Ne => {
                // unordered-not-equal: use fcmp_to_int with UnordNe (Setcc path, no Cmov)
                self.builder.fcmp_to_int(CondCode::UnordNe, a, b)
            }
            CondCode::Ult => {
                // ordered-less-than: swap operands, use Ugt (JA is NaN-safe)
                let flags = self.builder.fcmp(CondCode::Ugt, b, a);
                self.builder.select(CondCode::Ugt, flags, one, zero)
            }
            CondCode::Ule => {
                // ordered-less-or-equal: swap operands, use Uge (JAE is NaN-safe)
                let flags = self.builder.fcmp(CondCode::Uge, b, a);
                self.builder.select(CondCode::Uge, flags, one, zero)
            }
            _ => {
                // Ugt (JA) and Uge (JAE) are already NaN-safe
                let flags = self.builder.fcmp(cc, a, b);
                self.builder.select(cc, flags, one, zero)
            }
        }
    }
}
