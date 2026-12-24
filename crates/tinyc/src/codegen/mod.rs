use std::collections::{BTreeMap, HashMap, HashSet};

use blitzgen::emit::object::GlobalInfo;
use blitzgen::ir::builder::{FunctionBuilder, Value, Variable};
use blitzgen::ir::call_conv::CallConv;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::effectful::BlockId;
use blitzgen::ir::function::{Function, Placement, StackSlot};
use blitzgen::ir::op::TlsModel;
use blitzgen::ir::source::{GlobalVariable, SourceType};
use blitzgen::ir::types::Type;

use crate::ast::{CType, NakedFn, Program};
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
mod describe;
mod instructions;
use describe::SourceTypes;
mod initialize;
use initialize::Statics;
mod structs;
mod switch;
use switch::Switch;
mod stmts;
use stmts::compile_fn;
mod expr;
mod place;

/// A global variable, as the code that uses it has to know it.
pub(super) struct Global {
    pub(super) ty: CType,
    /// How to find it, when every thread has its own.
    pub(super) thread_local: Option<TlsModel>,
}

pub struct Codegen {
    pub functions: Vec<Function>,
    pub globals: Vec<GlobalInfo>,
    pub rodata: Vec<GlobalInfo>,
    pub naked_functions: Vec<NakedFn>,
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

/// A callee's declared interface, as the call site needs to see it.
///
/// A named struct rather than a tuple because the third field changes what the
/// first two mean: past `params.len()` a variadic call has no declared type to
/// convert to, and the default argument promotions apply instead.
pub(super) struct FnSig {
    pub(super) ret: CType,
    pub(super) params: Vec<CType>,
    pub(super) variadic: bool,
    pub(super) conv: CallConv,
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
    pub fn generate(program: Program, variables: Variables) -> Result<Codegen, TinyErr> {
        let struct_registry = program.structs;
        let mut source_types = (variables == Variables::Described).then(SourceTypes::default);
        let mut source_globals = Vec::new();

        // Pre-scan all function signatures before codegen.
        let mut fn_signatures: HashMap<String, FnSig> = HashMap::new();

        // Register extern declarations so they are callable with type-checking.
        for ext in &program.extern_decls {
            // Code of another compiler would look for a struct elsewhere.
            let is_defined = program.functions.iter().any(|func| func.name == ext.name);
            for param_ty in &ext.params {
                if param_ty.is_struct() && !is_defined {
                    return Err(err(
                        ext.span,
                        format!(
                            "extern function '{}' cannot have struct parameters",
                            ext.name
                        ),
                    ));
                }
            }
            fn_signatures.insert(
                ext.name.clone(),
                FnSig {
                    ret: ext.return_type.clone(),
                    params: ext.params.clone(),
                    variadic: ext.variadic,
                    conv: ext.conv,
                },
            );
        }

        for func in &program.functions {
            // Error on struct return types
            if func.return_type.is_struct() {
                return Err(err(
                    func.span,
                    format!("function '{}' cannot have struct return type", func.name),
                ));
            }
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
                FnSig {
                    ret: func.return_type.clone(),
                    params: param_types,
                    // A definition with `...` is rejected in the parser.
                    variadic: false,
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
                thread_local: ext_gvar.thread_local.then_some(TlsModel::InitialExec),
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

            // An initializer can hold its own variable's address.
            let global = Global {
                ty: gvar.ty.clone(),
                thread_local: gvar.thread_local.then_some(TlsModel::LocalExec),
            };
            global_types.insert(gvar.name.clone(), global);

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
                placement: Placement {
                    align: align.max(gvar.placement.align),
                    ..gvar.placement.clone()
                },
                thread_local: gvar.thread_local,
                init,
                addresses,
            });
            if let Some(types) = &mut source_types {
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

        for func in &program.functions {
            functions.push(compile_fn(
                func,
                &fn_signatures,
                &struct_registry,
                &global_types,
                &mut strings,
                source_types.as_mut(),
            )?);
        }
        Ok(Codegen {
            functions,
            globals,
            rodata: strings.rodata,
            naked_functions: program.naked_functions,
            source_types: source_types.map(|types| types.types).unwrap_or_default(),
            source_globals,
        })
    }
}

pub(super) struct LoopContext {
    /// Where `continue` goes. None in a switch that no loop is around.
    pub(super) continue_block: Option<BlockId>,
    pub(super) exit_block: BlockId,
}

pub(super) struct FnCtx<'b> {
    pub(super) builder: &'b mut FunctionBuilder,
    pub(super) locals: HashMap<String, Variable>,
    pub(super) local_types: HashMap<String, CType>,
    pub(super) stack_slots: HashMap<String, (StackSlot, CType)>,
    pub(super) addressed_vars: HashSet<String>,
    pub(super) fn_return_type: CType,
    pub(super) fn_signatures: &'b HashMap<String, FnSig>,
    pub(super) struct_registry: &'b StructRegistry,
    pub(super) global_types: &'b HashMap<String, Global>,
    pub(super) loop_stack: Vec<LoopContext>,
    switches: Vec<Switch>,
    /// The block of each label a `goto` or the label itself has named, and where.
    pub(super) labels: BTreeMap<String, (BlockId, Span)>,
    pub(super) defined_labels: HashSet<String>,
    pub(super) entry: BlockId,
    /// Whether the function has a label or a switch.
    pub(super) jumps_past_declarations: bool,
    pub(super) strings: &'b mut StringPool,
    /// The types described to debuggers, when variables are.
    source_types: Option<&'b mut SourceTypes>,
}

impl<'b> FnCtx<'b> {
    fn new(
        builder: &'b mut FunctionBuilder,
        fn_return_type: CType,
        fn_signatures: &'b HashMap<String, FnSig>,
        addressed_vars: HashSet<String>,
        struct_registry: &'b StructRegistry,
        global_types: &'b HashMap<String, Global>,
        strings: &'b mut StringPool,
    ) -> Self {
        let entry = builder
            .current_block()
            .expect("a builder starts in the entry");
        FnCtx {
            builder,
            locals: HashMap::new(),
            local_types: HashMap::new(),
            stack_slots: HashMap::new(),
            addressed_vars,
            fn_return_type,
            fn_signatures,
            struct_registry,
            global_types,
            loop_stack: Vec::new(),
            switches: Vec::new(),
            labels: BTreeMap::new(),
            defined_labels: HashSet::new(),
            entry,
            jumps_past_declarations: false,
            strings,
            source_types: None,
        }
    }

    /// Whether the variable `name` has to be in a stack slot.
    pub(super) fn lives_in_memory(&self, name: &str) -> bool {
        self.source_types.is_some() || self.addressed_vars.contains(name)
    }

    /// Makes `name` the object of type `ty` in `slot`.
    pub(super) fn bind_slot(&mut self, name: &str, ty: &CType, slot: StackSlot, param: bool) {
        self.stack_slots
            .insert(name.to_string(), (slot, ty.clone()));
        if let Some(types) = &mut self.source_types {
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
