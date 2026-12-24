//! What a declaration gives an object: storage, and the values of its initializer.

use std::collections::HashMap;

use blitzgen::emit::object::GlobalAddress;
use blitzgen::ir::builder::Value;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::types::Type;

use crate::ast::{BinOp, CType, Expr, FunctionType, SpannedExpr, UnaryOp};
use crate::constant::{Constant, evaluate};
use crate::error::TinyErr;
use crate::initializer::Item;
use crate::layout::{Bits, StructRegistry};
use crate::lexer::Span;

use super::structs::emit_struct_copy;
use super::{FnCtx, Global, StringPool, err};

/// The most bytes that are set to zero without a loop.
const INLINE_ZEROS: u32 = 128;

impl FnCtx<'_> {
    /// Declares the variable `name`, which starts out as `init` says.
    pub(super) fn compile_variable(
        &mut self,
        name: &str,
        ty: &CType,
        init: Option<&[Item]>,
    ) -> Result<(), TinyErr> {
        self.declare_variable(name, ty);
        if ty.is_array() || ty.is_struct() {
            let Some(items) = init else { return Ok(()) };
            let addr = self
                .address_of(name)
                .expect("an array or a struct is in memory");
            return self.initialize_object(addr, ty, items);
        }
        let value = match init {
            Some([item, ..]) => {
                let (value, from) = self.compile_expr(&item.value)?;
                Some(self.emit_convert(value, &from, ty.unqualified()))
            }
            Some([]) => Some(self.zero_of(ty)),
            None => None,
        };
        if let Some(addr) = self.address_of(name) {
            if let Some(value) = value {
                self.store_object(addr, ty, value);
            }
        } else {
            let value = value.unwrap_or_else(|| self.zero_of(ty));
            self.builder.def_var(self.locals[name], value);
        }
        Ok(())
    }

    /// Gives the variable `name` its storage. It hides the one that had the name.
    pub(super) fn declare_variable(&mut self, name: &str, ty: &CType) {
        self.in_memory.remove(name);
        self.locals.remove(name);
        self.local_types.remove(name);
        let is_aggregate = ty.is_array() || ty.is_struct();
        if is_aggregate || self.lives_in_memory(name) {
            let alignment = if is_aggregate {
                self.struct_registry.alignment_of(ty)
            } else {
                8
            };
            let size = self.struct_registry.size_of(ty);
            let slot = self.builder.create_stack_slot(size, alignment);
            self.bind_slot(name, ty, slot, false);
        } else {
            let var = self
                .builder
                .declare_var(ty.to_ir_type().expect("a scalar type"));
            // What a use reads that a jump past the declaration leads to is indeterminate
            // (C17, section 6.2.4p6), and here it is zero.
            if self.jumps_past_declarations
                && let Some(current) = self.builder.current_block()
            {
                self.builder.set_block(self.entry);
                let zero = self.zero_of(ty);
                self.builder.def_var(var, zero);
                self.builder.set_block(current);
            }
            self.locals.insert(name.to_string(), var);
            self.local_types.insert(name.to_string(), ty.clone());
        }
    }

    /// Makes the object of a compound literal and returns its address. There is one for each
    /// place in the source, which every evaluation sets anew.
    pub(super) fn compile_compound_literal(
        &mut self,
        ty: &CType,
        items: &[Item],
    ) -> Result<Value, TinyErr> {
        let size = self.struct_registry.size_of(ty);
        let alignment = self.struct_registry.alignment_of(ty);
        let slot = self.builder.create_stack_slot(size, alignment);
        let addr = self.builder.stack_addr(slot);
        self.initialize_object(addr, ty, items)?;
        Ok(addr)
    }

    fn zero_of(&mut self, ty: &CType) -> Value {
        match ty.unqualified() {
            CType::Float => self.builder.fconst_f32(0.0),
            CType::Double => self.builder.fconst(0.0),
            ty => self
                .builder
                .iconst(0, ty.to_ir_type().expect("a scalar type")),
        }
    }

    /// Writes `items` to the object of type `ty` at `addr`, and zeros where none goes
    /// (C17, section 6.7.9p21).
    fn initialize_object(
        &mut self,
        addr: Value,
        ty: &CType,
        items: &[Item],
    ) -> Result<(), TinyErr> {
        let size = self.struct_registry.size_of(ty);
        let mut is_written = vec![false; size as usize];
        for item in items.iter().filter(|item| item.bits.is_none()) {
            let start = item.offset as usize;
            let end = start + self.struct_registry.size_of(&item.ty) as usize;
            is_written[start..end].fill(true);
        }
        if is_written.contains(&false) {
            self.zero_memory(addr, size);
        }
        for item in items {
            let offset = self.builder.iconst(item.offset.into(), Type::I64);
            let at = self.builder.add(addr, offset);
            let (value, from) = self.compile_expr(&item.value)?;
            if let CType::Struct(name) = &item.ty {
                if from != item.ty {
                    let msg = format!("initializing struct '{name}' with {from:?}");
                    return Err(err(item.value.span, msg));
                }
                emit_struct_copy(self, at, value, name, item.value.span)?;
            } else {
                self.store_item(at, item, value, &from);
            }
        }
        Ok(())
    }

    fn zero_memory(&mut self, addr: Value, size: u32) {
        let mut done = 0;
        if size > INLINE_ZEROS {
            done = size & !7;
            self.zero_words(addr, done);
        }
        for (ty, width) in [
            (Type::I64, 8),
            (Type::I32, 4),
            (Type::I16, 2),
            (Type::I8, 1),
        ] {
            while size - done >= width {
                let offset = self.builder.iconst(done.into(), Type::I64);
                let at = self.builder.add(addr, offset);
                let zero = self.builder.iconst(0, ty.clone());
                self.builder.store(at, zero);
                done += width;
            }
        }
    }

    /// Sets `size` bytes, a multiple of eight, to zero in a loop.
    fn zero_words(&mut self, addr: Value, size: u32) {
        let start = self.builder.iconst(0, Type::I64);
        let (body, params) = self.builder.create_block_with_params(&[Type::I64]);
        let exit = self.builder.create_block();
        self.builder.jump(body, &[start]);
        self.builder.set_block(body);
        let at = self.builder.add(addr, params[0]);
        let zero = self.builder.iconst(0, Type::I64);
        self.builder.store(at, zero);
        let step = self.builder.iconst(8, Type::I64);
        let next = self.builder.add(params[0], step);
        let end = self.builder.iconst(size.into(), Type::I64);
        let more = self.builder.icmp(CondCode::Ne, next, end);
        self.builder.branch(more, body, exit, &[next], &[]);
        self.builder.seal_block(body);
        self.builder.seal_block(exit);
        self.builder.set_block(exit);
    }
}

/// The initial bytes of a global variable, and the addresses the linker puts among them.
pub(super) struct StaticValue {
    pub(super) bytes: Vec<u8>,
    pub(super) addresses: Vec<GlobalAddress>,
}

/// Finds the values of static storage, which have to be constants (C17, section 6.7.9p4).
pub(super) struct Statics<'a> {
    pub(super) structs: &'a StructRegistry,
    pub(super) strings: &'a mut StringPool,
    pub(super) globals: &'a HashMap<String, Global>,
    pub(super) functions: &'a HashMap<String, FunctionType>,
}

/// An address the linker knows: a symbol and an offset from it.
struct Address {
    symbol: String,
    addend: i64,
    /// The type of the object or the function there.
    object: CType,
}

/// Puts the low bits of `value` into the bits of a bit-field that `bytes` hold.
fn set_bits(bytes: &mut [u8], bits: Bits, value: &[u8]) {
    for n in 0..bits.width as usize {
        let at = bits.start as usize + n;
        let bit = value[n / 8] >> (n % 8) & 1;
        bytes[at / 8] = bytes[at / 8] & !(1 << (at % 8)) | bit << (at % 8);
    }
}

impl Statics<'_> {
    /// The value `items` give an object of type `ty`.
    pub(super) fn value(&mut self, ty: &CType, items: &[Item]) -> Result<StaticValue, TinyErr> {
        let mut value = StaticValue {
            bytes: vec![0; self.structs.size_of(ty) as usize],
            addresses: Vec::new(),
        };
        for item in items {
            let start = item.offset as usize;
            let ty = item.ty.unqualified();
            let bytes = match evaluate(&item.value, self.structs) {
                _ if ty.is_struct() => None,
                Some(Constant::Float(..)) if ty.is_pointer() => None,
                Some(constant) => Some(constant.convert(ty).bytes()),
                None if ty.is_pointer() => self.pointer(&item.value).map(|address| {
                    value.addresses.push(GlobalAddress {
                        offset: start,
                        symbol: address.symbol,
                        addend: address.addend,
                    });
                    vec![0; 8]
                }),
                None => None,
            };
            let msg = "this initializer has to be a constant";
            let bytes = bytes.ok_or_else(|| err(item.value.span, msg))?;
            match item.bits {
                Some(bits) => {
                    let held = &mut value.bytes[start..start + bits.bytes() as usize];
                    set_bits(held, bits, &bytes);
                }
                None => value.bytes[start..start + bytes.len()].copy_from_slice(&bytes),
            }
        }
        Ok(value)
    }

    /// The address that the pointer `expr` holds (C17, section 6.6p9).
    fn pointer(&mut self, expr: &SpannedExpr) -> Option<Address> {
        Some(match &expr.expr {
            Expr::StringLit(bytes) => Address {
                symbol: self.strings.label(bytes),
                addend: 0,
                object: CType::Char,
            },
            Expr::Cast { ty, expr } if ty.is_pointer() => Address {
                object: ty.pointee().clone(),
                ..self.pointer(expr)?
            },
            Expr::UnaryOp {
                op: UnaryOp::AddrOf,
                expr,
            } => self.object(expr)?,
            Expr::BinOp {
                op: op @ (BinOp::Add | BinOp::Sub),
                lhs,
                rhs,
            } => {
                let base = self.pointer(lhs)?;
                self.step(base, rhs, if matches!(op, BinOp::Add) { 1 } else { -1 })?
            }
            // An array's value is the address of its first element, and a function's its own.
            _ => {
                let whole = self.object(expr)?;
                let CType::Ptr(object) = whole.object.decay() else {
                    return None;
                };
                if !whole.object.is_array() && !whole.object.is_function() {
                    return None;
                }
                Address {
                    object: *object,
                    ..whole
                }
            }
        })
    }

    /// Where the object or the function `expr` designates is.
    fn object(&mut self, expr: &SpannedExpr) -> Option<Address> {
        Some(match &expr.expr {
            Expr::Var(name) if let Some(function) = self.functions.get(name) => Address {
                symbol: name.clone(),
                addend: 0,
                object: CType::Function(Box::new(function.clone())),
            },
            Expr::Var(name) => {
                // Each thread has its own, at an address of its own.
                let global = self
                    .globals
                    .get(name)
                    .filter(|g| g.thread_local.is_none())?;
                Address {
                    symbol: name.clone(),
                    addend: 0,
                    object: global.ty.clone(),
                }
            }
            Expr::Index { base, index } => {
                let base = self.pointer(base)?;
                self.step(base, index, 1)?
            }
            Expr::UnaryOp {
                op: UnaryOp::Deref,
                expr,
            } => self.pointer(expr)?,
            Expr::FieldAccess { expr, field } => {
                let whole = self.object(expr)?;
                let CType::Struct(name) = &whole.object else {
                    return None;
                };
                let field = self.structs.field(name, field)?;
                if field.bits.is_some() {
                    return None;
                }
                Address {
                    addend: whole.addend + i64::from(field.offset),
                    object: field.ty,
                    ..whole
                }
            }
            _ => return None,
        })
    }

    /// The element `index` behind `base`, or before it when `sign` is negative.
    fn step(&self, base: Address, index: &SpannedExpr, sign: i64) -> Option<Address> {
        let Constant::Int(index) = evaluate(index, self.structs)? else {
            return None;
        };
        self.structs
            .check_complete(&base.object, Span::default())
            .ok()?;
        let size = i64::from(self.structs.size_of(&base.object));
        Some(Address {
            addend: base.addend + sign * index.bits * size,
            ..base
        })
    }
}
