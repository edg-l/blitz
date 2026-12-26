//! Lvalues (C17 6.3.2.1): what an expression designates rather than what it
//! evaluates to, and the operations that need one -- reading it, assigning to
//! it, incrementing it and taking its address.

use blitzgen::ir::builder::{Value, Variable};
use blitzgen::ir::effectful::{SyncOp, Within};
use blitzgen::ir::types::Type;

use crate::ast::{BinOp, CType, Expr, SpannedExpr, UnaryOp};
use crate::error::TinyErr;
use crate::initializer::Item;
use crate::layout::Bits;
use crate::lexer::Span;

use super::structs::{emit_struct_copy, resolve_field};
use super::{FnCtx, Storage, ThreadLocal, err};

/// An object an lvalue designates.
pub(super) enum Place {
    /// A scalar local whose address is never taken, held as an SSA variable.
    Local(Variable, CType),
    /// A function, or an object in memory: a stack slot, a global, or anything reached
    /// through a pointer. For a member of a struct, where in the struct it is.
    Memory(Value, CType, Option<Within>),
    /// A volatile scalar in memory, with its unqualified type.
    Volatile(Value, CType),
    /// A bit-field of a struct in memory.
    Bits(BitField),
}

pub(super) struct BitField {
    /// Where its first byte is.
    addr: Value,
    /// The type it is declared with, qualifier included.
    declared: CType,
    ty: CType,
    bits: Bits,
    within: Option<Within>,
}

impl Place {
    /// The object of type `ty` at `addr`.
    fn memory(addr: Value, ty: &CType) -> Self {
        Self::part(addr, ty, None)
    }

    /// The object of type `ty` at `addr`, which is a member of a struct if `within` says.
    fn part(addr: Value, ty: &CType, within: Option<Within>) -> Self {
        let value_ty = ty.unqualified().clone();
        if ty.is_volatile() {
            Place::Volatile(addr, value_ty)
        } else {
            Place::Memory(addr, value_ty, within)
        }
    }

    /// The bit-field of type `ty` whose first byte is at `addr`.
    fn bit_field(addr: Value, ty: &CType, bits: Bits, within: Option<Within>) -> Self {
        Place::Bits(BitField {
            addr,
            declared: ty.clone(),
            ty: ty.unqualified().clone(),
            bits,
            within,
        })
    }

    /// The type of the object it is.
    pub(super) fn ty(&self) -> &CType {
        match self {
            Place::Local(_, ty) | Place::Memory(_, ty, _) | Place::Volatile(_, ty) => ty,
            Place::Bits(field) => &field.ty,
        }
    }

    /// The IR type of the scalar it holds.
    pub(super) fn scalar_type(&self) -> Type {
        scalar_type(self.ty())
    }
}

fn scalar_type(ty: &CType) -> Type {
    ty.to_ir_type().expect("a scalar object type")
}

impl<'b> FnCtx<'b> {
    /// The object `sexpr` designates, or an error naming why it is not an
    /// lvalue. Evaluates the subexpressions that locate it (an index, a
    /// pointer) once; reading or writing the place evaluates nothing further.
    pub(super) fn compile_place(&mut self, sexpr: &SpannedExpr) -> Result<Place, TinyErr> {
        let span = sexpr.span;
        match &sexpr.expr {
            Expr::Var(name) => {
                if let Some(addr) = self.address_of(name) {
                    Ok(Place::memory(addr, &self.in_memory[name].1))
                } else if let Some(&var) = self.locals.get(name) {
                    Ok(Place::Local(var, self.local_types[name].clone()))
                } else if let Some(global) = self.global_types.get(name) {
                    let address = match global.thread_local {
                        Some(ThreadLocal::InProgram(model)) => {
                            self.builder.thread_local_addr(name, model)
                        }
                        Some(ThreadLocal::InLibrary) => {
                            self.builder.thread_local_addr_in_library(name)
                        }
                        None => self.symbol_address(name),
                    };
                    Ok(Place::memory(address, &global.ty))
                } else if let Some(function) = self.fn_signatures.get(name) {
                    let ty = CType::Function(Box::new(function.clone()));
                    Ok(Place::memory(self.symbol_address(name), &ty))
                } else {
                    Err(err(span, format!("undefined variable '{name}'")))
                }
            }
            Expr::Index { base, index } => {
                let (base_val, base_ty) = self.compile_expr(base)?;
                let pointee = self.pointee_of(&base_ty, base.span, "subscripted value")?;
                let (idx_val, idx_ty) = self.compile_expr(index)?;
                if !idx_ty.is_integer() {
                    return Err(err(index.span, "array subscript is not an integer"));
                }
                let elem_size = self.pointee_elem_size(&pointee)?;
                let idx_val = self.emit_convert(idx_val, &idx_ty, &CType::Long);
                let scale = self.builder.iconst(elem_size, Type::I64);
                let offset = self.builder.mul(idx_val, scale);
                Ok(Place::memory(self.builder.add(base_val, offset), &pointee))
            }
            Expr::FieldAccess { expr, field } => {
                let (struct_addr, struct_ty) = self.compile_expr(expr)?;
                let CType::Struct(struct_name) = &struct_ty else {
                    return Err(err(
                        span,
                        format!("member access '.{field}' on non-struct type {struct_ty:?}"),
                    ));
                };
                let field = resolve_field(self.struct_registry, struct_name, field, span)?;
                let within = Within {
                    offset: field.offset,
                    size: self.struct_registry.size_of(&struct_ty),
                };
                let offset_val = self.builder.iconst(field.offset.into(), Type::I64);
                let field_addr = self.builder.add(struct_addr, offset_val);
                Ok(match field.bits {
                    Some(bits) => Place::bit_field(field_addr, &field.ty, bits, Some(within)),
                    None => Place::part(field_addr, &field.ty, Some(within)),
                })
            }
            Expr::UnaryOp {
                op: UnaryOp::Deref,
                expr: inner,
            } => {
                let (ptr, ptr_ty) = self.compile_expr(inner)?;
                let pointee = self.pointee_of(&ptr_ty, inner.span, "operand of unary '*'")?;
                Ok(Place::memory(ptr, &pointee))
            }
            Expr::CompoundLiteral { ty, init } => {
                let addr = self.compile_compound_literal(ty, init)?;
                Ok(Place::memory(addr, ty))
            }
            _ => Err(err(span, "expression is not an lvalue")),
        }
    }

    /// The address of the variable `name`, if it is in memory.
    pub(super) fn address_of(&mut self, name: &str) -> Option<Value> {
        let (storage, _) = self.in_memory.get(name)?;
        Some(match *storage {
            Storage::Slot(slot) => self.builder.stack_addr(slot),
            Storage::Passed(addr) => addr,
        })
    }

    pub(super) fn names_variable(&self, name: &str) -> bool {
        self.in_memory.contains_key(name)
            || self.locals.contains_key(name)
            || self.global_types.contains_key(name)
    }

    /// The type `ptr_ty` points to, which must be an object or a function type.
    fn pointee_of(&self, ptr_ty: &CType, span: Span, what: &str) -> Result<CType, TinyErr> {
        match ptr_ty {
            CType::Ptr(inner) if **inner == CType::Void => {
                Err(err(span, format!("{what} is a void pointer")))
            }
            CType::Ptr(inner) => Ok((**inner).clone()),
            other => Err(err(span, format!("{what} is not a pointer: {other:?}"))),
        }
    }

    /// The value of a place, as an rvalue: an array decays to a pointer to its
    /// first element, a function to a pointer to it and a struct is its address (C17 6.3.2.1p2-4); anything
    /// else is loaded.
    pub(super) fn load_place(&mut self, place: Place) -> (Value, CType) {
        match place {
            Place::Memory(addr, ty, _) if ty.is_array() || ty.is_function() => (addr, ty.decay()),
            Place::Memory(addr, ty, _) if ty.is_struct() => (addr, ty),
            place => self.read_value(&place),
        }
    }

    /// The current value of a scalar place, as an rvalue.
    fn read_value(&mut self, place: &Place) -> (Value, CType) {
        let val = self.read_scalar(place);
        match place {
            Place::Bits(field) => self.value_of_bits(field, val),
            _ => (val, place.ty().clone()),
        }
    }

    /// The value `val` of `field` in the type an expression has it in.
    fn value_of_bits(&mut self, field: &BitField, val: Value) -> (Value, CType) {
        let ty = field.bits.value_type(&field.ty);
        (self.emit_convert(val, &field.ty, &ty), ty)
    }

    /// The current value of a scalar place, in the place's type.
    pub(super) fn read_scalar(&mut self, place: &Place) -> Value {
        match place {
            Place::Local(var, ty) if ty.is_wide() => {
                let halves = [*var, self.high_halves[var]];
                let halves = halves.map(|var| self.builder.use_var(var));
                self.wide(halves)
            }
            Place::Memory(addr, ty, _) if ty.is_wide() => self.load_wide(*addr),
            Place::Local(var, _) => self.builder.use_var(*var),
            Place::Memory(addr, ty, None) => self.builder.load(*addr, scalar_type(ty)),
            Place::Memory(addr, ty, Some(within)) => {
                self.builder.load_within(*addr, scalar_type(ty), *within)
            }
            Place::Volatile(addr, ty) => self
                .builder
                .sync(SyncOp::Load, *addr, &[], scalar_type(ty))
                .expect("a load has a result"),
            Place::Bits(field) => self.read_bits(field),
        }
    }

    /// The pieces of memory that hold `field`: the place of each, where it starts, counted from
    /// the field's first byte, and its size in bytes. To read it, they are the bytes that hold a
    /// part of it and no other. To write it, they are the units of the bit-fields around it, and
    /// never a byte of another member, which another thread may write (C17, section 3.14).
    fn pieces(&mut self, field: &BitField, write: bool) -> Vec<(Place, i32, u32)> {
        let volatile = field.declared.is_volatile();
        let mut parts: Vec<(i32, u32)> = Vec::new();
        if write && !volatile {
            parts.extend(field.bits.units());
        } else {
            let mut done = 0;
            while done < field.bits.bytes() {
                let left = field.bits.bytes() - done;
                let size = [8, 4, 2]
                    .into_iter()
                    .find(|&size| size <= left)
                    .unwrap_or(1);
                parts.push((done as i32, size));
                done += size;
            }
        }
        let mut pieces = Vec::new();
        for (at, size) in parts {
            let ty = match size {
                8 => CType::ULong,
                4 => CType::UInt,
                2 => CType::UShort,
                _ => CType::UChar,
            };
            let offset = self.builder.iconst(at.into(), Type::I64);
            let addr = self.builder.add(field.addr, offset);
            let place = if volatile {
                Place::Volatile(addr, ty)
            } else {
                let within = field.within.map(|within| Within {
                    offset: within.offset.strict_add_signed(at),
                    ..within
                });
                Place::Memory(addr, ty, within)
            };
            pieces.push((place, at, size));
        }
        pieces
    }

    fn read_bits(&mut self, field: &BitField) -> Value {
        let mut whole = self.builder.iconst(0, Type::I64);
        for (piece, at, _) in self.pieces(field, false) {
            let val = self.read_scalar(&piece);
            let val = self.emit_convert(val, piece.ty(), &CType::ULong);
            let val = self.shift_left(val, at as u32 * 8);
            whole = self.builder.or(whole, val);
        }
        let above = 64 - field.bits.start - field.bits.width;
        self.extend_bits(field, whole, above)
    }

    /// The value in the bits of `val` that have `above` bits above them, in the type of `field`.
    fn extend_bits(&mut self, field: &BitField, val: Value, above: u32) -> Value {
        let val = self.shift_left(val, above);
        let unused = self
            .builder
            .iconst((64 - field.bits.width).into(), Type::I64);
        let (val, wide) = if field.ty.is_unsigned() {
            (self.builder.shr(val, unused), CType::ULong)
        } else {
            (self.builder.sar(val, unused), CType::Long)
        };
        self.emit_convert(val, &wide, &field.ty)
    }

    fn shift_left(&mut self, val: Value, by: u32) -> Value {
        let by = self.builder.iconst(by.into(), Type::I64);
        self.builder.shl(val, by)
    }

    /// Stores what fits of `val`, of the type of `field`, and returns what the field then has.
    fn store_bits(&mut self, field: &BitField, val: Value) -> Value {
        let val = self.emit_convert(val, &field.ty, &CType::ULong);
        let mask = self.builder.iconst(field.bits.mask() as i64, Type::I64);
        let kept = self.builder.and(val, mask);
        for (piece, at, size) in self.pieces(field, true) {
            // How far up in the piece the field starts, or how much of it is in earlier ones.
            let up = field.bits.start as i32 - at * 8;
            let mut new = if up >= 0 {
                self.shift_left(kept, up as u32)
            } else {
                let by = self.builder.iconst((-up).into(), Type::I64);
                self.builder.shr(kept, by)
            };
            let all = u64::MAX >> (64 - size * 8);
            let mask = field.bits.mask();
            let taken = all & if up >= 0 { mask << up } else { mask >> -up };
            if taken != all {
                let old = self.read_scalar(&piece);
                let old = self.emit_convert(old, piece.ty(), &CType::ULong);
                let others = self.builder.iconst((all & !taken) as i64, Type::I64);
                let others = self.builder.and(old, others);
                new = self.builder.or(others, new);
            }
            let new = self.emit_convert(new, &CType::ULong, piece.ty());
            self.store_place(&piece, new);
        }
        self.extend_bits(field, kept, 64 - field.bits.width)
    }

    /// Stores `val`, already of the place's type, into a scalar place, and returns what the
    /// place then has: a bit-field takes only the bits that fit.
    pub(super) fn store_place(&mut self, place: &Place, val: Value) -> Value {
        match place {
            Place::Bits(field) => return self.store_bits(field, val),
            Place::Local(var, ty) if ty.is_wide() => {
                let [low, high] = self.halves_of(val);
                self.builder.def_var(*var, low);
                self.builder.def_var(self.high_halves[var], high);
            }
            Place::Memory(addr, ty, _) if ty.is_wide() => self.store_wide(*addr, val),
            Place::Local(var, _) => self.builder.def_var(*var, val),
            Place::Memory(addr, ..) => self.builder.store(*addr, val),
            Place::Volatile(addr, ty) => {
                let ty = scalar_type(ty);
                self.builder.sync(SyncOp::Store, *addr, &[val], ty);
            }
        }
        val
    }

    /// Stores `val`, of type `from`, into a scalar place, and returns the value and the type of
    /// the assignment (C17, section 6.5.16p3).
    fn assign(&mut self, place: &Place, val: Value, from: &CType) -> (Value, CType) {
        let val = self.emit_convert(val, from, place.ty());
        let held = self.store_place(place, val);
        match place {
            Place::Bits(field) => self.value_of_bits(field, held),
            _ => (held, place.ty().clone()),
        }
    }

    /// Stores `val`, of type `from`, to what an initializer names at `addr`.
    pub(super) fn store_item(&mut self, addr: Value, item: &Item, val: Value, from: &CType) {
        let place = match item.bits {
            Some(bits) => Place::bit_field(addr, &item.ty, bits, None),
            None => Place::memory(addr, &item.ty),
        };
        self.assign(&place, val, from);
    }

    /// Gives the local variable `name`, which is in registers, the value `val`.
    pub(super) fn set_local(&mut self, name: &str, val: Value) {
        let place = Place::Local(self.locals[name], self.local_types[name].clone());
        self.store_place(&place, val);
    }

    /// Makes `name` a local variable in registers.
    pub(super) fn declare_local(&mut self, name: &str, ty: &CType) {
        let var = if ty.is_wide() {
            let [low, high] = [(); 2].map(|()| self.builder.declare_var(Type::I64));
            self.high_halves.insert(low, high);
            low
        } else {
            self.builder.declare_var(scalar_type(ty))
        };
        self.locals.insert(name.to_string(), var);
        self.local_types.insert(name.to_string(), ty.clone());
    }

    /// Loads the scalar object of type `ty` at `addr`.
    pub(super) fn load_object(&mut self, addr: Value, ty: &CType) -> Value {
        self.read_scalar(&Place::memory(addr, ty))
    }

    /// Stores `val`, already of its unqualified type, to the scalar object of
    /// type `ty` at `addr`.
    pub(super) fn store_object(&mut self, addr: Value, ty: &CType, val: Value) {
        self.store_place(&Place::memory(addr, ty), val);
    }

    /// `&e`: the address of the object `e` designates (C17 6.5.3.2p3).
    pub(super) fn compile_addr_of(
        &mut self,
        inner: &SpannedExpr,
    ) -> Result<(Value, CType), TinyErr> {
        match self.compile_place(inner)? {
            Place::Memory(addr, ty, _) => Ok((addr, CType::Ptr(Box::new(ty)))),
            Place::Volatile(addr, ty) => {
                let object = CType::Volatile(Box::new(ty));
                Ok((addr, CType::Ptr(Box::new(object))))
            }
            // `addr_analysis` gives every variable whose address is taken a
            // stack slot before its declaration is compiled.
            Place::Bits(_) => Err(err(inner.span, "the address of a bit-field")),
            Place::Local(..) => Err(err(
                inner.span,
                "internal error: address taken of a variable held in a register",
            )),
        }
    }

    /// `target = value` or `target op= value` (C17 6.5.16).
    pub(super) fn compile_assign(
        &mut self,
        target: &SpannedExpr,
        op: Option<BinOp>,
        value: &SpannedExpr,
        span: Span,
    ) -> Result<(Value, CType), TinyErr> {
        let place = self.compile_place(target)?;
        let target_ty = place.ty().clone();
        if target_ty.is_array() || target_ty.is_function() {
            return Err(err(span, "an array or a function is not assignable"));
        }
        if let CType::Struct(name) = &target_ty {
            let Place::Memory(dst, ..) = place else {
                unreachable!("a struct is always in memory");
            };
            if op.is_some() {
                return Err(err(span, "compound assignment to a struct"));
            }
            let (src, src_ty) = self.compile_expr(value)?;
            if src_ty != target_ty {
                return Err(err(
                    value.span,
                    format!("assigning {src_ty:?} to struct '{name}'"),
                ));
            }
            emit_struct_copy(self, dst, src, name, span)?;
            return Ok((dst, target_ty));
        }
        let (val, val_ty) = match op {
            None => self.compile_expr(value)?,
            Some(op) => {
                let old = self.read_value(&place);
                let rhs = self.compile_expr(value)?;
                self.apply_binop(op, old, rhs, span)?
            }
        };
        Ok(self.assign(&place, val, &val_ty))
    }

    /// `++e`, `--e`, `e++` and `e--` (C17 6.5.2.4, 6.5.3.1): `e += 1` and
    /// `e -= 1`, yielding the new value for the prefix forms and the old one
    /// for the postfix forms.
    pub(super) fn compile_inc_dec(
        &mut self,
        target: &SpannedExpr,
        is_inc: bool,
        is_pre: bool,
    ) -> Result<(Value, CType), TinyErr> {
        let place = self.compile_place(target)?;
        let ty = place.ty().clone();
        if ty.is_struct() || ty.is_array() || ty.is_function() {
            return Err(err(
                target.span,
                "cannot increment or decrement a struct, an array or a function",
            ));
        }
        let old = self.read_value(&place);
        let one = self.builder.iconst(1, Type::I32);
        let op = if is_inc { BinOp::Add } else { BinOp::Sub };
        let (new, new_ty) = self.apply_binop(op, old.clone(), (one, CType::Int), target.span)?;
        let new = self.assign(&place, new, &new_ty);
        Ok(if is_pre { new } else { old })
    }
}
