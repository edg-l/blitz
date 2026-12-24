//! Lvalues (C17 6.3.2.1): what an expression designates rather than what it
//! evaluates to, and the operations that need one -- reading it, assigning to
//! it, incrementing it and taking its address.

use blitzgen::ir::builder::{Value, Variable};
use blitzgen::ir::effectful::{SyncOp, Within};
use blitzgen::ir::types::Type;

use crate::ast::{BinOp, CType, Expr, SpannedExpr, UnaryOp};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::structs::{emit_struct_copy, resolve_field};
use super::{FnCtx, Storage, err};

/// An object an lvalue designates.
pub(super) enum Place {
    /// A scalar local whose address is never taken, held as an SSA variable.
    Local(Variable, CType),
    /// A function, or an object in memory: a stack slot, a global, or anything reached
    /// through a pointer. For a member of a struct, where in the struct it is.
    Memory(Value, CType, Option<Within>),
    /// A volatile scalar in memory, with its unqualified type.
    Volatile(Value, CType),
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

    /// The type of the value it holds.
    pub(super) fn ty(&self) -> &CType {
        match self {
            Place::Local(_, ty) | Place::Memory(_, ty, _) | Place::Volatile(_, ty) => ty,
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
                        Some(model) => self.builder.thread_local_addr(name, model),
                        None => self.builder.global_addr(name),
                    };
                    Ok(Place::memory(address, &global.ty))
                } else if let Some(function) = self.fn_signatures.get(name) {
                    let ty = CType::Function(Box::new(function.clone()));
                    Ok(Place::memory(self.builder.global_addr(name), &ty))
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
                let (offset, field_ty) =
                    resolve_field(self.struct_registry, struct_name, field, span)?;
                let within = Within {
                    offset,
                    size: self.struct_registry.size_of(&struct_ty),
                };
                let offset_val = self.builder.iconst(offset as i64, Type::I64);
                let field_addr = self.builder.add(struct_addr, offset_val);
                Ok(Place::part(field_addr, &field_ty, Some(within)))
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
            Place::Local(var, ty) => (self.builder.use_var(var), ty),
            Place::Memory(addr, ty, _) if ty.is_array() || ty.is_function() => (addr, ty.decay()),
            Place::Memory(addr, ty, _) if ty.is_struct() => (addr, ty),
            place @ (Place::Memory(..) | Place::Volatile(..)) => {
                let val = self.read_scalar(&place);
                (val, place.ty().clone())
            }
        }
    }

    /// The current value of a scalar place.
    pub(super) fn read_scalar(&mut self, place: &Place) -> Value {
        match place {
            Place::Local(var, _) => self.builder.use_var(*var),
            Place::Memory(addr, ty, None) => self.builder.load(*addr, scalar_type(ty)),
            Place::Memory(addr, ty, Some(within)) => {
                self.builder.load_within(*addr, scalar_type(ty), *within)
            }
            Place::Volatile(addr, ty) => self
                .builder
                .sync(SyncOp::Load, *addr, &[], scalar_type(ty))
                .expect("a load has a result"),
        }
    }

    /// Store `val`, already of the place's type, into a scalar place.
    pub(super) fn store_place(&mut self, place: &Place, val: Value) {
        match place {
            Place::Local(var, _) => self.builder.def_var(*var, val),
            Place::Memory(addr, ..) => self.builder.store(*addr, val),
            Place::Volatile(addr, ty) => {
                let ty = scalar_type(ty);
                self.builder.sync(SyncOp::Store, *addr, &[val], ty);
            }
        }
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
                let old = self.read_scalar(&place);
                let rhs = self.compile_expr(value)?;
                self.apply_binop(op, (old, target_ty.clone()), rhs, span)?
            }
        };
        let converted = self.emit_convert(val, &val_ty, &target_ty);
        self.store_place(&place, converted);
        Ok((converted, target_ty))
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
        let old = self.read_scalar(&place);
        let one = self.builder.iconst(1, Type::I32);
        let op = if is_inc { BinOp::Add } else { BinOp::Sub };
        let (new, new_ty) =
            self.apply_binop(op, (old, ty.clone()), (one, CType::Int), target.span)?;
        let new = self.emit_convert(new, &new_ty, &ty);
        self.store_place(&place, new);
        Ok((if is_pre { new } else { old }, ty))
    }
}
