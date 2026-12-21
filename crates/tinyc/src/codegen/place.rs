//! Lvalues (C17 6.3.2.1): what an expression designates rather than what it
//! evaluates to, and the operations that need one -- reading it, assigning to
//! it, incrementing it and taking its address.

use blitzgen::ir::builder::{Value, Variable};
use blitzgen::ir::types::Type;

use crate::ast::{BinOp, CType, Expr, SpannedExpr, UnaryOp};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::structs::{emit_struct_copy, resolve_field};
use super::{FnCtx, err};

/// An object an lvalue designates.
pub(super) enum Place {
    /// A scalar local whose address is never taken, held as an SSA variable.
    Local(Variable, CType),
    /// An object in memory: a stack slot, a global, or anything reached
    /// through a pointer.
    Memory(Value, CType),
}

impl Place {
    fn ty(&self) -> &CType {
        match self {
            Place::Local(_, ty) | Place::Memory(_, ty) => ty,
        }
    }
}

impl<'b> FnCtx<'b> {
    /// The object `sexpr` designates, or an error naming why it is not an
    /// lvalue. Evaluates the subexpressions that locate it (an index, a
    /// pointer) once; reading or writing the place evaluates nothing further.
    pub(super) fn compile_place(&mut self, sexpr: &SpannedExpr) -> Result<Place, TinyErr> {
        let span = sexpr.span;
        match &sexpr.expr {
            Expr::Var(name) => {
                if let Some((slot, ty)) = self.stack_slots.get(name) {
                    let (slot, ty) = (*slot, ty.clone());
                    Ok(Place::Memory(self.builder.stack_addr(slot), ty))
                } else if let Some(&var) = self.locals.get(name) {
                    Ok(Place::Local(var, self.local_types[name].clone()))
                } else if let Some(ty) = self.global_types.get(name) {
                    let ty = ty.clone();
                    Ok(Place::Memory(self.builder.global_addr(name), ty))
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
                Ok(Place::Memory(self.builder.add(base_val, offset), pointee))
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
                let offset_val = self.builder.iconst(offset as i64, Type::I64);
                let field_addr = self.builder.add(struct_addr, offset_val);
                Ok(Place::Memory(field_addr, field_ty))
            }
            Expr::UnaryOp {
                op: UnaryOp::Deref,
                expr: inner,
            } => {
                let (ptr, ptr_ty) = self.compile_expr(inner)?;
                let pointee = self.pointee_of(&ptr_ty, inner.span, "operand of unary '*'")?;
                Ok(Place::Memory(ptr, pointee))
            }
            _ => Err(err(span, "expression is not an lvalue")),
        }
    }

    /// The type `ptr_ty` points to, which must be an object type.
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
    /// first element and a struct is its address (C17 6.3.2.1p2-3); anything
    /// else is loaded.
    pub(super) fn load_place(&mut self, place: Place) -> (Value, CType) {
        match place {
            Place::Local(var, ty) => (self.builder.use_var(var), ty),
            Place::Memory(addr, ty) if ty.is_array() => (addr, ty.decay()),
            Place::Memory(addr, ty) if ty.is_struct() => (addr, ty),
            place @ Place::Memory(..) => {
                let val = self.read_scalar(&place);
                (val, place.ty().clone())
            }
        }
    }

    /// The current value of a scalar place.
    fn read_scalar(&mut self, place: &Place) -> Value {
        match place {
            Place::Local(var, _) => self.builder.use_var(*var),
            Place::Memory(addr, ty) => {
                let ir_ty = ty.to_ir_type().expect("a scalar object type");
                self.builder.load(*addr, ir_ty)
            }
        }
    }

    /// Store `val`, already of the place's type, into a scalar place.
    fn store_place(&mut self, place: &Place, val: Value) {
        match place {
            Place::Local(var, _) => self.builder.def_var(*var, val),
            Place::Memory(addr, _) => self.builder.store(*addr, val),
        }
    }

    /// `&e`: the address of the object `e` designates (C17 6.5.3.2p3).
    pub(super) fn compile_addr_of(
        &mut self,
        inner: &SpannedExpr,
    ) -> Result<(Value, CType), TinyErr> {
        match self.compile_place(inner)? {
            Place::Memory(addr, ty) => Ok((addr, CType::Ptr(Box::new(ty)))),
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
        if target_ty.is_array() {
            return Err(err(span, "array type is not assignable"));
        }
        if let CType::Struct(name) = &target_ty {
            let Place::Memory(dst, _) = place else {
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
        if ty.is_struct() || ty.is_array() {
            return Err(err(
                target.span,
                "cannot increment or decrement a struct or array",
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
