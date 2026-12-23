//! The `__atomic` builtins gcc and clang share, for integers and pointers.
//!
//! Each ends in a memory order, which has to be written and is not read: every
//! operation is sequentially consistent, the strongest order there is.

use blitzgen::ir::builder::Value;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::effectful::SyncOp;
use blitzgen::ir::types::Type;

use crate::ast::{CType, SpannedExpr};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::{FnCtx, err};

/// Returns how many arguments the builtin `name` takes, if it is one.
fn arity(name: &str) -> Option<usize> {
    Some(match name {
        "__atomic_thread_fence" => 1,
        "__atomic_load_n" => 2,
        "__atomic_store_n" | "__atomic_exchange_n" => 3,
        "__atomic_fetch_add" | "__atomic_fetch_sub" => 3,
        "__atomic_compare_exchange_n" => 6,
        _ => return None,
    })
}

impl FnCtx<'_> {
    /// Compiles a call of an atomic builtin, or returns `None` if `name` is not one.
    pub(super) fn compile_atomic(
        &mut self,
        name: &str,
        args: &[SpannedExpr],
        span: Span,
    ) -> Result<Option<(Value, CType)>, TinyErr> {
        let Some(arity) = arity(name) else {
            return Ok(None);
        };
        if args.len() != arity {
            return Err(err(
                span,
                format!("'{name}' expects {arity} argument(s), got {}", args.len()),
            ));
        }
        let nothing = |ctx: &mut Self| (ctx.builder.iconst(0, Type::I32), CType::Int);
        if name == "__atomic_thread_fence" {
            self.builder.fence();
            return Ok(Some(nothing(self)));
        }

        let (addr, ty) = self.atomic_object(&args[0])?;
        let ir_ty = ty.to_ir_type().expect("an atomic object is a scalar");
        let old = match name {
            "__atomic_load_n" => self.builder.sync(SyncOp::Load, addr, &[], ir_ty),
            "__atomic_store_n" => {
                let val = self.atomic_value(&args[1], &ty)?;
                self.builder.sync(SyncOp::AtomicStore, addr, &[val], ir_ty)
            }
            "__atomic_exchange_n" => {
                let val = self.atomic_value(&args[1], &ty)?;
                self.builder.sync(SyncOp::Exchange, addr, &[val], ir_ty)
            }
            "__atomic_fetch_add" | "__atomic_fetch_sub" => {
                let mut val = self.atomic_value(&args[1], &ty)?;
                if name == "__atomic_fetch_sub" {
                    let zero = self.builder.iconst(0, ir_ty.clone());
                    val = self.builder.sub(zero, val);
                }
                self.builder.sync(SyncOp::FetchAdd, addr, &[val], ir_ty)
            }
            _ => return self.compare_exchange(addr, &ty, args).map(Some),
        };
        Ok(Some(match old {
            Some(old) => (old, ty),
            None => nothing(self),
        }))
    }

    /// `__atomic_compare_exchange_n(p, &expected, desired, weak, order, order)`:
    /// whether it wrote, with what was there left in `expected`.
    ///
    /// gcc stores to `expected` on failure alone. Storing on success too writes
    /// back the value it compared equal to.
    fn compare_exchange(
        &mut self,
        addr: Value,
        ty: &CType,
        args: &[SpannedExpr],
    ) -> Result<(Value, CType), TinyErr> {
        let (expected_at, expected_ty) = self.atomic_object(&args[1])?;
        if expected_ty != *ty {
            return Err(err(args[1].span, "'expected' is of another type"));
        }
        let desired = self.atomic_value(&args[2], ty)?;
        let ir_ty = ty.to_ir_type().expect("an atomic object is a scalar");
        let expected = self.builder.load(expected_at, ir_ty.clone());
        let old = self
            .builder
            .sync(SyncOp::CompareExchange, addr, &[expected, desired], ir_ty)
            .expect("a compare-exchange returns the old value");
        self.builder.store(expected_at, old);
        let wrote = self.emit_icmp_val(CondCode::Eq, old, expected);
        Ok((wrote, CType::Int))
    }

    /// The address and type of the object a builtin's pointer argument names.
    fn atomic_object(&mut self, arg: &SpannedExpr) -> Result<(Value, CType), TinyErr> {
        let (addr, ptr_ty) = self.compile_expr(arg)?;
        let ty = match &ptr_ty {
            CType::Ptr(inner) => inner.unqualified().clone(),
            _ => CType::Void,
        };
        if !ty.is_integer() && !ty.is_pointer() {
            return Err(err(
                arg.span,
                format!("expected a pointer to an integer or a pointer, got {ptr_ty:?}"),
            ));
        }
        Ok((addr, ty))
    }

    fn atomic_value(&mut self, arg: &SpannedExpr, ty: &CType) -> Result<Value, TinyErr> {
        let (val, val_ty) = self.compile_expr(arg)?;
        Ok(self.emit_convert(val, &val_ty, ty))
    }
}
