//! The `__atomic` builtins gcc and clang share, for integers and pointers.
//!
//! Each ends in a memory order (C17 7.17.3). It makes a difference to a store and a fence
//! alone, since x86-64 does everything else as if it were the strongest.

use blitzgen::ir::builder::Value;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::effectful::SyncOp;
use blitzgen::ir::types::Type;
use blitzgen::x86::inst::AluOp;

use crate::ast::{CType, Expr, SpannedExpr};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::{FnCtx, err};

/// Returns how many arguments the builtin `name` takes, if it is one.
fn arity(name: &str) -> Option<usize> {
    Some(match name {
        "__atomic_thread_fence" | "__atomic_signal_fence" => 1,
        "__atomic_load_n" => 2,
        "__atomic_store_n" | "__atomic_exchange_n" => 3,
        "__atomic_compare_exchange_n" => 6,
        _ if changes(name).is_some() => 3,
        _ => return None,
    })
}

/// How the builtin `name` changes memory, if that is what it does, and whether it returns
/// the new value rather than the old.
fn changes(name: &str) -> Option<(AluOp, bool)> {
    let name = name.strip_prefix("__atomic_")?;
    let (op, returns_new) = match name.strip_prefix("fetch_") {
        Some(op) => (op, false),
        None => (name.strip_suffix("_fetch")?, true),
    };
    let op = match op {
        "add" => AluOp::Add,
        "sub" => AluOp::Sub,
        "and" => AluOp::And,
        "or" => AluOp::Or,
        "xor" => AluOp::Xor,
        _ => return None,
    };
    Some((op, returns_new))
}

const RELAXED: i64 = 0;
const SEQ_CST: i64 = 5;

/// The memory order `arg` names. One that is no constant could be any of them, so it is
/// taken for the strongest, as gcc does.
fn memory_order(arg: &SpannedExpr) -> i64 {
    match &arg.expr {
        Expr::IntLit(order) => order.bits as i64,
        _ => SEQ_CST,
    }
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
        if arity == 1 {
            match memory_order(&args[0]) {
                RELAXED => {}
                SEQ_CST if name == "__atomic_thread_fence" => self.builder.fence(),
                _ => self.builder.compiler_fence(),
            }
            return Ok(Some(nothing(self)));
        }

        let (addr, ty) = self.atomic_object(&args[0])?;
        let ir_ty = ty.to_ir_type().expect("an atomic object is a scalar");
        let old = match name {
            "__atomic_load_n" => self.builder.sync(SyncOp::Load, addr, &[], ir_ty),
            "__atomic_store_n" => {
                let val = self.atomic_value(&args[1], &ty)?;
                let store = match memory_order(&args[2]) {
                    SEQ_CST => SyncOp::AtomicStore,
                    _ => SyncOp::Store,
                };
                self.builder.sync(store, addr, &[val], ir_ty)
            }
            "__atomic_exchange_n" => {
                let val = self.atomic_value(&args[1], &ty)?;
                self.builder.sync(SyncOp::Exchange, addr, &[val], ir_ty)
            }
            _ => match changes(name) {
                Some((op, returns_new)) => {
                    let by = self.atomic_value(&args[1], &ty)?;
                    let old = self.builder.sync(SyncOp::Fetch(op), addr, &[by], ir_ty);
                    let old = old.expect("a fetch returns the old value");
                    Some(if returns_new {
                        self.changed(op, old, by)
                    } else {
                        old
                    })
                }
                None => return self.compare_exchange(addr, &ty, args).map(Some),
            },
        };
        Ok(Some(match old {
            Some(old) => (old, ty),
            None => nothing(self),
        }))
    }

    /// What `op` makes of `old`.
    fn changed(&mut self, op: AluOp, old: Value, by: Value) -> Value {
        match op {
            AluOp::Add => self.builder.add(old, by),
            AluOp::Sub => self.builder.sub(old, by),
            AluOp::And => self.builder.and(old, by),
            AluOp::Or => self.builder.or(old, by),
            AluOp::Xor => self.builder.xor(old, by),
        }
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
        if (!ty.is_integer() || ty.is_wide()) && !ty.is_pointer() {
            return Err(err(
                arg.span,
                format!(
                    "expected a pointer to an integer of 64 bits at most or a pointer, got {ptr_ty:?}"
                ),
            ));
        }
        Ok((addr, ty))
    }

    fn atomic_value(&mut self, arg: &SpannedExpr, ty: &CType) -> Result<Value, TinyErr> {
        let (val, val_ty) = self.compile_expr(arg)?;
        Ok(self.emit_convert(val, &val_ty, ty))
    }
}
