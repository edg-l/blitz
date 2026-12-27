//! The functions gcc has built in that compute something: counts and orders of bits, and
//! arithmetic that says whether its result fits.

use blitzgen::ir::builder::Value;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::op::Arith;
use blitzgen::ir::types::Type;

use crate::ast::{BinOp, CType, Expr, SpannedExpr, UnaryOp};
use crate::constant::{Constant, evaluate};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::asm::constant;
use super::{FnCtx, err};

/// What a built-in computes of the bits of its one operand.
#[derive(Clone, Copy)]
enum BitOp {
    TrailingZeros,
    LeadingZeros,
    /// One more than the number of the lowest bit that is set, and 0 without one.
    FirstSet,
    Count,
    Parity,
    ByteSwap,
}

/// The operation `name` stands for, with the type of its operand and that of its result.
fn bit_builtin(name: &str) -> Option<(BitOp, CType, CType)> {
    let name = name.strip_prefix("__builtin_")?;
    let swapped = match name {
        "bswap16" => Some(CType::UShort),
        "bswap32" => Some(CType::UInt),
        "bswap64" => Some(CType::ULong),
        _ => None,
    };
    if let Some(ty) = swapped {
        return Some((BitOp::ByteSwap, ty.clone(), ty));
    }
    let of_name = |name: &str| {
        Some(match name {
            "ctz" => BitOp::TrailingZeros,
            "clz" => BitOp::LeadingZeros,
            "ffs" => BitOp::FirstSet,
            "popcount" => BitOp::Count,
            "parity" => BitOp::Parity,
            _ => return None,
        })
    };
    let (op, ty) = match of_name(name) {
        Some(op) => (op, CType::UInt),
        None => {
            let name = name.strip_suffix("ll").or_else(|| name.strip_suffix('l'))?;
            (of_name(name)?, CType::ULong)
        }
    };
    Some((op, ty, CType::Int))
}

/// The arithmetic of `__builtin_add_overflow` and its like, and the type that the ones with a
/// type in their name convert both operands to.
fn overflow_builtin(name: &str) -> Option<(Arith, Option<CType>)> {
    let name = name.strip_prefix("__builtin_")?.strip_suffix("_overflow")?;
    let op_of = |name: &str| {
        Some(match name {
            "add" => Arith::Add,
            "sub" => Arith::Sub,
            "mul" => Arith::Mul,
            _ => return None,
        })
    };
    if let Some(op) = op_of(name) {
        return Some((op, None));
    }
    let (is_signed, name) = match name.strip_prefix('s') {
        // `ssub` is signed, and `sub` alone was taken above.
        Some(rest) => (true, rest),
        None => (false, name.strip_prefix('u')?),
    };
    let (op, is_long) = match op_of(name) {
        Some(op) => (op, false),
        None => {
            let name = name.strip_suffix("ll").or_else(|| name.strip_suffix('l'));
            (op_of(name?)?, true)
        }
    };
    let ty = match (is_signed, is_long) {
        (true, true) => CType::Long,
        (true, false) => CType::Int,
        (false, true) => CType::ULong,
        (false, false) => CType::UInt,
    };
    Some((op, Some(ty)))
}

/// Whether the overflow built-ins take operands of type `ty` and results of it.
fn is_narrow(ty: &CType) -> bool {
    ty.is_integer() && !ty.is_wide()
}

/// Whether `name` allocates on the stack. gcc takes both names, whether declared or not.
fn is_alloca(name: &str) -> bool {
    matches!(name, "alloca" | "__builtin_alloca")
}

/// The type of a call of the built-in `name`, if it is one of this module's.
pub(crate) fn builtin_type(name: &str) -> Option<CType> {
    if name == "__builtin_expect" {
        return Some(CType::Long);
    }
    if name == "__builtin_constant_p" {
        return Some(CType::Int);
    }
    if is_alloca(name) || name == "__builtin_frame_address" {
        return Some(CType::Ptr(Box::new(CType::Void)));
    }
    if overflow_builtin(name).is_some() {
        return Some(CType::Int);
    }
    bit_builtin(name).map(|(_, _, ret)| ret)
}

/// Whether `expr` is `__builtin_expect(e, c)` with a constant `c`, and whether `c` is true.
pub(super) fn expected_truth(expr: &Expr) -> Option<bool> {
    let Expr::Call { callee, args } = expr else {
        return None;
    };
    let is_expect = matches!(&callee.expr, Expr::Var(name) if name == "__builtin_expect");
    match args.as_slice() {
        [_, expected] if is_expect => constant(expected).map(|c| c != 0),
        _ => None,
    }
}

/// What `__builtin_expect(e, c)` has for `e`, where a test of the whole is a test of `e`.
pub(super) fn expected_condition(expr: &Expr) -> Option<&SpannedExpr> {
    let Expr::Call { callee, args } = expr else {
        return None;
    };
    let is_expect = matches!(&callee.expr, Expr::Var(name) if name == "__builtin_expect");
    let [condition, _] = args.as_slice() else {
        return None;
    };
    // Any other is converted to a long first, which can make a fraction zero.
    let is_truth = match &condition.expr {
        Expr::UnaryOp { op, .. } => matches!(op, UnaryOp::Not),
        Expr::BinOp { op, .. } => matches!(
            op,
            BinOp::And
                | BinOp::Or
                | BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Gt
                | BinOp::Le
                | BinOp::Ge
        ),
        _ => false,
    };
    (is_expect && is_truth).then_some(condition)
}

impl FnCtx<'_> {
    /// Compiles a call of a gcc built-in that is no library function, or returns `None` if
    /// `name` is not one. As there, the number of zeros in 0 is any value.
    pub(super) fn compile_builtin(
        &mut self,
        name: &str,
        args: &[SpannedExpr],
        span: Span,
    ) -> Result<Option<(Value, CType)>, TinyErr> {
        let expects = |count: usize| {
            if args.len() == count {
                return Ok(());
            }
            let message = format!("'{name}' expects {count} argument(s), got {}", args.len());
            Err(err(span, message))
        };
        // Says that control never gets here, which nothing makes use of.
        if name == "__builtin_unreachable" {
            return Ok(Some((self.builder.iconst(0, Type::I32), CType::Int)));
        }
        // Changes only how fast what follows is.
        if name == "__builtin_prefetch" {
            for arg in args {
                self.compile_expr(arg)?;
            }
            return Ok(Some((self.builder.iconst(0, Type::I32), CType::Int)));
        }
        // An address in this function's frame, which is all that a check of the stack's depth
        // needs. No register holds where the frame starts.
        if name == "__builtin_frame_address" {
            expects(1)?;
            let level = evaluate(&args[0], self.struct_registry);
            if !matches!(level, Some(Constant::Int(level)) if level.bits == 0) {
                return Err(err(
                    span,
                    "only the frame of the function itself is supported",
                ));
            }
            let slot = self.builder.create_stack_slot(8, 8);
            let address = self.builder.stack_addr(slot);
            return Ok(Some((address, CType::Ptr(Box::new(CType::Void)))));
        }
        // Its argument is not evaluated.
        if name == "__builtin_constant_p" {
            expects(1)?;
            let is_constant = evaluate(&args[0], self.struct_registry).is_some();
            let value = self.builder.iconst(is_constant.into(), Type::I32);
            return Ok(Some((value, CType::Int)));
        }
        if name == "__builtin_expect" {
            expects(2)?;
            let (value, from) = self.compile_expr(&args[0])?;
            self.compile_expr(&args[1])?;
            return Ok(Some((
                self.emit_convert(value, &from, &CType::Long),
                CType::Long,
            )));
        }
        if is_alloca(name) {
            expects(1)?;
            let (bytes, from) = self.compile_expr(&args[0])?;
            let bytes = self.emit_convert(bytes, &from, &CType::ULong);
            let address = self.builder.stack_allocate(bytes);
            return Ok(Some((address, CType::Ptr(Box::new(CType::Void)))));
        }
        if let Some((op, ty)) = overflow_builtin(name) {
            expects(3)?;
            return self.compile_overflow(op, ty, args, span).map(Some);
        }
        let Some((op, ty, ret)) = bit_builtin(name) else {
            return Ok(None);
        };
        expects(1)?;
        let (value, from) = self.compile_expr(&args[0])?;
        let value = self.emit_convert(value, &from, &ty);
        let result = self.compile_bits(op, value, &ty);
        // A count is computed in the operand's type.
        let result = match op {
            BitOp::ByteSwap => result,
            _ => self.emit_convert(result, &ty, &CType::Int),
        };
        Ok(Some((result, ret)))
    }

    /// `op` of `value`, in its own type `ty`.
    fn compile_bits(&mut self, op: BitOp, value: Value, ty: &CType) -> Value {
        let ir = ty.to_ir_type().expect("the type of an operand is scalar");
        let builder = &mut self.builder;
        match op {
            BitOp::TrailingZeros => builder.lowest_bit(value),
            BitOp::LeadingZeros => {
                let bit = builder.highest_bit(value);
                let last = builder.iconst(i64::from(ty.bit_width()) - 1, ir);
                builder.xor(bit, last)
            }
            BitOp::FirstSet => {
                let bit = builder.lowest_bit(value);
                let one = builder.iconst(1, ir.clone());
                let number = builder.add(bit, one);
                let zero = builder.iconst(0, ir);
                let is_zero = builder.icmp(CondCode::Eq, value, zero);
                builder.select(CondCode::Eq, is_zero, zero, number)
            }
            BitOp::Count => builder.count_ones(value),
            BitOp::Parity => {
                let count = builder.count_ones(value);
                let one = builder.iconst(1, ir);
                builder.and(count, one)
            }
            BitOp::ByteSwap => builder.byte_swap(value),
        }
    }

    /// `__builtin_add_overflow(a, b, result)` and its like: stores what fits of the exact
    /// result, and is 1 if that is not all of it.
    fn compile_overflow(
        &mut self,
        op: Arith,
        ty: Option<CType>,
        args: &[SpannedExpr],
        span: Span,
    ) -> Result<(Value, CType), TinyErr> {
        let mut operands = Vec::new();
        for arg in &args[..2] {
            let (value, from) = self.compile_expr(arg)?;
            let to = ty.clone().unwrap_or_else(|| from.clone());
            if !is_narrow(&from) {
                return Err(err(
                    arg.span,
                    "an integer of 64 bits at most has to be here",
                ));
            }
            operands.push((self.emit_convert(value, &from, &to), to));
        }
        let (address, pointer) = self.compile_expr(&args[2])?;
        let target = match &pointer {
            CType::Ptr(target) if is_narrow(target.unqualified()) => target.unqualified(),
            _ => {
                return Err(err(
                    span,
                    "the result needs a pointer to an integer of 64 bits at most",
                ));
            }
        };
        let (a, a_ty) = operands[0].clone();
        let (b, b_ty) = operands[1].clone();
        let (result, flags, lost) = if a_ty == *target && b_ty == *target {
            self.builder.overflowing(op, target.is_signed(), a, b)
        } else {
            self.exact(op, (a, &a_ty), (b, &b_ty), target)
        };
        self.builder.store(address, result);
        let one = self.builder.iconst(1, Type::I32);
        let zero = self.builder.iconst(0, Type::I32);
        let overflowed = self.builder.select(lost, flags, one, zero);
        Ok((overflowed, CType::Int))
    }

    /// `a op b` computed in 128 bits, which hold it exactly, and then made a `target`. Returns
    /// that, and the flags and condition under which it is another number.
    fn exact(
        &mut self,
        op: Arith,
        (a, a_ty): (Value, &CType),
        (b, b_ty): (Value, &CType),
        target: &CType,
    ) -> (Value, Value, CondCode) {
        let wide_a = self.widen(a, a_ty);
        let wide_b = self.widen(b, b_ty);
        let [low, high] = match op {
            Arith::Add => self.builder.add_wide(wide_a, wide_b),
            Arith::Sub => self.builder.sub_wide(wide_a, wide_b),
            Arith::Mul => {
                let [low, mut high] = self.builder.mul_wide(false, wide_a[0], wide_b[0]);
                // A negative operand was read as 2^64 more than it is.
                for (sign, other) in [(wide_a[1], wide_b[0]), (wide_b[1], wide_a[0])] {
                    let excess = self.builder.and(sign, other);
                    high = self.builder.sub(high, excess);
                }
                [low, high]
            }
        };
        let result = self.emit_convert(low, &CType::ULong, target);
        let held = self.widen(result, target);
        // An unsigned product with its top bit set has a high half that no extension has.
        let low_lost = self.builder.xor(held[0], low);
        let high_lost = self.builder.xor(held[1], high);
        let lost = self.builder.or(low_lost, high_lost);
        let zero = self.builder.iconst(0, Type::I64);
        let flags = self.builder.icmp(CondCode::Ne, lost, zero);
        (result, flags, CondCode::Ne)
    }

    /// The low and the high half of `value`, extended to 128 bits.
    pub(super) fn widen(&mut self, value: Value, ty: &CType) -> [Value; 2] {
        let low = self.emit_convert(value, ty, &CType::Long);
        let high = if ty.is_signed() {
            let sign = self.builder.iconst(63, Type::I64);
            self.builder.sar(low, sign)
        } else {
            self.builder.iconst(0, Type::I64)
        };
        [low, high]
    }
}
