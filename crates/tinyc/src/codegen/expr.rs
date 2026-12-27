use std::mem;

use blitzgen::ir::builder::{Arg, Value};
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::effectful::BlockId;
use blitzgen::ir::types::Type;

use crate::ast::{BinOp, CType, Expr, FunctionType, IntConst, SpannedExpr, UnaryOp};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::builtins::{expected_condition, expected_truth};
use super::convention::{Convention, Passing, Returning};
use super::instructions::library_builtin;
use super::stmts::compile_block_expr;
use super::{FnCtx, err};

impl<'b> FnCtx<'b> {
    /// Emit pointer +/- integer arithmetic: scale the integer by pointee size.
    pub(super) fn emit_ptr_arith(
        &mut self,
        ptr: Value,
        ptr_ty: &CType,
        idx: Value,
        span: Span,
        idx_ty: &CType,
        is_sub: bool,
    ) -> Result<(Value, CType), TinyErr> {
        if *ptr_ty.pointee() == CType::Void {
            return Err(err(span, "pointer arithmetic on void* is not allowed"));
        }
        let elem_size = self.pointee_elem_size(ptr_ty.pointee())?;
        let idx = self.emit_convert(idx, idx_ty, &CType::Long);
        let scale = self.builder.iconst(elem_size, Type::I64);
        let offset = self.builder.mul(idx, scale);
        let result = if is_sub {
            self.builder.sub(ptr, offset)
        } else {
            self.builder.add(ptr, offset)
        };
        Ok((result, ptr_ty.clone()))
    }

    /// Build a float zero constant matching the given float type.
    pub(super) fn emit_float_zero(&mut self, ty: &CType) -> Value {
        if *ty == CType::Float {
            self.builder.fconst_f32(0.0f32)
        } else {
            self.builder.fconst(0.0f64)
        }
    }

    /// Compute the byte size of a pointee type, looking up structs in the registry.
    pub(super) fn pointee_elem_size(&self, pointee: &CType) -> Result<i64, TinyErr> {
        self.struct_registry
            .check_complete(pointee, Span::default())?;
        Ok(self.struct_registry.size_of(pointee).into())
    }

    /// An `Iconst` holds its value sign-extended from its width, so a `UInt` above
    /// `i32::MAX` rides as its negative twin: `4294967295u` is the same bits as `-1`, and
    /// the condition codes are what make the two behave apart.
    pub(super) fn int_constant(&mut self, constant: &IntConst) -> Value {
        if constant.ty.is_wide() {
            return self.wide_constant(constant.bits);
        }
        let ty = constant.ty.to_ir_type();
        let bits = if constant.ty.bit_width() == 32 {
            i64::from(constant.bits as i32)
        } else {
            constant.bits as i64
        };
        let ty = ty.expect("an integer constant has a scalar type");
        self.builder.iconst(bits, ty)
    }

    /// Convert a value to Flags using a typed zero constant.
    fn val_to_flags(&mut self, val: Value, ty: &CType) -> Value {
        if ty.is_struct() {
            panic!("val_to_flags() called on struct type");
        }
        if ty.is_float() {
            // NaN is truthy, so use UnordNe: true if val!=0 or val is NaN.
            let zero = self.emit_float_zero(ty);
            return self.builder.fcmp(CondCode::UnordNe, val, zero);
        }
        let (val, ty) = self.truth_of(val, ty);
        let ir_ty = ty.to_ir_type().unwrap();
        let zero = self.builder.iconst(0, ir_ty);
        self.builder.icmp(CondCode::Ne, val, zero)
    }

    /// Branch to `then_block` when `sexpr` holds and to `else_block` when it
    /// does not.
    ///
    /// `&&` and `||` lower as control flow here, the way C defines them: the
    /// right operand runs only on the edge where the left one has not decided,
    /// and neither operand's truth is ever a value. Lowering them through
    /// `compile_binop` instead builds a 0/1 result at a join and branches on it
    /// again, which leaves the backend a join to thread. `!` swaps the targets.
    /// Anything else is one comparison, or one value tested against zero, from
    /// [`Self::compile_cond`].
    pub(super) fn compile_cond_branch(
        &mut self,
        sexpr: &SpannedExpr,
        then_block: BlockId,
        else_block: BlockId,
    ) -> Result<(), TinyErr> {
        self.compile_likely_branch(sexpr, then_block, else_block, None)
    }

    /// [`Self::compile_cond_branch`], where `likely` is how the test nearly always comes out.
    fn compile_likely_branch(
        &mut self,
        sexpr: &SpannedExpr,
        then_block: BlockId,
        else_block: BlockId,
        likely: Option<bool>,
    ) -> Result<(), TinyErr> {
        let likely = expected_truth(&sexpr.expr).or(likely);
        match &sexpr.expr {
            Expr::BinOp {
                op: op @ (BinOp::And | BinOp::Or),
                lhs,
                rhs,
            } => {
                let rhs_block = self.builder.create_block();
                // A true `&&` and a false `||` say how both operands come out. The other way
                // round, either one may be the reason.
                let is_and = matches!(op, BinOp::And);
                let lhs_likely = likely.filter(|&truth| truth == is_and);
                if is_and {
                    self.compile_likely_branch(lhs, rhs_block, else_block, lhs_likely)?;
                } else {
                    self.compile_likely_branch(lhs, then_block, rhs_block, lhs_likely)?;
                }
                self.builder.seal_block(rhs_block);
                self.builder.set_block(rhs_block);
                self.compile_likely_branch(rhs, then_block, else_block, likely)
            }
            Expr::UnaryOp {
                op: UnaryOp::Not,
                expr: inner,
            } => self.compile_likely_branch(inner, else_block, then_block, likely.map(|l| !l)),
            expr if let Some(condition) = expected_condition(expr) => {
                self.compile_likely_branch(condition, then_block, else_block, likely)
            }
            _ => {
                let flags = self.compile_cond(sexpr)?;
                self.builder.branch(flags, then_block, else_block, &[], &[]);
                if let Some(truth) = likely {
                    self.builder
                        .mark_rare(if truth { else_block } else { then_block });
                }
                Ok(())
            }
        }
    }

    /// Compile an expression as a branch condition, returning Flags directly.
    pub(super) fn compile_cond(&mut self, sexpr: &SpannedExpr) -> Result<Value, TinyErr> {
        match &sexpr.expr {
            Expr::BinOp { op, lhs, rhs } => {
                let cc = match op {
                    BinOp::Eq => Some(CondCode::Eq),
                    BinOp::Ne => Some(CondCode::Ne),
                    BinOp::Lt => Some(CondCode::Slt),
                    BinOp::Gt => Some(CondCode::Sgt),
                    BinOp::Le => Some(CondCode::Sle),
                    BinOp::Ge => Some(CondCode::Sge),
                    _ => None,
                };
                if cc.is_some() {
                    let (l, lt) = self.compile_expr(lhs)?;
                    let (r, rt) = self.compile_expr(rhs)?;
                    let (l, r, common) = self.emit_usual_conversion(l, &lt, r, &rt);
                    if common.is_wide() {
                        let (holds, ty) = self.wide_binop(*op, l, r, &common);
                        return Ok(self.val_to_flags(holds, &ty));
                    }
                    if common.is_float() {
                        // NaN-aware float comparisons for branch conditions.
                        // Eq/Ne: OrdEq/UnordNe expanded to multi-instruction jumps in terminator.
                        // Lt/Le: swap operands and use Ugt/Uge (JA/JAE are NaN-safe).
                        // Gt/Ge: Ugt/Uge are already NaN-safe.
                        let cc = match op {
                            BinOp::Eq => CondCode::OrdEq,
                            BinOp::Ne => CondCode::UnordNe,
                            BinOp::Lt => return Ok(self.builder.fcmp(CondCode::Ugt, r, l)),
                            BinOp::Le => return Ok(self.builder.fcmp(CondCode::Uge, r, l)),
                            BinOp::Gt => CondCode::Ugt,
                            BinOp::Ge => CondCode::Uge,
                            _ => unreachable!(),
                        };
                        return Ok(self.builder.fcmp(cc, l, r));
                    }
                    // Pick signed/unsigned condition code.
                    let cc = match op {
                        BinOp::Eq => CondCode::Eq,
                        BinOp::Ne => CondCode::Ne,
                        BinOp::Lt => {
                            if common.is_unsigned() {
                                CondCode::Ult
                            } else {
                                CondCode::Slt
                            }
                        }
                        BinOp::Gt => {
                            if common.is_unsigned() {
                                CondCode::Ugt
                            } else {
                                CondCode::Sgt
                            }
                        }
                        BinOp::Le => {
                            if common.is_unsigned() {
                                CondCode::Ule
                            } else {
                                CondCode::Sle
                            }
                        }
                        BinOp::Ge => {
                            if common.is_unsigned() {
                                CondCode::Uge
                            } else {
                                CondCode::Sge
                            }
                        }
                        _ => unreachable!(),
                    };
                    Ok(self.builder.icmp(cc, l, r))
                } else {
                    let (val, ty) = self.compile_expr(sexpr)?;
                    Ok(self.val_to_flags(val, &ty))
                }
            }
            Expr::UnaryOp {
                op: UnaryOp::Not,
                expr: inner,
            } => {
                let (val, ty) = self.compile_expr(inner)?;
                if ty.is_float() {
                    let zero = self.emit_float_zero(&ty);
                    Ok(self.builder.fcmp(CondCode::Eq, val, zero))
                } else {
                    let (val, ty) = self.emit_promote(val, &ty);
                    let (val, ty) = self.truth_of(val, &ty);
                    let zero = self.builder.iconst(0, ty.to_ir_type().unwrap());
                    Ok(self.builder.icmp(CondCode::Eq, val, zero))
                }
            }
            _ => {
                let (val, ty) = self.compile_expr(sexpr)?;
                Ok(self.val_to_flags(val, &ty))
            }
        }
    }

    pub(super) fn compile_expr(&mut self, sexpr: &SpannedExpr) -> Result<(Value, CType), TinyErr> {
        let outer = self.builder.set_line(sexpr.span.line);
        let done = self.compile_expr_here(sexpr);
        self.builder.set_line(outer);
        done
    }

    /// Compiles an expression that belongs to the line the builder is at.
    pub(super) fn compile_expr_here(
        &mut self,
        sexpr: &SpannedExpr,
    ) -> Result<(Value, CType), TinyErr> {
        let span = sexpr.span;
        match &sexpr.expr {
            Expr::IntLit(constant) => Ok((self.int_constant(constant), constant.ty.clone())),
            Expr::FloatLit(bits, is_float) => {
                if *is_float {
                    // f suffix: interpret as f32
                    let f64_val = f64::from_bits(*bits);
                    let f32_val = f64_val as f32;
                    let val = self.builder.fconst_f32(f32_val);
                    Ok((val, CType::Float))
                } else {
                    // No suffix: double
                    let f64_val = f64::from_bits(*bits);
                    let val = self.builder.fconst(f64_val);
                    Ok((val, CType::Double))
                }
            }
            Expr::StringLit(bytes) => {
                let label = self.strings.label(bytes);
                let addr = self.builder.global_addr(&label);
                Ok((addr, CType::Ptr(Box::new(CType::Char))))
            }
            Expr::Var(_)
            | Expr::Index { .. }
            | Expr::FieldAccess { .. }
            | Expr::CompoundLiteral { .. }
            | Expr::UnaryOp {
                op: UnaryOp::Deref, ..
            } => {
                let place = self.compile_place(sexpr)?;
                Ok(self.load_place(place))
            }
            Expr::UnaryOp {
                op: UnaryOp::AddrOf,
                expr: inner,
            } => self.compile_addr_of(inner),
            Expr::UnaryOp { op, expr } => {
                let (val, ty) = self.compile_expr(expr)?;
                match op {
                    UnaryOp::Plus => Ok(self.emit_promote(val, &ty)),
                    UnaryOp::Neg => {
                        if ty.is_wide() {
                            Ok((self.negate_wide(val), ty))
                        } else if ty.is_float() {
                            // Use -0.0 (not +0.0) so fsub(-0.0, x) is IEEE-correct
                            // for all cases including -(+0.0) = -0.0.
                            let neg_zero = if ty == CType::Float {
                                self.builder.fconst_f32(-0.0f32)
                            } else {
                                self.builder.fconst(-0.0f64)
                            };
                            Ok((self.builder.fsub(neg_zero, val), ty))
                        } else {
                            let (val, ty) = self.emit_promote(val, &ty);
                            Ok((self.builder.neg(val), ty))
                        }
                    }
                    UnaryOp::Not => {
                        // !x == (x == 0) -> I32 result
                        if ty.is_float() {
                            let zero = self.emit_float_zero(&ty);
                            Ok((self.emit_fcmp_val(CondCode::Eq, val, zero), CType::Int))
                        } else {
                            let (val, ty) = self.emit_promote(val, &ty);
                            let (val, ty) = self.truth_of(val, &ty);
                            let zero = self.builder.iconst(0, ty.to_ir_type().unwrap());
                            Ok((self.emit_icmp_val(CondCode::Eq, val, zero), CType::Int))
                        }
                    }
                    UnaryOp::BitNot => {
                        if ty.is_wide() {
                            return Ok((self.invert_wide(val), ty));
                        }
                        // ~x == x ^ -1
                        let (val, ty) = self.emit_promote(val, &ty);
                        let all_ones = self.builder.iconst(-1, ty.to_ir_type().unwrap());
                        Ok((self.builder.xor(val, all_ones), ty))
                    }
                    UnaryOp::Deref | UnaryOp::AddrOf => {
                        unreachable!("lvalue operators are matched above")
                    }
                }
            }
            Expr::BinOp { op, lhs, rhs } => self.compile_binop(*op, lhs, rhs),
            Expr::Call { callee, args } => self.compile_call(callee, args, span),
            Expr::VaArg { list, ty } => self.compile_va_arg(list, ty, span),
            Expr::Cast { ty, expr } => {
                let (val, from_ty) = self.compile_expr(expr)?;
                let ty = ty.unqualified();
                if *ty == CType::Void {
                    // A void expression is an int here, which nothing reads.
                    return Ok((self.builder.iconst(0, Type::I32), CType::Int));
                }
                let converted = self.emit_convert(val, &from_ty, ty);
                Ok((converted, ty.clone()))
            }
            Expr::Sizeof(ty) => {
                self.struct_registry.check_complete(ty, span)?;
                let size = self.struct_registry.size_of(ty).into();
                let val = self.builder.iconst(size, Type::I64);
                Ok((val, CType::ULong))
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => self.compile_ternary(cond, then_expr, else_expr),
            Expr::PreIncrement(inner) => self.compile_inc_dec(inner, true, true),
            Expr::PreDecrement(inner) => self.compile_inc_dec(inner, false, true),
            Expr::PostIncrement(inner) => self.compile_inc_dec(inner, true, false),
            Expr::PostDecrement(inner) => self.compile_inc_dec(inner, false, false),
            Expr::Assign { target, op, value } => self.compile_assign(target, *op, value, span),
            Expr::Comma(left, right) => {
                self.compile_expr(left)?;
                self.compile_expr(right)
            }
            Expr::Block { body, .. } => compile_block_expr(self, body),
        }
    }

    fn compile_binop(
        &mut self,
        op: BinOp,
        lhs: &SpannedExpr,
        rhs: &SpannedExpr,
    ) -> Result<(Value, CType), TinyErr> {
        match op {
            BinOp::And => {
                // Short-circuit: if left is false, result is 0.
                let (l, lt) = self.compile_expr(lhs)?;
                let lcond = self.val_to_flags(l, &lt);

                let bb_rhs = self.builder.create_block();
                let (bb_merge, merge_params) = self.builder.create_block_with_params(&[Type::I32]);
                let merge_val = merge_params[0];

                let zero_i32 = self.builder.iconst(0, Type::I32);
                self.builder
                    .branch(lcond, bb_rhs, bb_merge, &[], &[zero_i32]);

                self.builder.seal_block(bb_rhs);
                self.builder.set_block(bb_rhs);
                let (r, rt) = self.compile_expr(rhs)?;
                let r_flags = self.val_to_flags(r, &rt);
                let one = self.builder.iconst(1, Type::I32);
                let zero2 = self.builder.iconst(0, Type::I32);
                let rbool = self.builder.select(CondCode::Ne, r_flags, one, zero2);
                if !self.builder.is_current_block_terminated() {
                    self.builder.jump(bb_merge, &[rbool]);
                }

                self.builder.seal_block(bb_merge);
                self.builder.set_block(bb_merge);
                Ok((merge_val, CType::Int))
            }
            BinOp::Or => {
                // Short-circuit: if left is true, result is 1.
                let (l, lt) = self.compile_expr(lhs)?;
                let lcond = self.val_to_flags(l, &lt);

                let bb_rhs = self.builder.create_block();
                let (bb_merge, merge_params) = self.builder.create_block_with_params(&[Type::I32]);
                let merge_val = merge_params[0];

                let one_i32 = self.builder.iconst(1, Type::I32);
                self.builder
                    .branch(lcond, bb_merge, bb_rhs, &[one_i32], &[]);

                self.builder.seal_block(bb_rhs);
                self.builder.set_block(bb_rhs);
                let (r, rt) = self.compile_expr(rhs)?;
                let r_flags = self.val_to_flags(r, &rt);
                let one = self.builder.iconst(1, Type::I32);
                let zero2 = self.builder.iconst(0, Type::I32);
                let rbool = self.builder.select(CondCode::Ne, r_flags, one, zero2);
                if !self.builder.is_current_block_terminated() {
                    self.builder.jump(bb_merge, &[rbool]);
                }

                self.builder.seal_block(bb_merge);
                self.builder.set_block(bb_merge);
                Ok((merge_val, CType::Int))
            }
            _ => {
                let l = self.compile_expr(lhs)?;
                let r = self.compile_expr(rhs)?;
                self.apply_binop(op, l, r, lhs.span)
            }
        }
    }

    /// A binary operator other than `&&` and `||` applied to two values, with
    /// C's conversions (C17 6.5.5 through 6.5.12). Shared by the operator
    /// itself and by compound assignment, whose left operand is a place that
    /// must be evaluated once.
    pub(super) fn apply_binop(
        &mut self,
        op: BinOp,
        (l, lt): (Value, CType),
        (r, rt): (Value, CType),
        span: Span,
    ) -> Result<(Value, CType), TinyErr> {
        match op {
            // Shifts promote each side alone, and the result has the left's type.
            BinOp::Shl | BinOp::Shr => {
                let (l, lt) = self.emit_promote(l, &lt);
                let (r, rt) = self.emit_promote(r, &rt);
                if lt.is_wide() {
                    let count = self.emit_convert(r, &rt, &CType::ULong);
                    return Ok((self.shift_wide(op, l, count, &lt), lt));
                }
                let r = self.emit_convert(r, &rt, &lt);
                let shifted = match op {
                    BinOp::Shl => self.builder.shl(l, r),
                    _ if lt.is_signed() => self.builder.sar(l, r),
                    _ => self.builder.shr(l, r),
                };
                Ok((shifted, lt))
            }
            BinOp::Add if lt.is_pointer() && rt.is_integer() => {
                self.emit_ptr_arith(l, &lt, r, span, &rt, false)
            }
            BinOp::Add if lt.is_integer() && rt.is_pointer() => {
                self.emit_ptr_arith(r, &rt, l, span, &lt, false)
            }
            BinOp::Sub if lt.is_pointer() && rt.is_integer() => {
                self.emit_ptr_arith(l, &lt, r, span, &rt, true)
            }
            BinOp::Sub if lt.is_pointer() && rt.is_pointer() => {
                self.emit_ptr_difference(l, &lt, r, span)
            }
            _ => {
                let (l, r, common) = self.emit_usual_conversion(l, &lt, r, &rt);
                if common.is_wide() {
                    return Ok(self.wide_binop(op, l, r, &common));
                }
                match comparison(op, &common) {
                    Some(cc) if common.is_float() => Ok((self.emit_fcmp_val(cc, l, r), CType::Int)),
                    Some(cc) => Ok((self.emit_icmp_val(cc, l, r), CType::Int)),
                    None if common.is_float() => Ok((self.emit_float_op(op, l, r, span)?, common)),
                    None => Ok((self.emit_int_op(op, l, r, common.is_unsigned()), common)),
                }
            }
        }
    }

    fn emit_ptr_difference(
        &mut self,
        l: Value,
        lt: &CType,
        r: Value,
        span: Span,
    ) -> Result<(Value, CType), TinyErr> {
        // C17 6.5.6p9: the difference of two pointers into the same
        // array is the number of *elements* between them, and its
        // type is ptrdiff_t. Subtracting the addresses gives bytes,
        // which is the same answer only for a one-byte pointee.
        let pointee = lt.pointee().clone();
        if pointee == CType::Void {
            return Err(err(span, "pointer arithmetic on void* is not allowed"));
        }
        let elem_size = self.pointee_elem_size(&pointee)?;
        let bytes = self.builder.sub(l, r);
        // C17 6.5.6p9 defines the difference only for pointers into
        // the same array, so the byte distance is an exact multiple
        // of the element size and the division has no remainder to
        // round. That makes an arithmetic shift right exact where a
        // signed division would emit its whole rounding sequence.
        let result = if elem_size == 1 {
            bytes
        } else if elem_size > 0 && elem_size.count_ones() == 1 {
            let sh = self
                .builder
                .iconst(elem_size.trailing_zeros() as i64, Type::I64);
            self.builder.sar(bytes, sh)
        } else {
            let scale = self.builder.iconst(elem_size, Type::I64);
            self.builder.sdiv(bytes, scale)
        };
        Ok((result, CType::Long))
    }

    fn emit_float_op(
        &mut self,
        op: BinOp,
        l: Value,
        r: Value,
        span: Span,
    ) -> Result<Value, TinyErr> {
        match op {
            BinOp::Add => Ok(self.builder.fadd(l, r)),
            BinOp::Sub => Ok(self.builder.fsub(l, r)),
            BinOp::Mul => Ok(self.builder.fmul(l, r)),
            BinOp::Div => Ok(self.builder.fdiv(l, r)),
            BinOp::Mod => Err(err(
                span,
                "modulo operator '%' not supported on float types (use fmod from libm)",
            )),
            _ => Err(err(span, format!("operator {op:?} needs integer operands"))),
        }
    }

    fn emit_int_op(&mut self, op: BinOp, l: Value, r: Value, unsigned: bool) -> Value {
        match op {
            BinOp::Add => self.builder.add(l, r),
            BinOp::Sub => self.builder.sub(l, r),
            BinOp::Mul => self.builder.mul(l, r),
            BinOp::Div if unsigned => self.builder.udiv(l, r),
            BinOp::Div => self.builder.sdiv(l, r),
            BinOp::Mod if unsigned => self.builder.urem(l, r),
            BinOp::Mod => self.builder.srem(l, r),
            BinOp::BitAnd => self.builder.and(l, r),
            BinOp::BitOr => self.builder.or(l, r),
            BinOp::BitXor => self.builder.xor(l, r),
            BinOp::Shl | BinOp::Shr => unreachable!("apply_binop shifts before converting"),
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
                unreachable!("apply_binop compiles a comparison as one")
            }
            BinOp::And | BinOp::Or => {
                unreachable!("the short-circuit operators are compiled by compile_binop")
            }
        }
    }

    /// A call of a named function, of the function a value points to (C17, section 6.5.2.2),
    /// or of what is built in.
    fn compile_call(
        &mut self,
        callee: &SpannedExpr,
        args: &[SpannedExpr],
        call_span: Span,
    ) -> Result<(Value, CType), TinyErr> {
        // The calls inside this one are ordinary.
        let must_tail = mem::take(&mut self.must_tail);
        let name = match &callee.expr {
            Expr::Var(name) if !self.names_variable(name) => Some(name.as_str()),
            _ => None,
        };
        // The address of the callee, or else its name.
        let (address, function) = if let Some(name) = name {
            if let Some(result) = self.compile_atomic(name, args, call_span)? {
                return Ok(result);
            }
            if let Some(result) = self.compile_va_call(name, args, call_span)? {
                return Ok(result);
            }
            if let Some(result) = self.compile_instruction(name, args, call_span)? {
                return Ok(result);
            }
            if let Some(result) = self.compile_builtin(name, args, call_span)? {
                return Ok(result);
            }
            if let Some((library, function)) = library_builtin(name) {
                (Err(library), function)
            } else {
                let function = self.fn_signatures.get(name).cloned();
                let msg = || err(call_span, format!("undefined function '{name}'"));
                self.calls_returning_twice |= self.returning_twice.contains(name);
                (Err(name), function.ok_or_else(msg)?)
            }
        } else {
            let (address, ty) = self.compile_expr(callee)?;
            let pointee = if ty.is_pointer() { ty.pointee() } else { &ty };
            let CType::Function(function) = pointee else {
                return Err(err(call_span, format!("{ty:?} is not a function")));
            };
            (Ok(address), (**function).clone())
        };
        let (values, types) = self.compile_args(&function, args, call_span)?;
        let convention = Convention::new(&function, &types, self.struct_registry, call_span)?;
        if must_tail {
            self.check_tail_call(&function, &convention, call_span)?;
        }
        let returned_to = match (&convention.returning, self.result_address) {
            // The callee writes where this function would have.
            (Returning::ByAddress, Some(to)) if must_tail => Some(to),
            (Returning::ByAddress, _) => Some(self.make_room(&function.ret)),
            _ => None,
        };
        let mut passed: Vec<Arg> = returned_to.into_iter().map(Arg::Value).collect();
        for ((value, ty), passing) in values.into_iter().zip(&types).zip(&convention.params) {
            match passing {
                Passing::Scalar(_) => passed.push(Arg::Value(value)),
                Passing::Parts(_) if ty.is_wide() => {
                    passed.extend(self.halves_of(value).map(Arg::Value));
                }
                passing if ty.is_wide() => {
                    let copy = self.make_room(ty);
                    self.store_wide(copy, value);
                    self.pass_struct(copy, ty, passing, &mut passed, call_span)?;
                }
                passing => self.pass_struct(value, ty, passing, &mut passed, call_span)?,
            }
        }

        let FunctionType {
            ret,
            variadic,
            conv,
            ..
        } = function;
        if must_tail {
            match address {
                Err(name) => self.builder.tail_call(name, &passed, conv),
                Ok(address) => self.builder.tail_call_value(address, &passed, conv),
            }
            return Ok((self.builder.iconst(0, Type::I32), CType::Int));
        }
        let ret_types = convention.returning.types();
        let results = match address {
            Err(name) => self
                .builder
                .call_with(name, &passed, &ret_types, conv, variadic),
            Ok(address) => self
                .builder
                .call_value(address, &passed, &ret_types, conv, variadic),
        };
        Ok(match convention.returning {
            Returning::Nothing => (self.builder.iconst(0, Type::I32), CType::Int),
            Returning::Scalar(_) => (results[0], ret),
            Returning::Parts(_) if ret.is_wide() => (self.wide([results[0], results[1]]), ret),
            // The value of a struct is its address.
            Returning::Parts(parts) => {
                let addr = self.make_room(&ret);
                self.store_parts(addr, &parts, &results);
                (addr, ret)
            }
            Returning::ByAddress => (returned_to.expect("room was made"), ret),
        })
    }

    /// `__attribute__((musttail)) return` of the call `call`, which ends the block.
    pub(super) fn compile_tail_call(&mut self, call: &SpannedExpr) -> Result<(), TinyErr> {
        let Expr::Call { callee, args } = &call.expr else {
            return Err(err(call.span, "'musttail' is for the return of a call"));
        };
        self.must_tail = true;
        self.compile_call(callee, args, call.span)?;
        // What is built in takes no jump.
        if !self.is_terminated() {
            return Err(err(call.span, "'musttail' is for the call of a function"));
        }
        Ok(())
    }

    /// Rejects a `musttail` call of `function` that would not return what this function does, or
    /// that hands over what is in this function's frame.
    fn check_tail_call(
        &self,
        function: &FunctionType,
        convention: &Convention,
        span: Span,
    ) -> Result<(), TinyErr> {
        if function.ret != self.fn_return_type {
            let (theirs, ours) = (&function.ret, &self.fn_return_type);
            let msg = format!("a 'musttail' call that returns {theirs:?} and not {ours:?}");
            return Err(err(span, msg));
        }
        if function.variadic {
            return Err(err(span, "a 'musttail' call of a function with '...'"));
        }
        let in_frame = |passing: &Passing| matches!(passing, Passing::ByAddress);
        if convention.params.iter().any(in_frame) {
            return Err(err(
                span,
                "a 'musttail' call that passes a copy by its address",
            ));
        }
        Ok(())
    }

    /// The arguments of a call of `function`, converted to its parameters' types, and their types.
    fn compile_args(
        &mut self,
        function: &FunctionType,
        args: &[SpannedExpr],
        call_span: Span,
    ) -> Result<(Vec<Value>, Vec<CType>), TinyErr> {
        let expected = function.params.len();
        let fits = if function.variadic {
            args.len() >= expected
        } else {
            args.len() == expected
        };
        if !fits {
            let least = if function.variadic { "at least " } else { "" };
            let msg = format!(
                "this function expects {least}{expected} argument(s), got {}",
                args.len()
            );
            return Err(err(call_span, msg));
        }
        let mut values = Vec::new();
        let mut types = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            let (value, ty) = self.compile_expr(arg)?;
            // Past the declared parameters there is no type to convert to, so
            // C17 6.5.2.2p7's default argument promotions apply instead: the
            // integer promotions, and `float` to `double`. An array has already
            // decayed at parse time.
            let to = match function.params.get(i) {
                Some(param) => param.unqualified().clone(),
                None if ty == CType::Float => CType::Double,
                None if ty.is_struct() => ty.clone(),
                None => ty.promoted(),
            };
            if (ty.is_struct() || to.is_struct()) && ty != to {
                return Err(err(arg.span, format!("passing {ty:?} for {to:?}")));
            }
            values.push(self.emit_convert(value, &ty, &to));
            types.push(to);
        }
        Ok((values, types))
    }

    fn compile_ternary(
        &mut self,
        cond: &SpannedExpr,
        then_expr: &SpannedExpr,
        else_expr: &SpannedExpr,
    ) -> Result<(Value, CType), TinyErr> {
        let then_block = self.builder.create_block();
        let else_block = self.builder.create_block();
        self.compile_cond_branch(cond, then_block, else_block)?;

        // Then arm
        self.builder.set_block(then_block);
        self.builder.seal_block(then_block);
        let (then_val, then_ty) = self.compile_expr(then_expr)?;
        let then_exit = self.builder.current_block();
        let then_terminated = self.is_terminated();

        // Else arm
        self.builder.set_block(else_block);
        self.builder.seal_block(else_block);
        let (else_val, else_ty) = self.compile_expr(else_expr)?;
        let else_exit = self.builder.current_block();
        let else_terminated = self.is_terminated();

        // C17 6.5.15p5: two arithmetic operands meet at their usual arithmetic
        // conversion, and a pointer operand, on either side, makes the result
        // that pointer type (the other being a null pointer constant or a
        // pointer too).
        let arithmetic = |ty: &CType| ty.is_integer() || ty.is_float();
        let result_ty = if arithmetic(&then_ty) && arithmetic(&else_ty) {
            CType::usual_arithmetic_conversion(&then_ty.promoted(), &else_ty.promoted())
        } else if else_ty.is_pointer() && !then_ty.is_pointer() {
            else_ty.clone()
        } else {
            then_ty.clone()
        };
        if (then_ty.is_struct() || else_ty.is_struct()) && then_ty != else_ty {
            let msg = format!("a choice between {then_ty:?} and {else_ty:?}");
            return Err(err(then_expr.span, msg));
        }
        let result_ir_ty = if result_ty.is_struct() {
            vec![Type::I64]
        } else if result_ty.is_wide() {
            vec![Type::I64; 2]
        } else {
            let msg = "ternary operand must be a scalar or a struct";
            let ty = result_ty.to_ir_type();
            vec![ty.ok_or_else(|| err(then_expr.span, msg))?]
        };

        let (merge_block, merge_params) = self.builder.create_block_with_params(&result_ir_ty);
        for (terminated, exit, val, ty) in [
            (then_terminated, then_exit, then_val, &then_ty),
            (else_terminated, else_exit, else_val, &else_ty),
        ] {
            if !terminated {
                self.builder.set_block(exit.unwrap());
                let converted = self.emit_convert(val, ty, &result_ty);
                if result_ty.is_wide() {
                    let halves = self.halves_of(converted);
                    self.builder.jump(merge_block, &halves);
                } else {
                    self.builder.jump(merge_block, &[converted]);
                }
            }
        }

        self.builder.seal_block(merge_block);
        self.builder.set_block(merge_block);
        let result = match merge_params[..] {
            [low, high] => self.wide([low, high]),
            _ => merge_params[0],
        };
        Ok((result, result_ty))
    }
}

/// Returns the condition a comparison operator tests on operands of type
/// `common`, or `None` for any other operator. An ordered float comparison sets
/// the flags an unsigned integer one does.
fn comparison(op: BinOp, common: &CType) -> Option<CondCode> {
    let unsigned = common.is_float() || common.is_unsigned();
    Some(match (op, unsigned) {
        (BinOp::Eq, _) => CondCode::Eq,
        (BinOp::Ne, _) => CondCode::Ne,
        (BinOp::Lt, true) => CondCode::Ult,
        (BinOp::Lt, false) => CondCode::Slt,
        (BinOp::Gt, true) => CondCode::Ugt,
        (BinOp::Gt, false) => CondCode::Sgt,
        (BinOp::Le, true) => CondCode::Ule,
        (BinOp::Le, false) => CondCode::Sle,
        (BinOp::Ge, true) => CondCode::Uge,
        (BinOp::Ge, false) => CondCode::Sge,
        _ => return None,
    })
}
