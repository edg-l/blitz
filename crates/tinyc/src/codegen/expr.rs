use blitzgen::ir::builder::Value;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::effectful::BlockId;
use blitzgen::ir::types::Type;

use crate::ast::{BinOp, CType, Expr, SpannedExpr, UnaryOp};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::structs::{emit_struct_copy, type_byte_size};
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
        let span = Span::default(); // used for structural errors in helpers
        if pointee.is_array() {
            Ok(type_byte_size(pointee, self.struct_registry) as i64)
        } else if let Some(name) = pointee.struct_name() {
            let layout = self
                .struct_registry
                .get(name)
                .ok_or_else(|| err(span, format!("unknown struct '{name}'")))?;
            Ok(layout.byte_size as i64)
        } else {
            Ok((pointee.bit_width() / 8) as i64)
        }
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
        match &sexpr.expr {
            Expr::BinOp {
                op: op @ (BinOp::And | BinOp::Or),
                lhs,
                rhs,
            } => {
                let rhs_block = self.builder.create_block();
                if matches!(op, BinOp::And) {
                    self.compile_cond_branch(lhs, rhs_block, else_block)?;
                } else {
                    self.compile_cond_branch(lhs, then_block, rhs_block)?;
                }
                self.builder.seal_block(rhs_block);
                self.builder.set_block(rhs_block);
                self.compile_cond_branch(rhs, then_block, else_block)
            }
            Expr::UnaryOp {
                op: UnaryOp::Not,
                expr: inner,
            } => self.compile_cond_branch(inner, else_block, then_block),
            _ => {
                let flags = self.compile_cond(sexpr)?;
                self.builder.branch(flags, then_block, else_block, &[], &[]);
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
        let span = sexpr.span;
        match &sexpr.expr {
            Expr::IntLit(constant) => {
                let ir_ty = constant
                    .ty
                    .to_ir_type()
                    .expect("an integer constant has a scalar type");
                // An `Iconst` holds its value sign-extended from its width, so a
                // `UInt` above `i32::MAX` rides as its negative twin:
                // `4294967295u` is the same bits as `-1`, and the condition codes
                // are what make the two behave apart.
                let bits = if constant.ty.bit_width() == 32 {
                    i64::from(constant.bits as i32)
                } else {
                    constant.bits
                };
                Ok((self.builder.iconst(bits, ir_ty), constant.ty.clone()))
            }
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
                // Build the null-terminated byte vector as dedup key
                let mut data: Vec<u8> = bytes.clone();
                data.push(0u8);

                // Check if we've already emitted this string
                let label = if let Some(existing) = self.strings.labels.get(&data) {
                    existing.clone()
                } else {
                    // New string, emit it
                    let label = format!(".L.str.{}", self.strings.next);
                    self.strings.next += 1;

                    self.strings
                        .rodata
                        .push(blitzgen::emit::object::GlobalInfo {
                            name: label.clone(),
                            size: data.len(),
                            align: 1,
                            init: Some(data.clone()),
                        });

                    self.strings.labels.insert(data, label.clone());
                    label
                };

                let addr = self.builder.global_addr(&label);
                Ok((addr, CType::Ptr(Box::new(CType::Char))))
            }
            Expr::Var(_)
            | Expr::Index { .. }
            | Expr::FieldAccess { .. }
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
                    UnaryOp::Neg => {
                        if ty.is_float() {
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
                            let zero = self.builder.iconst(0, ty.to_ir_type().unwrap());
                            Ok((self.emit_icmp_val(CondCode::Eq, val, zero), CType::Int))
                        }
                    }
                    UnaryOp::BitNot => {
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
            Expr::Call { name, args } => self.compile_call(name, args, span),
            Expr::Cast { ty, expr } => {
                let (val, from_ty) = self.compile_expr(expr)?;
                let converted = self.emit_convert(val, &from_ty, ty);
                Ok((converted, ty.clone()))
            }
            Expr::Sizeof(ty) => {
                if matches!(ty, CType::Void) {
                    return Err(err(span, "sizeof(void) is not allowed"));
                }
                let size = if ty.is_array() {
                    type_byte_size(ty, self.struct_registry) as i64
                } else if let CType::Struct(name) = ty {
                    let layout = self
                        .struct_registry
                        .get(name)
                        .ok_or_else(|| err(span, format!("sizeof unknown struct '{name}'")))?;
                    layout.byte_size as i64
                } else {
                    ty.bit_width() as i64 / 8
                };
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
            // Shift operators: promote independently, result type is promoted left type.
            BinOp::Shl => {
                let (l, lt) = self.emit_promote(l, &lt);
                let (r, rt) = self.emit_promote(r, &rt);
                let r = self.emit_convert(r, &rt, &lt);
                Ok((self.builder.shl(l, r), lt))
            }
            BinOp::Shr => {
                let (l, lt) = self.emit_promote(l, &lt);
                let (r, rt) = self.emit_promote(r, &rt);
                let r = self.emit_convert(r, &rt, &lt);
                if lt.is_signed() {
                    Ok((self.builder.sar(l, r), lt))
                } else {
                    Ok((self.builder.shr(l, r), lt))
                }
            }
            BinOp::Add => {
                if lt.is_pointer() && rt.is_integer() {
                    self.emit_ptr_arith(l, &lt, r, span, &rt, false)
                } else if lt.is_integer() && rt.is_pointer() {
                    self.emit_ptr_arith(r, &rt, l, span, &lt, false)
                } else {
                    let (l, r, common) = self.emit_usual_conversion(l, &lt, r, &rt);
                    if common.is_float() {
                        Ok((self.builder.fadd(l, r), common))
                    } else {
                        Ok((self.builder.add(l, r), common))
                    }
                }
            }
            BinOp::Sub => {
                if lt.is_pointer() && rt.is_integer() {
                    self.emit_ptr_arith(l, &lt, r, span, &rt, true)
                } else if lt.is_pointer() && rt.is_pointer() {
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
                } else {
                    let (l, r, common) = self.emit_usual_conversion(l, &lt, r, &rt);
                    if common.is_float() {
                        Ok((self.builder.fsub(l, r), common))
                    } else {
                        Ok((self.builder.sub(l, r), common))
                    }
                }
            }
            _ => {
                let (l, r, common) = self.emit_usual_conversion(l, &lt, r, &rt);
                match op {
                    BinOp::Mul => {
                        if common.is_float() {
                            Ok((self.builder.fmul(l, r), common))
                        } else {
                            Ok((self.builder.mul(l, r), common))
                        }
                    }
                    BinOp::Div => {
                        if common.is_float() {
                            Ok((self.builder.fdiv(l, r), common))
                        } else if common.is_unsigned() {
                            Ok((self.builder.udiv(l, r), common))
                        } else {
                            Ok((self.builder.sdiv(l, r), common))
                        }
                    }
                    BinOp::Mod => {
                        if common.is_float() {
                            return Err(err(
                                span,
                                "modulo operator '%' not supported on float types (use fmod from libm)",
                            ));
                        }
                        if common.is_unsigned() {
                            Ok((self.builder.urem(l, r), common))
                        } else {
                            Ok((self.builder.srem(l, r), common))
                        }
                    }
                    BinOp::Eq => {
                        if common.is_float() {
                            Ok((self.emit_fcmp_val(CondCode::Eq, l, r), CType::Int))
                        } else {
                            Ok((self.emit_icmp_val(CondCode::Eq, l, r), CType::Int))
                        }
                    }
                    BinOp::Ne => {
                        if common.is_float() {
                            Ok((self.emit_fcmp_val(CondCode::Ne, l, r), CType::Int))
                        } else {
                            Ok((self.emit_icmp_val(CondCode::Ne, l, r), CType::Int))
                        }
                    }
                    BinOp::Lt => {
                        if common.is_float() {
                            Ok((self.emit_fcmp_val(CondCode::Ult, l, r), CType::Int))
                        } else {
                            let cc = if common.is_unsigned() {
                                CondCode::Ult
                            } else {
                                CondCode::Slt
                            };
                            Ok((self.emit_icmp_val(cc, l, r), CType::Int))
                        }
                    }
                    BinOp::Gt => {
                        if common.is_float() {
                            Ok((self.emit_fcmp_val(CondCode::Ugt, l, r), CType::Int))
                        } else {
                            let cc = if common.is_unsigned() {
                                CondCode::Ugt
                            } else {
                                CondCode::Sgt
                            };
                            Ok((self.emit_icmp_val(cc, l, r), CType::Int))
                        }
                    }
                    BinOp::Le => {
                        if common.is_float() {
                            Ok((self.emit_fcmp_val(CondCode::Ule, l, r), CType::Int))
                        } else {
                            let cc = if common.is_unsigned() {
                                CondCode::Ule
                            } else {
                                CondCode::Sle
                            };
                            Ok((self.emit_icmp_val(cc, l, r), CType::Int))
                        }
                    }
                    BinOp::Ge => {
                        if common.is_float() {
                            Ok((self.emit_fcmp_val(CondCode::Uge, l, r), CType::Int))
                        } else {
                            let cc = if common.is_unsigned() {
                                CondCode::Uge
                            } else {
                                CondCode::Sge
                            };
                            Ok((self.emit_icmp_val(cc, l, r), CType::Int))
                        }
                    }
                    BinOp::BitAnd => Ok((self.builder.and(l, r), common)),
                    BinOp::BitOr => Ok((self.builder.or(l, r), common)),
                    BinOp::BitXor => Ok((self.builder.xor(l, r), common)),
                    BinOp::Add | BinOp::Sub | BinOp::Shl | BinOp::Shr => {
                        unreachable!("matched above")
                    }
                    BinOp::And | BinOp::Or => {
                        unreachable!("the short-circuit operators are compiled by compile_binop")
                    }
                }
            }
        }
    }

    fn compile_call(
        &mut self,
        name: &str,
        args: &[SpannedExpr],
        call_span: Span,
    ) -> Result<(Value, CType), TinyErr> {
        let (ret_type, param_types, variadic) = self
            .fn_signatures
            .get(name)
            .map(|sig| (sig.ret.clone(), sig.params.clone(), sig.variadic))
            .ok_or_else(|| err(call_span, format!("undefined function '{name}'")))?;

        if variadic {
            if args.len() < param_types.len() {
                return Err(err(
                    call_span,
                    format!(
                        "function '{}' expects at least {} argument(s), got {}",
                        name,
                        param_types.len(),
                        args.len()
                    ),
                ));
            }
        } else if args.len() != param_types.len() {
            return Err(err(
                call_span,
                format!(
                    "function '{}' expects {} argument(s), got {}",
                    name,
                    param_types.len(),
                    args.len()
                ),
            ));
        }

        let mut arg_vals: Vec<Value> = Vec::new();
        for (i, arg_expr) in args.iter().enumerate() {
            // Past the declared parameters there is no type to convert to, so
            // C17 6.5.2.2p7's default argument promotions apply instead: the
            // integer promotions, and `float` to `double`. An array has already
            // decayed at parse time.
            let Some(param_ty) = param_types.get(i) else {
                let (arg_val, arg_ty) = self.compile_expr(arg_expr)?;
                if arg_ty.is_struct() {
                    return Err(err(
                        call_span,
                        format!(
                            "passing a struct through '{name}''s variadic tail is not supported"
                        ),
                    ));
                }
                let (arg_val, arg_ty) = self.emit_promote(arg_val, &arg_ty);
                let promoted = if arg_ty == CType::Float {
                    self.emit_convert(arg_val, &arg_ty, &CType::Double)
                } else {
                    arg_val
                };
                arg_vals.push(promoted);
                continue;
            };
            if let Some(sn) = param_ty.struct_name() {
                let struct_name = sn.to_owned();
                let layout = self
                    .struct_registry
                    .get(&struct_name)
                    .ok_or_else(|| err(call_span, format!("unknown struct '{struct_name}'")))?;
                let byte_size = layout.byte_size;
                let alignment = layout.alignment;
                let tmp_slot = self.builder.create_stack_slot(byte_size, alignment);
                let tmp_addr = self.builder.stack_addr(tmp_slot);
                let (src_addr, _) = self.compile_expr(arg_expr)?;
                emit_struct_copy(self, tmp_addr, src_addr, &struct_name, call_span)?;
                arg_vals.push(tmp_addr);
            } else {
                let (arg_val, arg_ty) = self.compile_expr(arg_expr)?;
                let converted = self.emit_convert(arg_val, &arg_ty, param_ty);
                arg_vals.push(converted);
            }
        }

        let ret_ir_tys: Vec<Type> = ret_type.to_ir_type().map(|t| vec![t]).unwrap_or_default();
        let results = if variadic {
            self.builder.call_variadic(name, &arg_vals, &ret_ir_tys)
        } else {
            self.builder.call(name, &arg_vals, &ret_ir_tys)
        };

        if ret_type == CType::Void {
            let dummy = self.builder.iconst(0, Type::I32);
            Ok((dummy, CType::Int))
        } else {
            Ok((results[0], ret_type))
        }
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
        let result_ir_ty = result_ty
            .to_ir_type()
            .ok_or_else(|| err(then_expr.span, "ternary operand must be a scalar type"))?;

        let (merge_block, merge_params) = self.builder.create_block_with_params(&[result_ir_ty]);
        let result = merge_params[0];
        for (terminated, exit, val, ty) in [
            (then_terminated, then_exit, then_val, &then_ty),
            (else_terminated, else_exit, else_val, &else_ty),
        ] {
            if !terminated {
                self.builder.set_block(exit.unwrap());
                let converted = self.emit_convert(val, ty, &result_ty);
                self.builder.jump(merge_block, &[converted]);
            }
        }

        self.builder.seal_block(merge_block);
        self.builder.set_block(merge_block);
        Ok((result, result_ty))
    }
}
