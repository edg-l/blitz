//! Constant expressions (C17, section 6.6).

use crate::ast::{BinOp, CType, Expr, IntConst, SpannedExpr, UnaryOp};
use crate::layout::StructRegistry;

/// The value of a constant expression.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Constant {
    Int(IntConst),
    /// A `float` or a `double`, and which.
    Float(f64, CType),
}

impl Constant {
    fn ty(&self) -> &CType {
        match self {
            Constant::Int(value) => &value.ty,
            Constant::Float(_, ty) => ty,
        }
    }

    fn is_true(&self) -> bool {
        match self {
            Constant::Int(value) => value.bits != 0,
            Constant::Float(value, _) => *value != 0.0,
        }
    }

    /// The value converted to the arithmetic or pointer type `ty` (C17, section 6.3.1).
    pub(crate) fn convert(&self, ty: &CType) -> Constant {
        let ty = ty.unqualified();
        match self {
            Constant::Int(value) if ty.is_float() => {
                let wide = if value.ty.is_unsigned() {
                    value.bits as u128 as f64
                } else {
                    value.bits as f64
                };
                Constant::Float(wide, ty.clone()).rounded()
            }
            Constant::Int(value) => Constant::Int(wrap(value.bits, ty)),
            Constant::Float(value, _) if ty.is_float() => {
                Constant::Float(*value, ty.clone()).rounded()
            }
            Constant::Float(value, _) => {
                let bits = match ty {
                    CType::UInt128 => *value as u128 as i128,
                    CType::Int128 => *value as i128,
                    CType::ULong => (*value as u64).into(),
                    _ => (*value as i64).into(),
                };
                Constant::Int(wrap(bits, ty))
            }
        }
    }

    /// The value as its type holds it.
    fn rounded(self) -> Constant {
        match self {
            Constant::Float(value, CType::Float) => {
                Constant::Float(f64::from(value as f32), CType::Float)
            }
            other => other,
        }
    }

    /// The bytes an object of the value's type holds.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        match self {
            Constant::Int(value) => {
                value.bits.to_le_bytes()[..value.ty.bit_width() as usize / 8].to_vec()
            }
            Constant::Float(value, CType::Float) => (*value as f32).to_le_bytes().to_vec(),
            Constant::Float(value, _) => value.to_le_bytes().to_vec(),
        }
    }
}

/// `bits` in the integer or pointer type `ty`, extended as [`IntConst`] has it.
fn wrap(bits: i128, ty: &CType) -> IntConst {
    let unused = 128 - ty.bit_width();
    let bits = if ty.is_unsigned() {
        ((bits as u128) << unused >> unused) as i128
    } else {
        bits << unused >> unused
    };
    IntConst {
        bits,
        ty: ty.clone(),
    }
}

/// The value of `expr`, or `None` when it is not an arithmetic constant expression.
pub(crate) fn evaluate(expr: &SpannedExpr, structs: &StructRegistry) -> Option<Constant> {
    let value = |expr| evaluate(expr, structs);
    Some(match &expr.expr {
        Expr::IntLit(constant) => Constant::Int(constant.clone()),
        Expr::FloatLit(bits, is_float) => {
            let ty = if *is_float {
                CType::Float
            } else {
                CType::Double
            };
            Constant::Float(f64::from_bits(*bits), ty).rounded()
        }
        Expr::Sizeof(ty) => {
            structs.check_complete(ty, expr.span).ok()?;
            let size = i128::from(structs.size_of(ty));
            Constant::Int(wrap(size, &CType::ULong))
        }
        Expr::Cast { ty, expr } => {
            let value = value(expr)?;
            if matches!(ty.unqualified(), CType::Void | CType::Struct(_)) {
                return None;
            }
            value.convert(ty)
        }
        // As `offsetof` is often written, from a null pointer.
        Expr::UnaryOp {
            op: UnaryOp::AddrOf,
            expr,
        } => {
            let (address, ty) = place(expr, structs)?;
            Constant::Int(wrap(address.into(), &CType::Ptr(Box::new(ty))))
        }
        Expr::UnaryOp { op, expr } => unary(*op, &value(expr)?)?,
        Expr::BinOp { op, lhs, rhs } => match op {
            BinOp::And if !value(lhs)?.is_true() => Constant::Int(IntConst::int(0)),
            BinOp::Or if value(lhs)?.is_true() => Constant::Int(IntConst::int(1)),
            BinOp::And | BinOp::Or => Constant::Int(IntConst::int(value(rhs)?.is_true().into())),
            _ => binary(*op, &value(lhs)?, &value(rhs)?)?,
        },
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            let (then_value, else_value) = (value(then_expr)?, value(else_expr)?);
            let common = CType::usual_arithmetic_conversion(
                &then_value.ty().promoted(),
                &else_value.ty().promoted(),
            );
            let taken = if value(cond)?.is_true() {
                then_value
            } else {
                else_value
            };
            taken.convert(&common)
        }
        _ => return None,
    })
}

/// The address and the type of an object whose address is a constant number.
fn place(expr: &SpannedExpr, structs: &StructRegistry) -> Option<(i64, CType)> {
    match &expr.expr {
        Expr::UnaryOp {
            op: UnaryOp::Deref,
            expr,
        } => match evaluate(expr, structs)? {
            Constant::Int(IntConst {
                bits,
                ty: CType::Ptr(target),
            }) => Some((bits as i64, *target)),
            _ => None,
        },
        Expr::FieldAccess { expr, field } => {
            let (address, ty) = place(expr, structs)?;
            let CType::Struct(name) = ty.unqualified() else {
                return None;
            };
            let field = structs.field(name, field).filter(|f| f.bits.is_none())?;
            Some((address.wrapping_add(field.offset.into()), field.ty))
        }
        Expr::Index { base, index } => {
            let (address, CType::Array(element, _)) = place(base, structs)? else {
                return None;
            };
            let Constant::Int(index) = evaluate(index, structs)? else {
                return None;
            };
            let size = i64::from(structs.size_of(&element));
            let offset = (index.bits as i64).wrapping_mul(size);
            Some((address.wrapping_add(offset), *element))
        }
        _ => None,
    }
}

fn unary(op: UnaryOp, value: &Constant) -> Option<Constant> {
    let value = value.convert(&value.ty().promoted());
    Some(match (op, &value) {
        (UnaryOp::Not, _) => Constant::Int(IntConst::int((!value.is_true()).into())),
        (UnaryOp::Plus, _) => value,
        (UnaryOp::Neg, Constant::Float(v, ty)) => Constant::Float(-v, ty.clone()),
        (UnaryOp::Neg, Constant::Int(v)) => Constant::Int(wrap(v.bits.wrapping_neg(), &v.ty)),
        (UnaryOp::BitNot, Constant::Int(v)) => Constant::Int(wrap(!v.bits, &v.ty)),
        _ => return None,
    })
}

/// Any operator but `&&` and `||`.
fn binary(op: BinOp, lhs: &Constant, rhs: &Constant) -> Option<Constant> {
    let (left, right) = (lhs.ty().promoted(), rhs.ty().promoted());
    if left.is_pointer() || right.is_pointer() {
        return None;
    }
    if matches!(op, BinOp::Shl | BinOp::Shr) {
        let (Constant::Int(value), Constant::Int(count)) = (lhs.convert(&left), rhs) else {
            return None;
        };
        let count = u32::try_from(count.bits)
            .ok()
            .filter(|&count| count < left.bit_width())?;
        let bits = match op {
            BinOp::Shl => value.bits << count,
            _ if left.is_unsigned() => (value.bits as u128 >> count) as i128,
            _ => value.bits >> count,
        };
        return Some(Constant::Int(wrap(bits, &left)));
    }
    let common = CType::usual_arithmetic_conversion(&left, &right);
    match (lhs.convert(&common), rhs.convert(&common)) {
        (Constant::Int(l), Constant::Int(r)) => int_binary(op, l.bits, r.bits, &common),
        (Constant::Float(l, _), Constant::Float(r, _)) => float_binary(op, l, r, common),
        _ => unreachable!("both sides have the common type"),
    }
}

fn int_binary(op: BinOp, l: i128, r: i128, ty: &CType) -> Option<Constant> {
    let unsigned = ty.is_unsigned();
    let order = if unsigned {
        (l as u128).cmp(&(r as u128))
    } else {
        l.cmp(&r)
    };
    let bits = match op {
        BinOp::Add => l.wrapping_add(r),
        BinOp::Sub => l.wrapping_sub(r),
        BinOp::Mul => l.wrapping_mul(r),
        BinOp::Div if unsigned => (l as u128).checked_div(r as u128)? as i128,
        BinOp::Div => l.checked_div(r)?,
        BinOp::Mod if unsigned => (l as u128).checked_rem(r as u128)? as i128,
        BinOp::Mod => l.checked_rem(r)?,
        BinOp::BitAnd => l & r,
        BinOp::BitOr => l | r,
        BinOp::BitXor => l ^ r,
        _ => return comparison(op, order),
    };
    Some(Constant::Int(wrap(bits, ty)))
}

fn float_binary(op: BinOp, l: f64, r: f64, ty: CType) -> Option<Constant> {
    let value = match op {
        BinOp::Add => l + r,
        BinOp::Sub => l - r,
        BinOp::Mul => l * r,
        BinOp::Div => l / r,
        _ => return comparison(op, l.partial_cmp(&r)?),
    };
    Some(Constant::Float(value, ty).rounded())
}

fn comparison(op: BinOp, order: std::cmp::Ordering) -> Option<Constant> {
    let holds = match op {
        BinOp::Eq => order.is_eq(),
        BinOp::Ne => order.is_ne(),
        BinOp::Lt => order.is_lt(),
        BinOp::Gt => order.is_gt(),
        BinOp::Le => order.is_le(),
        BinOp::Ge => order.is_ge(),
        _ => return None,
    };
    Some(Constant::Int(IntConst::int(holds.into())))
}
