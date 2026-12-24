//! The type an expression has, found without compiling it.

use crate::ast::{BinOp, CType, Expr, SpannedExpr, UnaryOp};
use crate::layout::StructRegistry;

/// What an identifier in an expression names.
pub(crate) enum Named {
    Variable(CType),
    /// A function, which returns this.
    Function(CType),
}

pub(crate) struct Typing<'a> {
    pub(crate) structs: &'a StructRegistry,
    pub(crate) names: &'a dyn Fn(&str) -> Option<Named>,
}

impl Typing<'_> {
    /// The type of the object `expr` designates, or of its value. An array is not turned
    /// into a pointer, which is how `sizeof` sees it (C17, section 6.3.2.1p3). Returns
    /// `None` for what does not type, and for what the compiler has built in.
    pub(crate) fn of(&self, expr: &SpannedExpr) -> Option<CType> {
        Some(match &expr.expr {
            Expr::IntLit(constant) => constant.ty.clone(),
            Expr::FloatLit(_, true) => CType::Float,
            Expr::FloatLit(_, false) => CType::Double,
            Expr::StringLit(bytes) => CType::Array(Box::new(CType::Char), bytes.len() + 1),
            Expr::Var(name) => match (self.names)(name)? {
                Named::Variable(ty) => ty,
                Named::Function(_) => CType::Ptr(Box::new(CType::Void)),
            },
            Expr::Call { name, .. } => match (self.names)(name)? {
                Named::Function(ret) => ret,
                Named::Variable(_) => return None,
            },
            Expr::Index { base, .. } => self.target_of(base)?,
            Expr::FieldAccess { expr, field } => {
                let CType::Struct(name) = self.of(expr)? else {
                    return None;
                };
                self.structs.field(&name, field)?.1
            }
            Expr::UnaryOp { op, expr } => match op {
                UnaryOp::Deref => self.target_of(expr)?,
                UnaryOp::AddrOf => CType::Ptr(Box::new(self.of(expr)?)),
                UnaryOp::Not => CType::Int,
                UnaryOp::Neg | UnaryOp::BitNot => self.value(expr)?.promoted(),
            },
            Expr::BinOp { op, lhs, rhs } => self.binary(*op, lhs, rhs)?,
            Expr::Cast { ty, .. } => ty.unqualified().clone(),
            Expr::Sizeof(_) => CType::ULong,
            Expr::Ternary {
                then_expr,
                else_expr,
                ..
            } => match (self.value(then_expr)?, self.value(else_expr)?) {
                (then_ty, else_ty) if is_arithmetic(&then_ty) && is_arithmetic(&else_ty) => {
                    CType::usual_arithmetic_conversion(&then_ty.promoted(), &else_ty.promoted())
                }
                (then_ty, else_ty) if else_ty.is_pointer() && !then_ty.is_pointer() => else_ty,
                (then_ty, _) => then_ty,
            },
            Expr::PreIncrement(of)
            | Expr::PreDecrement(of)
            | Expr::PostIncrement(of)
            | Expr::PostDecrement(of) => self.value(of)?,
            Expr::Assign { target, .. } => self.value(target)?,
            Expr::Comma(_, right) => self.value(right)?,
        })
    }

    /// The type of the value of `expr`, which is never an array and has no qualifier.
    fn value(&self, expr: &SpannedExpr) -> Option<CType> {
        Some(self.of(expr)?.decay().unqualified().clone())
    }

    /// The type the pointer `expr` points to.
    fn target_of(&self, expr: &SpannedExpr) -> Option<CType> {
        match self.value(expr)? {
            CType::Ptr(target) => Some(*target),
            _ => None,
        }
    }

    fn binary(&self, op: BinOp, lhs: &SpannedExpr, rhs: &SpannedExpr) -> Option<CType> {
        let is_truth = matches!(
            op,
            BinOp::And
                | BinOp::Or
                | BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Gt
                | BinOp::Le
                | BinOp::Ge
        );
        if is_truth {
            return Some(CType::Int);
        }
        let (left, right) = (self.value(lhs)?.promoted(), self.value(rhs)?.promoted());
        Some(match (left.is_pointer(), right.is_pointer()) {
            (true, true) => CType::Long,
            (true, false) => left,
            (false, true) => right,
            (false, false) if matches!(op, BinOp::Shl | BinOp::Shr) => left,
            (false, false) if is_arithmetic(&left) && is_arithmetic(&right) => {
                CType::usual_arithmetic_conversion(&left, &right)
            }
            (false, false) => return None,
        })
    }
}

fn is_arithmetic(ty: &CType) -> bool {
    ty.is_integer() || ty.is_float()
}
