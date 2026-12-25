//! The type an expression has, found without compiling it.

use crate::ast::{BinOp, CType, Expr, SpannedExpr, UnaryOp};
use crate::codegen::builtins::builtin_type;
use crate::layout::{Field, StructRegistry};

pub(crate) struct Typing<'a> {
    pub(crate) structs: &'a StructRegistry,
    /// The type of the variable or the function of a name.
    pub(crate) names: &'a dyn Fn(&str) -> Option<CType>,
}

impl Typing<'_> {
    /// The type of the object or function `expr` designates, or of its value. Neither an array
    /// nor a function is turned into a pointer, which is how `sizeof` sees it (C17, section 6.3.2.1p3). Returns
    /// `None` for what does not type, and for what the compiler has built in.
    pub(crate) fn of(&self, expr: &SpannedExpr) -> Option<CType> {
        Some(match &expr.expr {
            Expr::IntLit(constant) => constant.ty.clone(),
            Expr::FloatLit(_, true) => CType::Float,
            Expr::FloatLit(_, false) => CType::Double,
            Expr::StringLit(bytes) => CType::Array(Box::new(CType::Char), bytes.len() + 1),
            Expr::Var(name) => (self.names)(name)?,
            Expr::Call { callee, .. }
                if let Expr::Var(name) = &callee.expr
                    && let Some(ty) = builtin_type(name) =>
            {
                ty
            }
            Expr::Call { callee, .. } => match self.target_of(callee)? {
                CType::Function(ty) => ty.ret,
                _ => return None,
            },
            Expr::Index { base, .. } => self.target_of(base)?,
            Expr::FieldAccess { expr, field } => {
                let field = self.field(expr, field)?;
                match field.bits {
                    Some(bits) => bits.value_type(&field.ty),
                    None => field.ty,
                }
            }
            Expr::UnaryOp { op, expr } => match op {
                UnaryOp::Deref => self.target_of(expr)?,
                UnaryOp::AddrOf => CType::Ptr(Box::new(self.of(expr)?)),
                UnaryOp::Not => CType::Int,
                UnaryOp::Plus | UnaryOp::Neg | UnaryOp::BitNot => self.value(expr)?.promoted(),
            },
            Expr::BinOp { op, lhs, rhs } => self.binary(*op, lhs, rhs)?,
            Expr::VaArg { ty, .. } | Expr::Cast { ty, .. } => ty.unqualified().clone(),
            Expr::Sizeof(_) => CType::ULong,
            Expr::CompoundLiteral { ty, .. } => ty.clone(),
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
            Expr::Block { ty, .. } => ty.clone()?,
        })
    }

    fn field(&self, of: &SpannedExpr, name: &str) -> Option<Field> {
        let CType::Struct(tag) = self.of(of)? else {
            return None;
        };
        self.structs.field(&tag, name)
    }

    pub(crate) fn is_bit_field(&self, expr: &SpannedExpr) -> bool {
        let Expr::FieldAccess { expr, field } = &expr.expr else {
            return false;
        };
        self.field(expr, field).is_some_and(|f| f.bits.is_some())
    }

    /// The type of the value of `expr`, which is never an array or a function and has no qualifier.
    pub(crate) fn value(&self, expr: &SpannedExpr) -> Option<CType> {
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
