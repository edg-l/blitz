use std::collections::HashSet;

use crate::ast::{Expr, SpannedExpr, Stmt, UnaryOp};

/// Recursively walk all expressions and statements to find variables that have
/// to live in memory: those whose address is taken via `&var_name`, those an
/// `asm` statement uses in memory, and the volatile ones, whose every access is
/// a memory access.
pub(crate) fn find_addressed_vars(stmts: &[Stmt]) -> HashSet<String> {
    let mut set = HashSet::new();
    for stmt in stmts {
        walk_stmt(stmt, &mut set);
    }
    set
}

/// Adds the variable that `object` is, or is a field of.
fn add_root(object: &SpannedExpr, set: &mut HashSet<String>) {
    let mut root = object;
    while let Expr::FieldAccess { expr, .. } = &root.expr {
        root = expr;
    }
    if let Expr::Var(name) = &root.expr {
        set.insert(name.clone());
    }
}

fn walk_expr(sexpr: &SpannedExpr, set: &mut HashSet<String>) {
    match &sexpr.expr {
        Expr::UnaryOp {
            op: UnaryOp::AddrOf,
            expr: inner,
        } => {
            add_root(inner, set);
            walk_expr(inner, set);
        }
        Expr::IntLit(..) => {}
        Expr::FloatLit(_, _) => {}
        Expr::StringLit(_) => {}
        Expr::Var(_) => {}
        Expr::BinOp { lhs, rhs, .. } => {
            walk_expr(lhs, set);
            walk_expr(rhs, set);
        }
        Expr::UnaryOp { expr: inner, .. } => {
            walk_expr(inner, set);
        }
        Expr::Call { callee, args } => {
            walk_expr(callee, set);
            for arg in args {
                walk_expr(arg, set);
            }
        }
        Expr::VaArg { list, .. } => walk_expr(list, set),
        Expr::Cast { expr: inner, .. } => {
            walk_expr(inner, set);
        }
        Expr::Sizeof(_) => {}
        Expr::CompoundLiteral { init, .. } => {
            for item in init {
                walk_expr(&item.value, set);
            }
        }
        Expr::Index { base, index } => {
            walk_expr(base, set);
            walk_expr(index, set);
        }
        Expr::FieldAccess { expr: inner, .. } => {
            walk_expr(inner, set);
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            walk_expr(cond, set);
            walk_expr(then_expr, set);
            walk_expr(else_expr, set);
        }
        Expr::PreIncrement(inner)
        | Expr::PreDecrement(inner)
        | Expr::PostIncrement(inner)
        | Expr::PostDecrement(inner) => {
            // ++x / --x / x++ / x-- may need address if x is addressed
            walk_expr(inner, set);
        }
        Expr::Comma(left, right) => {
            walk_expr(left, set);
            walk_expr(right, set);
        }
        Expr::Block { body, .. } => {
            for stmt in body {
                walk_stmt(stmt, set);
            }
        }
        Expr::Assign { target, value, .. } => {
            walk_expr(target, set);
            walk_expr(value, set);
        }
    }
}

fn walk_stmt(stmt: &Stmt, set: &mut HashSet<String>) {
    match stmt {
        Stmt::Return(Some(expr), _) | Stmt::TailCall(expr, _) => walk_expr(expr, set),
        Stmt::Return(None, _) => {}
        Stmt::ExprStmt(expr, _)
        | Stmt::GotoAddress(expr, _)
        | Stmt::Allocate { size: expr, .. } => walk_expr(expr, set),
        Stmt::Asm(stmt, _) => {
            for operand in stmt.operands() {
                if operand.constraint.is_memory() {
                    add_root(&operand.value, set);
                }
                walk_expr(&operand.value, set);
            }
        }
        Stmt::Block(stmts, _) => {
            for s in stmts {
                walk_stmt(s, set);
            }
        }
        Stmt::VarDecl { init, ty, name, .. } => {
            if ty.is_volatile() {
                set.insert(name.clone());
            }
            for item in init.iter().flatten() {
                walk_expr(&item.value, set);
            }
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            walk_expr(cond, set);
            for s in then_body {
                walk_stmt(s, set);
            }
            if let Some(else_stmts) = else_body {
                for s in else_stmts {
                    walk_stmt(s, set);
                }
            }
        }
        Stmt::While { cond, body, .. } => {
            walk_expr(cond, set);
            for s in body {
                walk_stmt(s, set);
            }
        }
        Stmt::For {
            cond, update, body, ..
        } => {
            walk_expr(cond, set);
            if let Some(update) = update {
                walk_expr(update, set);
            }
            for s in body {
                walk_stmt(s, set);
            }
        }
        Stmt::DoWhile { body, cond, .. } => {
            for s in body {
                walk_stmt(s, set);
            }
            walk_expr(cond, set);
        }
        Stmt::Switch { value, body, .. } => {
            walk_expr(value, set);
            for s in body {
                walk_stmt(s, set);
            }
        }
        Stmt::Static(..)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Case(..)
        | Stmt::Default(_)
        | Stmt::Label(..)
        | Stmt::Goto(..) => {}
    }
}
