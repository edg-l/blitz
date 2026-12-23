use std::collections::HashSet;

use crate::ast::{Expr, SpannedExpr, Stmt, UnaryOp};

/// Recursively walk all expressions and statements to find variables that have
/// to live in memory: those whose address is taken via `&var_name`, and the
/// volatile ones, whose every access is a memory access.
pub(crate) fn find_addressed_vars(stmts: &[Stmt]) -> HashSet<String> {
    let mut set = HashSet::new();
    for stmt in stmts {
        walk_stmt(stmt, &mut set);
    }
    set
}

fn walk_expr(sexpr: &SpannedExpr, set: &mut HashSet<String>) {
    match &sexpr.expr {
        Expr::UnaryOp {
            op: UnaryOp::AddrOf,
            expr: inner,
        } => {
            match &inner.expr {
                Expr::Var(name) => {
                    set.insert(name.clone());
                }
                Expr::FieldAccess { expr, .. } => {
                    // &s.field: mark the root variable as addressed
                    let mut root = expr.as_ref();
                    while let Expr::FieldAccess { expr: inner, .. } = &root.expr {
                        root = inner.as_ref();
                    }
                    if let Expr::Var(name) = &root.expr {
                        set.insert(name.clone());
                    }
                }
                _ => {}
            }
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
        Expr::Call { args, .. } => {
            for arg in args {
                walk_expr(arg, set);
            }
        }
        Expr::Cast { expr: inner, .. } => {
            walk_expr(inner, set);
        }
        Expr::Sizeof(_) => {}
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
        Expr::Assign { target, value, .. } => {
            walk_expr(target, set);
            walk_expr(value, set);
        }
    }
}

fn walk_stmt(stmt: &Stmt, set: &mut HashSet<String>) {
    match stmt {
        Stmt::Return(Some(expr), _) => walk_expr(expr, set),
        Stmt::Return(None, _) => {}
        Stmt::ExprStmt(expr, _) => walk_expr(expr, set),
        Stmt::Block(stmts, _) => {
            for s in stmts {
                walk_stmt(s, set);
            }
        }
        Stmt::VarDecl { init, ty, name, .. } => {
            if ty.is_volatile() {
                set.insert(name.clone());
            }
            if let Some(init) = init {
                walk_expr(init, set);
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
        Stmt::Break(_) | Stmt::Continue(_) => {}
    }
}
