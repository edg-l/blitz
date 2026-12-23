use std::collections::HashMap;

use blitzgen::ir::builder::{FunctionBuilder, Variable};
use blitzgen::ir::function::{Function, StackSlot};
use blitzgen::ir::types::Type;

use crate::addr_analysis::find_addressed_vars;
use crate::ast::{CType, FnDef, SpannedExpr, Stmt};
use crate::error::TinyErr;

use super::describe::SourceTypes;
use super::structs::{StructRegistry, emit_struct_copy, type_alignment, type_byte_size};
use super::{FnCtx, Global, LoopContext, err};

pub(super) fn compile_fn(
    fn_def: &FnDef,
    fn_sigs: &HashMap<String, super::FnSig>,
    struct_registry: &StructRegistry,
    global_types: &HashMap<String, Global>,
    strings: &mut super::StringPool,
    source_types: Option<&mut SourceTypes>,
) -> Result<Function, TinyErr> {
    let param_ir_types: Vec<Type> = fn_def
        .params
        .iter()
        .map(|(ty, _)| {
            if ty.is_struct() {
                Type::I64
            } else {
                ty.to_ir_type().unwrap()
            }
        })
        .collect();
    let ret_ir_types: Vec<Type> = fn_def
        .return_type
        .to_ir_type()
        .map(|t| vec![t])
        .unwrap_or_default();

    let mut builder = FunctionBuilder::new(&fn_def.name, &param_ir_types, &ret_ir_types);
    // Debuggers show a function as starting where its body opens.
    builder.set_line(fn_def.body_span.line);

    let addressed_vars = find_addressed_vars(&fn_def.body);
    let param_vals = builder.params().to_vec();
    let mut ctx = FnCtx::new(
        &mut builder,
        fn_def.return_type.clone(),
        fn_sigs,
        addressed_vars,
        struct_registry,
        global_types,
        strings,
    );
    ctx.source_types = source_types;
    if let Some(types) = &mut ctx.source_types
        && fn_def.return_type != CType::Void
    {
        let ty = types.id(&fn_def.return_type, struct_registry);
        ctx.builder.describe_return(ty);
    }

    for ((ty, name), val) in fn_def.params.iter().zip(param_vals.iter()) {
        if let Some(sn) = ty.struct_name() {
            let struct_name = sn.to_owned();
            let layout = struct_registry
                .get(&struct_name)
                .ok_or_else(|| err(fn_def.span, format!("unknown struct '{struct_name}'")))?;
            let slot = ctx
                .builder
                .create_stack_slot(layout.byte_size, layout.alignment);
            let dst_addr = ctx.builder.stack_addr(slot);
            let src_addr = *val;
            emit_struct_copy(&mut ctx, dst_addr, src_addr, &struct_name, fn_def.span)?;
            ctx.bind_slot(name, ty, slot, true);
        } else if ctx.lives_in_memory(name) {
            let size = ty.bit_width() / 8;
            let slot = ctx.builder.create_stack_slot(size, 8);
            let addr = ctx.builder.stack_addr(slot);
            ctx.builder.store(addr, *val);
            ctx.bind_slot(name, ty, slot, true);
        } else {
            let var = ctx.builder.declare_var(ty.to_ir_type().unwrap());
            ctx.builder.def_var(var, *val);
            ctx.locals.insert(name.clone(), var);
            ctx.local_types.insert(name.clone(), ty.clone());
        }
    }

    compile_stmts(&mut ctx, &fn_def.body)?;

    if !ctx.is_terminated() {
        if fn_def.return_type == CType::Void {
            ctx.builder.ret(None);
        } else {
            let ir_ty = fn_def.return_type.to_ir_type().unwrap();
            let zero = ctx.builder.iconst(0, ir_ty);
            ctx.builder.ret(Some(zero));
        }
    }

    let mut func = builder
        .finalize()
        .map_err(|e| err(fn_def.span, e.to_string()))?;
    func.noinline = fn_def.noinline;
    func.conv = fn_def.conv;
    func.placement = fn_def.placement.clone();
    Ok(func)
}

pub(super) fn compile_stmts(ctx: &mut FnCtx, stmts: &[Stmt]) -> Result<(), TinyErr> {
    for stmt in stmts {
        if ctx.is_terminated() {
            break;
        }
        compile_stmt(ctx, stmt)?;
    }
    Ok(())
}

/// What a block's own declarations displaced, so leaving the block can put it
/// back.
type Shadowed = Vec<(
    String,
    Option<Variable>,
    Option<CType>,
    Option<(StackSlot, CType)>,
)>;

/// Compile a nested block, restoring the bindings its declarations shadowed.
///
/// The name maps are flat and keyed by name, so without this a declaration
/// inside a body would displace an outer one of the same name for the rest of
/// the function rather than for the block. C scopes it to the block, and the
/// difference is not subtle: `for (int r = ...) { int r = 100; }` re-entered
/// the loop counter's binding every iteration and the loop never terminated.
///
/// Only the block's own declarations need saving. A nested block restores its
/// own on the way out, so nothing below this one can leak past it.
pub(super) fn compile_block(ctx: &mut FnCtx, stmts: &[Stmt]) -> Result<(), TinyErr> {
    let mut shadowed: Shadowed = Vec::new();
    for stmt in stmts {
        if let Stmt::VarDecl { name, .. } = stmt {
            shadowed.push((
                name.clone(),
                ctx.locals.get(name).copied(),
                ctx.local_types.get(name).cloned(),
                ctx.stack_slots.get(name).cloned(),
            ));
        }
    }

    let is_described = ctx.source_types.is_some() && !shadowed.is_empty();
    if is_described {
        ctx.builder.open_scope();
    }
    let result = compile_stmts(ctx, stmts);
    if is_described {
        ctx.builder.close_scope();
    }

    // Restored even when the body failed, so an error leaves the maps as it
    // found them rather than as the failing statement left them.
    for (name, var, ty, slot) in shadowed.into_iter().rev() {
        match var {
            Some(v) => ctx.locals.insert(name.clone(), v),
            None => ctx.locals.remove(&name),
        };
        match ty {
            Some(t) => ctx.local_types.insert(name.clone(), t),
            None => ctx.local_types.remove(&name),
        };
        match slot {
            Some(s) => ctx.stack_slots.insert(name.clone(), s),
            None => ctx.stack_slots.remove(&name),
        };
    }
    result
}

fn compile_stmt(ctx: &mut FnCtx, stmt: &Stmt) -> Result<(), TinyErr> {
    let outer = ctx.builder.set_line(stmt.span().line);
    let done = compile_stmt_on_its_line(ctx, stmt);
    ctx.builder.set_line(outer);
    done
}

fn compile_stmt_on_its_line(ctx: &mut FnCtx, stmt: &Stmt) -> Result<(), TinyErr> {
    match stmt {
        Stmt::Return(opt_expr, _span) => match opt_expr {
            Some(expr) => {
                let (val, ty) = ctx.compile_expr(expr)?;
                let ret_ty = ctx.fn_return_type.clone();
                let converted = ctx.emit_convert(val, &ty, &ret_ty);
                ctx.builder.ret(Some(converted));
            }
            None => {
                ctx.builder.ret(None);
            }
        },
        Stmt::ExprStmt(expr, _span) => {
            ctx.compile_expr(expr)?;
        }
        Stmt::Asm(stmt, span) => ctx.compile_asm(stmt, *span)?,
        Stmt::Block(stmts, _span) => {
            compile_block(ctx, stmts)?;
        }
        Stmt::VarDecl {
            ty,
            name,
            init,
            span,
            ..
        } => {
            if ty.is_array() {
                let size = type_byte_size(ty, ctx.struct_registry);
                let alignment = type_alignment(ty, ctx.struct_registry);
                let slot = ctx.builder.create_stack_slot(size, alignment);
                ctx.bind_slot(name, ty, slot, false);
            } else if let Some(sn) = ty.struct_name() {
                let struct_name = sn.to_owned();
                let layout = ctx
                    .struct_registry
                    .get(&struct_name)
                    .ok_or_else(|| err(*span, format!("unknown struct '{struct_name}'")))?;
                let byte_size = layout.byte_size;
                let alignment = layout.alignment;
                let slot = ctx.builder.create_stack_slot(byte_size, alignment);
                ctx.bind_slot(name, ty, slot, false);
                if let Some(init) = init {
                    let (src_addr, _) = ctx.compile_expr(init)?;
                    let dst_addr = ctx.builder.stack_addr(slot);
                    emit_struct_copy(ctx, dst_addr, src_addr, &struct_name, *span)?;
                }
            } else if let Some(init) = init {
                let (val, init_ty) = ctx.compile_expr(init)?;
                let converted = ctx.emit_convert(val, &init_ty, ty.unqualified());
                if ctx.lives_in_memory(name) {
                    let size = ty.bit_width() / 8;
                    let slot = ctx.builder.create_stack_slot(size, 8);
                    let addr = ctx.builder.stack_addr(slot);
                    ctx.store_object(addr, ty, converted);
                    ctx.bind_slot(name, ty, slot, false);
                } else {
                    let ir_ty = ty.to_ir_type().unwrap();
                    let var = ctx.builder.declare_var(ir_ty);
                    ctx.builder.def_var(var, converted);
                    ctx.locals.insert(name.clone(), var);
                    ctx.local_types.insert(name.clone(), ty.clone());
                }
            } else {
                if ctx.lives_in_memory(name) {
                    let size = ty.bit_width() / 8;
                    let slot = ctx.builder.create_stack_slot(size, 8);
                    ctx.bind_slot(name, ty, slot, false);
                } else {
                    let ir_ty = ty.to_ir_type().unwrap();
                    let var = ctx.builder.declare_var(ir_ty.clone());
                    let zero = ctx.builder.iconst(0, ir_ty);
                    ctx.builder.def_var(var, zero);
                    ctx.locals.insert(name.clone(), var);
                    ctx.local_types.insert(name.clone(), ty.clone());
                }
            }
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            compile_if(ctx, cond, then_body, else_body.as_deref())?;
        }
        Stmt::While { cond, body, .. } => {
            compile_while(ctx, cond, body)?;
        }
        Stmt::For {
            cond, update, body, ..
        } => {
            compile_for(ctx, cond, update.as_ref(), body)?;
        }
        Stmt::DoWhile { body, cond, .. } => {
            compile_do_while(ctx, body, cond)?;
        }
        Stmt::Break(span) => {
            let lc = ctx
                .loop_stack
                .last()
                .ok_or_else(|| err(*span, "'break' outside of loop"))?;
            let exit = lc.exit_block;
            ctx.builder.jump(exit, &[]);
        }
        Stmt::Continue(span) => {
            let lc = ctx
                .loop_stack
                .last()
                .ok_or_else(|| err(*span, "'continue' outside of loop"))?;
            let header = lc.header_block;
            ctx.builder.jump(header, &[]);
        }
    }
    Ok(())
}

fn compile_if(
    ctx: &mut FnCtx,
    cond: &SpannedExpr,
    then_body: &[Stmt],
    else_body: Option<&[Stmt]>,
) -> Result<(), TinyErr> {
    let then_block = ctx.builder.create_block();
    let else_block = ctx.builder.create_block();
    ctx.compile_cond_branch(cond, then_block, else_block)?;

    ctx.builder.set_block(then_block);
    ctx.builder.seal_block(then_block);
    compile_block(ctx, then_body)?;
    let then_terminated = ctx.is_terminated();
    let then_exit = ctx.builder.current_block();

    ctx.builder.set_block(else_block);
    ctx.builder.seal_block(else_block);
    if let Some(else_stmts) = else_body {
        compile_block(ctx, else_stmts)?;
    }
    let else_terminated = ctx.is_terminated();
    let else_exit = ctx.builder.current_block();

    if then_terminated && else_terminated {
        return Ok(());
    }

    let merge_block = ctx.builder.create_block();
    if !then_terminated {
        ctx.builder.set_block(then_exit.unwrap());
        ctx.builder.jump(merge_block, &[]);
    }
    if !else_terminated {
        ctx.builder.set_block(else_exit.unwrap());
        ctx.builder.jump(merge_block, &[]);
    }
    ctx.builder.seal_block(merge_block);
    ctx.builder.set_block(merge_block);
    Ok(())
}

fn compile_while(ctx: &mut FnCtx, cond: &SpannedExpr, body: &[Stmt]) -> Result<(), TinyErr> {
    let header_block = ctx.builder.create_block();
    let body_block = ctx.builder.create_block();
    let exit_block = ctx.builder.create_block();

    ctx.builder.jump(header_block, &[]);
    ctx.builder.set_block(header_block);
    ctx.compile_cond_branch(cond, body_block, exit_block)?;

    ctx.builder.set_block(body_block);
    ctx.builder.seal_block(body_block);
    ctx.loop_stack.push(LoopContext {
        header_block,
        exit_block,
    });
    let body_result = compile_block(ctx, body);
    ctx.loop_stack.pop();
    body_result?;
    if !ctx.is_terminated() {
        ctx.builder.jump(header_block, &[]);
    }

    ctx.builder.seal_block(header_block);
    ctx.builder.seal_block(exit_block);
    ctx.builder.set_block(exit_block);
    Ok(())
}

fn compile_for(
    ctx: &mut FnCtx,
    cond: &SpannedExpr,
    update: Option<&SpannedExpr>,
    body: &[Stmt],
) -> Result<(), TinyErr> {
    let header_block = ctx.builder.create_block();
    let body_block = ctx.builder.create_block();
    let latch_block = ctx.builder.create_block();
    let exit_block = ctx.builder.create_block();

    ctx.builder.jump(header_block, &[]);
    ctx.builder.set_block(header_block);
    ctx.compile_cond_branch(cond, body_block, exit_block)?;

    ctx.builder.set_block(body_block);
    ctx.builder.seal_block(body_block);
    ctx.loop_stack.push(LoopContext {
        header_block: latch_block,
        exit_block,
    });
    let body_result = compile_block(ctx, body);
    ctx.loop_stack.pop();
    body_result?;
    if !ctx.is_terminated() {
        ctx.builder.jump(latch_block, &[]);
    }

    ctx.builder.seal_block(latch_block);
    ctx.builder.set_block(latch_block);
    if let Some(upd) = update {
        ctx.compile_expr(upd)?;
    }
    ctx.builder.jump(header_block, &[]);

    ctx.builder.seal_block(header_block);
    ctx.builder.seal_block(exit_block);
    ctx.builder.set_block(exit_block);
    Ok(())
}

fn compile_do_while(ctx: &mut FnCtx, body: &[Stmt], cond: &SpannedExpr) -> Result<(), TinyErr> {
    // Desugar do { body } while (cond) as:
    //   while (1) { body; if (!cond) break; }
    // This reuses the standard while-loop structure which handles SSA correctly.
    let header_block = ctx.builder.create_block();
    let body_block = ctx.builder.create_block();
    let exit_block = ctx.builder.create_block();

    // Header: unconditional jump to body (infinite loop condition).
    ctx.builder.jump(header_block, &[]);
    ctx.builder.set_block(header_block);
    ctx.builder.jump(body_block, &[]);

    // Body: execute statements, then check condition at the end.
    ctx.builder.set_block(body_block);
    ctx.builder.seal_block(body_block);
    ctx.loop_stack.push(LoopContext {
        header_block,
        exit_block,
    });
    let body_result = compile_block(ctx, body);
    ctx.loop_stack.pop();
    body_result?;
    if !ctx.is_terminated() {
        // Evaluate condition: if true, loop back; if false, exit.
        ctx.compile_cond_branch(cond, header_block, exit_block)?;
    }

    ctx.builder.seal_block(header_block);
    ctx.builder.seal_block(exit_block);
    ctx.builder.set_block(exit_block);
    Ok(())
}
