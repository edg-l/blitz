use blitzgen::ir::builder::{FunctionBuilder, Value, Variable};
use blitzgen::ir::function::Function;
use blitzgen::ir::types::Type;

use crate::addr_analysis::find_addressed_vars;
use crate::ast::{CType, FnDef, SpannedExpr, Stmt};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::convention::{Convention, Passing, Returning};
use super::describe::SourceTypes;
use super::structs::emit_struct_copy;
use super::{Declared, FnCtx, LoopContext, Storage, err};

pub(super) fn compile_fn(
    fn_def: &FnDef,
    declared: Declared,
    strings: &mut super::StringPool,
    source_types: Option<&mut SourceTypes>,
    sse: bool,
) -> Result<Function, TinyErr> {
    let signature = &declared.functions[&fn_def.name];
    let convention = Convention::new(signature, &signature.params, declared.structs, fn_def.span)?;
    let returns = convention.returning.types();
    let mut param_types = convention.param_types();
    let named = param_types.len();
    if fn_def.variadic {
        param_types.extend(convention.unnamed_types(sse));
    }
    let mut builder = FunctionBuilder::with_params(&fn_def.name, &param_types, &returns);
    // Debuggers show a function as starting where its body opens.
    builder.set_line(fn_def.body_span.line);

    let addressed_vars = find_addressed_vars(&fn_def.body);
    let param_vals = builder.params().to_vec();
    let mut ctx = FnCtx::new(
        &mut builder,
        fn_def.return_type.clone(),
        convention.returning.clone(),
        declared,
        addressed_vars,
        &fn_def.jumps,
        strings,
    );
    ctx.source_types = source_types;
    if let Some(types) = &mut ctx.source_types
        && fn_def.return_type != CType::Void
    {
        let ty = types.id(&fn_def.return_type, declared.structs);
        ctx.builder.describe_return(ty);
    }

    let (named, unnamed) = param_vals.split_at(named);
    ctx.receive_params(&fn_def.params, &convention, named, fn_def.span)?;
    if fn_def.variadic {
        ctx.save_unnamed(&convention, unnamed);
    }

    compile_stmts(&mut ctx, &fn_def.body)?;
    ctx.finish_labels()?;

    if !ctx.is_terminated() {
        ctx.return_zeros();
    }

    let calls_returning_twice = ctx.calls_returning_twice;
    let mut func = builder
        .finalize()
        .map_err(|e| err(fn_def.span, e.to_string()))?;
    func.inlining = fn_def.inlining;
    func.calls_returning_twice = calls_returning_twice;
    func.linkage = fn_def.linkage;
    func.conv = fn_def.conv;
    func.placement = fn_def.placement.clone();
    Ok(func)
}

impl FnCtx<'_> {
    /// Makes a variable of each parameter from the values the function starts with.
    fn receive_params(
        &mut self,
        params: &[(CType, String)],
        convention: &Convention,
        values: &[Value],
        span: Span,
    ) -> Result<(), TinyErr> {
        let mut values = values.iter().copied();
        let mut next = || values.next().expect("a value for each parameter of the IR");
        if matches!(convention.returning, Returning::ByAddress) {
            self.result_address = Some(next());
        }
        for ((ty, name), passing) in params.iter().zip(&convention.params) {
            if let Passing::OnStack { padded: true, .. } = passing {
                next();
            }
            match passing {
                passing if ty.is_wide() => {
                    let value = match passing {
                        Passing::Parts(_) => {
                            let halves = [next(), next()];
                            self.wide(halves)
                        }
                        _ => self.load_wide(next()),
                    };
                    if self.lives_in_memory(name) {
                        let slot = self.builder.create_stack_slot(16, 16);
                        let addr = self.builder.stack_addr(slot);
                        self.store_wide(addr, value);
                        self.bind_slot(name, ty, slot, true);
                    } else {
                        self.declare_local(name, ty);
                        self.set_local(name, value);
                    }
                }
                Passing::Scalar(_) if self.lives_in_memory(name) => {
                    let slot = self.builder.create_stack_slot(ty.bit_width() / 8, 8);
                    let addr = self.builder.stack_addr(slot);
                    self.builder.store(addr, next());
                    self.bind_slot(name, ty, slot, true);
                }
                Passing::Scalar(scalar) => {
                    let var = self.builder.declare_var(scalar.clone());
                    self.builder.def_var(var, next());
                    self.locals.insert(name.clone(), var);
                    self.local_types.insert(name.clone(), ty.clone());
                }
                Passing::Parts(parts) => {
                    let size = self.struct_registry.size_of(ty).next_multiple_of(8);
                    let align = self.struct_registry.alignment_of(ty).max(8);
                    let slot = self.builder.create_stack_slot(size, align);
                    let addr = self.builder.stack_addr(slot);
                    let values: Vec<Value> = parts.iter().map(|_| next()).collect();
                    self.store_parts(addr, parts, &values);
                    self.bind_slot(name, ty, slot, true);
                }
                // Debuggers are told of slots only.
                Passing::OnStack { .. } | Passing::ByAddress if self.source_types.is_some() => {
                    let size = self.struct_registry.size_of(ty);
                    let align = self.struct_registry.alignment_of(ty);
                    let slot = self.builder.create_stack_slot(size, align);
                    let addr = self.builder.stack_addr(slot);
                    let struct_name = ty.struct_name().expect("a struct");
                    emit_struct_copy(self, addr, next(), struct_name, span)?;
                    self.bind_slot(name, ty, slot, true);
                }
                Passing::OnStack { .. } | Passing::ByAddress => {
                    let passed = (Storage::Passed(next()), ty.clone());
                    self.in_memory.insert(name.clone(), passed);
                }
            }
        }
        Ok(())
    }
}

pub(super) fn compile_stmts(ctx: &mut FnCtx, stmts: &[Stmt]) -> Result<(), TinyErr> {
    for stmt in stmts {
        if ctx.is_terminated() {
            // Nothing runs on from here. What a jump can still reach is compiled, and a
            // name declared here is in scope there.
            match stmt {
                Stmt::VarDecl {
                    name, ty, align, ..
                } => {
                    ctx.declare_variable(name, ty, *align);
                    continue;
                }
                Stmt::Label(..) | Stmt::Case(..) | Stmt::Default(_) => {}
                stmt if stmt.holds_label() => {
                    ctx.go_on_unreachable();
                }
                _ => continue,
            }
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
    Option<(Storage, CType)>,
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
    in_block(ctx, stmts, compile_stmts)
}

/// Compiles `({ ... })` and returns its value.
pub(super) fn compile_block_expr(
    ctx: &mut FnCtx,
    stmts: &[Stmt],
) -> Result<(Value, CType), TinyErr> {
    in_block(ctx, stmts, |ctx, stmts| {
        let (value, before) = match stmts.split_last() {
            Some((Stmt::ExprStmt(value, _), before)) => (Some(value), before),
            _ => (None, stmts),
        };
        compile_stmts(ctx, before)?;
        if ctx.is_terminated() {
            ctx.go_on_unreachable();
        }
        match value {
            Some(value) => ctx.compile_expr(value),
            None => Ok((ctx.builder.iconst(0, Type::I32), CType::Void)),
        }
    })
}

/// Runs `compile` on `stmts` as a block, which [`compile_block`] describes.
fn in_block<T>(
    ctx: &mut FnCtx,
    stmts: &[Stmt],
    compile: impl FnOnce(&mut FnCtx, &[Stmt]) -> Result<T, TinyErr>,
) -> Result<T, TinyErr> {
    let mut shadowed: Shadowed = Vec::new();
    for stmt in stmts {
        if let Stmt::VarDecl { name, .. } = stmt {
            shadowed.push((
                name.clone(),
                ctx.locals.get(name).copied(),
                ctx.local_types.get(name).cloned(),
                ctx.in_memory.get(name).cloned(),
            ));
        }
    }

    let has_static = stmts.iter().any(|stmt| matches!(stmt, Stmt::Static(..)));
    let is_described = ctx.source_types.is_some() && (has_static || !shadowed.is_empty());
    if is_described {
        ctx.builder.open_scope();
    }
    let varying = ctx.varying.len();
    let result = compile(ctx, stmts);
    if !ctx.is_terminated() {
        ctx.free_arrays(varying);
    }
    ctx.varying.truncate(varying);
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
            Some(s) => ctx.in_memory.insert(name.clone(), s),
            None => ctx.in_memory.remove(&name),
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
                ctx.compile_return(val, &ty, expr.span)?;
            }
            None => {
                ctx.builder.ret(None);
            }
        },
        Stmt::TailCall(call, _) => ctx.compile_tail_call(call)?,
        Stmt::ExprStmt(expr, _span) => {
            ctx.compile_expr(expr)?;
        }
        Stmt::Asm(stmt, span) => ctx.compile_asm(stmt, *span)?,
        Stmt::Static(symbol, _) if ctx.source_types.is_some() => {
            ctx.builder.describe_static(symbol)
        }
        Stmt::Static(..) => {}
        Stmt::Block(stmts, _span) => {
            compile_block(ctx, stmts)?;
        }
        Stmt::VarDecl {
            ty,
            name,
            align,
            init,
            ..
        } => {
            ctx.compile_variable(name, ty, *align, init.as_deref())?;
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
        Stmt::Switch { value, body, .. } => ctx.compile_switch(value, body)?,
        Stmt::Case(value, span) => ctx.compile_case(Some(*value), *span)?,
        Stmt::Default(span) => ctx.compile_case(None, *span)?,
        Stmt::Label(name, span) => ctx.compile_label(name, *span)?,
        Stmt::Goto(name, span) => {
            let target = ctx.label_block(name, *span);
            if let Some(&varying) = ctx.jumps.varying.get(name) {
                ctx.free_arrays(varying);
            }
            ctx.builder.jump(target, &[]);
        }
        Stmt::GotoAddress(address, span) => ctx.compile_goto_address(address, *span)?,
        Stmt::Allocate { name, size, .. } => ctx.compile_allocate(name, size)?,
        Stmt::Break(span) => {
            let context = ctx.loop_stack.last();
            let context = context.ok_or_else(|| err(*span, "'break' outside of loop"))?;
            let (exit, varying) = (context.exit_block, context.varying);
            ctx.free_arrays(varying);
            ctx.builder.jump(exit, &[]);
        }
        Stmt::Continue(span) => {
            let context = ctx.loop_stack.last();
            let (target, varying) = context
                .and_then(|context| Some((context.continue_block?, context.varying)))
                .ok_or_else(|| err(*span, "'continue' outside of loop"))?;
            ctx.free_arrays(varying);
            ctx.builder.jump(target, &[]);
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
        continue_block: Some(header_block),
        exit_block,
        varying: ctx.varying.len(),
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
        continue_block: Some(latch_block),
        exit_block,
        varying: ctx.varying.len(),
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
    let header_block = ctx.builder.create_block();
    let body_block = ctx.builder.create_block();
    let cond_block = ctx.builder.create_block();
    let exit_block = ctx.builder.create_block();

    // Header: unconditional jump to body (infinite loop condition).
    ctx.builder.jump(header_block, &[]);
    ctx.builder.set_block(header_block);
    ctx.builder.jump(body_block, &[]);

    // Body: execute statements, then check condition at the end.
    ctx.builder.set_block(body_block);
    ctx.builder.seal_block(body_block);
    ctx.loop_stack.push(LoopContext {
        continue_block: Some(cond_block),
        exit_block,
        varying: ctx.varying.len(),
    });
    let body_result = compile_block(ctx, body);
    ctx.loop_stack.pop();
    body_result?;
    if !ctx.is_terminated() {
        ctx.builder.jump(cond_block, &[]);
    }

    // `continue` comes here too (C17, section 6.8.6.2p2).
    ctx.builder.seal_block(cond_block);
    ctx.builder.set_block(cond_block);
    // The test is where the `while` is, and the statement starts at the `do`.
    let outer = ctx.builder.set_line(cond.span.line);
    ctx.compile_cond_branch(cond, header_block, exit_block)?;
    ctx.builder.set_line(outer);

    ctx.builder.seal_block(header_block);
    ctx.builder.seal_block(exit_block);
    ctx.builder.set_block(exit_block);
    Ok(())
}
