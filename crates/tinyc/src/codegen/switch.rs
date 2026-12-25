//! `switch`, labels and `goto` (C17, sections 6.8.1, 6.8.4.2 and 6.8.6.1).

use std::collections::BTreeMap;

use blitzgen::ir::effectful::BlockId;
use blitzgen::ir::types::Type;

use crate::ast::{CType, Expr, IntConst, SpannedExpr, Stmt};
use crate::constant::Constant;
use crate::error::TinyErr;
use crate::lexer::Span;

use super::stmts::compile_block;
use super::{FnCtx, LoopContext, err};

/// The switch whose body is being compiled.
pub(super) struct Switch {
    /// The type of its value, which that of every case is converted to.
    ty: CType,
    /// The block of each case, in the order of their values.
    cases: BTreeMap<i128, BlockId>,
    default: Option<BlockId>,
}

impl Switch {
    fn key(&self, value: i64) -> i128 {
        let Constant::Int(value) = Constant::Int(long(value)).convert(&self.ty) else {
            unreachable!("a switch is over an integer");
        };
        value.bits
    }
}

fn long(bits: i64) -> IntConst {
    IntConst {
        bits: bits.into(),
        ty: CType::Long,
    }
}

impl FnCtx<'_> {
    pub(super) fn compile_switch(
        &mut self,
        value: &SpannedExpr,
        body: &[Stmt],
    ) -> Result<(), TinyErr> {
        let (chosen, ty) = self.compile_expr(value)?;
        if !ty.is_integer() || ty.is_wide() {
            return Err(err(
                value.span,
                "a switch needs an integer of 64 bits at most",
            ));
        }
        let (chosen, ty) = self.emit_promote(chosen, &ty);
        let mut switch = Switch {
            ty,
            cases: BTreeMap::new(),
            default: None,
        };
        self.add_cases(body, &mut switch)?;

        let exit = self.builder.create_block();
        let cases = switch.cases.iter().map(|(&v, &block)| (v as i64, block));
        let cases: Vec<_> = cases.collect();
        let otherwise = switch.default.unwrap_or(exit);
        self.builder.switch(chosen, &cases, otherwise);

        let blocks: Vec<BlockId> = switch.cases.values().copied().collect();
        let default = switch.default;
        self.switches.push(switch);
        // `continue` still goes to the loop around the switch.
        self.loop_stack.push(LoopContext {
            continue_block: self.loop_stack.last().and_then(|l| l.continue_block),
            exit_block: exit,
            varying: self.varying.len(),
        });
        let compiled = compile_block(self, body);
        self.loop_stack.pop();
        self.switches.pop();
        compiled?;
        if !self.is_terminated() {
            self.builder.jump(exit, &[]);
        }
        for block in blocks.into_iter().chain(default).chain([exit]) {
            self.builder.seal_block(block);
        }
        self.builder.set_block(exit);
        Ok(())
    }

    /// Gives every case of `switch` a block. Those of a switch inside it are not its own.
    fn add_cases(&mut self, stmts: &[Stmt], switch: &mut Switch) -> Result<(), TinyErr> {
        for stmt in stmts {
            match stmt {
                Stmt::Case(value, span) => {
                    let block = self.builder.create_block();
                    if switch.cases.insert(switch.key(*value), block).is_some() {
                        return Err(err(*span, format!("duplicate case {value}")));
                    }
                }
                Stmt::Default(span) => {
                    if switch.default.is_some() {
                        return Err(err(*span, "a switch has one default"));
                    }
                    switch.default = Some(self.builder.create_block());
                }
                Stmt::Switch { .. } => {}
                other => {
                    for body in other.bodies() {
                        self.add_cases(body, switch)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn compile_case(&mut self, value: Option<i64>, span: Span) -> Result<(), TinyErr> {
        let block = self.switches.last().and_then(|switch| match value {
            Some(value) => switch.cases.get(&switch.key(value)).copied(),
            None => switch.default,
        });
        let block = block.ok_or_else(|| err(span, "this label is outside of a switch"))?;
        self.enter_labelled(block);
        Ok(())
    }

    pub(super) fn compile_label(&mut self, name: &str, span: Span) -> Result<(), TinyErr> {
        if !self.defined_labels.insert(name.to_string()) {
            return Err(err(span, format!("duplicate label '{name}'")));
        }
        let block = self.label_block(name, span);
        self.enter_labelled(block);
        Ok(())
    }

    /// The block of the label `name`, which can be used before the label is reached.
    pub(super) fn label_block(&mut self, name: &str, span: Span) -> BlockId {
        if let Some(&(block, _)) = self.labels.get(name) {
            return block;
        }
        let block = self.builder.create_block();
        self.labels.insert(name.to_string(), (block, span));
        block
    }

    fn enter_labelled(&mut self, block: BlockId) {
        if !self.is_terminated() {
            self.builder.jump(block, &[]);
        }
        self.builder.set_block(block);
    }

    /// Goes on in a block that nothing leads to.
    pub(super) fn go_on_unreachable(&mut self) {
        let unreachable = self.builder.create_block();
        self.builder.seal_block(unreachable);
        self.builder.set_block(unreachable);
    }

    /// `goto *address;`. All of a function's go through one block, since each could go to any
    /// label.
    pub(super) fn compile_goto_address(
        &mut self,
        address: &SpannedExpr,
        span: Span,
    ) -> Result<(), TinyErr> {
        if !self.varying.is_empty() {
            let msg = "'goto *' out of the scope of an array of variable length";
            return Err(err(span, msg));
        }
        // The table is read here and not by the program.
        let address = match &address.expr {
            Expr::Index { index, .. } if self.jumps.only_table().is_some() => index,
            _ => address,
        };
        let (value, ty) = self.compile_expr(address)?;
        let number = self.emit_convert(value, &ty, &CType::ULong);
        let (block, var) = *self.dispatch.get_or_insert_with(|| {
            let block = self.builder.create_block();
            (block, self.builder.declare_var(Type::I64))
        });
        self.builder.def_var(var, number);
        self.builder.jump(block, &[]);
        Ok(())
    }

    fn finish_dispatch(&mut self) {
        let Some((block, var)) = self.dispatch.take() else {
            return;
        };
        let after = self.builder.current_block();
        self.builder.seal_block(block);
        self.builder.set_block(block);
        let labels = self.jumps.addressed.iter();
        let mut targets: Vec<BlockId> = labels
            .map(|(name, span)| self.label_block(name, *span))
            .collect();
        match targets.first().copied() {
            // The numbers start at 1, and what is 0 is no label.
            Some(first) => {
                targets.insert(0, first);
                if let Some(table) = self.jumps.only_table() {
                    targets = table.labels.iter().map(|&label| targets[label]).collect();
                }
                let number = self.builder.use_var(var);
                self.builder.jump_table(number, &targets);
            }
            None => self.return_zeros(),
        }
        if let Some(after) = after {
            self.builder.set_block(after);
        }
    }

    /// Allocates an array of variable length for the variable `name` to point at.
    pub(super) fn compile_allocate(
        &mut self,
        name: &str,
        size: &SpannedExpr,
    ) -> Result<(), TinyErr> {
        let before = self.builder.declare_var(Type::I64);
        let end = self.builder.stack_save();
        self.builder.def_var(before, end);
        self.varying.push(before);
        let (size, _) = self.compile_expr(size)?;
        let array = self.builder.stack_allocate(size);
        match self.address_of(name) {
            Some(variable) => self.builder.store(variable, array),
            None => self.builder.def_var(self.locals[name], array),
        }
        Ok(())
    }

    /// Frees the arrays of variable length in scope but for the first `kept`.
    pub(super) fn free_arrays(&mut self, kept: usize) {
        if let Some(&before) = self.varying.get(kept) {
            let end = self.builder.use_var(before);
            self.builder.stack_restore(end);
        }
    }

    /// Seals the blocks of the labels, once every `goto` has been compiled.
    pub(super) fn finish_labels(&mut self) -> Result<(), TinyErr> {
        self.finish_dispatch();
        for (name, (block, span)) in std::mem::take(&mut self.labels) {
            if !self.defined_labels.contains(&name) {
                return Err(err(span, format!("there is no label '{name}'")));
            }
            self.builder.seal_block(block);
        }
        Ok(())
    }
}
