//! `switch`, labels and `goto` (C17, sections 6.8.1, 6.8.4.2 and 6.8.6.1).

use std::collections::BTreeMap;

use blitzgen::ir::builder::Value;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::effectful::BlockId;

use crate::ast::{CType, IntConst, SpannedExpr, Stmt};
use crate::constant::Constant;
use crate::error::TinyErr;
use crate::lexer::Span;

use super::stmts::compile_block;
use super::{FnCtx, LoopContext, err};

/// Up to this many cases are compared one after another. More are searched by halves.
const CASES_IN_A_ROW: usize = 3;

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
        if self.ty.is_unsigned() {
            i128::from(value.bits as u64)
        } else {
            i128::from(value.bits)
        }
    }
}

fn long(bits: i64) -> IntConst {
    IntConst {
        bits,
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
        if !ty.is_integer() {
            return Err(err(value.span, "a switch needs an integer"));
        }
        let (chosen, ty) = self.emit_promote(chosen, &ty);
        let mut switch = Switch {
            ty,
            cases: BTreeMap::new(),
            default: None,
        };
        self.add_cases(body, &mut switch)?;

        let exit = self.builder.create_block();
        let cases: Vec<_> = switch.cases.iter().map(|(&v, &block)| (v, block)).collect();
        let otherwise = switch.default.unwrap_or(exit);
        self.dispatch(chosen, &switch.ty, &cases, otherwise);

        let blocks: Vec<BlockId> = switch.cases.values().copied().collect();
        let default = switch.default;
        self.switches.push(switch);
        // `continue` still goes to the loop around the switch.
        self.loop_stack.push(LoopContext {
            continue_block: self.loop_stack.last().and_then(|l| l.continue_block),
            exit_block: exit,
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

    /// Jumps to the block of the case that `value` is, or to `otherwise`.
    fn dispatch(
        &mut self,
        value: Value,
        ty: &CType,
        cases: &[(i128, BlockId)],
        otherwise: BlockId,
    ) {
        if cases.len() > CASES_IN_A_ROW {
            let (below, rest) = cases.split_at(cases.len() / 2);
            let (low, high) = (self.builder.create_block(), self.builder.create_block());
            let cc = if ty.is_unsigned() {
                CondCode::Ult
            } else {
                CondCode::Slt
            };
            let pivot = self.case_value(rest[0].0, ty);
            let is_below = self.builder.icmp(cc, value, pivot);
            self.builder.branch(is_below, low, high, &[], &[]);
            for (block, half) in [(low, below), (high, rest)] {
                self.builder.seal_block(block);
                self.builder.set_block(block);
                self.dispatch(value, ty, half, otherwise);
            }
            return;
        }
        for &(case, block) in cases {
            let next = self.builder.create_block();
            let case = self.case_value(case, ty);
            let is_case = self.builder.icmp(CondCode::Eq, value, case);
            self.builder.branch(is_case, block, next, &[], &[]);
            self.builder.seal_block(next);
            self.builder.set_block(next);
        }
        self.builder.jump(otherwise, &[]);
    }

    fn case_value(&mut self, case: i128, ty: &CType) -> Value {
        self.int_constant(&IntConst {
            bits: case as i64,
            ty: ty.clone(),
        })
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

    /// Seals the blocks of the labels, once every `goto` has been compiled.
    pub(super) fn finish_labels(&mut self) -> Result<(), TinyErr> {
        for (name, (block, span)) in std::mem::take(&mut self.labels) {
            if !self.defined_labels.contains(&name) {
                return Err(err(span, format!("there is no label '{name}'")));
            }
            self.builder.seal_block(block);
        }
        Ok(())
    }
}
