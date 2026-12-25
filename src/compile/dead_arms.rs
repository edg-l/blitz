//! The arms that a constant condition never takes, removed right after inlining.
//!
//! A function written once for several uses is told which by a constant argument, and
//! branches on it everywhere. Inlined, all but one arm of each branch is dead, and as long as
//! the dead ones are there they count: their size keeps the function out of its own callers,
//! what they compute takes part in every pass, and a block parameter that a dead arm feeds
//! is not the constant it would be without it.
//!
//! The three steps feed each other. A branch with a constant condition becomes a jump, the
//! blocks that no path reaches go, and [`super::sccp`] removes the parameters that are left
//! with one value, which can make the next condition constant. They repeat until none finds
//! anything.
//!
//! No rewrite rule has run at this point, so the conditions are evaluated here.

use std::collections::BTreeMap;

use crate::egraph::EGraph;
use crate::egraph::algebraic::{eval_icmp, fold_constants, mask_to_type};
use crate::egraph::build::copy_reachable;
use crate::egraph::known_bits::type_mask;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};

use super::canon::canonicalize_class_refs;
use super::cfg::collect_roots;
use super::dce::eliminate_unreachable_blocks;
use super::sccp;

/// How many operations deep a constant is looked for.
const DEPTH: u32 = 64;

/// Removes the arms of `func` that never run. Returns whether there were any.
pub(crate) fn remove_dead_arms(func: &mut Function) -> bool {
    let Some(mut egraph) = func.egraph.take() else {
        return false;
    };
    let mut changed = false;
    loop {
        if sccp::run_sccp(func, &mut egraph) {
            canonicalize_class_refs(func, &egraph);
        }
        if !fold_branches(func, &mut egraph) {
            break;
        }
        changed |= eliminate_unreachable_blocks(func) > 0;
        canonicalize_class_refs(func, &egraph);
    }
    if changed {
        egraph = without_dead_values(func, &egraph);
    }
    func.egraph = Some(egraph);
    changed
}

/// The graph without what only the removed blocks computed, which would count in the
/// function's size and name parameters of blocks that are gone.
fn without_dead_values(func: &mut Function, egraph: &EGraph) -> EGraph {
    let mut roots = collect_roots(func, egraph);
    roots.extend(
        func.param_class_ids
            .iter()
            .map(|&c| egraph.find_immutable(c)),
    );
    for block in &func.blocks {
        roots.extend(egraph.block_params_of(block.id).map(|(_, class)| class));
    }
    let copied = copy_reachable(egraph, &roots);
    copied.rename_in(func, egraph);
    copied.egraph
}

/// Makes a jump of each branch and each switch that goes one way, and a constant of each block
/// argument that is one. Returns whether there were any.
fn fold_branches(func: &mut Function, egraph: &mut EGraph) -> bool {
    let mut constants = Constants {
        egraph,
        known: vec![Known::NotAsked; egraph.classes.len()],
    };
    let mut folded = false;
    let mut found = Vec::new();
    for block in &mut func.blocks {
        let Some(terminator) = block.ops.last_mut() else {
            continue;
        };
        let jump = match terminator {
            EffectfulOp::Branch {
                cond,
                cc,
                bb_true,
                bb_false,
                true_args,
                false_args,
                ..
            } => constants
                .holds(cond.class(), *cc, DEPTH)
                .map(|holds| match holds {
                    true => (*bb_true, true_args.clone()),
                    false => (*bb_false, false_args.clone()),
                }),
            EffectfulOp::Switch { index, targets, .. } => {
                // Out of range only in code that never runs.
                let index = constants.value(index.class(), DEPTH);
                index.map(|index| {
                    let target = usize::try_from(index).ok().and_then(|at| targets.get(at));
                    (*target.unwrap_or(&targets[0]), TermArgs::default())
                })
            }
            _ => None,
        };
        if let Some((target, args)) = jump {
            *terminator = EffectfulOp::Jump { target, args };
            folded = true;
        }
        for (_, args) in super::barrier::terminator_edges(terminator) {
            for &arg in args.expect_classes() {
                if constants.egraph.get_constant(arg).is_none()
                    && let Some(value) = constants.value(arg, DEPTH)
                {
                    found.push((arg, value));
                }
            }
        }
    }
    // The argument is replaced and its class left alone. A constant can be computed from an
    // equal one, `0 * x` from 0, and merged the two would be a class computed from itself.
    let changed = folded || !found.is_empty();
    let found: BTreeMap<ClassId, ClassId> = found
        .into_iter()
        .map(|(class, value)| {
            let ty = egraph.class(class).ty.clone();
            (class, egraph.add_op(PureOp::Iconst(value, ty), &[]))
        })
        .collect();
    if !found.is_empty() {
        for terminator in func.blocks.iter_mut().filter_map(|b| b.ops.last_mut()) {
            if matches!(
                terminator,
                EffectfulOp::Branch { .. } | EffectfulOp::Jump { .. }
            ) {
                terminator.for_each_class_id_mut(|class| {
                    *class = found.get(class).copied().unwrap_or(*class);
                });
            }
        }
    }
    changed
}

#[derive(Clone, Copy)]
enum Known {
    NotAsked,
    No,
    Is(i64),
}

/// The integer constants of a graph that no rule has rewritten.
struct Constants<'a> {
    egraph: &'a EGraph,
    known: Vec<Known>,
}

impl Constants<'_> {
    /// What `class` is, if that is known from at most `depth` operations.
    fn value(&mut self, class: ClassId, depth: u32) -> Option<i64> {
        let class = self.egraph.find_immutable(class);
        if let Some((value, _)) = self.egraph.get_constant(class) {
            return Some(value);
        }
        match self.known[class.0 as usize] {
            Known::Is(value) => return Some(value),
            Known::No => return None,
            Known::NotAsked => {}
        }
        // For a class that is computed from itself, which a merge can make.
        self.known[class.0 as usize] = Known::No;
        let depth = depth.checked_sub(1)?;
        let egraph = self.egraph;
        let nodes = &egraph.class(class).nodes;
        let value = nodes
            .iter()
            .find_map(|node| self.result(&node.op, &node.children, depth))?;
        self.known[class.0 as usize] = Known::Is(value);
        Some(value)
    }

    fn result(&mut self, op: &Op, children: &[ClassId], depth: u32) -> Option<i64> {
        let egraph = self.egraph;
        let type_of = |class: ClassId| &egraph.class(egraph.find_immutable(class)).ty;
        match (op, children) {
            (Op::Pure(PureOp::Select(cc)), &[flags, a, b]) => {
                let taken = if self.holds(flags, *cc, depth)? { a } else { b };
                type_of(taken).is_integer().then_some(())?;
                self.value(taken, depth)
            }
            (Op::Pure(PureOp::Sext(_)), &[of]) => self.value(of, depth),
            (Op::Pure(PureOp::Zext(to)), &[of]) => {
                let value = self.value(of, depth)?;
                Some(mask_to_type(
                    (value as u64 & type_mask(type_of(of))) as i64,
                    to,
                ))
            }
            (Op::Pure(PureOp::Trunc(to)), &[of]) => Some(mask_to_type(self.value(of, depth)?, to)),
            (Op::Pure(_), &[a, b]) if type_of(a).is_integer() => {
                let x = self.value(a, depth)?;
                fold_constants(op, x, self.value(b, depth)?, type_of(a))
            }
            _ => None,
        }
    }

    /// Whether the comparison `flags` comes out as `cc`.
    fn holds(&mut self, flags: ClassId, cc: CondCode, depth: u32) -> Option<bool> {
        let egraph = self.egraph;
        let nodes = &egraph.class(egraph.find_immutable(flags)).nodes;
        nodes
            .iter()
            .find_map(|node| match (&node.op, &node.children[..]) {
                (Op::Pure(PureOp::Icmp(_)), &[a, b]) => {
                    let x = self.value(a, depth)?;
                    eval_icmp(&cc, x, self.value(b, depth)?)
                }
                _ => None,
            })
    }
}
