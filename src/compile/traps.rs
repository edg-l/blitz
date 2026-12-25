//! Which divisions the processor may refuse, and where they may not be computed.
//!
//! Dividing by zero, or the least integer by -1, raises an exception. A program guards such a
//! division with a branch, or with a call that does not return, and neither is an operand of
//! it. So a pure value that contains one is not free to be computed early: not in front of
//! the loop it is in, not in the block above two that need it, and not before a call that the
//! program makes first. Everywhere else a value may be computed where it is not needed.

use std::collections::BTreeSet;

use crate::egraph::EGraph;
use crate::egraph::extract::{ExtractionResult, VReg};
use crate::egraph::known_bits::type_mask;
use crate::ir::effectful::EffectfulOp;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, MachOp, Op, PureOp};
use crate::schedule::scheduler::ScheduledInst;

use super::licm::LoopInfo;

/// Whether `op` divides integers, and whether as signed ones.
fn division(op: &Op) -> Option<bool> {
    match op {
        Op::Pure(PureOp::SDiv | PureOp::SRem) | Op::Mach(MachOp::X86Idiv(_)) => Some(true),
        Op::Pure(PureOp::UDiv | PureOp::URem) | Op::Mach(MachOp::X86Div(_)) => Some(false),
        _ => None,
    }
}

/// Whether `op` on `children` is a division by what may be zero, or -1 for a signed one.
fn may_trap(egraph: &EGraph, op: &Op, children: &[ClassId]) -> bool {
    let Some(signed) = division(op) else {
        return false;
    };
    let divisor = egraph.find_immutable(children[1]);
    let mask = type_mask(&egraph.class(divisor).ty);
    let bits = egraph.get_known_bits(divisor);
    let is_zero = bits.known_ones & mask == 0;
    let is_minus_one = signed && bits.known_zeros & mask == 0;
    is_zero || is_minus_one
}

/// Adds to `reached` the classes that computing `roots` reads, through every node or, where
/// `only` is set, through those that are their class's only one.
fn walk(egraph: &EGraph, roots: Vec<ClassId>, only: bool, reached: &mut BTreeSet<ClassId>) {
    let mut stack = roots;
    while let Some(class) = stack.pop() {
        if class == ClassId::NONE {
            continue;
        }
        let class = egraph.find_immutable(class);
        let nodes = &egraph.class(class).nodes;
        if (only && nodes.len() != 1) || !reached.insert(class) {
            continue;
        }
        stack.extend(nodes.iter().flat_map(|node| node.children.iter().copied()));
    }
}

/// The divisions in a loop that cannot be computed in front of it, since an iteration may not
/// come to them, or there may be no iteration.
///
/// What the header computes before its first call is computed whenever the loop is reached,
/// as the limit in `i < n / d` is, and is not among them.
pub(super) fn guarded_divisions(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
) -> Vec<ClassId> {
    if !egraph.has_division() {
        return Vec::new();
    }
    let mut roots = Vec::new();
    for &block in &loop_info.body {
        for op in &func.blocks[block].ops {
            op.for_each_class_id(|class| roots.push(class));
        }
    }
    let mut in_loop = BTreeSet::new();
    walk(egraph, roots, false, &mut in_loop);

    let mut always = Vec::new();
    for op in &func.blocks[loop_info.header_idx].ops {
        match op {
            EffectfulOp::Load { addr, .. } => always.push(addr.class()),
            EffectfulOp::Store { addr, val, .. } => always.extend([addr.class(), val.class()]),
            // What it passes along an edge is not asked for when it takes the other.
            EffectfulOp::Branch { cond, .. } => always.push(cond.class()),
            _ => break,
        }
    }
    let mut computed_first = BTreeSet::new();
    walk(egraph, always, true, &mut computed_first);

    let traps = |class: &ClassId| {
        let mut nodes = egraph.class(*class).nodes.iter();
        nodes.any(|node| may_trap(egraph, &node.op, &node.children))
    };
    let guarded = in_loop.difference(&computed_first).copied();
    guarded.filter(traps).collect()
}

/// The classes that extraction chose to compute with a division that may trap, by themselves
/// or in an operand.
pub(super) fn computed_with_a_trap(
    egraph: &EGraph,
    extraction: &ExtractionResult,
) -> BTreeSet<ClassId> {
    let choices = &extraction.choices;
    let mut traps: BTreeSet<ClassId> = choices
        .iter()
        .filter(|(_, node)| may_trap(egraph, &node.op, &node.children))
        .map(|(&class, _)| class)
        .collect();
    let mut before = 0;
    // A round reaches at least the next reader, and most of them, since a class mostly is
    // newer than its operands.
    while traps.len() > before {
        before = traps.len();
        for (&class, node) in choices {
            if node.children.iter().any(|child| traps.contains(child)) {
                traps.insert(class);
            }
        }
    }
    traps
}

/// The divisions of a block that may trap, which stay behind the calls the program makes
/// before it needs them. One by a constant that the block states cannot.
pub(super) fn trapping_divisions(insts: &[ScheduledInst]) -> Vec<VReg> {
    let mut divisions = insts
        .iter()
        .filter(|inst| division(&inst.op).is_some())
        .peekable();
    if divisions.peek().is_none() {
        return Vec::new();
    }
    let is_harmless = |op: &Op| matches!(op, Op::Pure(PureOp::Iconst(k, _)) if *k != 0 && *k != -1);
    let constants = insts.iter().filter(|inst| is_harmless(&inst.op));
    let harmless: BTreeSet<VReg> = constants.map(|inst| inst.dst).collect();
    divisions
        .filter(|inst| !inst.operands.get(1).is_some_and(|d| harmless.contains(d)))
        .map(|inst| inst.dst)
        .collect()
}

/// Whether the program may not come back from `op`.
pub(super) fn may_not_return(op: &EffectfulOp) -> bool {
    matches!(op, EffectfulOp::Call { .. } | EffectfulOp::Sync { .. })
}
