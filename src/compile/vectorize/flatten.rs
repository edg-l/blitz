//! The body of a loop as one straight line, its `if`s said as `Select`s.
//!
//! ```text
//! B: branch cc cond -> T, F
//! T: jump J(pos + v)                 J's parameter = select(cc, cond, pos + v, pos)
//! F: jump J(pos)
//! ```
//!
//! A vector body has no branches: every lane computes both arms and a mask
//! picks. So an arm may hold values and no effect. The function itself is not
//! changed: the scalar loop keeps its branches, which `ifconv` judged worth
//! keeping, and the vector body reads each join parameter's value from
//! [`Body::joins`].

use std::collections::{BTreeMap, BTreeSet};

use crate::compile::cfg::successor_ids;
use crate::compile::ifconv::{flags_of, is_integer_cc};
use crate::compile::licm::LoopInfo;
use crate::egraph::EGraph;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, PureOp};
use crate::ir::vector::Lanes;

use super::header_test;

/// What one iteration of a loop does.
pub(super) struct Body {
    /// The loads and stores, in the order they run.
    pub(super) effects: Vec<EffectfulOp>,
    /// What each parameter of a block inside the body holds. A value may name
    /// another such parameter in turn.
    pub(super) joins: Joins,
}

/// Parameters of blocks inside a loop body, and the value each one holds.
#[derive(Default)]
pub(super) struct Joins(BTreeMap<ClassId, ClassId>);

impl Joins {
    /// Returns the value `c` holds, looking through join parameters.
    pub(super) fn resolve(&self, egraph: &EGraph, c: ClassId) -> ClassId {
        let mut c = egraph.unionfind.find_immutable(c);
        while let Some(&value) = self.0.get(&c) {
            c = egraph.unionfind.find_immutable(value);
        }
        c
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Returns the body of a loop whose effects all run on every iteration, or why it is
/// not one.
pub(super) fn body_of(
    func: &Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
) -> Result<Body, String> {
    let (inside, _) = header_test(func, loop_info)?;
    let header = func.blocks[loop_info.header_idx].id;
    let (index, preds) = blocks_of(func, loop_info);
    let mut body = Body {
        effects: Vec::new(),
        joins: Joins::default(),
    };
    let mut entered = BTreeSet::from([loop_info.header_idx]);
    let mut control = Control::At(inside, Vec::new());
    loop {
        let mut places = Vec::new();
        control.places(&mut places);
        if places.iter().all(|&b| b == header) {
            break;
        }
        if places.len() > MAX_PATHS {
            return Err("the body has too many paths".into());
        }
        // A block is entered once every way into it is known, which an inner
        // loop's header never is.
        let (id, idx) = places
            .iter()
            .filter(|&&b| b != header)
            .map(|b| index.get(b).map(|&idx| (*b, idx)))
            .collect::<Option<Vec<_>>>()
            .ok_or("the body leaves the loop")?
            .into_iter()
            .find(|(_, idx)| preds[idx].iter().all(|p| entered.contains(p)))
            .ok_or("the body holds a loop")?;
        entered.insert(idx);
        let args = control
            .args_to(egraph, id)?
            .expect("a block control is at is passed something");
        for (i, arg) in args.into_iter().enumerate() {
            if let Some(param) = egraph.block_param_class(id, i as u32) {
                body.joins.0.insert(param, arg);
            }
        }
        let (last, effects) = func.blocks[idx]
            .ops
            .split_last()
            .ok_or("a block with no end")?;
        check_effects(effects, matches!(control, Control::At(..)))?;
        body.effects.extend_from_slice(effects);
        let next = after(egraph, last)?;
        control = control.moved(egraph, id, &next)?;
    }
    if entered.len() != loop_info.body.len() {
        return Err("the loop has blocks the body does not reach".into());
    }
    Ok(body)
}

/// Returns the index of every block of the loop, and what jumps to each from inside it.
///
/// Only the header is entered from outside, so for the others that is every
/// predecessor. Reading the loop's blocks alone keeps the cost of asking about each
/// loop of a function linear in the function.
fn blocks_of(
    func: &Function,
    loop_info: &LoopInfo,
) -> (BTreeMap<BlockId, usize>, BTreeMap<usize, Vec<usize>>) {
    let body = loop_info.body.iter();
    let index: BTreeMap<BlockId, usize> = body.map(|&b| (func.blocks[b].id, b)).collect();
    let mut preds: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &from in &loop_info.body {
        for to in successor_ids(func.blocks[from].ops.last()) {
            if let Some(&to) = index.get(&to) {
                preds.entry(to).or_default().push(from);
            }
        }
    }
    (index, preds)
}

/// Checks that a block's effects are loads and stores of integers, and that
/// there are none unless the block runs on every iteration.
fn check_effects(effects: &[EffectfulOp], always_runs: bool) -> Result<(), String> {
    for op in effects {
        match op {
            _ if !always_runs => return Err("an effect under a branch".into()),
            EffectfulOp::Store { ty, .. } if Lanes::of(ty).is_none() => {
                return Err(format!("a {ty:?} store"));
            }
            EffectfulOp::Store { .. } | EffectfulOp::Load { .. } => {}
            other => return Err(format!("the body has a {other:?}")),
        }
    }
    Ok(())
}

/// The most paths kept apart at once. `a && b` keeps three until its sides meet.
const MAX_PATHS: usize = 16;

/// Where one iteration has got to: at a block with the values passed to it, or
/// at one of several by the branches taken.
#[derive(Clone)]
enum Control {
    At(BlockId, Vec<ClassId>),
    Choice {
        cc: CondCode,
        flags: ClassId,
        yes: Box<Control>,
        no: Box<Control>,
    },
}

/// Returns where `terminator` leads.
fn after(egraph: &mut EGraph, terminator: &EffectfulOp) -> Result<Control, String> {
    match terminator {
        EffectfulOp::Jump { target, args } => Ok(Control::At(*target, args.class_ids().collect())),
        EffectfulOp::Branch {
            cond,
            cc,
            bb_true,
            bb_false,
            true_args,
            false_args,
        } => {
            if !is_integer_cc(*cc) {
                return Err("a floating-point condition".into());
            }
            let flags = flags_of(egraph, cond.class());
            let yes = Control::At(*bb_true, true_args.class_ids().collect());
            let no = Control::At(*bb_false, false_args.class_ids().collect());
            Control::choice(egraph, *cc, flags, yes, no)
        }
        _ => Err("the body leaves the function".into()),
    }
}

impl Control {
    /// A branch between `yes` and `no`, which is no branch where both are at one
    /// block.
    fn choice(
        egraph: &mut EGraph,
        cc: CondCode,
        flags: ClassId,
        yes: Control,
        no: Control,
    ) -> Result<Control, String> {
        Ok(match (yes, no) {
            (Control::At(a, yes), Control::At(b, no)) if a == b => {
                Control::At(a, select_each(egraph, cc, flags, &yes, &no)?)
            }
            (yes, no) => Control::Choice {
                cc,
                flags,
                yes: Box::new(yes),
                no: Box::new(no),
            },
        })
    }

    /// Appends the block at the end of every path.
    fn places(&self, out: &mut Vec<BlockId>) {
        match self {
            Control::At(block, _) => out.push(*block),
            Control::Choice { yes, no, .. } => {
                yes.places(out);
                no.places(out);
            }
        }
    }

    /// Returns what `block` is passed, if a path leads there. On a path that leads
    /// elsewhere the values are never read, so a branch with one side at `block` is
    /// that side.
    fn args_to(&self, egraph: &mut EGraph, block: BlockId) -> Result<Option<Vec<ClassId>>, String> {
        match self {
            Control::At(at, args) => Ok((*at == block).then(|| args.clone())),
            Control::Choice { cc, flags, yes, no } => {
                match (yes.args_to(egraph, block)?, no.args_to(egraph, block)?) {
                    (Some(yes), Some(no)) => select_each(egraph, *cc, *flags, &yes, &no).map(Some),
                    (yes, no) => Ok(yes.or(no)),
                }
            }
        }
    }

    /// Returns this with every path at `block` moved on to `next`.
    fn moved(self, egraph: &mut EGraph, block: BlockId, next: &Control) -> Result<Control, String> {
        match self {
            Control::At(at, _) if at == block => Ok(next.clone()),
            Control::At(..) => Ok(self),
            Control::Choice { cc, flags, yes, no } => {
                let yes = yes.moved(egraph, block, next)?;
                let no = no.moved(egraph, block, next)?;
                Control::choice(egraph, cc, flags, yes, no)
            }
        }
    }
}

/// Each pair of values as one: a `Select` where they differ.
fn select_each(
    egraph: &mut EGraph,
    cc: CondCode,
    flags: ClassId,
    yes: &[ClassId],
    no: &[ClassId],
) -> Result<Vec<ClassId>, String> {
    yes.iter()
        .zip(no)
        .map(|(&a, &b)| {
            let [a, b] = [a, b].map(|c| egraph.unionfind.find_immutable(c));
            if a == b {
                Ok(a)
            } else if egraph.class(a).ty.is_integer() {
                Ok(egraph.add_op(PureOp::Select(cc), &[flags, a, b]))
            } else {
                Err("a branch picks a value that is not an integer".into())
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::indvar::single_node;
    use crate::compile::licm::detect_loops;
    use crate::ir::builder::FunctionBuilder;
    use crate::ir::op::Op;
    use crate::ir::types::Type;

    /// Two branches pass one block different values, and only one of them has
    /// another way to go:
    ///
    /// ```text
    /// A: branch x < 1 -> L(10), B     L(p): jump J(p)
    /// B: branch x < 2 -> L(20), R     R:    jump J(30)
    /// ```
    #[test]
    fn a_block_two_branches_share_is_passed_what_the_taken_one_passes() {
        let i32s = |n| vec![Type::I32; n];
        let mut b = FunctionBuilder::new("f", &i32s(2), &i32s(1));
        let (x, n) = (b.params()[0], b.params()[1]);
        let zero = b.iconst(0, Type::I32);
        let (header, i) = b.create_block_with_params(&i32s(2));
        let [a, second, right, exit] = [(); 4].map(|()| b.create_block());
        let (left, p) = b.create_block_with_params(&i32s(1));
        let (join, chosen) = b.create_block_with_params(&i32s(1));
        b.jump(header, &[zero, zero]);
        b.set_block(header);
        let more = b.icmp(CondCode::Slt, i[0], n);
        b.branch(more, a, exit, &[], &[]);
        b.set_block(a);
        let [one, two, ten, twenty, thirty] = [1, 2, 10, 20, 30].map(|k| b.iconst(k, Type::I32));
        let first = b.icmp(CondCode::Slt, x, one);
        b.branch(first, left, second, &[ten], &[]);
        b.set_block(second);
        let other = b.icmp(CondCode::Slt, x, two);
        b.branch(other, left, right, &[twenty], &[]);
        b.set_block(left);
        b.jump(join, &[p[0]]);
        b.set_block(right);
        b.jump(join, &[thirty]);
        b.set_block(join);
        let next = b.add(i[0], one);
        b.jump(header, &[next, chosen[0]]);
        b.set_block(exit);
        b.ret(Some(i[1]));
        let mut func = b.finalize().expect("a function");
        let mut egraph = func.egraph.take().expect("a graph");

        let loops = detect_loops(&func);
        let body = body_of(&func, &mut egraph, &loops[0]).expect("a body");
        let joined = egraph
            .block_param_class(join, 0)
            .expect("the join's parameter");
        // Reads the value for a given `x` through the selects.
        let value = |x: i64| {
            let mut c = joined;
            loop {
                c = body.joins.resolve(&egraph, c);
                if let Some((k, _)) = egraph.get_constant(c) {
                    return k;
                }
                let node = single_node(&egraph, c).expect("one form");
                assert_eq!(node.op, Op::Pure(PureOp::Select(CondCode::Slt)));
                let test = single_node(&egraph, node.children[0]).expect("one form");
                let (limit, _) = egraph.get_constant(test.children[1]).expect("a constant");
                c = node.children[if x < limit { 1 } else { 2 }];
            }
        };
        assert_eq!([0, 1, 2].map(value), [10, 20, 30]);
    }
}
