//! If-conversion: a branch whose arms only choose the value a join receives
//! becomes a jump that passes a `Select`.
//!
//! ```text
//! A: branch cc cond -> T, F        A: jump J(select(cc, cond, t, f))
//! T: jump J(t)               =>
//! F: jump J(f)
//! ```
//!
//! # What this pass decides and what it leaves
//!
//! It decides only that the choice is data rather than control. Which machine
//! form the `Select` takes -- a `cmov`, or branch-free arithmetic when both arms
//! are constants -- is the e-graph's to choose by extraction cost, like every
//! other pure value. So the pass runs before the rewrite, where the `Select` is
//! rewritten like everything else.
//!
//! # Why
//!
//! A branch that only picks a value costs a conditional jump, an unconditional
//! jump out of one arm, and a branch target, and when the condition is data
//! dependent it mispredicts. In a loop it also adds to the branches one 64-byte
//! line holds, which is what pushes a loop out of the op cache
//! (`emit::align::OC_BRANCHES_PER_LINE`): `live/state_machine.c`'s inner `if`s
//! are this shape and put ten branches in one line.
//!
//! # Which branches
//!
//! Each side of the branch is either an arm block that does nothing but jump to
//! the join, or the join itself (a triangle). An arm qualifies when:
//!
//! - its only predecessor is the branching block, so deleting it strands no
//!   other path;
//! - it has no parameters, since its jump could name them and they go with it;
//! - every argument it passes is free to compute in the branching block: a
//!   constant, a parameter, or the result of a load or call that has already
//!   run. Each is a value that exists before the branch, so making it
//!   unconditional computes nothing, and none can trap -- a division in an arm
//!   would divide on a path the program never took.
//!
//! The arguments must be integers; a float `Select` needs a parity-aware
//! `cmov` that isel does not have.
//!
//! The arms may also compute two cheap operations the branch would have skipped
//! (`SPECULATION_BUDGET`), but not for a value that steers -- one a branch
//! condition or a memory address is computed from, following block parameters
//! back through their incoming edges. The branch it would replace is one the
//! predictor runs ahead of; as a `cmov` over a computed value it is a data
//! dependence that every later iteration's exit test or load waits on.
//! `byte_copy`'s `i = 256` against `i + 1`, which ends a compare loop, and
//! `histogram`'s bucket index lost `+40%` and `+4.5%` cycles that way, where
//! `hash_mix`'s coin-flip counter, which steers nothing, won `-56%`. A choice
//! between values that exist already is taken whether it steers or not:
//! `state_machine`'s next state is three of those, and refusing them cost it
//! `4%`.
//!
//! Only a branch that stays can be steered. A bit-at-a-time CRC tests a bit of the
//! value the previous test chose, so each of its branches steers the next and none
//! is left once all convert. `keep_unsteering` therefore starts from every
//! candidate converted and drops the ones that steer what remains, until none does.
//!
//! # Arms that load
//!
//! Two arms may also each load one field of the same object, as a search tree's step
//! to its left or its right child does. Both loads then run on every path, ahead of
//! the `Select`. A load may fault where the program would not have run it, so each has
//! to be shown safe by the other: whichever way the branch goes the program runs one of
//! the two, and its [`Within`] says what else can be read at that moment. Both fields
//! have to fit in one cache line, so the second load brings in no line of its own.
//!
//! Such a choice is taken even when it steers. The walk waits for the comparison it
//! used to guess, but both children come with the key the comparison reads, so a guess
//! that is right saves two cycles a step, and one that is wrong costs over ten.
//!
//! Nested `if`s convert innermost first and stop there: an outer arm passes
//! the inner `Select`, which is a computation rather than a value that exists,
//! and it sits behind the inner join, which is a block of its own.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::EGraph;
use crate::egraph::enode::ENode;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp, TermArgs, Within};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;

use super::alias::split_offset;
use super::cfg::{block_id_to_idx, collect_block_roots, predecessor_indices};

/// Convert every qualifying branch. Returns whether anything changed.
pub(super) fn run_ifconv(func: &mut Function, egraph: &mut EGraph) -> bool {
    let id_to_idx = block_id_to_idx(func);
    let preds = predecessor_indices(func);
    // Arms belong to exactly one branching block (their only predecessor), and
    // a branching block is never an arm (an arm holds nothing but a jump), so
    // the conversions found here never overlap and can all be applied.
    let mut conversions: Vec<(usize, Conversion)> = Vec::new();
    for (a, block) in func.blocks.iter().enumerate() {
        if let Some(c) = find_conversion(func, egraph, &id_to_idx, &preds, a, block.ops.last()) {
            conversions.push((a, c));
        }
    }
    keep_unsteering(func, egraph, &mut conversions);
    if conversions.is_empty() {
        return false;
    }

    let mut dead: BTreeSet<BlockId> = BTreeSet::new();
    for (a, c) in conversions {
        let args: Vec<ClassId> = c
            .true_args
            .iter()
            .zip(&c.false_args)
            .map(|(&t, &f)| {
                if egraph.unionfind.find_immutable(t) == egraph.unionfind.find_immutable(f) {
                    t
                } else {
                    egraph.add_op(PureOp::Select(c.cc), &[c.flags, t, f])
                }
            })
            .collect();
        let ops = &mut func.blocks[a].ops;
        ops.pop().expect("a branch");
        if !c.loads.is_empty() {
            crate::trace::fired("ifconv-loads");
        }
        ops.extend(c.loads);
        ops.push(EffectfulOp::Jump {
            target: c.join,
            args: TermArgs::classes(args),
        });
        dead.extend(c.arms);
    }
    func.blocks.retain(|b| !dead.contains(&b.id));
    true
}

/// One branch to convert: the join both sides reach, what each side passes it,
/// and the arm blocks that go.
struct Conversion {
    cc: CondCode,
    flags: ClassId,
    join: BlockId,
    true_args: Vec<ClassId>,
    false_args: Vec<ClassId>,
    arms: Vec<BlockId>,
    /// The arms' loads, which run ahead of the choice.
    loads: Vec<EffectfulOp>,
    /// Whether it makes a computation unconditional that the branch could skip.
    speculates: bool,
}

impl Conversion {
    /// The join's parameters that become a `Select`: the two sides pass them
    /// different values.
    fn selected(&self, egraph: &EGraph) -> Vec<ClassId> {
        let differs =
            |t, f| egraph.unionfind.find_immutable(t) != egraph.unionfind.find_immutable(f);
        self.true_args
            .iter()
            .zip(&self.false_args)
            .enumerate()
            .filter(|&(_, (&t, &f))| differs(t, f))
            .filter_map(|(i, _)| egraph.block_param_class(self.join, i as u32))
            .collect()
    }
}

/// Drop every speculating conversion whose selected value steers a branch or an
/// address that is left once the others convert.
///
/// Dropping one leaves its branch in place, which can only add to what steers, so
/// this ends.
fn keep_unsteering(func: &Function, egraph: &EGraph, conversions: &mut Vec<(usize, Conversion)>) {
    loop {
        let steering = steering_classes(func, egraph, conversions);
        let before = conversions.len();
        conversions.retain(|(_, c)| {
            !c.speculates || !c.selected(egraph).iter().any(|p| steering.contains(p))
        });
        if conversions.len() == before {
            return;
        }
    }
}

/// Where one side of a branch goes, seen through an arm that does no more than load.
struct Side<'a> {
    join: BlockId,
    args: Vec<ClassId>,
    arm: Option<BlockId>,
    load: Option<&'a EffectfulOp>,
}

fn find_conversion(
    func: &Function,
    egraph: &mut EGraph,
    id_to_idx: &BTreeMap<BlockId, usize>,
    preds: &[super::cfg::BlockList],
    a: usize,
    terminator: Option<&EffectfulOp>,
) -> Option<Conversion> {
    let Some(EffectfulOp::Branch {
        cond,
        cc,
        bb_true,
        bb_false,
        true_args,
        false_args,
        ..
    }) = terminator
    else {
        return None;
    };
    if !is_integer_cc(*cc) {
        return None;
    }
    let side = |target: BlockId, args: &TermArgs| -> Side {
        let t = id_to_idx[&target];
        let block = &func.blocks[t];
        let (load, last) = match block.ops.as_slice() {
            [load @ EffectfulOp::Load { .. }, last] => (Some(load), last),
            [last] => (None, last),
            _ => (None, block.ops.last().expect("a block has a terminator")),
        };
        let only_forwards = block.ops.len() == 1 + usize::from(load.is_some())
            && preds[t][..] == [a]
            && block.param_types.is_empty();
        match last {
            EffectfulOp::Jump {
                target: join,
                args: arm_args,
            } if only_forwards => Side {
                join: *join,
                args: arm_args.class_ids().collect(),
                arm: Some(target),
                load,
            },
            _ => Side {
                join: target,
                args: args.class_ids().collect(),
                arm: None,
                load: None,
            },
        }
    };
    let t = side(*bb_true, true_args);
    let f = side(*bb_false, false_args);
    // A side that is the join itself takes no arm; with neither side an arm
    // there is nothing to remove, and the branch is a conditional on edges.
    if t.join != f.join || t.join == func.blocks[a].id || (t.arm.is_none() && f.arm.is_none()) {
        return None;
    }
    let loads = match (t.load, f.load) {
        (None, None) => Vec::new(),
        (Some(x), Some(y)) if each_allows_the_other(egraph, x, y) => vec![x.clone(), y.clone()],
        _ => return None,
    };
    // What runs on every path costs nothing to make unconditional: what the
    // branching block computes, and what both sides pass the join.
    let mut computed_anyway = reachable(egraph, &collect_block_roots(&func.blocks[a], egraph));
    let both = reachable(egraph, &t.args)
        .intersection(&reachable(egraph, &f.args))
        .copied()
        .collect::<Vec<_>>();
    computed_anyway.extend(both);
    let arm_args: Vec<ClassId> = [&t, &f]
        .into_iter()
        .filter(|s| s.arm.is_some())
        .flat_map(|s| s.args.iter().copied())
        .collect();
    let speculated = speculation_cost(egraph, &arm_args, &computed_anyway)?;
    if speculated > SPECULATION_BUDGET {
        return None;
    }
    if t.args
        .iter()
        .chain(&f.args)
        .any(|&c| !class_type(egraph, c).is_integer())
    {
        return None;
    }
    let flags = flags_of(egraph, cond.class());
    Some(Conversion {
        cc: *cc,
        flags,
        join: t.join,
        true_args: t.args,
        false_args: f.args,
        arms: t.arm.into_iter().chain(f.arm).collect(),
        loads,
        speculates: speculated > 0,
    })
}

/// Bytes a processor brings in together.
const CACHE_LINE: i64 = 64;

/// Whether where either of two loads runs, the other can too: each reads a part of an
/// object the other one lies in, and one cache line can hold both.
fn each_allows_the_other(egraph: &EGraph, x: &EffectfulOp, y: &EffectfulOp) -> bool {
    let (Some(x), Some(y)) = (ReadSpan::of(egraph, x), ReadSpan::of(egraph, y)) else {
        return false;
    };
    x.base == y.base
        && x.object.0 <= y.bytes.0
        && y.bytes.1 <= x.object.1
        && y.object.0 <= x.bytes.0
        && x.bytes.1 <= y.object.1
        && x.bytes.1.max(y.bytes.1) - x.bytes.0.min(y.bytes.0) <= CACHE_LINE
}

/// What a load reads and what it shows can be read, each as the first byte and the one
/// past the last, counted from `base`.
struct ReadSpan {
    base: ClassId,
    bytes: (i64, i64),
    object: (i64, i64),
}

impl ReadSpan {
    fn of(egraph: &EGraph, load: &EffectfulOp) -> Option<Self> {
        let EffectfulOp::Load {
            addr,
            ty,
            within: Some(Within { offset, size }),
            ..
        } = load
        else {
            return None;
        };
        let (base, at) = split_offset(addr.class(), egraph, 0)?;
        let object = at.checked_sub(i64::from(*offset))?;
        Some(ReadSpan {
            base,
            bytes: (at, at.checked_add(ty.byte_size()? as i64)?),
            object: (object, object.checked_add(i64::from(*size))?),
        })
    }
}

/// The most pure operations an arm may make unconditional.
///
/// Converting runs both arms' computations on every path, so the budget is what
/// a branch is worth when it predicts well against what it costs when it does
/// not. Measured on the 24 `live` kernels; see `docs/MEASURED.md`.
const SPECULATION_BUDGET: usize = 2;

/// How many operations computing `roots` unconditionally adds, or `None` when
/// one of them cannot be computed on a path that did not ask for it.
///
/// A value that already exists, or one the branching block computes anyway,
/// adds nothing. Anything else must be a pure integer operation that cannot
/// trap -- a division would divide on a path the program never took -- built
/// from values that qualify in turn, and costs one. A `Trunc` is free: it reads the low
/// part of the register the value is in.
fn speculation_cost(
    egraph: &EGraph,
    roots: &[ClassId],
    computed_anyway: &BTreeSet<ClassId>,
) -> Option<usize> {
    let mut added: BTreeSet<ClassId> = BTreeSet::new();
    let mut cost = 0;
    let mut stack: Vec<ClassId> = roots.to_vec();
    while let Some(class) = stack.pop() {
        if class == ClassId::NONE {
            continue;
        }
        let canon = egraph.unionfind.find_immutable(class);
        if computed_anyway.contains(&canon) || exists_already(egraph, canon) || !added.insert(canon)
        {
            continue;
        }
        let node = egraph
            .class(canon)
            .nodes
            .iter()
            .find(|n| speculable(egraph, n))?;
        cost += usize::from(!matches!(node.op, Op::Pure(PureOp::Trunc(_))));
        stack.extend(node.children.iter().copied());
    }
    Some(cost)
}

fn speculable(egraph: &EGraph, node: &ENode) -> bool {
    let Op::Pure(op) = &node.op else {
        return false;
    };
    !matches!(
        op,
        PureOp::SDiv | PureOp::UDiv | PureOp::SRem | PureOp::URem
    ) && node.children.iter().all(|&c| {
        c == ClassId::NONE || {
            let ty = class_type(egraph, c);
            ty.is_integer() || ty == Type::Flags
        }
    })
}

/// Every class a branch condition or a memory address is computed from, once the
/// branches of `conversions` are gone: the e-graph's children, and at a block parameter, what every incoming edge
/// passes it. A loop counter reaches its exit test only through the header's
/// parameter, which the e-graph does not link to the values that feed it. A
/// converted branch's condition is one more value its selected parameters are
/// computed from.
fn steering_classes(
    func: &Function,
    egraph: &EGraph,
    conversions: &[(usize, Conversion)],
) -> BTreeSet<ClassId> {
    let converted: BTreeMap<usize, &Conversion> =
        conversions.iter().map(|(a, c)| (*a, c)).collect();
    let mut incoming: BTreeMap<ClassId, Vec<ClassId>> = BTreeMap::new();
    let mut roots: Vec<ClassId> = Vec::new();
    for (b, block) in func.blocks.iter().enumerate() {
        for op in &block.ops {
            match op {
                EffectfulOp::Branch { cond, .. } => match converted.get(&b) {
                    Some(c) => {
                        for p in c.selected(egraph) {
                            incoming.entry(p).or_default().push(cond.class());
                        }
                    }
                    None => roots.push(cond.class()),
                },
                EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } => {
                    roots.push(addr.class());
                }
                EffectfulOp::Switch { index, .. } => roots.push(index.class()),
                EffectfulOp::Sync { op, args, .. } if op.has_address() => {
                    roots.extend(args.first().map(EffOperand::class));
                }
                _ => {}
            }
            for (target, args) in super::barrier::terminator_edges(op) {
                for (i, arg) in args.class_ids().enumerate() {
                    if let Some(p) = egraph.block_param_class(target, i as u32) {
                        incoming.entry(p).or_default().push(arg);
                    }
                }
            }
        }
    }

    let mut seen = BTreeSet::new();
    let mut stack = roots;
    while let Some(class) = stack.pop() {
        if class == ClassId::NONE {
            continue;
        }
        let class = egraph.unionfind.find_immutable(class);
        if !seen.insert(class) {
            continue;
        }
        stack.extend(
            egraph
                .class(class)
                .nodes
                .iter()
                .flat_map(|n| n.children.iter().copied()),
        );
        if let Some(args) = incoming.get(&class) {
            stack.extend(args.iter().copied());
        }
    }
    seen
}

/// Every class `roots` are built from, themselves included.
pub(super) fn reachable(egraph: &EGraph, roots: &[ClassId]) -> BTreeSet<ClassId> {
    let mut seen = BTreeSet::new();
    let mut stack: Vec<ClassId> = roots.to_vec();
    while let Some(class) = stack.pop() {
        if class == ClassId::NONE {
            continue;
        }
        let canon = egraph.unionfind.find_immutable(class);
        if seen.insert(canon) {
            stack.extend(
                egraph
                    .class(canon)
                    .nodes
                    .iter()
                    .flat_map(|n| n.children.iter().copied()),
            );
        }
    }
    seen
}

/// A value that exists before the branch runs: making it unconditional
/// computes nothing and cannot trap.
fn exists_already(egraph: &EGraph, class: ClassId) -> bool {
    let canon = egraph.unionfind.find_immutable(class);
    egraph.class(canon).nodes.iter().any(|n| {
        matches!(
            n.op,
            Op::Pure(PureOp::Iconst(..) | PureOp::Param(..) | PureOp::BlockParam(..))
                | Op::Pseudo(
                    PseudoOp::LoadResult(..)
                        | PseudoOp::CallResult(..)
                        | PseudoOp::SecondResult(..)
                )
        )
    })
}

fn class_type(egraph: &EGraph, class: ClassId) -> Type {
    egraph
        .class(egraph.unionfind.find_immutable(class))
        .ty
        .clone()
}

/// The condition codes a `cmov` can test in one instruction.
fn is_integer_cc(cc: CondCode) -> bool {
    !matches!(
        cc,
        CondCode::Parity | CondCode::NotParity | CondCode::OrdEq | CondCode::UnordNe
    )
}

/// The flags a branch on `cond` tests. A comparison already is one; a bare
/// integer is the truthiness test `cond != 0`, which the builder gives the
/// branch's `Ne`.
pub(super) fn flags_of(egraph: &mut EGraph, cond: ClassId) -> ClassId {
    let ty = class_type(egraph, cond);
    if ty == Type::Flags {
        return cond;
    }
    let zero = egraph.add_op(PureOp::Iconst(0, ty), &[]);
    egraph.add_op(PureOp::Icmp(CondCode::Ne), &[cond, zero])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::{FunctionBuilder, Value};

    /// `entry: branch (p0 > 0) -> T, F; T: jump J(t); F: jump J(f); J(x): ret x`,
    /// with `t` and `f` built inside their arms by the closures.
    fn diamond(
        t: impl FnOnce(&mut FunctionBuilder, Value) -> Value,
        f: impl FnOnce(&mut FunctionBuilder, Value) -> Value,
    ) -> (Function, EGraph) {
        let mut b = FunctionBuilder::new("d", &[Type::I64, Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let zero = b.iconst(0, Type::I64);
        let cond = b.icmp(CondCode::Sgt, p[0], zero);
        let bt = b.create_block();
        let bf = b.create_block();
        let (bj, x) = b.create_block_with_params(&[Type::I64]);
        b.branch(cond, bt, bf, &[], &[]);
        b.set_block(bt);
        let tv = t(&mut b, p[1]);
        b.jump(bj, &[tv]);
        b.set_block(bf);
        let fv = f(&mut b, p[1]);
        b.jump(bj, &[fv]);
        b.set_block(bj);
        b.ret(Some(x[0]));
        let mut func = b.finalize().expect("diamond");
        let egraph = func.egraph.take().expect("builder attaches an e-graph");
        (func, egraph)
    }

    fn entry_jump_args(func: &Function) -> Option<Vec<ClassId>> {
        match func.blocks[0].ops.last() {
            Some(EffectfulOp::Jump { args, .. }) => Some(args.class_ids().collect()),
            _ => None,
        }
    }

    fn is_select(egraph: &EGraph, class: ClassId) -> bool {
        let canon = egraph.unionfind.find_immutable(class);
        egraph
            .class(canon)
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Pure(PureOp::Select(_))))
    }

    #[test]
    fn a_diamond_of_constants_becomes_a_select() {
        let (mut func, mut egraph) =
            diamond(|b, _| b.iconst(1, Type::I64), |b, _| b.iconst(2, Type::I64));
        assert!(run_ifconv(&mut func, &mut egraph));
        assert_eq!(func.blocks.len(), 2, "both arms are gone");
        let args = entry_jump_args(&func).expect("the branch is a jump");
        assert!(is_select(&egraph, args[0]));
    }

    #[test]
    fn a_parameter_is_free_to_speculate() {
        let (mut func, mut egraph) = diamond(|_, p| p, |b, _| b.iconst(7, Type::I64));
        assert!(run_ifconv(&mut func, &mut egraph));
    }

    #[test]
    fn an_arm_that_computes_stays_a_branch() {
        // A division would run on the path the program never took.
        let (mut func, mut egraph) = diamond(
            |b, p| {
                let three = b.iconst(3, Type::I64);
                b.sdiv(p, three)
            },
            |b, _| b.iconst(2, Type::I64),
        );
        assert!(!run_ifconv(&mut func, &mut egraph));
        assert_eq!(func.blocks.len(), 4);
    }

    #[test]
    fn an_arm_with_a_store_stays_a_branch() {
        let (mut func, mut egraph) = diamond(
            |b, p| {
                b.store(p, p);
                b.iconst(1, Type::I64)
            },
            |b, _| b.iconst(2, Type::I64),
        );
        assert!(!run_ifconv(&mut func, &mut egraph));
    }

    #[test]
    fn a_triangle_becomes_a_select() {
        // entry: branch (p0 > 0) -> T, J(p1); T: jump J(5)
        let mut b = FunctionBuilder::new("t", &[Type::I64, Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let zero = b.iconst(0, Type::I64);
        let cond = b.icmp(CondCode::Sgt, p[0], zero);
        let bt = b.create_block();
        let (bj, x) = b.create_block_with_params(&[Type::I64]);
        b.branch(cond, bt, bj, &[], &[p[1]]);
        b.set_block(bt);
        let five = b.iconst(5, Type::I64);
        b.jump(bj, &[five]);
        b.set_block(bj);
        b.ret(Some(x[0]));
        let mut func = b.finalize().expect("triangle");
        let mut egraph = func.egraph.take().expect("builder attaches an e-graph");

        assert!(run_ifconv(&mut func, &mut egraph));
        assert_eq!(func.blocks.len(), 2);
        let args = entry_jump_args(&func).expect("the branch is a jump");
        assert!(is_select(&egraph, args[0]));
    }

    #[test]
    fn an_arm_another_block_reaches_stays() {
        // T is also the loop's back-edge target from J, so deleting it would
        // strand J's edge.
        let mut b = FunctionBuilder::new("s", &[Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let zero = b.iconst(0, Type::I64);
        let cond = b.icmp(CondCode::Sgt, p[0], zero);
        let bt = b.create_block();
        let bf = b.create_block();
        let (bj, x) = b.create_block_with_params(&[Type::I64]);
        b.branch(cond, bt, bf, &[], &[]);
        b.set_block(bt);
        let one = b.iconst(1, Type::I64);
        b.jump(bj, &[one]);
        b.set_block(bf);
        let two = b.iconst(2, Type::I64);
        b.jump(bj, &[two]);
        b.set_block(bj);
        let again = b.icmp(CondCode::Slt, x[0], zero);
        let exit = b.create_block();
        b.branch(again, bt, exit, &[], &[]);
        b.set_block(exit);
        b.ret(Some(x[0]));
        let mut func = b.finalize().expect("shared arm");
        let mut egraph = func.egraph.take().expect("builder attaches an e-graph");

        assert!(!run_ifconv(&mut func, &mut egraph));
    }

    /// A diamond whose arms each load eight bytes: the true one at `t` from the pointer
    /// parameter and the false one at `f`, each saying what it is a part of.
    fn loading_diamond(t: (i64, Option<Within>), f: (i64, Option<Within>)) -> (Function, EGraph) {
        let arm = |(at, within): (i64, Option<Within>)| {
            move |b: &mut FunctionBuilder, p: Value| {
                let addr = b.offset(p, at);
                match within {
                    Some(within) => b.load_within(addr, Type::I64, within),
                    None => b.load(addr, Type::I64),
                }
            }
        };
        diamond(arm(t), arm(f))
    }

    fn part(offset: u32, size: u32) -> Option<Within> {
        Some(Within { offset, size })
    }

    #[test]
    fn two_fields_of_one_object_are_both_loaded() {
        let (mut func, mut egraph) = loading_diamond((8, part(8, 24)), (16, part(16, 24)));
        assert!(run_ifconv(&mut func, &mut egraph));
        assert_eq!(func.blocks.len(), 2);
        let loads = func.blocks[0].ops.iter();
        let loads = loads.filter(|op| matches!(op, EffectfulOp::Load { .. }));
        assert_eq!(loads.count(), 2);
    }

    #[test]
    fn a_load_nothing_shows_safe_stays_in_its_arm() {
        for (t, f) in [
            // Neither says what it is a part of, or only one does.
            ((8, None), (16, None)),
            ((8, part(8, 24)), (16, None)),
            // The second lies outside the first's object, before it or after it.
            ((8, part(8, 16)), (16, part(16, 24))),
            ((8, part(0, 24)), (0, part(0, 32))),
            // Both can be read, but no cache line holds the two.
            ((0, part(0, 128)), (64, part(64, 128))),
        ] {
            let (mut func, mut egraph) = loading_diamond(t, f);
            assert!(!run_ifconv(&mut func, &mut egraph), "{t:?} {f:?}");
        }
    }

    #[test]
    fn a_load_against_a_value_stays_in_its_arm() {
        let load = |b: &mut FunctionBuilder, p: Value| {
            b.load_within(p, Type::I64, Within { offset: 0, size: 8 })
        };
        let (mut func, mut egraph) = diamond(load, |_, p| p);
        assert!(!run_ifconv(&mut func, &mut egraph));
    }
}
