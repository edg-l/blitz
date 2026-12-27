use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use smallvec::SmallVec;

use crate::compile::program_point::ProgramPoint;
use crate::egraph::EGraph;
use crate::egraph::extract::{ClassVRegMap, VReg};
use crate::ir::effectful::{
    BlockId, EffOperand, EffectfulOp, FoldedAddr, FoldedBase, TermArg, TermArgs,
};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PureOp};
use crate::regalloc::interference::division_results;
use crate::schedule::scheduler::ScheduledInst;
use crate::trace;

use super::barrier::terminator_edges_mut;
use super::linearize::{AddrFold, FoldBase};

// ── RPO helpers ───────────────────────────────────────────────────────────────

/// Returns the index in `func.blocks` of the block with id `id`, or `None` where there is
/// none.
///
/// Ids rise and new blocks go last, so the blocks are in the order of their ids unless a
/// pass has moved them. Only then is every block looked at.
pub(crate) fn find_block(func: &Function, id: BlockId) -> Option<usize> {
    let in_order = func.blocks.binary_search_by_key(&id, |b| b.id).ok();
    in_order.or_else(|| func.blocks.iter().position(|b| b.id == id))
}

/// Returns the index in `func.blocks` of the block with id `id`, which has to be there.
pub(crate) fn block_index(func: &Function, id: BlockId) -> usize {
    find_block(func, id).unwrap_or_else(|| panic!("'{}' has no block {id}", func.name))
}

/// Maps each block's `BlockId` to its index in `func.blocks`.
///
/// A terminator names its successors by `BlockId`; the schedules, the liveness
/// sets and every helper here are keyed on the index.
pub(crate) fn block_id_to_idx(func: &Function) -> BTreeMap<BlockId, usize> {
    func.blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect()
}

/// The blocks at the other end of one block's edges. Every pass over the CFG builds a list
/// of these per block, and two is as many as nearly every block has.
pub(crate) type BlockList = SmallVec<[usize; 2]>;

/// The successor `BlockId`s a terminator names, in its own order: a `Jump`'s
/// target, or a `Branch`'s true target then its false target.
///
/// A block with no terminator has no successors.
pub(crate) fn successor_ids(terminator: Option<&EffectfulOp>) -> SmallVec<[BlockId; 2]> {
    terminator.map_or_else(SmallVec::new, |term| {
        super::barrier::terminator_edges(term)
            .into_iter()
            .map(|(target, _)| target)
            .collect()
    })
}

/// The successor block indices of each block, in terminator order.
///
/// A target that names no block in this function is dropped, which is what every
/// caller wants: the CFG passes are index-keyed and cannot represent it.
pub(crate) fn successor_indices(func: &Function) -> Vec<BlockList> {
    let ids = func.blocks.iter().map(|b| b.id as usize + 1).max();
    let mut index: Vec<Option<usize>> = vec![None; ids.unwrap_or(0)];
    for (i, block) in func.blocks.iter().enumerate() {
        index[block.id as usize] = Some(i);
    }
    func.blocks
        .iter()
        .map(|block| {
            successor_ids(block.ops.last())
                .into_iter()
                .filter_map(|target| *index.get(target as usize)?)
                .collect()
        })
        .collect()
}

/// The predecessor block indices of each block, each list in block order.
///
/// A block reached twice by one predecessor -- both arms of a `Branch` -- appears
/// twice, so a list's length is the block's in-edge count.
pub(crate) fn predecessor_indices(func: &Function) -> Vec<BlockList> {
    let mut preds = vec![BlockList::new(); func.blocks.len()];
    for (src_idx, succs) in successor_indices(func).into_iter().enumerate() {
        for succ_idx in succs {
            preds[succ_idx].push(src_idx);
        }
    }
    preds
}

/// Compute a reverse post-order traversal of the CFG starting from block 0.
///
/// Returns a `Vec<usize>` of block *indices* into `func.blocks` (not block IDs)
/// in RPO order. RPO ensures:
///   - Loop headers come before loop bodies.
///   - Fallthrough targets tend to be adjacent, reducing unnecessary jumps.
pub(super) fn compute_rpo(func: &Function) -> Vec<usize> {
    if func.blocks.is_empty() {
        return vec![];
    }

    let n = func.blocks.len();
    let successors = successor_indices(func);

    // Iterative DFS post-order, then reverse.
    let mut post_order: Vec<usize> = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    // Stack holds (block_index, child_iterator_index).
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;

    while let Some((node, child_idx)) = stack.last_mut() {
        let node = *node;
        if *child_idx < successors[node].len() {
            let next_child = successors[node][*child_idx];
            *child_idx += 1;
            if !visited[next_child] {
                visited[next_child] = true;
                stack.push((next_child, 0));
            }
        } else {
            post_order.push(node);
            stack.pop();
        }
    }

    post_order.reverse();
    let mut rpo = post_order;

    // Any blocks not reachable from block 0 go at the end, in index order, after
    // the reverse so that the entry stays first: `compute_idom` roots the
    // dominator tree at `rpo[0]` while `DomOrder` roots its numbering at block 0,
    // and the two must be the same block.
    for (i, &was_visited) in visited.iter().enumerate() {
        if !was_visited {
            rpo.push(i);
        }
    }

    rpo
}

/// The blocks marked rare and those only rare ones lead to.
pub(super) fn rare_blocks(func: &Function) -> Vec<bool> {
    let mut rare: Vec<bool> = func.blocks.iter().map(|block| block.rare).collect();
    if rare.contains(&true) {
        let preds = predecessor_indices(func);
        for &b in &compute_rpo(func)[1..] {
            rare[b] |= !preds[b].is_empty() && preds[b].iter().all(|&p| rare[p]);
        }
    }
    rare[0] = false;
    rare
}

/// The order blocks are laid out in memory.
///
/// **RPO is a dominance order and says nothing about what should follow a block
/// in memory.** Its DFS finishes a branch's second successor first, so the
/// reversal puts the first successor last -- for a loop header
/// `branch cond body exit`, everything reachable from `exit` lands between the
/// header and the body. The header's conditional is then a *taken* forward
/// branch and the back edge a *taken* backward jump: two taken branches an
/// iteration, where a body laid directly after its header costs one, and most
/// cores retire at most one taken branch per cycle.
///
/// The order is a greedy trace. From each block it continues to the unvisited
/// successor with the greatest [`block_loop_depths`] depth, breaking ties by
/// RPO position. A loop body is deeper than the loop's exit, so the body
/// follows the header and the exit is picked up once the trace ends at the back
/// edge. **The depth has to be the dominator-tree answer for that to hold** --
/// a preference is all this needs, but a preference that is wrong on a nested
/// loop puts the header's conditional back on the taken side, which is the
/// whole of what this ordering exists to avoid.
///
/// A trace that dies resumes from the first unvisited block in RPO **unless a
/// successor it passed over is strictly deeper**, in which case the deepest
/// such block goes first, most recently passed over breaking the tie. Depth is
/// the whole of the reason to leave RPO: on a nested loop the function's exit
/// is earlier in RPO than the outer latch, so RPO resumption lays the return
/// between the inner loop and the outer latch and turns both the inner loop's
/// exit branch and the outer back edge into jumps over it. At equal depth RPO
/// is the better answer and keeps it -- the arms of an `if`/`else` chain in one
/// loop body are all the same depth, and resuming from the most recent one
/// reverses them against the order their branches were laid out to expect.
///
/// The entry block stays first, since it seeds the first trace and is first in
/// RPO. Blocks no path reaches are last, for the same reason.
///
/// Rare blocks come behind the others, so the bytes that run are fetched together. No trace
/// goes from a common block into a rare one.
pub(super) fn block_layout_order(func: &Function) -> Vec<usize> {
    let n = func.blocks.len();
    if n == 0 {
        return vec![];
    }
    let mut rpo = compute_rpo(func);
    let rare = rare_blocks(func);
    if rare.contains(&true) {
        trace::fired("rare-code-last");
        rpo.sort_by_key(|&b| rare[b]);
    }
    let mut rpo_pos = vec![usize::MAX; n];
    for (pos, &b) in rpo.iter().enumerate() {
        rpo_pos[b] = pos;
    }
    let depths = block_loop_depths(func);
    let succ = successor_indices(func);

    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    // Successors a trace passed over, ordered by depth and then by how recently
    // the trace reached them. Entries are stale once their block is placed.
    let mut passed_over: BinaryHeap<(u32, usize, usize)> = BinaryHeap::new();
    let mut reached = 0;
    let mut rpo_cursor = 0;

    while order.len() < n {
        while visited[rpo[rpo_cursor]] {
            rpo_cursor += 1;
        }
        let in_rpo = rpo[rpo_cursor];

        while passed_over.peek().is_some_and(|&(_, _, b)| visited[b]) {
            passed_over.pop();
        }
        let mut block = match passed_over.peek() {
            Some(&(depth, _, b)) if depth > depths[in_rpo] => {
                passed_over.pop();
                b
            }
            _ => in_rpo,
        };

        loop {
            visited[block] = true;
            order.push(block);
            let mut candidates: Vec<usize> = succ[block]
                .iter()
                .copied()
                .filter(|&s| !visited[s] && rare[s] == rare[block])
                .collect();
            candidates.sort_by_key(|&s| (depths[s], std::cmp::Reverse(rpo_pos[s])));
            match candidates.pop() {
                Some(next) => {
                    for s in candidates {
                        reached += 1;
                        passed_over.push((depths[s], reached, s));
                    }
                    block = next;
                }
                None => break,
            }
        }
    }
    order
}

/// Compute the immediate dominator for each block using the Cooper-Harvey-Kennedy
/// algorithm on RPO order.
pub(super) fn compute_idom(func: &Function, rpo: &[usize]) -> Vec<Option<usize>> {
    let n = func.blocks.len();
    if n == 0 {
        return vec![];
    }

    let preds = predecessor_indices(func);

    let mut rpo_idx = vec![0usize; n];
    for (pos, &block) in rpo.iter().enumerate() {
        rpo_idx[block] = pos;
    }

    let mut idom: Vec<Option<usize>> = vec![None; n];
    let entry = rpo[0];
    idom[entry] = Some(entry);

    let intersect = |mut a: usize, mut b: usize, idom: &[Option<usize>]| -> usize {
        while a != b {
            while rpo_idx[a] > rpo_idx[b] {
                a = idom[a].unwrap();
            }
            while rpo_idx[b] > rpo_idx[a] {
                b = idom[b].unwrap();
            }
        }
        a
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo[1..] {
            let mut new_idom: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(cur, p, &idom),
                    });
                }
            }
            if new_idom != idom[b] {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    idom[entry] = None;
    idom
}

/// Check if block `a` dominates block `b` using the idom tree.
/// Dominance as two integer comparisons, for the callers that ask it a great
/// many times.
///
/// [`dominates`] walks `b`'s immediate-dominator chain, which is fine once and
/// quadratic when a pass asks it for every (block, value) pair -- linearization
/// does, and on a 3763-block function that walk was most of the compile. A
/// depth-first numbering of the dominator tree answers the same question in
/// constant time: `a` dominates `b` exactly when `b`'s entry number lies inside
/// `a`'s entry/exit interval.
///
/// Blocks the entry cannot reach are in no dominator tree and get an empty
/// interval, so nothing dominates them and they dominate nothing but themselves
/// -- which is what the chain walk answers for them too.
pub(super) struct DomOrder {
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl DomOrder {
    pub(super) fn new(idom: &[Option<usize>]) -> Self {
        let n = idom.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (b, &parent) in idom.iter().enumerate() {
            if let Some(p) = parent
                && p != b
            {
                children[p].push(b);
            }
        }
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        let mut clock = 1u32;
        // Explicit stack: a dominator tree can be as deep as the function has
        // blocks, and recursion would overflow on the shapes this exists for.
        let mut stack: Vec<(usize, usize)> = Vec::new();
        if n > 0 {
            tin[0] = clock;
            clock += 1;
            stack.push((0, 0));
        }
        while let Some((node, next)) = stack.pop() {
            if next < children[node].len() {
                stack.push((node, next + 1));
                let child = children[node][next];
                tin[child] = clock;
                clock += 1;
                stack.push((child, 0));
            } else {
                tout[node] = clock;
                clock += 1;
            }
        }
        DomOrder { tin, tout }
    }

    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        if a == b {
            return true;
        }
        if self.tin[a] == 0 || self.tin[b] == 0 {
            return false;
        }
        self.tin[a] < self.tin[b] && self.tout[b] < self.tout[a]
    }
}

pub(super) fn dominates(a: usize, b: usize, idom: &[Option<usize>]) -> bool {
    if a == b {
        return true;
    }
    let mut cur = b;
    while let Some(parent) = idom[cur] {
        if parent == a {
            return true;
        }
        cur = parent;
    }
    false
}

// ── Internal helpers ──────────────────────────────────────────────────────────

/// Collect all ClassIds that are roots for extraction (used by effectful ops).
fn push_block_class_ids(block: &BasicBlock, out: &mut Vec<ClassId>) {
    for op in &block.ops {
        op.for_each_class_id(|c| out.push(c));
    }
}

pub(super) fn collect_roots(func: &Function, egraph: &EGraph) -> Vec<ClassId> {
    let mut roots = Vec::new();
    for block in &func.blocks {
        push_block_class_ids(block, &mut roots);
    }
    for r in &mut roots {
        *r = egraph.unionfind.find_immutable(*r);
    }
    roots.sort_by_key(|c| c.0);
    roots.dedup();
    roots
}

// ── Multi-block helpers ───────────────────────────────────────────────────────

/// Collect canonical ClassIds referenced by a single block's effectful ops.
pub(super) fn collect_block_roots(block: &BasicBlock, egraph: &EGraph) -> Vec<ClassId> {
    let mut roots = Vec::new();
    push_block_class_ids(block, &mut roots);
    for r in &mut roots {
        *r = egraph.unionfind.find_immutable(*r);
    }
    roots.sort_by_key(|c| c.0);
    roots.dedup();
    roots
}

/// Commit linearization's choice of VReg for every block argument into the CFG.
///
/// Each `Jump`/`Branch` argument list goes from [`TermArgs::Classes`] to
/// [`TermArgs::Committed`]. After this, "which register carries this argument" is a
/// fact the CFG states rather than a question every later pass answers against a
/// position-keyed map.
///
/// Resolved through the *block's own* snapshot, not the function-wide map: a
/// class re-emitted per block has one VReg per block, and the function-wide map
/// holds whichever block restored it last.
///
/// The overrides answer ahead of the snapshot in two cases:
///
/// - a parameter of this block whose VReg linearization minted fresh, which the
///   snapshot predates -- it names the non-dominating earlier block's VReg for
///   that class instead;
/// - a back edge whose argument *is* the target's parameter. That emits a
///   self-copy: the parameter is the value's storage for the whole loop and the
///   latch has no VReg of its own for it.
///
/// The override and the snapshot agree on every test program, because every
/// segment is still full-range here. The overrides stay because no proof says
/// the two must agree.
///
/// Must run after extraction and DCE2, and before the splitter -- the splitter's
/// operand rewriting is what makes a pressure decision stick, and it works on
/// the schedules, which are built from what this writes.
#[allow(clippy::too_many_arguments)]
pub(super) fn commit_terminator_arg_vregs(
    func: &mut Function,
    egraph: &EGraph,
    class_to_vreg: &ClassVRegMap,
    block_snapshots: &[ClassVRegMap],
    block_param_map: &BTreeMap<(BlockId, u32), ClassId>,
    rpo_pos: &[usize],
) -> Result<(), String> {
    let id_to_idx = block_id_to_idx(func);
    let func_blocks = &func.blocks;

    let overrides: Vec<BTreeMap<ClassId, VReg>> = func_blocks
        .iter()
        .enumerate()
        .map(|(block_idx, block)| {
            let mut overrides: BTreeMap<ClassId, VReg> = (0..block.param_types.len() as u32)
                .filter_map(|pidx| {
                    let vreg = block.param_vreg(pidx)?;
                    let cid = block_param_map.get(&(block.id, pidx))?;
                    Some((egraph.unionfind.find_immutable(*cid), vreg))
                })
                .collect();
            let Some(term) = block.ops.last() else {
                return overrides;
            };
            for (target, args) in super::barrier::terminator_edges(term) {
                let Some(&target_idx) = id_to_idx.get(&target) else {
                    continue;
                };
                if rpo_pos[block_idx] < rpo_pos[target_idx] {
                    continue; // Forward edge: the argument's own VReg is right.
                }
                for (pidx, &arg_cid) in args.expect_classes().iter().enumerate() {
                    let Some(&param_cid) = block_param_map.get(&(target, pidx as u32)) else {
                        continue;
                    };
                    let canon_param = egraph.unionfind.find_immutable(param_cid);
                    if egraph.unionfind.find_immutable(arg_cid) != canon_param {
                        continue;
                    }
                    let param_vreg =
                        func_blocks[target_idx].param_vreg(pidx as u32).or_else(|| {
                            class_to_vreg.lookup(canon_param, ProgramPoint::block_entry(target_idx))
                        });
                    if let Some(v) = param_vreg {
                        overrides.insert(canon_param, v);
                    }
                }
            }
            overrides
        })
        .collect();

    for (block_idx, block) in func.blocks.iter_mut().enumerate() {
        let snapshot = &block_snapshots[block_idx];
        let exit_point = ProgramPoint::block_exit(block_idx);
        let overrides = &overrides[block_idx];
        let Some(term) = block.ops.last_mut() else {
            continue;
        };
        for (_, args) in super::barrier::terminator_edges_mut(term) {
            let mut committed: Vec<TermArg> = Vec::with_capacity(args.len());
            for (arg_idx, &cid) in args.expect_classes().iter().enumerate() {
                let canon = egraph.unionfind.find_immutable(cid);
                // An argument with no VReg at the block exit has nothing for the
                // copy to read, wherever the question is asked. Reporting it here
                // names the argument.
                let vreg = overrides
                    .get(&canon)
                    .copied()
                    .or_else(|| snapshot.lookup(canon, exit_point))
                    .ok_or_else(|| {
                        format!(
                            "block {block_idx}: argument {arg_idx} class {canon:?} \
                             has no VReg at block exit"
                        )
                    })?;
                if crate::trace::is_enabled("phi") {
                    tracing::debug!(
                        target: "blitz::phi",
                        "[b{block_idx}] argument {arg_idx} {canon:?} -> {vreg:?} via {}",
                        if overrides.contains_key(&canon) {
                            "OVERRIDE"
                        } else {
                            "snapshot"
                        },
                    );
                }
                committed.push(TermArg { class: canon, vreg });
            }
            *args = TermArgs::Committed(committed);
        }
        // A `Ret`'s value is not a block argument, but it is resolved with the
        // same two answers in the same order: a parameter of this block whose
        // VReg linearization minted fresh is not in the snapshot, which predates
        // it. A block that ends in a `Ret` or a `Switch` passes no arguments on, so
        // the back-edge half of `overrides` is empty for it and this sees the
        // fresh-parameter half alone. The index of a `Switch` is read the same way.
        let read = match term {
            EffectfulOp::Ret { vals, .. } => vals.as_mut_slice(),
            EffectfulOp::Switch { index, .. } => std::slice::from_mut(index),
            _ => &mut [],
        };
        for val in read {
            let canon = egraph.unionfind.find_immutable(val.class());
            let vreg = overrides
                .get(&canon)
                .copied()
                .or_else(|| snapshot.lookup(canon, exit_point))
                .ok_or_else(|| {
                    format!(
                        "block {block_idx}: {canon:?}, which its terminator reads, has no VReg at block exit"
                    )
                })?;
            *val = EffOperand::Committed { class: canon, vreg };
        }
    }
    Ok(())
}

/// Commit linearization's choice of VReg for everything a non-terminator
/// effectful op reads or defines, and for a `Branch`'s condition.
///
/// A `Ret`'s value is committed by [`commit_terminator_arg_vregs`] instead,
/// which already holds the parameter overrides its resolution needs.
///
/// The sibling of [`commit_terminator_arg_vregs`], and the same move for the
/// same reason: the address a `Load` reads is a register in a block, while the
/// CFG named it by `ClassId`, which is an expression and has no position.
/// Committing here leaves `populate_effectful_operands` and
/// `add_call_precolors_for_block` copying the answer instead of each resolving
/// it for itself -- which they did through different maps at different points.
///
/// The results are here too, and they are *defs*: the VReg a `Load` writes is
/// the `dst` of the barrier instruction linearization emitted for it, which is
/// the same VReg its class resolves to in that block. Committing it is what lets
/// a consumer find the barrier instruction without asking the map which VReg
/// carries the result.
///
/// Resolved through the *block's own* snapshot, since a class re-emitted per
/// block has one VReg per block and the function-wide map holds whichever block
/// restored it last. Every segment linearization makes is full-range, so the
/// point inside the block cannot distinguish two answers -- the block is what
/// selects, and the point is asked for only because `lookup` takes one.
///
/// An operand with no VReg is an error naming the op, not a skip: the barrier's
/// role operands are positional, so an operand silently dropped there takes a
/// `Store`'s value for its address.
pub(super) fn commit_effectful_vregs(
    func: &mut Function,
    egraph: &EGraph,
    block_snapshots: &[ClassVRegMap],
    folded_addrs: &[BTreeMap<ClassId, AddrFold>],
) -> Result<(), String> {
    for (block_idx, block) in func.blocks.iter_mut().enumerate() {
        let snapshot = &block_snapshots[block_idx];
        let point = ProgramPoint::block_exit(block_idx);
        let lookup = |class: ClassId, what: &str, op_idx: usize| {
            snapshot.lookup(class, point).ok_or_else(|| {
                format!(
                    "block {block_idx}, effectful op {op_idx}: {what} class {class:?} \
                     has no VReg in that block"
                )
            })
        };
        for (op_idx, op) in block.ops.iter_mut().enumerate() {
            // A folded address commits as its components, which is what the
            // block emitted in its place.
            if let EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } = op {
                let canon = egraph.unionfind.find_immutable(addr.class());
                if let Some(fold) = folded_addrs[block_idx].get(&canon) {
                    let base = match fold.base {
                        FoldBase::Class(c) => {
                            FoldedBase::Reg(lookup(c, "folded address base", op_idx)?)
                        }
                        FoldBase::StackSlot(slot) => FoldedBase::StackSlot(slot),
                    };
                    let index = fold
                        .index
                        .map(|c| lookup(c, "folded address index", op_idx))
                        .transpose()?;
                    *addr = EffOperand::Folded(FoldedAddr {
                        class: canon,
                        base,
                        index,
                        scale: fold.scale,
                        disp: fold.disp,
                    });
                }
            }
            let roles: Vec<(String, &mut EffOperand)> = match op {
                EffectfulOp::Load { addr, result, .. } => vec![
                    ("Load address".to_string(), addr),
                    ("Load result".to_string(), result),
                ],
                EffectfulOp::Store { addr, val, .. } => {
                    vec![
                        ("Store address".to_string(), addr),
                        ("Store value".to_string(), val),
                    ]
                }
                EffectfulOp::Sync {
                    op, args, result, ..
                } => args
                    .iter_mut()
                    .enumerate()
                    .map(|(i, arg)| (format!("{op:?} operand {i}"), arg))
                    .chain(result.iter_mut().map(|r| (format!("{op:?} result"), r)))
                    .collect(),
                EffectfulOp::Call {
                    callee,
                    args,
                    results,
                    ..
                } => args
                    .iter_mut()
                    .enumerate()
                    .map(|(i, arg)| (format!("Call argument {i}"), arg))
                    .chain(
                        callee
                            .value_mut()
                            .map(|address| ("Call address".to_string(), address)),
                    )
                    .chain(
                        results
                            .iter_mut()
                            .enumerate()
                            .map(|(i, r)| (format!("Call result {i}"), r)),
                    )
                    .collect(),
                EffectfulOp::Branch { cond, .. } => {
                    vec![("Branch condition".to_string(), cond)]
                }
                _ => continue,
            };
            for (what, operand) in roles {
                if let EffOperand::Folded(f) = operand
                    && folded_addrs[block_idx]
                        .contains_key(&egraph.unionfind.find_immutable(f.class))
                {
                    continue;
                }
                let canon = egraph.unionfind.find_immutable(operand.class());
                let vreg = snapshot.lookup(canon, point).ok_or_else(|| {
                    format!(
                        "block {block_idx}, effectful op {op_idx}: {what} class {canon:?} \
                         has no VReg in that block"
                    )
                })?;
                *operand = EffOperand::Committed { class: canon, vreg };
            }
        }
    }
    Ok(())
}

/// Each parameter an edge out of `block_idx` writes, as its VReg and the VReg of
/// the value written, where the two differ.
pub(super) fn overwritten_params(func: &Function, block_idx: usize) -> Vec<(VReg, VReg)> {
    let Some(terminator) = func.blocks[block_idx].ops.last() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (target, args) in super::barrier::terminator_edges(terminator) {
        let Some(target) = find_block(func, target).map(|idx| &func.blocks[idx]) else {
            continue;
        };
        for (pidx, arg) in args.as_committed().into_iter().flatten().enumerate() {
            if let Some(param) = target.param_vreg(pidx as u32)
                && param != arg.vreg
            {
                out.push((param, arg.vreg));
            }
        }
    }
    out
}

/// Commit linearization's choice of VReg for every block parameter into the CFG.
///
/// The destination end of the phi seam, as [`commit_terminator_arg_vregs`] is
/// the argument end. Linearization decides this in one place and it was recorded
/// in a side map threaded through six signatures; the block is where it belongs.
pub(super) fn commit_block_param_vregs(
    func: &mut Function,
    block_param_vregs: &BTreeMap<(BlockId, u32), VReg>,
) {
    for block in func.blocks.iter_mut() {
        block.param_vregs = (0..block.param_types.len() as u32)
            .map(|pidx| block_param_vregs.get(&(block.id, pidx)).copied())
            .collect();
    }
}

/// The VReg block `target`'s parameter `pidx` is written into, from the three
/// places that can name it, in the order that matters.
///
/// Every pass that touches a phi copy has to agree on this answer: the copy that
/// writes the parameter, the coalescer deciding which VRegs may share a register,
/// and the allocator's parameter sets. Two passes deriving it separately is how
/// coalescing came to merge a parameter onto a VReg the copy never wrote.
///
/// 1. **The target block's own `Op::BlockParam`.** That is the VReg the block
///    reads, so a copy into anything else writes a register nobody looks at. One
///    class can name several VRegs and here the two answers came apart: the class
///    resolved to a VReg in RAX while the block's schedule read RSI, so a loop
///    counter started at whatever RSI held and the loop was skipped entirely. It
///    answers 122223 of 123595 resolutions measured, and is the only source that
///    survives coalescing: past that point the other two name the pre-merge VReg.
/// 2. **The class map at the target's entry**, because where a reload covers that
///    point the reload is what the block reads. It answers 442 of the 1372 where
///    the schedule does not, and differs from 3 in 2 of them.
/// 3. **The VReg the CFG states**, `BasicBlock::param_vregs`. A parameter passing
///    a dominating definition straight through gets no `BlockParam` of its own,
///    so once the splitter cross-block-spills that definition and truncates its
///    segment to the defining block, nothing else names the value here -- 9 of 40
///    generated programs failed to compile at -O1 on exactly that.
pub(super) fn resolve_block_param_vreg(
    target_block: &BasicBlock,
    pidx: u32,
    target_idx: usize,
    target_schedule: &[ScheduledInst],
    egraph: &EGraph,
    class_to_vreg: &ClassVRegMap,
    block_param_map: &BTreeMap<(BlockId, u32), ClassId>,
) -> Option<VReg> {
    let target = target_block.id;
    let from_schedule = target_schedule.iter().find_map(|inst| match inst.op {
        Op::Pure(PureOp::BlockParam(bid, i, _)) if bid == target && i == pidx => Some(inst.dst),
        _ => None,
    });
    let from_map = || -> Option<VReg> {
        let param_cid = *block_param_map.get(&(target, pidx))?;
        let canon = egraph.unionfind.find_immutable(param_cid);
        class_to_vreg.lookup(canon, ProgramPoint::block_entry(target_idx))
    };
    let from_cfg = target_block.param_vreg(pidx);
    if crate::trace::is_enabled("paramsrc") {
        let answer = from_schedule.or_else(from_map).or(from_cfg);
        let disagree = [from_schedule, from_map(), from_cfg]
            .iter()
            .any(|v| v.is_some() && *v != answer);
        if disagree {
            tracing::debug!(
                target: "blitz::paramsrc",
                "b{target}.p{pidx} -> {:?}: schedule={:?} map={:?} cfg={:?}",
                answer.map(|v| v.0),
                from_schedule.map(|v| v.0),
                from_map().map(|v| v.0),
                from_cfg.map(|v| v.0),
            );
        }
    }
    from_schedule.or_else(from_map).or(from_cfg)
}

/// Build phi copy pairs from the schedules, as `(arg_vreg, param_vreg)`.
///
/// The same pairs [`compute_copy_pairs`] derives from `class_to_vreg`, except
/// that each argument's VReg is the operand its block's `Op::TerminatorArgs`
/// carries and each parameter's VReg is the one the target block's own
/// `Op::BlockParam` defines. Those are the VRegs the emitted copy reads and
/// writes, so they are the pairs coalescing may merge; a class resolved through
/// the function-wide map can instead name a VReg defined in a block that does
/// not reach this edge, and merging *that* forces the parameter into a register
/// chosen for an unrelated value.
///
/// An argument with no operand travels through a stack slot and needs no copy,
/// so it contributes no pair.
fn compute_copy_pairs_from_schedules(
    func: &Function,
    block_schedules: &[Vec<ScheduledInst>],
    egraph: &EGraph,
    class_to_vreg: &ClassVRegMap,
    block_param_map: &BTreeMap<(BlockId, u32), ClassId>,
) -> Vec<CopyAt> {
    let id_to_idx = block_id_to_idx(func);

    // Resolved exactly as the copy that writes the parameter resolves it, so
    // coalescing merges onto the VReg that copy targets and not another.
    let param_vreg = |target: BlockId, pidx: u32| -> Option<VReg> {
        let target_idx = *id_to_idx.get(&target)?;
        resolve_block_param_vreg(
            func.blocks.get(target_idx)?,
            pidx,
            target_idx,
            block_schedules.get(target_idx)?,
            egraph,
            class_to_vreg,
            block_param_map,
        )
    };

    let mut pairs: Vec<CopyAt> = Vec::new();
    for (block_idx, block) in func.blocks.iter().enumerate() {
        let Some(term) = block.ops.last() else {
            continue;
        };
        let dests = super::barrier::terminator_arg_destinations(term);
        let Some(schedule) = block_schedules.get(block_idx) else {
            continue;
        };
        for (arg_idx, arg_v) in super::barrier::terminator_arg_operands(schedule) {
            let Some(&(target, pidx)) = dests.get(arg_idx as usize) else {
                continue;
            };
            if let Some(param_v) = param_vreg(target, pidx) {
                pairs.push(CopyAt {
                    src: arg_v,
                    dst: param_v,
                    block: block_idx,
                });
            }
        }
    }
    pairs
}

/// The copy pairs a projection makes, one per `Proj0` that lowering will emit a
/// `mov` for.
///
/// **A pair-producing x86 op keeps its result in the pair VReg and `Proj0` reads
/// it out**, so `lower` emits `mov proj, pair` whenever the two got different
/// registers -- and nothing offered that pair to coalescing, because
/// `compute_copy_pairs_from_schedules` collects phi copies and only those. On
/// `bench` this is the single largest group of surviving copies: an `X86Add`
/// lowered to `lea ebx, [rdi+r10]` followed by `mov r12d, ebx` and then a use of
/// r12d, where the `lea` could have written r12d in the first place.
///
/// Which projections qualify is `interference::result_shares_operand`, the same
/// predicate the interference graph excludes its edge from -- a division is not
/// one, because `X86Idiv`/`X86Div` leave their results in RAX and RDX and the
/// pair VReg holds nothing.
fn projection_copy_pairs(block_schedules: &[Vec<ScheduledInst>]) -> Vec<CopyAt> {
    let mut pairs: Vec<CopyAt> = Vec::new();
    for (block, schedule) in block_schedules.iter().enumerate() {
        let div_dsts = division_results(schedule);
        for inst in schedule {
            if !matches!(inst.op, Op::Pure(PureOp::Proj0)) {
                continue;
            }
            // The same predicate the interference graph draws its edges from,
            // so a pair offered here is never one the graph forbids.
            let Some(k) = crate::regalloc::interference::result_shares_operand(inst, &div_dsts)
            else {
                continue;
            };
            let Some(&pair) = inst.operands.get(k) else {
                continue;
            };
            pairs.push(CopyAt {
                src: pair,
                dst: inst.dst,
                block,
            });
        }
    }
    pairs
}

/// A copy coalescing could remove, and the block it executes in.
struct CopyAt {
    src: VReg,
    dst: VReg,
    block: usize,
}

/// Every copy coalescing is offered -- the phi copies and the projections --
/// as `(src, dst)` pairs, the most frequently executed first.
///
/// Coalescing takes its candidates in order and a merge it makes can rule out
/// a later one, so the order decides which copies survive. Each pair of values
/// is weighted by the copies between them, each counted `10^depth` of the
/// block it runs in (`LOOP_DEPTH_PENALTY_BASE`, the frequency proxy the spill
/// heuristics use). Two arms of one loop are the same depth, and there the
/// count decides: a join parameter with one copy relating it to a value and
/// two to another goes with the two. Taken in block order instead, the arm
/// that ran once won and the other paid three copies an iteration
/// (`first_diff = i; i = 256;` against `i = i + 1` in `byte_copy`).
pub(super) fn coalescing_candidates(
    func: &Function,
    block_schedules: &[Vec<ScheduledInst>],
    egraph: &EGraph,
    class_to_vreg: &ClassVRegMap,
    block_param_map: &BTreeMap<(BlockId, u32), ClassId>,
) -> Vec<(VReg, VReg)> {
    let mut copies = compute_copy_pairs_from_schedules(
        func,
        block_schedules,
        egraph,
        class_to_vreg,
        block_param_map,
    );
    copies.extend(projection_copy_pairs(block_schedules));

    let depth = block_loop_depths(func);
    let base = crate::regalloc::spill::LOOP_DEPTH_PENALTY_BASE;
    /// The copies between one pair of values, as coalescing will be offered them.
    struct Affinity {
        weight: u64,
        /// Where the first of them was, which breaks ties.
        first: usize,
        /// The first one's orientation, `(src, dst)`.
        pair: (VReg, VReg),
    }
    // Keyed on the unordered pair, so `a -> b` and `b -> a` add up.
    let mut affinity: BTreeMap<(VReg, VReg), Affinity> = BTreeMap::new();
    for (position, copy) in copies.iter().enumerate() {
        let key = (copy.src.min(copy.dst), copy.src.max(copy.dst));
        let w = base.saturating_pow(depth.get(copy.block).copied().unwrap_or(0));
        let entry = affinity.entry(key).or_insert(Affinity {
            weight: 0,
            first: position,
            pair: (copy.src, copy.dst),
        });
        entry.weight = entry.weight.saturating_add(w);
    }
    let mut ordered: Vec<Affinity> = affinity.into_values().collect();
    ordered.sort_by_key(|a| (std::cmp::Reverse(a.weight), a.first));
    ordered.into_iter().map(|a| a.pair).collect()
}

/// Every natural loop, keyed by its header's block index: the header plus every
/// block that reaches one of its back edges' sources without passing through it.
///
/// A block heads a loop when it dominates one of its own predecessors -- the
/// standard definition, and the one worth paying a dominator computation for.
/// Reading a back edge off the *emitted* stream instead calls any backward jump
/// a loop, which `block_layout_order` produces routinely: for a diamond whose
/// second arm jumps forward to a join laid before it, and for a rotated loop's
/// branch out to an exit laid before its body. Two back edges to one header are
/// one loop, so their bodies are unioned.
pub(super) fn natural_loops(func: &Function) -> BTreeMap<usize, BTreeSet<usize>> {
    let mut bodies: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    if func.blocks.is_empty() {
        return bodies;
    }
    let rpo = compute_rpo(func);
    let idom = compute_idom(func, &rpo);
    let preds = predecessor_indices(func);
    for (src, header) in detect_back_edges(func, &idom) {
        bodies
            .entry(header)
            .or_default()
            .extend(collect_loop_body(header, src, &preds));
    }
    bodies
}

/// Detect back edges in the CFG using the dominator tree.
///
/// A back edge is an edge `(src, tgt)` where `tgt` dominates `src`.
/// Returns a list of `(src_idx, tgt_idx)` pairs.
pub(super) fn detect_back_edges(func: &Function, idom: &[Option<usize>]) -> Vec<(usize, usize)> {
    let mut back_edges = Vec::new();
    let dom = DomOrder::new(idom);

    for (src_idx, succs) in successor_indices(func).into_iter().enumerate() {
        for tgt_idx in succs {
            // A back edge exists when the target dominates (or is) the source.
            // Self-loops where src == tgt are included via dominates(a, a) == true.
            if dom.dominates(tgt_idx, src_idx) {
                back_edges.push((src_idx, tgt_idx));
            }
        }
    }

    // Sorted for determinism; (src, tgt) is a total order on the edges.
    back_edges.sort();
    back_edges
}

/// Collect the body of a natural loop given its header and a back-edge source.
///
/// Performs a backward predecessor walk from `back_edge_src` up to `header_idx`,
/// returning all block indices reachable this way (including both endpoints).
pub(super) fn collect_loop_body(
    header_idx: usize,
    back_edge_src: usize,
    preds: &[BlockList],
) -> BTreeSet<usize> {
    let mut body = BTreeSet::new();
    body.insert(header_idx);

    // Worklist: blocks to process whose predecessors need to be added.
    let mut worklist: Vec<usize> = Vec::new();
    if body.insert(back_edge_src) {
        worklist.push(back_edge_src);
    }

    while let Some(block) = worklist.pop() {
        for &pred in &preds[block] {
            if body.insert(pred) && pred != header_idx {
                worklist.push(pred);
            }
        }
    }

    body
}

/// Loop depth per block index: how many natural loops contain each block.
///
/// **Not a back-edge count over `func.blocks` order**, which is what this was
/// and which is wrong for the thing it is asked: block indices are not in loop
/// order, since `licm::insert_preheader` appends preheaders past the end, so a
/// loop body could score 0 and `block_layout_order` would follow the loop's
/// *exit* instead of its body -- putting the header's conditional back on the
/// taken side, which is the whole of what that ordering exists to avoid.
///
/// A loop is a back edge's target plus everything that reaches the source
/// without leaving it, and two latches under one header are one loop, so the
/// bodies are unioned per header before they are counted.
///
/// [`block_layout_order`] is the only caller: it asks which successor *is* in
/// the loop, which is a membership question. The spill costs ask how often a
/// block runs and keep their own estimate -- see [`spill_weight_depths`].
pub(super) fn block_loop_depths(func: &Function) -> Vec<u32> {
    let mut depth = vec![0u32; func.blocks.len()];
    for body in natural_loops(func).values() {
        for &block in body {
            depth[block] += 1;
        }
    }
    depth
}

/// Loop depth per block index, estimated from `func.blocks` order: a target at
/// or before its source is a back edge, and every block between the two counts
/// as inside.
///
/// **A different question from [`block_loop_depths`], and deliberately still an
/// estimate.** The callers here weight a spill by `2^depth`, which asks how
/// often a block runs; the layout asks which successor *is* in the loop, and
/// only that one needs to be exact. Handing these callers the exact depth was
/// measured: cycles did not move (`x2.108` against `x2.105` over the 24 `live`
/// kernels, where the layout change alone is worth `x2.19 -> x2.11`), and it
/// re-ranked the splitter's victims enough to cost `pressure` seeds 20 and 241
/// their compile -- an XMM overshoot at a phi seam that no spill can relieve.
/// So the exact answer is not an improvement here, and this is not a stopgap
/// waiting on one.
pub(super) fn spill_weight_depths(func: &Function) -> Vec<u32> {
    let mut depth = vec![0u32; func.blocks.len()];
    for (src_idx, succs) in successor_indices(func).into_iter().enumerate() {
        for target_idx in succs {
            if target_idx <= src_idx {
                for d in depth[target_idx..=src_idx].iter_mut() {
                    *d += 1;
                }
            }
        }
    }
    depth
}

/// Loop depth for each VReg: the depth of the block that defines it.
///
/// A VReg defined outside every loop is absent rather than zero, since the
/// callers weight a spill by this and have nothing to weight for a value that
/// runs once. See [`spill_weight_depths`] for where the depth comes from,
/// and why it is not the exact one.
pub(super) fn compute_loop_depths(
    func: &Function,
    block_schedules: &[Vec<ScheduledInst>],
) -> BTreeMap<VReg, u32> {
    let block_depth = spill_weight_depths(func);

    // Map each VReg to its block's loop depth.
    let mut result: BTreeMap<VReg, u32> = BTreeMap::new();
    for (block_idx, sched) in block_schedules.iter().enumerate() {
        let depth = block_depth[block_idx];
        if depth == 0 {
            continue;
        }
        for inst in sched {
            result.insert(inst.dst, depth);
        }
    }

    result
}

/// The block-parameter VRegs the allocator must treat as written at block entry.
///
/// Three sources, and the order matters. `collect_block_param_vregs_per_block`
/// finds a parameter only where a `ClassVRegMap` segment still covers the block
/// entry; `lower_terminator` falls back to the block's own `param_vregs`, so a
/// parameter the splitter truncated is a parameter there and not one here, and
/// the allocator would draw no interference edge to its siblings -- leaving
/// coalescing free to merge two parameters of one block into one register, so
/// both phi copies target it and the second overwrites the first.
///
/// Slot-routed parameters then come back out. They have no register at all:
/// predecessors store them and uses load them, so listing one would make the
/// allocator treat it as live-in, extend its range to every predecessor's exit
/// and produce reloads for a value already in a slot.
pub(super) fn collect_alloc_block_params(
    func: &Function,
    egraph: &EGraph,
    block_param_map: &BTreeMap<(BlockId, u32), ClassId>,
    class_to_vreg: &ClassVRegMap,
    slot_spilled_params: &super::split::BlockParamSlotMap,
) -> Vec<crate::regalloc::interference::VRegSet> {
    let mut out = crate::regalloc::global_liveness::collect_block_param_vregs_per_block(
        func,
        egraph,
        block_param_map,
        class_to_vreg,
    );

    for (block_idx, block) in func.blocks.iter().enumerate() {
        for (pidx, vreg) in block.param_vregs.iter().enumerate() {
            let Some(&vreg) = vreg.as_ref() else { continue };
            if slot_spilled_params.contains_key(&(block.id, pidx as u32)) {
                continue;
            }
            out[block_idx].insert(vreg.0 as usize);
        }
    }

    for (&(bid, pidx), info) in slot_spilled_params {
        let block_idx = block_index(func, bid);
        out[block_idx].remove(info.vreg.0 as usize);
        if let Some(own) = func.blocks[block_idx].param_vreg(pidx) {
            out[block_idx].remove(own.0 as usize);
        }
    }

    out
}

/// Removes every parameter of the blocks in `keep` but the listed positions, from
/// the blocks, from each edge into them and from the e-graph's `BlockParam` nodes.
/// The positions are in ascending order.
pub(super) fn keep_block_params(
    func: &mut Function,
    egraph: &mut EGraph,
    keep: &BTreeMap<BlockId, Vec<u32>>,
) {
    fn retain<T>(items: &mut Vec<T>, kept: &[u32]) {
        let mut kept = kept.iter().peekable();
        let mut position = 0;
        items.retain(|_| {
            let keep = kept.next_if_eq(&&position).is_some();
            position += 1;
            keep
        });
        debug_assert!(kept.next().is_none(), "a position kept out of order");
    }
    egraph.rewrite_block_params(keep);
    for block in &mut func.blocks {
        if let Some(kept) = keep.get(&block.id) {
            retain(&mut block.param_types, kept);
        }
        for (target, args) in block
            .ops
            .last_mut()
            .into_iter()
            .flat_map(terminator_edges_mut)
        {
            if let Some(kept) = keep.get(&target) {
                retain(args.expect_classes_mut(), kept);
            }
        }
    }
}

/// Whether every cycle is entered at one block: each edge that goes backward in
/// reverse postorder goes to a block that dominates its source.
pub(super) fn is_reducible(func: &Function) -> bool {
    let rpo = compute_rpo(func);
    let idom = compute_idom(func, &rpo);
    let mut position = vec![0; func.blocks.len()];
    for (i, &b) in rpo.iter().enumerate() {
        position[b] = i;
    }
    successor_indices(func)
        .iter()
        .enumerate()
        .all(|(from, targets)| {
            targets
                .iter()
                .all(|&to| position[to] > position[from] || dominates(to, from, &idom))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::enode::ENode;
    use crate::ir::source::Line;
    use crate::ir::{CondCode, Type};
    use crate::test_utils::{function, inst, jump, ret, ret_value};

    /// An e-graph of `n` distinct I64 constants, class `i` holding `iconst(i)`,
    /// so a `ClassId` in a test is its own canonical representative.
    fn constants(n: u32) -> EGraph {
        let mut egraph = EGraph::new();
        for i in 0..n {
            let cid = egraph.add(ENode {
                op: Op::Pure(PureOp::Iconst(i as i64, Type::I64)),
                children: Default::default(),
            });
            assert_eq!(cid, ClassId(i));
        }
        egraph
    }

    #[test]
    fn a_block_is_found_whatever_the_order() {
        for order in [[0, 1, 2, 5], [5, 2, 0, 1]] {
            let blocks = order.map(|id| BasicBlock::new(id, vec![])).to_vec();
            let func = function("moved", blocks);
            for (idx, id) in order.into_iter().enumerate() {
                assert_eq!(find_block(&func, id), Some(idx));
            }
            assert_eq!(find_block(&func, 3), None);
        }
    }

    /// A class map whose every entry covers the whole function.
    fn map_of(entries: impl IntoIterator<Item = (u32, u32)>) -> ClassVRegMap {
        let mut map = ClassVRegMap::new();
        for (class, vreg) in entries {
            map.insert_full_range(ClassId(class), VReg(vreg));
        }
        map
    }

    fn rpo_positions(func: &Function) -> Vec<usize> {
        let mut pos = vec![0usize; func.blocks.len()];
        for (i, &idx) in compute_rpo(func).iter().enumerate() {
            pos[idx] = i;
        }
        pos
    }

    /// A function whose blocks are wired by the terminators given, block `i`
    /// carrying `terms[i]`. Ids equal indices, so a `BlockId` and an index are
    /// interchangeable in the assertions below.
    fn func_with(terms: Vec<EffectfulOp>) -> Function {
        let blocks = terms
            .into_iter()
            .enumerate()
            .map(|(i, t)| BasicBlock {
                id: i as BlockId,
                param_types: vec![],
                param_vregs: vec![],
                rare: false,
                ops: vec![t],
            })
            .collect::<Vec<_>>();
        function("f", blocks)
    }

    fn branch(bb_true: BlockId, bb_false: BlockId) -> EffectfulOp {
        EffectfulOp::Branch {
            cond: EffOperand::Class(ClassId(0)),
            cc: CondCode::Ne,
            bb_true,
            bb_false,
            true_args: TermArgs::classes([]),
            false_args: TermArgs::classes([]),
            line: Line::NONE,
        }
    }

    /// 0 -> {1, 2} -> 3.
    fn diamond() -> Function {
        func_with(vec![branch(1, 2), jump(3), jump(3), ret()])
    }

    /// 0 -> 1, 1 -> {2, 3}, 2 -> 1 (back edge), 3 returns.
    fn loop_with_exit() -> Function {
        func_with(vec![jump(1), branch(2, 3), jump(1), ret()])
    }

    /// 0 returns; 1 and 2 form a cycle the entry cannot reach.
    fn unreachable_cycle() -> Function {
        func_with(vec![ret(), jump(2), jump(1)])
    }

    /// The whole point of the layout order: the loop body follows its header,
    /// so the header's conditional is the one that leaves the loop.
    #[test]
    fn a_loop_body_is_laid_directly_after_its_header() {
        // 0 -> 1, 1 -> {2 body, 3 exit}, 2 -> 1, 3 returns. RPO puts the exit
        // between the header and the body, since the DFS finishes the second
        // successor first.
        let func = loop_with_exit();
        assert_eq!(compute_rpo(&func), vec![0, 1, 3, 2]);
        assert_eq!(block_layout_order(&func), vec![0, 1, 2, 3]);
    }

    /// Depth counts the natural loops a block is in, and it holds when the
    /// block indices are not in loop order.
    ///
    /// `licm::insert_preheader` appends preheaders past the end of
    /// `func.blocks`, so a loop's blocks can carry higher indices than the code
    /// after it. A rule that read back edges off the indices would score
    /// the body 0 here, and `block_layout_order` would follow the exit.
    #[test]
    fn loop_depth_survives_blocks_being_out_of_loop_order() {
        // 0 -> 1 header, 1 -> {3 body, 2 exit}, 3 -> 1, 2 returns. The body's
        // index is *above* the exit's, so the edge 3 -> 1 is the only one that
        // points backwards by index and the range rule would stop at 1..=3
        // having never seen 2 -- but it would also have to call 2 part of it.
        let func = func_with(vec![jump(1), branch(3, 2), ret(), jump(1)]);
        assert_eq!(block_loop_depths(&func), vec![0, 1, 0, 1]);
        // Which is what makes the trace follow the body and leave the exit for
        // afterwards.
        let order = block_layout_order(&func);
        let pos = |b: usize| order.iter().position(|&x| x == b).unwrap();
        assert!(
            pos(3) < pos(2),
            "the exit was laid before the body: {order:?}"
        );
    }

    /// Two latches under one header are one loop, not two.
    #[test]
    fn one_header_with_two_back_edges_is_one_loop() {
        // 0 -> 1 header, 1 -> {2, 3}, both 2 and 3 jump back to 1.
        let func = func_with(vec![jump(1), branch(2, 3), jump(1), jump(1)]);
        assert_eq!(block_loop_depths(&func), vec![0, 1, 1, 1]);
    }

    /// A nested loop's inner blocks are in both loops.
    #[test]
    fn loop_depth_nests() {
        // 0 -> 1 outer header, 1 -> {2 inner header, 5 exit},
        // 2 -> {3 inner body, 4 outer latch}, 3 -> 2, 4 -> 1, 5 returns.
        let func = func_with(vec![
            jump(1),
            branch(2, 5),
            branch(3, 4),
            jump(2),
            jump(1),
            ret(),
        ]);
        assert_eq!(block_loop_depths(&func), vec![0, 1, 2, 2, 1, 0]);
    }

    /// Every block appears exactly once, entry first, including blocks no trace
    /// from the entry can reach.
    #[test]
    fn the_layout_covers_every_block_with_the_entry_first() {
        let func = unreachable_cycle();
        let order = block_layout_order(&func);
        assert_eq!(order[0], 0);
        let mut sorted = order;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..func.blocks.len()).collect::<Vec<_>>());
    }

    /// A diamond has no loop, so nothing outranks anything and the layout is the
    /// RPO: whichever arm the trace takes first, the join comes after it.
    #[test]
    fn a_diamond_lays_an_arm_before_the_join() {
        let func = diamond();
        let order = block_layout_order(&func);
        assert_eq!(order[0], 0);
        let pos = |b: usize| order.iter().position(|&x| x == b).unwrap();
        assert!(pos(1) < pos(3) || pos(2) < pos(3));
    }

    /// A block that dominates one of its own predecessors heads a loop; the
    /// join a diamond's second arm jumps back to does not, which is the case
    /// reading back edges off the emitted stream gets wrong.
    #[test]
    fn only_a_real_back_edge_names_a_loop_header() {
        let headers: Vec<usize> = natural_loops(&loop_with_exit()).into_keys().collect();
        assert_eq!(headers, vec![1]);
        assert!(natural_loops(&diamond()).is_empty());
    }

    fn idom_of(func: &Function) -> Vec<Option<usize>> {
        compute_idom(func, &compute_rpo(func))
    }

    /// The whole point of `DomOrder`: it is a constant-time restatement of the
    /// chain walk, so the two must answer identically for every ordered pair of
    /// blocks. `DomOrder` numbers from block 0 and the chain walk roots at
    /// `rpo[0]`, so a function with unreachable blocks is the shape that pulls
    /// them apart and belongs in the loop.
    #[test]
    fn dom_order_agrees_with_the_chain_walk() {
        for func in [diamond(), loop_with_exit(), unreachable_cycle()] {
            let idom = idom_of(&func);
            let order = DomOrder::new(&idom);
            for a in 0..func.blocks.len() {
                for b in 0..func.blocks.len() {
                    assert_eq!(
                        order.dominates(a, b),
                        dominates(a, b, &idom),
                        "{}: disagreement on ({a}, {b}), idom = {idom:?}",
                        func.name,
                    );
                }
            }
        }
    }

    #[test]
    fn entry_dominates_every_reachable_block_and_neither_arm_dominates_the_join() {
        let func = diamond();
        let idom = idom_of(&func);
        let order = DomOrder::new(&idom);
        for b in 0..func.blocks.len() {
            assert!(order.dominates(0, b), "entry must dominate block {b}");
        }
        assert!(!order.dominates(1, 3));
        assert!(!order.dominates(2, 3));
        assert!(!order.dominates(1, 2));
        assert!(!order.dominates(3, 0));
    }

    #[test]
    fn a_loop_header_dominates_its_body_and_its_exit() {
        let func = loop_with_exit();
        let order = DomOrder::new(&idom_of(&func));
        assert!(order.dominates(1, 2), "the header must dominate the body");
        assert!(order.dominates(1, 3), "the header must dominate the exit");
        assert!(
            !order.dominates(2, 1),
            "the body must not dominate the header"
        );
    }

    /// A block outside the dominator tree gets an empty interval, so it
    /// dominates nothing but itself and nothing dominates it.
    #[test]
    fn nothing_dominates_an_unreachable_block() {
        let func = unreachable_cycle();
        let order = DomOrder::new(&idom_of(&func));
        for b in [1, 2] {
            assert!(!order.dominates(0, b));
            assert!(!order.dominates(b, 0));
            assert!(order.dominates(b, b));
        }
        assert!(!order.dominates(1, 2));
    }

    /// RPO's stated guarantee: a loop header comes before its body, and every
    /// block appears exactly once even when the entry cannot reach it.
    #[test]
    fn rpo_puts_a_loop_header_before_its_body_and_lists_every_block_once() {
        let func = loop_with_exit();
        let rpo = compute_rpo(&func);
        let mut seen = rpo.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..func.blocks.len()).collect::<Vec<_>>());
        let pos = |b: usize| rpo.iter().position(|&x| x == b).unwrap();
        assert!(pos(1) < pos(2), "header before body, got {rpo:?}");
        assert!(pos(0) < pos(1));

        let func = unreachable_cycle();
        let rpo = compute_rpo(&func);
        assert_eq!(rpo[0], 0, "the entry comes first, got {rpo:?}");
        let mut seen = rpo;
        seen.sort_unstable();
        assert_eq!(
            seen,
            vec![0, 1, 2],
            "unreachable blocks are still listed once"
        );
    }

    #[test]
    fn successors_and_predecessors_are_the_same_edge_set() {
        for func in [diamond(), loop_with_exit(), unreachable_cycle()] {
            let succs = successor_indices(&func);
            let preds = predecessor_indices(&func);
            let mut from_succs: Vec<(usize, usize)> = succs
                .iter()
                .enumerate()
                .flat_map(|(a, ss)| ss.iter().map(move |&b| (a, b)))
                .collect();
            let mut from_preds: Vec<(usize, usize)> = preds
                .iter()
                .enumerate()
                .flat_map(|(b, ps)| ps.iter().map(move |&a| (a, b)))
                .collect();
            from_succs.sort_unstable();
            from_preds.sort_unstable();
            assert_eq!(from_succs, from_preds, "{}", func.name);
        }
    }

    // ── The phi seam: which VReg carries a parameter, and which an argument ──

    /// A block with `n` parameters, whose recorded VRegs are `vregs`.
    fn block_with_params(id: BlockId, vregs: Vec<Option<VReg>>, term: EffectfulOp) -> BasicBlock {
        BasicBlock {
            id,
            param_types: vec![Type::I64; vregs.len()],
            param_vregs: vregs,
            rare: false,
            ops: vec![term],
        }
    }

    fn block_param_inst(target: BlockId, pidx: u32, dst: u32) -> ScheduledInst {
        inst(
            Op::Pure(PureOp::BlockParam(target, pidx, Type::I64)),
            dst,
            &[],
        )
    }

    /// The three sources answer in order, and each takes over exactly where the
    /// one before it has nothing to say.
    #[test]
    fn a_block_parameters_vreg_comes_from_the_schedule_then_the_map_then_the_cfg() {
        let egraph = constants(1);
        let param_map = BTreeMap::from([((0 as BlockId, 0u32), ClassId(0))]);
        let schedule = vec![block_param_inst(0, 0, 10)];
        let map = map_of([(0, 20)]);
        let block = block_with_params(0, vec![Some(VReg(30))], ret());

        let resolve = |block: &BasicBlock, schedule: &[ScheduledInst], map: &ClassVRegMap| {
            resolve_block_param_vreg(block, 0, 0, schedule, &egraph, map, &param_map)
        };

        assert_eq!(
            resolve(&block, &schedule, &map),
            Some(VReg(10)),
            "the block's own BlockParam is the VReg its schedule reads"
        );
        assert_eq!(
            resolve(&block, &[], &map),
            Some(VReg(20)),
            "with no BlockParam, the class map at block entry answers"
        );
        assert_eq!(
            resolve(&block, &[], &ClassVRegMap::new()),
            Some(VReg(30)),
            "with neither, the VReg the CFG states answers"
        );
        let unnamed = block_with_params(0, vec![None], ret());
        assert_eq!(resolve(&unnamed, &[], &ClassVRegMap::new()), None);
    }

    /// A `BlockParam` for another block, or another parameter of this one, is not
    /// this parameter's answer -- the schedule holds one per parameter.
    #[test]
    fn only_this_blocks_own_block_param_answers_for_it() {
        let egraph = constants(1);
        let param_map = BTreeMap::new();
        let schedule = vec![block_param_inst(1, 0, 10), block_param_inst(0, 1, 11)];
        let block = block_with_params(0, vec![None, None], ret());
        assert_eq!(
            resolve_block_param_vreg(
                &block,
                0,
                0,
                &schedule,
                &egraph,
                &ClassVRegMap::new(),
                &param_map,
            ),
            None,
        );
    }

    #[test]
    fn committing_block_param_vregs_states_what_linearization_chose() {
        let mut func = func_with(vec![jump(1), ret()]);
        func.blocks[1].param_types = vec![Type::I64; 2];
        commit_block_param_vregs(
            &mut func,
            &BTreeMap::from([((1 as BlockId, 1u32), VReg(7))]),
        );
        assert_eq!(func.blocks[0].param_vregs, Vec::<Option<VReg>>::new());
        assert_eq!(func.blocks[1].param_vregs, vec![None, Some(VReg(7))]);
    }

    /// Two blocks passing the same class to the same parameter commit their own
    /// block's VReg, not whichever the function-wide map holds.
    #[test]
    fn a_terminator_argument_commits_the_vreg_of_its_own_block() {
        let egraph = constants(1);
        let mut func = func_with(vec![branch(1, 2), jump(3), jump(3), ret()]);
        for idx in [1, 2] {
            let EffectfulOp::Jump { args, .. } = func.blocks[idx].ops.last_mut().unwrap() else {
                unreachable!()
            };
            *args = TermArgs::classes([ClassId(0)]);
        }
        func.blocks[3].param_types = vec![Type::I64];

        let snapshots = vec![
            ClassVRegMap::new(),
            map_of([(0, 7)]),
            map_of([(0, 8)]),
            ClassVRegMap::new(),
        ];
        let rpo_pos = rpo_positions(&func);
        commit_terminator_arg_vregs(
            &mut func,
            &egraph,
            &map_of([(0, 99)]),
            &snapshots,
            &BTreeMap::from([((3 as BlockId, 0u32), ClassId(0))]),
            &rpo_pos,
        )
        .unwrap();

        for (idx, vreg) in [(1, VReg(7)), (2, VReg(8))] {
            let EffectfulOp::Jump { args, .. } = func.blocks[idx].ops.last().unwrap() else {
                unreachable!()
            };
            assert_eq!(
                args.as_committed(),
                Some(
                    [TermArg {
                        class: ClassId(0),
                        vreg
                    }]
                    .as_slice()
                ),
                "block {idx}",
            );
        }
    }

    /// A back edge whose argument *is* the target's parameter emits a self-copy:
    /// the parameter is the value's storage for the whole loop, so the latch
    /// commits the parameter's VReg rather than one of its own.
    #[test]
    fn a_back_edge_argument_that_is_the_parameter_commits_the_parameters_vreg() {
        let egraph = constants(1);
        let mut func = func_with(vec![jump(1), branch(2, 3), jump(1), ret()]);
        func.blocks[1] = block_with_params(1, vec![Some(VReg(5))], branch(2, 3));
        let EffectfulOp::Jump { args, .. } = func.blocks[2].ops.last_mut().unwrap() else {
            unreachable!()
        };
        *args = TermArgs::classes([ClassId(0)]);

        let snapshots = vec![
            ClassVRegMap::new(),
            ClassVRegMap::new(),
            map_of([(0, 42)]),
            ClassVRegMap::new(),
        ];
        let rpo_pos = rpo_positions(&func);
        commit_terminator_arg_vregs(
            &mut func,
            &egraph,
            &ClassVRegMap::new(),
            &snapshots,
            &BTreeMap::from([((1 as BlockId, 0u32), ClassId(0))]),
            &rpo_pos,
        )
        .unwrap();

        let EffectfulOp::Jump { args, .. } = func.blocks[2].ops.last().unwrap() else {
            unreachable!()
        };
        assert_eq!(
            args.as_committed().unwrap()[0].vreg,
            VReg(5),
            "the latch must write the parameter the header reads, not its own VReg",
        );
    }

    /// An argument with no VReg at the block exit is an error naming it. Skipping
    /// it silently is how the old derivations came to disagree about which
    /// argument was which.
    #[test]
    fn an_argument_with_no_vreg_is_an_error_naming_the_argument() {
        let egraph = constants(2);
        let mut func = func_with(vec![jump(1), ret()]);
        let EffectfulOp::Jump { args, .. } = func.blocks[0].ops.last_mut().unwrap() else {
            unreachable!()
        };
        *args = TermArgs::classes([ClassId(0), ClassId(1)]);
        func.blocks[1].param_types = vec![Type::I64; 2];

        let snapshots = vec![map_of([(0, 7)]), ClassVRegMap::new()];
        let rpo_pos = rpo_positions(&func);
        let err = commit_terminator_arg_vregs(
            &mut func,
            &egraph,
            &ClassVRegMap::new(),
            &snapshots,
            &BTreeMap::new(),
            &rpo_pos,
        )
        .unwrap_err();
        assert!(err.contains("argument 1"), "{err}");
        assert!(err.contains("ClassId(1)"), "{err}");
    }

    /// A `Ret`'s value is not a block argument, but the same commit resolves it
    /// through the same snapshot.
    #[test]
    fn a_ret_value_is_committed_through_the_returning_blocks_snapshot() {
        let egraph = constants(1);
        let mut func = func_with(vec![ret_value(ClassId(0))]);
        let rpo_pos = rpo_positions(&func);
        commit_terminator_arg_vregs(
            &mut func,
            &egraph,
            &ClassVRegMap::new(),
            &[map_of([(0, 4)])],
            &BTreeMap::new(),
            &rpo_pos,
        )
        .unwrap();
        let EffectfulOp::Ret { vals, .. } = func.blocks[0].ops.last().unwrap() else {
            unreachable!()
        };
        assert_eq!(
            vals[0],
            EffOperand::Committed {
                class: ClassId(0),
                vreg: VReg(4),
            }
        );
    }
}
