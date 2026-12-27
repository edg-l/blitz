//! Linearization: the CFG's pure values become per-block `VRegInst` lists.
//!
//! One e-class can end up with several VRegs, and this is where that is decided:
//! a class is emitted in the first block that reaches it, and again in any block
//! that no emitter of it dominates. Everything downstream that asks
//! "which register carries this class here" is asking about a choice made here,
//! which is why the answer is returned as per-block snapshots rather than one
//! function-wide map.
//!
//! Runs a second time when [`super::phi_removal`] finds parameters to remove:
//! the removal re-runs this rather than patching its output, because the block
//! that loses a parameter needs the class re-emitted in it, and this is the pass
//! that decides re-emission.

use std::collections::{BTreeMap, BTreeSet};

use smallvec::SmallVec;

use crate::compile::ir_passes::BlockParamClasses;
use crate::egraph::EGraph;
use crate::egraph::extract::{
    ClassVRegMap, ExtractionResult, VReg, VRegInst, build_vreg_types, vreg_insts_for_block,
};
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::{BasicBlock, Function};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;

use super::barrier::terminator_edges;
use super::cfg::{self, DomOrder, collect_block_roots, compute_idom, compute_rpo};
use super::licm::ExtraRoots;
use super::program_point::ProgramPoint;
use super::traps;

/// What linearization decided, for the passes that run on its output.
pub(super) struct Linearized {
    /// Function-wide class -> VReg map, holding the first emission of each class.
    pub class_to_vreg: ClassVRegMap,
    /// The next unused VReg index.
    pub next_vreg: u32,
    /// Block indices in reverse post-order.
    pub rpo_order: Vec<usize>,
    /// The instructions each block emits, by block index.
    pub block_vreg_insts: Vec<Vec<VRegInst>>,
    /// `class_to_vreg` as each block saw it, captured before the restore. A
    /// class re-emitted in a block resolves to *that* block's VReg here.
    pub block_snapshots: Vec<ClassVRegMap>,
    /// Every block param's VReg, fresh or reused.
    pub block_param_vregs: BTreeMap<(BlockId, u32), VReg>,
    /// VReg -> type, from the snapshots as well as the function-wide map.
    pub vreg_types: BTreeMap<VReg, Type>,
    /// The block index that first emitted each class. A block whose emitter does
    /// not dominate it gets its own copy, so this is the record of which classes
    /// a later pass may name without forcing a re-emission.
    pub class_emitted_in: BTreeMap<ClassId, usize>,
    /// Immediate dominator per block index, for asking that question.
    pub idom: Vec<Option<usize>>,
    /// Per block index: the address classes its loads and stores encode as
    /// `[base + index*scale + disp]` rather than read from a register. The
    /// block emitted the components and not the address.
    pub folded_addrs: Vec<BTreeMap<ClassId, AddrFold>>,
}

/// How a folded address is built from its components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AddrFold {
    pub base: FoldBase,
    pub index: Option<ClassId>,
    pub scale: u8,
    pub disp: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FoldBase {
    Class(ClassId),
    StackSlot(u32),
}

/// The fold `class` would get, if its extracted node is an `Addr` or a bare
/// user stack slot (`[frame + offset]`, which needs no register either).
fn addr_fold(extraction: &ExtractionResult, class: ClassId) -> Option<AddrFold> {
    let node = extraction.choices.get(&class)?;
    if let Op::Pseudo(PseudoOp::StackAddr(slot)) = node.op {
        return Some(AddrFold {
            base: FoldBase::StackSlot(slot),
            index: None,
            scale: 1,
            disp: 0,
        });
    }
    let Op::Pure(PureOp::Addr { scale, disp }) = node.op else {
        return None;
    };
    let stack_slot = |c: ClassId| match extraction.choices.get(&c).map(|n| &n.op) {
        Some(Op::Pseudo(PseudoOp::StackAddr(slot))) => Some(*slot),
        _ => None,
    };
    let mut base_class = *node.children.first()?;
    let mut index = node
        .children
        .get(1)
        .copied()
        .filter(|&c| c != ClassId::NONE && scale != 0);
    // At scale 1 base and index are interchangeable, and only the base can be a
    // stack slot folded into the frame register's displacement -- an index
    // holding one needs a register for `rsp + offset`, recomputed wherever the
    // access is.
    if scale == 1
        && let Some(i) = index
        && stack_slot(base_class).is_none()
        && stack_slot(i).is_some()
    {
        (base_class, index) = (i, Some(base_class));
    }
    let base = stack_slot(base_class).map_or(FoldBase::Class(base_class), FoldBase::StackSlot);
    Some(AddrFold {
        base,
        index,
        scale,
        disp,
    })
}

/// The addresses that every access in the function encodes itself: a register or the frame, plus
/// a constant.
///
/// The base takes no more registers than the address would, and one base reaches every field of
/// a struct.
fn field_addresses(
    func: &Function,
    egraph: &EGraph,
    extraction: &ExtractionResult,
) -> BTreeSet<ClassId> {
    let accesses = func.blocks.iter().flat_map(|block| &block.ops);
    let mut fields: BTreeSet<ClassId> = accesses
        .filter_map(|op| match op {
            EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } => {
                Some(egraph.unionfind.find_immutable(addr.class()))
            }
            _ => None,
        })
        .collect();
    fields.retain(|&class| addr_fold(extraction, class).is_some_and(|fold| fold.index.is_none()));
    fields
}

/// The values `block` passes to a parameter that are that same parameter plus a
/// constant: the next round's pointer, for a loop that steps one.
fn own_steps(
    block: &BasicBlock,
    egraph: &EGraph,
    extraction: &ExtractionResult,
    block_param_map: &BlockParamClasses,
) -> BTreeSet<ClassId> {
    let canon = |c: ClassId| egraph.unionfind.find_immutable(c);
    let edges = block.ops.last().into_iter().flat_map(terminator_edges);
    edges
        .flat_map(|(target, args)| {
            args.class_ids()
                .enumerate()
                .map(move |(pidx, arg)| (target, pidx as u32, arg))
        })
        .filter_map(|(target, pidx, arg)| {
            let param = canon(*block_param_map.get(&(target, pidx))?);
            let fold = addr_fold(extraction, canon(arg))?;
            let steps_it = matches!(fold.base, FoldBase::Class(base) if canon(base) == param);
            (steps_it && fold.index.is_none()).then(|| canon(arg))
        })
        .collect()
}

/// The address classes `block` may fold: named by its loads and stores as an
/// address and by nothing else in the block, and not among `other_roots`.
///
/// A class some other reference also needs is emitted anyway, and then a
/// register already holds it. One of `steps` is the exception. The parameter it is
/// based on holds its register for the whole round, and an access that reads the step
/// from its own register would need both at once.
fn fold_candidates(
    block: &BasicBlock,
    egraph: &EGraph,
    other_roots: &BTreeSet<ClassId>,
    steps: &BTreeSet<ClassId>,
) -> BTreeSet<ClassId> {
    let mut refs: BTreeMap<ClassId, usize> = BTreeMap::new();
    let mut addr_refs: BTreeMap<ClassId, usize> = BTreeMap::new();
    for op in &block.ops {
        let is_passed_on = |c: &ClassId| op.is_terminator() && steps.contains(c);
        op.for_each_class_id(|c| {
            let c = egraph.unionfind.find_immutable(c);
            if !is_passed_on(&c) {
                *refs.entry(c).or_default() += 1;
            }
        });
        if let EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } = op {
            *addr_refs
                .entry(egraph.unionfind.find_immutable(addr.class()))
                .or_default() += 1;
        }
    }
    addr_refs
        .into_iter()
        .filter(|(c, n)| refs.get(c) == Some(n) && !other_roots.contains(c))
        .map(|(c, _)| c)
        .collect()
}

/// Which VReg carries each class, while block after block is emitted.
///
/// A block reads a class from the register that a block dominating it left it in, and emits
/// it when there is none. At most one emitter of a class dominates a block: a second one below
/// the first would have read it. A class that has to be emitted again even below a block that
/// has it leaves the map when that block ends.
struct Scope {
    class_to_vreg: ClassVRegMap,
    /// The block that first emitted each class, and the VReg it gave it.
    first: BTreeMap<ClassId, (usize, VReg)>,
    /// What each block emitted for the blocks it dominates.
    emitted_by: Vec<Vec<(ClassId, VReg)>>,
    /// The current block and those that dominate it, the entry first. The map has the classes
    /// of these.
    ///
    /// The map is carried from block to block, and only the blocks that start or stop
    /// dominating cost anything. Building it anew for each block would cost the whole
    /// function every time.
    path: Vec<usize>,
    /// Whether each block is in `path`.
    on_path: Vec<bool>,
}

impl Scope {
    fn new(blocks: usize) -> Self {
        Self {
            class_to_vreg: ClassVRegMap::new(),
            first: BTreeMap::new(),
            emitted_by: vec![Vec::new(); blocks],
            path: Vec::new(),
            on_path: vec![false; blocks],
        }
    }

    /// Brings the map to `block_idx`: it has the classes of the blocks that dominate it.
    fn enter(&mut self, block_idx: usize, idom: &[Option<usize>]) {
        // Up from the block to the first one that dominated the last block as well.
        let mut starting = Vec::new();
        let mut above = Some(block_idx);
        while let Some(block) = above.filter(|&b| !self.on_path[b]) {
            starting.push(block);
            above = idom[block].filter(|&parent| parent != block);
        }
        while self.path.last().copied() != above {
            let block = self.path.pop().expect("`above` is on the path");
            self.on_path[block] = false;
            for &(cid, _) in &self.emitted_by[block] {
                self.class_to_vreg.remove(cid);
            }
        }
        // After every removal, which may be of another block's copy of the same class.
        for block in starting.into_iter().rev() {
            self.path.push(block);
            self.on_path[block] = true;
            for &(cid, vreg) in &self.emitted_by[block] {
                self.class_to_vreg.insert_single(cid, vreg);
            }
        }
    }

    /// Whether the current block can read `cid` from a register.
    fn has(&self, cid: ClassId) -> bool {
        self.class_to_vreg.lookup_any(cid).is_some()
    }

    /// Records what `block_idx` emitted and takes out what must not outlive it.
    /// `block_local` says which classes no block boundary preserves.
    fn leave(
        &mut self,
        block_idx: usize,
        newly_emitted: &[ClassId],
        block_local: impl Fn(ClassId) -> bool,
    ) {
        for &cid in newly_emitted {
            let Some(vreg) = self.class_to_vreg.lookup_any(cid) else {
                continue;
            };
            self.first.entry(cid).or_insert((block_idx, vreg));
            if block_local(cid) {
                self.class_to_vreg.remove(cid);
            } else {
                self.emitted_by[block_idx].push((cid, vreg));
            }
        }
    }

    /// Returns the function-wide map, which has the first VReg of each class, and the block
    /// that emitted that one.
    fn finish(self) -> (ClassVRegMap, BTreeMap<ClassId, usize>) {
        let mut class_to_vreg = ClassVRegMap::new();
        for (&cid, &(_, vreg)) in &self.first {
            class_to_vreg.insert_single(cid, vreg);
        }
        let emitted_in = self.first.into_iter().map(|(cid, (block, _))| (cid, block));
        (class_to_vreg, emitted_in.collect())
    }
}

/// Build the per-block `VRegInst` lists and everything derived from that choice.
pub(super) fn linearize(
    func: &Function,
    egraph: &EGraph,
    extraction: &ExtractionResult,
    block_param_map: &BTreeMap<(BlockId, u32), ClassId>,
    extra_roots: &ExtraRoots,
) -> Linearized {
    // Build per-block VRegInst lists with a shared class_to_vreg map.
    //
    // We process blocks in RPO order so that loop headers come before loop
    // bodies and dominant definitions are visited before their uses.
    // Classes shared between blocks are only emitted by the first block that
    // reaches them (DFS deduplication).
    // The map starts empty, so that the walk assigns the VRegs of parameters too
    // and their instructions appear in the schedule regalloc reads.
    let rpo_order = compute_rpo(func);
    let block_preds = cfg::predecessor_indices(func);
    let idom = compute_idom(func, &rpo_order);
    let mut scope = Scope::new(func.blocks.len());
    let mut next_vreg: u32 = 0;

    // Every block param's VReg, recorded as linearization decides it -- both the
    // fresh ones above and the ones that reuse an inst already in the block.
    //
    // `edge_copies` needs the destination of each phi copy, and re-deriving
    // it from `class_to_vreg` at the target's entry does not survive the
    // splitter: a cross-block slot spill truncates the class's segment to the
    // defining block, and every later block that carries the class as a param
    // then resolves to nothing ("param class ... not in class_to_vreg", 9 of 40
    // generated programs at -O1). The decision is made here and only here, so
    // it is recorded here rather than reconstructed downstream.
    let mut block_param_vregs: BTreeMap<(BlockId, u32), VReg> = BTreeMap::new();

    // A division leaves its quotient in RAX and its remainder in RDX; the pair
    // VReg holds neither. Only the projections adjacent to the division read
    // those registers, so a projection in another block would take whatever that
    // block last put there -- these classes are re-emitted per block, as flags
    // are and for the same reason. Collected once: the test below runs for every
    // (block, emitted class) pair, where a lookup in the whole extraction costs
    // more than the whole set of divisions.
    let div_classes: BTreeSet<ClassId> = extraction
        .choices
        .iter()
        .filter(|(_, node)| node.op.uses_rax_rdx())
        .map(|(cid, _)| *cid)
        .collect();

    // Where each class is emitted, when that is not the first block to name it.
    //
    // **A class is one expression, and it should be computed once in a block
    // that reaches every use.** Emitting it in the first block that happens to
    // name it puts it in the wrong place whenever two siblings both use it:
    // neither dominates the other, so the second re-emits, and a diamond whose
    // arms share a computation pays for it twice. The e-graph already made the
    // two arms one class -- cross-block CSE is not the missing part -- so what
    // is left is purely *placement*.
    //
    // The entry block's parameters were already fixed this way, one op at a
    // time: "a param that two sibling branches both read gets re-emitted in
    // each ... emitting at entry, which dominates everything, leaves exactly
    // one VReg per parameter." This is that rule for every class, with the
    // nearest common dominator in place of the entry block.
    //
    // Not hoisted: anything already re-emitted per block on purpose. Flags do
    // not survive a block boundary and a division's results live in RAX and
    // RDX, so those classes are placed where they are used and stay there.
    let traps = traps::computed_with_a_trap(egraph, extraction);
    let placement = class_placement(
        func,
        &rpo_order,
        &idom,
        extraction,
        egraph,
        block_param_map,
        extra_roots,
        &div_classes,
        &traps,
    );

    // EFLAGS: any arithmetic instruction clobbers them. A division's pair lives
    // in RAX and RDX, which no block boundary preserves.
    let block_local = |cid: ClassId| {
        let ty = &egraph.classes[cid.0 as usize].ty;
        matches!(ty, Type::Flags)
            || matches!(ty, Type::Pair(_, b) if **b == Type::Flags)
            || div_classes.contains(&cid)
    };

    let mut block_vreg_insts: Vec<Vec<VRegInst>> = vec![Vec::new(); func.blocks.len()];
    let mut block_snapshots = vec![ClassVRegMap::new(); func.blocks.len()];
    // VReg -> type, accumulated as each VReg is minted.
    let mut vreg_types: BTreeMap<VReg, Type> = BTreeMap::new();
    let fields = field_addresses(func, egraph, extraction);
    let mut folded_addrs: Vec<BTreeMap<ClassId, AddrFold>> =
        vec![BTreeMap::new(); func.blocks.len()];
    for &block_idx in &rpo_order {
        scope.enter(block_idx, &idom);

        let block = &func.blocks[block_idx];
        // What the block computes besides what its own effects name: its
        // parameters, so that they get VRegs, what LICM hoisted here, and the
        // classes it is the nearest common dominator of the users of.
        let mut roots: Vec<ClassId> = (0..block.param_types.len() as u32)
            .filter_map(|pidx| block_param_map.get(&(block.id, pidx)).copied())
            .collect();
        roots.extend(extra_roots.get(&block_idx).into_iter().flatten());
        roots.extend(placement.get(&block_idx).into_iter().flatten());
        roots.retain(|&c| !fields.contains(&egraph.unionfind.find_immutable(c)));
        // Every parameter is a root of the entry block, whether or not the entry
        // block uses it.
        //
        // A Param op names a value the ABI already placed in a register; it
        // computes nothing. Emitted lazily in the first block that happens to
        // use it, a param that two sibling branches both read gets re-emitted in
        // each -- neither emitter dominates the other -- and only one of the two
        // VRegs carries the ABI precolor. The other is free to land anywhere, so
        // `movsd xmm0,xmm1` would "copy" a parameter out of a register that
        // never held it. Emitting at entry, which dominates everything, leaves
        // exactly one VReg per parameter.
        if block_idx == 0 {
            let params = func.param_class_ids.iter();
            roots.extend(params.map(|&cid| egraph.unionfind.find_immutable(cid)));
        }
        let steps = own_steps(block, egraph, extraction, block_param_map);
        let folds = fold_addresses(block, egraph, extraction, &scope, &roots, (&steps, &fields));
        roots.extend(collect_block_roots(block, egraph));
        roots.retain(|c| !folds.contains_key(c) || steps.contains(c));
        for fold in folds.values() {
            if let FoldBase::Class(base) = fold.base {
                roots.push(base);
            }
            roots.extend(fold.index);
        }
        roots.sort_by_key(|c| c.0);
        roots.dedup();
        folded_addrs[block_idx] = folds;

        let arrives: Vec<bool> = (0..block.param_types.len() as u32)
            .map(|pidx| {
                let class = block_param_map.get(&(block.id, pidx));
                class.is_some_and(|&cid| {
                    let canon = egraph.unionfind.find_immutable(cid);
                    scope.has(canon)
                })
            })
            .collect();
        let (mut insts, newly_emitted) =
            vreg_insts_for_block(extraction, &roots, &mut scope.class_to_vreg, &mut next_vreg);

        // Every VReg this block minted, recorded with its class's type here and
        // not later: a re-emission's VReg is about to be replaced in the map by
        // the one its class had before -- the restore below, and for a flags
        // class every block does it -- after which only this block's snapshot
        // still names it. Reading the types back out of the snapshots afterwards
        // means reading the whole function once per block.
        for &cid in &newly_emitted {
            if let Some(vreg) = scope.class_to_vreg.lookup_any(cid) {
                let canon = egraph.unionfind.find_immutable(cid);
                vreg_types.insert(vreg, egraph.class(canon).ty.clone());
            }
        }

        for pidx in 0..block.param_types.len() as u32 {
            let Some(&cid) = block_param_map.get(&(block.id, pidx)) else {
                continue;
            };
            let canon = egraph.unionfind.find_immutable(cid);
            let entry = ProgramPoint::block_entry(block_idx);
            let Some(vreg) = scope.class_to_vreg.lookup(canon, entry) else {
                continue;
            };
            let passes_through = arrives[pidx as usize] && block_preds[block_idx].len() <= 1;
            let vreg = param_vreg(
                block,
                pidx,
                vreg,
                passes_through,
                &mut insts,
                &mut next_vreg,
            );
            block_param_vregs.insert((block.id, pidx), vreg);
        }
        block_vreg_insts[block_idx] = insts;

        // Taken before the scope is restored: this is the block-local view.
        // Later block lowering uses this so classes re-emitted in a block
        // resolve to that block's VReg, not a stale cross-block one.
        //
        // Only the block's own roots: every question ever asked of a snapshot is
        // "which VReg carries a class this block's effectful ops or terminator
        // name", and those classes are exactly `roots`. The children the
        // emission walk gave VRegs to along the way are named by the schedule,
        // never by the CFG, so copying the whole map here would be a copy of the
        // function per block.
        for &cid in &roots {
            if let Some(vreg) = scope.class_to_vreg.lookup_any(cid) {
                block_snapshots[block_idx].insert_full_range_shared(cid, vreg);
            }
        }
        scope.leave(block_idx, &newly_emitted, block_local);
    }
    let (class_to_vreg, class_emitted_in) = scope.finish();

    // The function-wide map on top of what the blocks recorded as they emitted.
    //
    // Both are needed: a class re-emitted in a later block gets a VReg of its
    // own and the restore above is an `insert_single`, so the function-wide map
    // keeps one re-emission and every other one would be left with no type at
    // all. Lowering derives an operand width from this map and a missing entry
    // falls back to 64 bits, which is a miscompile rather than a pessimism: a
    // flags-only `cmp` on two I32 values came out `cmp r8,rdi`, and `mov edi,-2`
    // had zero-extended, so `14 < -2` compared 14 against 4294967294 and was
    // true.
    vreg_types.extend(build_vreg_types(&class_to_vreg, egraph));

    // Every block parameter's VReg needs a type, including one linearization
    // minted fresh above: it has no e-class entry of its own, and a VReg absent
    // from `vreg_types` makes lowering fall back to 64 bits.
    let block_id_to_idx = cfg::block_id_to_idx(func);
    for (&(bid, pidx), &vreg) in &block_param_vregs {
        let block = &func.blocks[block_id_to_idx[&bid]];
        let ty = block.param_types[pidx as usize].clone();
        vreg_types.insert(vreg, ty);
    }

    Linearized {
        class_to_vreg,
        next_vreg,
        rpo_order,
        block_vreg_insts,
        block_snapshots,
        block_param_vregs,
        vreg_types,
        class_emitted_in,
        idom,
        folded_addrs,
    }
}

/// Returns the addresses `block`'s loads and stores encode themselves.
///
/// An address only this block's loads and stores name, which the block
/// computes itself, is encoded in the accesses: the block emits its base
/// and index and never the address. One with an index that is available from a
/// dominating block stays a register -- folding it would keep two values live
/// across whatever separates the two instead of one. One of `fields` has one
/// value at most and is folded in every block.
fn fold_addresses(
    block: &BasicBlock,
    egraph: &EGraph,
    extraction: &ExtractionResult,
    scope: &Scope,
    other_roots: &[ClassId],
    (steps, fields): (&BTreeSet<ClassId>, &BTreeSet<ClassId>),
) -> BTreeMap<ClassId, AddrFold> {
    let canon = |&c: &ClassId| egraph.unionfind.find_immutable(c);
    let other_roots: BTreeSet<ClassId> = other_roots.iter().map(canon).collect();
    fold_candidates(block, egraph, &other_roots, steps)
        .into_iter()
        .filter(|class| fields.contains(class) || !scope.has(*class))
        .filter_map(|class| Some((class, addr_fold(extraction, class)?)))
        .collect()
}

/// Returns the VReg parameter `pidx` of `block` is in, making `insts` define it
/// as a parameter. `vreg` is the one its class has where the block starts.
///
/// The extraction picks one op per e-class, and `BlockParam` is only meaningful
/// in its own block. An instruction emitted here is turned into one. A class an
/// earlier block emitted is left to cross-block splitting.
fn param_vreg(
    block: &BasicBlock,
    pidx: u32,
    vreg: VReg,
    passes_through: bool,
    insts: &mut Vec<VRegInst>,
    next_vreg: &mut u32,
) -> VReg {
    let ty = block.param_types[pidx as usize].clone();
    let op = Op::Pure(PureOp::BlockParam(block.id, pidx, ty));
    if let Some(inst) = insts.iter_mut().find(|i| i.dst == vreg) {
        inst.op = op;
        inst.operands.clear();
        return vreg;
    }
    if passes_through {
        // A dominating block emitted the class and this block has one
        // predecessor at most: the parameter and that definition are one value,
        // and no phi copy needs storage. A `BlockParam` of its own would be a
        // dead VReg that later users in the block find instead of the live one.
        // With several predecessors each passes its own value by a copy, which
        // takes a VReg local to this block.
        //
        // The parameter's VReg is recorded all the same: once the splitter
        // truncates the definition's segment to its own block, nothing else can
        // name it here.
        return vreg;
    }
    // A block that does not dominate this one emitted the VReg. One of the
    // block's own keeps an outer and an inner loop's parameters apart.
    let fresh = VReg(*next_vreg);
    *next_vreg += 1;
    for operand in insts.iter_mut().flat_map(|inst| &mut inst.operands) {
        if *operand == Some(vreg) {
            *operand = Some(fresh);
        }
    }
    insts.push(VRegInst {
        dst: fresh,
        op,
        operands: vec![],
        line: Line::NONE,
    });
    fresh
}

// ── Tests ─────────────────────────────────────────────────────────────────────

/// A subtree cheaper than this is re-emitted where it is used rather than
/// placed above its users: one spill store and one reload is what hoisting
/// risks, and the splitter prices that pair at 5.0.
const PLACEMENT_MIN_COST: f64 = 5.0;

/// A block that emits a class for the blocks below it that need it.
#[derive(Clone, Copy)]
struct Home {
    block: usize,
    /// Whether the block needs the class itself, and so emits it anyway.
    needs_it: bool,
}

/// Adds `block`, which needs the class, to the homes the class has so far. Returns whether that
/// changed them, which it does not where one of them already dominates the block.
///
/// Blocks share a home at their nearest common dominator, unless that ends in a `Switch` and
/// each is behind a way out of its own. A run takes one of those ways, and what the others
/// need would be computed, and mostly spilled, for nothing.
fn add_home(
    homes: &mut SmallVec<[Home; 1]>,
    block: usize,
    common_dominator: impl Fn(usize, usize) -> Option<usize>,
    dominates: impl Fn(usize, usize) -> bool,
    ends_in_switch: impl Fn(usize) -> bool,
) -> bool {
    let covers = |home: &Home| home.block != block && dominates(home.block, block);
    if homes.iter().any(covers) {
        return false;
    }
    let mut home = Home {
        block,
        needs_it: true,
    };
    // A shared home is higher up, where it can take in one that stood apart.
    let shared = |home: Home, other: Home| {
        let above = common_dominator(home.block, other.block)?;
        let found = [home, other].into_iter().find(|h| h.block == above);
        if found.is_none() && ends_in_switch(above) {
            return None;
        }
        Some(Home {
            block: above,
            needs_it: found.is_some_and(|h| h.needs_it),
        })
    };
    while let Some((at, above)) = homes
        .iter()
        .enumerate()
        .find_map(|(at, &other)| Some((at, shared(home, other)?)))
    {
        homes.swap_remove(at);
        home = above;
    }
    homes.push(home);
    true
}

/// The blocks each class is emitted in: the nearest common dominator of every
/// block that needs it, or one for each case of a switch ([`add_home`]).
///
/// Returns only the classes whose placement differs from the block that would
/// otherwise emit them, keyed by that block, so the emission walk adds them to
/// its roots and everything else is untouched.
///
/// **Needing a class is transitive.** A block that names a root needs the whole
/// subtree the extraction chose for it, so the walk below closes over
/// `children`. That also makes the result consistent by construction: a child is
/// needed everywhere its parent is, so the child's nearest common dominator
/// dominates the parent's, and every operand is in scope where its consumer is
/// emitted.
///
/// A class placed above every block that uses it is live from there to its last
/// use, where re-emitting kept each copy's range short. That is the same trade
/// rematerialization makes in the other direction, and it is why this is judged
/// on measurement rather than on being obviously right.
#[allow(clippy::too_many_arguments)]
fn class_placement(
    func: &Function,
    rpo_order: &[usize],
    idom: &[Option<usize>],
    extraction: &ExtractionResult,
    egraph: &EGraph,
    block_param_map: &BTreeMap<(BlockId, u32), ClassId>,
    extra_roots: &ExtraRoots,
    div_classes: &BTreeSet<ClassId>,
    traps: &BTreeSet<ClassId>,
) -> BTreeMap<usize, Vec<ClassId>> {
    let mut rpo_pos = vec![usize::MAX; func.blocks.len()];
    for (pos, &b) in rpo_order.iter().enumerate() {
        rpo_pos[b] = pos;
    }
    let dom = DomOrder::new(idom);
    // The nearest block that dominates both, walking up from the home, which has moved up
    // already. `None` where either block is unreachable and so in no dominator tree.
    let ncd = |block: usize, mut home: usize| -> Option<usize> {
        if block != home && (rpo_pos[block] == usize::MAX || rpo_pos[home] == usize::MAX) {
            return None;
        }
        while !dom.dominates(home, block) {
            home = idom[home]?;
        }
        Some(home)
    };
    let dominates = |a: usize, b: usize| dom.dominates(a, b);

    let ends_in_switch =
        |b: usize| matches!(func.blocks[b].ops.last(), Some(EffectfulOp::Switch { .. }));

    let mut homes_of: BTreeMap<ClassId, SmallVec<[Home; 1]>> = BTreeMap::new();
    let mut stack: Vec<ClassId> = Vec::new();
    let mut seen_here: BTreeSet<ClassId> = BTreeSet::new();

    // The blocks nearest the entry in the dominator tree come first. A home then soon is
    // where it ends up. From the deepest block on, each further one would move the homes of
    // everything it shares with the last by one step.
    let mut depth = vec![0usize; func.blocks.len()];
    for &block in rpo_order {
        depth[block] = idom[block].map_or(0, |above| depth[above] + 1);
    }
    let mut outermost_first = rpo_order.to_vec();
    outermost_first.sort_by_key(|&block| depth[block]);

    for block_idx in outermost_first {
        let block = &func.blocks[block_idx];
        let mut roots = cfg::collect_block_roots(block, egraph);
        for pidx in 0..block.param_types.len() as u32 {
            if let Some(&cid) = block_param_map.get(&(block.id, pidx)) {
                roots.push(cid);
            }
        }
        if let Some(hoisted) = extra_roots.get(&block_idx) {
            roots.extend(hoisted.iter().copied());
        }
        if block_idx == 0 {
            roots.extend(
                func.param_class_ids
                    .iter()
                    .map(|&cid| egraph.unionfind.find_immutable(cid)),
            );
        }

        seen_here.clear();
        stack.extend(roots);
        while let Some(cid) = stack.pop() {
            if !seen_here.insert(cid) {
                continue;
            }
            let homes = homes_of.entry(cid).or_default();
            // What it is computed from is needed wherever it is, so the homes of that cover
            // this block too.
            if !add_home(homes, block_idx, ncd, dominates, ends_in_switch) {
                continue;
            }
            if let Some(node) = extraction.choices.get(&cid) {
                stack.extend(
                    node.children
                        .iter()
                        .copied()
                        .filter(|c| *c != ClassId::NONE),
                );
            }
        }
    }

    let mut out: BTreeMap<usize, Vec<ClassId>> = BTreeMap::new();
    for (cid, homes) in homes_of {
        // A class re-emitted per block on purpose is not placed. Nor is one that may trap: the
        // block above its users is also above the branch that keeps it from doing so.
        if div_classes.contains(&cid) || traps.contains(&cid) {
            continue;
        }
        let ty = &egraph.classes[cid.0 as usize].ty;
        if matches!(ty, Type::Flags) || matches!(ty, Type::Pair(_, b) if **b == Type::Flags) {
            continue;
        }
        // A block parameter is the block's own, and means nothing anywhere else.
        if matches!(
            extraction.choices.get(&cid).map(|n| &n.op),
            Some(Op::Pure(PureOp::BlockParam(..)))
        ) {
            continue;
        }
        // Only where recomputing costs more than keeping the value live.
        //
        // Placing a class above its users is a trade, not an improvement:
        // computed once, it is then live from the dominator to the last use and
        // the allocator may have to spill it, where re-emitting kept each range
        // inside one block. Unrestricted, the trade loses -- `+6.5%` spills,
        // `+10.1%` reloads, `+13.8%` cycles -- so it is taken only for a subtree
        // dear enough that one store and one reload is the cheaper end of it.
        // The threshold is the splitter's, which prices exactly that pair.
        if extraction
            .choices
            .get(&cid)
            .is_none_or(|n| n.cost <= PLACEMENT_MIN_COST)
        {
            continue;
        }
        for home in homes.iter().filter(|home| !home.needs_it) {
            out.entry(home.block).or_default().push(cid);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::enode::ENode;
    use crate::egraph::extract::{ExtractedNode, VRegInst};
    use crate::test_utils::{branch, function, jump, ret};

    use crate::ir::effectful::{EffOperand, EffectfulOp};
    use crate::ir::function::BasicBlock;

    /// An e-graph of `n` distinct I64 constants, class `i` holding `iconst(i)`.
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

    /// The only extraction an e-graph of constants has: each class's one node,
    /// with every subtree priced at `cost` -- which is the one input placement
    /// reads, since it decides only whether recomputing is dearer than keeping
    /// the value live.
    fn extraction_costing(egraph: &EGraph, cost: f64) -> ExtractionResult {
        ExtractionResult {
            choices: (0..egraph.arena_len() as u32)
                .map(|i| {
                    let class = egraph.class(ClassId(i));
                    (
                        ClassId(i),
                        ExtractedNode {
                            op: class.nodes[0].op.clone(),
                            children: vec![],
                            cost,
                            line: Line::NONE,
                        },
                    )
                })
                .collect(),
        }
    }

    /// Blocks 0..n, block `i` carrying `ops[i]`, ids equal to indices.
    fn func_with(ops: Vec<Vec<EffectfulOp>>, param_class_ids: Vec<ClassId>) -> Function {
        let blocks = ops
            .into_iter()
            .enumerate()
            .map(|(i, ops)| BasicBlock {
                id: i as BlockId,
                param_types: vec![],
                param_vregs: vec![],
                rare: false,
                ops,
            })
            .collect::<Vec<_>>();
        let mut func = function("f", blocks);
        func.param_types = vec![Type::I64.into(); param_class_ids.len()];
        func.param_class_ids = param_class_ids;
        func
    }

    /// A store naming `class` as both its address and its value, so a block
    /// carrying one names exactly that class and nothing else.
    fn store(class: ClassId) -> EffectfulOp {
        EffectfulOp::Store {
            addr: EffOperand::Class(class),
            ty: Type::I64,
            val: EffOperand::Class(class),
            line: Line::NONE,
        }
    }

    fn run(func: &Function, egraph: &EGraph) -> Linearized {
        run_costing(func, egraph, 0.0)
    }

    fn run_costing(func: &Function, egraph: &EGraph, cost: f64) -> Linearized {
        linearize(
            func,
            egraph,
            &extraction_costing(egraph, cost),
            &BTreeMap::new(),
            &ExtraRoots::new(),
        )
    }

    /// Whether `block` emitted an instruction for `class`, asked of the block's
    /// own snapshot rather than the function-wide map.
    fn emits(lin: &Linearized, block_idx: usize, class: ClassId) -> bool {
        let Some(vreg) = lin.block_snapshots[block_idx].lookup_any(class) else {
            return false;
        };
        lin.block_vreg_insts[block_idx]
            .iter()
            .any(|i: &VRegInst| i.dst == vreg)
    }

    /// 0 branches to 1 and 2, both of which name class 1, and both jump to 3.
    fn diamond_naming_class_one() -> (Function, EGraph) {
        let func = func_with(
            vec![
                vec![branch(ClassId(0), 1, 2)],
                vec![store(ClassId(1)), jump(3)],
                vec![store(ClassId(1)), jump(3)],
                vec![ret()],
            ],
            vec![],
        );
        (func, constants(2))
    }

    /// 0 names class 1 and jumps to 1, which names it again.
    fn chain_naming_class_one() -> (Function, EGraph) {
        let func = func_with(
            vec![
                vec![store(ClassId(1)), jump(1)],
                vec![store(ClassId(1)), ret()],
            ],
            vec![],
        );
        (func, constants(2))
    }

    /// A class both arms of a diamond name, and that is dear enough to be worth
    /// keeping live, is emitted once in the block that dominates them.
    ///
    /// Neither arm dominates the other, so emitting in the first block to *name*
    /// the class makes the second re-emit and the diamond pay twice. The nearest
    /// common dominator of the two arms is block 0, which reaches both.
    #[test]
    fn a_costly_class_named_by_both_arms_is_emitted_in_their_dominator() {
        let (func, egraph) = diamond_naming_class_one();
        let lin = run_costing(&func, &egraph, PLACEMENT_MIN_COST + 1.0);

        assert_eq!(
            lin.class_emitted_in[&ClassId(1)],
            0,
            "the class belongs to the block that dominates both arms",
        );
        assert!(emits(&lin, 0, ClassId(1)));
        assert!(!emits(&lin, 1, ClassId(1)), "arm 1 must reuse it");
        assert!(!emits(&lin, 2, ClassId(1)), "arm 2 must reuse it");
        assert_eq!(
            lin.block_snapshots[1].lookup_any(ClassId(1)),
            lin.block_snapshots[2].lookup_any(ClassId(1)),
            "one emission is one VReg, which both arms read",
        );
    }

    /// A cheap one is not: recomputing it in each arm costs less than the one
    /// spill store and reload that holding it across the branch risks. Hoisting
    /// these regardless measured `+6.5%` spills and `+13.8%` cycles.
    #[test]
    fn a_cheap_class_named_by_both_arms_is_re_emitted_in_each() {
        let (func, egraph) = diamond_naming_class_one();
        let lin = run_costing(&func, &egraph, PLACEMENT_MIN_COST);

        assert!(!emits(&lin, 0, ClassId(1)), "block 0 does not name it");
        assert!(emits(&lin, 1, ClassId(1)));
        assert!(emits(&lin, 2, ClassId(1)));
        assert_ne!(
            lin.block_snapshots[1].lookup_any(ClassId(1)),
            lin.block_snapshots[2].lookup_any(ClassId(1)),
            "each arm carries its own",
        );
    }

    fn switch(targets: Vec<BlockId>) -> EffectfulOp {
        EffectfulOp::Switch {
            index: EffOperand::Class(ClassId(0)),
            targets,
            line: Line::NONE,
        }
    }

    /// A costly class that several cases of a switch need is emitted in each of them, and once
    /// for the blocks of one case.
    #[test]
    fn a_costly_class_is_emitted_in_each_case_that_needs_it() {
        let func = func_with(
            vec![
                vec![switch(vec![1, 2, 3])],
                vec![branch(ClassId(0), 4, 5)],
                vec![store(ClassId(1)), ret()],
                vec![ret()],
                vec![store(ClassId(1)), ret()],
                vec![store(ClassId(1)), ret()],
            ],
            vec![],
        );
        let lin = run_costing(&func, &constants(2), PLACEMENT_MIN_COST + 1.0);
        let emitting: Vec<usize> = (0..6).filter(|&b| emits(&lin, b, ClassId(1))).collect();
        assert_eq!(emitting, [1, 2]);
    }

    /// The block that ends in the switch emits what it needs itself, for the cases as well.
    #[test]
    fn a_class_the_switching_block_needs_is_emitted_once() {
        let func = func_with(
            vec![
                vec![store(ClassId(1)), switch(vec![1, 2])],
                vec![store(ClassId(1)), ret()],
                vec![store(ClassId(1)), ret()],
            ],
            vec![],
        );
        let lin = run_costing(&func, &constants(2), PLACEMENT_MIN_COST + 1.0);
        let emitting: Vec<usize> = (0..3).filter(|&b| emits(&lin, b, ClassId(1))).collect();
        assert_eq!(emitting, [0]);
    }

    /// The other half of the same rule: a dominating emitter is reused, so the
    /// later block emits nothing and both snapshots name one VReg.
    #[test]
    fn a_dominating_emitter_is_not_re_emitted() {
        let (func, egraph) = chain_naming_class_one();
        let lin = run(&func, &egraph);

        assert_eq!(lin.class_emitted_in[&ClassId(1)], 0);
        assert!(emits(&lin, 0, ClassId(1)));
        assert!(!emits(&lin, 1, ClassId(1)));
        assert_eq!(
            lin.block_snapshots[0].lookup_any(ClassId(1)),
            lin.block_snapshots[1].lookup_any(ClassId(1)),
        );
    }

    /// A re-emission's VReg is replaced in the function-wide map by the one its
    /// class had before, so only its own block's snapshot still names it. Its
    /// type is recorded as it is minted for that reason, and a VReg absent from
    /// `vreg_types` makes lowering fall back to 64 bits -- a miscompile on a
    /// narrower value, not a pessimism.
    #[test]
    fn every_minted_vreg_has_a_type() {
        for (func, egraph) in [diamond_naming_class_one(), chain_naming_class_one()] {
            let lin = run(&func, &egraph);
            for (block_idx, insts) in lin.block_vreg_insts.iter().enumerate() {
                for inst in insts {
                    assert!(
                        lin.vreg_types.contains_key(&inst.dst),
                        "block {block_idx} minted v{} with no type",
                        inst.dst.0,
                    );
                }
            }
        }
    }

    /// A parameter is a root of the entry block whether or not the entry block
    /// uses it. Emitted lazily instead, a parameter two sibling branches both
    /// read is re-emitted in each -- and only one of the two VRegs carries the
    /// ABI precolor, so the other names a register that never held the value.
    #[test]
    fn a_parameter_is_emitted_once_at_entry_even_when_the_entry_does_not_use_it() {
        let func = func_with(
            vec![
                vec![branch(ClassId(0), 1, 2)],
                vec![store(ClassId(1)), jump(3)],
                vec![store(ClassId(1)), jump(3)],
                vec![ret()],
            ],
            vec![ClassId(1)],
        );
        let lin = run(&func, &constants(2));

        assert_eq!(lin.class_emitted_in[&ClassId(1)], 0);
        assert!(emits(&lin, 0, ClassId(1)));
        let entry = lin.block_snapshots[0].lookup_any(ClassId(1));
        assert!(entry.is_some());
        for arm in [1, 2] {
            assert!(
                !emits(&lin, arm, ClassId(1)),
                "block {arm} re-emitted a parameter"
            );
            assert_eq!(lin.block_snapshots[arm].lookup_any(ClassId(1)), entry);
        }
    }
}
