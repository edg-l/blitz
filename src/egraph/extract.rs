use std::collections::{BTreeMap, BTreeSet};

use smallvec::SmallVec;

use crate::compile::program_point::ProgramPoint;
use crate::egraph::cost::CostModel;
use crate::egraph::egraph::EGraph;
use crate::ir::op::{ClassId, MachOp, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;

// ── ClassVRegMap ──────────────────────────────────────────────────────────────

/// A single live-range segment: the VReg is valid in `[start, end]` (inclusive).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub vreg: VReg,
    pub start: ProgramPoint,
    pub end: ProgramPoint,
}

/// Whether `inner` lies strictly within `outer`.
///
/// Strict on at least one side, so two segments with the same range nest in
/// neither direction and stay ambiguous.
fn nests(inner: &Segment, outer: &Segment) -> bool {
    outer.start <= inner.start
        && inner.end <= outer.end
        && (outer.start < inner.start || inner.end < outer.end)
}

/// Range-keyed map from e-class IDs to virtual registers.
///
/// Each class may have multiple non-overlapping segments once the pressure
/// splitter inserts new VRegs for split live ranges. Before the
/// splitter runs all classes have a single full-range segment spanning
/// `BLOCK_ENTRY(0)..=BLOCK_EXIT(last_block)`.
///
/// An eagerly-maintained inverse index (`vreg_to_class_segs`) allows O(1)
/// reverse lookup `vreg_to_class(vreg, point) -> Option<ClassId>`. VRegs are
/// minted as consecutive indices, so it is keyed by position rather than by a
/// tree: linearization moves a class in and out of the map once per block whose
/// emitter's scope changes, and each such move touched the index too.
#[derive(Debug, Clone, Default)]
pub struct ClassVRegMap {
    /// Forward map: class -> ordered segments.
    segments: BTreeMap<ClassId, SmallVec<[Segment; 2]>>,
    /// Inverse map: vreg -> (class, start, end), indexed by `VReg::0`.
    vreg_to_class_segs: Vec<Option<(ClassId, ProgramPoint, ProgramPoint)>>,
}

impl ClassVRegMap {
    pub fn new() -> Self {
        ClassVRegMap {
            segments: BTreeMap::new(),
            vreg_to_class_segs: Vec::new(),
        }
    }

    /// The inverse index's entry for `vreg`, or `None` when no class claims it.
    fn inverse(&self, vreg: VReg) -> Option<(ClassId, ProgramPoint, ProgramPoint)> {
        *self.vreg_to_class_segs.get(vreg.0 as usize)?
    }

    /// Claim `vreg` for `class` over `[start, end]` in the inverse index.
    fn claim_inverse(
        &mut self,
        vreg: VReg,
        class: ClassId,
        start: ProgramPoint,
        end: ProgramPoint,
    ) {
        let idx = vreg.0 as usize;
        if idx >= self.vreg_to_class_segs.len() {
            self.vreg_to_class_segs.resize(idx + 1, None);
        }
        self.vreg_to_class_segs[idx] = Some((class, start, end));
    }

    /// Drop `vreg`'s entry from the inverse index.
    fn release_inverse(&mut self, vreg: VReg) {
        if let Some(slot) = self.vreg_to_class_segs.get_mut(vreg.0 as usize) {
            *slot = None;
        }
    }

    // ── Construction ─────────────────────────────────────────────────────────

    /// Insert a full-range segment for `class` -> `vreg`.
    ///
    /// Full-range means `BLOCK_ENTRY(0)..=BLOCK_EXIT(u32::MAX as usize)`,
    /// covering all program points in the function. Used during VReg
    /// linearization, before any splitting.
    pub fn insert_full_range(&mut self, class: ClassId, vreg: VReg) {
        let start = ProgramPoint::block_entry(0);
        let end = ProgramPoint {
            block: u32::MAX,
            inst: u32::MAX,
        };
        self.insert_segment(class, vreg, start, end);
    }

    /// Insert a segment `(class, vreg, start, end)`, also updating the inverse index.
    ///
    /// Replaces any existing segment for the same VReg in the inverse index.
    pub fn insert_segment(
        &mut self,
        class: ClassId,
        vreg: VReg,
        start: ProgramPoint,
        end: ProgramPoint,
    ) {
        debug_assert!(
            self.inverse(vreg).is_none_or(|(c, ..)| c == class),
            "VReg {vreg:?} already inserted under a different class"
        );
        self.segments
            .entry(class)
            .or_default()
            .push(Segment { vreg, start, end });
        self.claim_inverse(vreg, class, start, end);
    }

    /// Insert a segment without claiming `vreg` for `class` in the inverse index.
    ///
    /// For a map rebuilt after coalescing, where one surviving VReg legitimately
    /// serves several classes: a phi copy relates the VRegs of two different
    /// classes, so merging them makes both classes name the same register. The
    /// inverse index holds one class per VReg and cannot say that, and the
    /// exclusivity it asserts is worth keeping everywhere else -- so such a map
    /// carries only the forward direction: `vreg_to_class` sees nothing of these
    /// segments.
    /// Insert a full-range segment for `class` -> `vreg`, forward direction only.
    ///
    /// The shape a per-block snapshot wants: it answers `lookup` and nothing
    /// else, and the inverse index is a vector as wide as the highest VReg the
    /// function has minted, which a map holding a handful of classes should not
    /// be paying for.
    pub fn insert_full_range_shared(&mut self, class: ClassId, vreg: VReg) {
        let start = ProgramPoint::block_entry(0);
        let end = ProgramPoint {
            block: u32::MAX,
            inst: u32::MAX,
        };
        self.insert_segment_shared(class, vreg, start, end);
    }

    pub fn insert_segment_shared(
        &mut self,
        class: ClassId,
        vreg: VReg,
        start: ProgramPoint,
        end: ProgramPoint,
    ) {
        self.segments
            .entry(class)
            .or_default()
            .push(Segment { vreg, start, end });
    }

    /// Maps `class` to `vreg` at every point, replacing the segments it had and
    /// taking `vreg` from any other class.
    pub fn insert_single(&mut self, class: ClassId, vreg: VReg) {
        // One `entry` for the class rather than a get, a remove and an insert:
        // linearize's scope restore calls this once per class per block, so each
        // extra descent of the tree is paid block-count times.
        let segs = self.segments.entry(class).or_default();
        let released: SmallVec<[VReg; 2]> = segs.drain(..).map(|seg| seg.vreg).collect();
        let start = ProgramPoint::block_entry(0);
        let end = ProgramPoint {
            block: u32::MAX,
            inst: u32::MAX,
        };
        segs.push(Segment { vreg, start, end });
        for released in released {
            self.release_inverse(released);
        }
        // The claim overwrites whatever class previously held `vreg`:
        // insert_single is an explicit overwrite and may legitimately move a
        // VReg to a new class.
        self.claim_inverse(vreg, class, start, end);
    }

    // ── Lookup ───────────────────────────────────────────────────────────────

    /// Return the VReg covering `point` for `class`, or `None`.
    ///
    /// When several segments cover the point, the narrowest one wins. Segments
    /// nest rather than tile: a value spilled to a slot keeps its own segment
    /// (it may still be live-out, and the allocator keeps its register for that
    /// reason), while each reload the splitter inserts covers only the few
    /// instructions from its own def to its use. Inside that window the reload
    /// register is the one holding the value, so the more specific segment is
    /// the answer.
    ///
    /// In `debug_assertions` builds, panics when two covering segments merely
    /// *cross* (neither contains the other) or share a range, which is
    /// genuinely ambiguous rather than a nesting.
    pub fn lookup(&self, class: ClassId, point: ProgramPoint) -> Option<VReg> {
        let segs = self.segments.get(&class)?;
        let mut found: Option<&Segment> = None;
        for seg in segs.iter() {
            if seg.start > point || point > seg.end {
                continue;
            }
            match found {
                None => found = Some(seg),
                Some(best) => {
                    debug_assert!(
                        nests(seg, best) || nests(best, seg),
                        "ClassVRegMap: class {class:?} has overlapping segments at point \
                         {point:?} that do not nest: v{} [{:?}..{:?}] and v{} [{:?}..{:?}]",
                        best.vreg.0,
                        best.start,
                        best.end,
                        seg.vreg.0,
                        seg.start,
                        seg.end,
                    );
                    if nests(seg, best) {
                        found = Some(seg);
                    }
                }
            }
        }
        found.map(|s| s.vreg)
    }

    /// Describe two segments covering `point` that neither nest, or `None` when
    /// [`Self::lookup`] can answer unambiguously.
    ///
    /// The same condition `lookup` asserts on, as a value rather than a panic.
    /// A caller that is merely *asking* a question the map has never been asked
    /// before -- the CFG/schedule agreement check asks at points no pass does --
    /// should report the ambiguity as its own finding, not abort in the map.
    pub fn lookup_ambiguity(&self, class: ClassId, point: ProgramPoint) -> Option<String> {
        let segs = self.segments.get(&class)?;
        let mut found: Option<&Segment> = None;
        for seg in segs.iter() {
            if seg.start > point || point > seg.end {
                continue;
            }
            match found {
                None => found = Some(seg),
                Some(best) => {
                    if !nests(seg, best) && !nests(best, seg) {
                        return Some(format!(
                            "class {class:?} has segments at {point:?} that do not nest: \
                             v{} [{:?}..{:?}] and v{} [{:?}..{:?}]",
                            best.vreg.0, best.start, best.end, seg.vreg.0, seg.start, seg.end,
                        ));
                    }
                    if nests(seg, best) {
                        found = Some(seg);
                    }
                }
            }
        }
        None
    }

    /// Return ANY VReg for `class`, or `None`.
    ///
    /// For use by printers and legacy callers that don't have a natural program
    /// point. Returns the VReg from the first segment.
    pub fn lookup_any(&self, class: ClassId) -> Option<VReg> {
        self.segments.get(&class)?.first().map(|s| s.vreg)
    }

    /// Use `lookup(class, point)` or `lookup_any(class)` instead.
    ///
    /// Delegates to `lookup_any`.
    #[deprecated(
        since = "0.0.0",
        note = "use lookup(class, point) or lookup_any(class)"
    )]
    pub fn lookup_single(&self, class: ClassId) -> Option<VReg> {
        self.lookup_any(class)
    }

    /// Inverse lookup: return the ClassId covering `vreg` at `point`, or `None`.
    ///
    /// Uses the eagerly-maintained inverse index for O(log n) lookup.
    pub fn vreg_to_class(&self, vreg: VReg, point: ProgramPoint) -> Option<ClassId> {
        let (class, start, end) = self.inverse(vreg)?;
        if start <= point && point <= end {
            Some(class)
        } else {
            None
        }
    }

    // ── Mutation ─────────────────────────────────────────────────────────────

    /// Shrink a segment's start forward to `new_start`.
    ///
    /// Updates both the forward `segments` storage and the inverse
    /// `vreg_to_class_segs` index atomically so stale entries are impossible.
    /// After this call, `lookup(class, p)` returns `None` for any `p < new_start`
    /// and `vreg_to_class(vreg, p)` also returns `None` for `p < new_start`.
    pub fn truncate_segment_start(&mut self, vreg: VReg, new_start: ProgramPoint) {
        let Some((class, _old_start, end)) = self.inverse(vreg) else {
            return;
        };
        // Update inverse index.
        self.claim_inverse(vreg, class, new_start, end);
        // Update forward segments.
        if let Some(segs) = self.segments.get_mut(&class) {
            for seg in segs.iter_mut() {
                if seg.vreg == vreg {
                    seg.start = new_start;
                    break;
                }
            }
        }
    }

    /// Shrink a VReg's segment so it ends at `new_end` instead of its current end.
    ///
    /// Used by the cross-block splitter to shorten a spilled VReg's live range so
    /// that `class_to_vreg.lookup(class, block_exit)` no longer returns the
    /// original VReg, allowing a reload VReg's segment to cover the terminator point.
    pub fn truncate_segment_end(&mut self, vreg: VReg, new_end: ProgramPoint) {
        let Some((class, start, _old_end)) = self.inverse(vreg) else {
            return;
        };
        // Update inverse index.
        self.claim_inverse(vreg, class, start, new_end);
        // Update forward segments.
        if let Some(segs) = self.segments.get_mut(&class) {
            for seg in segs.iter_mut() {
                if seg.vreg == vreg {
                    seg.end = new_end;
                    break;
                }
            }
        }
    }

    /// Remove the entry for `class` (all its segments). Returns the VReg of the
    /// first segment if present. Also removes from the inverse index.
    pub fn remove(&mut self, class: ClassId) -> Option<VReg> {
        let segs = self.segments.remove(&class)?;
        let first_vreg = segs.first().map(|s| s.vreg);
        for seg in segs.iter() {
            self.release_inverse(seg.vreg);
        }
        first_vreg
    }

    // ── Iteration ────────────────────────────────────────────────────────────

    /// Iterate over all `(ClassId, VReg)` pairs (one per segment).
    ///
    /// For multi-segment classes this yields one entry per segment.
    pub fn iter(&self) -> impl Iterator<Item = (ClassId, VReg)> + '_ {
        self.segments
            .iter()
            .flat_map(|(&c, segs)| segs.iter().map(move |s| (c, s.vreg)))
    }

    /// Iterate over all `(ClassId, VReg, start, end)` segment tuples.
    pub fn iter_segments(
        &self,
    ) -> impl Iterator<Item = (ClassId, VReg, ProgramPoint, ProgramPoint)> + '_ {
        self.segments
            .iter()
            .flat_map(|(&c, segs)| segs.iter().map(move |s| (c, s.vreg, s.start, s.end)))
    }

    /// Iterate over all ClassIds that have at least one segment.
    pub fn keys(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.segments.keys().copied()
    }

    /// Returns `true` if `class` has at least one segment.
    pub fn contains(&self, class: ClassId) -> bool {
        self.segments.contains_key(&class)
    }

    /// Returns the number of classes (not segments) in the map.
    pub fn len(&self) -> usize {
        self.segments.len()
    }

    /// Returns `true` if the map has no entries.
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }
}

// ── Extraction error ──────────────────────────────────────────────────────────

/// Returned when an e-class has no finite-cost node (no legal x86-64 lowering).
#[derive(Debug)]
pub struct ExtractionError {
    pub class_id: ClassId,
    pub ops: Vec<Op>,
    pub message: String,
}

impl std::fmt::Display for ExtractionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ExtractionError {}

// ── Extraction result ─────────────────────────────────────────────────────────

/// The chosen extraction for a single e-class.
#[derive(Debug, Clone)]
pub struct ExtractedNode {
    /// The chosen op.
    pub op: Op,
    /// Canonical class IDs of children (may include `ClassId::NONE` sentinels).
    pub children: Vec<ClassId>,
    /// Total cost: own node cost + sum of children costs.
    pub cost: f64,
    /// The class's source line.
    pub line: Line,
}

/// Maps e-class ID to the chosen extraction for that class.
#[derive(Debug)]
pub struct ExtractionResult {
    pub choices: BTreeMap<ClassId, ExtractedNode>,
}

impl ExtractionResult {
    /// The classes the choices need for `roots`.
    fn needed(&self, egraph: &EGraph, roots: &[ClassId]) -> BTreeSet<ClassId> {
        let mut needed = BTreeSet::new();
        let mut left: Vec<ClassId> = roots.to_vec();
        while let Some(class) = left.pop() {
            let class = egraph.unionfind.find_immutable(class);
            if let Some(chosen) = self.choices.get(&class)
                && needed.insert(class)
            {
                left.extend(&chosen.children);
            }
        }
        needed
    }

    /// Compares `x & y` with zero where the function needs its value as well, instead of
    /// testing `x` against `y` beside it.
    ///
    /// The `test` saves the `and`. Where that stays, it only keeps `x` in a register for longer,
    /// and the flags of the `and` would have done. The cost of a node cannot say which case
    /// it is, as it does not know what else reads its operands.
    ///
    /// `refused` is what extraction was not to choose.
    pub fn compare_masks_in_use(
        &mut self,
        egraph: &EGraph,
        roots: &[ClassId],
        refused: &BTreeSet<(ClassId, usize)>,
    ) {
        let is_test = |chosen: &ExtractedNode| {
            matches!(
                chosen.op,
                Op::Mach(MachOp::X86Test { .. } | MachOp::X86TestI { .. })
            )
        };
        if !self.choices.values().any(is_test) {
            return;
        }
        let needed = self.needed(egraph, roots);
        for (&class, chosen) in &mut self.choices {
            if !is_test(chosen) {
                continue;
            }
            let nodes = egraph.class(class).nodes.iter().enumerate();
            let mut compares = nodes.filter(|&(i, node)| {
                matches!(node.op, Op::Mach(MachOp::X86CmpI { imm: 0, .. }))
                    && !refused.contains(&(class, i))
            });
            let compare = compares.find_map(|(_, node)| {
                let masked = egraph.unionfind.find_immutable(node.children[0]);
                needed.contains(&masked).then_some((node, masked))
            });
            if let Some((node, masked)) = compare {
                chosen.op = node.op.clone();
                chosen.children = vec![masked];
            }
        }
    }
}

// ── Bottom-up extractor ───────────────────────────────────────────────────────

/// Which node extraction keeps when a class offers several legal ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractPolicy {
    /// The cheapest subtree by the cost model.
    Cheapest,
    /// The first node in the class with an x86-64 form whose children could be
    /// extracted. A class's nodes are in creation order and instruction
    /// selection runs on every node as it is created, so this is in practice
    /// the direct selection of the operation as written, before any rewrite
    /// rule's alternative. The second implementation of extraction: no cost
    /// model, and none of the rewrites' results unless nothing else is legal,
    /// so a rewrite that changes a value is a difference against `Cheapest`.
    ///
    /// Creation order holds until `EGraph::rebuild` runs, which sorts every
    /// class's nodes by `ENode`'s derived `Ord`, and so by the order `Op`'s
    /// variants are declared in. A variant added mid-enum therefore changes
    /// which node is first in classes that never hold it: add new ones last.
    FirstLegal,
}

/// Extract the cheapest subtree reachable from each root class.
///
/// Uses bottom-up dynamic programming: each class is processed once and its
/// result is memoized so shared sub-expressions are not duplicated.
///
/// Returns `Err` if any reachable class has only infinite-cost nodes.
pub fn extract(
    egraph: &EGraph,
    roots: &[ClassId],
    cost_model: &CostModel,
) -> Result<ExtractionResult, ExtractionError> {
    let refused = BTreeSet::new();
    extract_with_policy(egraph, roots, cost_model, ExtractPolicy::Cheapest, &refused)
}

/// `extract` under `policy`, without the nodes in `refused`: the class, and the position in it.
pub fn extract_with_policy(
    egraph: &EGraph,
    roots: &[ClassId],
    cost_model: &CostModel,
    policy: ExtractPolicy,
    refused: &BTreeSet<(ClassId, usize)>,
) -> Result<ExtractionResult, ExtractionError> {
    // Canonicalize roots.
    let roots: Vec<ClassId> = roots
        .iter()
        .map(|r| egraph.unionfind.find_immutable(*r))
        .collect();

    // Discover all reachable classes in DFS post-order so we process children
    // before parents (bottom-up).
    let order = reachable_postorder(egraph, &roots);

    let mut memo: BTreeMap<ClassId, ExtractedNode> = BTreeMap::new();

    // Iterative extraction: repeat until all classes are extracted or no progress.
    // This handles cycles from constant-folding merges (e.g., And(a, b) where b
    // was merged into the result class).
    //
    // Worst-case complexity: at most O(|classes|) iterations. Each iteration that
    // makes progress extracts at least one new class (increasing memo.len()), so
    // the loop terminates after at most |order| rounds, or earlier if no progress
    // is made (stuck on unresolvable cycles).
    let mut remaining: Vec<ClassId> = order;
    loop {
        let prev_len = memo.len();
        let mut still_remaining = Vec::new();

        for class_id in &remaining {
            if memo.contains_key(class_id) {
                continue;
            }
            let class = egraph.class(*class_id);
            let mut best: Option<ExtractedNode> = None;

            for (i, node) in class.nodes.iter().enumerate() {
                let own_cost = cost_model.cost_in_class(*class_id, i, &node.op);
                if own_cost == f64::INFINITY || refused.contains(&(*class_id, i)) {
                    continue;
                }

                let needs_reg = CostModel::operand_needs_register(&node.op);
                let mut child_cost_sum = 0.0;
                let mut children_canonical: Vec<ClassId> = Vec::with_capacity(node.children.len());
                let mut ok = true;

                for &child in &node.children {
                    if child == ClassId::NONE {
                        children_canonical.push(ClassId::NONE);
                        continue;
                    }
                    let canon = egraph.unionfind.find_immutable(child);
                    children_canonical.push(canon);
                    match memo.get(&canon) {
                        Some(ext) => {
                            child_cost_sum += ext.cost;
                            if needs_reg && is_constant(&ext.op) {
                                child_cost_sum += cost_model.const_materialization();
                            }
                            // An address folds into the access that uses it. Any
                            // other reader wants it in a register, which takes a
                            // `lea`.
                            if needs_reg && matches!(ext.op, Op::Pure(PureOp::Addr { .. })) {
                                child_cost_sum += cost_model.cost(&Op::Mach(MachOp::X86Lea2));
                            }
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }

                if !ok {
                    continue;
                }

                let total = own_cost + child_cost_sum;
                let candidate = ExtractedNode {
                    op: node.op.clone(),
                    children: children_canonical,
                    cost: total,
                    line: egraph.class(*class_id).line,
                };

                if cost_model.is_forced(egraph, *class_id, node) {
                    best = Some(candidate);
                    break;
                }
                let dominated = match &best {
                    None => true,
                    Some(prev) if policy == ExtractPolicy::Cheapest && total < prev.cost => true,
                    // On ties, prefer non-BlockParam. BlockParam is only valid
                    // in its specific block; the per-block fixup in compile/mod.rs
                    // ensures the right block gets BlockParam VRegInsts.
                    Some(prev)
                        if (total == prev.cost || policy == ExtractPolicy::FirstLegal)
                            && matches!(prev.op, Op::Pure(PureOp::BlockParam(..)))
                            && !matches!(candidate.op, Op::Pure(PureOp::BlockParam(..))) =>
                    {
                        true
                    }
                    _ => false,
                };
                if dominated {
                    best = Some(candidate);
                }
            }

            match best {
                Some(ext) => {
                    memo.insert(*class_id, ext);
                }
                None => {
                    still_remaining.push(*class_id);
                }
            }
        }

        if still_remaining.is_empty() || memo.len() == prev_len {
            // Either all extracted, or no progress (stuck).
            remaining = still_remaining;
            break;
        }
        remaining = still_remaining;
    }

    // Report error for any unextracted classes.
    if let Some(class_id) = remaining.first() {
        let class = egraph.class(*class_id);
        let ops: Vec<Op> = class.nodes.iter().map(|n| n.op.clone()).collect();
        let op_names: Vec<String> = ops.iter().map(|o| format!("{o:?}")).collect();
        return Err(ExtractionError {
            class_id: *class_id,
            ops,
            message: format!(
                "e-class {:?}: no legal x86-64 lowering for {}",
                class_id,
                op_names.join(", ")
            ),
        });
    }

    Ok(ExtractionResult { choices: memo })
}

// ── Constrained extraction ────────────────────────────────────────────────────

/// Returns `true` for the constant leaves, which the cost model prices at 0.0
/// on the assumption that they are an immediate field of whatever reads them.
fn is_constant(op: &Op) -> bool {
    matches!(
        op,
        Op::Pure(PureOp::Iconst(..)) | Op::Pure(PureOp::Fconst(..))
    )
}

/// Returns `true` for ops that are always safe to rematerialize at any point:
/// they have zero cost and no children, so they impose no liveness requirements.
fn is_free_remat(op: &Op) -> bool {
    matches!(
        op,
        Op::Pure(PureOp::Iconst(..))
            | Op::Pure(PureOp::Fconst(..))
            | Op::Pseudo(PseudoOp::StackAddr(..))
            | Op::Pseudo(PseudoOp::GlobalAddr(..))
            | Op::Pseudo(PseudoOp::ThreadLocalAddr(..))
            | Op::Pure(PureOp::Param(..))
            | Op::Pure(PureOp::BlockParam(..))
    )
}

/// Cost-aware extraction constrained to operands live at a given program point.
///
/// Picks the best `ExtractedNode` for `class` whose transitive children are
/// either (a) already in `live_classes`, or (b) cheaply reconstructible free
/// remat ops (`Iconst`, `Fconst`, `StackAddr`, `GlobalAddr`, `Param`,
/// `BlockParam`). Child costs are taken from `memo` (the full extraction
/// result); if a child is in `live_classes` its marginal cost contribution is
/// treated as 0.
///
/// Returns `None` if no node in the class yields a finite total cost under
/// these constraints.
///
/// Callers that already have a full `ExtractionResult` should use
/// [`extract_at_with_memo`] to avoid the redundant bottom-up pass.
pub fn extract_at(
    egraph: &EGraph,
    class: ClassId,
    live_classes: &BTreeSet<ClassId>,
    cost_model: &CostModel,
) -> Option<ExtractedNode> {
    // Build full memo via standard extraction from class as root.
    let roots = [class];
    let memo = match extract(egraph, &roots, cost_model) {
        Ok(result) => result.choices,
        Err(_) => return None,
    };
    extract_at_with_memo(egraph, class, live_classes, cost_model, &memo)
}

/// Cost-aware extraction constrained to operands live at a given program point,
/// using a pre-computed extraction memo.
///
/// This is the preferred entry point when the caller already holds the full
/// `ExtractionResult` (e.g. the compile pipeline). The `memo` parameter is the
/// `ExtractionResult::choices` map from a prior [`extract`] call covering at
/// least the classes reachable from `class`.
///
/// For each candidate node in the class the total cost is:
/// ```text
/// own_cost + sum(child_cost)
/// ```
/// where `child_cost` is 0 if the child is in `live_classes` (already
/// available), and `memo[child].cost` otherwise. If a required child has no
/// memo entry (unreachable in the prior extraction), the candidate is skipped.
///
/// Nodes whose `own_cost` is 0 AND have no children (free remat ops) are
/// always selectable regardless of `live_classes`.
///
/// Returns `None` if no candidate yields a finite total cost.
pub fn extract_at_with_memo(
    egraph: &EGraph,
    class: ClassId,
    live_classes: &BTreeSet<ClassId>,
    cost_model: &CostModel,
    memo: &BTreeMap<ClassId, ExtractedNode>,
) -> Option<ExtractedNode> {
    let canon = egraph.unionfind.find_immutable(class);
    let eclass = egraph.class(canon);

    let mut best: Option<ExtractedNode> = None;

    for (i, node) in eclass.nodes.iter().enumerate() {
        let own_cost = cost_model.cost_in_class(canon, i, &node.op);
        if own_cost == f64::INFINITY {
            continue;
        }

        // Free-remat leaf: always selectable, no children to check.
        if is_free_remat(&node.op) && node.children.is_empty() {
            let candidate = ExtractedNode {
                op: node.op.clone(),
                children: vec![],
                cost: own_cost,
                line: eclass.line,
            };
            if best
                .as_ref()
                .is_none_or(|b: &ExtractedNode| own_cost < b.cost)
            {
                best = Some(candidate);
            }
            continue;
        }

        // For non-leaf nodes, sum child costs: 0 if live, memo cost otherwise.
        let needs_reg = CostModel::operand_needs_register(&node.op);
        let mut total = own_cost;
        let mut children_canonical: Vec<ClassId> = Vec::with_capacity(node.children.len());
        let mut feasible = true;

        for &child in &node.children {
            if child == ClassId::NONE {
                children_canonical.push(ClassId::NONE);
                continue;
            }
            let child_canon = egraph.unionfind.find_immutable(child);
            children_canonical.push(child_canon);

            if live_classes.contains(&child_canon) {
                // Already live: marginal cost is 0.
            } else {
                // Not live: need to rematerialize; use memo cost.
                match memo.get(&child_canon) {
                    Some(ext) => {
                        if ext.cost == f64::INFINITY {
                            feasible = false;
                            break;
                        }
                        total += ext.cost;
                        if needs_reg && is_constant(&ext.op) {
                            total += cost_model.const_materialization();
                        }
                    }
                    None => {
                        // Child not in memo: unreachable, skip this candidate.
                        feasible = false;
                        break;
                    }
                }
            }
        }

        if !feasible || !total.is_finite() {
            continue;
        }

        let dominated = best.as_ref().is_none_or(|b| total < b.cost);
        if dominated {
            best = Some(ExtractedNode {
                op: node.op.clone(),
                children: children_canonical,
                cost: total,
                line: eclass.line,
            });
        }
    }

    best
}

/// Produce a post-order list of all canonical classes reachable from `roots`.
///
/// Each class appears exactly once (after all its children).
pub(crate) fn reachable_postorder(egraph: &EGraph, roots: &[ClassId]) -> Vec<ClassId> {
    let mut visited: BTreeMap<ClassId, bool> = BTreeMap::new(); // false = on stack, true = done
    let mut order: Vec<ClassId> = Vec::new();

    for &root in roots {
        dfs(egraph, root, &mut visited, &mut order);
    }

    order
}

fn dfs(
    egraph: &EGraph,
    id: ClassId,
    visited: &mut BTreeMap<ClassId, bool>,
    order: &mut Vec<ClassId>,
) {
    if id == ClassId::NONE {
        return;
    }
    let canon = egraph.unionfind.find_immutable(id);
    if visited.contains_key(&canon) {
        return;
    }
    // Mark on-stack (cycle guard — e-graphs are DAGs, but be safe).
    visited.insert(canon, false);

    let class = egraph.class(canon);
    for node in &class.nodes {
        for &child in &node.children {
            if child != ClassId::NONE {
                let child_canon = egraph.unionfind.find_immutable(child);
                dfs(egraph, child_canon, visited, order);
            }
        }
    }

    visited.insert(canon, true);
    order.push(canon);
}

// ── VReg / VRegInst ───────────────────────────────────────────────────────────

/// A virtual register allocated during extraction linearization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(pub u32);

/// An extracted instruction with virtual register operands.
#[derive(Debug, Clone)]
pub struct VRegInst {
    pub dst: VReg,
    pub op: Op,
    /// VReg operands resolved from child ClassIds.
    /// A `None` entry corresponds to a `ClassId::NONE` sentinel.
    pub operands: Vec<Option<VReg>>,
    pub line: Line,
}

/// Convert an `ExtractionResult` to a linear list of `VRegInst`s in
/// dependency order (each def appears before its uses).
///
/// One `VReg` is allocated per extracted class; instructions are emitted in
/// post-order so operands are always defined before they are referenced.
/// Same as `extraction_to_vreg_insts` but also returns the ClassId -> VReg mapping.
pub fn extraction_to_vreg_insts_with_map(
    extraction: &ExtractionResult,
    roots: &[ClassId],
) -> (Vec<VRegInst>, ClassVRegMap) {
    let mut class_to_vreg = ClassVRegMap::new();
    let mut next_vreg: u32 = 0;

    let mut visited: std::collections::BTreeSet<ClassId> = std::collections::BTreeSet::new();
    let mut emit_order: Vec<ClassId> = Vec::new();

    for &root in roots {
        vreg_dfs(
            root,
            extraction,
            &class_to_vreg,
            &mut visited,
            &mut emit_order,
        );
    }

    for &class_id in &emit_order {
        let vreg = VReg(next_vreg);
        next_vreg += 1;
        class_to_vreg.insert_full_range(class_id, vreg);
    }

    let insts = emit_in_order(extraction, &emit_order, &class_to_vreg);

    (insts, class_to_vreg)
}

pub fn extraction_to_vreg_insts(extraction: &ExtractionResult, roots: &[ClassId]) -> Vec<VRegInst> {
    // Assign a VReg to each class in the extraction result.
    let mut class_to_vreg = ClassVRegMap::new();
    let mut next_vreg: u32 = 0;

    // Build emission order: post-order DFS over extraction DAG from roots.
    let mut visited: std::collections::BTreeSet<ClassId> = std::collections::BTreeSet::new();
    let mut emit_order: Vec<ClassId> = Vec::new();

    for &root in roots {
        vreg_dfs(
            root,
            extraction,
            &class_to_vreg,
            &mut visited,
            &mut emit_order,
        );
    }

    // Allocate VRegs in emission order.
    for &class_id in &emit_order {
        let vreg = VReg(next_vreg);
        next_vreg += 1;
        class_to_vreg.insert_full_range(class_id, vreg);
    }

    emit_in_order(extraction, &emit_order, &class_to_vreg)
}

/// The instruction of each class of `order`, whose VRegs `class_to_vreg` holds.
fn emit_in_order(
    extraction: &ExtractionResult,
    order: &[ClassId],
    class_to_vreg: &ClassVRegMap,
) -> Vec<VRegInst> {
    let vreg = |class: ClassId| class_to_vreg.lookup_any(class).unwrap();
    let emit = |&class: &ClassId| {
        let chosen = &extraction.choices[&class];
        let operand = |&child: &ClassId| (child != ClassId::NONE).then(|| vreg(child));
        VRegInst {
            dst: vreg(class),
            op: chosen.op.clone(),
            operands: chosen.children.iter().map(operand).collect(),
            line: chosen.line,
        }
    };
    order.iter().map(emit).collect()
}

/// Build VRegInsts for a specific set of roots, reusing an existing
/// `class_to_vreg` map. New classes encountered that are not yet in the map
/// get fresh VRegs starting from `next_vreg`. Classes already in the map
/// produce no new instruction (they were emitted by a prior call).
///
/// Returns the VRegInsts for the classes newly encountered on this call
/// (i.e., not yet in `class_to_vreg`), in dependency order.
pub fn vreg_insts_for_block(
    extraction: &ExtractionResult,
    roots: &[ClassId],
    class_to_vreg: &mut ClassVRegMap,
    next_vreg: &mut u32,
) -> (Vec<VRegInst>, Vec<ClassId>) {
    // DFS to find emission order for classes not yet visited.
    //
    // A class the map already holds is a stopping point, asked of the map one
    // node at a time rather than copied out of it first: seeding `visited` with
    // every key means a cost proportional to the whole function at every block,
    // where the walk itself only ever touches this block's own cone.
    let mut visited: std::collections::BTreeSet<ClassId> = std::collections::BTreeSet::new();
    let mut emit_order: Vec<ClassId> = Vec::new();

    for &root in roots {
        vreg_dfs(
            root,
            extraction,
            class_to_vreg,
            &mut visited,
            &mut emit_order,
        );
    }

    // Assign new VRegs. `emit_order` holds only classes the map did not have,
    // so this is also the record of what this block emitted.
    for &class_id in &emit_order {
        if !class_to_vreg.contains(class_id) {
            let vreg = VReg(*next_vreg);
            *next_vreg += 1;
            class_to_vreg.insert_full_range(class_id, vreg);
        }
    }

    let insts = emit_in_order(extraction, &emit_order, class_to_vreg);
    (insts, emit_order)
}

/// Build a map from VReg to its IR Type by looking up each VReg's e-class type
/// in the egraph. The egraph stores a `ty: Type` on every e-class, so this is
/// a straightforward lookup rather than a bottom-up type inference pass.
pub fn build_vreg_types(class_to_vreg: &ClassVRegMap, egraph: &EGraph) -> BTreeMap<VReg, Type> {
    let mut vreg_types = BTreeMap::new();
    for (class_id, vreg) in class_to_vreg.iter() {
        let canon = egraph.unionfind.find_immutable(class_id);
        let ty = egraph.class(canon).ty.clone();
        vreg_types.insert(vreg, ty);
    }
    vreg_types
}

fn vreg_dfs(
    id: ClassId,
    extraction: &ExtractionResult,
    have: &ClassVRegMap,
    visited: &mut std::collections::BTreeSet<ClassId>,
    order: &mut Vec<ClassId>,
) {
    if id == ClassId::NONE || !extraction.choices.contains_key(&id) {
        return;
    }
    if have.contains(id) {
        return;
    }
    if !visited.insert(id) {
        return;
    }
    let ext = &extraction.choices[&id];
    for &child in &ext.children {
        if child != ClassId::NONE {
            vreg_dfs(child, extraction, have, visited, order);
        }
    }
    order.push(id);
}

#[cfg(test)]
mod tests {

    use super::*;

    use crate::ir::op::MachOp;
    use crate::ir::types::Type;

    fn iconst(g: &mut EGraph, v: i64) -> ClassId {
        g.add_op(PureOp::Iconst(v, Type::I64), &[])
    }

    /// An opaque I64 value. A constant is not a stand-in for one: the cost model
    /// charges a constant read by an address computation for the `mov` that puts
    /// it in a register.
    fn param(g: &mut EGraph, idx: u32) -> ClassId {
        g.add_op(PureOp::Param(idx, Type::I64), &[])
    }

    fn x86add(g: &mut EGraph, a: ClassId, b: ClassId) -> ClassId {
        g.add_op(MachOp::X86Add, &[a, b])
    }

    fn proj0(g: &mut EGraph, pair: ClassId) -> ClassId {
        g.add_op(PureOp::Proj0, &[pair])
    }

    // E-class with one machine node extracts it.
    #[test]
    fn single_machine_node_extracts() {
        let mut g = EGraph::new();
        let a = iconst(&mut g, 1);
        let b = iconst(&mut g, 2);
        let pair = x86add(&mut g, a, b);
        let result_class = proj0(&mut g, pair);

        let cm = CostModel::new();
        let result = extract(&g, &[result_class], &cm).expect("extraction must succeed");
        assert!(
            result
                .choices
                .contains_key(&g.unionfind.find_immutable(result_class))
        );
    }

    // E-class with generic + machine picks machine (finite cost).
    #[test]
    fn generic_and_machine_picks_machine() {
        let mut g = EGraph::new();
        let a = iconst(&mut g, 10);
        let b = iconst(&mut g, 20);

        // IR-level Add
        let ir_add = g.add_op(PureOp::Add, &[a, b]);

        // Machine X86Add + Proj0
        let pair = x86add(&mut g, a, b);
        let p0 = proj0(&mut g, pair);

        // Merge them into one class
        g.merge(ir_add, p0);
        g.rebuild();

        let canon = g.unionfind.find_immutable(ir_add);
        let cm = CostModel::new();
        let result = extract(&g, &[canon], &cm).expect("should pick machine node");

        let extracted = &result.choices[&canon];
        // The chosen op must not be the generic Add (which has infinite cost)
        assert_ne!(
            extracted.op,
            Op::Pure(PureOp::Add),
            "should not pick generic Add"
        );
    }

    // E-class with only generic nodes fails with diagnostic.
    #[test]
    fn only_generic_nodes_fails() {
        let mut g = EGraph::new();
        let a = iconst(&mut g, 1);
        let b = iconst(&mut g, 2);
        let ir_add = g.add_op(PureOp::Add, &[a, b]);

        let cm = CostModel::new();
        let err = extract(&g, &[ir_add], &cm).expect_err("should fail");
        assert!(err.message.contains("no legal x86-64 lowering"));
        assert!(err.ops.contains(&Op::Pure(PureOp::Add)));
    }

    // VReg linearization produces instructions in def-before-use order.
    #[test]
    fn vreg_insts_def_before_use() {
        let mut g = EGraph::new();
        let a = iconst(&mut g, 1);
        let b = iconst(&mut g, 2);
        let pair = x86add(&mut g, a, b);
        let p0 = proj0(&mut g, pair);

        let cm = CostModel::new();
        let extraction = extract(&g, &[p0], &cm).expect("ok");
        let insts = extraction_to_vreg_insts(&extraction, &[g.unionfind.find_immutable(p0)]);

        // Verify every operand VReg is defined before it is used.
        let mut defined: std::collections::BTreeSet<VReg> = std::collections::BTreeSet::new();
        for inst in &insts {
            for &op in inst.operands.iter().flatten() {
                assert!(
                    defined.contains(&op),
                    "VReg {:?} used before defined (inst op={:?})",
                    op,
                    inst.op
                );
            }
            defined.insert(inst.dst);
        }
    }

    // Load with addressing mode — Addr node is extracted.
    // The e-graph contains Addr{scale:4,disp:0}(base, Proj0(X86Shl(idx, two)))
    // Extraction should pick the Addr node (cost 0) over a plain address.
    #[test]
    fn addr_node_extraction() {
        let mut g = EGraph::with_rules();
        let base = param(&mut g, 0);
        let idx = param(&mut g, 1);
        let two = iconst(&mut g, 2);

        // idx << 2  (= idx * 4)
        let shl = g.add_op(PureOp::Shl, &[idx, two]);

        // base + (idx << 2)
        let addr = g.add_op(PureOp::Add, &[base, shl]);

        let cm = CostModel::new();
        let addr_canon = g.unionfind.find_immutable(addr);
        let result = extract(&g, &[addr_canon], &cm).expect("extraction succeeds");

        // The extracted class for addr should have a finite cost
        let extracted = &result.choices[&addr_canon];
        assert!(
            extracted.cost.is_finite(),
            "addr class must extract to finite cost"
        );

        // The addr class (or a sub-class) should contain an Addr node somewhere
        let has_addr_node = result
            .choices
            .values()
            .any(|ext| matches!(ext.op, Op::Pure(PureOp::Addr { .. })));
        assert!(
            has_addr_node,
            "extraction should include an Addr node for scale=4"
        );
    }

    // Correctness — 5 small IR programs, no infinite-cost nodes, def-before-use.
    #[test]
    fn extraction_correctness_five_programs() {
        use crate::ir::condcode::CondCode;

        let cm = CostModel::new();

        // Program 1: iconst only
        {
            let mut g = EGraph::new();
            let c = iconst(&mut g, 42);
            let result = extract(&g, &[c], &cm).expect("p1 ok");
            for ext in result.choices.values() {
                assert!(ext.cost.is_finite(), "p1: infinite cost node chosen");
            }
            let insts = extraction_to_vreg_insts(&result, &[g.unionfind.find_immutable(c)]);
            check_def_before_use(&insts);
        }

        // Program 2: X86Add(a, b)
        {
            let mut g = EGraph::new();
            let a = iconst(&mut g, 1);
            let b = iconst(&mut g, 2);
            let pair = x86add(&mut g, a, b);
            let p0 = proj0(&mut g, pair);
            let result = extract(&g, &[p0], &cm).expect("p2 ok");
            for ext in result.choices.values() {
                assert!(ext.cost.is_finite(), "p2: infinite cost");
            }
            let insts = extraction_to_vreg_insts(&result, &[g.unionfind.find_immutable(p0)]);
            check_def_before_use(&insts);
        }

        // Program 3: nested X86Add(X86Add(a,b), c)
        {
            let mut g = EGraph::new();
            let a = iconst(&mut g, 1);
            let b = iconst(&mut g, 2);
            let c = iconst(&mut g, 3);
            let inner_pair = x86add(&mut g, a, b);
            let inner = proj0(&mut g, inner_pair);
            let outer_pair = x86add(&mut g, inner, c);
            let outer = proj0(&mut g, outer_pair);
            let result = extract(&g, &[outer], &cm).expect("p3 ok");
            for ext in result.choices.values() {
                assert!(ext.cost.is_finite(), "p3: infinite cost");
            }
            let insts = extraction_to_vreg_insts(&result, &[g.unionfind.find_immutable(outer)]);
            check_def_before_use(&insts);
        }

        // Program 4: Icmp + isel -> X86Sub + Proj1 (flags class)
        {
            let mut g = EGraph::with_rules();
            let a = iconst(&mut g, 10);
            let b = iconst(&mut g, 5);
            let flags = g.add_op(PureOp::Icmp(CondCode::Slt), &[a, b]);
            g.rebuild();
            let flags_canon = g.unionfind.find_immutable(flags);
            let result = extract(&g, &[flags_canon], &cm).expect("p4 ok");
            for ext in result.choices.values() {
                assert!(ext.cost.is_finite(), "p4: infinite cost");
            }
            let insts = extraction_to_vreg_insts(&result, &[flags_canon]);
            check_def_before_use(&insts);
        }

        // Program 5: shared sub-expression — two adds sharing a common sub-tree
        {
            let mut g = EGraph::new();
            let a = iconst(&mut g, 1);
            let b = iconst(&mut g, 2);
            let shared_pair = x86add(&mut g, a, b);
            let shared = proj0(&mut g, shared_pair);
            let c = iconst(&mut g, 3);
            let pair1 = x86add(&mut g, shared, c);
            let r1 = proj0(&mut g, pair1);
            let d = iconst(&mut g, 4);
            let pair2 = x86add(&mut g, shared, d);
            let r2 = proj0(&mut g, pair2);

            let r1c = g.unionfind.find_immutable(r1);
            let r2c = g.unionfind.find_immutable(r2);
            let result = extract(&g, &[r1c, r2c], &cm).expect("p5 ok");

            // Shared class should appear only once in choices
            let shared_canon = g.unionfind.find_immutable(shared);
            assert!(
                result.choices.contains_key(&shared_canon),
                "shared class present"
            );

            for ext in result.choices.values() {
                assert!(ext.cost.is_finite(), "p5: infinite cost");
            }
            let insts = extraction_to_vreg_insts(&result, &[r1c, r2c]);
            check_def_before_use(&insts);
        }
    }

    fn check_def_before_use(insts: &[VRegInst]) {
        let mut defined: std::collections::BTreeSet<VReg> = std::collections::BTreeSet::new();
        for inst in insts {
            for &op in inst.operands.iter().flatten() {
                assert!(
                    defined.contains(&op),
                    "VReg {:?} used before defined in inst {:?}",
                    op,
                    inst.op
                );
            }
            defined.insert(inst.dst);
        }
    }

    #[test]
    #[allow(deprecated)]
    fn classvregmap_single_insert_lookup() {
        let mut map = ClassVRegMap::new();
        let c0 = ClassId(0);
        let c1 = ClassId(1);
        let c2 = ClassId(2);
        let v0 = VReg(0);
        let v1 = VReg(1);

        // Fresh map returns None for any class.
        assert_eq!(map.lookup_single(c0), None);

        // Insert and round-trip.
        map.insert_single(c0, v0);
        assert_eq!(map.lookup_single(c0), Some(v0));
        assert_eq!(map.lookup_single(c1), None);

        // Insert a second class independently.
        map.insert_single(c1, v1);
        assert_eq!(map.lookup_single(c0), Some(v0));
        assert_eq!(map.lookup_single(c1), Some(v1));

        // Overwrite an existing entry.
        map.insert_single(c0, v1);
        assert_eq!(map.lookup_single(c0), Some(v1));

        // contains/keys/iter.
        assert!(map.contains(c0));
        assert!(map.contains(c1));
        assert!(!map.contains(c2));

        let keys: Vec<ClassId> = map.keys().collect();
        assert_eq!(keys, vec![c0, c1]);

        let pairs: Vec<(ClassId, VReg)> = map.iter().collect();
        assert_eq!(pairs, vec![(c0, v1), (c1, v1)]);

        // Remove.
        let removed = map.remove(c0);
        assert_eq!(removed, Some(v1));
        assert_eq!(map.lookup_single(c0), None);
        assert_eq!(map.len(), 1);
    }

    // ── extract_at tests ──────────────────────────────────────────────────────

    // Iconst is selectable even when not in live_classes.
    #[test]
    fn extract_at_prefers_free_remat() {
        let mut g = EGraph::new();
        let c = iconst(&mut g, 42);
        let cm = CostModel::new();
        let live: BTreeSet<ClassId> = BTreeSet::new(); // nothing live

        let canon = g.unionfind.find_immutable(c);
        let result = extract_at(&g, canon, &live, &cm);
        assert!(
            result.is_some(),
            "Iconst must be selectable even with empty live set"
        );
        let ext = result.unwrap();
        assert!(
            matches!(ext.op, Op::Pure(PureOp::Iconst(42, _))),
            "must pick Iconst"
        );
    }

    // X86Add where both children are live: picks X86Add.
    #[test]
    fn extract_at_uses_live_child() {
        let mut g = EGraph::new();
        let a = iconst(&mut g, 1);
        let b = iconst(&mut g, 2);
        let pair = x86add(&mut g, a, b);
        let p0 = proj0(&mut g, pair);

        let cm = CostModel::new();
        let result = extract(&g, &[g.unionfind.find_immutable(p0)], &cm).expect("ok");

        // Mark a and b as live so X86Add (through the pair class) has 0 child cost.
        let a_canon = g.unionfind.find_immutable(a);
        let b_canon = g.unionfind.find_immutable(b);
        let pair_canon = g.unionfind.find_immutable(pair);

        let mut live: BTreeSet<ClassId> = BTreeSet::new();
        live.insert(a_canon);
        live.insert(b_canon);
        live.insert(pair_canon);

        let p0_canon = g.unionfind.find_immutable(p0);
        let ext = extract_at_with_memo(&g, p0_canon, &live, &cm, &result.choices);
        assert!(ext.is_some(), "should extract when children are live");
    }

    // A deep tree where no internals are live and internals are expensive:
    // the class can still be extracted (children have memo entries).
    #[test]
    fn extract_at_rejects_nonlive_expensive_children() {
        // Build a deep tree: add(add(iconst, iconst), add(iconst, iconst))
        let mut g = EGraph::new();
        let a = iconst(&mut g, 1);
        let b = iconst(&mut g, 2);
        let c = iconst(&mut g, 3);
        let d = iconst(&mut g, 4);
        let ab_pair = x86add(&mut g, a, b);
        let ab = proj0(&mut g, ab_pair);
        let cd_pair = x86add(&mut g, c, d);
        let cd = proj0(&mut g, cd_pair);
        let root_pair = x86add(&mut g, ab, cd);
        let root = proj0(&mut g, root_pair);

        let cm = CostModel::new();
        let root_canon = g.unionfind.find_immutable(root);
        let result = extract(&g, &[root_canon], &cm).expect("ok");

        // Nothing is live; the class should still extract (children have finite memo costs).
        let live: BTreeSet<ClassId> = BTreeSet::new();
        let ext = extract_at_with_memo(&g, root_canon, &live, &cm, &result.choices);
        // Root has finite memo cost so it should succeed.
        assert!(
            ext.is_some(),
            "deep tree should extract from empty live set via memo"
        );
    }

    // extract_at agrees with extract when everything is live.
    #[test]
    fn extract_at_matches_extract_when_all_live() {
        let mut g = EGraph::new();
        let a = iconst(&mut g, 10);
        let b = iconst(&mut g, 20);
        let pair = x86add(&mut g, a, b);
        let p0 = proj0(&mut g, pair);

        let cm = CostModel::new();
        let p0_canon = g.unionfind.find_immutable(p0);
        let result = extract(&g, &[p0_canon], &cm).expect("ok");

        // Mark all classes as live.
        let live: BTreeSet<ClassId> = result.choices.keys().copied().collect();
        let ext = extract_at_with_memo(&g, p0_canon, &live, &cm, &result.choices);

        // Both approaches must pick the same op.
        let normal = &result.choices[&p0_canon];
        let constrained = ext.expect("should succeed with all classes live");
        assert_eq!(
            normal.op, constrained.op,
            "extract_at must agree with extract when all children are live"
        );
    }

    // A class containing only a generic Add (infinite cost) returns None.
    #[test]
    fn extract_at_returns_none_on_truly_infeasible() {
        let mut g = EGraph::new();
        let a = iconst(&mut g, 1);
        let b = iconst(&mut g, 2);
        // Only a generic Add — no machine node.
        let ir_add = g.add_op(PureOp::Add, &[a, b]);

        let cm = CostModel::new();
        let ir_add_canon = g.unionfind.find_immutable(ir_add);

        // Build memo only for the iconst children (not for ir_add itself).
        let a_canon = g.unionfind.find_immutable(a);
        let b_canon = g.unionfind.find_immutable(b);
        let ab_result = extract(&g, &[a_canon, b_canon], &cm).expect("iconsts ok");

        // Attempt constrained extraction on ir_add with both iconsts live.
        let mut live: BTreeSet<ClassId> = BTreeSet::new();
        live.insert(a_canon);
        live.insert(b_canon);
        let ext = extract_at_with_memo(&g, ir_add_canon, &live, &cm, &ab_result.choices);
        assert!(
            ext.is_none(),
            "generic Add with no machine lowering must return None"
        );
    }

    // ── multi-segment tests ─────────────────────────────

    fn pp(block: u32, inst: u32) -> ProgramPoint {
        ProgramPoint { block, inst }
    }

    // insert two segments for different classes, lookup at various points.
    #[test]
    fn multi_segment_insert_and_lookup() {
        let mut map = ClassVRegMap::new();
        let c0 = ClassId(0);
        let c1 = ClassId(1);
        let v0 = VReg(0);
        let v1 = VReg(1);

        // c0 -> v0 in block 0
        map.insert_segment(c0, v0, pp(0, 0), pp(0, u32::MAX));
        // c1 -> v1 in block 1
        map.insert_segment(c1, v1, pp(1, 0), pp(1, u32::MAX));

        assert_eq!(map.lookup(c0, pp(0, 5)), Some(v0));
        assert_eq!(map.lookup(c0, pp(1, 0)), None); // out of c0's range
        assert_eq!(map.lookup(c1, pp(1, 5)), Some(v1));
        assert_eq!(map.lookup(c1, pp(0, 0)), None); // out of c1's range
    }

    // lookup respects range boundaries.
    #[test]
    fn lookup_respects_range_boundaries() {
        let mut map = ClassVRegMap::new();
        let c0 = ClassId(0);
        let v0 = VReg(0);
        let v1 = VReg(1);

        // Two non-overlapping segments for c0.
        map.insert_segment(c0, v0, pp(0, 1), pp(0, 5));
        map.insert_segment(c0, v1, pp(0, 7), pp(0, 10));

        assert_eq!(map.lookup(c0, pp(0, 0)), None); // before first segment
        assert_eq!(map.lookup(c0, pp(0, 1)), Some(v0)); // at start
        assert_eq!(map.lookup(c0, pp(0, 5)), Some(v0)); // at end
        assert_eq!(map.lookup(c0, pp(0, 6)), None); // between segments
        assert_eq!(map.lookup(c0, pp(0, 7)), Some(v1)); // second segment start
        assert_eq!(map.lookup(c0, pp(0, 10)), Some(v1)); // second segment end
        assert_eq!(map.lookup(c0, pp(0, 11)), None); // past end
    }

    // debug_assert fires if two segments overlap at the same point.
    // Only testable in debug builds.
    #[test]
    #[cfg(debug_assertions)]
    fn overlapping_segments_reject_via_debug_assert() {
        use std::panic;

        let mut map = ClassVRegMap::new();
        let c0 = ClassId(0);
        let v0 = VReg(0);
        let v1 = VReg(1);

        // Two overlapping segments.
        map.insert_segment(c0, v0, pp(0, 1), pp(0, 10));
        map.insert_segment(c0, v1, pp(0, 5), pp(0, 15));

        // Lookup at the overlap point should panic.
        let result = panic::catch_unwind(|| {
            let mut m2 = ClassVRegMap::new();
            let c = ClassId(0);
            let va = VReg(0);
            let vb = VReg(1);
            m2.insert_segment(c, va, pp(0, 1), pp(0, 10));
            m2.insert_segment(c, vb, pp(0, 5), pp(0, 15));
            m2.lookup(c, pp(0, 7))
        });
        assert!(
            result.is_err(),
            "lookup at overlapping segments must panic in debug mode"
        );
    }

    // empty class returns None for lookup.
    #[test]
    fn empty_class_returns_none() {
        let map = ClassVRegMap::new();
        assert_eq!(map.lookup(ClassId(0), pp(0, 0)), None);
        assert_eq!(map.lookup_any(ClassId(0)), None);
    }

    // lookup_any picks the first segment's VReg.
    #[test]
    fn lookup_any_picks_first_segment() {
        let mut map = ClassVRegMap::new();
        let c0 = ClassId(0);
        let v0 = VReg(0);
        let v1 = VReg(1);

        map.insert_segment(c0, v0, pp(0, 0), pp(0, 5));
        map.insert_segment(c0, v1, pp(0, 7), pp(0, 10));

        // lookup_any returns the first segment (v0).
        assert_eq!(map.lookup_any(c0), Some(v0));
    }

    // iter_segments yields all segments.
    #[test]
    fn iter_segments_yields_all() {
        let mut map = ClassVRegMap::new();
        let c0 = ClassId(0);
        let c1 = ClassId(1);
        let v0 = VReg(0);
        let v1 = VReg(1);
        let v2 = VReg(2);

        map.insert_segment(c0, v0, pp(0, 0), pp(0, 5));
        map.insert_segment(c0, v1, pp(0, 7), pp(0, 10));
        map.insert_segment(c1, v2, pp(1, 0), pp(1, u32::MAX));

        let segs: Vec<_> = map.iter_segments().collect();
        assert_eq!(segs.len(), 3);
        // c0 comes first (BTreeMap order), then c1.
        assert!(segs.iter().any(|&(c, v, _, _)| c == c0 && v == v0));
        assert!(segs.iter().any(|&(c, v, _, _)| c == c0 && v == v1));
        assert!(segs.iter().any(|&(c, v, _, _)| c == c1 && v == v2));
    }

    // truncate_segment_start updates both forward and inverse index.
    #[test]
    fn truncate_segment_start_updates_inverse() {
        let mut map = ClassVRegMap::new();
        let c0 = ClassId(0);
        let v0 = VReg(0);

        map.insert_segment(c0, v0, pp(0, 0), pp(1, u32::MAX));

        // Before truncation, lookup at pp(0, 5) finds v0.
        assert_eq!(map.lookup(c0, pp(0, 5)), Some(v0));
        assert_eq!(map.vreg_to_class(v0, pp(0, 5)), Some(c0));

        // Truncate: new start is pp(1, 0).
        map.truncate_segment_start(v0, pp(1, 0));

        // After truncation, lookup at old start returns None.
        assert_eq!(map.lookup(c0, pp(0, 5)), None);
        assert_eq!(map.vreg_to_class(v0, pp(0, 5)), None);

        // Lookup at new start and beyond still works.
        assert_eq!(map.lookup(c0, pp(1, 0)), Some(v0));
        assert_eq!(map.vreg_to_class(v0, pp(1, 0)), Some(c0));
        assert_eq!(map.lookup(c0, pp(1, 10)), Some(v0));
    }
}
