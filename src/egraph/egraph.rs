use std::collections::{BTreeMap, HashMap};
use std::hash::BuildHasherDefault;

use smallvec::SmallVec;

use crate::egraph::eclass::EClass;
use crate::egraph::enode::ENode;
use crate::egraph::known_bits::{KnownBits, type_mask};
use crate::egraph::unionfind::UnionFind;
use crate::ir::effectful::BlockId;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::x86::features::CpuFeatures;

/// Whether `v` is how an `Iconst` of type `ty` holds its value: sign-extended to
/// 64 bits from the type's width, so `I16` `0xF000` is `-4096`. Constant
/// folding computes on the `i64` and known bits on the width's bits; one
/// constant spelled two ways would be two values to them.
fn is_canonical_constant(v: i64, ty: &Type) -> bool {
    if !ty.is_integer() || ty.bit_width() >= 64 {
        return true;
    }
    let shift = 64 - ty.bit_width();
    (v << shift) >> shift == v
}

/// A multiply-xor-rotate hasher over the bytes an `ENode` writes.
///
/// SipHash is built to survive an adversary choosing the keys, which is a
/// property a compiler's own hashcons table has no use for: the keys are its own
/// e-nodes. Hashing them was 3.8% of a `-O1` compile with the default hasher.
///
/// The seed and the constant are fixed, so the same source hashes the same way
/// on every run -- [`Memo`] explains why that matters here.
#[derive(Default)]
pub(crate) struct NodeHasher(u64);

impl std::hash::Hasher for NodeHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u8(byte);
        }
    }

    fn write_u8(&mut self, n: u8) {
        self.write_u64(n as u64)
    }

    fn write_u16(&mut self, n: u16) {
        self.write_u64(n as u64)
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(n as u64)
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64)
    }

    fn write_u64(&mut self, n: u64) {
        // The 64-bit variant of Fibonacci hashing: multiply by 2^64 / phi, which
        // spreads a small integer across the whole word, then rotate so the high
        // bits reach the low ones the table indexes on.
        self.0 = (self.0 ^ n)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(31);
    }
}

/// The hashcons table: canonicalized `ENode` -> canonical `ClassId`.
///
/// A hash map with a fixed-seed hasher, not a `BTreeMap`. Ordering the table
/// costs one `ENode` comparison per level of the tree on every probe, and an
/// `ENode` comparison walks an `Op` and a child list; hashing touches the same
/// bytes once. What the ordering bought is that [`EGraph::rebuild`] drains the
/// table and pushes each node into its class, so an ordered table left every
/// `EClass::nodes` sorted, and extraction breaks a cost tie on that order.
/// `rebuild` sorts the lists itself instead, which is the same order for the
/// same reason a sorted subsequence of a sorted sequence is sorted.
///
/// The hasher must be seeded identically on every run: a randomly seeded one
/// would make the drain order, and so the emitted code, differ between
/// compilations of the same source.
pub(crate) type Memo = HashMap<ENode, ClassId, BuildHasherDefault<NodeHasher>>;

/// An e-node with its class, owned, so a rule can read it while it adds to the
/// graph the node lives in.
#[derive(Clone)]
pub struct NodeSnap {
    pub class_id: ClassId,
    pub op: Op,
    pub children: SmallVec<[ClassId; 2]>,
}

#[derive(Clone)]
pub struct EGraph {
    pub(crate) unionfind: UnionFind,
    /// Arena: ClassId(i) indexes directly into classes[i].
    pub(crate) classes: Vec<EClass>,
    /// Hashcons: canonicalized ENode -> canonical ClassId.
    pub(crate) memo: Memo,
    /// The memo's `Op::BlockParam` entries, keyed by position: the class each
    /// parameter's node was filed under. Written only beside the memo, by
    /// [`Self::memo_insert`] and [`Self::take_memo`], so the two cannot
    /// disagree; a later merge can leave a value stale, which
    /// [`Self::block_param_classes`] resolves.
    block_params: BTreeMap<(BlockId, u32), ClassId>,
    pub(crate) worklist: Vec<ClassId>,
    pub(crate) node_count: usize,
    /// Whether a division of integers was ever in the graph.
    has_division: bool,
    /// One past the highest uid of a placeholder that was ever in the graph.
    next_effect_uid: u32,
    /// The rewrite rule currently running, for `BLITZ_DEBUG=merges`.
    ///
    /// A dump says which nodes ended up in one class; this says who put them
    /// there. Those are different questions, and the second one is the one you
    /// have when the first has surprised you.
    merge_rule: &'static str,
    /// Run the rewrite rules on every class [`EGraph::add`] creates, so each
    /// node is rewritten once, at birth, with its children already final. Set
    /// by `build::rebuild_with_rules` for the length of the build and nowhere
    /// else.
    pub(crate) rewrite_on_add: bool,
    /// How deep `rewrite::on_create` is nested: a rule's result is itself a
    /// new node whose rules run before the rule returns.
    pub(crate) rewrite_depth: u32,
    /// The source line that classes made from here on are for.
    pub(crate) line: Line,
    /// What the processor has, which says what instruction selection may offer.
    pub(crate) features: CpuFeatures,
}

impl Default for EGraph {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether `op` on a value of type `from` widens it if it is an extension, and narrows it if
/// it is a truncation. Neither has a meaning the other way.
fn changes_width_its_way(op: &Op, from: Option<&Type>) -> bool {
    let from = from.filter(|ty| ty.is_integer()).map(Type::bit_width);
    match (op, from) {
        (Op::Pure(PureOp::Sext(to) | PureOp::Zext(to)), Some(from)) => from <= to.bit_width(),
        (Op::Pure(PureOp::Trunc(to)), Some(from)) => from >= to.bit_width(),
        _ => true,
    }
}

impl EGraph {
    pub fn new() -> Self {
        Self {
            unionfind: UnionFind::new(),
            classes: Vec::new(),
            memo: Memo::default(),
            block_params: BTreeMap::new(),
            worklist: Vec::new(),
            node_count: 0,
            has_division: false,
            next_effect_uid: 0,
            merge_rule: "",
            rewrite_on_add: false,
            rewrite_depth: 0,
            line: Line::NONE,
            features: CpuFeatures::BASELINE,
        }
    }

    /// A graph that rewrites every node as it is added, as the build pass does,
    /// for tests that state a rule's effect on a graph they build by hand.
    #[cfg(test)]
    pub fn with_rules() -> Self {
        Self {
            rewrite_on_add: true,
            ..Self::new()
        }
    }

    /// Adds the node `op` over `children`, returning its class.
    pub(crate) fn add_op(&mut self, op: impl Into<Op>, children: &[ClassId]) -> ClassId {
        self.add(ENode {
            op: op.into(),
            children: SmallVec::from_slice(children),
        })
    }

    /// Add an e-node to the e-graph, returning its e-class id.
    ///
    /// Canonicalizes children, checks the memo, and either returns the existing
    /// ClassId or creates a new EClass.
    pub fn add(&mut self, mut enode: ENode) -> ClassId {
        // Step 1: canonicalize children (skip NONE sentinel)
        for child in enode.children.iter_mut() {
            if *child != ClassId::NONE {
                *child = self.unionfind.find(*child);
            }
        }

        // Step 2: check memo
        if let Some(&existing) = self.memo.get(&enode) {
            return self.unionfind.find(existing);
        }

        self.has_division |= matches!(
            enode.op,
            Op::Pure(PureOp::SDiv | PureOp::SRem | PureOp::UDiv | PureOp::URem)
        );

        // Step 3: compute result type from children's types.
        // ClassId::NONE is a sentinel for absent operands (e.g. Addr with no index);
        // we supply I64 as a placeholder type so result_type is not confused.
        let child_types: Vec<_> = enode
            .children
            .iter()
            .map(|c| {
                if *c == ClassId::NONE {
                    crate::ir::types::Type::I64
                } else {
                    self.classes[c.0 as usize].ty.clone()
                }
            })
            .collect();
        let ty = enode.op.result_type(&child_types);
        debug_assert!(
            changes_width_its_way(&enode.op, child_types.first()),
            "{:?} of a value of type {:?}",
            enode.op,
            child_types[0]
        );

        // Step 4: allocate new e-class
        let new_id = self.unionfind.make_set();
        assert_eq!(
            new_id.0 as usize,
            self.classes.len(),
            "ClassId must match classes index"
        );
        if let Op::Pure(PureOp::Iconst(v, ref iconst_ty)) = enode.op {
            debug_assert!(
                is_canonical_constant(v, iconst_ty),
                "Iconst({v}, {iconst_ty:?}) is not sign-extended from its width: constant \
                 folding and known bits would read two different values"
            );
        }
        let constant_value = if let Op::Pure(PureOp::Iconst(v, ref iconst_ty)) = enode.op {
            Some((v, iconst_ty.clone()))
        } else {
            None
        };
        let known_bits = if let Op::Pure(PureOp::Iconst(v, ref iconst_ty)) = enode.op {
            KnownBits::from_constant(v, iconst_ty)
        } else {
            KnownBits::unknown()
        };
        // A constant or a parameter is made wherever it is first wanted, and belongs
        // to no line more than to another.
        let line = if enode.children.is_empty() {
            Line::NONE
        } else {
            self.line
        };
        let eclass = EClass {
            id: new_id,
            nodes: vec![enode.clone()],
            ty,
            constant_value,
            known_bits,
            upper_bound: u64::MAX,
            line,
        };
        self.classes.push(eclass);
        if self.rewrite_on_add {
            self.memo_insert(enode.clone(), new_id);
            self.node_count += 1;
            crate::egraph::rewrite::on_create(self, new_id, &enode);
            return self.unionfind.find(new_id);
        }
        self.memo_insert(enode, new_id);
        self.node_count += 1;

        new_id
    }

    /// Merge two e-classes. Panics if their types differ.
    ///
    /// Returns the canonical representative after merging.
    /// Run `f` with every merge it performs attributed to `name`.
    pub fn under_rule<T>(&mut self, name: &'static str, f: impl FnOnce(&mut Self) -> T) -> T {
        let outer = self.merge_rule;
        self.merge_rule = name;
        let result = f(self);
        self.merge_rule = outer;
        result
    }

    pub fn merge(&mut self, a: ClassId, b: ClassId) -> ClassId {
        let a = self.unionfind.find(a);
        let b = self.unionfind.find(b);

        if a == b {
            return a;
        }

        if crate::trace::is_enabled("merges") {
            let ops = |c: ClassId| {
                self.classes[c.0 as usize]
                    .nodes
                    .iter()
                    .map(|n| crate::ir::print::fmt_op(&n.op))
                    .collect::<Vec<_>>()
                    .join(" | ")
            };
            eprintln!(
                "[merges] {}: c{} <- c{}   ({})  <=  ({})",
                if self.merge_rule.is_empty() {
                    "?"
                } else {
                    self.merge_rule
                },
                a.0,
                b.0,
                ops(a),
                ops(b)
            );
        }

        assert_eq!(
            self.classes[a.0 as usize].ty, self.classes[b.0 as usize].ty,
            "type mismatch when merging e-classes {:?} and {:?}",
            a, b
        );

        // Union in union-find; canonical is the winner
        let canonical = self.unionfind.union(a, b);
        let non_canonical = if canonical == a { b } else { a };

        // Read constant values and known-bits before mem::take moves nodes out of non-canonical
        let cv_a = self.classes[a.0 as usize].constant_value.clone();
        let cv_b = self.classes[b.0 as usize].constant_value.clone();
        let joined_cv = match (cv_a, cv_b) {
            (Some((va, ta)), Some((vb, _))) => {
                debug_assert_eq!(
                    va, vb,
                    "merging e-classes {a:?} and {b:?} holding different constants: \
                     some rewrite equated two different values"
                );
                Some((va, ta))
            }
            (Some(cv), None) | (None, Some(cv)) => Some(cv),
            (None, None) => None,
        };
        let bound = self.classes[a.0 as usize]
            .upper_bound
            .min(self.classes[b.0 as usize].upper_bound);
        // The line that built the value first computes it, and what one side has for free,
        // such as a constant, no line does.
        let lines = [a.min(b), a.max(b)].map(|id| self.classes[id.0 as usize].line);
        let line = if lines.contains(&Line::NONE) {
            Line::NONE
        } else {
            lines[0]
        };
        let kb_a = self.classes[a.0 as usize].known_bits;
        let kb_b = self.classes[b.0 as usize].known_bits;
        let joined_kb = KnownBits::merge(&kb_a, &kb_b);

        // Move nodes from non-canonical into canonical
        // We need to split the borrow: collect the nodes first
        let moved_nodes: Vec<ENode> =
            std::mem::take(&mut self.classes[non_canonical.0 as usize].nodes);
        self.classes[canonical.0 as usize].nodes.extend(moved_nodes);
        self.classes[canonical.0 as usize].constant_value = joined_cv;
        self.classes[canonical.0 as usize].known_bits = joined_kb;
        self.classes[canonical.0 as usize].upper_bound = bound;
        self.classes[canonical.0 as usize].line = line;

        self.worklist.push(canonical);
        canonical
    }

    /// Remove a `LoadResult`, `CallResult` or `SecondResult` placeholder node from the graph.
    ///
    /// Used by pipeline passes that eliminate the effectful op backing the
    /// placeholder (e.g. store-to-load forwarding removes a `Load` after
    /// proving its result equals some stored value). Without removal the
    /// placeholder can stay in its class — possibly a merged class — and
    /// extraction may pick it, but the lowerer expects the (now-deleted)
    /// effectful op to produce the vreg, so the vreg would be garbage.
    ///
    /// Only these are valid: they're leaf nodes with
    /// unique UIDs, so removing one can't break congruences.
    pub fn remove_result_placeholder(&mut self, op: &Op) {
        debug_assert!(
            matches!(
                op,
                Op::Pseudo(
                    PseudoOp::LoadResult(..)
                        | PseudoOp::CallResult(..)
                        | PseudoOp::SecondResult(..)
                )
            ),
            "remove_result_placeholder only accepts the results of loads and calls"
        );
        let key = ENode {
            op: op.clone(),
            children: SmallVec::new(),
        };
        if let Some(owner) = self.memo.remove(&key) {
            let canon = self.unionfind.find(owner);
            let class = &mut self.classes[canon.0 as usize];
            let before = class.nodes.len();
            class.nodes.retain(|n| &n.op != op);
            self.node_count = self.node_count.saturating_sub(before - class.nodes.len());
        }
    }

    /// Rebuild the e-graph to a consistent state (process the worklist).
    ///
    /// Re-canonicalizes all e-nodes across the entire memo until no non-canonical
    /// children remain and no further congruence merges are implied.
    pub fn rebuild(&mut self) {
        let mut ran = false;
        while !self.worklist.is_empty() {
            self.worklist.clear();
            ran = true;

            // Drain the entire memo, re-canonicalize every node, re-insert.
            // Any collision means congruence: merge the two classes and add to worklist.
            let old_memo = self.take_memo();

            // Also clear all class node lists so we can rebuild them clean
            for class in self.classes.iter_mut() {
                class.nodes.clear();
            }

            for (mut node, owner) in old_memo {
                // Re-canonicalize children (skip NONE sentinel)
                for child in node.children.iter_mut() {
                    if *child != ClassId::NONE {
                        *child = self.unionfind.find(*child);
                    }
                }
                let owner_canon = self.unionfind.find(owner);

                match self.memo.get(&node).copied() {
                    Some(existing) => {
                        let existing_canon = self.unionfind.find(existing);
                        if existing_canon != owner_canon {
                            // Congruence closure: merge and schedule for next round
                            self.classes[owner_canon.0 as usize].nodes.push(node);
                            self.merge(owner_canon, existing_canon);
                        } else {
                            self.classes[owner_canon.0 as usize].nodes.push(node);
                        }
                    }
                    None => {
                        self.memo_insert(node.clone(), owner_canon);
                        self.classes[owner_canon.0 as usize].nodes.push(node);
                    }
                }
            }
        }
        if ran {
            self.sort_class_nodes();
        }
    }

    /// Order every class's node list by [`ENode`].
    ///
    /// The order a drain of the hashcons table would have produced if the table
    /// were ordered; see [`Memo`]. The pass that ends [`Self::rebuild`]'s loop
    /// performed no merge -- a merge pushes to the worklist -- so its lists were
    /// built by push alone and this is exactly their ordered-drain order.
    fn sort_class_nodes(&mut self) {
        for class in self.classes.iter_mut() {
            class.nodes.sort_unstable();
        }
    }

    /// File `node` in the hashcons table under `owner`, and in the parameter
    /// index when it is a `BlockParam`. Every write to the memo goes through
    /// here, which is what keeps the index exact.
    fn memo_insert(&mut self, node: ENode, owner: ClassId) {
        if let Op::Pure(PureOp::BlockParam(bid, pidx, _)) = node.op {
            // A pass that makes a node for a parameter it then does not add leaves
            // the position to the next one, and a use of either would read the
            // other's register.
            let previous = self.block_params.insert((bid, pidx), owner);
            debug_assert!(
                previous.is_none_or(|p| self.class(p).ty == self.class(owner).ty),
                "parameter {pidx} of b{bid} named by two nodes of different types"
            );
        }
        if let Op::Pseudo(
            PseudoOp::LoadResult(uid, _)
            | PseudoOp::CallResult(uid, ..)
            | PseudoOp::SecondResult(uid, ..),
        ) = node.op
        {
            self.next_effect_uid = self.next_effect_uid.max(uid + 1);
        }
        self.memo.insert(node, owner);
    }

    /// Empty the hashcons table for a pass that re-files every node, emptying
    /// the parameter index with it. The new table has room for all of them: growing
    /// into it would hash each node several times over.
    fn take_memo(&mut self) -> Memo {
        self.block_params.clear();
        let refilled = Memo::with_capacity_and_hasher(self.memo.len(), Default::default());
        std::mem::replace(&mut self.memo, refilled)
    }

    /// Which e-class names each block parameter, as `(block, index) -> class`.
    ///
    /// The read counterpart of [`Self::rewrite_block_params`]. Read from the
    /// index the memo keeps rather than from a scan of the arena: passes ask
    /// this once per loop or per candidate, and a scan made each question cost
    /// every class in the function -- a quarter of a 6048-line compile.
    ///
    /// Values are canonical when returned. A later merge can leave one stale, so
    /// a caller resolving a value against the current union-find must still
    /// `find_immutable` it, exactly as it would for a `ClassId` the CFG holds.
    pub fn block_param_classes(&self) -> BTreeMap<(BlockId, u32), ClassId> {
        self.block_params
            .iter()
            .map(|(&position, &class)| (position, self.find_immutable(class)))
            .collect()
    }

    /// The canonical class naming parameter `index` of `block`, if a
    /// `BlockParam` node for it exists.
    ///
    /// The point query: a pass asking about one position reads the index the
    /// memo keeps, where [`Self::block_param_classes`] copies all of it.
    pub fn block_param_class(&self, block: BlockId, index: u32) -> Option<ClassId> {
        self.block_params
            .get(&(block, index))
            .map(|&class| self.find_immutable(class))
    }

    /// Every parameter of `block` that has a `BlockParam` node, as
    /// `(index, canonical class)` in index order.
    pub fn block_params_of(&self, block: BlockId) -> impl Iterator<Item = (u32, ClassId)> + '_ {
        self.block_params
            .range((block, 0)..=(block, u32::MAX))
            .map(|(&(_, index), &class)| (index, self.find_immutable(class)))
    }

    /// A uid no `LoadResult` or `CallResult` placeholder in the graph uses yet,
    /// for a load or call a pass adds.
    pub fn fresh_effect_uid(&self) -> u32 {
        self.next_effect_uid
    }

    /// Renumber `Op::BlockParam` nodes after parameter positions are removed.
    ///
    /// `keep[block]` lists the surviving positions in their original order, so
    /// position `keep[block][i]` becomes position `i`. A `BlockParam` node for a
    /// position not in the list is dropped: nothing names that parameter any more.
    ///
    /// Done as ONE pass over a drained memo, which is what makes it safe. Rewriting
    /// the indices one node at a time collides -- the new index of a surviving
    /// parameter is very often the old index of a removed one, and the half-renumbered
    /// state has two nodes claiming the same `(block, index)`. Draining first means
    /// every node is rewritten against the same map, and old→new is injective on
    /// survivors, so no two survivors can collide.
    pub fn rewrite_block_params(&mut self, keep: &BTreeMap<BlockId, Vec<u32>>) {
        let new_index: BTreeMap<(BlockId, u32), u32> = keep
            .iter()
            .flat_map(|(&bid, positions)| {
                positions
                    .iter()
                    .enumerate()
                    .map(move |(new, &old)| ((bid, old), new as u32))
            })
            .collect();

        let old_memo = self.take_memo();
        for class in self.classes.iter_mut() {
            class.nodes.clear();
        }
        for (mut node, owner) in old_memo {
            if let Op::Pure(PureOp::BlockParam(bid, idx, _)) = &mut node.op {
                match keep.get(bid) {
                    // A block this pass did not touch keeps its numbering.
                    None => {}
                    Some(_) => match new_index.get(&(*bid, *idx)) {
                        Some(&new) => *idx = new,
                        None => continue,
                    },
                }
            }
            for child in node.children.iter_mut() {
                if *child != ClassId::NONE {
                    *child = self.unionfind.find(*child);
                }
            }
            let owner_canon = self.unionfind.find(owner);
            match self.memo.get(&node).copied() {
                Some(existing) => {
                    let existing_canon = self.unionfind.find(existing);
                    if existing_canon != owner_canon {
                        self.merge(owner_canon, existing_canon);
                    } else {
                        self.classes[owner_canon.0 as usize].nodes.push(node);
                    }
                }
                None => {
                    self.memo_insert(node.clone(), owner_canon);
                    self.classes[owner_canon.0 as usize].nodes.push(node);
                }
            }
        }
        self.sort_class_nodes();
        self.rebuild();
    }

    /// Find the canonical representative of an e-class.
    pub fn find(&mut self, id: ClassId) -> ClassId {
        self.unionfind.find(id)
    }

    /// Get the constant value for an e-class, if known.
    /// Uses the e-class analysis rather than scanning nodes.
    pub fn get_constant(&self, class_id: ClassId) -> Option<(i64, Type)> {
        if class_id == ClassId::NONE {
            return None;
        }
        let canon = self.unionfind.find_immutable(class_id);
        self.classes[canon.0 as usize].constant_value.clone()
    }

    /// Look up the known-bits analysis for an e-class.
    pub fn get_known_bits(&self, class_id: ClassId) -> KnownBits {
        if class_id == ClassId::NONE {
            return KnownBits::unknown();
        }
        let canon = self.unionfind.find_immutable(class_id);
        self.classes[canon.0 as usize].known_bits
    }

    /// Add facts about `class`'s value to what its known bits already say.
    ///
    /// The facts join as a merge's do, so a contradiction is the same
    /// assertion. Returns whether the class learned a bit it did not know.
    pub fn add_known_bits(&mut self, class: ClassId, facts: KnownBits) -> bool {
        let canon = self.unionfind.find(class);
        let slot = &mut self.classes[canon.0 as usize].known_bits;
        let joined = KnownBits::merge(slot, &facts);
        let learned = joined != *slot;
        *slot = joined;
        learned
    }

    /// The largest value `class` can hold, read as unsigned at its type's width.
    ///
    /// The tighter of the recorded bound and what the known zero bits allow, so
    /// a class nothing is known of answers its type's maximum.
    pub fn upper_bound(&self, class: ClassId) -> u64 {
        let class = &self.classes[self.unionfind.find_immutable(class).0 as usize];
        class
            .upper_bound
            .min(!class.known_bits.known_zeros & type_mask(&class.ty))
    }

    /// Record that `class` never exceeds `bound`, read as unsigned.
    ///
    /// The bits above the bound's highest are zero, and join the known bits,
    /// which is where the rules look. The bound itself is kept for the
    /// arithmetic that bits round up: three times a value under 256 is at most
    /// 765, where its ten bits say 1023.
    pub fn add_upper_bound(&mut self, class: ClassId, bound: u64) {
        let canon = self.unionfind.find(class);
        let slot = &mut self.classes[canon.0 as usize];
        slot.upper_bound = slot.upper_bound.min(bound);
        let above = u64::MAX.checked_shl(u64::BITS - bound.leading_zeros());
        let facts = KnownBits {
            known_zeros: above.unwrap_or(0) & type_mask(&slot.ty),
            known_ones: 0,
        };
        self.add_known_bits(canon, facts);
    }

    /// Look up an e-class by its canonical id.
    pub fn class(&self, id: ClassId) -> &EClass {
        &self.classes[id.0 as usize]
    }

    /// Find the canonical representative without path compression.
    pub fn find_immutable(&self, id: ClassId) -> ClassId {
        self.unionfind.find_immutable(id)
    }

    /// Size of the class arena, including classes that have been merged away.
    /// This is the bound for a valid `ClassId`, unlike `class_count()`.
    pub fn arena_len(&self) -> usize {
        self.classes.len()
    }

    /// Number of live e-classes (those where find(id) == id).
    pub fn has_division(&self) -> bool {
        self.has_division
    }

    pub fn class_count(&self) -> usize {
        (0..self.classes.len() as u32)
            .filter(|&i| self.unionfind.find_immutable(ClassId(i)) == ClassId(i))
            .count()
    }

    /// Total number of e-nodes inserted (not decremented on merge).
    pub fn node_count(&self) -> usize {
        self.node_count
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    use crate::ir::types::Type;

    fn make_iconst(g: &mut EGraph, val: i64, ty: Type) -> ClassId {
        g.add_op(PureOp::Iconst(val, ty), &[])
    }

    /// A leaf that carries no constant, for tests of the union-find and of
    /// congruence: merging two different constants is an unsound merge, which
    /// `merge` rejects.
    fn make_param(g: &mut EGraph, idx: u32) -> ClassId {
        g.add_op(PureOp::Param(idx, Type::I64), &[])
    }

    fn make_add(g: &mut EGraph, a: ClassId, b: ClassId) -> ClassId {
        g.add_op(PureOp::Add, &[a, b])
    }

    // 3.9 tests

    #[test]
    fn add_identical_nodes_returns_same_class() {
        let mut g = EGraph::new();
        let c1 = make_iconst(&mut g, 1, Type::I64);
        let c2 = make_iconst(&mut g, 2, Type::I64);
        let add1 = make_add(&mut g, c1, c2);
        let add2 = make_add(&mut g, c1, c2);
        assert_eq!(add1, add2);
    }

    #[test]
    fn add_different_nodes_returns_different_classes() {
        let mut g = EGraph::new();
        let c1 = make_iconst(&mut g, 1, Type::I64);
        let c2 = make_iconst(&mut g, 2, Type::I64);
        let c3 = make_iconst(&mut g, 3, Type::I64);
        let add1 = make_add(&mut g, c1, c2);
        let add2 = make_add(&mut g, c1, c3);
        assert_ne!(add1, add2);
    }

    #[test]
    fn merge_makes_find_equal() {
        let mut g = EGraph::new();
        let c1 = make_param(&mut g, 0);
        let c2 = make_param(&mut g, 1);
        assert_ne!(g.find(c1), g.find(c2));
        g.merge(c1, c2);
        assert_eq!(g.find(c1), g.find(c2));
    }

    #[test]
    fn rebuild_detects_congruence() {
        // add(a, b) in c1, add(a, b') in c2; merge b and b'; rebuild merges c1 and c2
        let mut g = EGraph::new();
        let a = make_param(&mut g, 0);
        let b = make_param(&mut g, 1);
        let b_prime = make_param(&mut g, 2);

        let c1 = make_add(&mut g, a, b);
        let c2 = make_add(&mut g, a, b_prime);
        assert_ne!(g.find(c1), g.find(c2));

        g.merge(b, b_prime);
        g.rebuild();

        assert_eq!(g.find(c1), g.find(c2));
    }

    // 3.10 stress test

    #[test]
    fn stress_10k_leaf_random_merges() {
        let mut g = EGraph::new();
        let mut ids: Vec<ClassId> = Vec::with_capacity(10_000);

        for i in 0..10_000u32 {
            let id = make_param(&mut g, i);
            ids.push(id);
        }
        assert_eq!(g.node_count(), 10_000);

        // Perform deterministic "random" merges using a simple LCG
        let mut state: u64 = 0xdeadbeef_cafebabe;
        for _ in 0..500 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let i = (state >> 33) as usize % ids.len();
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (state >> 33) as usize % ids.len();
            if i != j {
                g.merge(ids[i], ids[j]);
            }
        }

        // rebuild must terminate
        g.rebuild();

        // Collect memo snapshot first (needs immutable borrow)
        let memo_snapshot: Vec<ENode> = g.memo.keys().cloned().collect();

        // Verify memo consistency: every entry's children are canonical
        let mut bad = 0;
        for node in &memo_snapshot {
            for &child in &node.children {
                if g.unionfind.find(child) != child {
                    bad += 1;
                }
            }
        }

        assert_eq!(g.node_count(), 10_000);
        assert_eq!(
            bad, 0,
            "memo has {} entries with non-canonical children",
            bad
        );
    }

    // Constant analysis tests

    #[test]
    fn constant_analysis_iconst_sets_value() {
        let mut g = EGraph::new();
        let c = make_iconst(&mut g, 42, Type::I64);
        assert_eq!(g.get_constant(c), Some((42, Type::I64)));
    }

    #[test]
    fn constant_analysis_non_const_is_none() {
        let mut g = EGraph::new();
        let a = make_iconst(&mut g, 1, Type::I64);
        let b = make_iconst(&mut g, 2, Type::I64);
        let add = make_add(&mut g, a, b);
        assert_eq!(g.get_constant(add), None);
    }

    #[test]
    fn constant_analysis_merge_same_preserves() {
        let mut g = EGraph::new();
        let a = make_iconst(&mut g, 42, Type::I64);
        let b = make_iconst(&mut g, 42, Type::I64);
        // a and b are already the same class via hash-consing
        assert_eq!(g.find(a), g.find(b));
        assert_eq!(g.get_constant(a), Some((42, Type::I64)));
    }

    /// The line of a value that is computed on two, and of one that folds to a constant.
    #[test]
    fn merged_classes_have_the_first_line_or_none() {
        let mut g = EGraph::new();
        let leaves = [1, 2, 3, 4].map(|n| make_iconst(&mut g, n, Type::I64));
        g.line = Line::new(3);
        let first = make_add(&mut g, leaves[0], leaves[1]);
        g.line = Line::new(4);
        let second = make_add(&mut g, leaves[1], leaves[2]);
        g.merge(second, first);
        let merged = g.find(second);
        assert_eq!(g.class(merged).line, Line::new(3));
        g.merge(first, leaves[3]);
        let merged = g.find(first);
        assert_eq!(g.class(merged).line, Line::NONE);
    }

    #[test]
    fn constant_analysis_merge_const_with_non_const() {
        let mut g = EGraph::new();
        let c = make_iconst(&mut g, 42, Type::I64);
        let a = make_iconst(&mut g, 1, Type::I64);
        let b = make_iconst(&mut g, 2, Type::I64);
        let add = make_add(&mut g, a, b);
        // add has no constant; merge with c
        g.merge(add, c);
        let canon = g.find(add);
        assert_eq!(g.get_constant(canon), Some((42, Type::I64)));
    }

    #[test]
    #[should_panic(expected = "different constants")]
    #[cfg(debug_assertions)]
    fn constant_analysis_merge_different_consts_panics() {
        let mut g = EGraph::new();
        let a = make_iconst(&mut g, 10, Type::I64);
        let b = make_iconst(&mut g, 20, Type::I64);
        g.merge(a, b);
    }

    #[test]
    fn constant_analysis_survives_rebuild() {
        let mut g = EGraph::new();
        let c = make_iconst(&mut g, 99, Type::I64);
        g.rebuild();
        assert_eq!(g.get_constant(c), Some((99, Type::I64)));
    }
}
