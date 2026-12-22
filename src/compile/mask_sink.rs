//! Mask sinking: a running total masked on every iteration is masked where it
//! is read instead.
//!
//! ```text
//! H(acc): .. jump H((acc + n) & 65535)      H(acc): .. jump H(acc + n)
//! X: ret acc                           =>   X: ret acc & 65535
//! ```
//!
//! # Why
//!
//! The mask sits on the chain every iteration waits for, so it costs a cycle of
//! latency an iteration, not only an instruction. An add, a subtraction, a
//! multiply, a left shift and the bitwise operations never carry downward: the
//! low bits of the result depend on the low bits of the operands alone, so
//! masking once at the end leaves the same bits as masking at every step.
//!
//! # How
//!
//! A *web* is a set of block parameters that pass one total around: every value
//! an edge passes to one is another member, a value masked to the web's bits, or
//! a `Select` of such. After the change a member holds a value that agrees with
//! the old one in the low bits, so
//!
//! - what an edge passes to a member is needed only in those bits, and
//! - any other reader reads `member & mask`, which *is* the old value as long as
//!   the old value never had a higher bit: the web is [`Web::exact`].
//!
//! How many low bits a value is needed in is passed down the expression
//! ([`demands`]), and a mask that keeps every bit asked for disappears. A reader
//! that only wants the low bits, `(acc * 5) & 63`, therefore needs no mask
//! either, and a web that is not exact still qualifies when all are like that.
//!
//! Values are rebuilt as new classes and the CFG is pointed at them. A member
//! keeps its class, whose meaning is what the edges now pass.
//!
//! # What it refuses
//!
//! A web whose masked value is read whole inside the loop that masks it. The
//! mask would stay in the loop beside a second copy of the total.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use smallvec::{SmallVec, smallvec};

use crate::egraph::known_bits::type_mask;
use crate::egraph::{EGraph, ENode};
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};

use super::barrier::{terminator_edges, terminator_edges_mut};
use super::cfg::{natural_loops, predecessor_indices};
use super::indvar::{header_arg, largest_value, single_node};

/// Every bit of a value. Any count at or past the value's width is this one, so
/// a comparison of two counts never depends on the type.
const ALL: u32 = u32::MAX;

/// Sink every mask that qualifies. Returns whether any did.
pub(super) fn run_mask_sink(func: &mut Function, egraph: &mut EGraph) -> bool {
    let preds = predecessor_indices(func);
    let mut webs = find_webs(func, egraph, &preds);
    if webs.is_empty() {
        return false;
    }
    let loops = natural_loops(func);
    // Refusing one web makes its edges ask for whole values again, which can
    // decide against another, so the rest are judged again.
    loop {
        let kept = judge(func, egraph, &loops, &webs);
        if kept.iter().all(|&k| k) {
            break;
        }
        let mut kept = kept.into_iter();
        webs.retain(|_| kept.next() == Some(true));
        if webs.is_empty() {
            return false;
        }
    }
    if crate::trace::is_enabled("mask-sink") {
        for web in &webs {
            eprintln!(
                "[mask-sink] {}: {} low bits of {:?}{}",
                func.name,
                web.bits,
                web.members,
                if web.exact { "" } else { ", never read whole" }
            );
        }
    }

    let members = Members::new(&webs);
    let mut sink = Sink {
        members: &members,
        touches: HashMap::new(),
        memo: HashMap::new(),
    };
    for block in &mut func.blocks {
        let Some((term, effects)) = block.ops.split_last_mut() else {
            continue;
        };
        for op in effects {
            op.for_each_class_id_mut(|c| *c = sink.value(egraph, *c, ALL));
        }
        match term {
            EffectfulOp::Jump { .. } => {}
            EffectfulOp::Branch { cond, .. } => {
                let c = cond.class_mut();
                *c = sink.value(egraph, *c, ALL);
            }
            _ => term.for_each_class_id_mut(|c| *c = sink.value(egraph, *c, ALL)),
        }
        for (target, args) in terminator_edges_mut(term) {
            for (i, arg) in args.class_ids_mut().enumerate() {
                let bits = members.bits_at(target, i);
                *arg = sink.value(egraph, *arg, bits);
            }
        }
    }
    true
}

/// Parameters that pass one masked total between them.
struct Web {
    /// How many low bits the mask keeps, less than the width.
    bits: u32,
    /// Each member's block, position and class.
    members: Vec<(BlockId, usize, ClassId)>,
    /// The masked values edges pass in, by class.
    masked: BTreeSet<ClassId>,
    /// Whether no value passed in has a bit above the mask, so a member always
    /// equalled itself masked.
    exact: bool,
}

/// The members of a set of webs, looked up the two ways the passes need.
struct Members {
    /// The web, the bits and `exact` of each member class.
    classes: BTreeMap<ClassId, (usize, u32, bool)>,
    positions: BTreeMap<(BlockId, usize), u32>,
}

impl Members {
    fn new(webs: &[Web]) -> Self {
        let mut found = Members {
            classes: BTreeMap::new(),
            positions: BTreeMap::new(),
        };
        for (w, web) in webs.iter().enumerate() {
            for &(block, i, class) in &web.members {
                found.classes.insert(class, (w, web.bits, web.exact));
                found.positions.insert((block, i), web.bits);
            }
        }
        found
    }

    /// How many bits of its argument a parameter needs.
    fn bits_at(&self, block: BlockId, i: usize) -> u32 {
        self.positions.get(&(block, i)).copied().unwrap_or(ALL)
    }
}

/// `x & c` with `c` constant: the class of `x`, and `c` in the type's width.
fn masked(egraph: &EGraph, node: &ENode) -> Option<(ClassId, u64)> {
    if node.op != Op::Pure(PureOp::And) {
        return None;
    }
    let (a, b) = (node.children[0], node.children[1]);
    let (x, (v, ty)) = match (egraph.get_constant(a), egraph.get_constant(b)) {
        (None, Some(k)) => (a, k),
        (Some(k), None) => (b, k),
        _ => return None,
    };
    Some((
        egraph.unionfind.find_immutable(x),
        v as u64 & type_mask(&ty),
    ))
}

/// The number of low bits `mask` keeps when it keeps nothing else.
fn low_bits(mask: u64) -> Option<u32> {
    (mask != 0 && mask & mask.wrapping_add(1) == 0).then(|| mask.trailing_ones())
}

/// The masks a value passed along an edge ends in, looking through `Select`s.
fn outer_masks(egraph: &EGraph, c: ClassId, found: &mut Vec<u32>) {
    let Some(node) = single_node(egraph, c) else {
        return;
    };
    if let Op::Pure(PureOp::Select(_)) = node.op {
        outer_masks(egraph, node.children[1], found);
        outer_masks(egraph, node.children[2], found);
    } else if let Some(bits) = masked(egraph, node).and_then(|(_, m)| low_bits(m)) {
        found.push(bits);
    }
}

fn find_webs(func: &Function, egraph: &EGraph, preds: &[Vec<usize>]) -> Vec<Web> {
    let mut webs = Vec::new();
    let mut taken: BTreeSet<ClassId> = BTreeSet::new();
    for (b, block) in func.blocks.iter().enumerate() {
        for (i, ty) in block.param_types.iter().enumerate() {
            let Some(class) = egraph.block_param_class(block.id, i as u32) else {
                continue;
            };
            if !ty.is_integer() || taken.contains(&class) {
                continue;
            }
            let mut masks = Vec::new();
            for &p in &preds[b] {
                if let Some(arg) = header_arg(func, p, block.id, i) {
                    outer_masks(egraph, arg, &mut masks);
                }
            }
            let Some(&bits) = masks.iter().max().filter(|&&k| k < ty.bit_width()) else {
                continue;
            };
            let web = grow(func, egraph, preds, &taken, (block.id, i, class), bits);
            if let Some(web) = web {
                taken.extend(web.members.iter().map(|m| m.2));
                webs.push(web);
            }
        }
    }
    webs
}

/// The web of `bits` low bits around one parameter, or `None` when a member's
/// class is not the parameter alone and so cannot take on a new meaning, or when
/// no masked value reads the web: a total is what this is about, and moving any
/// other mask gains nothing.
fn grow(
    func: &Function,
    egraph: &EGraph,
    preds: &[Vec<usize>],
    taken: &BTreeSet<ClassId>,
    seed: (BlockId, usize, ClassId),
    bits: u32,
) -> Option<Web> {
    let mask = (1u64 << bits) - 1;
    let mut web = Web {
        bits,
        members: vec![seed],
        masked: BTreeSet::new(),
        exact: true,
    };
    let mut next = 0;
    while next < web.members.len() {
        let (id, i, class) = web.members[next];
        next += 1;
        if !matches!(
            single_node(egraph, class)?.op,
            Op::Pure(PureOp::BlockParam(..))
        ) {
            return None;
        }
        let block = func.blocks.iter().position(|b| b.id == id)?;
        web.exact &= !preds[block].is_empty();
        let mut passed: Vec<ClassId> = Vec::new();
        for &p in &preds[block] {
            for (target, args) in terminator_edges(func.blocks[p].ops.last()?) {
                if target == id {
                    passed.push(args.class_ids().nth(i)?);
                }
            }
        }
        while let Some(c) = passed.pop() {
            let c = egraph.unionfind.find_immutable(c);
            if web.members.iter().any(|m| m.2 == c) {
                continue;
            }
            if let Some(node) = single_node(egraph, c) {
                if let Op::Pure(PureOp::Select(_)) = node.op {
                    passed.extend([node.children[1], node.children[2]]);
                    continue;
                }
                if let Some((_, m)) = masked(egraph, node)
                    && m & !mask == 0
                {
                    if m == mask {
                        web.masked.insert(c);
                    }
                    continue;
                }
            }
            let known = match egraph.get_constant(c) {
                Some((v, _)) => u64::try_from(v).ok(),
                None => largest_value(func, egraph, preds, c, &mut BTreeMap::new()),
            };
            if known.is_some_and(|v| v <= mask) {
                continue;
            }
            match single_node(egraph, c).map(|n| &n.op) {
                Some(Op::Pure(PureOp::BlockParam(b, j, _))) if !taken.contains(&c) => {
                    web.members.push((*b, *j as usize, c));
                }
                _ => web.exact = false,
            }
        }
    }
    let members: BTreeSet<ClassId> = web.members.iter().map(|m| m.2).collect();
    let mut seen = HashMap::new();
    web.masked
        .iter()
        .any(|&c| reads(egraph, c, &|c| members.contains(&c), &mut seen))
        .then_some(web)
}

/// Whether `c` is computed from a class `is_member` accepts.
fn reads(
    egraph: &EGraph,
    c: ClassId,
    is_member: &impl Fn(ClassId) -> bool,
    seen: &mut HashMap<ClassId, bool>,
) -> bool {
    let c = egraph.unionfind.find_immutable(c);
    if let Some(&known) = seen.get(&c) {
        return known;
    }
    // Entered as `false` first: a merged class can hold a node over itself.
    seen.insert(c, false);
    let found = is_member(c)
        || egraph
            .class(c)
            .nodes
            .iter()
            .flat_map(|n| &n.children)
            .any(|&k| reads(egraph, k, is_member, seen));
    seen.insert(c, found);
    found
}

/// What a value asked for in its low `bits` asks of its operands.
enum Demands {
    /// The node is a mask that keeps every bit asked for: its operand will do.
    Unmasked(ClassId),
    /// How many low bits are needed of each child, in order.
    Children(SmallVec<[u32; 3]>),
}

fn demands(egraph: &EGraph, node: &ENode, bits: u32) -> Demands {
    let Op::Pure(op) = &node.op else {
        return Demands::Children(smallvec![ALL; node.children.len()]);
    };
    if let Some((x, mask)) = masked(egraph, node) {
        if bits != ALL && mask.trailing_ones() >= bits {
            return Demands::Unmasked(x);
        }
        // Nothing above the mask's highest bit reaches the result.
        let bits = bits.min(64 - mask.leading_zeros());
        return Demands::Children(smallvec![bits; 2]);
    }
    let width = |c: ClassId| {
        egraph
            .class(egraph.unionfind.find_immutable(c))
            .ty
            .bit_width()
    };
    Demands::Children(match op {
        PureOp::Add | PureOp::Sub | PureOp::Mul | PureOp::And | PureOp::Or | PureOp::Xor => {
            smallvec![bits; 2]
        }
        PureOp::Shl => smallvec![bits, ALL],
        PureOp::Select(_) => smallvec![ALL, bits, bits],
        PureOp::Trunc(ty) => smallvec![bits.min(ty.bit_width())],
        PureOp::Zext(_) | PureOp::Sext(_) if bits <= width(node.children[0]) => smallvec![bits],
        _ => smallvec![ALL; node.children.len()],
    })
}

/// `bits` as a count for a value of `c`'s type.
fn in_width(egraph: &EGraph, c: ClassId, bits: u32) -> u32 {
    let ty = &egraph.class(c).ty;
    if ty.is_integer() && bits < ty.bit_width() {
        bits
    } else {
        ALL
    }
}

/// Which webs gain from sinking their mask and survive it.
fn judge(
    func: &Function,
    egraph: &EGraph,
    loops: &BTreeMap<usize, BTreeSet<usize>>,
    webs: &[Web],
) -> Vec<bool> {
    let members = Members::new(webs);
    // The blocks each web masks its total in: the innermost loop around each
    // edge that passes a masked value.
    let mut masks_in: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); webs.len()];
    for (b, block) in func.blocks.iter().enumerate() {
        let edges = block.ops.last().map(terminator_edges).unwrap_or_default();
        for (w, web) in webs.iter().enumerate() {
            let passes_masked = edges.iter().any(|(target, args)| {
                args.class_ids().enumerate().any(|(i, c)| {
                    web.members.iter().any(|m| (m.0, m.1) == (*target, i))
                        && ends_in(egraph, c, &web.masked)
                })
            });
            let innermost = loops.values().filter(|body| body.contains(&b));
            if passes_masked && let Some(body) = innermost.min_by_key(|body| body.len()) {
                masks_in[w].extend(body);
            }
        }
    }
    let mut masked_by: BTreeMap<ClassId, Vec<usize>> = BTreeMap::new();
    for (w, web) in webs.iter().enumerate() {
        for &c in &web.masked {
            masked_by.entry(c).or_default().push(w);
        }
    }

    let mut kept: Vec<bool> = masks_in.iter().map(|blocks| !blocks.is_empty()).collect();
    let mut touches = HashMap::new();
    for (b, block) in func.blocks.iter().enumerate() {
        let mut work: Vec<(ClassId, u32)> = Vec::new();
        if let Some((term, effects)) = block.ops.split_last() {
            for op in effects {
                op.for_each_class_id(|c| work.push((c, ALL)));
            }
            match term {
                EffectfulOp::Jump { .. } => {}
                EffectfulOp::Branch { cond, .. } => work.push((cond.class(), ALL)),
                _ => term.for_each_class_id(|c| work.push((c, ALL))),
            }
            for (target, args) in terminator_edges(term) {
                for (i, c) in args.class_ids().enumerate() {
                    work.push((c, members.bits_at(target, i)));
                }
            }
        }
        let mut seen: HashSet<(ClassId, u32)> = HashSet::new();
        while let Some((c, bits)) = work.pop() {
            let c = egraph.unionfind.find_immutable(c);
            let bits = in_width(egraph, c, bits);
            let is_member = |c| members.classes.contains_key(&c);
            if !reads(egraph, c, &is_member, &mut touches) || !seen.insert((c, bits)) {
                continue;
            }
            if let Some(&(w, kept_bits, exact)) = members.classes.get(&c) {
                if bits > kept_bits && (!exact || masks_in[w].contains(&b)) {
                    kept[w] = false;
                }
                continue;
            }
            for &w in masked_by.get(&c).into_iter().flatten() {
                if bits > webs[w].bits && masks_in[w].contains(&b) {
                    kept[w] = false;
                }
            }
            let Some(node) = single_node(egraph, c) else {
                // Several forms of one value: which to rebuild is not this
                // pass's to choose, so every member under it stays as it is.
                for (&m, &(w, ..)) in &members.classes {
                    if reads(egraph, c, &|c| c == m, &mut HashMap::new()) {
                        kept[w] = false;
                    }
                }
                continue;
            };
            match demands(egraph, node, bits) {
                Demands::Unmasked(x) => work.push((x, bits)),
                Demands::Children(each) => {
                    work.extend(node.children.iter().copied().zip(each));
                }
            }
        }
    }
    kept
}

/// Whether `c`, looking through `Select`s, is one of `masked`.
fn ends_in(egraph: &EGraph, c: ClassId, masked: &BTreeSet<ClassId>) -> bool {
    let c = egraph.unionfind.find_immutable(c);
    masked.contains(&c)
        || single_node(egraph, c).is_some_and(|n| {
            matches!(n.op, Op::Pure(PureOp::Select(_)))
                && n.children[1..].iter().any(|&k| ends_in(egraph, k, masked))
        })
}

/// Rebuilds values over members that hold unmasked totals.
struct Sink<'a> {
    members: &'a Members,
    touches: HashMap<ClassId, bool>,
    memo: HashMap<(ClassId, u32), ClassId>,
}

impl Sink<'_> {
    /// A class that agrees with what `c` was in its low `bits`.
    fn value(&mut self, egraph: &mut EGraph, c: ClassId, bits: u32) -> ClassId {
        let c = egraph.unionfind.find_immutable(c);
        let bits = in_width(egraph, c, bits);
        if let Some(&(_, kept, exact)) = self.members.classes.get(&c) {
            if bits <= kept {
                return c;
            }
            debug_assert!(exact, "a member read whole was masked on every edge");
            let ty = egraph.class(c).ty.clone();
            let mask = egraph.add(ENode {
                op: Op::Pure(PureOp::Iconst(((1u64 << kept) - 1) as i64, ty)),
                children: smallvec![],
            });
            return egraph.add(ENode {
                op: Op::Pure(PureOp::And),
                children: smallvec![c, mask],
            });
        }
        let is_member = |c| self.members.classes.contains_key(&c);
        if !reads(egraph, c, &is_member, &mut self.touches) {
            return c;
        }
        if let Some(&done) = self.memo.get(&(c, bits)) {
            return done;
        }
        let node = single_node(egraph, c)
            .expect("`judge` refuses a web read through a merged class")
            .clone();
        let rebuilt = match demands(egraph, &node, bits) {
            Demands::Unmasked(x) => self.value(egraph, x, bits),
            Demands::Children(each) => {
                let children = node
                    .children
                    .iter()
                    .zip(each)
                    .map(|(&k, bits)| self.value(egraph, k, bits))
                    .collect();
                egraph.add(ENode {
                    op: node.op,
                    children,
                })
            }
        };
        self.memo.insert((c, bits), rebuilt);
        rebuilt
    }
}
