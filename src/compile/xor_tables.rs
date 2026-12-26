//! A chain of shifts and xors over one value is read from two small tables instead.
//!
//! ```text
//! c1 = c & 1 ? (c >> 1) ^ P : c >> 1
//! ...                                   =>   (c >> 8) ^ T0[c & 15] ^ T1[c >> 4 & 15]
//! c8 = c7 & 1 ? (c7 >> 1) ^ P : c7 >> 1
//! ```
//!
//! # Why it is the same value
//!
//! Shifts, extensions, xor and masks are *linear* in the bits of their operand: each bit of
//! the result is the xor of some of its bits, and perhaps a constant. So is a choice between
//! two values that differ by a constant, where one bit decides. What is built from linear
//! steps over one value is linear in that value, so what each of its bits contributes says
//! everything ([`Linear`]). Nothing here knows what a CRC is.
//!
//! Most bits of a CRC step only move, which one shift does for all of them. The others are
//! covered four at a time by a table of 16 entries ([`XorTable`]).
//!
//! # When
//!
//! - One or two tables are enough: 128 bytes for a 32-bit value. With none, the value is
//!   its source moved, or the source itself, and a class that holds a node over itself is
//!   more than the passes before the rewrite can walk.
//! - The chain is at least half as long again as the lookup, counted in operations that wait
//!   for each other. The rest is margin for a table that is not in the cache.
//! - The value is used in a loop, and nothing outside the chain reads a step of it. Its steps
//!   would be computed beside the tables otherwise.
//!
//! The lookup joins the class of the value, and the cost model picks between the two.
//! After the vectorizer, which does such a chain in lanes where it can.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use crate::egraph::EGraph;
use crate::egraph::known_bits::type_mask;
use crate::ir::condcode::CondCode;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp, SymbolModel, XorTable};
use crate::ir::types::Type;

use super::cfg::{collect_block_roots, natural_loops};
use super::indvar::single_node;

/// The most tables one value is read from.
const MAX_TABLES: usize = 2;

/// Gives every value that qualifies its lookup form. Returns whether any did.
pub(super) fn run_xor_tables(func: &Function, egraph: &mut EGraph) -> bool {
    let loops = natural_loops(func);
    if loops.is_empty() {
        return false;
    }
    let uses = Uses::new(func, egraph);
    let in_loops: BTreeSet<usize> = loops.into_values().flatten().collect();
    let mut looped = BTreeSet::new();
    for block in in_loops {
        for root in collect_block_roots(&func.blocks[block], egraph) {
            reach(egraph, root, &mut looped);
        }
    }

    let mut analysis = Analysis::new(egraph);
    let mut plans = Vec::new();
    for &value in &looped {
        let linear = analysis.linear(value);
        let Some(source) = linear.source.filter(|&s| s != value) else {
            continue;
        };
        let [from, to] = [source, value].map(|c| &egraph.class(c).ty);
        if let Some(plan) = Plan::new(&linear, from, to)
            && !plan.tables.is_empty()
            && 2 * linear.depth >= 3 * plan.depth()
            && uses.only_from_within(egraph, value, source)
        {
            plans.push((value, source, plan));
        }
    }
    // A step near the end of a long chain qualifies as its end does. Nothing but the chain
    // reads it, so only the last one is wanted.
    let ends: Vec<_> = plans
        .iter()
        .filter(|(value, source, _)| {
            !plans.iter().any(|(other, start, _)| {
                other != value && start == source && cone(egraph, *other, *start).contains(value)
            })
        })
        .collect();
    for (value, source, plan) in &ends {
        let lookup = plan.build(egraph, *source);
        egraph.merge(*value, lookup);
    }
    egraph.rebuild();
    !ends.is_empty()
}

/// Adds `from` and everything it is computed from to `seen`.
fn reach(egraph: &EGraph, from: ClassId, seen: &mut BTreeSet<ClassId>) {
    let mut work = vec![from];
    while let Some(c) = work.pop() {
        if c == ClassId::NONE {
            continue;
        }
        let c = egraph.unionfind.find_immutable(c);
        if seen.insert(c) {
            work.extend(egraph.class(c).nodes.iter().flat_map(|n| &n.children));
        }
    }
}

/// The classes `value` is computed from `source` through, both ends left out.
fn cone(egraph: &EGraph, value: ClassId, source: ClassId) -> BTreeSet<ClassId> {
    let mut seen = BTreeSet::new();
    let mut work = vec![value];
    while let Some(c) = work.pop() {
        let Some(node) = single_node(egraph, c) else {
            continue;
        };
        for &child in &node.children {
            let child = egraph.unionfind.find_immutable(child);
            let is_step = child != source && egraph.get_constant(child).is_none();
            if is_step && seen.insert(child) {
                work.push(child);
            }
        }
    }
    seen
}

/// Who reads each class.
struct Uses {
    readers: BTreeMap<ClassId, BTreeSet<ClassId>>,
    /// Read by an operation of the CFG.
    by_effects: BTreeSet<ClassId>,
}

impl Uses {
    fn new(func: &Function, egraph: &EGraph) -> Self {
        let roots = func.blocks.iter().map(|b| collect_block_roots(b, egraph));
        let by_effects: BTreeSet<ClassId> = roots.flatten().collect();
        let mut live = BTreeSet::new();
        for &root in &by_effects {
            reach(egraph, root, &mut live);
        }
        let mut readers: BTreeMap<ClassId, BTreeSet<ClassId>> = BTreeMap::new();
        for &class in &live {
            for &child in egraph.class(class).nodes.iter().flat_map(|n| &n.children) {
                if child != ClassId::NONE {
                    let child = egraph.unionfind.find_immutable(child);
                    readers.entry(child).or_default().insert(class);
                }
            }
        }
        Uses {
            readers,
            by_effects,
        }
    }

    /// Whether every step between `source` and `value` is read by those steps and `value`
    /// alone.
    fn only_from_within(&self, egraph: &EGraph, value: ClassId, source: ClassId) -> bool {
        let steps = cone(egraph, value, source);
        steps.iter().all(|step| {
            !self.by_effects.contains(step)
                && self
                    .readers
                    .get(step)
                    .into_iter()
                    .flatten()
                    .all(|reader| *reader == value || steps.contains(reader))
        })
    }
}

/// A value as the xor of a constant and one column for each set bit of a source.
#[derive(Clone)]
pub(super) struct Linear {
    /// `None` for a constant.
    pub(super) source: Option<ClassId>,
    /// What bit `i` of the source contributes.
    pub(super) columns: [u64; 64],
    pub(super) constant: u64,
    /// The operations on the longest way from the source.
    pub(super) depth: u32,
}

impl Linear {
    pub(super) fn constant(value: u64) -> Self {
        Linear {
            source: None,
            columns: [0; 64],
            constant: value,
            depth: 0,
        }
    }

    /// A value that is its own source.
    fn opaque(class: ClassId, width: u32) -> Self {
        Self::bits_at(class, 0, width)
    }

    /// The `width` bits of `source` from bit `at` up.
    pub(super) fn bits_at(source: ClassId, at: u32, width: u32) -> Self {
        let mut columns = [0; 64];
        for bit in 0..width {
            columns[(at + bit) as usize] = 1 << bit;
        }
        Linear {
            source: Some(source),
            columns,
            constant: 0,
            depth: 0,
        }
    }

    /// Every bit that is set for some value of the source.
    fn bits(&self) -> u64 {
        self.columns.iter().fold(self.constant, |all, c| all | c)
    }

    /// The value after `step`, which has to be linear and take zero to zero.
    fn map(&self, depth: u32, step: impl Fn(u64) -> u64) -> Self {
        Linear {
            source: self.source,
            columns: self.columns.map(&step),
            constant: step(self.constant),
            depth: self.depth + depth,
        }
    }

    /// The xor of two values, unless they have two sources.
    fn xor(&self, other: &Self) -> Option<Self> {
        let mut sum = self.clone();
        sum.source = one_source([self, other])?;
        for (column, c) in sum.columns.iter_mut().zip(other.columns) {
            *column ^= c;
        }
        sum.constant ^= other.constant;
        sum.depth = self.depth.max(other.depth) + 1;
        Some(sum)
    }
}

/// The source the values share, `Some(None)` where all are constant.
fn one_source<const N: usize>(values: [&Linear; N]) -> Option<Option<ClassId>> {
    let mut sources = values.iter().filter_map(|v| v.source);
    let first = sources.next();
    sources.all(|s| Some(s) == first).then_some(first)
}

/// One bit: the parity of some bits of a source, and a constant.
struct Condition {
    of: Linear,
    /// The bits of the source it is the parity of.
    chosen: [bool; 64],
    constant: bool,
}

pub(super) struct Analysis<'a> {
    egraph: &'a EGraph,
    memo: HashMap<ClassId, Rc<Linear>>,
}

impl<'a> Analysis<'a> {
    pub(super) fn new(egraph: &'a EGraph) -> Self {
        Analysis {
            egraph,
            memo: HashMap::new(),
        }
    }

    /// Takes `class` to be `value`, whatever it is computed from.
    pub(super) fn assume(&mut self, class: ClassId, value: Linear) {
        let class = self.egraph.unionfind.find_immutable(class);
        self.memo.insert(class, Rc::new(value));
    }

    /// `class` over the deepest single source it is linear in, which can be itself.
    pub(super) fn linear(&mut self, class: ClassId) -> Rc<Linear> {
        let class = self.egraph.unionfind.find_immutable(class);
        if let Some(known) = self.memo.get(&class) {
            return known.clone();
        }
        let ty = &self.egraph.class(class).ty;
        let width = if ty.is_integer() { ty.bit_width() } else { 0 };
        let opaque = Rc::new(Linear::opaque(class, width));
        // First, since a class can hold a node over itself.
        self.memo.insert(class, opaque.clone());
        let found = if let Some((value, ty)) = self.egraph.get_constant(class) {
            Rc::new(Linear::constant(value as u64 & type_mask(&ty)))
        } else if width > 0 {
            self.step(class, width).map_or(opaque, Rc::new)
        } else {
            opaque
        };
        self.memo.insert(class, found.clone());
        found
    }

    fn width(&self, class: ClassId) -> u32 {
        let class = self.egraph.unionfind.find_immutable(class);
        self.egraph.class(class).ty.bit_width()
    }

    /// `class`, whose type has `width` bits, as one more step over its operands.
    fn step(&mut self, class: ClassId, width: u32) -> Option<Linear> {
        let egraph = self.egraph;
        let node = single_node(egraph, class)?;
        let Op::Pure(op) = &node.op else {
            return None;
        };
        let all = u64::MAX >> (64 - width);
        let children = node.children.as_slice();
        match (op, children) {
            (PureOp::Xor, &[a, b]) => self.linear(a).xor(&self.linear(b)),
            // Where no bit is set in both, nothing carries.
            (PureOp::Or | PureOp::Add, &[a, b]) => {
                let (a, b) = (self.linear(a), self.linear(b));
                (a.bits() & b.bits() == 0).then(|| a.xor(&b)).flatten()
            }
            (PureOp::And, &[a, b]) => {
                let (a, b) = (self.linear(a), self.linear(b));
                match (a.source, b.source) {
                    (_, None) => Some(a.map(1, |v| v & b.constant)),
                    (None, _) => Some(b.map(1, |v| v & a.constant)),
                    _ => None,
                }
            }
            // A single bit times a constant is the constant or nothing.
            (PureOp::Sub, &[zero, bit]) if is_zero(egraph, zero) => self.scaled(bit, u64::MAX, all),
            (PureOp::Mul, &[a, b]) => match (egraph.get_constant(a), egraph.get_constant(b)) {
                (None, Some((by, _))) => self.scaled(a, by as u64, all),
                (Some((by, _)), None) => self.scaled(b, by as u64, all),
                _ => None,
            },
            (PureOp::Shl | PureOp::Shr | PureOp::Sar, &[a, by]) => {
                let by = egraph.get_constant(by)?.0 as u64;
                if by >= u64::from(width) {
                    return None;
                }
                let a = self.linear(a);
                Some(match op {
                    PureOp::Shl => a.map(1, |v| v << by & all),
                    PureOp::Shr => a.map(1, |v| v >> by),
                    _ => a.map(1, |v| (sign_extended(v, width) >> by) as u64 & all),
                })
            }
            (PureOp::Zext(_), &[a]) => Some(self.linear(a).map(0, |v| v)),
            (PureOp::Trunc(_), &[a]) => Some(self.linear(a).map(0, |v| v & all)),
            (PureOp::Sext(_), &[a]) => {
                let from = self.width(a);
                let extend = |v| sign_extended(v, from) as u64 & all;
                Some(self.linear(a).map(1, extend))
            }
            (PureOp::Select(cc), &[flags, yes, no]) => self.choice(*cc, flags, yes, no),
            _ => None,
        }
    }

    /// `class * by` where `class` has at most one bit that is ever set.
    fn scaled(&mut self, class: ClassId, by: u64, all: u64) -> Option<Linear> {
        let bit = self.linear(class);
        let single = bit.bits().count_ones() <= 1;
        single.then(|| bit.map(1, |v| v.wrapping_mul(by) & all))
    }

    /// One of two values a constant apart, as one bit decides.
    fn choice(
        &mut self,
        cc: CondCode,
        flags: ClassId,
        yes: ClassId,
        no: ClassId,
    ) -> Option<Linear> {
        let condition = self.condition(cc, flags)?;
        let (yes, no) = (self.linear(yes), self.linear(no));
        let apart = yes.xor(&no)?;
        if apart.columns.iter().any(|&c| c != 0) {
            return None;
        }
        let mut chosen = (*no).clone();
        chosen.source = one_source([&yes, &no, &condition.of])?;
        for (column, picked) in chosen.columns.iter_mut().zip(condition.chosen) {
            if picked {
                *column ^= apart.constant;
            }
        }
        if condition.constant {
            chosen.constant ^= apart.constant;
        }
        chosen.depth = yes.depth.max(no.depth).max(condition.of.depth) + 1;
        Some(chosen)
    }

    /// `cc` of the comparison in `flags`, where one bit of what it compares decides.
    fn condition(&mut self, cc: CondCode, flags: ClassId) -> Option<Condition> {
        let node = single_node(self.egraph, flags)?;
        let (Op::Pure(PureOp::Icmp(_)), &[a, b]) = (&node.op, node.children.as_slice()) else {
            return None;
        };
        let (with, ty) = self.egraph.get_constant(b)?;
        let with = with as u64 & type_mask(&ty);
        let a = self.linear(a);
        let sign = 1 << (ty.bit_width() - 1);
        let is_negative = |cc| match cc {
            CondCode::Slt if with == 0 => Some(true),
            CondCode::Sge if with == 0 => Some(false),
            CondCode::Sle if with == type_mask(&ty) => Some(true),
            CondCode::Sgt if with == type_mask(&ty) => Some(false),
            _ => None,
        };
        // The bit that decides, and whether the condition holds when it is set.
        let (bit, when_set) = if let Some(when_set) = is_negative(cc) {
            (sign, when_set)
        } else {
            let equal = match cc {
                CondCode::Eq => true,
                CondCode::Ne => false,
                _ => return None,
            };
            let varies = a.columns.iter().fold(0, |all, c| all | c);
            // The other bits are constant. Unless they agree, the answer is too.
            if varies.count_ones() != 1 || (a.constant ^ with) & !varies != 0 {
                return None;
            }
            (varies, equal == (with & varies != 0))
        };
        Some(Condition {
            chosen: a.columns.map(|c| c & bit != 0),
            constant: (a.constant & bit != 0) == when_set,
            of: a.map(1, |v| v),
        })
    }
}

fn is_zero(egraph: &EGraph, class: ClassId) -> bool {
    egraph.get_constant(class).is_some_and(|(v, _)| v == 0)
}

fn sign_extended(v: u64, width: u32) -> i64 {
    let unused = 64 - width;
    ((v << unused) as i64) >> unused
}

/// A linear value as a shift of its source, table lookups and a constant.
pub(super) struct Plan {
    from: Type,
    to: Type,
    /// How far the source moves left, and right where negative. `None` where no shift
    /// helps.
    shift: Option<i32>,
    /// The lowest source bit each table covers, and the table.
    tables: Vec<(u32, XorTable)>,
    constant: u64,
}

impl Plan {
    /// The plan with the fewest tables for a value of type `to` over a source of type `from`,
    /// or `None` where that is more than [`MAX_TABLES`].
    pub(super) fn new(linear: &Linear, from: &Type, to: &Type) -> Option<Self> {
        let width = from.bit_width();
        let shifts = (1 - width as i32..to.bit_width() as i32).map(Some);
        let mut best: Option<Plan> = None;
        for shift in std::iter::once(None).chain(shifts) {
            let moved = |bit: u32| match shift {
                None => 0,
                Some(by) => {
                    let at = bit as i32 + by;
                    let lands = (0..to.bit_width() as i32).contains(&at);
                    if lands { 1 << at } else { 0 }
                }
            };
            let left = |bit: u32| {
                if bit < width {
                    linear.columns[bit as usize] ^ moved(bit)
                } else {
                    0
                }
            };
            let mut tables = Vec::new();
            let mut bit = 0;
            while bit < width && tables.len() <= MAX_TABLES {
                if left(bit) == 0 {
                    bit += 1;
                    continue;
                }
                let columns = [0, 1, 2, 3].map(|i| left(bit + i));
                tables.push((bit, XorTable::new(to.clone(), columns)));
                bit += XorTable::BITS;
            }
            let fewer = best.as_ref().is_none_or(|b| tables.len() < b.tables.len());
            if tables.len() <= MAX_TABLES && fewer {
                best = Some(Plan {
                    from: from.clone(),
                    to: to.clone(),
                    shift,
                    tables,
                    constant: linear.constant,
                });
            }
        }
        best
    }

    /// The operations on the longest way through: a shift, a mask, a load and the xors.
    pub(super) fn depth(&self) -> u32 {
        const LOAD: u32 = 4;
        let parts = self.tables.len() + usize::from(self.shift.is_some());
        let joined = parts.next_power_of_two().trailing_zeros() + u32::from(self.constant != 0);
        2 + LOAD + joined
    }

    /// The value over `source`. The source has to reach it, by a shift or by a table.
    pub(super) fn build(&self, egraph: &mut EGraph, source: ClassId) -> ClassId {
        let mut parts = Vec::new();
        // Extended before the shift and the mask, whose results would each need it.
        let extended = resized(egraph, source, &self.from, &Type::I64);
        for (bit, table) in &self.tables {
            let low = shifted(egraph, extended, &Type::I64, -(*bit as i32));
            let last = (1 << XorTable::BITS) - 1;
            let mask = egraph.add_op(PureOp::Iconst(last, Type::I64), &[]);
            let index = egraph.add_op(PureOp::And, &[low, mask]);
            let address = egraph.add_op(
                PseudoOp::GlobalAddr(table.symbol(), SymbolModel::Direct),
                &[],
            );
            parts.push(egraph.add_op(PureOp::Lookup(table.clone()), &[address, index]));
        }
        if let Some(by) = self.shift {
            // In the wider of the two types, so that no bit is lost on the way.
            let wide = if self.from.bit_width() > self.to.bit_width() {
                &self.from
            } else {
                &self.to
            };
            let source = resized(egraph, source, &self.from, wide);
            let moved = shifted(egraph, source, wide, by);
            parts.push(resized(egraph, moved, wide, &self.to));
        }
        if self.constant != 0 {
            let constant = sign_extended(self.constant, self.to.bit_width());
            parts.push(egraph.add_op(PureOp::Iconst(constant, self.to.clone()), &[]));
        }
        let joined = parts
            .into_iter()
            .reduce(|a, b| egraph.add_op(PureOp::Xor, &[a, b]));
        joined.expect("a plan reads its source")
    }
}

/// `class` moved left by `by`, right where negative.
pub(super) fn shifted(egraph: &mut EGraph, class: ClassId, ty: &Type, by: i32) -> ClassId {
    let op = match by {
        0 => return class,
        1.. => PureOp::Shl,
        _ => PureOp::Shr,
    };
    let amount = PureOp::Iconst(i64::from(by.abs()), ty.clone());
    let amount = egraph.add_op(amount, &[]);
    egraph.add_op(op, &[class, amount])
}

/// `class` zero-extended or cut to `to`.
pub(super) fn resized(egraph: &mut EGraph, class: ClassId, from: &Type, to: &Type) -> ClassId {
    let op = match from.bit_width().cmp(&to.bit_width()) {
        std::cmp::Ordering::Less => PureOp::Zext(to.clone()),
        std::cmp::Ordering::Equal => return class,
        std::cmp::Ordering::Greater => PureOp::Trunc(to.clone()),
    };
    egraph.add_op(op, &[class])
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;
    use crate::ir::builder::{FunctionBuilder, Value};

    /// What the analysis says of the value `build` makes from one parameter: its constant
    /// and columns, or `None` where it is not linear in the parameter.
    fn columns_of(
        ty: &Type,
        build: impl FnOnce(&mut FunctionBuilder, Value) -> Value,
    ) -> Option<Linear> {
        let mut b = FunctionBuilder::new("f", from_ref(ty), from_ref(ty));
        let x = b.params()[0];
        let y = build(&mut b, x);
        b.ret(Some(y));
        let mut func = b.finalize().expect("one block");
        let egraph = func.egraph.take().expect("builder attaches an e-graph");
        let root = collect_block_roots(&func.blocks[0], &egraph)[0];
        let mut analysis = Analysis::new(&egraph);
        let linear = analysis.linear(root);
        linear
            .source
            .is_some_and(|s| s != root)
            .then(|| (*linear).clone())
    }

    fn at(linear: &Linear, x: u64) -> u64 {
        let chosen = (0..64).filter(|bit| x >> bit & 1 == 1);
        chosen.fold(linear.constant, |sum, bit| sum ^ linear.columns[bit])
    }

    /// Samples with every single bit, and some with many.
    fn samples() -> impl Iterator<Item = u32> {
        let mixed = (0..200u32).map(|i| i.wrapping_mul(0x9e37_79b9) ^ i << 7);
        (0..32)
            .map(|bit| 1 << bit)
            .chain([0, u32::MAX])
            .chain(mixed)
    }

    #[test]
    fn a_step_of_a_reflected_crc() {
        const POLY: u32 = 0xedb8_8320;
        let linear = columns_of(&Type::I32, |b, c| {
            let one = b.iconst(1, Type::I32);
            let zero = b.iconst(0, Type::I32);
            let poly = b.iconst(i64::from(POLY as i32), Type::I32);
            let moved = b.shr(c, one);
            let flipped = b.xor(moved, poly);
            let bit = b.and(c, one);
            let odd = b.icmp(CondCode::Ne, bit, zero);
            b.select(CondCode::Ne, odd, flipped, moved)
        })
        .expect("linear");
        for x in samples() {
            let want = if x & 1 == 1 { x >> 1 ^ POLY } else { x >> 1 };
            assert_eq!(at(&linear, x.into()), want.into(), "{x:#x}");
        }
    }

    #[test]
    fn the_sign_decides() {
        for (cc, negative) in [(CondCode::Slt, true), (CondCode::Sge, false)] {
            let linear = columns_of(&Type::I32, |b, c| {
                let one = b.iconst(1, Type::I32);
                let zero = b.iconst(0, Type::I32);
                let poly = b.iconst(0x04c1_1db7, Type::I32);
                let moved = b.shl(c, one);
                let flipped = b.xor(moved, poly);
                let sign = b.icmp(cc, c, zero);
                b.select(cc, sign, flipped, moved)
            })
            .expect("linear");
            for x in samples() {
                let flip = (x >> 31 == 1) == negative;
                let want = x << 1 ^ if flip { 0x04c1_1db7 } else { 0 };
                assert_eq!(at(&linear, x.into()), want.into(), "{cc:?} {x:#x}");
            }
        }
    }

    #[test]
    fn an_arithmetic_shift_repeats_the_sign() {
        let linear = columns_of(&Type::I32, |b, c| {
            let five = b.iconst(5, Type::I32);
            let moved = b.sar(c, five);
            b.xor(moved, c)
        })
        .expect("linear");
        for x in samples() {
            let want = ((x as i32) >> 5) as u32 ^ x;
            assert_eq!(at(&linear, x.into()), want.into(), "{x:#x}");
        }
    }

    #[test]
    fn a_carry_or_two_deciding_bits_are_not_linear() {
        let sum = columns_of(&Type::I32, |b, c| {
            let one = b.iconst(1, Type::I32);
            let moved = b.shr(c, one);
            b.add(c, moved)
        });
        assert!(sum.is_none());
        let either = columns_of(&Type::I32, |b, c| {
            let three = b.iconst(3, Type::I32);
            let zero = b.iconst(0, Type::I32);
            let low = b.and(c, three);
            let flipped = b.xor(c, three);
            let any = b.icmp(CondCode::Ne, low, zero);
            b.select(CondCode::Ne, any, flipped, c)
        });
        assert!(either.is_none());
    }

    #[test]
    fn a_table_is_what_its_columns_say() {
        let table = XorTable::new(Type::I16, [0x1021, 0x2042, 0x4084, 0x8108]);
        assert_eq!(table.entry(0b1011), Some(0x1021 ^ 0x2042 ^ 0x8108));
        assert_eq!(table.entry(16), None);
        let bytes = table.bytes();
        assert_eq!(bytes.len(), 32);
        assert_eq!(bytes[2..4], [0x21, 0x10]);
    }
}
