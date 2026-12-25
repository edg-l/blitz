//! Below a branch that proves a value is not negative, it is divided and widened unsigned.
//!
//! ```text
//! B: branch n >= 0 -> body, out        body: load [p + sext(n)]  =>  load [p + zext(n)]
//! B: branch v > 9 -> body, out         body: v / 10              =>  zext(v) * m >> s
//! ```
//!
//! What is known of a value in a block is [`super::ranges`]' answer.
//!
//! A signed division by a constant corrects its result for a negative dividend, which costs a
//! shift and a subtraction, and a sign extension is an operation where a zero extension is a
//! copy that costs nothing.
//!
//! The two sides are different values where `v` is negative, so they are not merged. The
//! unsigned one is a class of its own, and the readers are pointed at it. That needs the proof
//! in every block that computes the signed one. A value also computed elsewhere is left alone,
//! since both would be computed.
//!
//! Runs after the loop passes, which read an index as the sign extension it is written as.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::egraph::divide::{quotient_up_to, remainder_up_to};
use crate::egraph::known_bits::type_mask;
use crate::egraph::{EGraph, ENode};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::types::Type;

use super::cfg::collect_block_roots;
use super::indvar::single_node;
use super::licm::ExtraRoots;
use super::ranges::Ranges;

/// Makes every such value unsigned. Returns whether there was one.
///
/// `hoisted` is what LICM computes in each block besides what the block's operations read.
pub(super) fn run_branch_facts(
    func: &mut Function,
    egraph: &mut EGraph,
    hoisted: &ExtraRoots,
) -> bool {
    let signed = computed_from_signed(func, egraph, hoisted);
    if signed.is_empty() {
        return false;
    }
    let mut ranges = Ranges::new(func, egraph);
    let mut unsigned: BTreeMap<ClassId, Option<Unsigned>> = BTreeMap::new();
    for (b, block) in func.blocks.iter().enumerate() {
        let mut work = collect_block_roots(block, egraph);
        work.extend(hoisted.get(&b).into_iter().flatten());
        let mut seen = BTreeSet::new();
        while let Some(c) = work.pop() {
            let c = egraph.unionfind.find_immutable(c);
            if !signed.contains(&c) || !seen.insert(c) {
                continue;
            }
            let form = single_node(egraph, c).and_then(|node| unsigned_form(egraph, node));
            if let Some((x, form)) = form {
                let each = unsigned.entry(c).or_insert(Some(form));
                if ranges.at(egraph, x, b).low < 0 {
                    *each = None;
                }
            }
            let nodes = &egraph.class(c).nodes;
            work.extend(nodes.iter().flat_map(|n| n.children.iter().copied()));
        }
    }
    unsigned.retain(|_, form| form.is_some());
    if unsigned.is_empty() {
        return false;
    }

    let mut rebuild = Rebuild {
        unsigned,
        memo: HashMap::new(),
    };
    for block in &mut func.blocks {
        for op in &mut block.ops {
            op.for_each_class_id_mut(|c| *c = rebuild.value(egraph, *c));
        }
    }
    true
}

/// The classes that are such a value or are computed from one. The question is asked in each
/// block that uses a value, and most of what a block uses has none below it.
fn computed_from_signed(
    func: &Function,
    egraph: &EGraph,
    hoisted: &ExtraRoots,
) -> HashSet<ClassId> {
    let roots = func.blocks.iter();
    let mut work: Vec<ClassId> = roots
        .flat_map(|block| collect_block_roots(block, egraph))
        .chain(hoisted.values().flatten().copied())
        .collect();
    let mut seen = HashSet::new();
    let mut read_by: HashMap<ClassId, Vec<ClassId>> = HashMap::new();
    let mut signed = Vec::new();
    while let Some(c) = work.pop() {
        let c = egraph.unionfind.find_immutable(c);
        if !seen.insert(c) {
            continue;
        }
        if single_node(egraph, c).is_some_and(|node| unsigned_form(egraph, node).is_some()) {
            signed.push(c);
        }
        for &child in egraph.class(c).nodes.iter().flat_map(|n| &n.children) {
            let child = egraph.unionfind.find_immutable(child);
            read_by.entry(child).or_default().push(c);
            work.push(child);
        }
    }
    let mut above = HashSet::new();
    while let Some(c) = signed.pop() {
        if above.insert(c) {
            signed.extend(read_by.get(&c).into_iter().flatten());
        }
    }
    above
}

/// The operation that gives a signed one's result while its operand is not negative.
#[derive(Clone)]
enum Unsigned {
    Zext(Type),
    Quotient(u64),
    Remainder(u64),
}

impl Unsigned {
    fn of(&self, egraph: &mut EGraph, x: ClassId) -> ClassId {
        let largest = |egraph: &EGraph| {
            let positive = type_mask(&egraph.class(x).ty) >> 1;
            egraph.upper_bound(x).min(positive)
        };
        match self {
            Unsigned::Zext(to) => egraph.add_op(PureOp::Zext(to.clone()), &[x]),
            Unsigned::Quotient(d) => quotient_up_to(egraph, x, *d, largest(egraph)),
            Unsigned::Remainder(d) => remainder_up_to(egraph, x, *d, largest(egraph)),
        }
    }
}

/// The operand of a signed operation, and the unsigned one.
fn unsigned_form(egraph: &EGraph, node: &ENode) -> Option<(ClassId, Unsigned)> {
    let Op::Pure(op) = &node.op else {
        return None;
    };
    // The rules for a division by 1 are in `egraph::algebraic`.
    let divisor = || {
        let (d, _) = egraph.get_constant(*node.children.get(1)?)?;
        u64::try_from(d).ok().filter(|&d| d > 1)
    };
    let form = match op {
        PureOp::Sext(to) => Unsigned::Zext(to.clone()),
        PureOp::SDiv => Unsigned::Quotient(divisor()?),
        PureOp::SRem => Unsigned::Remainder(divisor()?),
        _ => return None,
    };
    Some((egraph.unionfind.find_immutable(node.children[0]), form))
}

/// Rebuilds the values computed from one that becomes unsigned.
struct Rebuild {
    unsigned: BTreeMap<ClassId, Option<Unsigned>>,
    memo: HashMap<ClassId, ClassId>,
}

impl Rebuild {
    fn value(&mut self, egraph: &mut EGraph, c: ClassId) -> ClassId {
        let c = egraph.unionfind.find_immutable(c);
        if let Some(&done) = self.memo.get(&c) {
            return done;
        }
        // A class of several forms keeps them. It is the same value, computed as before.
        let Some(node) = single_node(egraph, c).cloned() else {
            return c;
        };
        let children: Vec<ClassId> = node.children.clone().into_iter().collect();
        let rebuilt: Vec<ClassId> = children.iter().map(|&k| self.value(egraph, k)).collect();
        let form = self.unsigned.get(&c).cloned().flatten();
        let same = children
            .iter()
            .zip(&rebuilt)
            .all(|(&k, &r)| egraph.unionfind.find_immutable(k) == r);
        let new = match form {
            Some(form) => form.of(egraph, rebuilt[0]),
            None if same => c,
            None => egraph.add(ENode {
                op: node.op,
                children: rebuilt.into_iter().collect(),
            }),
        };
        self.memo.insert(c, new);
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::FunctionBuilder;
    use crate::ir::condcode::CondCode;

    /// `if (p0 cc k) return p0 / 10;`, dividing after the join too where `twice` asks for it.
    /// Returns whether the pass changed the division.
    fn divides_unsigned(cc: CondCode, k: i64, divisor: i64, twice: bool) -> bool {
        let one = [Type::I32];
        let mut b = FunctionBuilder::new("f", &one, &one);
        let x = b.params()[0];
        let [inside, out] = [(); 2].map(|()| b.create_block());
        let end = b.iconst(k, Type::I32);
        let flags = b.icmp(cc, x, end);
        b.branch(flags, inside, out, &[], &[]);
        b.set_block(inside);
        let by = b.iconst(divisor, Type::I32);
        let quotient = b.sdiv(x, by);
        b.ret(Some(quotient));
        b.set_block(out);
        b.ret(Some(if twice { quotient } else { x }));
        let mut func = b.finalize().expect("a guarded division");
        let mut egraph = func.egraph.take().expect("builder attaches an e-graph");
        run_branch_facts(&mut func, &mut egraph, &ExtraRoots::new())
    }

    #[test]
    fn a_branch_that_proves_the_sign_makes_the_division_unsigned() {
        use CondCode::*;
        for (cc, k) in [
            (Sge, 0),
            (Sgt, -1),
            (Sgt, 9),
            (Ule, 90),
            (Ult, i32::MIN.into()),
        ] {
            assert!(divides_unsigned(cc, k, 10, false), "{cc:?} {k}");
        }
    }

    #[test]
    fn a_division_that_may_be_negative_stays_signed() {
        use CondCode::*;
        for (cc, k) in [
            (Sge, -1),
            (Slt, 9),
            (Ne, 0),
            (Uge, 5),
            (Ule, i32::MIN.into()),
        ] {
            assert!(!divides_unsigned(cc, k, 10, false), "{cc:?} {k}");
        }
        assert!(!divides_unsigned(Sge, 0, -10, false));
        assert!(!divides_unsigned(Sge, 0, 10, true));
    }
}
