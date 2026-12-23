//! Stores that end every way into a join become one store at the join.
//!
//! ```text
//! T: store [p], x; jump J          T: jump J(x)
//! F: store [p], y; jump J    =>    F: jump J(y)
//! J: ...                           J(v): store [p], v; ...
//! ```
//!
//! The choice between `x` and `y` is then a value: if-conversion makes it a
//! `Select`, a later load of `[p]` takes it from a register, and the vectorizer
//! is left a body whose effects all run on every iteration.
//!
//! The store must be the last effect of each block that jumps to the join, so
//! moving it across the edge passes no other effect. The address needs no check
//! of its own: one class named in two blocks is built from values that dominate
//! both, and those dominate the join as well.
//!
//! A loop header is no join here. A store moved from the back edge to the header
//! would leave the body it belongs to.

use crate::egraph::EGraph;
use crate::ir::effectful::{EffOperand, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, PureOp};
use crate::ir::source::Line;
use crate::ir::types::Type;

use super::cfg::{compute_rpo, predecessor_indices};

/// Moves every store it can. Returns whether anything changed.
pub(super) fn run_store_join(func: &mut Function, egraph: &mut EGraph) -> bool {
    let rpo = compute_rpo(func);
    let preds = predecessor_indices(func);
    let mut position = vec![usize::MAX; func.blocks.len()];
    for (at, &block) in rpo.iter().enumerate() {
        position[block] = at;
    }
    let mut changed = false;
    // In reverse postorder, so a store that reaches an inner join is there to be
    // moved on to the outer one.
    for &join in &rpo {
        let ways_in = &preds[join];
        if ways_in.len() < 2 || ways_in.iter().any(|&p| position[p] >= position[join]) {
            continue;
        }
        // Stores leave the arms last first, and each goes in front of the one before.
        while let Some((addr, ty, values)) = shared_last_store(func, egraph, ways_in) {
            move_to_join(func, egraph, join, ways_in, (addr, ty), &values);
            changed = true;
        }
    }
    changed
}

/// Returns the address, type and values of the store that ends every block of
/// `ways_in`, if each ends with a store to that address and a jump.
fn shared_last_store(
    func: &Function,
    egraph: &EGraph,
    ways_in: &[usize],
) -> Option<(ClassId, Type, Vec<ClassId>)> {
    let mut place: Option<(ClassId, &Type)> = None;
    let mut values = Vec::with_capacity(ways_in.len());
    for &block in ways_in {
        let [
            ..,
            EffectfulOp::Store { addr, val, ty, .. },
            EffectfulOp::Jump { .. },
        ] = func.blocks[block].ops.as_slice()
        else {
            return None;
        };
        let here = (egraph.unionfind.find_immutable(addr.class()), ty);
        if *place.get_or_insert(here) != here {
            return None;
        }
        values.push(egraph.unionfind.find_immutable(val.class()));
    }
    let (addr, ty) = place?;
    Some((addr, ty.clone(), values))
}

/// Replaces the last store of each block of `ways_in` with one at the start of
/// `join`. Its value is a new parameter, or the one value where all store the same.
fn move_to_join(
    func: &mut Function,
    egraph: &mut EGraph,
    join: usize,
    ways_in: &[usize],
    (addr, ty): (ClassId, Type),
    values: &[ClassId],
) {
    for &block in ways_in {
        let ops = &mut func.blocks[block].ops;
        ops.remove(ops.len() - 2);
    }
    let value = if values.iter().all(|v| *v == values[0]) {
        values[0]
    } else {
        for (&block, &value) in ways_in.iter().zip(values) {
            let Some(EffectfulOp::Jump { args, .. }) = func.blocks[block].ops.last_mut() else {
                unreachable!("`shared_last_store` takes only blocks that end in a jump");
            };
            args.expect_classes_mut().push(value);
        }
        let id = func.blocks[join].id;
        let index = func.blocks[join].param_types.len() as u32;
        func.blocks[join].param_types.push(ty.clone());
        egraph.add_op(PureOp::BlockParam(id, index, ty.clone()), &[])
    };
    func.blocks[join].ops.insert(
        0,
        EffectfulOp::Store {
            addr: EffOperand::Class(addr),
            val: EffOperand::Class(value),
            ty,
            // The line of either store would claim that its way was taken.
            line: Line::NONE,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::FunctionBuilder;
    use crate::ir::condcode::CondCode;

    /// `if (x < 1) { arms[0] } else { arms[1] }`, each arm a list of stores of a
    /// constant to `p + offset`. Returns how many stores are left in the arms, the
    /// offsets of those in the join, and how many parameters the join has.
    fn stores_after(arms: [&[(i64, i64)]; 2]) -> (usize, Vec<i64>, usize) {
        let mut b = FunctionBuilder::new("f", &[Type::I64, Type::I32], &[]);
        let (p, x) = (b.params()[0], b.params()[1]);
        let [yes, no, join] = [(); 3].map(|()| b.create_block());
        let one = b.iconst(1, Type::I32);
        let less = b.icmp(CondCode::Slt, x, one);
        b.branch(less, yes, no, &[], &[]);
        for (block, stores) in [(yes, arms[0]), (no, arms[1])] {
            b.set_block(block);
            for &(offset, value) in stores {
                let offset = b.iconst(offset, Type::I64);
                let addr = b.add(p, offset);
                let value = b.iconst(value, Type::I32);
                b.store(addr, value);
            }
            b.jump(join, &[]);
        }
        b.set_block(join);
        b.ret(None);
        let mut func = b.finalize().expect("a function");
        let mut egraph = func.egraph.take().expect("a graph");
        run_store_join(&mut func, &mut egraph);
        let offset_of = |addr: ClassId| {
            let sum = &egraph.class(egraph.unionfind.find_immutable(addr)).nodes[0];
            let constant = sum.children.iter().find_map(|&c| egraph.get_constant(c));
            constant.expect("an address at a constant offset").0
        };
        let stores = |at: usize| -> Vec<i64> {
            func.blocks[at]
                .ops
                .iter()
                .filter_map(|op| match op {
                    EffectfulOp::Store { addr, .. } => Some(offset_of(addr.class())),
                    _ => None,
                })
                .collect()
        };
        let params = func.blocks[3].param_types.len();
        (stores(1).len() + stores(2).len(), stores(3), params)
    }

    #[test]
    fn a_store_that_ends_both_arms_moves() {
        let (left, moved, params) = stores_after([&[(0, 5)], &[(0, 6)]]);
        assert_eq!((left, moved, params), (0, vec![0], 1));
    }

    #[test]
    fn a_value_both_arms_store_needs_no_parameter() {
        let (left, moved, params) = stores_after([&[(0, 5)], &[(0, 5)]]);
        assert_eq!((left, moved, params), (0, vec![0], 0));
    }

    #[test]
    fn two_stores_keep_their_order() {
        let (left, moved, params) = stores_after([&[(0, 5), (4, 6)], &[(0, 7), (4, 8)]]);
        assert_eq!((left, moved, params), (0, vec![0, 4], 2));
    }

    #[test]
    fn stores_to_two_places_stay() {
        let (left, moved, params) = stores_after([&[(0, 5)], &[(4, 6)]]);
        assert_eq!((left, moved, params), (2, vec![], 0));
        let (left, moved, _) = stores_after([&[(0, 5)], &[]]);
        assert_eq!((left, moved), (1, vec![]));
    }
}
