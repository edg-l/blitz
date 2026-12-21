//! Scalar values of a loop body said over lanes.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::{EGraph, ENode};
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use crate::compile::indvar::{is_invariant, rebuild_at_entry, single_node};

use super::group::{Group, deinterleave};

/// An effect of a vector body, keyed by the position of the scalar effect it
/// stands for and its place among that one's vector effects; sorting by the
/// key puts the vector body in the scalar body's order.
pub(super) type Placed = ((usize, usize), EffectfulOp);

/// A scalar value of the body, said over lanes.
///
/// `of` answers with the vector whose lane `k` is the scalar's value at
/// iteration `i + k`, or `None` when the expression holds something that is
/// not lane-wise in the store's width (see the module docs). Loads become
/// vector loads appended to `effects`, in the order the body made them.
pub(super) struct Translator<'a> {
    pub(super) lanes: Lanes,
    pub(super) counter: ClassId,
    /// The vector header, and the parameter of it that carries the induction
    /// vector `{i, ..., i+L-1}` if the loop needs one.
    pub(super) induction_param: (BlockId, u32),
    /// That parameter, once a value read the counter. A node made without the
    /// parameter would claim a position the next pass gives to its own.
    pub(super) induction: Option<ClassId>,
    /// What a scalar class is in the vector loop's terms: the scalar
    /// header's parameters as the vector header's, and any uniform value the
    /// vector loop recomputes, such as a load from an address every lane
    /// shares.
    pub(super) substitution: BTreeMap<ClassId, ClassId>,
    /// Values the loop defines that are the same in every lane, which a
    /// lane-wise expression splats like an invariant.
    pub(super) uniform: BTreeSet<ClassId>,
    pub(super) groups: &'a [Group],
    /// Each lane-typed load the body makes, by result class: its group and
    /// field.
    pub(super) loads: BTreeMap<ClassId, (usize, usize)>,
    /// Each load group's field vectors, once a value needed one.
    pub(super) group_fields: HashMap<usize, Vec<ClassId>>,
    pub(super) param_steps: &'a BTreeMap<ClassId, i64>,
    pub(super) loop_defined: &'a BTreeSet<ClassId>,
    pub(super) invariant_cache: HashMap<ClassId, bool>,
    pub(super) rebuild_memo: HashMap<ClassId, Option<ClassId>>,
    pub(super) memo: HashMap<ClassId, Option<ClassId>>,
    /// The vector loads, each keyed by its group's position in the body and
    /// its place among the group's vectors.
    pub(super) effects: Vec<Placed>,
}

impl Translator<'_> {
    pub(super) fn vec(egraph: &mut EGraph, op: VecOp, children: &[ClassId]) -> ClassId {
        egraph.add(ENode {
            op: Op::Pure(PureOp::Vec(op)),
            children: children.iter().copied().collect(),
        })
    }

    /// `c` in the vector header's terms, for a value the vector body names
    /// directly (an address, an invariant).
    pub(super) fn scalar(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        rebuild_at_entry(
            egraph,
            c,
            &self.substitution,
            self.loop_defined,
            &mut self.rebuild_memo,
        )
    }

    /// A load group's field vectors: its whole vectors read in memory order
    /// at the group's position, then de-interleaved.
    pub(super) fn fields_of(&mut self, egraph: &mut EGraph, group: usize) -> Option<Vec<ClassId>> {
        if let Some(done) = self.group_fields.get(&group) {
            return Some(done.clone());
        }
        let g = &self.groups[group];
        let (count, position, start) = (g.fields, g.position(), g.start);
        let start = self.scalar(egraph, start)?;
        let vectors: Vec<ClassId> = (0..count)
            .map(|j| {
                let addr = offset(egraph, start, 16 * j as i64);
                let uid = egraph.fresh_effect_uid();
                let result = egraph.add(ENode {
                    op: Op::Pseudo(PseudoOp::LoadResult(uid, Type::V128)),
                    children: smallvec![],
                });
                self.effects.push((
                    (position, j),
                    EffectfulOp::Load {
                        addr: EffOperand::Class(addr),
                        ty: Type::V128,
                        result: EffOperand::Class(result),
                    },
                ));
                result
            })
            .collect();
        let fields = deinterleave(egraph, self.lanes, vectors);
        self.group_fields.insert(group, fields.clone());
        Some(fields)
    }

    pub(super) fn of(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        let c = egraph.unionfind.find_immutable(c);
        if let Some(&done) = self.memo.get(&c) {
            return done;
        }
        let result = self.translate(egraph, c);
        self.memo.insert(c, result);
        result
    }

    pub(super) fn translate(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        let lanes = self.lanes;
        let ty = egraph.class(c).ty.clone();
        // Narrower than a lane, the value's low bits are not the lane's.
        if !ty.is_integer() || ty.bit_width() < lanes.lane_bits() {
            return None;
        }
        if c == self.counter {
            let (block, index) = self.induction_param;
            let node = ENode {
                op: Op::Pure(PureOp::BlockParam(block, index, Type::V128)),
                children: smallvec![],
            };
            return Some(*self.induction.get_or_insert_with(|| egraph.add(node)));
        }
        if let Some((k, _)) = egraph.get_constant(c) {
            return Some(Self::vec(egraph, VecOp::Const(lanes.splat_bits(k)), &[]));
        }
        if let Some(&(group, field)) = self.loads.get(&c) {
            return self.fields_of(egraph, group).map(|fields| fields[field]);
        }
        if self.uniform.contains(&c)
            || is_invariant(
                egraph,
                c,
                self.param_steps,
                self.loop_defined,
                &mut self.invariant_cache,
            )
        {
            let scalar = self.scalar(egraph, c)?;
            return Some(Self::vec(egraph, VecOp::Splat(lanes), &[scalar]));
        }

        let node = single_node(egraph, c)?.clone();
        let child = |k: usize| node.children[k];
        let binary = match node.op {
            Op::Pure(PureOp::Add) => Some(VecOp::Add(lanes)),
            Op::Pure(PureOp::Sub) => Some(VecOp::Sub(lanes)),
            Op::Pure(PureOp::And) => Some(VecOp::And),
            Op::Pure(PureOp::Or) => Some(VecOp::Or),
            Op::Pure(PureOp::Xor) => Some(VecOp::Xor),
            // SSE2 multiplies 16-bit lanes, and the e-graph builds 32-bit
            // ones from `pmuludq`; other widths need a constant factor, which
            // it turns into shifts and adds.
            Op::Pure(PureOp::Mul)
                if matches!(lanes, Lanes::I16x8 | Lanes::I32x4)
                    || egraph.get_constant(child(0)).is_some()
                    || egraph.get_constant(child(1)).is_some() =>
            {
                Some(VecOp::Mul(lanes))
            }
            _ => None,
        };
        if let Some(op) = binary {
            let a = self.of(egraph, child(0))?;
            let b = self.of(egraph, child(1))?;
            return Some(Self::vec(egraph, op, &[a, b]));
        }
        match node.op {
            Op::Pure(PureOp::Shl) => {
                let (n, _) = egraph.get_constant(child(1))?;
                let n = u32::try_from(n).ok()?;
                if n >= lanes.lane_bits() {
                    return Some(Self::vec(egraph, VecOp::Const(0), &[]));
                }
                let a = self.of(egraph, child(0))?;
                Some(Self::vec(egraph, VecOp::Shl(lanes, n as u8), &[a]))
            }
            // The lane is the low bits of the result, which a truncation or
            // an extension from at least the lane's width leaves alone. A
            // narrower operand fails the width check on the recursion.
            Op::Pure(PureOp::Trunc(_) | PureOp::Sext(_) | PureOp::Zext(_)) => {
                self.of(egraph, child(0))
            }
            _ => None,
        }
    }
}

/// Lane `k` of `v` as a scalar of the lane type: shuffled down to lane 0 by
/// the dwords it occupies, then extracted.
pub(super) fn lane_of(egraph: &mut EGraph, lanes: Lanes, v: ClassId, k: usize) -> ClassId {
    let moved = match lanes {
        _ if k == 0 => v,
        Lanes::I32x4 => Translator::vec(egraph, VecOp::Shuffle32(k as u8), &[v]),
        Lanes::I64x2 => {
            let low = (2 * k) as u8;
            Translator::vec(egraph, VecOp::Shuffle32(low | (low + 1) << 2), &[v])
        }
        Lanes::I8x16 | Lanes::I16x8 => {
            unreachable!("groups_of interleaves only 32- and 64-bit lanes")
        }
    };
    Translator::vec(egraph, VecOp::Extract0(lanes), &[moved])
}

/// `addr + bytes`, or `addr` itself at zero.
pub(super) fn offset(egraph: &mut EGraph, addr: ClassId, bytes: i64) -> ClassId {
    if bytes == 0 {
        return addr;
    }
    let ty = egraph.class(addr).ty.clone();
    let k = egraph.add(ENode {
        op: Op::Pure(PureOp::Iconst(bytes, ty)),
        children: smallvec![],
    });
    egraph.add(ENode {
        op: Op::Pure(PureOp::Add),
        children: smallvec![addr, k],
    })
}
