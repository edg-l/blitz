//! Scalar values of a loop body said over lanes.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use smallvec::smallvec;

use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{FloatCmp, FloatLanes, FloatOp, Lanes, VecOp};

use crate::compile::indvar::{is_invariant, rebuild_at_entry, single_node};

use super::flatten::Joins;
use super::group::{Group, deinterleave, join_lanes};
use super::widen::VecPair;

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
    /// What each parameter of a block inside the body holds.
    pub(super) joins: &'a Joins,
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
    /// The same for values said over lanes twice as wide.
    pub(super) wide_memo: HashMap<ClassId, Option<VecPair>>,
    /// The 64-bit elements beside 32-bit lanes.
    pub(super) pairs: HashMap<ClassId, Option<VecPair>>,
    /// Whether some lane was computed at twice its width and packed.
    pub(super) widened: bool,
    /// Whether integer lanes were converted to floats.
    pub(super) converted: bool,
    /// The vector loads, each keyed by its group's position in the body and
    /// its place among the group's vectors.
    pub(super) effects: Vec<Placed>,
}

impl Translator<'_> {
    pub(super) fn vec(egraph: &mut EGraph, op: VecOp, children: &[ClassId]) -> ClassId {
        egraph.add_op(PureOp::Vec(op), children)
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

    /// Whether `c` is one value in every iteration a vector covers.
    pub(super) fn same_in_every_lane(&mut self, egraph: &EGraph, c: ClassId) -> bool {
        self.uniform.contains(&c)
            || is_invariant(
                egraph,
                c,
                self.param_steps,
                self.loop_defined,
                &mut self.invariant_cache,
            )
    }

    /// Reads `count` whole vectors in memory order, at a load group's position.
    pub(super) fn whole_vectors(
        &mut self,
        egraph: &mut EGraph,
        group: usize,
        count: usize,
    ) -> Option<Vec<ClassId>> {
        self.load_each(egraph, group, count, 16, Type::V128)
    }

    /// Reads `count` values of type `ty`, `apart` bytes from one another, at a load group's
    /// position.
    fn load_each(
        &mut self,
        egraph: &mut EGraph,
        group: usize,
        count: usize,
        apart: i64,
        ty: Type,
    ) -> Option<Vec<ClassId>> {
        let g = &self.groups[group];
        let (position, start, line) = (g.position(), g.start, g.line());
        let start = self.scalar(egraph, start)?;
        let mut load = |j: usize| {
            let addr = offset(egraph, start, apart * j as i64);
            let uid = egraph.fresh_effect_uid();
            let result = egraph.add_op(PseudoOp::LoadResult(uid, ty.clone()), &[]);
            self.effects.push((
                (position, j),
                EffectfulOp::Load {
                    addr: EffOperand::Class(addr),
                    ty: ty.clone(),
                    result: EffOperand::Class(result),
                    within: None,
                    line,
                },
            ));
            result
        };
        Some((0..count).map(&mut load).collect())
    }

    /// A load group's field vectors: its whole vectors read in memory order
    /// at the group's position, then de-interleaved. A gathered group is one
    /// vector, joined from a scalar load per lane.
    pub(super) fn fields_of(&mut self, egraph: &mut EGraph, group: usize) -> Option<Vec<ClassId>> {
        if let Some(done) = self.group_fields.get(&group) {
            return Some(done.clone());
        }
        let g = &self.groups[group];
        let (count, gathered, lanes) = (g.fields, g.gathered, self.lanes);
        let fields = if gathered {
            let record = count as i64 * i64::from(lanes.lane_bits() / 8);
            let each = lanes.count() as usize;
            let loaded = self.load_each(egraph, group, each, record, lanes.lane_type())?;
            let single: Vec<ClassId> = loaded
                .iter()
                .map(|&lane| Self::vec(egraph, VecOp::Insert0(lanes), &[lane]))
                .collect();
            vec![join_lanes(egraph, lanes, &single)]
        } else {
            let loaded = self.whole_vectors(egraph, group, count)?;
            deinterleave(egraph, lanes, loaded)
        };
        self.group_fields.insert(group, fields.clone());
        Some(fields)
    }

    pub(super) fn of(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<ClassId> {
        let c = self.joins.resolve(egraph, c);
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
        let floats = FloatLanes::of(&ty);
        let fits = match floats {
            Some(floats) => floats.lanes() == lanes,
            // Narrower than a lane, the value's low bits are not the lane's.
            None => ty.is_integer() && ty.bit_width() >= lanes.lane_bits(),
        };
        if !fits {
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
            if self.groups[group].pair {
                // The low dword of each 64-bit element.
                let pair = self.whole_vectors(egraph, group, 2)?;
                return Some(Self::vec(egraph, VecOp::Evens(lanes), &pair));
            }
            return self.fields_of(egraph, group).map(|fields| fields[field]);
        }
        if self.same_in_every_lane(egraph, c) {
            let scalar = self.scalar(egraph, c)?;
            let splat = floats.map_or(VecOp::Splat(lanes), VecOp::SplatFloat);
            return Some(Self::vec(egraph, splat, &[scalar]));
        }

        let node = single_node(egraph, c)?.clone();
        let child = |k: usize| node.children[k];
        let binary = match node.op {
            Op::Pure(PureOp::Add) => Some(VecOp::Add(lanes)),
            Op::Pure(PureOp::Sub) => Some(VecOp::Sub(lanes)),
            Op::Pure(PureOp::And) => Some(VecOp::And),
            Op::Pure(PureOp::Or) => Some(VecOp::Or),
            Op::Pure(PureOp::Xor) => Some(VecOp::Xor),
            Op::Pure(PureOp::Fadd) => floats.map(|l| VecOp::Float(FloatOp::Add, l)),
            Op::Pure(PureOp::Fsub) => floats.map(|l| VecOp::Float(FloatOp::Sub, l)),
            Op::Pure(PureOp::Fmul) => floats.map(|l| VecOp::Float(FloatOp::Mul, l)),
            Op::Pure(PureOp::Fdiv) => floats.map(|l| VecOp::Float(FloatOp::Div, l)),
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
            Op::Pure(PureOp::Shr | PureOp::Sar) => {
                let (n, _) = egraph.get_constant(child(1))?;
                let n = u32::try_from(n).ok()?;
                let signed = node.op == Op::Pure(PureOp::Sar);
                self.shift_right(egraph, child(0), n, signed)
                    .or_else(|| self.narrowed(egraph, child(0), n))
            }
            // The low byte of a product, which no instruction computes in byte lanes.
            Op::Pure(PureOp::Mul) => self.narrowed(egraph, c, 0),
            // The lane is the low bits of the result, which a truncation or
            // an extension from at least the lane's width leaves alone. A
            // narrower operand fails the width check on the recursion.
            Op::Pure(PureOp::Trunc(_) | PureOp::Sext(_) | PureOp::Zext(_)) => {
                self.of(egraph, child(0))
            }
            Op::Pure(PureOp::IntToFloat(_)) if floats == Some(FloatLanes::F32x4) => {
                let ints = self.before_conversion(egraph, c)?;
                let convert = VecOp::IntsToFloats(FloatLanes::F32x4);
                Some(Self::vec(egraph, convert, &[ints]))
            }
            Op::Pure(PureOp::Select(cc)) => {
                let (mask, picks_first) = self.mask(egraph, cc, child(0))?;
                let (a, b) = (self.of(egraph, child(1))?, self.of(egraph, child(2))?);
                let (yes, no) = if picks_first { (a, b) } else { (b, a) };
                Some(
                    min_or_max(egraph, mask, yes, no)
                        .unwrap_or_else(|| blend(egraph, mask, yes, no)),
                )
            }
            _ => None,
        }
    }

    /// `c >> n` shifted lane by lane, where the lanes hold all of `c`.
    fn shift_right(
        &mut self,
        egraph: &mut EGraph,
        c: ClassId,
        n: u32,
        signed: bool,
    ) -> Option<ClassId> {
        let lanes = self.lanes;
        if n >= lanes.lane_bits() {
            return None;
        }
        let (v, fills_with_sign) = self.shifted_right(egraph, c, signed)?;
        let v = self.of(egraph, v)?;
        let op = if fills_with_sign {
            VecOp::Sar(lanes, n as u8)
        } else {
            VecOp::Shr(lanes, n as u8)
        };
        Some(if n == 0 {
            v
        } else {
            Self::vec(egraph, op, &[v])
        })
    }

    /// The value whose lanes a right shift of `c` shifts, and whether it fills with
    /// the sign. High bits come down into the lane, so what is above it has to be
    /// known: `c` is exactly a lane wide, or extended from that. SSE2 has no
    /// arithmetic shift of bytes or of 64-bit lanes.
    fn shifted_right(&self, egraph: &EGraph, c: ClassId, signed: bool) -> Option<(ClassId, bool)> {
        let lane = self.lanes.lane_type();
        let c = self.joins.resolve(egraph, c);
        let (v, fills_with_sign) = if egraph.class(c).ty == lane {
            (c, signed)
        } else {
            let node = single_node(egraph, c)?;
            let fills_with_sign = match node.op {
                Op::Pure(PureOp::Zext(_)) => false,
                Op::Pure(PureOp::Sext(_)) if signed => true,
                _ => return None,
            };
            let from = node.children[0];
            (egraph.class(from).ty == lane).then_some((from, fills_with_sign))?
        };
        let has_form = !fills_with_sign || matches!(self.lanes, Lanes::I16x8 | Lanes::I32x4);
        has_form.then_some((v, fills_with_sign))
    }

    /// `a cc b` as a comparison of values exactly a lane wide: itself, or for
    /// two values extended from that width, or one and a constant in its range,
    /// the comparison before the extension. Sign extension keeps both orders.
    /// Zero extension makes every value positive, where the signed order is the
    /// unsigned one.
    fn at_lane_width(
        &self,
        egraph: &mut EGraph,
        a: ClassId,
        b: ClassId,
        cc: CondCode,
    ) -> Option<(ClassId, ClassId, CondCode)> {
        let lane = self.lanes.lane_type();
        if egraph.class(a).ty == lane {
            return Some((a, b, cc));
        }
        let sides = [a, b].map(|c| self.joins.resolve(egraph, c));
        // The value before its extension, and whether that kept the sign.
        let extended = sides.map(|c| {
            let node = single_node(egraph, c)?;
            let signed = match node.op {
                Op::Pure(PureOp::Sext(_)) => true,
                Op::Pure(PureOp::Zext(_)) => false,
                _ => return None,
            };
            (egraph.class(node.children[0]).ty == lane).then_some((node.children[0], signed))
        });
        let signed = extended.iter().flatten().next()?.1;
        let bits = lane.bit_width();
        let range = if signed {
            -(1i64 << (bits - 1))..1 << (bits - 1)
        } else {
            0..1 << bits
        };
        let mut narrow = |k: usize| match extended[k] {
            Some((c, s)) => (s == signed).then_some(c),
            None => {
                let (v, _) = egraph.get_constant(sides[k])?;
                let up = 64 - bits;
                range
                    .contains(&v)
                    .then(|| egraph.add_op(PureOp::Iconst(v << up >> up, lane.clone()), &[]))
            }
        };
        let (a, b) = (narrow(0)?, narrow(1)?);
        let cc = match cc {
            CondCode::Slt if !signed => CondCode::Ult,
            CondCode::Sle if !signed => CondCode::Ule,
            CondCode::Sgt if !signed => CondCode::Ugt,
            CondCode::Sge if !signed => CondCode::Uge,
            cc => cc,
        };
        Some((a, b, cc))
    }

    /// Lanes of all ones where a comparison comes out one way and of zeros
    /// where it comes out the other, and whether the ones are where `cc` holds.
    ///
    /// A comparison reads whole values, not their low bits, so the values
    /// compared have to be exactly a lane wide.
    fn mask(
        &mut self,
        egraph: &mut EGraph,
        cc: CondCode,
        flags: ClassId,
    ) -> Option<(ClassId, bool)> {
        let lanes = self.lanes;
        let node = single_node(egraph, flags)?;
        if let Op::Pure(PureOp::Fcmp(_)) = node.op {
            let [a, b] = [node.children[0], node.children[1]];
            let floats = FloatLanes::of(&egraph.class(egraph.unionfind.find_immutable(a)).ty)?;
            let (a, b) = (self.of(egraph, a)?, self.of(egraph, b)?);
            return compare_float_lanes(egraph, floats, cc, a, b);
        }
        if !matches!(node.op, Op::Pure(PureOp::Icmp(_))) || lanes == Lanes::I64x2 {
            return None;
        }
        let (a, b, cc) = self.at_lane_width(egraph, node.children[0], node.children[1], cc)?;
        let (a, b) = (self.of(egraph, a)?, self.of(egraph, b)?);
        compare_lanes(egraph, lanes, cc, a, b)
    }
}

/// Lanes of all ones where `a cc b` comes out one way and of zeros where it comes out
/// the other, and whether the ones are where it holds. Lanes of up to 32 bits.
pub(super) fn compare_lanes(
    egraph: &mut EGraph,
    lanes: Lanes,
    cc: CondCode,
    mut a: ClassId,
    mut b: ClassId,
) -> Option<(ClassId, bool)> {
    if matches!(
        cc,
        CondCode::Ult | CondCode::Ule | CondCode::Ugt | CondCode::Uge
    ) {
        // Flipping the top bit turns the unsigned order into the signed one.
        let top = lanes.splat_bits(1 << (lanes.lane_bits() - 1));
        let top = Translator::vec(egraph, VecOp::Const(top), &[]);
        a = Translator::vec(egraph, VecOp::Xor, &[a, top]);
        b = Translator::vec(egraph, VecOp::Xor, &[b, top]);
    }
    let (op, args, holds) = match cc {
        CondCode::Eq => (VecOp::Eq(lanes), [a, b], true),
        CondCode::Ne => (VecOp::Eq(lanes), [a, b], false),
        CondCode::Sgt | CondCode::Ugt => (VecOp::Gt(lanes), [a, b], true),
        CondCode::Sle | CondCode::Ule => (VecOp::Gt(lanes), [a, b], false),
        CondCode::Slt | CondCode::Ult => (VecOp::Gt(lanes), [b, a], true),
        CondCode::Sge | CondCode::Uge => (VecOp::Gt(lanes), [b, a], false),
        CondCode::Parity
        | CondCode::NotParity
        | CondCode::Overflow
        | CondCode::NoOverflow
        | CondCode::OrdEq
        | CondCode::UnordNe => return None,
    };
    Some((Translator::vec(egraph, op, &args), holds))
}

/// [`compare_lanes`] for floats, with `cc` read as the scalar comparison sets the flags:
/// a NaN sets the ones of "below" and of "equal" both.
fn compare_float_lanes(
    egraph: &mut EGraph,
    lanes: FloatLanes,
    cc: CondCode,
    a: ClassId,
    b: ClassId,
) -> Option<(ClassId, bool)> {
    let (cmp, args, holds) = match cc {
        CondCode::Ugt => (FloatCmp::Lt, [b, a], true),
        CondCode::Ule => (FloatCmp::Lt, [b, a], false),
        CondCode::Uge => (FloatCmp::Le, [b, a], true),
        CondCode::Ult => (FloatCmp::Le, [b, a], false),
        CondCode::OrdEq => (FloatCmp::Eq, [a, b], true),
        CondCode::UnordNe => (FloatCmp::Eq, [a, b], false),
        CondCode::Parity => (FloatCmp::Unordered, [a, b], true),
        CondCode::NotParity => (FloatCmp::Unordered, [a, b], false),
        // The equal flag alone is set by a NaN too. The signed codes read flags a float
        // comparison clears.
        CondCode::Eq
        | CondCode::Ne
        | CondCode::Slt
        | CondCode::Sle
        | CondCode::Sgt
        | CondCode::Sge
        | CondCode::Overflow
        | CondCode::NoOverflow => return None,
    };
    let mask = Translator::vec(egraph, VecOp::FloatCmp(cmp, lanes), &args);
    Some((mask, holds))
}

/// The choice between two values by which of them is less, as one operation. `minps`
/// and `maxps` give their second operand where a comparison with `<` fails, which makes
/// them this choice exactly, for a NaN and for zeros of either sign.
fn min_or_max(egraph: &mut EGraph, mask: ClassId, yes: ClassId, no: ClassId) -> Option<ClassId> {
    let node = single_node(egraph, mask)?;
    let Op::Pure(PureOp::Vec(VecOp::FloatCmp(FloatCmp::Lt, lanes))) = node.op else {
        return None;
    };
    let [less, more] = [node.children[0], node.children[1]].map(|c| egraph.find_immutable(c));
    let op = match [yes, no].map(|c| egraph.find_immutable(c)) {
        [a, b] if [a, b] == [less, more] => FloatOp::Min,
        [a, b] if [a, b] == [more, less] => FloatOp::Max,
        _ => return None,
    };
    Some(Translator::vec(egraph, VecOp::Float(op, lanes), &[yes, no]))
}

/// `yes` in the lanes `mask` is ones in and `no` in the others.
///
/// Built as `no ^ ((yes ^ no) & mask)`, which the rules shorten where one side is zero.
pub(super) fn blend(egraph: &mut EGraph, mask: ClassId, yes: ClassId, no: ClassId) -> ClassId {
    let differ = Translator::vec(egraph, VecOp::Xor, &[yes, no]);
    let flip = Translator::vec(egraph, VecOp::And, &[differ, mask]);
    Translator::vec(egraph, VecOp::Xor, &[no, flip])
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
    let k = egraph.add_op(PureOp::Iconst(bytes, ty), &[]);
    egraph.add_op(PureOp::Add, &[addr, k])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `cc` holds after `ucomisd` of `a` with `b`.
    fn after_ucomis(cc: CondCode, a: f64, b: f64) -> bool {
        let unordered = a.is_nan() || b.is_nan();
        let (zero, carry) = (a == b || unordered, a < b || unordered);
        match cc {
            CondCode::Ugt => !carry && !zero,
            CondCode::Uge => !carry,
            CondCode::Ult => carry,
            CondCode::Ule => carry || zero,
            CondCode::OrdEq => zero && !unordered,
            CondCode::UnordNe => !zero || unordered,
            CondCode::Parity => unordered,
            CondCode::NotParity => !unordered,
            _ => unreachable!("{cc:?} is not one a float comparison is read with"),
        }
    }

    #[test]
    fn a_float_mask_says_what_the_scalar_flags_say() {
        let values = [f64::NAN, -1.0, -0.0, 0.0, 1.0];
        for cc in [
            CondCode::Ugt,
            CondCode::Uge,
            CondCode::Ult,
            CondCode::Ule,
            CondCode::OrdEq,
            CondCode::UnordNe,
            CondCode::Parity,
            CondCode::NotParity,
        ] {
            let mut g = EGraph::new();
            let [a, b] = [1, 2].map(|bits| Translator::vec(&mut g, VecOp::Const(bits), &[]));
            let (mask, holds) = compare_float_lanes(&mut g, FloatLanes::F64x2, cc, a, b)
                .unwrap_or_else(|| panic!("{cc:?} has no mask"));
            let node = single_node(&g, mask).expect("one comparison").clone();
            let Op::Pure(PureOp::Vec(VecOp::FloatCmp(cmp, _))) = node.op else {
                panic!("{cc:?} is {:?}", node.op);
            };
            for (x, y) in values
                .iter()
                .flat_map(|x| values.iter().map(move |y| (*x, *y)))
            {
                let [p, q] = [0, 1].map(|k| if node.children[k] == a { x } else { y });
                let ones = match cmp {
                    FloatCmp::Eq => p == q,
                    FloatCmp::Lt => p < q,
                    FloatCmp::Le => p <= q,
                    FloatCmp::Unordered => p.is_nan() || q.is_nan(),
                };
                assert_eq!(ones == holds, after_ucomis(cc, x, y), "{x} {cc:?} {y}");
            }
        }
    }
}
