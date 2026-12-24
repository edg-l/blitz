//! Records: accesses of one base and stride whose offsets fit in the stride,
//! read and written as whole vectors and split into one vector per field.

use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::EGraph;
use crate::ir::effectful::{EffOperand, EffectfulOp};
use crate::ir::op::ClassId;
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::ir::vector::{Lanes, VecOp};

use crate::compile::dependence::Access;
use crate::compile::indvar::InductionVar;

use super::halves::takes_a_pair;
use super::translate::{Placed, Translator, lane_of, offset};

/// Accesses of one base at one stride whose offsets fit inside one stride: a
/// record of `fields` lane-sized elements, of which the members are some. A
/// unit-stride access is a group of one field.
///
/// One vector iteration covers a record per lane in `fields` whole vectors
/// from the lowest member's address. [`deinterleave`] turns those into one
/// vector per field and [`interleave`] turns fields back into memory order.
pub(super) struct Group {
    pub(super) is_store: bool,
    pub(super) fields: usize,
    /// Whether its one load is made a lane at a time, for a stride no interleave
    /// covers.
    pub(super) gathered: bool,
    /// Whether its elements are twice as wide as the loop's lanes, which makes them a pair of
    /// vectors. Such a group has one field.
    pub(super) pair: bool,
    /// The lowest member's address, where the group's vectors start.
    pub(super) start: ClassId,
    pub(super) members: Vec<Member>,
}

pub(super) struct Member {
    /// Where it is among the body's effects.
    pub(super) position: usize,
    pub(super) field: usize,
    pub(super) addr: ClassId,
    /// A load's result, or the value a store writes.
    pub(super) value: ClassId,
    pub(super) line: Line,
}

impl Group {
    /// The line of its first member, which stands for accesses made as one.
    pub(super) fn line(&self) -> Line {
        self.members[0].line
    }

    /// Whether every field has exactly one member, so the group's vectors are
    /// read or written whole.
    pub(super) fn is_whole(&self) -> bool {
        let fields: BTreeSet<usize> = self.members.iter().map(|m| m.field).collect();
        self.members.len() == self.fields && fields.len() == self.fields
    }

    /// Where its vector accesses go among the body's effects: a load group's
    /// at its first member, ahead of every use, a store group's at its last,
    /// once every field's value exists.
    pub(super) fn position(&self) -> usize {
        let positions = self.members.iter().map(|m| m.position);
        if self.is_store {
            positions.max()
        } else {
            positions.min()
        }
        .expect("a group has a member")
    }

    /// Whether its vectors read past its last member's element in the last
    /// record: the fields above the highest member, read in the record after.
    pub(super) fn over_reads(&self) -> bool {
        let top = self.members.iter().map(|m| m.field).max();
        !self.is_store && !self.gathered && top.is_some_and(|f| f + 1 < self.fields)
    }
}

/// The body's lane-typed loads and stores as [`Group`]s, or why they cannot be
/// read and written a vector at a time. Positions `scalar` accepts are left
/// out: loads every lane makes from one address, which stay scalar. `may_gather` lets a
/// load at any other stride be read a lane at a time.
pub(super) fn groups_of(
    effects: &[EffectfulOp],
    accesses: &[Access],
    iv: &InductionVar,
    lanes: Lanes,
    scalar: &dyn Fn(usize) -> bool,
    may_gather: bool,
) -> Result<Vec<Group>, String> {
    let lane = i64::from(lanes.lane_bits() / 8);
    // The interleaves the lane permutations reach: halving by even and odd
    // lanes, as many times as a vector has lanes to halve.
    let max_fields = match lanes {
        Lanes::I32x4 => 4,
        Lanes::I64x2 => 2,
        Lanes::I8x16 | Lanes::I16x8 => 1,
    };
    let mut groups = Vec::new();
    type Key = (bool, BTreeMap<ClassId, i64>, i64);
    let mut streams: BTreeMap<Key, Vec<(i64, Member)>> = BTreeMap::new();
    for (position, op) in effects.iter().enumerate() {
        let (is_store, value, ty) = match op {
            EffectfulOp::Load { result, ty, .. } => (false, result.class(), ty),
            EffectfulOp::Store { val, ty, .. } => (true, val.class(), ty),
            _ => unreachable!("`body_of` admits only loads and stores"),
        };
        let pair = takes_a_pair(ty, lanes);
        if !(pair || Lanes::holding(ty) == Some(lanes)) || scalar(position) {
            continue;
        }
        let elem = if pair { 2 * lane } else { lane };
        let kind = if is_store { "store" } else { "load" };
        let access = &accesses[position];
        let form = access
            .form
            .as_ref()
            .ok_or_else(|| format!("a {kind} address not linear in the counter"))?;
        let step = access
            .per_iteration(iv)
            .ok_or_else(|| format!("a {kind} address not linear in the counter"))?;
        if step == 0 || step % elem != 0 {
            return Err(format!(
                "a {kind} stepping {step} bytes, not a whole number of elements"
            ));
        }
        // Lanes hold ascending counter values whichever way the loop counts, so
        // memory order is lane order only where the address rises with the
        // counter. `a[n - i]` would need its lanes reversed.
        if (step > 0) != (iv.step > 0) {
            return Err(format!(
                "a {kind} stepping {step} bytes against its counter"
            ));
        }
        let fields = (step.unsigned_abs() / elem.unsigned_abs()) as usize;
        let member = Member {
            position,
            field: 0,
            addr: access.addr,
            value,
            line: op.line(),
        };
        if fields == 1 {
            groups.push(Group {
                is_store,
                fields,
                gathered: false,
                pair,
                start: access.addr,
                members: vec![member],
            });
            continue;
        }
        if pair {
            return Err(format!(
                "a {kind} stepping {step} bytes, of elements twice as wide as {lanes:?} lanes"
            ));
        }
        let interleaves = fields <= max_fields && fields.is_power_of_two();
        if may_gather
            && !is_store
            && step > 0
            && !interleaves
            && matches!(lanes, Lanes::I32x4 | Lanes::I64x2)
        {
            groups.push(Group {
                is_store,
                fields,
                gathered: true,
                pair,
                start: access.addr,
                members: vec![member],
            });
            continue;
        }
        if step < 0 || !interleaves {
            return Err(format!(
                "a {kind} stepping {step} bytes, which no interleave of {lanes:?} lanes covers"
            ));
        }
        let mut invariant = form.terms.clone();
        invariant.remove(&iv.class);
        streams
            .entry((is_store, invariant, step))
            .or_default()
            .push((form.constant, member));
    }
    for ((is_store, _, step), mut members) in streams {
        let low = members
            .iter()
            .map(|&(k, _)| k)
            .min()
            .expect("a stream has a member");
        let start = members
            .iter()
            .find(|&&(k, _)| k == low)
            .map(|(_, m)| m.addr)
            .expect("the lowest member");
        for (k, member) in &mut members {
            let offset = k
                .checked_sub(low)
                .filter(|offset| *offset < step && offset % lane == 0)
                .ok_or("accesses of one stream that are not fields of one record")?;
            member.field = (offset / lane) as usize;
        }
        groups.push(Group {
            is_store,
            fields: (step / lane) as usize,
            gathered: false,
            pair: false,
            start,
            members: members.into_iter().map(|(_, m)| m).collect(),
        });
    }
    Ok(groups)
}

/// Why a group's vector accesses cannot take its one position, or `None`.
///
/// A load group reads every field at its first member, so no store may run
/// between its members: the vector order would then read a field before a
/// store the scalar order read it after. A whole store group writes every
/// field at its last member, so nothing may run between its members.
pub(super) fn group_moves(group: &Group, effects: &[EffectfulOp]) -> Option<&'static str> {
    if group.fields == 1 || group.gathered || (group.is_store && !group.is_whole()) {
        return None;
    }
    let positions: BTreeSet<usize> = group.members.iter().map(|m| m.position).collect();
    let (first, last) = (*positions.first()?, *positions.last()?);
    let between = (first + 1..last).filter(|p| !positions.contains(p));
    if group.is_store {
        between
            .into_iter()
            .next()
            .map(|_| "an access between two stores of one interleaved record")
    } else {
        between
            .into_iter()
            .find(|&p| matches!(effects[p], EffectfulOp::Store { .. }))
            .map(|_| "a store between two loads of one interleaved record")
    }
}

/// `fields` vectors holding a record per lane, in memory order, as one vector
/// per field: split into even and odd lanes pairwise, which halves the
/// interleave, until each vector holds one field. Field `2m` is the `m`th of
/// the evens' fields, `2m + 1` of the odds'.
pub(super) fn deinterleave(
    egraph: &mut EGraph,
    lanes: Lanes,
    vectors: Vec<ClassId>,
) -> Vec<ClassId> {
    if vectors.len() == 1 {
        return vectors;
    }
    let pick = |egraph: &mut EGraph, op: VecOp| -> Vec<ClassId> {
        vectors
            .chunks(2)
            .map(|pair| Translator::vec(egraph, op.clone(), pair))
            .collect()
    };
    let evens = pick(egraph, VecOp::Evens(lanes));
    let odds = pick(egraph, VecOp::Odds(lanes));
    let evens = deinterleave(egraph, lanes, evens);
    let odds = deinterleave(egraph, lanes, odds);
    evens
        .into_iter()
        .zip(odds)
        .flat_map(|(e, o)| [e, o])
        .collect()
}

/// One vector from its lanes, each alone in lane 0 of a vector of its own.
pub(super) fn join_lanes(egraph: &mut EGraph, lanes: Lanes, single: &[ClassId]) -> ClassId {
    let low = |egraph: &mut EGraph, l, pair: &[ClassId]| {
        Translator::vec(egraph, VecOp::InterleaveLow(l), pair)
    };
    match (lanes, single) {
        (Lanes::I32x4, [a, b, c, d]) => {
            let ab = low(egraph, lanes, &[*a, *b]);
            let cd = low(egraph, lanes, &[*c, *d]);
            low(egraph, Lanes::I64x2, &[ab, cd])
        }
        (Lanes::I64x2, pair @ [_, _]) => low(egraph, lanes, pair),
        _ => unreachable!("groups_of gathers only 32- and 64-bit lanes"),
    }
}

/// The inverse of [`deinterleave`]: one vector per field, as the vectors that
/// hold a record per lane in memory order.
pub(super) fn interleave(egraph: &mut EGraph, lanes: Lanes, fields: Vec<ClassId>) -> Vec<ClassId> {
    if fields.len() == 1 {
        return fields;
    }
    let (evens, odds): (Vec<_>, Vec<_>) = fields.chunks(2).map(|p| (p[0], p[1])).unzip();
    let evens = interleave(egraph, lanes, evens);
    let odds = interleave(egraph, lanes, odds);
    evens
        .into_iter()
        .zip(odds)
        .flat_map(|(e, o)| {
            [
                Translator::vec(egraph, VecOp::InterleaveLow(lanes), &[e, o]),
                Translator::vec(egraph, VecOp::InterleaveHigh(lanes), &[e, o]),
            ]
        })
        .collect()
}

/// Each store group's vector stores, keyed by position like the loads: its
/// values over lanes, then its addresses in the vector loop's terms. Every
/// vector access takes its group's place in the body, the order
/// `dependence::overlap_checks` proved a window may run in.
pub(super) fn store_effects(
    tr: &mut Translator,
    egraph: &mut EGraph,
    groups: &[Group],
) -> Result<Vec<Placed>, String> {
    let lanes = tr.lanes;
    let mut out = Vec::new();
    for g in groups.iter().filter(|g| g.is_store) {
        let store = |addr, val, ty, line| EffectfulOp::Store {
            addr: EffOperand::Class(addr),
            val: EffOperand::Class(val),
            ty,
            line,
        };
        let whole = |tr: &mut Translator, egraph: &mut EGraph, vectors: &[ClassId]| {
            let start = tr
                .scalar(egraph, g.start)
                .ok_or("an address not in the header's terms")?;
            let stores = vectors.iter().enumerate().map(|(j, &v)| {
                let addr = offset(egraph, start, 16 * j as i64);
                ((g.position(), j), store(addr, v, Type::V128, g.line()))
            });
            Ok::<_, String>(stores.collect::<Vec<Placed>>())
        };
        if g.pair {
            let pair = tr
                .float_pair(egraph, g.members[0].value)
                .ok_or("a stored value that is not lane-wise")?;
            out.extend(whole(tr, egraph, &pair)?);
            continue;
        }
        let mut values = Vec::new();
        for m in &g.members {
            let val = tr
                .of(egraph, m.value)
                .ok_or("a stored value that is not lane-wise")?;
            let addr = tr
                .scalar(egraph, m.addr)
                .ok_or("an address not in the header's terms")?;
            values.push((m, val, addr));
        }
        if g.fields == 1 || g.is_whole() {
            // Whole vectors: the fields interleaved back into memory order.
            let mut fields = vec![values[0].1; g.fields];
            for &(m, val, _) in &values {
                fields[m.field] = val;
            }
            let vectors = interleave(egraph, lanes, fields);
            out.extend(whole(tr, egraph, &vectors)?);
        } else {
            // Some fields alone: each lane to its own record, in place.
            let record = (g.fields as i64) * i64::from(lanes.lane_bits() / 8);
            for &(m, val, addr) in &values {
                for k in 0..lanes.count() as usize {
                    let lane = lane_of(egraph, lanes, val, k);
                    let addr = offset(egraph, addr, record * k as i64);
                    out.push((
                        (m.position, k),
                        store(addr, lane, lanes.lane_type(), m.line),
                    ));
                }
            }
        }
    }
    Ok(out)
}
