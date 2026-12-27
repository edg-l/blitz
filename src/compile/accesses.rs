//! Memory accesses grouped by address, so that those another access may touch are found
//! without comparing it with each.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::rc::Rc;

use crate::compile::alias::{AddrBase, AliasInfo, split_offset};
use crate::egraph::egraph::EGraph;
use crate::ir::op::{ClassId, Op, PseudoOp};
use crate::ir::types::Type;

/// The width of the widest access, a `V256`.
const WIDEST: i64 = 32;

/// Where an access is, as far as that is known.
#[derive(Clone, Debug)]
pub(super) struct Place {
    base: AddrBase,
    /// The expression `offset` counts from. `None` where the address has no such split or
    /// the access no known width, and nothing of the same base is then disjoint from it.
    root: Option<ClassId>,
    offset: i64,
    width: i64,
}

impl Place {
    /// The stack slot the access is in and the bytes of it, where both are known.
    pub(super) fn in_slot(&self, egraph: &EGraph) -> Option<(u32, Range<i64>)> {
        let AddrBase::StackSlot(slot) = self.base else {
            return None;
        };
        let nodes = &egraph.class(egraph.find_immutable(self.root?)).nodes;
        let whole = Op::Pseudo(PseudoOp::StackAddr(slot));
        let counted = nodes.iter().any(|node| node.op == whole);
        counted.then_some((slot, self.offset..self.offset + self.width))
    }

    /// The slot the access is somewhere in.
    pub(super) fn slot(&self) -> Option<u32> {
        match self.base {
            AddrBase::StackSlot(slot) => Some(slot),
            _ => None,
        }
    }

    /// The place of `width` bytes at `offset` from the same expression.
    pub(super) fn moved_to(&self, offset: i64, width: i64) -> Self {
        Place {
            offset,
            width,
            ..self.clone()
        }
    }

    pub(super) fn bytes(&self) -> Range<i64> {
        self.offset..self.offset + self.width
    }

    pub(super) fn new(addr: ClassId, ty: &Type, alias: &AliasInfo, egraph: &EGraph) -> Self {
        let base = alias.classify(addr, egraph);
        let split = ty.byte_size().zip(split_offset(addr, egraph, 0));
        let (width, root, offset) = match split {
            Some((width, (root, offset))) => (width as i64, Some(root), offset),
            None => (0, None, 0),
        };
        Place {
            base,
            root,
            offset,
            width,
        }
    }
}

/// One access of type `ty` at the canonical address `addr`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Access<T> {
    pub addr: ClassId,
    pub ty: Type,
    pub held: T,
}

/// The accesses off one base, by the expression their offset counts from and the offset.
type Roots<T> = BTreeMap<Option<ClassId>, BTreeMap<i64, Vec<Access<T>>>>;

/// The accesses off the bases that share a shard.
type Shard<T> = BTreeMap<AddrBase, Roots<T>>;

const SHARDS: usize = 32;

/// The shard of the accesses whose base is not known, which every other access looks in.
const UNKNOWN: usize = 0;

fn shard_of(base: &AddrBase) -> usize {
    let key = match base {
        AddrBase::Unknown => return UNKNOWN,
        AddrBase::StackSlot(slot) => *slot as usize,
        AddrBase::Global(name) => {
            let mut hasher = DefaultHasher::new();
            name.hash(&mut hasher);
            hasher.finish() as usize
        }
    };
    1 + key % (SHARDS - 1)
}

/// Accesses with something held for each.
///
/// A block starts with the table of the one before it, and most change little of it. A
/// clone shares each shard until one side changes it.
#[derive(Clone, Debug)]
pub(super) struct Accesses<T> {
    shards: Vec<Rc<Shard<T>>>,
}

impl<T: Clone + PartialEq> Accesses<T> {
    pub(super) fn new() -> Self {
        Accesses {
            shards: vec![Rc::default(); SHARDS],
        }
    }

    /// Drops every access but those of the slots in `private`.
    pub(super) fn clear_but(&mut self, private: &BTreeSet<u32>) {
        for shard in self.shards.iter_mut().filter(|shard| !shard.is_empty()) {
            if shard.keys().any(|base| is_private(base, private)) {
                Rc::make_mut(shard).retain(|base, _| is_private(base, private));
            } else {
                *shard = Rc::default();
            }
        }
    }

    pub(super) fn clear(&mut self) {
        *self = Self::new();
    }

    /// The accesses that share a byte with `place`, counted from the same expression, and the
    /// offset of each.
    pub(super) fn overlapping(&self, place: &Place) -> impl Iterator<Item = (i64, &Access<T>)> {
        let offsets = place.root.and_then(|root| {
            let roots = self.shards[shard_of(&place.base)].get(&place.base)?;
            roots.get(&Some(root))
        });
        let end = place.offset.saturating_add(place.width);
        let (first, reach) = (place.offset, place.offset.saturating_sub(WIDEST)..end);
        let near = offsets
            .into_iter()
            .flat_map(move |o| o.range(reach.clone()));
        near.flat_map(|(&offset, accesses)| accesses.iter().map(move |access| (offset, access)))
            .filter(move |(offset, access)| {
                (access.ty.byte_size()).is_some_and(|width| offset + width as i64 > first)
            })
    }

    /// The accesses at the offset of `place`. Every one at the same address and as wide is
    /// among them.
    pub(super) fn at(&self, place: &Place) -> &[Access<T>] {
        self.shards[shard_of(&place.base)]
            .get(&place.base)
            .and_then(|roots| roots.get(&place.root)?.get(&place.offset))
            .map_or(&[], |accesses| &accesses[..])
    }

    /// The same, to change.
    pub(super) fn at_mut(&mut self, place: &Place) -> &mut Vec<Access<T>> {
        let shard = Rc::make_mut(&mut self.shards[shard_of(&place.base)]);
        let roots = shard.entry(place.base.clone()).or_default();
        let offsets = roots.entry(place.root).or_default();
        offsets.entry(place.offset).or_default()
    }

    /// Takes out the accesses all of whose bytes the one of type `ty` at `addr`, which is `place`,
    /// has as well, and returns what is held for them.
    pub(super) fn take_covered(&mut self, addr: ClassId, ty: &Type, place: &Place) -> Vec<T> {
        let mut taken = Vec::new();
        let shard = &mut self.shards[shard_of(&place.base)];
        let near = |roots: &Roots<T>| {
            let offsets = roots.get(&place.root)?;
            offsets.range(place.offset..).next()?;
            Some(())
        };
        if shard.get(&place.base).and_then(near).is_none() {
            return taken;
        }
        let roots = Rc::make_mut(shard).get_mut(&place.base);
        let offsets = roots.and_then(|roots| roots.get_mut(&place.root));
        let end = place.bytes().end.max(place.offset + 1);
        for (&offset, accesses) in offsets
            .into_iter()
            .flat_map(|o| o.range_mut(place.offset..end))
        {
            accesses.retain(|access| {
                let covered = if place.root.is_some() {
                    let width = access
                        .ty
                        .byte_size()
                        .expect("an access with a root has a width");
                    offset + width as i64 <= end
                } else {
                    access.addr == addr && later_covers_earlier(&access.ty, ty)
                };
                if covered {
                    taken.push(access.held.clone());
                }
                !covered
            });
        }
        taken
    }

    /// Drops each access that may share a byte with the one at `place`: what
    /// [`AliasInfo::store_clobbers_load`] says of the two. One whose base is not known is at none
    /// of the slots in `private`.
    pub(super) fn drop_overlapping(&mut self, place: &Place, private: &BTreeSet<u32>) {
        let drop_in = |roots: &mut Roots<T>| {
            roots.retain(|root, offsets| {
                let comparable = root.is_some() && *root == place.root;
                if comparable {
                    drop_in_range(offsets, place);
                }
                comparable && !offsets.is_empty()
            });
            !roots.is_empty()
        };
        if place.base == AddrBase::Unknown {
            for shard in self.shards.iter_mut().filter(|shard| !shard.is_empty()) {
                Rc::make_mut(shard)
                    .retain(|base, roots| is_private(base, private) || drop_in(roots));
            }
            return;
        }
        for base in [&place.base, &AddrBase::Unknown] {
            let shard = &mut self.shards[shard_of(base)];
            if shard.contains_key(base) {
                Rc::make_mut(shard).retain(|b, roots| b != base || drop_in(roots));
            }
        }
    }

    /// Keeps the accesses that `other` has too, with the same thing held.
    pub(super) fn keep_shared(&mut self, other: &Self) {
        for (shard, other) in self.shards.iter_mut().zip(&other.shards) {
            if !Rc::ptr_eq(shard, other) && !shard.is_empty() {
                keep_shared_in(Rc::make_mut(shard), other);
            }
        }
    }
}

/// True if a later store of type `later` fully overwrites an earlier store of
/// type `earlier` at the same address. Requires the later width to be at least
/// the earlier width.
fn later_covers_earlier(earlier: &Type, later: &Type) -> bool {
    match (earlier.byte_size(), later.byte_size()) {
        (Some(e), Some(l)) => l >= e,
        _ => false,
    }
}

fn is_private(base: &AddrBase, private: &BTreeSet<u32>) -> bool {
    matches!(base, AddrBase::StackSlot(slot) if private.contains(slot))
}

fn keep_shared_in<T: PartialEq>(shard: &mut Shard<T>, other: &Shard<T>) {
    shard.retain(|base, roots| {
        let Some(other) = other.get(base) else {
            return false;
        };
        roots.retain(|root, offsets| {
            let Some(other) = other.get(root) else {
                return false;
            };
            offsets.retain(|offset, accesses| {
                let other = other.get(offset);
                accesses.retain(|access| other.is_some_and(|o| o.contains(access)));
                !accesses.is_empty()
            });
            !offsets.is_empty()
        });
        !roots.is_empty()
    });
}

/// Drops the accesses that share a byte with the one at `place`, all counted from its root.
fn drop_in_range<T>(offsets: &mut BTreeMap<i64, Vec<Access<T>>>, place: &Place) {
    let end = place.offset.saturating_add(place.width);
    let reach = place.offset.saturating_sub(WIDEST)..end;
    let near: Vec<i64> = offsets.range(reach).map(|(&offset, _)| offset).collect();
    for offset in near {
        let accesses = offsets.get_mut(&offset).expect("the offset was just read");
        accesses.retain(|access| {
            let width = access.ty.byte_size();
            width.is_some_and(|width| offset + width as i64 <= place.offset)
        });
        if accesses.is_empty() {
            offsets.remove(&offset);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::op::{PureOp, SymbolModel};

    /// Every pair of accesses off a few bases, judged by the table and by
    /// `store_clobbers_load`.
    #[test]
    fn drops_what_store_clobbers_load_says() {
        let mut eg = EGraph::new();
        let index = eg.add_op(PureOp::Param(0, Type::I64), &[]);
        let slot = eg.add_op(PseudoOp::StackAddr(0), &[]);
        let mut roots = vec![index, slot, eg.add_op(PseudoOp::StackAddr(1), &[])];
        roots.push(eg.add_op(
            PseudoOp::GlobalAddr("g".to_string(), SymbolModel::Direct),
            &[],
        ));
        roots.push(eg.add_op(PureOp::Add, &[slot, index]));
        let mut addrs = roots.clone();
        for root in roots {
            for offset in [-16, -1, 1, 4, 8, 15, 16] {
                let offset = eg.add_op(PureOp::Iconst(offset, Type::I64), &[]);
                addrs.push(eg.add_op(PureOp::Add, &[root, offset]));
            }
        }
        let alias = AliasInfo::new();
        let types = [Type::I8, Type::I32, Type::I64, Type::V128, Type::V256];
        let all = || {
            addrs
                .iter()
                .flat_map(|&a| types.iter().map(move |t| (a, t)))
        };
        let mut both = [0, 0];
        for (a, a_ty) in all() {
            for (b, b_ty) in all() {
                let place = Place::new(a, a_ty, &alias, &eg);
                let mut table = Accesses::new();
                table.at_mut(&place).push(Access {
                    addr: a,
                    ty: a_ty.clone(),
                    held: (),
                });
                table.drop_overlapping(&Place::new(b, b_ty, &alias, &eg), &BTreeSet::new());
                let dropped = table.at(&place).is_empty();
                let clobbers = alias.store_clobbers_load(b, b_ty.clone(), a, a_ty.clone(), &eg);
                assert_eq!(dropped, clobbers, "{a:?} {a_ty:?} against {b:?} {b_ty:?}");
                both[usize::from(dropped)] += 1;
            }
        }
        assert!(both.iter().all(|&n| n > 100), "{both:?}");
    }

    /// The last byte there is has no byte behind it, and where such an access ends has no number.
    #[test]
    fn an_access_at_the_end_of_all_addresses_has_no_known_place() {
        let mut eg = EGraph::new();
        let base = eg.add_op(PureOp::Param(0, Type::I64), &[]);
        for end in [i64::MAX, i64::MIN] {
            let end = eg.add_op(PureOp::Iconst(end, Type::I64), &[]);
            let addr = eg.add_op(PureOp::Add, &[base, end]);
            let place = Place::new(addr, &Type::I8, &AliasInfo::new(), &eg);
            assert_eq!(place.root, None);
        }
    }
}
