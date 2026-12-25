//! [`FunctionBuilder::switch`]: goes to one of many blocks by the value of an integer.

use std::collections::BTreeMap;

use crate::egraph::algebraic::mask_to_type;
use crate::ir::builder::{FunctionBuilder, Value};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, EffOperand, EffectfulOp};
use crate::ir::types::Type;

/// The fewest cases that are looked up in a table.
const MIN_TABLE_CASES: usize = 8;

/// The most entries a table has for each of its cases.
const MAX_ENTRIES_PER_CASE: i128 = 8;

/// Up to this many cases, or tables, are tried one after another. More are searched by halves.
const TRIED_IN_A_ROW: usize = 3;

/// What a value in some range is looked up in.
#[derive(Clone, Copy)]
enum Lookup<'a> {
    One(i64, BlockId),
    Table(&'a [(i64, BlockId)]),
}

impl Lookup<'_> {
    /// The lowest value it has a case for.
    fn first(self) -> i64 {
        match self {
            Lookup::One(case, _) => case,
            Lookup::Table(cases) => cases[0].0,
        }
    }
}

/// How many values there are from the first case to the last.
fn span(cases: &[(i64, BlockId)]) -> i128 {
    let (first, last) = (cases[0].0, cases[cases.len() - 1].0);
    i128::from(last) - i128::from(first) + 1
}

/// Splits sorted cases into tables, each as long as it can be, and the cases in no table.
fn lookups(mut cases: &[(i64, BlockId)]) -> Vec<Lookup<'_>> {
    let mut found = Vec::new();
    while let Some(&(case, block)) = cases.first() {
        let is_table =
            |&len: &usize| span(&cases[..len]) <= MAX_ENTRIES_PER_CASE.saturating_mul(len as i128);
        let len = (MIN_TABLE_CASES..=cases.len()).rev().find(is_table);
        if let Some(len) = len {
            found.push(Lookup::Table(&cases[..len]));
        } else {
            found.push(Lookup::One(case, block));
        }
        cases = &cases[len.unwrap_or(1)..];
    }
    found
}

impl FunctionBuilder {
    /// Ends the block with a jump to the block of the case that `value` equals, or to
    /// `default`.
    ///
    /// A case is compared as an integer of `value`'s type, whatever is above its width. The
    /// blocks take no arguments. Cases that lie close together are looked up in a table, and
    /// the others are found by comparing.
    ///
    /// Panics if two cases are the same value.
    pub fn switch(&mut self, value: Value, cases: &[(i64, BlockId)], default: BlockId) {
        let ty = self.type_of(value);
        let sorted: BTreeMap<i64, BlockId> = cases
            .iter()
            .map(|&(case, block)| (mask_to_type(case, &ty), block))
            .collect();
        assert_eq!(sorted.len(), cases.len(), "a switch has a case twice");
        let sorted: Vec<(i64, BlockId)> = sorted.into_iter().collect();
        self.search(value, &ty, &lookups(&sorted), default);
    }

    fn search(&mut self, value: Value, ty: &Type, lookups: &[Lookup], default: BlockId) {
        if lookups.len() > TRIED_IN_A_ROW {
            let (below, rest) = lookups.split_at(lookups.len() / 2);
            let pivot = self.iconst(rest[0].first(), ty.clone());
            let is_below = self.icmp(CondCode::Slt, value, pivot);
            let (low, high) = self.fork(is_below);
            for (block, half) in [(low, below), (high, rest)] {
                self.set_block(block);
                self.search(value, ty, half, default);
            }
            return;
        }
        for &lookup in lookups {
            match lookup {
                Lookup::One(case, block) => {
                    let case = self.iconst(case, ty.clone());
                    let is_case = self.icmp(CondCode::Eq, value, case);
                    let next = self.create_block();
                    self.branch(is_case, block, next, &[], &[]);
                    self.seal_block(next);
                    self.set_block(next);
                }
                Lookup::Table(cases) => self.look_up(value, ty, cases, default),
            }
        }
        self.jump(default, &[]);
    }

    /// Jumps through a table when `value` is in its range, and leaves a new block current for
    /// when it is not.
    fn look_up(&mut self, value: Value, ty: &Type, cases: &[(i64, BlockId)], default: BlockId) {
        let first = cases[0].0;
        let entries = span(cases) as usize;
        let index = if first == 0 {
            value
        } else {
            let first = self.iconst(first, ty.clone());
            self.sub(value, first)
        };
        // Below `first` the difference wraps around, to more than any index.
        let last = self.iconst(mask_to_type(entries as i64 - 1, ty), ty.clone());
        let in_range = self.icmp(CondCode::Ule, index, last);
        let (inside, outside) = self.fork(in_range);

        self.set_block(inside);
        let index = if *ty == Type::I64 {
            index
        } else {
            self.zext(index, Type::I64)
        };
        let mut targets = vec![default; entries];
        for &(case, block) in cases {
            targets[case.wrapping_sub(first) as usize] = block;
        }
        self.jump_table(index, &targets);
        self.set_block(outside);
    }

    /// Ends the block with a jump to `targets[index]`. `index` is an `I64` that has to be less
    /// than their number: nothing checks it, and any other goes anywhere. The blocks take no
    /// arguments, and one can be there more than once.
    pub fn jump_table(&mut self, index: Value, targets: &[BlockId]) {
        // Nothing but the switch enters its targets, which lets the blocks they lead to have
        // parameters.
        let mut landings: BTreeMap<BlockId, BlockId> = BTreeMap::new();
        let mut targets = targets.to_vec();
        for target in &mut targets {
            *target = *landings
                .entry(*target)
                .or_insert_with(|| self.create_block());
        }
        self.terminate(EffectfulOp::Switch {
            index: EffOperand::Class(index.class_id()),
            targets,
            line: self.current_line(),
        });
        for (target, landing) in landings {
            self.enter_only_from_here(landing);
            self.set_block(landing);
            self.jump(target, &[]);
        }
    }

    /// Branches on `condition` to two new blocks that nothing else enters.
    fn fork(&mut self, condition: Value) -> (BlockId, BlockId) {
        let (yes, no) = (self.create_block(), self.create_block());
        self.branch(condition, yes, no, &[], &[]);
        self.seal_block(yes);
        self.seal_block(no);
        (yes, no)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How many cases each lookup takes, one for a case that is in no table.
    fn sizes(cases: impl IntoIterator<Item = i64>) -> Vec<usize> {
        let cases: Vec<(i64, BlockId)> = cases.into_iter().map(|case| (case, 0)).collect();
        let size = |lookup: Lookup| match lookup {
            Lookup::One(..) => 1,
            Lookup::Table(cases) => cases.len(),
        };
        lookups(&cases).into_iter().map(size).collect()
    }

    #[test]
    fn a_table_needs_enough_cases() {
        assert_eq!(sizes(0..8), [8]);
        assert_eq!(sizes(0..7), [1; 7]);
    }

    #[test]
    fn a_table_is_not_mostly_holes() {
        assert_eq!(sizes((0..7).chain([63])), [8]);
        assert_eq!(sizes((0..7).chain([64])), [1; 8]);
    }

    #[test]
    fn cases_far_from_a_table_stay_out_of_it() {
        assert_eq!(
            sizes([-5000].into_iter().chain(0..10).chain([5000])),
            [1, 10, 1]
        );
    }

    #[test]
    fn the_whole_range_of_a_type_does_not_overflow() {
        let ends = (0..4).flat_map(|i| [i64::MIN + i, i64::MAX - i]);
        let sorted: std::collections::BTreeSet<i64> = ends.collect();
        assert_eq!(sizes(sorted), [1; 8]);
    }
}
