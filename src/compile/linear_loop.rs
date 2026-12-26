//! A counted loop that only shifts and xors is replaced by what it leaves behind.
//!
//! ```text
//! P: jump H(0, v0, c0)                          P: x = c0 ^ v0
//! H(i, v, c): branch i < 8 -> B, X                 jump H(8, 0, c0 >> 8 ^ T0[x & 15] ^ T1[x >> 4 & 15])
//! B: b = (c ^ v) & 1                        =>  H(i, v, c): jump X
//!    jump H(i + 1, v >> 1, c >> 1 ^ -b & P)
//! ```
//!
//! The header stays, and what enters it is what the last round would have left. Every later
//! use of its parameters is then right as it stands.
//!
//! # Why it is the same value
//!
//! [`xor_tables`](super::xor_tables) shows that a chain is linear in the bits of one value. A
//! round of this loop is linear in the bits of everything the loop carries. Laid side by side in
//! one word, those are one value ([`Packed`]), and the round is a map from that word to the
//! next. Applied as often as the loop runs, it gives the last word from the first.
//!
//! # What it asks
//!
//! - The body only computes, and the header's test is the only way out.
//! - One parameter counts from a constant, and decides the test alone. The loop runs at most
//!   [`MAX_TRIPS`] rounds.
//! - The other parameters are integers of [`WORD`] bits together, and a round of each is linear.
//! - What the loop leaves in each comes from one of them, or from two that act alike bit for bit
//!   and so are one value once they are xored. Two tables are enough for it.
//! - The rounds are at least half as long again as the lookup, as for a chain.
//!
//! After the unroller, which takes the loops that lie alone in another. The vectorizer can do
//! those in lanes.

use std::collections::BTreeMap;

use crate::egraph::EGraph;
use crate::egraph::algebraic::mask_to_type;
use crate::egraph::known_bits::type_mask;
use crate::ir::effectful::{EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::{ClassId, PureOp};
use crate::ir::types::Type;

use super::cfg::block_id_to_idx;
use super::closed_form::only_computes;
use super::dce::eliminate_unreachable_blocks;
use super::indvar::{entry_values, header_arg, header_edges};
use super::licm::{LoopInfo, detect_loops};
use super::specialize::{decided, value_of};
use super::xor_tables::{Analysis, Linear, Plan, resized, shifted};

/// The most rounds: the bits of the widest value.
const MAX_TRIPS: u32 = 64;

/// The bits all the parameters but the counter have together.
const WORD: u32 = 64;

/// Replaces every loop that qualifies. Returns whether any did.
pub(super) fn run_linear_loop(func: &mut Function, egraph: &mut EGraph) -> bool {
    let loops = detect_loops(func);
    let plans: Vec<(&LoopInfo, LoopPlan)> = loops
        .iter()
        .filter(|l| only_computes(func, l))
        .filter_map(|l| plan(func, egraph, l).map(|plan| (l, plan)))
        .collect();
    // Blocks are only appended until the last loop is done, so the indices hold.
    let mut replaced = false;
    for (loop_info, plan) in &plans {
        replaced |= replace(func, egraph, loop_info, plan).is_some();
    }
    if replaced {
        eliminate_unreachable_blocks(func);
    }
    replaced
}

/// A header parameter and where its bits lie in the word.
struct Packed {
    param: ClassId,
    ty: Type,
    at: u32,
}

impl Packed {
    fn mask(&self) -> u64 {
        type_mask(&self.ty)
    }
}

/// What to pass the header for each of its parameters.
struct LoopPlan {
    values: Vec<Last>,
    /// Where the header goes once the loop is over.
    outside: EffectfulOp,
}

/// What the loop leaves in one parameter.
enum Last {
    Constant(i64, Type),
    From(Source, Plan),
}

/// The value a [`Plan`] starts from: one parameter's on entry, or two xored.
struct Source {
    param: ClassId,
    ty: Type,
    other: Option<Other>,
}

/// The second parameter of a [`Source`], as `(param & keep) << by`.
struct Other {
    param: ClassId,
    ty: Type,
    keep: u64,
    by: i32,
}

fn plan(func: &Function, egraph: &EGraph, loop_info: &LoopInfo) -> Option<LoopPlan> {
    let header = &func.blocks[loop_info.header_idx];
    let (&[latch], &[entry]) = (&loop_info.latches[..], &loop_info.entries[..]) else {
        return None;
    };
    let params: Vec<(ClassId, Type)> = header
        .param_types
        .iter()
        .enumerate()
        .map(|(i, ty)| Some((egraph.block_param_class(header.id, i as u32)?, ty.clone())))
        .collect::<Option<_>>()?;
    let next = |i: usize| header_arg(func, latch, header.id, i);

    let (counter, end, trips, outside) = (0..params.len()).find_map(|i| {
        let (first, _) = egraph.get_constant(header_arg(func, entry, header.id, i)?)?;
        let (end, trips, outside) = count(func, egraph, loop_info, params[i].0, first, next(i)?)?;
        Some((i, end, trips, outside))
    })?;

    let mut packed: Vec<Packed> = Vec::new();
    let mut width = 0;
    for (_, (param, ty)) in params.iter().enumerate().filter(|(i, _)| *i != counter) {
        if !ty.is_integer() || width + ty.bit_width() > WORD {
            return None;
        }
        packed.push(Packed {
            param: *param,
            ty: ty.clone(),
            at: width,
        });
        width += ty.bit_width();
    }
    let args = (0..params.len()).filter(|&i| i != counter).map(next);
    let round = round(egraph, &packed, &args.collect::<Option<Vec<_>>>()?)?;
    let last = repeated(&round, trips);

    let mut lasts = packed.iter().map(|p| last_value(&last, &packed, p));
    let values = (0..params.len())
        .map(|i| {
            if i == counter {
                Some(Last::Constant(end, params[i].1.clone()))
            } else {
                lasts.next()?
            }
        })
        .collect::<Option<Vec<Last>>>()?;
    let worth = values.iter().all(|last| match last {
        Last::Constant(..) => true,
        Last::From(source, plan) => {
            let mix = 2 * u32::from(source.other.is_some());
            2 * round.depth * trips >= 3 * (plan.depth() + mix)
        }
    });
    worth.then_some(LoopPlan { values, outside })
}

/// How often the loop runs when `counter` starts at `first` and decides alone: the value it
/// ends at, the rounds, and the jump out.
fn count(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    counter: ClassId,
    first: i64,
    next: ClassId,
) -> Option<(i64, u32, EffectfulOp)> {
    let index = block_id_to_idx(func);
    let test = func.blocks[loop_info.header_idx].ops.last()?;
    let mut env = BTreeMap::from([(counter, first)]);
    for trips in 0..=MAX_TRIPS {
        let way = decided(egraph, test, &env);
        let EffectfulOp::Jump { target, .. } = &way else {
            return None;
        };
        if !loop_info.body.contains(&index[target]) {
            return (trips > 0).then_some((env[&counter], trips, way));
        }
        let value = value_of(egraph, next, &env)?;
        env.insert(counter, value);
    }
    None
}

/// The word after a round over the word before it, from what each parameter becomes.
fn round(egraph: &EGraph, packed: &[Packed], next: &[ClassId]) -> Option<Linear> {
    let word = packed.first()?.param;
    let mut analysis = Analysis::new(egraph);
    for p in packed {
        let bits = Linear::bits_at(word, p.at, p.ty.bit_width());
        analysis.assume(p.param, bits);
    }
    let mut round = Linear::constant(0);
    round.source = Some(word);
    for (p, &next) in packed.iter().zip(next) {
        let value = analysis.linear(next);
        if value.source.is_some_and(|source| source != word) {
            return None;
        }
        for (all, column) in round.columns.iter_mut().zip(value.columns) {
            *all |= column << p.at;
        }
        round.constant |= value.constant << p.at;
        round.depth = round.depth.max(value.depth);
    }
    Some(round)
}

/// `round` applied `trips` times.
fn repeated(round: &Linear, trips: u32) -> Linear {
    let moved = |word: u64| {
        let set = (0..64).filter(|bit| word >> bit & 1 == 1);
        set.fold(0, |sum, bit| sum ^ round.columns[bit])
    };
    let mut last = round.clone();
    for _ in 1..trips {
        last.columns = last.columns.map(moved);
        last.constant = moved(last.constant) ^ round.constant;
    }
    last
}

/// What the loop leaves in `value`, given the last word over the first.
fn last_value(last: &Linear, packed: &[Packed], value: &Packed) -> Option<Last> {
    // What the bits of `from` contribute, from its lowest up.
    let columns = |from: &Packed| {
        let mut own = [0; 64];
        for (bit, column) in own
            .iter_mut()
            .enumerate()
            .take(from.ty.bit_width() as usize)
        {
            *column = last.columns[from.at as usize + bit] >> value.at & value.mask();
        }
        own
    };
    let constant = last.constant >> value.at & value.mask();
    let mut read: Vec<(&Packed, [u64; 64])> = packed
        .iter()
        .map(|p| (p, columns(p)))
        .filter(|(_, columns)| columns.iter().any(|&c| c != 0))
        .collect();
    // The wider first, where the other's bits have room.
    read.sort_by_key(|(p, _)| std::cmp::Reverse(p.ty.bit_width()));
    let (source, columns) = match read[..] {
        [] => return Some(Last::Constant(constant as i64, value.ty.clone())),
        [(only, columns)] => (Source::of(only, None), columns),
        [(wide, columns), (narrow, others)] => {
            let other = alike(&columns, wide, &others, narrow)?;
            (Source::of(wide, Some(other)), columns)
        }
        _ => return None,
    };
    let mut linear = Linear::constant(constant);
    linear.columns = columns;
    let plan = Plan::new(&linear, &source.ty, &value.ty)?;
    Some(Last::From(source, plan))
}

/// How `narrow` is laid over `wide` so that every bit of it that counts contributes what the bit
/// of `wide` under it does.
fn alike(columns: &[u64; 64], wide: &Packed, others: &[u64; 64], narrow: &Packed) -> Option<Other> {
    let width = wide.ty.bit_width() as i32;
    let counts = (0..64).filter(|&bit| others[bit] != 0);
    let counts: Vec<i32> = counts.map(|bit| bit as i32).collect();
    let by = (1 - width..width).find(|by| {
        counts.iter().all(|&bit| {
            let under = bit + by;
            (0..width).contains(&under) && columns[under as usize] == others[bit as usize]
        })
    })?;
    Some(Other {
        param: narrow.param,
        ty: narrow.ty.clone(),
        keep: counts.iter().fold(0, |keep, bit| keep | 1 << bit),
        by,
    })
}

impl Source {
    fn of(param: &Packed, other: Option<Other>) -> Self {
        Source {
            param: param.param,
            ty: param.ty.clone(),
            other,
        }
    }

    /// The value, from what the header's parameters are on entry.
    fn build(&self, egraph: &mut EGraph, entry: &BTreeMap<ClassId, ClassId>) -> Option<ClassId> {
        let wide = *entry.get(&self.param)?;
        let Some(other) = &self.other else {
            return Some(wide);
        };
        let mut narrow = *entry.get(&other.param)?;
        if other.keep != type_mask(&other.ty) {
            let keep = constant(egraph, other.keep as i64, &other.ty);
            narrow = egraph.add_op(PureOp::And, &[narrow, keep]);
        }
        let narrow = resized(egraph, narrow, &other.ty, &Type::I64);
        let narrow = shifted(egraph, narrow, &Type::I64, other.by);
        let narrow = resized(egraph, narrow, &Type::I64, &self.ty);
        Some(egraph.add_op(PureOp::Xor, &[wide, narrow]))
    }
}

fn constant(egraph: &mut EGraph, value: i64, ty: &Type) -> ClassId {
    let value = mask_to_type(value, ty);
    egraph.add_op(PureOp::Iconst(value, ty.clone()), &[])
}

/// Passes the header what the loop would leave, and sends it straight out.
fn replace(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    plan: &LoopPlan,
) -> Option<()> {
    let edges = header_edges(func, egraph, loop_info)?;
    let entry = entry_values(func, egraph, loop_info, &edges)?;
    let mut args = Vec::new();
    for value in &plan.values {
        args.push(match value {
            Last::Constant(value, ty) => constant(egraph, *value, ty),
            Last::From(source, plan) => {
                let from = source.build(egraph, &entry)?;
                plan.build(egraph, from)
            }
        });
    }
    let header = func.blocks[loop_info.header_idx].id;
    *func.blocks[edges.preheader_idx].ops.last_mut()? = EffectfulOp::Jump {
        target: header,
        args: TermArgs::classes(args),
    };
    *func.blocks[loop_info.header_idx].ops.last_mut()? = plan.outside.clone();
    crate::trace::fired("linear-loop");
    Some(())
}
