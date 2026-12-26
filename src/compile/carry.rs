//! Loop-carried store-to-load forwarding: a load of what the previous
//! iteration stored takes the stored value from a register instead.
//!
//! `grid[i] = (grid[i] + grid[i - 1] + carry) & 1023` reads, at `i`, the value
//! it wrote at `i - 1`. Through memory that is a store-to-load forward on every
//! iteration's dependence chain, about five cycles on Zen 3 before the add can
//! start; `gcc` keeps the stored value in a register (its predictive
//! commoning), and on `nested_carried` that is 147M cycles against 89M.
//!
//! The rewrite carries the stored value as a new header parameter: the back
//! edges pass the store's value, the preheader passes one load of the first
//! iteration's location, and the load in the body is the parameter.
//!
//! # When it holds
//!
//! - **The load's address is the store's, one iteration back.** Both are linear
//!   in one counter over loop-invariant leaves ([`loop_linear_form`]), with the
//!   same leaves and the load's constant short by exactly the store's step.
//!   Or the loop leaves the address alone, as in `*sum = *sum + a[i]`, and the load comes
//!   before the store. That one is taken in innermost loops, where the wait
//!   for the store is the round.
//! - **The store runs on every iteration**: its block dominates every back
//!   edge. A conditional store leaves the location holding an older value.
//! - **Nothing writes the location in between** ([`Between`]): no call, no store of the last
//!   round, and none of this round in front of the load. The store itself is one of those of
//!   this round. It reaches into the location where it is wider than the step.
//! - **The first iteration's value can be had on entry** ([`Seed`]). The preheader runs even
//!   when the loop does not, so a load there has to be one the program makes
//!   anyway, or one inside a stack slot. Where neither is known, the load goes behind a copy of
//!   the loop's own test.
//!
//! The store stays in the loop. Memory then holds what it always did, and whatever else the loop
//! reads may overlap it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::egraph::EGraph;
use crate::ir::effectful::BlockId;
use crate::ir::function::Function;
use crate::ir::op::{ClassId, PureOp};

use super::alias::{AliasInfo, ranges_disjoint};
use super::cfg::{compute_idom, compute_rpo, dominates, is_reducible, predecessor_indices};
use super::entry_loads::{
    Access, Accesses, Entry, accesses, entry_test, make_seeds, remove_ops, replace_load,
};
use super::indvar::{
    entry_values, header_edges, induction_vars, is_invariant, loop_linear_form, push_header_arg,
    rebuild_at_entry,
};
use super::licm::{LoopInfo, collect_loop_defined_classes, detect_loops};

/// Carry every value a loop stores and reads back one iteration later.
/// Returns whether anything changed.
pub(super) fn run_carry(func: &mut Function, egraph: &mut EGraph) -> bool {
    let trace = crate::trace::enabled_for("carry", &func.name);
    let mut changed = false;
    let mut seen: BTreeSet<BlockId> = BTreeSet::new();
    let mut loops = detect_loops(func);
    let mut idom = Vec::new();
    let mut reducible = true;
    // Innermost first, as `detect_loops` orders headers outermost first.
    while let Some(loop_info) = loops
        .iter()
        .rfind(|l| !seen.contains(&func.blocks[l.header_idx].id))
    {
        seen.insert(func.blocks[loop_info.header_idx].id);
        let blocks = func.blocks.len();
        if idom.len() != blocks {
            idom = compute_idom(func, &compute_rpo(func));
            reducible = is_reducible(func);
        }
        let ordered = reducible
            && !loops.iter().any(|l| {
                l.header_idx != loop_info.header_idx && loop_info.body.contains(&l.header_idx)
            });
        match carry_loop(func, egraph, loop_info, ordered, &idom, trace) {
            Ok(n) => {
                changed |= n > 0;
                if trace {
                    eprintln!(
                        "[carry] fn={} header={}: {n} load(s) carried",
                        func.name, loop_info.header_idx
                    );
                }
            }
            Err(why) if trace => eprintln!(
                "[carry] fn={} header={}: {why}",
                func.name, loop_info.header_idx
            ),
            Err(_) => {}
        }
        // The blocks put in front of a loop belong to the loops around it, whose turn is next.
        if func.blocks.len() != blocks {
            loops = detect_loops(func);
        }
    }
    changed
}

/// The bytes a load reads, and where the stores of its round and of the one before put theirs.
/// `ahead` is how far a store's address is above the load's in one round.
struct Between {
    /// The load's width.
    load: i64,
    /// How far every address moves in a round.
    per_iteration: i64,
}

impl Between {
    /// Whether a store of `bytes` in the load's own round leaves what it reads alone.
    fn misses_now(&self, ahead: i64, bytes: i64) -> bool {
        ahead >= self.load || ahead <= -bytes
    }

    /// Whether a store of `bytes` in the round before did.
    fn missed_before(&self, ahead: i64, bytes: i64) -> bool {
        ahead
            .checked_sub(self.per_iteration)
            .is_some_and(|ahead| self.misses_now(ahead, bytes))
    }
}

/// Pairs each load with the store whose previous iteration it reads, when no
/// store can have written those bytes in between. `ordered` says that a block which dominates
/// another runs before it in every round.
fn pairs_of(
    func: &Function,
    egraph: &EGraph,
    loop_info: &LoopInfo,
    loop_defined: &BTreeSet<ClassId>,
    Accesses { loads, stores, .. }: &Accesses,
    ordered: bool,
    idom: &[Option<usize>],
) -> Vec<(Access, Access)> {
    let ivs = induction_vars(func, egraph, loop_info);
    let param_steps: BTreeMap<ClassId, i64> = ivs.iter().map(|iv| (iv.class, iv.step)).collect();
    let alias = AliasInfo::new();
    let mut invariant_cache: HashMap<ClassId, bool> = HashMap::new();

    let every_iteration = |s: &Access| {
        loop_info
            .latches
            .iter()
            .all(|&latch| dominates(s.block, latch, idom))
    };

    let before = |load: &Access, store: &Access| {
        ordered
            && if load.block == store.block {
                load.op < store.op
            } else {
                dominates(load.block, store.block, idom)
            }
    };

    let mut pairs: Vec<(Access, Access)> = Vec::new();
    for load in loads {
        let addr = egraph.find_immutable(load.addr);
        let mut fixed =
            |c| is_invariant(egraph, c, &param_steps, loop_defined, &mut invariant_cache);
        if fixed(addr)
            && let Some(store) = stores.iter().find(|store| {
                egraph.find_immutable(store.addr) == addr
                    && store.ty == load.ty
                    && every_iteration(store)
                    && before(load, store)
            })
            && stores.iter().all(|other| {
                other.is(store)
                    || !alias.may_alias(other.addr, load.addr, egraph)
                    || fixed(other.addr)
                        && ranges_disjoint(other.addr, &other.ty, load.addr, &load.ty, egraph)
            })
        {
            pairs.push((load.clone(), store.clone()));
            continue;
        }
        let paired = ivs.iter().filter(|iv| iv.step != 0).find_map(|iv| {
            let mut form = |c: ClassId| {
                loop_linear_form(
                    egraph,
                    c,
                    iv,
                    &param_steps,
                    loop_defined,
                    &mut invariant_cache,
                )
            };
            let read = form(load.addr)?;
            stores.iter().find_map(|store| {
                if store.ty != load.ty || !every_iteration(store) {
                    return None;
                }
                let written = form(store.addr)?;
                let per_iteration = written.coefficient(iv.class).checked_mul(iv.step)?;
                let one_back = written.constant.checked_sub(per_iteration)?;
                let reads_previous =
                    per_iteration != 0 && read.terms == written.terms && read.constant == one_back;
                if !reads_previous {
                    return None;
                }
                let between = Between {
                    load: load.ty.byte_size()? as i64,
                    per_iteration,
                };
                let clear = stores.iter().all(|other| {
                    if !other.is(store) && !alias.may_alias(other.addr, load.addr, egraph) {
                        return true;
                    }
                    let (Some(at), Some(bytes)) = (form(other.addr), other.ty.byte_size()) else {
                        return false;
                    };
                    at.terms == read.terms
                        && at.constant.checked_sub(read.constant).is_some_and(|ahead| {
                            (before(load, other) || between.misses_now(ahead, bytes as i64))
                                && (other.is(store) || between.missed_before(ahead, bytes as i64))
                        })
                });
                clear.then(|| store.clone())
            })
        });
        if let Some(store) = paired {
            pairs.push((load.clone(), store));
        }
    }
    pairs
}

fn carry_loop(
    func: &mut Function,
    egraph: &mut EGraph,
    loop_info: &LoopInfo,
    ordered: bool,
    idom: &[Option<usize>],
    trace: bool,
) -> Result<usize, &'static str> {
    if loop_info.header_idx == 0 {
        return Err("the entry block has no preheader to seed from");
    }

    let found = accesses(func, loop_info)?;
    if found.calls {
        return Err("a call may write any memory");
    }
    if found.loads.is_empty() || found.stores.is_empty() {
        return Err("no load and store to pair");
    }

    let loop_defined = collect_loop_defined_classes(func, egraph, loop_info);
    let pairs = pairs_of(
        func,
        egraph,
        loop_info,
        &loop_defined,
        &found,
        ordered,
        idom,
    );
    if pairs.is_empty() {
        return Err("no load reads what the previous iteration stored");
    }

    let edges = header_edges(func, egraph, loop_info).ok_or("no single preheader")?;
    let entry = entry_values(func, egraph, loop_info, &edges).ok_or("no entry values")?;
    let header_id = func.blocks[loop_info.header_idx].id;

    let preds = predecessor_indices(func);
    // Every seed's kind is settled before the first is made, since a test puts blocks in front
    // of the header.
    let mut seeded = Vec::new();
    let mut stores = Vec::new();
    let test = entry_test(func, egraph, loop_info, &entry, &loop_defined);
    for (load, store) in pairs {
        let mut memo = HashMap::new();
        let addr = rebuild_at_entry(egraph, load.addr, &entry, &loop_defined, &mut memo);
        let seed = addr.and_then(|addr| {
            let entry = Entry {
                preheader: edges.preheader_idx,
                header: header_id,
                test: test.as_ref(),
                preds: &preds,
            };
            entry.seed(func, egraph, &load, addr)
        });
        match seed {
            Some(seed) => {
                stores.push(store);
                seeded.push((load, seed));
            }
            None if trace => eprintln!(
                "[carry]   {:?} kept: its first value is not to be had on entry",
                load.addr
            ),
            None => {}
        }
    }
    if seeded.is_empty() {
        return Err("no first value to carry");
    }
    let (preheader_idx, seeds) = make_seeds(func, egraph, edges.preheader_idx, test, &seeded);

    let mut removed: Vec<(usize, usize)> = Vec::new();
    for (((load, _), store), seed) in seeded.into_iter().zip(stores).zip(seeds) {
        let param_idx = func.blocks[loop_info.header_idx].param_types.len() as u32;
        func.blocks[loop_info.header_idx]
            .param_types
            .push(load.ty.clone());
        let carried = egraph.add_op(
            PureOp::BlockParam(header_id, param_idx, load.ty.clone()),
            &[],
        );
        push_header_arg(func, preheader_idx, header_id, seed);
        for &latch in &edges.latch_indices {
            push_header_arg(func, latch, header_id, store.value);
        }

        replace_load(egraph, &load, carried);
        removed.push((load.block, load.op));
    }

    remove_ops(func, &mut removed);
    Ok(removed.len())
}
