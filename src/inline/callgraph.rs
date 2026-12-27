use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::compile::CompileOptions;
use crate::ir::call_conv::ArgType;
use crate::ir::effectful::EffectfulOp;
use crate::ir::function::{Function, Inlining};
use crate::ir::op::{MachOp, Op, PseudoOp, PureOp};

/// Build a call graph: caller name -> set of callee names.
pub fn build_call_graph(functions: &[Function]) -> BTreeMap<String, BTreeSet<String>> {
    let mut graph = BTreeMap::new();
    for func in functions {
        let callees = graph.entry(func.name.clone()).or_insert_with(BTreeSet::new);
        callees.extend(func.machine_code_symbols().cloned());
        for block in &func.blocks {
            for op in &block.ops {
                if let EffectfulOp::Call { callee, .. } = op {
                    callees.extend(callee.symbol().cloned());
                }
            }
        }
    }
    graph
}

/// Every symbol whose address `func` may take, those of functions among them.
pub fn addresses_taken(func: &Function) -> BTreeSet<&String> {
    let nodes = func.egraph.iter().flat_map(|egraph| &egraph.classes);
    let ops = nodes.flat_map(|class| &class.nodes).map(|node| &node.op);
    ops.filter_map(|op| match op {
        Op::Pseudo(PseudoOp::GlobalAddr(symbol, _)) => Some(symbol),
        _ => None,
    })
    .collect()
}

/// What the inliner asks of a call graph about each function, found once for all of them.
pub struct CallFacts {
    recursive: BTreeSet<String>,
    /// Those of `recursive` that can be inlined all the same.
    unrolled: BTreeSet<String>,
    callers: BTreeMap<String, usize>,
}

impl CallFacts {
    /// `wanted` says whether a function that so many others call is one to inline.
    pub fn new(
        call_graph: &BTreeMap<String, BTreeSet<String>>,
        wanted: impl Fn(&str, usize) -> bool,
    ) -> CallFacts {
        let mut recursive: BTreeSet<String> = mutually_recursive(call_graph)
            .into_iter()
            .flatten()
            .collect();
        let mut callers = BTreeMap::new();
        let mut calls_itself = BTreeSet::new();
        for (caller, callees) in call_graph {
            for callee in callees {
                if callee == caller {
                    recursive.insert(caller.clone());
                    calls_itself.insert(caller);
                } else {
                    *callers.entry(callee.clone()).or_insert(0) += 1;
                }
            }
        }
        let candidates = recursive.iter().filter(|name| {
            let count = callers.get(*name).copied().unwrap_or(0);
            !calls_itself.contains(name) && wanted(name, count)
        });
        let unrolled = without_cycles(call_graph, candidates.map(String::as_str).collect());
        CallFacts {
            recursive,
            unrolled,
            callers,
        }
    }

    /// Whether `name` calls itself, directly or through others.
    pub fn is_recursive(&self, name: &str) -> bool {
        self.recursive.contains(name)
    }

    /// Whether calls of `name` can be inlined, and those in what that brings, until none is left.
    /// Around a cycle of calls that ends where one of its functions is not inlined.
    pub fn comes_to_an_end(&self, name: &str) -> bool {
        !self.is_recursive(name) || self.unrolled.contains(name)
    }

    /// How many functions other than `name` call it.
    pub fn caller_count(&self, name: &str) -> usize {
        self.callers.get(name).copied().unwrap_or(0)
    }
}

/// `names` without one function of each cycle that they alone form: those that a call leads back
/// to in a walk along the calls.
fn without_cycles(
    call_graph: &BTreeMap<String, BTreeSet<String>>,
    names: BTreeSet<&str>,
) -> BTreeSet<String> {
    let callees = |name: &str| call_graph.get(name).into_iter().flatten();
    let mut kept = names.clone();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut on_path: BTreeSet<&str> = BTreeSet::new();
    for &name in &names {
        if !seen.insert(name) {
            continue;
        }
        on_path.insert(name);
        let mut path = vec![(name, callees(name))];
        while let Some((at, rest)) = path.last_mut() {
            match rest.next() {
                Some(callee) if on_path.contains(callee.as_str()) => {
                    kept.remove(callee.as_str());
                }
                Some(callee) if names.contains(callee.as_str()) && seen.insert(callee) => {
                    on_path.insert(callee);
                    path.push((callee, callees(callee)));
                }
                Some(_) => {}
                None => {
                    on_path.remove(at);
                    path.pop();
                }
            }
        }
    }
    kept.into_iter().map(str::to_string).collect()
}

/// The groups of two functions or more that each call all the others, directly or not: the
/// strongly connected components of the graph, by Kosaraju's algorithm.
pub fn mutually_recursive(
    call_graph: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<BTreeSet<String>> {
    let callees = |name: &str| call_graph.get(name).into_iter().flatten();
    // Each function after those it leads to, but for the ways back in a cycle.
    let mut finished: Vec<&str> = Vec::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for name in call_graph.keys() {
        if !seen.insert(name) {
            continue;
        }
        let mut path = vec![(name.as_str(), callees(name))];
        while let Some((at, rest)) = path.last_mut() {
            match rest.next() {
                Some(callee) if seen.insert(callee) => path.push((callee, callees(callee))),
                Some(_) => {}
                None => {
                    finished.push(at);
                    path.pop();
                }
            }
        }
    }

    let mut callers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (caller, callees) in call_graph {
        for callee in callees {
            callers.entry(callee).or_default().push(caller);
        }
    }
    let mut groups = Vec::new();
    for name in finished.into_iter().rev() {
        if !seen.remove(name) {
            continue;
        }
        let mut group = BTreeSet::from([name.to_string()]);
        let mut work = vec![name];
        while let Some(at) = work.pop() {
            for &caller in callers.get(at).into_iter().flatten() {
                if seen.remove(caller) {
                    group.insert(caller.to_string());
                    work.push(caller);
                }
            }
        }
        if group.len() > 1 {
            groups.push(group);
        }
    }
    groups
}

/// Compute a weighted cost for inlining a callee function.
/// Sums per-op weights across egraph nodes and effectful ops.
pub fn inline_cost(callee: &Function) -> u32 {
    let mut cost = 0u32;

    // E-graph node costs (pure ops)
    if let Some(egraph) = &callee.egraph {
        for eclass in &egraph.classes {
            // One representative node per class; an empty class was merged away.
            if let Some(enode) = eclass.nodes.first() {
                cost += op_cost(&enode.op);
            }
        }
    }

    // Effectful op costs
    for block in &callee.blocks {
        for op in &block.ops {
            cost += effectful_op_cost(op);
        }
    }

    cost
}

fn op_cost(op: &Op) -> u32 {
    match op {
        // Free: constants, params, projections, addresses
        Op::Pure(PureOp::Iconst(..))
        | Op::Pure(PureOp::Fconst(..))
        | Op::Pure(PureOp::Param(..))
        | Op::Pure(PureOp::BlockParam(..))
        | Op::Pseudo(PseudoOp::LoadResult(..))
        | Op::Pseudo(PseudoOp::CallResult(..) | PseudoOp::SecondResult(..))
        | Op::Pseudo(PseudoOp::SyncResult(..))
        | Op::Pseudo(PseudoOp::SyncBarrier(_))
        | Op::Pseudo(PseudoOp::StoreBarrier)
        | Op::Pseudo(PseudoOp::VoidCallBarrier(..))
        | Op::Pseudo(PseudoOp::StackAddr(..))
        | Op::Pseudo(PseudoOp::GlobalAddr(..))
        | Op::Pseudo(PseudoOp::ThreadLocalAddr(..))
        | Op::Pure(PureOp::Proj0)
        | Op::Pure(PureOp::Proj1) => 0,

        // Cheap: simple ALU, comparisons, conversions
        Op::Pure(PureOp::Add)
        | Op::Pure(PureOp::Sub)
        | Op::Pure(PureOp::And)
        | Op::Pure(PureOp::Or)
        | Op::Pure(PureOp::Xor)
        | Op::Pure(PureOp::Shl)
        | Op::Pure(PureOp::Shr)
        | Op::Pure(PureOp::Sar)
        | Op::Pure(PureOp::Sext(..))
        | Op::Pure(PureOp::Zext(..))
        | Op::Pure(PureOp::Trunc(..))
        | Op::Pure(PureOp::Bitcast(..))
        | Op::Pure(PureOp::Icmp(..))
        | Op::Pure(PureOp::Fcmp(..))
        | Op::Pure(PureOp::Select(_))
        | Op::Pure(PureOp::IntToFloat(..))
        | Op::Pure(PureOp::FloatToInt(..))
        | Op::Pure(PureOp::FloatExt)
        | Op::Pure(PureOp::FloatTrunc) => 1,

        // Medium: multiplies, float ALU
        Op::Pure(PureOp::Mul)
        | Op::Pure(PureOp::Fadd)
        | Op::Pure(PureOp::Fsub)
        | Op::Pure(PureOp::Fmul) => 2,

        // Expensive: division, remainder, sqrt
        Op::Pure(PureOp::UDiv)
        | Op::Pure(PureOp::SDiv)
        | Op::Pure(PureOp::URem)
        | Op::Pure(PureOp::SRem)
        | Op::Pure(PureOp::Fdiv)
        | Op::Pure(PureOp::Fsqrt) => 10,

        // x86 machine ops: same weight as their generic counterpart
        Op::Mach(MachOp::X86Add)
        | Op::Mach(MachOp::X86Sub)
        | Op::Mach(MachOp::X86And)
        | Op::Mach(MachOp::X86Or)
        | Op::Mach(MachOp::X86Xor) => 1,
        Op::Mach(MachOp::X86Shl | MachOp::X86Shr | MachOp::X86Sar | MachOp::X86Rol) => 1,
        Op::Mach(MachOp::X86Imul3) => 2,

        // Anything else (address modes, lea, etc.): 1
        _ => 1,
    }
}

fn effectful_op_cost(op: &EffectfulOp) -> u32 {
    match op {
        EffectfulOp::Call { .. } => 20,
        EffectfulOp::Load { .. } => 3,
        EffectfulOp::Store { .. } => 3,
        EffectfulOp::Sync { .. } => 3,
        EffectfulOp::Branch { .. }
        | EffectfulOp::Jump { .. }
        | EffectfulOp::Switch { .. }
        | EffectfulOp::Ret { .. } => 0,
    }
}

/// Compute a bottom-up order for inlining: callees before callers.
/// Functions in recursive SCCs are appended at the end.
pub fn topological_order(
    call_graph: &BTreeMap<String, BTreeSet<String>>,
    all_functions: &[String],
) -> Vec<String> {
    // In-degree = number of callees each function has (out-degree in call graph).
    // We process functions with no callees first (leaves).
    let mut in_degree: BTreeMap<&str, usize> = BTreeMap::new();
    // Reverse graph: callee -> set of callers
    let mut reverse: BTreeMap<&str, Vec<&str>> = BTreeMap::new();

    for name in all_functions {
        in_degree.entry(name.as_str()).or_insert(0);
    }

    for (caller, callees) in call_graph {
        // Only count callees that are in our function list (defined, not external)
        let defined_callees: usize = callees
            .iter()
            .filter(|c| in_degree.contains_key(c.as_str()))
            .count();
        *in_degree.entry(caller.as_str()).or_insert(0) = defined_callees;

        for callee in callees {
            if in_degree.contains_key(callee.as_str()) {
                reverse
                    .entry(callee.as_str())
                    .or_default()
                    .push(caller.as_str());
            }
        }
    }

    // Seed queue with zero in-degree functions (leaves that call nothing defined).
    let mut queue: VecDeque<&str> = in_degree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(&name, _)| name)
        .collect();

    let mut result: Vec<String> = Vec::new();

    while let Some(node) = queue.pop_front() {
        result.push(node.to_string());
        // For each caller of this node, decrement their in-degree
        if let Some(callers) = reverse.get(node) {
            for &caller in callers {
                if let Some(deg) = in_degree.get_mut(caller) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        queue.push_back(caller);
                    }
                }
            }
        }
    }

    // Append any remaining functions (in SCCs / recursive)
    let ordered: BTreeSet<String> = result.iter().cloned().collect();
    result.extend(
        all_functions
            .iter()
            .filter(|name| !ordered.contains(*name))
            .cloned(),
    );

    result
}

/// The most bytes of memory passed by copy that inlining turns into loads and stores.
const MAX_INLINE_COPY: u32 = 128;

/// How many times the limits on its size apply to a function that the source calls `inline`. gcc's two
/// limits at `-O2`, `max-inline-insns-single` and `max-inline-insns-auto`, are 70 and 15.
const ROOM_OF_A_HINT: usize = 5;

/// What the limits on the size of `callee` are multiplied by.
pub fn room(callee: &Function) -> usize {
    match callee.inlining {
        Inlining::Hinted => ROOM_OF_A_HINT,
        _ => 1,
    }
}

/// Decide whether a callee should be inlined.
pub fn should_inline(callee: &Function, caller_count: usize, opts: &CompileOptions) -> bool {
    if !callee.can_be_inlined() {
        return false;
    }
    if callee.egraph.is_none() {
        return false;
    }
    if callee.param_class_ids.is_empty() && !callee.param_types.is_empty() {
        return false;
    }
    if callee.blocks.is_empty() {
        return false;
    }

    if callee.inlining == Inlining::Always {
        return true;
    }

    // Each eight bytes of a copy are a load and a store in the caller.
    let copied = callee.param_types.iter().map(|param| match param {
        ArgType::Copy { bytes } => *bytes,
        ArgType::Value(_) => 0,
    });
    if copied.sum::<u32>() > MAX_INLINE_COPY {
        return false;
    }

    let node_count = callee.egraph.as_ref().map_or(0, |eg| eg.node_count());
    let room = room(callee);

    // Single-caller functions are always inlined (unless extremely large).
    if caller_count == 1 {
        return node_count <= opts.max_inline_nodes * 4.max(room);
    }

    // Hard cap on node count (safety valve).
    if node_count > opts.max_inline_nodes * room {
        return false;
    }

    // Cost-based check.
    inline_cost(callee) <= opts.inline_cost_threshold * room as u32
}
