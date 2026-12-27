//! Runs a function's IR, so a pass that changes what it computes is caught at
//! that pass and named.
//!
//! `BLITZ_VERIFY=run` runs every function on a few inputs when it enters the IR
//! passes and again after each one, and panics at the first stage whose answer
//! differs. The inputs lean on the ends of each type's range, which a C test
//! program can hardly reach without undefined behaviour and the IR, whose
//! arithmetic wraps, defines. `BLITZ_VERIFY_SEED` varies them.
//!
//! What counts as the answer is what a caller could see: the returned value, the
//! calls made with their arguments, and memory outside the function's own stack
//! slots.
//!
//! # Every form of a value is run
//!
//! An e-class holds forms that rules claimed equal, and extraction takes any one
//! of them. So a class is evaluated through each of its nodes and they have to
//! agree, which tests each rewrite rule on the values it met rather than only the
//! form that won. A `Flags` class keeps its forms apart, since two comparisons
//! may differ in a flag nobody reads: they have to agree on each condition that
//! is tested.
//!
//! # What is left unjudged
//!
//! [`Value::Poison`] is a result the IR does not define: a shift by the width or
//! more, a division by zero, a conversion out of range. An input whose first run
//! reads one where it matters, accesses memory that is nobody's, strides across more
//! than an `i32` can index, or does not finish, is discarded. A later stage doing so on an input the first run
//! accepted is an error.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::iter;

use super::cfg::{DomOrder, compute_idom, compute_rpo};
use crate::egraph::EGraph;
use crate::egraph::egraph::NodeHasher;
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, Callee, EffOperand, EffectfulOp, SyncOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::{Arith, BitEnd, ClassId, MachOp, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::ir::vector::{FloatCmp, FloatLanes, FloatOp, IntExtreme, Lanes, SseOp, VecOp};
use crate::x86::inst::AluOp;

type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<NodeHasher>>;
type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<NodeHasher>>;

/// Inputs a function is judged on, and how many are tried to find them.
const INPUTS: u64 = 8;
const TRIES: u64 = 40;
/// Blocks the first run may enter before its input is given up as endless.
const MAX_BLOCKS: usize = 1500;
/// Node evaluations one class may cost before its remaining forms are skipped.
const MAX_NODES: usize = 200_000;
/// Evaluating a class recurses into its operands, and an expression can be as
/// deep as the function is long.
const STACK_BYTES: usize = 1 << 30;

// Three regions no two of which an in-range offset connects, all inside the
// 47-bit user address space.
// The slots do not start at a round number. A call that is given a shifted bit would seem to be
// given the first slot's address.
const SLOT_REGION: u64 = 0x1230_0000_0000;
const PARAM_REGION: u64 = 1 << 46;
const GLOBAL_REGION: u64 = PARAM_REGION + (1 << 45);
const REGION_END: u64 = 1 << 47;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
struct Flags {
    cf: Option<bool>,
    zf: Option<bool>,
    sf: Option<bool>,
    of: Option<bool>,
    pf: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Value {
    /// Zero-extended from the type's width.
    Int(u64),
    F32(u32),
    F64(u64),
    Vec(u128),
    /// The lower and the upper half of a `V256`.
    Halves([u128; 2]),
    /// One entry per form of the comparison that sets different flags.
    Flags(Vec<Flags>),
    Pair(Box<Value>, Box<Value>),
    Poison,
}

/// What a caller can see of one run.
#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    ret: Vec<Value>,
    calls: Vec<Event>,
    memory: BTreeMap<u64, u8>,
}

#[derive(Debug, PartialEq, Eq)]
struct Event {
    /// Its address, which [`symbol_address`] gives for a named function.
    callee: u64,
    args: Vec<Value>,
    /// Digest of the memory the callee could read.
    memory: u64,
}

struct Baseline {
    func: String,
    /// Decided once: a pass that folds an address away must not change which
    /// inputs the function is given.
    pointers: HashSet<u32>,
    runs: Vec<(u64, Outcome)>,
}

thread_local! {
    static BASELINE: RefCell<Option<Baseline>> = const { RefCell::new(None) };
}

/// Run `func` and compare with the run `ir-entry` recorded. Panics naming
/// `stage` when they differ.
pub(crate) fn check_stage(stage: &str, func: &Function, egraph: &EGraph) {
    if stage == "ir-construction" {
        // What is recorded is of another function, which can have the same name.
        BASELINE.with(|b| *b.borrow_mut() = None);
        return;
    }
    if stage == "ir-entry" {
        let pointers = pointer_params(func, egraph);
        let result = with_stack(|| record(&Shape::new(func, egraph, &pointers)));
        match result {
            Ok(runs) => BASELINE.with(|b| {
                *b.borrow_mut() = Some(Baseline {
                    func: func.name.clone(),
                    pointers,
                    runs,
                })
            }),
            Err(e) => panic!("BLITZ_VERIFY: function '{}' as built: {e}", func.name),
        }
        return;
    }
    BASELINE.with(|b| {
        let baseline = b.borrow();
        let Some(base) = baseline.as_ref().filter(|b| b.func == func.name) else {
            return;
        };
        // 65536 inputs are for the rules, which this stage has run.
        if every_byte(func) && stage != crate::verify::REWRITE_STAGE {
            return;
        }
        if let Err(e) =
            with_stack(|| compare(&Shape::new(func, egraph, &base.pointers), &base.runs))
        {
            panic!(
                "BLITZ_VERIFY: stage '{stage}' changed what function '{}' does: {e}",
                func.name
            );
        }
    });
}

fn with_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(STACK_BYTES)
            .spawn_scoped(s, f)
            .expect("spawn the interpreter's thread")
            .join()
            .unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

fn base_seed() -> u64 {
    static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SEED.get_or_init(|| {
        std::env::var("BLITZ_VERIFY_SEED")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Whether `BLITZ_VERIFY_SEED=bytes` asks for every value of the 8-bit
/// parameters, two of them at most, and `func` has no others.
fn every_byte(func: &Function) -> bool {
    static BYTES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| std::env::var("BLITZ_VERIFY_SEED").is_ok_and(|s| s.trim() == "bytes"))
        && func.param_types.len() <= 2
        && func.param_types.iter().all(|t| t.ty() == Type::I8)
}

/// What `func` returns for each value of its 8-bit parameters, the first in the
/// low bits of the index. `None` where the IR does not define the answer.
///
/// For a harness that has machine code to hold against the IR. It needs
/// `BLITZ_VERIFY_SEED=bytes` and a function of at most two bytes.
pub fn byte_results(func: &Function) -> Vec<Option<u64>> {
    assert!(every_byte(func), "'{}' does not take only bytes", func.name);
    let egraph = func.egraph.as_ref().expect("a built function has a graph");
    with_stack(|| {
        let pointers = HashSet::default();
        let shape = Shape::new(func, egraph, &pointers);
        (0..1 << (8 * func.param_types.len()))
            .map(|i| match Run::new(&shape, i, true).go() {
                Ok(Outcome { ret, .. }) => match ret[..] {
                    [Value::Int(v)] => Some(v),
                    _ => None,
                },
                _ => None,
            })
            .collect()
    })
}

fn record(shape: &Shape) -> Result<Vec<(u64, Outcome)>, String> {
    let mut runs = Vec::new();
    let mut discarded: BTreeMap<String, usize> = BTreeMap::new();
    let (tries, inputs) = if shape.every_byte {
        let pairs = 1 << (8 * shape.func.param_types.len());
        (pairs, pairs)
    } else {
        (TRIES, INPUTS)
    };
    for i in 0..tries {
        if runs.len() as u64 == inputs {
            break;
        }
        let seed = if shape.every_byte {
            i
        } else {
            digest(&(base_seed(), i))
        };
        match Run::new(shape, seed, true).go() {
            Ok(outcome) => runs.push((seed, outcome)),
            Err(Stop::Unjudged(why)) => *discarded.entry(why).or_default() += 1,
            Err(Stop::Wrong(e)) => return Err(format!("{e}\n  {}", describe(shape, seed))),
        }
    }
    if crate::trace::enabled_for("interp", &shape.func.name) {
        eprintln!(
            "[interp] {}: judged on {} input(s), discarded {discarded:?}",
            shape.func.name,
            runs.len()
        );
    }
    Ok(runs)
}

fn compare(shape: &Shape, runs: &[(u64, Outcome)]) -> Result<(), String> {
    for (seed, want) in runs {
        let problem = match Run::new(shape, *seed, false).go() {
            Ok(got) if got == *want => continue,
            Ok(got) => difference(want, &got),
            Err(Stop::Unjudged(e) | Stop::Wrong(e)) => e,
        };
        return Err(format!("{problem}\n  {}", describe(shape, *seed)));
    }
    Ok(())
}

fn describe(shape: &Shape, seed: u64) -> String {
    let args: Vec<String> = (0..shape.func.param_types.len())
        .map(|i| show(&shape.param(i, seed)))
        .collect();
    format!("on input ({})", args.join(", "))
}

fn show(v: &Value) -> String {
    match v {
        Value::Int(x) if *x > 9 => format!("{x:#x}"),
        Value::Int(x) => format!("{x}"),
        Value::F32(x) => format!("{:?}", f32::from_bits(*x)),
        Value::F64(x) => format!("{:?}", f64::from_bits(*x)),
        Value::Vec(x) => format!("{x:#034x}"),
        Value::Halves([low, high]) => format!("{high:#034x}:{low:#034x}"),
        other => format!("{other:?}"),
    }
}

/// Where the function or the variable `name` is taken to be.
fn symbol_address(name: &str) -> u64 {
    GLOBAL_REGION + ((digest(&name) % (1 << 14)) << 30)
}

fn difference(want: &Outcome, got: &Outcome) -> String {
    for (i, (w, g)) in want.calls.iter().zip(&got.calls).enumerate() {
        if w != g {
            let line = |e: &Event| {
                let args: Vec<String> = e.args.iter().map(show).collect();
                format!(
                    "{:#x}({}) seeing memory {:x}",
                    e.callee,
                    args.join(", "),
                    e.memory
                )
            };
            return format!("call {i} was {}, is {}", line(w), line(g));
        }
    }
    if want.calls.len() != got.calls.len() {
        return format!(
            "it made {} call(s), makes {}",
            want.calls.len(),
            got.calls.len()
        );
    }
    if want.ret != got.ret {
        let line = |r: &[Value]| match r {
            [] => "nothing".to_string(),
            _ => r.iter().map(show).collect::<Vec<_>>().join(" and "),
        };
        return format!(
            "it returned {}, returns {}",
            line(&want.ret),
            line(&got.ret)
        );
    }
    let at = want
        .memory
        .keys()
        .chain(got.memory.keys())
        .find(|a| want.memory.get(a) != got.memory.get(a));
    let at = *at.expect("the outcomes differ somewhere");
    let line = |m: &BTreeMap<u64, u8>| m.get(&at).map_or("untouched".into(), |b| format!("{b:#x}"));
    format!(
        "the byte at {at:#x} was left {}, is {}",
        line(&want.memory),
        line(&got.memory)
    )
}

fn digest(x: &impl Hash) -> u64 {
    let mut h = NodeHasher::default();
    x.hash(&mut h);
    h.finish()
}

// ── Inputs ───────────────────────────────────────────────────────────────────

/// An integer of `width` bits, usually one that sits at an edge.
fn edge(h: u64, width: u32) -> u64 {
    const SMALL: [u64; 24] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 20, 31, 32, 33, 40, 63, 64, 65, 100, 127,
    ];
    let pick = h >> 8;
    let small = SMALL[(pick % SMALL.len() as u64) as usize];
    let min = 1u64 << (width - 1);
    let v = match h & 15 {
        0..=7 => small,
        8 | 9 => small.wrapping_neg(),
        10 => min.wrapping_add(pick % 20),
        11 => min.wrapping_sub(1 + pick % 20),
        12 => min >> 1,
        _ => pick.wrapping_mul(0x9e37_79b9_7f4a_7c15),
    };
    mask(v, width)
}

fn edge_value(h: u64, ty: &Type) -> Value {
    match ty {
        Type::F32 => Value::F32(((edge(h, 32) as i32) as f32).to_bits()),
        Type::F64 => Value::F64((edge(h, 32) as i32 as f64).to_bits()),
        Type::V128 => Value::Vec(((h as u128) << 64) | digest(&h) as u128),
        Type::V256 => Value::Halves([u128::from(h), !u128::from(h)]),
        _ => Value::Int(edge(h, ty.bit_width())),
    }
}

/// The byte nobody has written yet at `addr`. Words are mostly small numbers, so
/// that a loaded length or index is a usable one.
fn untouched(seed: u64, addr: u64) -> u8 {
    let word = |bytes: u64| digest(&(seed, bytes, addr / bytes));
    let small = |h: u64| ((h >> 8) % 128) as i64 - 32;
    let by = |v: u64, bytes: u64| (v >> (8 * (addr % bytes))) as u8;
    match word(64) & 3 {
        0 => by(small(word(8)) as u64, 8),
        1 | 2 => by(small(word(4)) as u64, 4),
        _ => by(word(8), 8),
    }
}

/// What every run of one function at one stage shares.
struct Shape<'a> {
    func: &'a Function,
    egraph: &'a EGraph,
    index: HashMap<BlockId, usize>,
    dom: DomOrder,
    /// Parameters an address is computed from.
    pointers: &'a HashSet<u32>,
    slot_spacing: u64,
    every_byte: bool,
    /// Narrow block parameters an address sign-extends, with the arithmetic on
    /// them that must not wrap ([`super::indvar::linear_form`] reads the
    /// extension as exact).
    indexes: HashSet<(BlockId, u32)>,
}

impl<'a> Shape<'a> {
    fn new(func: &'a Function, egraph: &'a EGraph, pointers: &'a HashSet<u32>) -> Self {
        let index = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let dom = DomOrder::new(&compute_idom(func, &compute_rpo(func)));
        let slots = func.stack_slots.len().max(1).next_power_of_two() as u64;
        Shape {
            func,
            egraph,
            index,
            dom,
            pointers,
            every_byte: every_byte(func),
            indexes: signed_indexes(func, egraph),
            slot_spacing: (PARAM_REGION - SLOT_REGION) / slots / 2,
        }
    }

    /// Pointer parameters land near one another as often as not, so that
    /// overlapping arrays are tried.
    fn param(&self, i: usize, seed: u64) -> Value {
        if self.every_byte {
            return Value::Int(seed >> (8 * i) & 0xff);
        }
        let h = digest(&(seed, "param", i));
        let ty = &self.func.param_types[i].ty();
        if self.pointers.contains(&(i as u32)) && *ty == Type::I64 && h & 15 != 0 {
            const NEAR: [u64; 8] = [0, 4, 8, 12, 16, 24, 64, 1];
            let near = NEAR[(h >> 8) as usize % NEAR.len()];
            let far = if h & 16 == 0 { (i as u64 + 1) << 32 } else { 0 };
            return Value::Int(PARAM_REGION + (1 << 40) + far + near);
        }
        edge_value(h >> 4, ty)
    }

    fn slot_base(&self, slot: u32) -> u64 {
        SLOT_REGION + self.slot_spacing * slot as u64
    }

    fn slot_holding(&self, addr: u64) -> Option<(u64, u64)> {
        if !(SLOT_REGION..PARAM_REGION).contains(&addr) {
            return None;
        }
        let slot = (addr - SLOT_REGION) / self.slot_spacing;
        let size = self.func.stack_slots.get(slot as usize)?.size as u64;
        let base = self.slot_base(slot as u32);
        (addr < base + size).then_some((base, size))
    }
}

/// The narrow block parameters some address is computed from through a sign
/// extension, looking through other parameters.
fn signed_indexes(func: &Function, egraph: &EGraph) -> HashSet<(BlockId, u32)> {
    let mut work: Vec<(ClassId, bool)> = Vec::new();
    for op in func.blocks.iter().flat_map(|b| &b.ops) {
        if let EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } = op {
            work.push((addr.class(), false));
        }
    }
    let mut seen = HashSet::default();
    let mut found = HashSet::default();
    while let Some((c, extended)) = work.pop() {
        if c == ClassId::NONE || !seen.insert((egraph.find_immutable(c), extended)) {
            continue;
        }
        for node in &egraph.class(egraph.find_immutable(c)).nodes {
            match &node.op {
                Op::Pure(PureOp::BlockParam(b, p, _)) => {
                    if extended {
                        found.insert((*b, *p));
                    }
                    for op in func.blocks.iter().filter_map(|b| b.ops.last()) {
                        for (target, args) in super::barrier::terminator_edges(op) {
                            if target == *b {
                                work.extend(
                                    args.class_ids().nth(*p as usize).map(|c| (c, extended)),
                                );
                            }
                        }
                    }
                }
                Op::Pure(PureOp::Sext(_)) => work.push((node.children[0], true)),
                Op::Pure(PureOp::Add | PureOp::Sub | PureOp::Mul | PureOp::Shl) => {
                    work.extend(node.children.iter().map(|&c| (c, extended)))
                }
                _ => {}
            }
        }
    }
    found
}

/// The parameters some address is computed from by adding to them, looking
/// through block parameters.
fn pointer_params(func: &Function, egraph: &EGraph) -> HashSet<u32> {
    let mut passed: HashMap<ClassId, Vec<ClassId>> = HashMap::default();
    let mut work: Vec<ClassId> = Vec::new();
    for op in func.blocks.iter().flat_map(|b| &b.ops) {
        let mut edge = |target: BlockId, args: &TermArgs| {
            for (i, arg) in args.class_ids().enumerate() {
                if let Some(p) = egraph.block_param_class(target, i as u32) {
                    passed
                        .entry(egraph.find_immutable(p))
                        .or_default()
                        .push(arg);
                }
            }
        };
        match op {
            EffectfulOp::Load { addr, .. } | EffectfulOp::Store { addr, .. } => {
                work.push(addr.class())
            }
            EffectfulOp::Jump { target, args } => edge(*target, args),
            EffectfulOp::Branch {
                bb_true,
                bb_false,
                true_args,
                false_args,
                ..
            } => {
                edge(*bb_true, true_args);
                edge(*bb_false, false_args);
            }
            _ => {}
        }
    }
    let mut seen = HashSet::default();
    let mut found = HashSet::default();
    while let Some(c) = work.pop() {
        if c == ClassId::NONE {
            continue;
        }
        let c = egraph.find_immutable(c);
        if !seen.insert(c) {
            continue;
        }
        work.extend(passed.get(&c).into_iter().flatten());
        for node in &egraph.class(c).nodes {
            match &node.op {
                Op::Pure(PureOp::Param(i, _)) => {
                    found.insert(*i);
                }
                Op::Pure(PureOp::Add | PureOp::Select(_)) => work.extend(&node.children),
                Op::Pure(PureOp::Sub | PureOp::Addr { .. }) => work.extend(node.children.first()),
                _ => {}
            }
        }
    }
    found
}

// ── Running ──────────────────────────────────────────────────────────────────

enum Stop {
    /// The input asks for something the IR does not define.
    Unjudged(String),
    /// Two forms of one value disagree.
    Wrong(String),
}

struct Run<'a> {
    shape: &'a Shape<'a>,
    seed: u64,
    first: bool,
    here: usize,
    /// Values that instructions and edges defined, by class and the block that
    /// defined them. One is current only where that block dominates: elsewhere it
    /// is left over from an earlier trip round a loop.
    defined: HashMap<ClassId, Vec<(usize, Value)>>,
    params: HashMap<(BlockId, u32), (usize, Value)>,
    /// Written bytes that differ from what was there.
    memory: HashMap<u64, u8>,
    calls: Vec<Event>,
    /// Where each address pointed when it was last accessed.
    accessed: HashMap<ClassId, u64>,

    // One evaluation's state: valid until something is defined.
    known: HashMap<ClassId, Value>,
    hopeless: HashSet<ClassId>,
    open: HashSet<ClassId>,
    cut: bool,
    every_form: bool,
    budget: usize,
    /// The node that answered for a class last time.
    answered: HashMap<ClassId, usize>,
    wrong: Option<String>,
}

impl<'a> Run<'a> {
    fn new(shape: &'a Shape<'a>, seed: u64, first: bool) -> Self {
        Run {
            shape,
            seed,
            first,
            here: 0,
            defined: HashMap::default(),
            params: HashMap::default(),
            memory: HashMap::default(),
            calls: Vec::new(),
            accessed: HashMap::default(),
            known: HashMap::default(),
            hopeless: HashSet::default(),
            open: HashSet::default(),
            cut: false,
            every_form: true,
            budget: 0,
            answered: HashMap::default(),
            wrong: None,
        }
    }

    fn go(mut self) -> Result<Outcome, Stop> {
        let func = self.shape.func;
        let mut visits = vec![0usize; func.blocks.len()];
        // A later stage may enter a versioned loop's checks and remainder on
        // top of what the first run did.
        let limit = if self.first {
            MAX_BLOCKS
        } else {
            4 * MAX_BLOCKS + 1000
        };
        for _ in 0..limit {
            let block = &func.blocks[self.here];
            visits[self.here] += 1;
            self.every_form = visits[self.here] <= 3 || visits[self.here].is_multiple_of(16);
            for op in &block.ops {
                match op {
                    EffectfulOp::Load {
                        addr, ty, result, ..
                    } => {
                        let at = self.address(addr.class(), ty)?;
                        let bytes = ty.byte_size().expect("a loaded type has a size") as u64;
                        let raw = |from: u64, bytes: u64| {
                            (0..bytes).fold(0u128, |acc, i| {
                                acc | (self.byte(at + from + i) as u128) << (8 * i)
                            })
                        };
                        let value = match ty {
                            Type::V256 => Value::Halves([raw(0, 16), raw(16, 16)]),
                            _ => from_bits(raw(0, bytes), ty),
                        };
                        self.define(result.class(), value);
                    }
                    EffectfulOp::Store { addr, val, ty, .. } => {
                        let at = self.address(addr.class(), ty)?;
                        let v = self.need(val.class(), "a stored value")?;
                        let halves = match v {
                            Value::Halves(halves) => halves,
                            _ => [to_bits(&v), 0],
                        };
                        for i in 0..ty.byte_size().expect("a stored type has a size") as u64 {
                            let half = halves[(i / 16) as usize];
                            self.write(at + i, (half >> (8 * (i % 16))) as u8);
                        }
                        self.forget();
                    }
                    EffectfulOp::Sync {
                        op,
                        args,
                        ty,
                        result,
                        ..
                    } => self.sync(*op, args, ty, result.as_ref())?,
                    EffectfulOp::Call {
                        callee,
                        args,
                        ret_tys,
                        results,
                        ..
                    } => {
                        let mut vals = Vec::with_capacity(args.len());
                        for a in args {
                            vals.push(self.need(a.class(), "a call's argument")?);
                        }
                        let callee = match callee {
                            Callee::Symbol(name) | Callee::ThreadLocal(name) => {
                                symbol_address(name)
                            }
                            Callee::Value(address) => {
                                match self.need(address.class(), "the address a call goes to")? {
                                    Value::Int(address) => address,
                                    other => {
                                        let why = format!("a call to {other:?}");
                                        return Err(Stop::Wrong(why));
                                    }
                                }
                            }
                        };
                        self.call(callee, vals);
                        let n = self.calls.len();
                        for (i, (r, ty)) in results.iter().zip(ret_tys).enumerate() {
                            let h = digest(&(self.seed, "result", n, i));
                            self.define(r.class(), edge_value(h, ty));
                        }
                    }
                    EffectfulOp::Branch {
                        cond,
                        cc,
                        bb_true,
                        bb_false,
                        true_args,
                        false_args,
                        ..
                    } => {
                        let flags = self.need(cond.class(), "a branch's condition")?;
                        let taken = match test(&flags, *cc) {
                            Ok(Some(t)) => t,
                            Ok(None) => return Err(unjudged("a branch on flags nothing set")),
                            Err(e) => return Err(Stop::Wrong(e)),
                        };
                        if taken {
                            self.enter(*bb_true, true_args)?;
                        } else {
                            self.enter(*bb_false, false_args)?;
                        }
                    }
                    EffectfulOp::Jump { target, args } => self.enter(*target, args)?,
                    EffectfulOp::Switch { index, targets, .. } => {
                        let index = self.need(index.class(), "a switch's index")?;
                        let target = match index {
                            Value::Int(at) => targets.get(at as usize),
                            _ => None,
                        };
                        let Some(target) = target else {
                            let why = format!("a switch of {} to {index:?}", targets.len());
                            // Whoever built it says that this cannot be. A pass that made it
                            // possible shows in an input that was judged before.
                            return Err(unjudged(&why));
                        };
                        self.enter(*target, &TermArgs::default())?;
                    }
                    EffectfulOp::Ret { vals, .. } => {
                        let mut ret = Vec::with_capacity(vals.len());
                        for v in vals {
                            ret.push(self.need(v.class(), "the returned value")?);
                        }
                        let own = SLOT_REGION..PARAM_REGION;
                        return Ok(Outcome {
                            ret,
                            calls: self.calls,
                            memory: self
                                .memory
                                .into_iter()
                                .filter(|(a, _)| !own.contains(a))
                                .collect(),
                        });
                    }
                }
            }
        }
        Err(unjudged("it does not finish"))
    }

    /// Runs a volatile or atomic access. One thread runs here, so each does what
    /// the plain accesses it is made of would.
    fn sync(
        &mut self,
        op: SyncOp,
        args: &[EffOperand],
        ty: &Type,
        result: Option<&EffOperand>,
    ) -> Result<(), Stop> {
        match op {
            SyncOp::Asm(_) => return Err(unjudged("it runs machine code")),
            SyncOp::StackAllocate | SyncOp::StackSave | SyncOp::StackRestore => {
                return Err(unjudged("it allocates on the stack"));
            }
            _ => {}
        }
        let Some((addr, values)) = args.split_first() else {
            return Ok(());
        };
        let at = self.address(addr.class(), ty)?;
        let bytes = ty.byte_size().expect("an accessed type has a size") as u64;
        let mask = u128::MAX >> (128 - 8 * bytes);
        let mut operands = Vec::with_capacity(values.len());
        for v in values {
            operands.push(to_bits(&self.need(v.class(), "an atomic operand")?) & mask);
        }
        let old = (0..bytes).fold(0u128, |acc, i| acc | (self.byte(at + i) as u128) << (8 * i));
        let new = match op {
            SyncOp::Load
            | SyncOp::Fence
            | SyncOp::CompilerFence
            | SyncOp::StackAllocate
            | SyncOp::StackSave
            | SyncOp::StackRestore
            | SyncOp::Asm(_) => None,
            SyncOp::Store | SyncOp::AtomicStore | SyncOp::Exchange => Some(operands[0]),
            SyncOp::CompareExchange => (old == operands[0]).then(|| operands[1]),
            SyncOp::Fetch(op) | SyncOp::Update(op) => {
                let by = operands[0];
                let new = match op {
                    AluOp::Add => old.wrapping_add(by),
                    AluOp::Sub => old.wrapping_sub(by),
                    AluOp::And => old & by,
                    AluOp::Or => old | by,
                    AluOp::Xor => old ^ by,
                };
                Some(new & mask)
            }
        };
        if let Some(result) = result {
            self.define(result.class(), from_bits(old, ty));
        }
        if let Some(new) = new {
            for i in 0..bytes {
                self.write(at + i, (new >> (8 * i)) as u8);
            }
            self.forget();
        }
        Ok(())
    }

    /// Whether narrow signed arithmetic leading to `class` wraps, looking down
    /// to the block parameters it starts from.
    fn wraps(&mut self, class: ClassId) -> bool {
        let class = self.shape.egraph.find_immutable(class);
        let data = self.shape.egraph.class(class);
        let w = width_of(&data.ty);
        data.nodes.iter().any(|node| {
            let exact: fn(i128, i128) -> i128 = match node.op {
                Op::Pure(PureOp::Add) => |a, b| a + b,
                Op::Pure(PureOp::Sub) => |a, b| a - b,
                Op::Pure(PureOp::Mul) => |a, b| a * b,
                _ => return false,
            };
            if node.children.iter().any(|&c| self.wraps(c)) {
                return true;
            }
            let mut operand = |i: usize| match self.value(node.children[i]) {
                Ok(Some(Value::Int(x))) => Some(signed(x, w) as i128),
                _ => None,
            };
            match (operand(0), operand(1)) {
                (Some(a), Some(b)) => exact(a, b) != signed(exact(a, b) as u64, w) as i128,
                _ => false,
            }
        })
    }

    fn enter(&mut self, target: BlockId, args: &TermArgs) -> Result<(), Stop> {
        let mut vals = Vec::with_capacity(args.len());
        for (i, class) in args.class_ids().enumerate() {
            if self.first && self.shape.indexes.contains(&(target, i as u32)) && self.wraps(class) {
                return Err(unjudged("a signed index wraps"));
            }
            // An argument nothing reads may be undefined.
            vals.push(self.value(class)?.unwrap_or(Value::Poison));
        }
        self.here = self.shape.index[&target];
        for list in self.defined.values_mut() {
            list.retain(|(b, _)| *b != self.here);
        }
        for (i, v) in vals.into_iter().enumerate() {
            self.params.insert((target, i as u32), (self.here, v));
        }
        self.forget();
        Ok(())
    }

    fn define(&mut self, class: ClassId, v: Value) {
        let class = self.shape.egraph.find_immutable(class);
        let list = self.defined.entry(class).or_default();
        list.retain(|(b, _)| *b != self.here);
        list.push((self.here, v));
        self.forget();
    }

    fn forget(&mut self) {
        self.known.clear();
        self.hopeless.clear();
    }

    fn call(&mut self, callee: u64, args: Vec<Value>) {
        // Everything outside the stack, and the slots it was handed.
        let mut handed: Vec<(u64, u64)> = args
            .iter()
            .filter_map(|a| match a {
                Value::Int(x) => self.shape.slot_holding(*x),
                _ => None,
            })
            .collect();
        handed.sort_unstable();
        handed.dedup();
        let own = SLOT_REGION..PARAM_REGION;
        let mut seen: Vec<(u64, u8)> = self
            .memory
            .iter()
            .filter(|(a, _)| {
                !own.contains(a) || handed.iter().any(|(b, size)| (*b..b + size).contains(a))
            })
            .map(|(a, b)| (*a, *b))
            .collect();
        seen.sort_unstable();
        let n = self.calls.len();
        // The callee writes through every pointer it was given.
        for a in &args {
            let Value::Int(at) = a else { continue };
            let end = match self.shape.slot_holding(*at) {
                Some((base, size)) => base + size,
                None if (PARAM_REGION..REGION_END).contains(at) => at + 8,
                None => continue,
            };
            for i in 0..8.min(end - at) {
                let b = untouched(digest(&(self.seed, "callee", n)), at + i);
                self.write(at + i, b);
            }
        }
        self.calls.push(Event {
            callee,
            args,
            memory: digest(&seen),
        });
    }

    fn byte(&self, addr: u64) -> u8 {
        self.memory
            .get(&addr)
            .copied()
            .unwrap_or_else(|| untouched(self.seed, addr))
    }

    fn write(&mut self, addr: u64, b: u8) {
        if b == untouched(self.seed, addr) {
            self.memory.remove(&addr);
        } else {
            self.memory.insert(addr, b);
        }
    }

    fn address(&mut self, class: ClassId, ty: &Type) -> Result<u64, Stop> {
        let Value::Int(at) = self.need(class, "an address")? else {
            return Err(Stop::Wrong("an address is not an integer".into()));
        };
        let size = ty.byte_size().expect("an accessed type has a size") as u64;
        let last = at.wrapping_add(size - 1);
        let ours = match self.shape.slot_holding(at) {
            Some((base, size)) => last < base + size,
            None => (PARAM_REGION..REGION_END).contains(&at) && last < REGION_END,
        };
        if !ours {
            return Err(unjudged(&format!("it accesses {at:#x}, which is nobody's")));
        }
        // `compile::lsr` takes an object to hold fewer elements than that.
        let class = self.shape.egraph.find_immutable(class);
        let before = self.accessed.insert(class, at).unwrap_or(at);
        if self.first && at.abs_diff(before) >= size << 31 {
            return Err(unjudged("two accesses in a row no index can span"));
        }
        Ok(at)
    }

    fn need(&mut self, class: ClassId, what: &str) -> Result<Value, Stop> {
        match self.value(class)? {
            None => Err(Stop::Wrong(format!(
                "{what} ({class:?}) has no form whose operands are all defined here"
            ))),
            // Only the first run may meet one and carry on without a verdict.
            Some(Value::Poison) if self.first => {
                Err(unjudged(&format!("{what} ({class:?}) is undefined")))
            }
            Some(Value::Poison) => {
                let why = self.undefined_in(class);
                Err(unjudged(&format!("{what} ({class:?}) is undefined: {why}")))
            }
            Some(v) => Ok(v),
        }
    }

    /// The classes that make `class` undefined, from it down to the first whose
    /// operands are all defined, each with its forms.
    fn undefined_in(&mut self, class: ClassId) -> String {
        let mut chain = Vec::new();
        let mut at = Some(self.shape.egraph.find_immutable(class));
        while let Some(c) = at.take() {
            let nodes = &self.shape.egraph.class(c).nodes;
            let forms: Vec<String> = nodes
                .iter()
                .map(|n| format!("{:?}{:?}", n.op, n.children))
                .collect();
            chain.push(format!("{c:?} = {}", forms.join(" | ")));
            if chain.len() < 8 {
                at = nodes
                    .iter()
                    .flat_map(|n| n.children.iter())
                    .map(|&c| self.shape.egraph.find_immutable(c))
                    .find(|c| matches!(self.known.get(c), Some(Value::Poison)));
            }
        }
        chain.join("; ")
    }

    fn value(&mut self, class: ClassId) -> Result<Option<Value>, Stop> {
        self.budget = MAX_NODES;
        self.cut = false;
        self.open.clear();
        let v = self.eval(class);
        match self.wrong.take() {
            Some(e) => Err(Stop::Wrong(e)),
            None => Ok(v),
        }
    }

    /// The value of a class, or `None` when no node of it has all its operands.
    fn eval(&mut self, class: ClassId) -> Option<Value> {
        let class = self.shape.egraph.find_immutable(class);
        if let Some(v) = self.known.get(&class) {
            return Some(v.clone());
        }
        if self.hopeless.contains(&class) || self.wrong.is_some() {
            return None;
        }
        if self.budget == 0 {
            self.fill(class);
            return self.known.get(&class).cloned();
        }
        if !self.open.insert(class) {
            self.cut = true;
            return None;
        }
        let outer_cut = std::mem::replace(&mut self.cut, false);
        let egraph = self.shape.egraph;
        let data = egraph.class(class);

        self.take_current(class);

        // An undefined form settles nothing: another may define the value.
        let settled = |run: &Self| {
            run.known
                .get(&class)
                .is_some_and(|v| !matches!(v, Value::Poison))
        };
        let done = |run: &Self| !run.every_form && settled(run);
        if !done(self)
            && let Some(&i) = self.answered.get(&class)
        {
            self.node(class, i);
        }
        for i in 0..data.nodes.len() {
            if done(self) || self.wrong.is_some() {
                break;
            }
            if self.budget == 0 {
                if !settled(self) {
                    self.fill(class);
                }
                break;
            }
            self.budget -= 1;
            self.node(class, i);
        }

        self.open.remove(&class);
        let v = self.known.get(&class).cloned();
        if v.is_none() && !self.cut {
            self.hopeless.insert(class);
        }
        // A class with a value was not held back by the cycle it met.
        self.cut = outer_cut || (v.is_none() && self.cut);
        v
    }

    /// Gives `class` and what it is computed from a value each, from the first node whose
    /// operands all have one, and marks the rest hopeless.
    ///
    /// Each node is tried once, where the search in [`Self::eval`] comes back to the
    /// classes of a cycle on every way through it.
    fn fill(&mut self, class: ClassId) {
        let egraph = self.shape.egraph;
        let mut reached = HashSet::default();
        let mut work = vec![class];
        // The nodes that read each class, and how many classes each still waits for.
        let mut readers: HashMap<ClassId, Vec<(ClassId, usize)>> = HashMap::default();
        let mut waits: HashMap<(ClassId, usize), usize> = HashMap::default();
        let mut ready = Vec::new();
        while let Some(c) = work.pop() {
            if !reached.insert(c) {
                continue;
            }
            for (i, node) in egraph.class(c).nodes.iter().enumerate() {
                let operands = node.children.iter().filter(|&&k| k != ClassId::NONE);
                let mut missing: Vec<ClassId> = operands
                    .map(|&k| egraph.find_immutable(k))
                    .filter(|k| !self.known.contains_key(k))
                    .collect();
                missing.sort_unstable();
                missing.dedup();
                if missing.is_empty() {
                    ready.push((c, i));
                }
                waits.insert((c, i), missing.len());
                for k in missing {
                    readers.entry(k).or_default().push((c, i));
                    work.push(k);
                }
            }
        }
        let mut found = Vec::new();
        for &c in &reached {
            if self.take_current(c) {
                found.push(c);
            }
        }
        loop {
            while let Some(c) = found.pop() {
                for reader in readers.remove(&c).unwrap_or_default() {
                    let left = waits.get_mut(&reader).expect("counted above");
                    *left -= 1;
                    if *left == 0 {
                        ready.push(reader);
                    }
                }
            }
            let Some((c, i)) = ready.pop() else {
                break;
            };
            if self.known.contains_key(&c) || self.wrong.is_some() {
                continue;
            }
            self.node(c, i);
            if self.known.contains_key(&c) {
                found.push(c);
            }
        }
        let without = reached.iter().filter(|c| !self.known.contains_key(c));
        self.hopeless.extend(without);
    }

    /// Takes the value an operation of the CFG gave `class`, where one did on the way
    /// here. Returns whether the class has a value now.
    fn take_current(&mut self, class: ClassId) -> bool {
        let given: Vec<Value> = self
            .defined
            .get(&class)
            .into_iter()
            .flatten()
            .filter(|(b, _)| self.shape.dom.dominates(*b, self.here))
            .map(|(_, v)| v.clone())
            .collect();
        for v in given {
            self.agree(class, None, v);
        }
        self.known.contains_key(&class)
    }

    /// Evaluate one node of a class and hold it to the others.
    fn node(&mut self, class: ClassId, i: usize) {
        let egraph = self.shape.egraph;
        let node = &egraph.class(class).nodes[i];
        let v = match &node.op {
            Op::Pure(PureOp::Param(p, _)) => Some(self.shape.param(*p as usize, self.seed)),
            Op::Pure(PureOp::BlockParam(b, p, _)) => self
                .params
                .get(&(*b, *p))
                .filter(|(at, _)| self.shape.dom.dominates(*at, self.here))
                .map(|(_, v)| v.clone()),
            // Defined where the instruction runs.
            Op::Pseudo(
                PseudoOp::LoadResult(..) | PseudoOp::CallResult(..) | PseudoOp::SecondResult(..),
            ) => None,
            Op::Pseudo(PseudoOp::StackAddr(slot)) => Some(Value::Int(self.shape.slot_base(*slot))),
            Op::Pseudo(PseudoOp::GlobalAddr(name, _) | PseudoOp::ThreadLocalAddr(name, _)) => {
                Some(Value::Int(symbol_address(name)))
            }
            op => {
                let mut vals = Vec::with_capacity(node.children.len());
                let mut widths = Vec::with_capacity(node.children.len());
                for &c in &node.children {
                    if c == ClassId::NONE {
                        continue;
                    }
                    let Some(v) = self.eval(c) else { return };
                    vals.push(v);
                    widths.push(width_of(&egraph.class(c).ty));
                }
                match apply(op, &vals, &widths, &egraph.class(class).ty) {
                    Ok(v) => v,
                    Err(e) => {
                        self.wrong = Some(format!("{op:?} in {class:?}: {e}"));
                        return;
                    }
                }
            }
        };
        if let Some(v) = v {
            if !self.known.contains_key(&class) && v != Value::Poison {
                self.answered.insert(class, i);
            }
            self.agree(class, Some(i), v);
        }
    }

    /// Hold `v` to what the class is known to be. It comes from the class's node
    /// `form`, or from the instruction that defined it.
    fn agree(&mut self, class: ClassId, form: Option<usize>, v: Value) {
        let merged = match self.known.get(&class) {
            None => v,
            Some(old) => match merge(old, &v) {
                Some(m) => m,
                None => {
                    let nodes: Vec<String> = self
                        .shape
                        .egraph
                        .class(class)
                        .nodes
                        .iter()
                        .map(|n| format!("{:?}{:?}", n.op, n.children))
                        .collect();
                    let form = form.map_or("what an instruction defined", |i| &nodes[i]);
                    self.wrong = Some(format!(
                        "{class:?} holds forms that are not equal: {form} is {}, others are {}\n  \
                         its forms: {}",
                        show(&v),
                        show(old),
                        nodes.join(", ")
                    ));
                    return;
                }
            },
        };
        self.known.insert(class, merged);
    }
}

fn unjudged(why: &str) -> Stop {
    Stop::Unjudged(why.to_string())
}

/// Two forms of one value as one, or `None` when they contradict each other. A
/// form may define what another leaves undefined.
fn merge(a: &Value, b: &Value) -> Option<Value> {
    Some(match (a, b) {
        (Value::Poison, x) | (x, Value::Poison) => x.clone(),
        (Value::Flags(x), Value::Flags(y)) => {
            let mut all = x.clone();
            all.extend(y.iter().filter(|f| !x.contains(f)));
            Value::Flags(all)
        }
        (Value::Pair(a0, a1), Value::Pair(b0, b1)) => {
            Value::Pair(Box::new(merge(a0, b0)?), Box::new(merge(a1, b1)?))
        }
        _ if a == b => a.clone(),
        _ => return None,
    })
}

// ── What each operation computes ─────────────────────────────────────────────

fn mask(v: u64, width: u32) -> u64 {
    if width >= 64 {
        v
    } else {
        v & ((1 << width) - 1)
    }
}

fn signed(v: u64, width: u32) -> i64 {
    let up = 64 - width;
    ((v << up) as i64) >> up
}

fn width_of(ty: &Type) -> u32 {
    match ty {
        Type::Pair(first, _) => width_of(first),
        Type::Flags => 0,
        _ => ty.bit_width(),
    }
}

fn from_bits(raw: u128, ty: &Type) -> Value {
    match ty {
        Type::F32 => Value::F32(raw as u32),
        Type::F64 => Value::F64(raw as u64),
        Type::V128 => Value::Vec(raw),
        _ => Value::Int(raw as u64),
    }
}

fn to_bits(v: &Value) -> u128 {
    match v {
        Value::Int(x) | Value::F64(x) => *x as u128,
        Value::F32(x) => *x as u128,
        Value::Vec(x) => *x,
        Value::Halves(_) => unreachable!("a V256 has more than 128 bits"),
        Value::Flags(_) | Value::Pair(..) | Value::Poison => 0,
    }
}

/// The result of arithmetic, where every NaN is one NaN: which operand's payload survives
/// depends on an operand order the IR does not fix. A constant and a `Bitcast` keep their bits.
fn f64_value(x: f64) -> Value {
    Value::F64(if x.is_nan() { f64::NAN } else { x }.to_bits())
}

fn f32_value(x: f32) -> Value {
    Value::F32(if x.is_nan() { f32::NAN } else { x }.to_bits())
}

/// Whether `cc` holds: `None` when a flag it reads was never set.
fn test(flags: &Value, cc: CondCode) -> Result<Option<bool>, String> {
    let Value::Flags(forms) = flags else {
        return Ok(None);
    };
    let mut answer = None;
    for f in forms {
        let Some(holds) = holds(f, cc) else { continue };
        if answer.is_some_and(|a| a != holds) {
            return Err(format!(
                "forms of one comparison disagree on {cc:?}: {forms:?}"
            ));
        }
        answer = Some(holds);
    }
    Ok(answer)
}

fn holds(f: &Flags, cc: CondCode) -> Option<bool> {
    Some(match cc {
        CondCode::Eq => f.zf?,
        CondCode::Ne => !f.zf?,
        CondCode::Slt => f.sf? != f.of?,
        CondCode::Sge => f.sf? == f.of?,
        CondCode::Sle => f.zf? || f.sf? != f.of?,
        CondCode::Sgt => !f.zf? && f.sf? == f.of?,
        CondCode::Ult => f.cf?,
        CondCode::Uge => !f.cf?,
        CondCode::Ule => f.cf? || f.zf?,
        CondCode::Ugt => !f.cf? && !f.zf?,
        CondCode::Parity => f.pf?,
        CondCode::NotParity => !f.pf?,
        CondCode::Overflow => f.of?,
        CondCode::NoOverflow => !f.of?,
        CondCode::OrdEq => f.zf? && !f.pf?,
        CondCode::UnordNe => !f.zf? || f.pf?,
    })
}

fn result_flags(r: u64, w: u32, cf: Option<bool>, of: Option<bool>) -> Flags {
    Flags {
        cf,
        of,
        zf: Some(r == 0),
        sf: Some(r >> (w - 1) & 1 == 1),
        pf: Some((r as u8).count_ones().is_multiple_of(2)),
    }
}

fn add_flags(a: u64, b: u64, w: u32) -> (u64, Flags) {
    let r = mask(a.wrapping_add(b), w);
    let of = (a ^ r) & (b ^ r) & (1 << (w - 1)) != 0;
    (r, result_flags(r, w, Some(r < a), Some(of)))
}

fn sub_flags(a: u64, b: u64, w: u32) -> (u64, Flags) {
    let r = mask(a.wrapping_sub(b), w);
    let of = (a ^ b) & (a ^ r) & (1 << (w - 1)) != 0;
    (r, result_flags(r, w, Some(a < b), Some(of)))
}

fn multiply_flags(a: u64, b: u64, w: u32) -> (u64, Flags) {
    let r = mask(a.wrapping_mul(b), w);
    let lost = signed(a, w) as i128 * signed(b, w) as i128 != signed(r, w) as i128;
    let flags = Flags {
        cf: Some(lost),
        of: Some(lost),
        ..Flags::default()
    };
    (r, flags)
}

fn float_flags(a: f64, b: f64) -> Value {
    let (zf, pf, cf) = match a.partial_cmp(&b) {
        None => (true, true, true),
        Some(o) => (o.is_eq(), false, o.is_lt()),
    };
    Value::Flags(vec![Flags {
        cf: Some(cf),
        zf: Some(zf),
        sf: Some(false),
        of: Some(false),
        pf: Some(pf),
    }])
}

/// The low and the high half of a 128-bit product.
fn wide_product(a: u64, b: u64, signed: bool) -> (u64, u64) {
    let product = if signed {
        (i128::from(a as i64) * i128::from(b as i64)) as u128
    } else {
        u128::from(a) * u128::from(b)
    };
    (product as u64, (product >> 64) as u64)
}

fn divide(a: u64, b: u64, w: u32, is_signed: bool) -> Option<(u64, u64)> {
    if b == 0 {
        return None;
    }
    if !is_signed {
        return Some((a / b, a % b));
    }
    let (x, y) = (signed(a, w), signed(b, w));
    if x == signed(1 << (w - 1), w) && y == -1 {
        return None;
    }
    Some((mask((x / y) as u64, w), mask((x % y) as u64, w)))
}

fn lanes_of(v: u128, l: Lanes) -> Vec<u64> {
    let bits = l.lane_bits();
    (0..l.count())
        .map(|i| mask((v >> (i * bits)) as u64, bits))
        .collect()
}

fn from_lanes(lanes: impl IntoIterator<Item = u64>, l: Lanes) -> Value {
    let bits = l.lane_bits();
    Value::Vec(lanes.into_iter().enumerate().fold(0, |acc, (i, x)| {
        acc | (mask(x, bits) as u128) << (i as u32 * bits)
    }))
}

fn each(a: u128, l: Lanes, f: impl Fn(u64) -> u64) -> Value {
    from_lanes(lanes_of(a, l).into_iter().map(f), l)
}

fn pairwise(a: u128, b: u128, l: Lanes, f: impl Fn(u64, u64) -> u64) -> Value {
    from_lanes(
        lanes_of(a, l)
            .into_iter()
            .zip(lanes_of(b, l))
            .map(|(x, y)| f(x, y)),
        l,
    )
}

/// All ones in each lane where `holds` of the two signed values, else zero.
fn lane_mask(a: u128, b: u128, l: Lanes, holds: impl Fn(i64, i64) -> bool) -> Value {
    let bits = l.lane_bits();
    pairwise(a, b, l, |x, y| {
        if holds(signed(x, bits), signed(y, bits)) {
            u64::MAX
        } else {
            0
        }
    })
}

/// A float operation on each pair of lanes. A smaller or a larger one is an operand as it
/// is, whichever NaN that may be, and arithmetic makes a new value.
fn float_lanes(a: u128, b: u128, l: FloatLanes, op: FloatOp) -> Value {
    let less = |x, y| float_holds(x, y, l, FloatCmp::Lt);
    pairwise(a, b, l.lanes(), |x, y| {
        let arithmetic = match op {
            FloatOp::Add => PureOp::Fadd,
            FloatOp::Sub => PureOp::Fsub,
            FloatOp::Mul => PureOp::Fmul,
            FloatOp::Div => PureOp::Fdiv,
            FloatOp::Min => return if less(x, y) { x } else { y },
            FloatOp::Max => return if less(y, x) { x } else { y },
        };
        let operands = [x, y].map(|v| match l {
            FloatLanes::F32x4 => Value::F32(v as u32),
            FloatLanes::F64x2 => Value::F64(v),
        });
        match float_op(&arithmetic, &operands) {
            Some(Value::F32(r)) => u64::from(r),
            Some(Value::F64(r)) => r,
            other => unreachable!("two floats give a float, not {other:?}"),
        }
    })
}

/// Whether the comparison holds of the bits of two floats.
fn float_holds(x: u64, y: u64, l: FloatLanes, cmp: FloatCmp) -> bool {
    let value = |v: u64| match l {
        FloatLanes::F32x4 => f64::from(f32::from_bits(v as u32)),
        FloatLanes::F64x2 => f64::from_bits(v),
    };
    let (x, y) = (value(x), value(y));
    match cmp {
        FloatCmp::Eq => x == y,
        FloatCmp::Lt => x < y,
        FloatCmp::Le => x <= y,
        FloatCmp::Unordered => x.is_nan() || y.is_nan(),
    }
}

/// All ones in each lane where the comparison holds, else zero.
fn float_mask(a: u128, b: u128, l: FloatLanes, cmp: FloatCmp) -> Value {
    pairwise(a, b, l.lanes(), |x, y| {
        if float_holds(x, y, l, cmp) {
            u64::MAX
        } else {
            0
        }
    })
}

fn interleave(a: u128, b: u128, l: Lanes, high: bool) -> Value {
    let half = l.count() as usize / 2;
    let skip = if high { half } else { 0 };
    let (a, b) = (lanes_of(a, l), lanes_of(b, l));
    from_lanes((skip..skip + half).flat_map(|i| [a[i], b[i]]), l)
}

fn shift_lanes(a: u128, l: Lanes, by: u8, how: &PureOp) -> Value {
    let (w, by) = (l.lane_bits(), by as u32);
    each(a, l, |x| match how {
        PureOp::Sar => (signed(x, w) >> by.min(w - 1)) as u64,
        _ if by >= w => 0,
        PureOp::Shl => x << by,
        _ => x >> by,
    })
}

fn pick_dwords(a: u128, b: u128, imm: u8) -> Value {
    let (a, b) = (lanes_of(a, Lanes::I32x4), lanes_of(b, Lanes::I32x4));
    let at = |i: u32| (imm >> (2 * i) & 3) as usize;
    from_lanes([a[at(0)], a[at(1)], b[at(2)], b[at(3)]], Lanes::I32x4)
}

/// The sum of absolute byte differences of each half.
fn sum_bytes(a: u128, b: u128) -> Value {
    let (a, b) = (lanes_of(a, Lanes::I8x16), lanes_of(b, Lanes::I8x16));
    let half = |r: std::ops::Range<usize>| r.map(|i| a[i].abs_diff(b[i])).sum::<u64>();
    from_lanes([half(0..8), half(8..16)], Lanes::I64x2)
}

fn multiply_add_words(a: u128, b: u128) -> Value {
    let (a, b) = (lanes_of(a, Lanes::I16x8), lanes_of(b, Lanes::I16x8));
    let product = |i: usize| signed(a[i], 16) * signed(b[i], 16);
    from_lanes(
        (0..4).map(|i| (product(2 * i) + product(2 * i + 1)) as u64),
        Lanes::I32x4,
    )
}

fn multiply_even_dwords(a: u128, b: u128) -> Value {
    pairwise(a, b, Lanes::I64x2, |x, y| mask(x, 32) * mask(y, 32))
}

/// What `op` computes from its operands' values and widths. `Ok(None)` is an
/// operation this does not model, `Err` two forms of an operand that disagree
/// where this reads it.
fn apply(op: &Op, args: &[Value], widths: &[u32], ty: &Type) -> Result<Option<Value>, String> {
    // The one kind of operation that may ignore an undefined operand.
    if let Op::Pure(PureOp::Select(cc)) | Op::Mach(MachOp::X86Cmov(cc)) = op {
        return Ok(Some(match test(&args[0], *cc)? {
            Some(true) => args[1].clone(),
            Some(false) => args[2].clone(),
            None => Value::Poison,
        }));
    }
    if args.contains(&Value::Poison) {
        return Ok(Some(Value::Poison));
    }
    Ok(match op {
        Op::Mach(MachOp::X86Setcc(cc)) => {
            Some(test(&args[0], *cc)?.map_or(Value::Poison, |b| Value::Int(b as u64)))
        }
        Op::Mach(MachOp::X86SbbSelf(t)) => {
            Some(test(&args[0], CondCode::Ult)?.map_or(Value::Poison, |b| {
                Value::Int(if b { mask(u64::MAX, t.bit_width()) } else { 0 })
            }))
        }
        Op::Pure(PureOp::AddCarry) | Op::Mach(MachOp::X86Adc) => {
            with_carry(op, args, int(args, 2), u64::wrapping_add, ty)?
        }
        Op::Pure(PureOp::SubBorrow) | Op::Mach(MachOp::X86Sbb) => {
            with_carry(op, args, int(args, 2), u64::wrapping_sub, ty)?
        }
        Op::Mach(MachOp::X86AdcI(imm)) => with_carry(
            op,
            args,
            Some(i64::from(*imm) as u64),
            u64::wrapping_add,
            ty,
        )?,
        Op::Mach(MachOp::X86SbbI(imm)) => with_carry(
            op,
            args,
            Some(i64::from(*imm) as u64),
            u64::wrapping_sub,
            ty,
        )?,
        Op::Pure(op) => pure(op, args, widths, ty),
        Op::Mach(op) => mach(op, args, widths, ty),
        Op::Pseudo(_) => None,
    })
}

/// `args[1]` and `by`, added or subtracted by `how`, and then the carry of the flags in
/// `args[0]`. A machine form gives a pair, whose flags are more than this models.
fn with_carry(
    op: &Op,
    args: &[Value],
    by: Option<u64>,
    how: fn(u64, u64) -> u64,
    ty: &Type,
) -> Result<Option<Value>, String> {
    let Some(carry) = test(&args[0], CondCode::Ult)? else {
        return Ok(Some(Value::Poison));
    };
    let Some((a, by)) = int(args, 1).zip(by) else {
        return Ok(None);
    };
    let (ty, is_pair) = match ty {
        Type::Pair(value, _) => (&**value, true),
        ty => (ty, false),
    };
    debug_assert_eq!(is_pair, matches!(op, Op::Mach(_)));
    let value = Value::Int(mask(how(how(a, by), u64::from(carry)), ty.bit_width()));
    Ok(Some(if is_pair {
        let flags = Value::Flags(vec![Flags::default()]);
        Value::Pair(Box::new(value), Box::new(flags))
    } else {
        value
    }))
}

/// The low `w` bits of `x`, whose bytes trade places.
fn swap_bytes(x: u64, w: u32) -> u64 {
    x.swap_bytes() >> (64 - w)
}

fn rotate_left(x: u64, by: u64, w: u32) -> u64 {
    let by = (by % u64::from(w)) as u32;
    if by == 0 {
        x
    } else {
        mask(x << by | x >> (w - by), w)
    }
}

fn int(args: &[Value], i: usize) -> Option<u64> {
    match args.get(i) {
        Some(Value::Int(x)) => Some(*x),
        _ => None,
    }
}

/// What a vector instruction reads above a scalar float, so that one whose answer
/// depends on it is seen to be wrong.
const ABOVE_A_SCALAR: u128 = 0xA5A5_5A5A_C3C3_3C3C;

fn vector(args: &[Value], i: usize) -> Option<u128> {
    match args.get(i) {
        Some(Value::Vec(x)) => Some(*x),
        // A scalar's register holds nothing in particular above it.
        Some(Value::F32(x)) => Some(ABOVE_A_SCALAR << 32 | u128::from(*x)),
        Some(Value::F64(x)) => Some(ABOVE_A_SCALAR << 64 | u128::from(*x)),
        _ => None,
    }
}

fn address_sum(args: &[Value], scale: u8, disp: i32, ty: &Type) -> Option<Value> {
    let index = if args.len() > 1 { int(args, 1)? } else { 0 };
    let sum = int(args, 0)?
        .wrapping_add(index.wrapping_mul(scale as u64))
        .wrapping_add(disp as i64 as u64);
    Some(Value::Int(mask(sum, width_of(ty))))
}

/// [`PureOp::BitScan`], which is 0 where it can be anything.
fn bit_scan(end: BitEnd, x: u64) -> u64 {
    match end {
        BitEnd::Low => u64::from(x.trailing_zeros()) % 64,
        BitEnd::High => u64::from(x.checked_ilog2().unwrap_or(0)),
    }
}

fn float_op(op: &PureOp, args: &[Value]) -> Option<Value> {
    fn run<T: Copy>(
        op: &PureOp,
        a: T,
        b: T,
        ops: [fn(T, T) -> T; 4],
        sqrt: fn(T) -> T,
    ) -> Option<T> {
        Some(match op {
            PureOp::Fadd => ops[0](a, b),
            PureOp::Fsub => ops[1](a, b),
            PureOp::Fmul => ops[2](a, b),
            PureOp::Fdiv => ops[3](a, b),
            PureOp::Fsqrt => sqrt(a),
            _ => return None,
        })
    }
    match (args.first()?, args.last()?) {
        (Value::F64(a), Value::F64(b)) => run(
            op,
            f64::from_bits(*a),
            f64::from_bits(*b),
            [|a, b| a + b, |a, b| a - b, |a, b| a * b, |a, b| a / b],
            f64::sqrt,
        )
        .map(f64_value),
        (Value::F32(a), Value::F32(b)) => run(
            op,
            f32::from_bits(*a),
            f32::from_bits(*b),
            [|a, b| a + b, |a, b| a - b, |a, b| a * b, |a, b| a / b],
            f32::sqrt,
        )
        .map(f32_value),
        _ => None,
    }
}

fn compare_floats(args: &[Value]) -> Option<Value> {
    match (args.first()?, args.get(1)?) {
        (Value::F64(a), Value::F64(b)) => Some(float_flags(f64::from_bits(*a), f64::from_bits(*b))),
        (Value::F32(a), Value::F32(b)) => Some(float_flags(
            f32::from_bits(*a) as f64,
            f32::from_bits(*b) as f64,
        )),
        _ => None,
    }
}

fn int_to_float(x: i64, to: &Type) -> Value {
    if *to == Type::F32 {
        f32_value(x as f32)
    } else {
        f64_value(x as f64)
    }
}

/// The low signed 32-bit lanes of `v`, as many as `to` has, as floats.
fn ints_to_floats(v: u128, to: FloatLanes) -> Value {
    let ints = lanes_of(v, Lanes::I32x4).into_iter();
    let floats = ints
        .take(to.lanes().count() as usize)
        .map(|x| to_bits(&int_to_float(signed(x, 32), &to.lane_type())) as u64);
    from_lanes(floats, to.lanes())
}

fn float_to_int(arg: &Value, to: &Type) -> Option<Value> {
    let x = match arg {
        Value::F64(a) => f64::from_bits(*a),
        Value::F32(a) => f32::from_bits(*a) as f64,
        _ => return None,
    }
    .trunc();
    let w = to.bit_width();
    let limit = 2f64.powi(w as i32 - 1);
    // False for a NaN.
    if x >= -limit && x < limit {
        Some(Value::Int(mask(x as i64 as u64, w)))
    } else {
        Some(Value::Poison)
    }
}

fn convert_float(arg: &Value) -> Option<Value> {
    match arg {
        Value::F32(a) => Some(f64_value(f32::from_bits(*a) as f64)),
        Value::F64(a) => Some(f32_value(f64::from_bits(*a) as f32)),
        _ => None,
    }
}

fn pure(op: &PureOp, args: &[Value], widths: &[u32], ty: &Type) -> Option<Value> {
    let w = widths.first().copied().unwrap_or(0);
    let binary =
        |f: &dyn Fn(u64, u64) -> u64| Some(Value::Int(mask(f(int(args, 0)?, int(args, 1)?), w)));
    let shift = |f: &dyn Fn(u64, u32) -> u64| {
        let (a, by) = (int(args, 0)?, int(args, 1)?);
        Some(if by >= w as u64 {
            Value::Poison
        } else {
            Value::Int(mask(f(a, by as u32), w))
        })
    };
    let division = |is_signed: bool, remainder: bool| {
        Some(match divide(int(args, 0)?, int(args, 1)?, w, is_signed) {
            Some((q, r)) => Value::Int(if remainder { r } else { q }),
            None => Value::Poison,
        })
    };
    match op {
        PureOp::Iconst(v, t) => Some(Value::Int(mask(*v as u64, t.bit_width()))),
        PureOp::Fconst(bits, Type::F32) => Some(Value::F32(*bits as u32)),
        PureOp::Fconst(bits, _) => Some(Value::F64(*bits)),
        PureOp::Add => binary(&u64::wrapping_add),
        PureOp::Sub => binary(&u64::wrapping_sub),
        PureOp::Mul => binary(&u64::wrapping_mul),
        PureOp::And => binary(&|a, b| a & b),
        PureOp::Or => binary(&|a, b| a | b),
        PureOp::Xor => binary(&|a, b| a ^ b),
        PureOp::UDiv => division(false, false),
        PureOp::SDiv => division(true, false),
        PureOp::URem => division(false, true),
        PureOp::SRem => division(true, true),
        PureOp::Shl => shift(&|a, by| a << by),
        PureOp::Shr => shift(&|a, by| a >> by),
        PureOp::Sar => shift(&|a, by| (signed(a, w) >> by) as u64),
        PureOp::Sext(t) => Some(Value::Int(mask(
            signed(int(args, 0)?, w) as u64,
            t.bit_width(),
        ))),
        PureOp::Zext(_) => Some(Value::Int(int(args, 0)?)),
        PureOp::Trunc(t) => Some(Value::Int(mask(int(args, 0)?, t.bit_width()))),
        PureOp::Bitcast(t) => Some(from_bits(to_bits(&args[0]), t)),
        PureOp::Icmp(_) => Some(Value::Flags(vec![
            sub_flags(int(args, 0)?, int(args, 1)?, w).1,
        ])),
        PureOp::Fcmp(_) => compare_floats(args),
        PureOp::IntToFloat(t) => Some(int_to_float(signed(int(args, 0)?, w), t)),
        PureOp::FloatToInt(t) => float_to_int(&args[0], t),
        PureOp::FloatExt | PureOp::FloatTrunc => convert_float(&args[0]),
        PureOp::Fadd | PureOp::Fsub | PureOp::Fmul | PureOp::Fdiv | PureOp::Fsqrt => {
            float_op(op, args)
        }
        PureOp::Proj0 | PureOp::Proj1 => match &args[0] {
            Value::Pair(a, b) => Some(if *op == PureOp::Proj0 { a } else { b }.as_ref().clone()),
            _ => None,
        },
        PureOp::Addr { scale, disp } => address_sum(args, *scale, *disp, ty),
        PureOp::Vec(v) => lanewise(v, args),
        PureOp::CountOnes => Some(Value::Int(u64::from(int(args, 0)?.count_ones()))),
        PureOp::BitScan(end) => Some(Value::Int(bit_scan(*end, int(args, 0)?))),
        PureOp::MulHi { signed } => {
            let (_, high) = wide_product(int(args, 0)?, int(args, 1)?, *signed);
            Some(Value::Int(high))
        }
        PureOp::MulLow { signed } => {
            let (low, _) = wide_product(int(args, 0)?, int(args, 1)?, *signed);
            Some(Value::Int(low))
        }
        PureOp::ByteSwap => Some(Value::Int(swap_bytes(int(args, 0)?, w))),
        PureOp::Rotl => Some(Value::Int(rotate_left(int(args, 0)?, int(args, 1)?, w))),
        PureOp::ArithFlags(op) => {
            let (a, b) = (int(args, 0)?, int(args, 1)?);
            let flags = match op {
                Arith::Add => add_flags(a, b, w).1,
                Arith::Sub => sub_flags(a, b, w).1,
                Arith::Mul => multiply_flags(a, b, w).1,
            };
            Some(Value::Flags(vec![flags]))
        }
        PureOp::Lookup(table) => table.entry(int(args, 1)?).map(Value::Int),
        // `apply` reads the flags of these.
        PureOp::AddCarry | PureOp::SubBorrow => None,
        PureOp::Param(..) | PureOp::BlockParam(..) | PureOp::Select(_) => None,
    }
}

/// `f` of the lower halves of `args` and of the upper ones, where they have halves.
fn by_halves(args: &[Value], f: impl Fn(&[Value]) -> Option<Value>) -> Option<Value> {
    let half = |i: usize| {
        let halves = args.iter().map(|a| match a {
            Value::Halves(halves) => Some(Value::Vec(halves[i])),
            _ => None,
        });
        vector(&[f(&halves.collect::<Option<Vec<_>>>()?)?], 0)
    };
    Some(Value::Halves([half(0)?, half(1)?]))
}

fn halves(args: &[Value]) -> Option<[u128; 2]> {
    match args {
        [Value::Halves(halves)] => Some(*halves),
        _ => None,
    }
}

fn lanewise(op: &VecOp, args: &[Value]) -> Option<Value> {
    if op.is_by_halves() && matches!(args.first(), Some(Value::Halves(_))) {
        return by_halves(args, |args| lanewise(op, args));
    }
    let two = || Some((vector(args, 0)?, vector(args, 1)?));
    let deal = |l: Lanes, from: usize| {
        let (a, b) = two()?;
        let every_other = |v| lanes_of(v, l).into_iter().skip(from).step_by(2);
        Some(from_lanes(every_other(a).chain(every_other(b)), l))
    };
    match op {
        VecOp::Const(bits) => Some(Value::Vec(*bits)),
        VecOp::Twice => Some(Value::Halves([vector(args, 0)?; 2])),
        VecOp::Join => two().map(|(a, b)| Value::Halves([a, b])),
        VecOp::LowHalf => Some(Value::Vec(halves(args)?[0])),
        VecOp::HighHalf => Some(Value::Vec(halves(args)?[1])),
        VecOp::Splat(l) => Some(Value::Vec(l.splat_bits(int(args, 0)? as i64))),
        VecOp::Insert0(l) => {
            let lane = u128::MAX >> (128 - l.lane_bits());
            Some(Value::Vec(int(args, 0)? as u128 & lane))
        }
        VecOp::Add(l) => two().map(|(a, b)| pairwise(a, b, *l, u64::wrapping_add)),
        VecOp::Sub(l) => two().map(|(a, b)| pairwise(a, b, *l, u64::wrapping_sub)),
        VecOp::Mul(l) => two().map(|(a, b)| pairwise(a, b, *l, u64::wrapping_mul)),
        VecOp::And => two().map(|(a, b)| Value::Vec(a & b)),
        VecOp::Or => two().map(|(a, b)| Value::Vec(a | b)),
        VecOp::Xor => two().map(|(a, b)| Value::Vec(a ^ b)),
        VecOp::Shl(l, by) => Some(shift_lanes(vector(args, 0)?, *l, *by, &PureOp::Shl)),
        VecOp::Shr(l, by) => Some(shift_lanes(vector(args, 0)?, *l, *by, &PureOp::Shr)),
        VecOp::Sar(l, by) => Some(shift_lanes(vector(args, 0)?, *l, *by, &PureOp::Sar)),
        VecOp::SumBytes => Some(sum_bytes(vector(args, 0)?, 0)),
        VecOp::Shuffle32(imm) => {
            let a = vector(args, 0)?;
            Some(pick_dwords(a, a, *imm))
        }
        VecOp::Extract0(l) => Some(Value::Int(lanes_of(vector(args, 0)?, *l)[0])),
        VecOp::SumWordPairs => Some(multiply_add_words(
            vector(args, 0)?,
            Lanes::I16x8.splat_bits(1),
        )),
        VecOp::Evens(l) => deal(*l, 0),
        VecOp::Odds(l) => deal(*l, 1),
        VecOp::InterleaveLow(l) => two().map(|(a, b)| interleave(a, b, *l, false)),
        VecOp::InterleaveHigh(l) => two().map(|(a, b)| interleave(a, b, *l, true)),
        VecOp::Pack(l) => two().and_then(|(a, b)| pack(a, b, *l)),
        VecOp::MulEvenU32 => two().map(|(a, b)| multiply_even_dwords(a, b)),
        VecOp::Extreme(which, l) => two().map(|(a, b)| extreme(a, b, *l, *which)),
        VecOp::AndNot => two().map(|(a, b)| Value::Vec(!a & b)),
        VecOp::SplatFloat(l) => {
            let low = vector(args, 0)? as i64;
            Some(Value::Vec(l.lanes().splat_bits(low)))
        }
        VecOp::Float(op, l) => two().map(|(a, b)| float_lanes(a, b, *l, *op)),
        VecOp::FloatCmp(cmp, l) => two().map(|(a, b)| float_mask(a, b, *l, *cmp)),
        VecOp::IntsToFloats(l) => Some(ints_to_floats(vector(args, 0)?, *l)),
        VecOp::Eq(l) => two().map(|(a, b)| lane_mask(a, b, *l, |x, y| x == y)),
        VecOp::Gt(l) => two().map(|(a, b)| lane_mask(a, b, *l, |x, y| x > y)),
    }
}

/// Every lane of `a` and then of `b`, read as signed and clamped to half its width: to an
/// unsigned byte, or to a signed 16-bit value.
fn pack(a: u128, b: u128, l: Lanes) -> Option<Value> {
    let (low, high, half) = match l {
        Lanes::I16x8 => (0, 0xFF, Lanes::I8x16),
        Lanes::I32x4 => (i64::from(i16::MIN), i64::from(i16::MAX), Lanes::I16x8),
        Lanes::I8x16 | Lanes::I64x2 => return None,
    };
    let lanes = lanes_of(a, l).into_iter().chain(lanes_of(b, l));
    let clamped = lanes.map(|v| signed(v, l.lane_bits()).clamp(low, high) as u64);
    Some(from_lanes(clamped, half))
}

fn mach(op: &MachOp, args: &[Value], widths: &[u32], ty: &Type) -> Option<Value> {
    let w = widths.first().copied().unwrap_or(0);
    let with_flags = |(r, f): (u64, Flags)| {
        Some(Value::Pair(
            Box::new(Value::Int(r)),
            Box::new(Value::Flags(vec![f])),
        ))
    };
    // The operation's own flags are more than this models.
    let value_only = |r: u64| with_flags((mask(r, w), Flags::default()));
    let logic = |r: u64| {
        let r = mask(r, w);
        with_flags((r, result_flags(r, w, Some(false), Some(false))))
    };
    let two = || Some((int(args, 0)?, int(args, 1)?));
    let imm = |i: i32| mask(i as i64 as u64, w);
    let multiply = |a: u64, b: u64| with_flags(multiply_flags(a, b, w));
    let shifted = |by: u64, how: &MachOp| {
        let a = int(args, 0)?;
        // The hardware reads the count modulo 32 or 64, which for a narrow
        // operand can still pass its width.
        let by = by & if w == 64 { 63 } else { 31 };
        if by == 0 {
            return value_only(a);
        }
        let r = match how {
            MachOp::X86Shl if by < w as u64 => a << by,
            MachOp::X86Shr if by < w as u64 => a >> by,
            MachOp::X86Sar => (signed(a, w) >> by) as u64,
            _ => 0,
        };
        let r = mask(r, w);
        with_flags((r, result_flags(r, w, None, None)))
    };
    let bit =
        |n: u64, f: &dyn Fn(u64, u64) -> u64| value_only(f(int(args, 0)?, 1 << (n % w as u64)));
    let set = |a: u64, m: u64| a | m;
    let clear = |a: u64, m: u64| a & !m;
    let flip = |a: u64, m: u64| a ^ m;
    let quotient = |is_signed: bool| {
        let (a, b) = two()?;
        Some(match divide(a, b, w, is_signed) {
            Some((q, r)) => Value::Pair(Box::new(Value::Int(q)), Box::new(Value::Int(r))),
            None => Value::Poison,
        })
    };
    match op {
        MachOp::X86Add => two().and_then(|(a, b)| with_flags(add_flags(a, b, w))),
        MachOp::X86Sub => two().and_then(|(a, b)| with_flags(sub_flags(a, b, w))),
        MachOp::X86And => two().and_then(|(a, b)| logic(a & b)),
        MachOp::X86Or => two().and_then(|(a, b)| logic(a | b)),
        MachOp::X86Xor => two().and_then(|(a, b)| logic(a ^ b)),
        MachOp::X86AddI(i) => with_flags(add_flags(int(args, 0)?, imm(*i), w)),
        MachOp::X86SubI(i) => with_flags(sub_flags(int(args, 0)?, imm(*i), w)),
        MachOp::X86AndI(i) => logic(int(args, 0)? & imm(*i)),
        MachOp::X86OrI(i) => logic(int(args, 0)? | imm(*i)),
        MachOp::X86XorI(i) => logic(int(args, 0)? ^ imm(*i)),
        MachOp::X86Neg => with_flags(sub_flags(0, int(args, 0)?, w)),
        MachOp::X86BitScan(end) => {
            let x = int(args, 0)?;
            with_flags((bit_scan(*end, x), sub_flags(x, 0, w).1))
        }
        MachOp::X86ImulI(i) => multiply(int(args, 0)?, imm(*i)),
        MachOp::X86Imul3 => two().and_then(|(a, b)| multiply(a, b)),
        MachOp::X86Shl | MachOp::X86Shr | MachOp::X86Sar => shifted(int(args, 1)?, op),
        MachOp::X86ShlImm(by) => shifted(*by as u64, &MachOp::X86Shl),
        MachOp::X86ShrImm(by) => shifted(*by as u64, &MachOp::X86Shr),
        MachOp::X86SarImm(by) => shifted(*by as u64, &MachOp::X86Sar),
        MachOp::X86RolImm(by) => value_only(rotate_left(int(args, 0)?, u64::from(*by), w)),
        MachOp::X86Rol => value_only(rotate_left(int(args, 0)?, int(args, 1)?, w)),
        MachOp::X86Bits(op) => {
            let b = if op.arity() == 2 { int(args, 1)? } else { 0 };
            Some(Value::Int(op.eval(int(args, 0)?, b, w)))
        }
        MachOp::X86Bswap => Some(Value::Int(swap_bytes(int(args, 0)?, w))),
        MachOp::X86ShldImm(by) => {
            let ((a, b), by) = (two()?, *by as u32);
            value_only(if by == 0 { a } else { a << by | b >> (w - by) })
        }
        MachOp::X86Bts => bit(int(args, 1)?, &set),
        MachOp::X86Btr => bit(int(args, 1)?, &clear),
        MachOp::X86Btc => bit(int(args, 1)?, &flip),
        MachOp::X86BtsI(n) => bit(*n as u64, &set),
        MachOp::X86BtrI(n) => bit(*n as u64, &clear),
        MachOp::X86BtcI(n) => bit(*n as u64, &flip),
        MachOp::X86Lookup(table) => table.entry(int(args, 1)?).map(Value::Int),
        MachOp::X86Test { .. } | MachOp::X86TestI { .. } => {
            let (b, ty) = match op {
                MachOp::X86TestI { imm, ty } => (*imm as i64 as u64, ty),
                MachOp::X86Test { ty } => (int(args, 1)?, ty),
                _ => unreachable!("matched above"),
            };
            let w = ty.bit_width();
            let both = mask(int(args, 0)? & b, w);
            let flags = result_flags(both, w, Some(false), Some(false));
            Some(Value::Flags(vec![flags]))
        }
        MachOp::X86CmpI { imm, ty } => {
            let w = ty.bit_width();
            let b = mask(*imm as i64 as u64, w);
            Some(Value::Flags(vec![sub_flags(int(args, 0)?, b, w).1]))
        }
        MachOp::X86Lea2 => address_sum(args, 1, 0, ty),
        MachOp::X86Lea3 { scale } => address_sum(args, *scale, 0, ty),
        MachOp::X86Lea4 { scale, disp } => address_sum(args, *scale, *disp, ty),
        MachOp::X86Idiv(_) => quotient(true),
        MachOp::X86Div(_) => quotient(false),
        MachOp::X86MulWide { signed } => two().map(|(a, b)| {
            let (low, high) = wide_product(a, b, *signed);
            Value::Pair(Box::new(Value::Int(low)), Box::new(Value::Int(high)))
        }),
        MachOp::X86Addsd | MachOp::X86Addss => float_op(&PureOp::Fadd, args),
        MachOp::X86Subsd | MachOp::X86Subss => float_op(&PureOp::Fsub, args),
        MachOp::X86Mulsd | MachOp::X86Mulss => float_op(&PureOp::Fmul, args),
        MachOp::X86Divsd | MachOp::X86Divss => float_op(&PureOp::Fdiv, args),
        MachOp::X86Sqrtsd | MachOp::X86Sqrtss => float_op(&PureOp::Fsqrt, args),
        MachOp::X86Cvtsi2sd(_) => Some(int_to_float(signed(int(args, 0)?, w), &Type::F64)),
        MachOp::X86Cvtsi2ss(_) => Some(int_to_float(signed(int(args, 0)?, w), &Type::F32)),
        MachOp::X86Cvttsd2si(t) | MachOp::X86Cvttss2si(t) => float_to_int(&args[0], t),
        MachOp::X86Cvtsd2ss | MachOp::X86Cvtss2sd => convert_float(&args[0]),
        MachOp::X86Ucomisd
        | MachOp::X86Ucomiss
        | MachOp::X86UcomisdCc(_)
        | MachOp::X86UcomissCc(_) => compare_floats(args),
        MachOp::X86Movsx { from, to } => Some(Value::Int(mask(
            signed(mask(int(args, 0)?, from.bit_width()), from.bit_width()) as u64,
            to.bit_width(),
        ))),
        MachOp::X86Movzx { from, .. } => Some(Value::Int(mask(int(args, 0)?, from.bit_width()))),
        MachOp::X86Trunc { to, .. } => Some(Value::Int(mask(int(args, 0)?, to.bit_width()))),
        MachOp::X86Bitcast { to, .. } => Some(from_bits(to_bits(&args[0]), to)),
        MachOp::X86Sse(sse) => packed(sse, args, ty),
        MachOp::X86Cmov(_)
        | MachOp::X86Setcc(_)
        | MachOp::X86SbbSelf(_)
        | MachOp::X86Adc
        | MachOp::X86Sbb
        | MachOp::X86AdcI(_)
        | MachOp::X86SbbI(_) => None,
    }
}

/// The lesser or greater lane of each pair.
fn extreme(a: u128, b: u128, lanes: Lanes, which: IntExtreme) -> Value {
    let bits = lanes.lane_bits();
    let key = |v: u64| match which.is_signed {
        true => i128::from(signed(v, bits)),
        false => i128::from(v),
    };
    let pairs = lanes_of(a, lanes).into_iter().zip(lanes_of(b, lanes));
    let chosen = pairs.map(|(x, y)| {
        if (key(x) > key(y)) == which.is_max {
            x
        } else {
            y
        }
    });
    from_lanes(chosen, lanes)
}

fn packed(op: &SseOp, args: &[Value], ty: &Type) -> Option<Value> {
    let takes_halves = matches!(op, SseOp::LowHalf | SseOp::HighHalf);
    if !takes_halves && matches!(args.first(), Some(Value::Halves(_))) {
        return by_halves(args, |args| packed(op, args, &Type::V128));
    }
    let two = || Some((vector(args, 0)?, vector(args, 1)?));
    match op {
        SseOp::Const(bits) => Some(Value::Vec(*bits)),
        SseOp::TwiceConst(bits) => Some(Value::Halves([*bits; 2])),
        SseOp::Twice => Some(Value::Halves([vector(args, 0)?; 2])),
        SseOp::Broadcast(l) => {
            let lane = lanes_of(vector(args, 0)?, *l)[0];
            let half = from_lanes(iter::repeat_n(lane, l.count() as usize), *l);
            Some(Value::Halves([vector(&[half], 0)?; 2]))
        }
        SseOp::Join => two().map(|(a, b)| Value::Halves([a, b])),
        SseOp::LowHalf => Some(Value::Vec(halves(args)?[0])),
        SseOp::HighHalf => Some(Value::Vec(halves(args)?[1])),
        SseOp::Padd(l) => two().map(|(a, b)| pairwise(a, b, *l, u64::wrapping_add)),
        SseOp::Psub(l) => two().map(|(a, b)| pairwise(a, b, *l, u64::wrapping_sub)),
        SseOp::Pmulld => two().map(|(a, b)| pairwise(a, b, Lanes::I32x4, u64::wrapping_mul)),
        SseOp::Extreme(which, l) => two().map(|(a, b)| extreme(a, b, *l, *which)),
        SseOp::Pmullw => two().map(|(a, b)| pairwise(a, b, Lanes::I16x8, u64::wrapping_mul)),
        SseOp::Pand => two().map(|(a, b)| Value::Vec(a & b)),
        SseOp::Por => two().map(|(a, b)| Value::Vec(a | b)),
        SseOp::Pxor => two().map(|(a, b)| Value::Vec(a ^ b)),
        SseOp::Psadbw => two().map(|(a, b)| sum_bytes(a, b)),
        SseOp::Pmaddwd => two().map(|(a, b)| multiply_add_words(a, b)),
        SseOp::Pmuludq => two().map(|(a, b)| multiply_even_dwords(a, b)),
        SseOp::Pandn => two().map(|(a, b)| Value::Vec(!a & b)),
        SseOp::Float(op, l) => two().map(|(a, b)| float_lanes(a, b, *l, *op)),
        SseOp::FloatCmp(cmp, l) => two().map(|(a, b)| float_mask(a, b, *l, *cmp)),
        SseOp::IntsToFloats(l) => Some(ints_to_floats(vector(args, 0)?, *l)),
        SseOp::Pcmpeq(l) => two().map(|(a, b)| lane_mask(a, b, *l, |x, y| x == y)),
        SseOp::Pcmpgt(l) => two().map(|(a, b)| lane_mask(a, b, *l, |x, y| x > y)),
        SseOp::Punpckl(l) => two().map(|(a, b)| interleave(a, b, *l, false)),
        SseOp::Punpckh(l) => two().map(|(a, b)| interleave(a, b, *l, true)),
        SseOp::Pack(l) => two().and_then(|(a, b)| pack(a, b, *l)),
        SseOp::Shufps(imm) => two().map(|(a, b)| pick_dwords(a, b, *imm)),
        SseOp::PsllI(l, by) => Some(shift_lanes(vector(args, 0)?, *l, *by, &PureOp::Shl)),
        SseOp::PsrlI(l, by) => Some(shift_lanes(vector(args, 0)?, *l, *by, &PureOp::Shr)),
        SseOp::PsraI(l, by) => Some(shift_lanes(vector(args, 0)?, *l, *by, &PureOp::Sar)),
        SseOp::Pshufd(imm) => {
            let a = vector(args, 0)?;
            Some(pick_dwords(a, a, *imm))
        }
        // `movd` and `movq` clear the rest of the register.
        SseOp::FromGpr(_) => Some(Value::Vec(int(args, 0)? as u128)),
        SseOp::ToGpr(_) => Some(Value::Int(mask(vector(args, 0)? as u64, width_of(ty)))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::ENode;
    use crate::ir::builder::FunctionBuilder;

    fn binary(build: impl FnOnce(&mut FunctionBuilder) -> crate::ir::builder::Value) -> Function {
        let mut b = FunctionBuilder::new("f", &[Type::I32, Type::I32], &[Type::I32]);
        let v = build(&mut b);
        b.ret(Some(v));
        b.finalize().expect("a well-formed function")
    }

    fn judge(func: &mut Function, change: impl FnOnce(&mut EGraph, ClassId)) -> Result<(), String> {
        let mut egraph = func.egraph.take().expect("a built function has a graph");
        let pointers = pointer_params(func, &egraph);
        let runs = record(&Shape::new(func, &egraph, &pointers))?;
        assert_eq!(runs.len() as u64, INPUTS);
        let Some(EffectfulOp::Ret { vals, .. }) = func.blocks[0].ops.last() else {
            panic!("the function returns a value");
        };
        change(&mut egraph, vals[0].class());
        compare(&Shape::new(func, &egraph, &pointers), &runs)
    }

    /// The store is seen by no one: a call that gets a single set bit does not get the slot.
    #[test]
    fn no_single_bit_is_the_address_of_a_slot() {
        for bit in 32..63 {
            let mut func = binary(|b| {
                let slot = b.create_stack_slot(8, 8);
                let at = b.stack_addr(slot);
                let value = b.iconst(7, Type::I64);
                b.store(at, value);
                let number = b.iconst(1 << bit, Type::I64);
                b.call("callee", &[number], &[Type::I32])[0]
            });
            let egraph = func.egraph.take().expect("a built function has a graph");
            let pointers = pointer_params(&func, &egraph);
            let runs = record(&Shape::new(&func, &egraph, &pointers)).expect("inputs");
            func.blocks[0].ops.remove(0);
            let unread = compare(&Shape::new(&func, &egraph, &pointers), &runs);
            assert_eq!(unread, Ok(()), "bit {bit}");
        }
    }

    /// `Bitcast(-1)` folds to a constant with all bits set, a NaN unlike the one arithmetic makes.
    #[test]
    fn a_nan_constant_has_the_bits_it_was_made_from() {
        let mut func = binary(|b| {
            let bits = b.iconst(-1, Type::I64);
            let float = b.bitcast(bits, Type::F64);
            b.bitcast(float, Type::I64)
        });
        let right = judge(&mut func, |egraph, _| {
            let ones = egraph.add_op(PureOp::Iconst(-1, Type::I64), &[]);
            let float = egraph.add_op(PureOp::Bitcast(Type::F64), &[ones]);
            let folded = egraph.add_op(PureOp::Fconst(u64::MAX, Type::F64), &[]);
            egraph.merge(float, folded);
        });
        assert_eq!(right, Ok(()));
    }

    /// Adding a node to a class claims it equal to the others there.
    #[test]
    fn a_form_that_is_not_equal_is_reported() {
        let mut func = binary(|b| {
            let p = b.params().to_vec();
            b.add(p[0], p[1])
        });
        let wrong = judge(&mut func, |egraph, sum| {
            let children = egraph.class(sum).nodes[0].children.clone();
            let or = egraph.add(ENode {
                op: Op::Pure(PureOp::Or),
                children,
            });
            egraph.merge(sum, or);
        });
        assert!(wrong.unwrap_err().contains("not equal"));
    }

    #[test]
    fn an_equal_form_is_accepted() {
        let mut func = binary(|b| {
            let p = b.params().to_vec();
            b.add(p[0], p[1])
        });
        let same = judge(&mut func, |egraph, sum| {
            let mut children = egraph.class(sum).nodes[0].children.clone();
            children.reverse();
            let flipped = egraph.add(ENode {
                op: Op::Pure(PureOp::Add),
                children,
            });
            egraph.merge(sum, flipped);
        });
        assert_eq!(same, Ok(()));
    }

    /// `x / x - x / x` is undefined where `x` is zero, and the `0` in its class
    /// still says what the class is worth.
    #[test]
    fn a_defined_form_stands_in_for_an_undefined_one() {
        let forms = [Value::Poison, Value::Int(0)];
        assert_eq!(merge(&forms[0], &forms[1]), Some(Value::Int(0)));
        assert_eq!(merge(&forms[1], &forms[0]), Some(Value::Int(0)));
        assert_eq!(merge(&Value::Int(1), &Value::Int(0)), None);
    }

    /// `a - b` against zero and `a` against `b` agree on equality and part company
    /// on the sign once the difference wraps.
    #[test]
    fn flags_that_differ_are_told_apart_by_the_condition_asked() {
        let (a, b) = (0x8000_0000u64, 1u64);
        let direct = sub_flags(a, b, 32).1;
        let difference = sub_flags(mask(a.wrapping_sub(b), 32), 0, 32).1;
        let both = Value::Flags(vec![direct, difference]);
        assert_eq!(test(&both, CondCode::Ne), Ok(Some(true)));
        assert!(test(&both, CondCode::Slt).is_err());
    }
}
