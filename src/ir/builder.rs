use crate::ir::call_conv::{ArgType, CallConv};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use smallvec::smallvec;

use crate::egraph::algebraic::{fold_constants, mask_to_type};
use crate::egraph::{EGraph, ENode};
use crate::ir::condcode::CondCode;
use crate::ir::effectful::{BlockId, Callee, EffOperand, EffectfulOp, SyncOp, TermArgs, Within};
use crate::ir::function::{
    BasicBlock, Function, Inlining, Linkage, Placement, StackSlot, StackSlotData,
};
use crate::ir::instruction::Instruction;
use crate::ir::layout::Layout;
use crate::ir::machine_code::{AsmOp, MachineCode};
use crate::ir::op::{Arith, BitEnd, ClassId, MachOp, Op, PseudoOp, PureOp, SymbolModel, TlsModel};
use crate::ir::source::{
    FunctionSource, Line, LocalVariable, Scope, ScopeId, ScopeKind, SourceTypeId, StaticVariable,
};
use crate::ir::types::Type;
use crate::x86::abi::STACK_ALIGN;

// ── Value handle ──────────────────────────────────────────────────────────────

/// A lightweight value handle (wraps ClassId). Copy + Clone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Value(pub ClassId);

impl Value {
    /// The e-class this value names.
    pub fn class_id(self) -> ClassId {
        self.0
    }
}

pub(crate) use crate::ir::variable::PredEdge;
pub use crate::ir::variable::Variable;

// ── Errors ────────────────────────────────────────────────────────────────────

#[derive(Debug)]
pub enum BuildError {
    NoTerminator {
        block: BlockId,
    },
    BlockAlreadyTerminated {
        block: BlockId,
    },
    TypeMismatch {
        expected: Type,
        got: Type,
    },
    ArgCountMismatch {
        block: BlockId,
        expected: usize,
        got: usize,
    },
    NoBlocks,
    UndefinedValue,
    UnsealedBlock {
        block: BlockId,
    },
    /// A stack slot asks for more than the stack's own alignment, or for no power of two.
    StackSlotAlign {
        slot: StackSlot,
        align: u32,
    },
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuildError::NoTerminator { block } => write!(f, "block {block} has no terminator"),
            BuildError::BlockAlreadyTerminated { block } => {
                write!(f, "block {block} already has a terminator")
            }
            BuildError::TypeMismatch { expected, got } => {
                write!(f, "type mismatch: expected {expected:?}, got {got:?}")
            }
            BuildError::ArgCountMismatch {
                block,
                expected,
                got,
            } => {
                write!(f, "block {block} expects {expected} arguments, got {got}")
            }
            BuildError::NoBlocks => write!(f, "function has no blocks"),
            BuildError::UndefinedValue => write!(f, "undefined value"),
            BuildError::StackSlotAlign { slot, align } => write!(
                f,
                "stack slot {} is aligned to {align}, and the stack to {STACK_ALIGN}",
                slot.0
            ),
            BuildError::UnsealedBlock { block } => {
                write!(f, "block {block} was never sealed")
            }
        }
    }
}

impl std::error::Error for BuildError {}

// ── BlockData ─────────────────────────────────────────────────────────────────

pub(crate) struct BlockData {
    pub(crate) id: BlockId,
    pub(crate) param_types: Vec<Type>,
    #[allow(dead_code)]
    pub(crate) param_values: Vec<Value>,
    pub(crate) ops: Vec<EffectfulOp>,
    pub(crate) terminated: bool,
}

// ── FunctionBuilder ───────────────────────────────────────────────────────────

macro_rules! binop {
    ($name:ident, $op:expr, $doc:expr) => {
        #[doc = $doc]
        pub fn $name(&mut self, a: Value, b: Value) -> Value {
            self.binary($op, a, b)
        }
    };
}

/// What a call passes as one argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arg {
    Value(Value),
    /// A copy of the `bytes` bytes at `address`, passed as [`ArgType::Copy`] says.
    CopyOf {
        address: Value,
        bytes: u32,
    },
}

impl Arg {
    fn value(self) -> Value {
        match self {
            Arg::Value(value) => value,
            Arg::CopyOf { address, .. } => address,
        }
    }
}

fn passed(values: &[Value]) -> Vec<Arg> {
    values.iter().copied().map(Arg::Value).collect()
}

pub struct FunctionBuilder {
    name: String,
    param_types: Vec<ArgType>,
    return_types: Vec<Type>,
    pub(crate) egraph: EGraph,
    pub(crate) blocks: Vec<BlockData>,
    pub(crate) current_block: Option<BlockId>,
    /// Index into `blocks` for the current block. Kept in sync with `current_block`.
    current_block_idx: Option<usize>,
    next_block_id: BlockId,
    /// Entry block parameter values (function arguments).
    entry_params: Vec<Value>,

    // ── Stack slots ──────────────────────────────────────────────────────────
    stack_slots: Vec<StackSlotData>,
    machine_code: Vec<Arc<MachineCode>>,
    source: FunctionSource,

    // ── Unique ID counter for LoadResult/CallResult e-class disambiguation ──
    next_uid: u32,

    // ── SSA variable API state (Braun et al.) ────────────────────────────────
    pub(crate) next_var: u32,
    pub(crate) var_types: Vec<Type>,
    pub(crate) var_defs: HashMap<(BlockId, Variable), Value>,
    pub(crate) sealed_blocks: HashSet<BlockId>,
    pub(crate) incomplete_phis: HashMap<BlockId, Vec<(Variable, Value)>>,
    pub(crate) predecessors: HashMap<BlockId, Vec<(BlockId, PredEdge)>>,
    /// The ways from one block to another that are hardly ever taken.
    rare_edges: HashSet<(BlockId, BlockId)>,
}

/// Which blocks are reached by nothing but rare edges and rare blocks.
fn rare_blocks(
    predecessors: &HashMap<BlockId, Vec<(BlockId, PredEdge)>>,
    rare_edges: &HashSet<(BlockId, BlockId)>,
    blocks: usize,
) -> Vec<bool> {
    let mut rare = vec![false; blocks];
    if rare_edges.is_empty() {
        return rare;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (&block, preds) in predecessors {
            let all = |&(from, _): &(BlockId, PredEdge)| {
                rare[from as usize] || rare_edges.contains(&(from, block))
            };
            if !rare[block as usize] && !preds.is_empty() && preds.iter().all(all) {
                rare[block as usize] = true;
                changed = true;
            }
        }
    }
    rare
}

impl FunctionBuilder {
    /// Create a new FunctionBuilder. The entry block (block 0) is created
    /// automatically, and e-classes for function parameters are inserted into
    /// the e-graph.
    pub fn new(name: &str, param_types: &[Type], return_types: &[Type]) -> Self {
        let params: Vec<ArgType> = param_types.iter().cloned().map(ArgType::Value).collect();
        Self::with_params(name, &params, return_types)
    }

    /// `new`, for a function that takes copies of memory too.
    pub fn with_params(name: &str, param_types: &[ArgType], return_types: &[Type]) -> Self {
        let mut egraph = EGraph::new();

        // Create e-classes for function parameters using Op::Pure(PureOp::Param(i, ty)).
        // Param nodes have cost 0 and are not touched by algebraic rules or isel,
        // so they won't be constant-folded or rewritten.
        let entry_params: Vec<Value> = param_types
            .iter()
            .enumerate()
            .map(|(i, ty)| {
                let node = ENode {
                    op: Op::Pure(PureOp::Param(i as u32, ty.ty())),
                    children: smallvec![],
                };
                Value(egraph.add(node))
            })
            .collect();

        let entry_block = BlockData {
            id: 0,
            param_types: vec![],
            param_values: vec![],
            ops: vec![],
            terminated: false,
        };

        let mut sealed_blocks = HashSet::new();
        sealed_blocks.insert(0); // entry block has no predecessors, always sealed

        let mut predecessors = HashMap::new();
        predecessors.insert(0, Vec::new()); // entry block: no predecessors

        FunctionBuilder {
            name: name.to_string(),
            param_types: param_types.to_vec(),
            return_types: return_types.to_vec(),
            egraph,
            blocks: vec![entry_block],
            current_block: Some(0),
            current_block_idx: Some(0),
            next_block_id: 1,
            entry_params,
            stack_slots: Vec::new(),
            machine_code: Vec::new(),
            source: FunctionSource::default(),
            next_uid: 0,
            next_var: 0,
            var_types: Vec::new(),
            var_defs: HashMap::new(),
            sealed_blocks,
            incomplete_phis: HashMap::new(),
            predecessors,
            rare_edges: HashSet::new(),
        }
    }

    /// Create a block with no parameters.
    pub fn create_block(&mut self) -> BlockId {
        let id = self.next_block_id;
        self.next_block_id += 1;
        self.blocks.push(BlockData {
            id,
            param_types: vec![],
            param_values: vec![],
            ops: vec![],
            terminated: false,
        });
        id
    }

    /// Create a block with parameters. Returns the block ID and Value handles
    /// for each parameter (in order).
    pub fn create_block_with_params(&mut self, types: &[Type]) -> (BlockId, Vec<Value>) {
        let id = self.next_block_id;
        self.next_block_id += 1;

        let param_values: Vec<Value> = types
            .iter()
            .enumerate()
            .map(|(i, ty)| {
                // Use Op::BlockParam with unique (block_id, param_idx) to force distinct
                // classes without colliding with real Iconst constants or Param nodes.
                let node = ENode {
                    op: Op::Pure(PureOp::BlockParam(id, i as u32, ty.clone())),
                    children: smallvec![],
                };
                Value(self.egraph.add(node))
            })
            .collect();

        self.blocks.push(BlockData {
            id,
            param_types: types.to_vec(),
            param_values: param_values.clone(),
            ops: vec![],
            terminated: false,
        });

        (id, param_values)
    }

    /// Set the current insertion block.
    pub fn set_block(&mut self, block: BlockId) {
        self.current_block = Some(block);
        self.current_block_idx = self.block_idx(block);
    }

    /// The index of `block` in `blocks`, which is the block's own id.
    ///
    /// Ids are handed out by `next_block_id` in step with the pushes that create
    /// them and nothing removes a block, so `blocks[i].id == i`. Searching for
    /// the id instead makes every block lookup linear, and the SSA construction
    /// does one per parameter and one per terminator argument.
    pub(crate) fn block_idx(&self, block: BlockId) -> Option<usize> {
        let idx = block as usize;
        let data = self.blocks.get(idx)?;
        debug_assert_eq!(data.id, block, "block ids must index `blocks`");
        Some(idx)
    }

    /// Get function parameters as Values.
    pub fn params(&self) -> &[Value] {
        &self.entry_params
    }

    /// Return the current insertion block, if any.
    pub fn current_block(&self) -> Option<BlockId> {
        self.current_block
    }

    /// Return true if the current block already has a terminator.
    pub fn is_current_block_terminated(&self) -> bool {
        match self.current_block_idx {
            Some(idx) => self.blocks[idx].terminated,
            None => false,
        }
    }

    /// Return the result type of `val` by inspecting its e-class.
    pub(super) fn type_of(&self, val: Value) -> Type {
        let canon = self.egraph.unionfind.find_immutable(val.0);
        self.egraph.class(canon).ty.clone()
    }

    /// Emit `0 - val` (unary negation) with the same type as `val`.
    pub fn neg(&mut self, val: Value) -> Value {
        let ty = self.type_of(val);
        let zero = self.iconst(0, ty);
        self.sub(zero, val)
    }

    /// Emit an `i64` constant. Shorthand for `iconst(val, Type::I64)`.
    pub fn const_i64(&mut self, val: i64) -> Value {
        self.iconst(val, Type::I64)
    }

    /// Emit `icmp(cc, a, b)` followed by `select(flags, 1, 0)`, returning an I64.
    pub fn icmp_val(&mut self, cc: CondCode, a: Value, b: Value) -> Value {
        let (flags, cc) = self.icmp_canonical(cc, a, b);
        let one = self.iconst(1, Type::I64);
        let zero = self.iconst(0, Type::I64);
        self.select(cc, flags, one, zero)
    }

    /// Get the ClassIds for the function's parameters.
    pub fn param_class_ids(&self) -> Vec<crate::ir::op::ClassId> {
        self.entry_params.iter().map(|v| v.0).collect()
    }

    // ── Internal helpers ──────────────────────────────────────────────────────

    fn current_block_mut(&mut self) -> &mut BlockData {
        let idx = self
            .current_block_idx
            .expect("no current block set; call set_block first");
        &mut self.blocks[idx]
    }

    /// Add an e-node to the e-graph and return a Value handle.
    ///
    /// Type validation is performed by `egraph.add()`, which calls
    /// `Op::result_type()` on the node. This panics with a descriptive message
    /// on type mismatches or wrong child counts, satisfying the spec requirement
    /// of "returns an error or panics indicating type mismatch."
    fn add_op(&mut self, op: impl Into<Op>, children: &[ClassId]) -> Value {
        Value(self.egraph.add_op(op, children))
    }

    /// `a op b`, which for two constants is a constant: the passes before the rules read
    /// a bound, a step or a divisor, and `-1` is written `0 - 1`.
    fn binary(&mut self, op: Op, a: Value, b: Value) -> Value {
        if let (Some((x, ty)), Some((y, other))) =
            (self.egraph.get_constant(a.0), self.egraph.get_constant(b.0))
            && ty == other
            && let Some(folded) = fold_constants(&op, x, y, &ty)
        {
            return self.iconst(folded, ty);
        }
        self.add_op(op, &[a.0, b.0])
    }

    // ── Pure op builders ──────────────────────────────────────────────────────

    binop!(
        add,
        Op::Pure(PureOp::Add),
        "Integer addition. Both operands must have the same type."
    );
    binop!(sub, Op::Pure(PureOp::Sub), "Integer subtraction, `a - b`.");
    binop!(
        mul,
        Op::Pure(PureOp::Mul),
        "Integer multiplication, low half of the product."
    );
    binop!(
        udiv,
        Op::Pure(PureOp::UDiv),
        "Unsigned division. Division by zero is undefined."
    );
    binop!(
        sdiv,
        Op::Pure(PureOp::SDiv),
        "Signed division, truncating toward zero. Division by zero, and `INT_MIN / -1`, are undefined."
    );
    binop!(urem, Op::Pure(PureOp::URem), "Unsigned remainder.");
    binop!(
        srem,
        Op::Pure(PureOp::SRem),
        "Signed remainder, taking the sign of `a`."
    );
    binop!(and, Op::Pure(PureOp::And), "Bitwise AND.");
    binop!(or, Op::Pure(PureOp::Or), "Bitwise OR.");
    binop!(xor, Op::Pure(PureOp::Xor), "Bitwise XOR.");
    binop!(
        shl,
        Op::Pure(PureOp::Shl),
        "Shift left. A shift amount at or above the operand width is undefined."
    );
    binop!(
        shr,
        Op::Pure(PureOp::Shr),
        "Logical shift right, shifting in zeros."
    );
    binop!(
        sar,
        Op::Pure(PureOp::Sar),
        "Arithmetic shift right, shifting in the sign bit."
    );
    binop!(fadd, Op::Pure(PureOp::Fadd), "Floating-point addition.");
    binop!(
        fsub,
        Op::Pure(PureOp::Fsub),
        "Floating-point subtraction, `a - b`."
    );
    binop!(
        fmul,
        Op::Pure(PureOp::Fmul),
        "Floating-point multiplication."
    );
    binop!(
        fdiv,
        Op::Pure(PureOp::Fdiv),
        "Floating-point division, `a / b`."
    );

    /// An integer constant of the given width.
    pub fn iconst(&mut self, val: i64, ty: Type) -> Value {
        self.add_op(PureOp::Iconst(val, ty), &[])
    }

    /// An `F64` constant.
    pub fn fconst(&mut self, val: f64) -> Value {
        self.add_op(PureOp::Fconst(val.to_bits(), Type::F64), &[])
    }

    /// An `F32` constant.
    pub fn fconst_f32(&mut self, val: f32) -> Value {
        self.add_op(PureOp::Fconst(val.to_bits() as u64, Type::F32), &[])
    }

    /// Sign-extend an integer to a wider type.
    ///
    /// A conversion of a constant is the constant, here and in [`Self::zext`]
    /// and [`Self::trunc`]: the loop passes read a counter's step before any
    /// rule runs, and `long i; i + 1` widens its `1`.
    pub fn sext(&mut self, val: Value, target: Type) -> Value {
        if let Some((k, _)) = self.egraph.get_constant(val.0) {
            return self.iconst(k, target);
        }
        self.add_op(PureOp::Sext(target), &[val.0])
    }

    /// Zero-extend an integer to a wider type.
    pub fn zext(&mut self, val: Value, target: Type) -> Value {
        if let Some((k, from)) = self.egraph.get_constant(val.0) {
            let zeros = 64 - from.bit_width();
            let k = ((k as u64) << zeros >> zeros) as i64;
            return self.iconst(mask_to_type(k, &target), target);
        }
        self.add_op(PureOp::Zext(target), &[val.0])
    }

    /// Truncate an integer to a narrower type, discarding the high bits.
    pub fn trunc(&mut self, val: Value, target: Type) -> Value {
        if let Some((k, _)) = self.egraph.get_constant(val.0) {
            return self.iconst(mask_to_type(k, &target), target);
        }
        self.add_op(PureOp::Trunc(target), &[val.0])
    }

    /// Reinterpret the bits as another type of the same width, moving between
    /// the integer and floating-point register files without converting.
    pub fn bitcast(&mut self, val: Value, target: Type) -> Value {
        self.add_op(PureOp::Bitcast(target), &[val.0])
    }

    /// Compare two integers. The result is a flags value: pass it to
    /// [`Self::select`] or to [`Self::branch`], not to arithmetic.
    pub fn icmp(&mut self, cc: CondCode, a: Value, b: Value) -> Value {
        self.add_op(PureOp::Icmp(cc), &[a.0, b.0])
    }

    /// The flags to read and the condition to read them with, for a reader that
    /// asks whether `cc` holds on `flags`. They are the caller's own unless
    /// `flags` compares a constant with a value, whose operands trade places
    /// ([`canonical_icmp_operands`]) and take the condition with them.
    fn canonical_flags(&mut self, cc: CondCode, flags: Value) -> (Value, CondCode) {
        let canon = self.egraph.unionfind.find_immutable(flags.0);
        let operands = self.egraph.class(canon).nodes.iter().find_map(|n| {
            matches!(n.op, Op::Pure(PureOp::Icmp(_)))
                .then(|| (Value(n.children[0]), Value(n.children[1])))
        });
        let Some((a, b)) = operands else {
            return (flags, cc);
        };
        let (swapped, x, y) = canonical_icmp_operands(&self.egraph, cc, a, b);
        if (x, y) == (a, b) {
            return (flags, cc);
        }
        (self.icmp(swapped, x, y), swapped)
    }

    /// `icmp` with a constant operand moved to the right, and the condition that
    /// then says the same: `1 < u` is built as `u > 1`. Read the flags with the
    /// condition this returns. [`Self::select`] and [`Self::branch`] do the same
    /// to a plain [`Self::icmp`], so only a caller that keeps the condition
    /// itself needs this one.
    pub fn icmp_canonical(&mut self, cc: CondCode, a: Value, b: Value) -> (Value, CondCode) {
        let (cc, a, b) = canonical_icmp_operands(&self.egraph, cc, a, b);
        (self.icmp(cc, a, b), cc)
    }

    /// Compare two floats, producing a flags value as [`Self::icmp`] does.
    pub fn fcmp(&mut self, cc: CondCode, a: Value, b: Value) -> Value {
        self.add_op(PureOp::Fcmp(cc), &[a.0, b.0])
    }

    /// Compares two floats, giving 1 or 0 as an `I32`.
    pub fn fcmp_to_int(&mut self, cc: CondCode, a: Value, b: Value) -> Value {
        let flags = self.fcmp(cc, a, b);
        let setcc = self.add_op(MachOp::X86Setcc(cc), &[flags.0]);
        self.add_op(PureOp::Zext(Type::I32), &[setcc.0])
    }

    /// Convert a signed integer to `F32` or `F64`.
    pub fn int_to_float(&mut self, val: Value, target: Type) -> Value {
        self.add_op(PureOp::IntToFloat(target), &[val.0])
    }

    /// Convert a float to a signed integer, truncating toward zero.
    pub fn float_to_int(&mut self, val: Value, target: Type) -> Value {
        self.add_op(PureOp::FloatToInt(target), &[val.0])
    }

    /// Convert an unsigned integer to `F32` or `F64`, rounding to nearest.
    ///
    /// x86-64 has no unsigned conversion before AVX-512, only `cvtsi2sd` of a
    /// signed 32- or 64-bit source. A source narrower than 64 bits is
    /// zero-extended, after which the signed 64-bit conversion is exact. A `u64`
    /// with the top bit set is halved first, keeping the bit shifted out as a
    /// sticky bit (`(x >> 1) | (x & 1)`) so the halved value rounds the way `x`
    /// would, and the result is doubled, which is exact. The halving is chosen
    /// by a mask rather than a select, and the doubling is a multiply by
    /// `top + 1`, because neither has a float-register select to lower to.
    pub fn uint_to_float(&mut self, val: Value, target: Type) -> Value {
        let from = self.type_of(val);
        if from.bit_width() < 64 {
            let wide = self.zext(val, Type::I64);
            return self.int_to_float(wide, target);
        }
        let zero = self.iconst(0, Type::I64);
        let one = self.iconst(1, Type::I64);
        let sixty_three = self.iconst(63, Type::I64);
        let top = self.shr(val, sixty_three);
        let half = self.shr(val, one);
        let sticky = self.and(val, one);
        let halved = self.or(half, sticky);
        let mask = self.sub(zero, top);
        let diff = self.xor(val, halved);
        let pick = self.and(diff, mask);
        let source = self.xor(val, pick);
        let converted = self.int_to_float(source, target.clone());
        let factor_int = self.add(top, one);
        let factor = self.int_to_float(factor_int, target);
        self.fmul(converted, factor)
    }

    /// Convert a float to an unsigned integer, truncating toward zero. A value
    /// outside the target's range has no defined result (C17 6.3.1.4p1).
    ///
    /// Up to 16 bits the signed conversion already covers the range, and 32
    /// bits converts to a signed 64-bit value and truncates. For 64 bits,
    /// `cvttsd2si` returns `i64::MIN` for anything at or above `2^63`; that
    /// range is converted again less `2^63`, and the sign bit of the first
    /// result, spread across a mask, chooses the second with its top bit set.
    pub fn float_to_uint(&mut self, val: Value, target: Type) -> Value {
        match target.bit_width() {
            ..=16 => self.float_to_int(val, target),
            32 => {
                let wide = self.float_to_int(val, Type::I64);
                self.trunc(wide, Type::I32)
            }
            _ => {
                let low = self.float_to_int(val, Type::I64);
                let two_63 = match self.type_of(val) {
                    Type::F32 => self.fconst_f32(9_223_372_036_854_775_808.0),
                    _ => self.fconst(9_223_372_036_854_775_808.0),
                };
                let reduced = self.fsub(val, two_63);
                let high = self.float_to_int(reduced, Type::I64);
                let sixty_three = self.iconst(63, Type::I64);
                let mask = self.sar(low, sixty_three);
                let chosen = self.and(high, mask);
                self.or(low, chosen)
            }
        }
    }

    /// Widen `F32` to `F64`.
    pub fn float_ext(&mut self, val: Value) -> Value {
        self.add_op(PureOp::FloatExt, &[val.0])
    }

    /// Narrow `F64` to `F32`.
    pub fn float_trunc(&mut self, val: Value) -> Value {
        self.add_op(PureOp::FloatTrunc, &[val.0])
    }

    /// A lane-wise operation on `V128` values (`ir::vector::VecOp`), with
    /// `args` in the order the op names them.
    pub fn vec(&mut self, op: crate::ir::vector::VecOp, args: &[Value]) -> Value {
        let children: Vec<ClassId> = args.iter().map(|v| v.0).collect();
        self.add_op(PureOp::Vec(op), &children)
    }

    /// The number of the lowest bit of `val` that is set, which is how many zeros are below it.
    /// Any value when `val` is zero. `val` has 32 or 64 bits.
    pub fn lowest_bit(&mut self, val: Value) -> Value {
        self.bit_scan(BitEnd::Low, val)
    }

    /// The number of the highest bit of `val` that is set, its logarithm to base 2 rounded
    /// down. Any value when `val` is zero. `val` has 32 or 64 bits.
    pub fn highest_bit(&mut self, val: Value) -> Value {
        self.bit_scan(BitEnd::High, val)
    }

    fn bit_scan(&mut self, end: BitEnd, val: Value) -> Value {
        let ty = self.type_of(val);
        assert!(matches!(ty, Type::I32 | Type::I64), "a bit scan of {ty:?}");
        self.add_op(PureOp::BitScan(end), &[val.0])
    }

    /// The bytes of `val`, an integer of 16, 32 or 64 bits, in the opposite order.
    pub fn byte_swap(&mut self, val: Value) -> Value {
        if self.type_of(val) == Type::I16 {
            let eight = self.iconst(8, Type::I64);
            return self.rotate_left(val, eight);
        }
        self.add_op(PureOp::ByteSwap, &[val.0])
    }

    /// `val` with its bits moved up by `by`, those that leave at the top coming back in at the
    /// bottom. `by` is taken modulo the width of `val`.
    pub fn rotate_left(&mut self, val: Value, by: Value) -> Value {
        self.add_op(PureOp::Rotl, &[val.0, by.0])
    }

    /// [`Self::rotate_left`] the other way.
    pub fn rotate_right(&mut self, val: Value, by: Value) -> Value {
        let ty = self.type_of(by);
        let zero = self.iconst(0, ty);
        let back = self.sub(zero, by);
        self.rotate_left(val, back)
    }

    /// How many bits of `val` are set, in its own type. `val` has 32 or 64 bits.
    pub fn count_ones(&mut self, val: Value) -> Value {
        let ty = self.type_of(val);
        assert!(matches!(ty, Type::I32 | Type::I64), "a count of {ty:?}");
        self.add_op(PureOp::CountOnes, &[val.0])
    }

    // ── Arithmetic that can overflow ──────────────────────────────────────────

    /// `a op b`, and flags under which a condition holds exactly when the result did not fit
    /// its type, read as signed or as unsigned. Give both to
    /// [`Self::select`]. A branch on a selected 1 or 0 reads the flags themselves.
    pub fn overflowing(
        &mut self,
        op: Arith,
        is_signed: bool,
        a: Value,
        b: Value,
    ) -> (Value, Value, CondCode) {
        let result = match op {
            Arith::Add => self.add(a, b),
            Arith::Sub => self.sub(a, b),
            Arith::Mul => return self.overflowing_mul(is_signed, a, b),
        };
        let flags = self.add_op(PureOp::ArithFlags(op), &[a.0, b.0]);
        let lost = if is_signed {
            CondCode::Overflow
        } else {
            CondCode::Ult
        };
        (result, flags, lost)
    }

    fn overflowing_mul(&mut self, is_signed: bool, a: Value, b: Value) -> (Value, Value, CondCode) {
        let ty = self.type_of(a);
        if is_signed && matches!(ty, Type::I32 | Type::I64) {
            let flags = self.add_op(PureOp::ArithFlags(Arith::Mul), &[a.0, b.0]);
            return (self.mul(a, b), flags, CondCode::Overflow);
        }
        if ty == Type::I64 {
            let low = self.add_op(PureOp::MulLow { signed: false }, &[a.0, b.0]);
            let high = self.add_op(PureOp::MulHi { signed: false }, &[a.0, b.0]);
            let zero = self.iconst(0, Type::I64);
            return (low, self.icmp(CondCode::Ne, high, zero), CondCode::Ne);
        }
        // Twice the width holds any product.
        let wide_ty = match ty {
            Type::I32 => Type::I64,
            _ => Type::I32,
        };
        let widen = |f: &mut Self, x, to: Type| {
            if is_signed {
                f.sext(x, to)
            } else {
                f.zext(x, to)
            }
        };
        let (wide_a, wide_b) = (
            widen(self, a, wide_ty.clone()),
            widen(self, b, wide_ty.clone()),
        );
        let wide = self.mul(wide_a, wide_b);
        let result = self.trunc(wide, ty);
        let back = widen(self, result, wide_ty);
        (result, self.icmp(CondCode::Ne, back, wide), CondCode::Ne)
    }

    /// `a + b` of two integers twice as wide as a register, each as its low and high `I64`.
    pub fn add_wide(&mut self, a: [Value; 2], b: [Value; 2]) -> [Value; 2] {
        let low = self.add(a[0], b[0]);
        let flags = self.add_op(PureOp::ArithFlags(Arith::Add), &[a[0].0, b[0].0]);
        let high = self.add_op(PureOp::AddCarry, &[flags.0, a[1].0, b[1].0]);
        [low, high]
    }

    /// `a - b`, as [`Self::add_wide`] adds.
    pub fn sub_wide(&mut self, a: [Value; 2], b: [Value; 2]) -> [Value; 2] {
        let low = self.sub(a[0], b[0]);
        let flags = self.add_op(PureOp::ArithFlags(Arith::Sub), &[a[0].0, b[0].0]);
        let high = self.add_op(PureOp::SubBorrow, &[flags.0, a[1].0, b[1].0]);
        [low, high]
    }

    /// The whole product of two `I64`s, its low and high halves.
    pub fn mul_wide(&mut self, is_signed: bool, a: Value, b: Value) -> [Value; 2] {
        let signed = is_signed;
        let low = self.add_op(PureOp::MulLow { signed }, &[a.0, b.0]);
        let high = self.add_op(PureOp::MulHi { signed }, &[a.0, b.0]);
        [low, high]
    }

    /// Square root of a float.
    pub fn fsqrt(&mut self, val: Value) -> Value {
        self.add_op(PureOp::Fsqrt, &[val.0])
    }

    /// `if flags { t } else { f }`, where `flags` comes from [`Self::icmp`] or
    /// [`Self::fcmp`]. Both arms are evaluated, so this is a branchless choice
    /// rather than control flow; use [`Self::branch`] when an arm must not run.
    ///
    /// `cc` is the condition asked of the comparison's operands in the order
    /// they were given to it.
    pub fn select(&mut self, cc: CondCode, flags: Value, t: Value, f: Value) -> Value {
        let (flags, cc) = self.canonical_flags(cc, flags);
        self.add_op(PureOp::Select(cc), &[flags.0, t.0, f.0])
    }

    // ── Address arithmetic ────────────────────────────────────────────────────
    //
    // Sugar over `add` and `iconst`, emitting the shape the addressing-mode
    // rules match. They exist for two reasons. One is that a frontend should not
    // have to spell out `iconst` and `add` to reach a struct field. The other is
    // that the rules that fold arithmetic into an x86 addressing mode match on
    // structure, so an address built a different way silently misses the fold
    // and costs an instruction with nothing to report it -- going through these
    // is the supported way onto that path.

    /// `base + bytes`, the address of something at a constant displacement.
    ///
    /// Folds into the displacement of a load or store rather than becoming an
    /// instruction of its own.
    pub fn offset(&mut self, base: Value, bytes: i64) -> Value {
        if bytes == 0 {
            return base;
        }
        let off = self.iconst(bytes, Type::I64);
        self.add(base, off)
    }

    /// `base + index * elem_size`, the address of an array element.
    ///
    /// An `elem_size` of 1, 2, 4 or 8 folds into the scale of an x86 addressing
    /// mode; any other size becomes a multiply first, which is what the machine
    /// requires.
    pub fn elem_addr(&mut self, base: Value, index: Value, elem_size: i64) -> Value {
        if elem_size == 1 {
            return self.add(base, index);
        }
        let size = self.iconst(elem_size, Type::I64);
        let scaled = self.mul(index, size);
        self.add(base, scaled)
    }

    /// The address of field `i` of the aggregate at `base`.
    pub fn field_addr(&mut self, base: Value, layout: &Layout, i: usize) -> Value {
        self.offset(base, i64::from(layout.offset(i)))
    }

    /// Load field `i` of the aggregate at `base`, using the field's own type.
    ///
    /// The whole aggregate must be readable wherever this runs: the compiler may read
    /// another field along with this one.
    ///
    /// # Panics
    ///
    /// If the field is a nested aggregate, which has no single access width.
    /// Take its [`Self::field_addr`] and read its own fields instead.
    pub fn load_field(&mut self, base: Value, layout: &Layout, i: usize) -> Value {
        let ty = layout.field(i).ty.clone().unwrap_or_else(|| {
            panic!("field {i} is a nested aggregate; use field_addr and load its fields")
        });
        let addr = self.field_addr(base, layout, i);
        let within = Within {
            offset: layout.offset(i),
            size: layout.size(),
        };
        self.load_within(addr, ty, within)
    }

    /// Store `val` into field `i` of the aggregate at `base`.
    pub fn store_field(&mut self, base: Value, layout: &Layout, i: usize, val: Value) {
        let addr = self.field_addr(base, layout, i);
        self.store(addr, val);
    }

    /// Reserve a stack slot sized and aligned for `layout`, and return the
    /// address of it.
    ///
    /// The local-variable form of a struct: pair it with [`Self::load_field`]
    /// and [`Self::store_field`].
    pub fn alloc_layout(&mut self, layout: &Layout) -> Value {
        let slot = self.create_stack_slot(layout.size(), layout.align());
        self.stack_addr(slot)
    }

    // ── Stack slot API ────────────────────────────────────────────────────────

    /// Allocate a stack slot with the given size and alignment (in bytes). The alignment is
    /// a power of two up to 16. A slot of 16 bytes or more is aligned to 16 whatever it asks.
    pub fn create_stack_slot(&mut self, size: u32, align: u32) -> StackSlot {
        let idx = self.stack_slots.len() as u32;
        self.stack_slots.push(StackSlotData { size, align });
        StackSlot(idx)
    }

    /// Return the address of a stack slot as an I64 value.
    pub fn stack_addr(&mut self, slot: StackSlot) -> Value {
        self.add_op(PseudoOp::StackAddr(slot.0), &[])
    }

    /// Return the address of a global variable or a function as an I64 value. It has to be in the
    /// same program or shared library.
    pub fn global_addr(&mut self, name: &str) -> Value {
        self.symbol_addr(name, SymbolModel::Direct)
    }

    /// [`Self::global_addr`], for a symbol that may be anywhere `model` can reach. Code for a
    /// shared library needs [`SymbolModel::Got`] for what is neither
    /// [`Linkage::Local`] nor [`Linkage::Hidden`]. A call by name needs nothing.
    pub fn symbol_addr(&mut self, name: &str, model: SymbolModel) -> Value {
        self.add_op(PseudoOp::GlobalAddr(name.to_string(), model), &[])
    }

    /// Return the address of the running thread's copy of a thread-local variable as an I64
    /// value. One the module defines has to say so in its `GlobalInfo`.
    pub fn thread_local_addr(&mut self, name: &str, model: TlsModel) -> Value {
        self.add_op(PseudoOp::ThreadLocalAddr(name.to_string(), model), &[])
    }

    /// [`Self::thread_local_addr`], for the code of a shared library, wherever the variable is.
    /// This is a call at every use, of the C library's `__tls_get_addr`.
    pub fn thread_local_addr_in_library(&mut self, name: &str) -> Value {
        let callee = Callee::ThreadLocal(name.to_string());
        self.push_call(callee, &[], &[Type::I64], CallConv::SysV, false)[0]
    }

    // ── Effectful op builders ─────────────────────────────────────────────────

    /// Says which source line everything built from here on is for, up to the next
    /// call. The first one also says where the function itself starts. Returns the
    /// line before, for a caller to go back to.
    pub fn set_line(&mut self, line: u32) -> u32 {
        let header = &mut self.source.header;
        header.line = header.line.or(Line::new(line));
        std::mem::replace(&mut self.egraph.line.number, line)
    }

    /// Opens a scope on the current line, which the code built from here on is in until
    /// [`Self::close_scope`]. Each scope is one stretch of building.
    pub fn open_scope(&mut self) {
        let scope = ScopeId(self.source.scopes.len() as u32);
        self.source.scopes.push(Scope {
            kind: ScopeKind::Block,
            at: self.egraph.line,
        });
        self.egraph.line.scope = Some(scope);
    }

    pub fn close_scope(&mut self) {
        let scope = self.egraph.line.scope.expect("a scope is open");
        self.egraph.line.scope = self.source.scopes[scope.0 as usize].at.scope;
    }

    /// Tells debuggers what the function returns.
    pub fn describe_return(&mut self, ty: SourceTypeId) {
        self.source.header.return_type = Some(ty);
    }

    /// Tells debuggers that `slot` is a variable of the current scope, declared on the
    /// current line. It has to hold the variable's value at every statement, which the
    /// passes above `-O0` do not see to.
    pub fn describe_variable(
        &mut self,
        name: &str,
        ty: SourceTypeId,
        slot: StackSlot,
        is_parameter: bool,
    ) {
        self.source.variables.push(LocalVariable {
            name: name.to_string(),
            ty,
            slot,
            declared: self.egraph.line,
            is_parameter,
        });
    }

    /// Tells debuggers that the module's variable `symbol` is one of the current scope. It has
    /// to have this function for its own.
    pub fn describe_static(&mut self, symbol: &str) {
        self.source.statics.push(StaticVariable {
            symbol: symbol.to_string(),
            scope: self.egraph.line.scope,
        });
    }

    /// Emit a load from `addr` of type `ty`. Returns the loaded value.
    pub fn load(&mut self, addr: Value, ty: Type) -> Value {
        self.push_load(addr, ty, None)
    }

    /// Emit a load of a part of an object, all of which must be readable wherever the
    /// load runs. Returns the loaded value.
    ///
    /// # Panics
    ///
    /// If the part does not lie in the object.
    pub fn load_within(&mut self, addr: Value, ty: Type, within: Within) -> Value {
        let width = ty.byte_size().expect("a loaded type has a size");
        assert!(
            within.offset as usize + width <= within.size as usize,
            "{width} bytes at {within:?}"
        );
        self.push_load(addr, ty, Some(within))
    }

    fn push_load(&mut self, addr: Value, ty: Type, within: Option<Within>) -> Value {
        // Compute a unique ID so that two loads with the same type in the same
        // function get distinct e-classes (the egraph memo deduplicates by op+children).
        let uid = self.next_uid;
        self.next_uid += 1;
        // Create a fresh e-class for the loaded value using a LoadResult placeholder.
        let node = ENode {
            op: Op::Pseudo(PseudoOp::LoadResult(uid, ty.clone())),
            children: smallvec![],
        };
        let load_result = Value(self.egraph.add(node));
        let line = self.egraph.line;
        let block = self.current_block_mut();
        block.ops.push(EffectfulOp::Load {
            line,
            addr: EffOperand::Class(addr.0),
            ty,
            result: EffOperand::Class(load_result.0),
            within,
        });
        load_result
    }

    /// Emit a store of `val` to `addr`.
    pub fn store(&mut self, addr: Value, val: Value) {
        let ty = self.type_of(val);
        let line = self.egraph.line;
        let block = self.current_block_mut();
        block.ops.push(EffectfulOp::Store {
            line,
            addr: EffOperand::Class(addr.0),
            val: EffOperand::Class(val.0),
            ty,
        });
    }

    /// Emits a volatile or atomic access of type `ty` at `addr`, reading `values`
    /// as `op` lists them. Returns what memory held, for an `op` that says.
    pub fn sync(&mut self, op: SyncOp, addr: Value, values: &[Value], ty: Type) -> Option<Value> {
        assert_eq!(values.len(), op.value_count(), "{op:?} with {values:?}");
        assert!(op.has_address(), "{op:?} has no address");
        let args = std::iter::once(&addr).chain(values);
        let args = args.map(|v| EffOperand::Class(v.0)).collect();
        self.push_sync(op, args, ty)
    }

    /// Emits a full memory fence.
    pub fn fence(&mut self) {
        self.push_sync(SyncOp::Fence, Vec::new(), Type::I64);
    }

    /// Emits a fence with acquire and release order, which takes no instruction.
    pub fn compiler_fence(&mut self) {
        self.push_sync(SyncOp::CompilerFence, Vec::new(), Type::I64);
    }

    /// Takes `bytes` bytes, an `I64`, from the stack and returns their address, a multiple of
    /// 16. They are the function's until it returns or calls [`Self::stack_restore`].
    pub fn stack_allocate(&mut self, bytes: Value) -> Value {
        let args = vec![EffOperand::Class(bytes.0)];
        self.push_sync(SyncOp::StackAllocate, args, Type::I64)
            .expect("an allocation has an address")
    }

    /// Where the stack ends now, for [`Self::stack_restore`].
    pub fn stack_save(&mut self) -> Value {
        self.push_sync(SyncOp::StackSave, Vec::new(), Type::I64)
            .expect("the stack ends somewhere")
    }

    /// Frees what [`Self::stack_allocate`] took since `saved` was.
    pub fn stack_restore(&mut self, saved: Value) {
        let args = vec![EffOperand::Class(saved.0)];
        self.push_sync(SyncOp::StackRestore, args, Type::I64);
    }

    /// Runs machine code from outside the compiler on `args`, each in the register that
    /// `code` names for it. Returns its result, of integer type `ty`, if it leaves one.
    ///
    /// # Panics
    ///
    /// If the code needs a register that belongs to the frame or to the compiler, or if two
    /// inputs share one.
    pub fn machine_code(&mut self, code: MachineCode, args: &[Value], ty: Type) -> Option<Value> {
        assert_eq!(args.len(), code.inputs.len(), "one operand per input");
        assert!(ty.is_integer(), "machine code with a result of type {ty:?}");
        if let Some(defect) = code.defect() {
            panic!("{defect}");
        }
        let code = Arc::new(code);
        let op = SyncOp::Asm(AsmOp::new(self.machine_code.len(), &code));
        self.machine_code.push(code);
        let args = args.iter().map(|v| EffOperand::Class(v.0)).collect();
        self.push_sync(op, args, ty)
    }

    /// Runs one processor instruction on `args`, as it lists its operands. Returns its result,
    /// if it has one. `ty` is the type of the value it moves, if it moves one.
    ///
    /// Memory is up to date when it runs, and is read again afterwards.
    ///
    /// # Panics
    ///
    /// If `args` are not as many as its operands, or if a port has no values of type `ty`.
    pub fn instruction(
        &mut self,
        instruction: Instruction,
        args: &[Value],
        ty: Type,
    ) -> Option<Value> {
        self.machine_code(instruction.machine_code(&ty), args, ty)
    }

    fn push_sync(&mut self, op: SyncOp, args: Vec<EffOperand>, ty: Type) -> Option<Value> {
        let result = op.has_result().then(|| {
            let uid = self.next_uid;
            self.next_uid += 1;
            self.add_op(PseudoOp::SyncResult(uid, op, ty.clone()), &[])
        });
        let line = self.egraph.line;
        self.current_block_mut().ops.push(EffectfulOp::Sync {
            line,
            op,
            args,
            ty,
            result: result.map(|r| EffOperand::Class(r.0)),
        });
        result
    }

    /// Emit a call to `func` with the given `args`. Returns Values for each
    /// return type.
    pub fn call(&mut self, func: &str, args: &[Value], ret_tys: &[Type]) -> Vec<Value> {
        self.call_with(func, &passed(args), ret_tys, CallConv::SysV, false)
    }

    /// `call`, for a callee declared with a trailing `...`.
    pub fn call_variadic(&mut self, func: &str, args: &[Value], ret_tys: &[Type]) -> Vec<Value> {
        self.call_with(func, &passed(args), ret_tys, CallConv::SysV, true)
    }

    /// `call`, for a callee that follows `conv`, which has to be what the callee's
    /// [`Function::conv`] says.
    pub fn call_with(
        &mut self,
        func: &str,
        args: &[Arg],
        ret_tys: &[Type],
        conv: CallConv,
        variadic: bool,
    ) -> Vec<Value> {
        let callee = Callee::Symbol(func.to_string());
        self.push_call(callee, args, ret_tys, conv, variadic)
    }

    /// `call_with`, for the function whose address `address` is, as
    /// [`global_addr`](Self::global_addr) of its name gives it.
    pub fn call_value(
        &mut self,
        address: Value,
        args: &[Arg],
        ret_tys: &[Type],
        conv: CallConv,
        variadic: bool,
    ) -> Vec<Value> {
        let callee = Callee::Value(EffOperand::Class(address.0));
        self.push_call(callee, args, ret_tys, conv, variadic)
    }

    /// Leaves the function by a jump to `callee`, which then returns to this function's
    /// caller. Takes no stack however many such calls follow each other.
    ///
    /// The callee follows this function's convention and returns what this function does.
    /// Its arguments may not take more room on the stack than this function's own, and it may
    /// not reach this function's stack slots, which are gone when it starts. Compiling fails
    /// where the first two do not hold. Nothing checks the last.
    ///
    /// Panics if the block is already terminated.
    pub fn tail_call(&mut self, func: &str, args: &[Arg], conv: CallConv) {
        self.push_tail_call(Callee::Symbol(func.to_string()), args, conv);
    }

    /// `tail_call`, for the function whose address `address` is.
    pub fn tail_call_value(&mut self, address: Value, args: &[Arg], conv: CallConv) {
        self.push_tail_call(Callee::Value(EffOperand::Class(address.0)), args, conv);
    }

    fn push_tail_call(&mut self, callee: Callee, args: &[Arg], conv: CallConv) {
        let ret_tys = self.return_types.clone();
        let results = self.push_call(callee, args, &ret_tys, conv, false);
        let Some(EffectfulOp::Call { must_tail, .. }) = self.current_block_mut().ops.last_mut()
        else {
            unreachable!("a call was just added");
        };
        *must_tail = true;
        self.ret_values(&results);
    }

    fn push_call(
        &mut self,
        callee: Callee,
        args: &[Arg],
        ret_tys: &[Type],
        conv: CallConv,
        variadic: bool,
    ) -> Vec<Value> {
        // Pre-compute UIDs for CallResult nodes before any closures capture &mut self.
        let uid_base = self.next_uid;
        self.next_uid += ret_tys.len() as u32;

        // Create a CallResult placeholder node for each return value.
        // Each result gets a globally unique UID to prevent the egraph from merging
        // return values of different calls that happen to have the same type.
        let ret_vals: Vec<Value> = PseudoOp::call_results(uid_base, conv, ret_tys)
            .into_iter()
            .map(|result| Value(self.egraph.add_op(result, &[])))
            .collect();

        // Collect ClassIds of the CallResult nodes for storage in the effectful op.
        let result_class_ids: Vec<ClassId> = ret_vals.iter().map(|v| v.0).collect();

        // Derive argument types from the egraph's per-class type info.
        let arg_tys: Vec<ArgType> = args
            .iter()
            .map(|arg| match *arg {
                Arg::Value(v) => ArgType::Value(self.type_of(v)),
                Arg::CopyOf { bytes, .. } => ArgType::Copy { bytes },
            })
            .collect();

        let line = self.egraph.line;
        let block = self.current_block_mut();
        block.ops.push(EffectfulOp::Call {
            line,
            callee,
            args: args
                .iter()
                .map(|arg| EffOperand::Class(arg.value().0))
                .collect(),
            arg_tys,
            ret_tys: ret_tys.to_vec(),
            results: result_class_ids
                .iter()
                .map(|&c| EffOperand::Class(c))
                .collect(),
            conv,
            variadic,
            must_tail: false,
        });
        ret_vals
    }

    /// Emit a conditional branch.
    ///
    /// Panics if the block is already terminated. Arg counts are validated
    /// at `finalize()` time (deferred to support the SSA variable API which
    /// may add block params after terminators are emitted).
    pub fn branch(
        &mut self,
        cond: Value,
        bb_true: BlockId,
        bb_false: BlockId,
        true_args: &[Value],
        false_args: &[Value],
    ) {
        let current = self.current_block.expect("no current block set");
        // Look up the Icmp CC from the cond's e-class before borrowing the block mutably.
        // If no Icmp is found (bare truthiness test), default to Ne (test != 0).
        let cc = {
            let canon = self.egraph.unionfind.find_immutable(cond.0);
            let class = self.egraph.class(canon);
            class
                .nodes
                .iter()
                .find_map(|n| match &n.op {
                    Op::Pure(PureOp::Icmp(cc)) | Op::Pure(PureOp::Fcmp(cc)) => Some(*cc),
                    _ => None,
                })
                .unwrap_or(CondCode::Ne)
        };
        let (cond, cc) = self.canonical_flags(cc, cond);
        let line = self.egraph.line;
        self.terminate(EffectfulOp::Branch {
            line,
            cond: EffOperand::Class(cond.0),
            cc,
            bb_true,
            bb_false,
            true_args: TermArgs::classes(true_args.iter().map(|v| v.0)),
            false_args: TermArgs::classes(false_args.iter().map(|v| v.0)),
        });

        // Record predecessor edges.
        self.predecessors
            .entry(bb_true)
            .or_default()
            .push((current, PredEdge::BranchTrue));
        self.predecessors
            .entry(bb_false)
            .or_default()
            .push((current, PredEdge::BranchFalse));
    }

    /// Emit an unconditional jump to `target` with arguments.
    ///
    /// Panics if the block is already terminated. Arg counts are validated
    /// at `finalize()` time (deferred to support the SSA variable API).
    pub fn jump(&mut self, target: BlockId, args: &[Value]) {
        let current = self.current_block.expect("no current block set");
        self.terminate(EffectfulOp::Jump {
            target,
            args: TermArgs::classes(args.iter().map(|v| v.0)),
        });

        // Record predecessor edge.
        self.predecessors
            .entry(target)
            .or_default()
            .push((current, PredEdge::Jump));
    }

    /// Says that the current block, which has ended, hardly ever goes on to `target`.
    ///
    /// A block that is reached in no other way is laid out behind all the others.
    pub fn mark_rare(&mut self, target: BlockId) {
        let from = self.current_block.expect("no current block set");
        self.rare_edges.insert((from, target));
    }

    /// Emit a return with an optional value.
    ///
    /// Panics if the block is already terminated.
    pub fn ret(&mut self, val: Option<Value>) {
        self.ret_values(val.as_slice());
    }

    /// Emits a return with a value for each of the function's return types, which can be two.
    ///
    /// Panics if the block is already terminated.
    pub fn ret_values(&mut self, vals: &[Value]) {
        let line = self.egraph.line;
        self.terminate(EffectfulOp::Ret {
            line,
            vals: vals.iter().map(|v| EffOperand::Class(v.0)).collect(),
        });
    }

    /// Ends the current block with an op whose edges the caller records.
    pub(crate) fn terminate(&mut self, terminator: EffectfulOp) {
        let block = self.current_block_mut();
        assert!(
            !block.terminated,
            "block {} already has a terminator",
            block.id
        );
        block.ops.push(terminator);
        block.terminated = true;
    }

    /// The line that what is built now is for.
    pub(crate) fn current_line(&self) -> Line {
        self.egraph.line
    }

    /// Records the current block as the one way into `target`, by a [`EffectfulOp::Switch`].
    pub(crate) fn enter_only_from_here(&mut self, target: BlockId) {
        let current = self.current_block.expect("no current block set");
        self.predecessors
            .insert(target, vec![(current, PredEdge::Switch)]);
        self.seal_block(target);
    }

    // ── Finalize ──────────────────────────────────────────────────────────────

    /// Validate and finalize the function.
    ///
    /// The resulting `Function` contains the e-graph in `func.egraph` and is
    /// ready to be passed to `compile()`.
    pub fn finalize(mut self) -> Result<Function, BuildError> {
        // What a pass makes is for no line unless the pass says so.
        self.egraph.line = Line::NONE;
        if self.blocks.is_empty() {
            return Err(BuildError::NoBlocks);
        }

        for (slot, data) in self.stack_slots.iter().enumerate() {
            if !data.align.is_power_of_two() || data.align > STACK_ALIGN {
                return Err(BuildError::StackSlotAlign {
                    slot: StackSlot(slot as u32),
                    align: data.align,
                });
            }
        }

        // Validate every block has a terminator.
        for block in &self.blocks {
            if !block.terminated {
                return Err(BuildError::NoTerminator { block: block.id });
            }
        }

        // Validate all blocks are sealed (only when variable API is in use).
        if self.next_var > 0 {
            for block in &self.blocks {
                if !self.sealed_blocks.contains(&block.id) {
                    return Err(BuildError::UnsealedBlock { block: block.id });
                }
            }
        }

        // Build a block_id -> param count map for O(1) arg count validation.
        let block_param_count: HashMap<BlockId, usize> = self
            .blocks
            .iter()
            .map(|b| (b.id, b.param_types.len()))
            .collect();

        // Validate arg counts match target block param counts (deferred from jump/branch).
        for block in &self.blocks {
            if let Some(term) = block.ops.last() {
                match term {
                    EffectfulOp::Jump { target, args } => {
                        let expected = block_param_count.get(target).copied().unwrap_or(0);
                        if args.len() != expected {
                            return Err(BuildError::ArgCountMismatch {
                                block: *target,
                                expected,
                                got: args.len(),
                            });
                        }
                    }
                    EffectfulOp::Branch {
                        bb_true,
                        bb_false,
                        true_args,
                        false_args,
                        ..
                    } => {
                        let true_expected = block_param_count.get(bb_true).copied().unwrap_or(0);
                        if true_args.len() != true_expected {
                            return Err(BuildError::ArgCountMismatch {
                                block: *bb_true,
                                expected: true_expected,
                                got: true_args.len(),
                            });
                        }
                        let false_expected = block_param_count.get(bb_false).copied().unwrap_or(0);
                        if false_args.len() != false_expected {
                            return Err(BuildError::ArgCountMismatch {
                                block: *bb_false,
                                expected: false_expected,
                                got: false_args.len(),
                            });
                        }
                    }
                    _ => {}
                }
            }
        }

        // Entry block (block 0) must have no params.
        // (We enforce this at construction; assert here as a safety check.)
        debug_assert!(self.blocks[0].param_types.is_empty());

        // Convert BlockData -> BasicBlock.
        let rare = rare_blocks(&self.predecessors, &self.rare_edges, self.blocks.len());
        let basic_blocks: Vec<BasicBlock> = self
            .blocks
            .into_iter()
            .map(|bd| BasicBlock {
                id: bd.id,
                param_types: bd.param_types,
                param_vregs: Vec::new(),
                rare: rare[bd.id as usize],
                ops: bd.ops,
            })
            .collect();

        let param_class_ids: Vec<crate::ir::op::ClassId> =
            self.entry_params.iter().map(|v| v.0).collect();

        let func = Function {
            name: self.name,
            param_types: self.param_types,
            return_types: self.return_types,
            conv: CallConv::default(),
            blocks: basic_blocks,
            param_class_ids,
            egraph: Some(self.egraph),
            source: self.source,
            stack_slots: self.stack_slots,
            machine_code: self.machine_code,
            inlining: Inlining::default(),
            calls_returning_twice: false,
            linkage: Linkage::default(),
            placement: Placement::default(),
            next_block_id: self.next_block_id,
        };

        Ok(func)
    }
}

/// Put a constant comparison operand on the right.
///
/// x86's `cmp r, imm` takes its immediate as the second operand, so a compare
/// against a constant left-hand side would have to materialize the constant
/// into a register. Swapping the operands and the condition puts it where the
/// `X86CmpI` isel rule can match it.
///
/// The swap happens where the flags are read rather than as an e-graph rewrite because an `Icmp`'s
/// condition code is read from its e-class -- by [`FunctionBuilder::branch`] and by
/// the `Select` isel rule -- independently of which node extraction picks. Two
/// `Icmp` nodes with different codes in one class would make that read
/// ambiguous, so the operand order is a normal form the node is built in, not
/// an equality the e-graph knows.
fn canonical_icmp_operands(
    egraph: &EGraph,
    cc: CondCode,
    a: Value,
    b: Value,
) -> (CondCode, Value, Value) {
    // Both constant is left alone: constant folding owns that case.
    let (Some((v, _)), None) = (egraph.get_constant(a.0), egraph.get_constant(b.0)) else {
        return (cc, a, b);
    };
    match (i32::try_from(v), cc.swapped()) {
        (Ok(_), Some(swapped)) => (swapped, b, a),
        _ => (cc, a, b),
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;

    /// Asserts what `op` gives for two I32 constants.
    fn folds_to(
        op: fn(&mut FunctionBuilder, Value, Value) -> Value,
        (a, b): (i64, i64),
        expected: Option<i64>,
    ) {
        let mut builder = FunctionBuilder::new("f", &[], &[]);
        let [x, y] = [a, b].map(|k| builder.iconst(k, Type::I32));
        let result = op(&mut builder, x, y);
        let constant = builder.egraph.get_constant(result.0);
        assert_eq!(constant.map(|(k, _)| k), expected, "{a} and {b}");
    }

    #[test]
    fn arithmetic_on_constants_is_a_constant() {
        folds_to(FunctionBuilder::sub, (0, 1), Some(-1));
        folds_to(
            FunctionBuilder::add,
            (i32::MAX.into(), 1),
            Some(i32::MIN.into()),
        );
        folds_to(FunctionBuilder::udiv, (-1, 2), Some(i32::MAX.into()));
        folds_to(FunctionBuilder::sdiv, (-7, 2), Some(-3));
    }

    #[test]
    fn an_undefined_division_is_left_to_run() {
        folds_to(FunctionBuilder::sdiv, (1, 0), None);
        folds_to(FunctionBuilder::urem, (1, 0), None);
    }

    /// Code after a `return` may read a variable, and has no path to a value of it.
    #[test]
    fn a_variable_is_zero_where_nothing_jumps() {
        let mut builder = FunctionBuilder::new("dead", &[Type::I64], &[Type::I64]);
        let param = builder.params()[0];
        let var = builder.declare_var(Type::I64);
        builder.def_var(var, param);
        builder.ret(Some(param));
        let dead = builder.create_block();
        builder.set_block(dead);
        builder.seal_block(dead);
        let value = builder.use_var(var);
        builder.ret(Some(value));
        assert!(builder.finalize().unwrap().is_well_formed());
    }

    // Build add(a, b) function, finalize succeeds.
    #[test]
    fn build_add_function() {
        let mut builder = FunctionBuilder::new("add", &[Type::I64, Type::I64], &[Type::I64]);
        let params = builder.params().to_vec();
        let a = params[0];
        let b = params[1];
        let sum = builder.add(a, b);
        builder.ret(Some(sum));

        let result = builder.finalize();
        assert!(
            result.is_ok(),
            "finalize should succeed: {:?}",
            result.err()
        );
        let func = result.unwrap();
        assert_eq!(func.name, "add");
        assert_eq!(func.param_types, [Type::I64.into(), Type::I64.into()]);
        assert_eq!(func.return_types, vec![Type::I64]);
        assert!(func.is_well_formed());
    }

    // Build function with conditional branch and block params.
    #[test]
    fn build_conditional_branch() {
        let mut builder = FunctionBuilder::new("max", &[Type::I64, Type::I64], &[Type::I64]);
        let params = builder.params().to_vec();
        let a = params[0];
        let b = params[1];

        // Create merge block that takes the result.
        let (merge_block, merge_params) = builder.create_block_with_params(&[Type::I64]);
        let result_param = merge_params[0];

        // Emit comparison and branch in entry block.
        let flags = builder.icmp(CondCode::Sgt, a, b);
        builder.branch(flags, merge_block, merge_block, &[a], &[b]);

        // Emit return in merge block.
        builder.set_block(merge_block);
        builder.ret(Some(result_param));

        let result = builder.finalize();
        assert!(
            result.is_ok(),
            "finalize should succeed: {:?}",
            result.err()
        );
        let func = result.unwrap();
        assert!(func.is_well_formed());
        assert_eq!(func.blocks.len(), 2);
    }

    // Build invalid function (no terminator) -> error.
    #[test]
    fn no_terminator_returns_error() {
        let builder = FunctionBuilder::new("broken", &[Type::I64], &[]);
        let _p = builder.params()[0];
        // Intentionally omit the terminator.

        let result = builder.finalize();
        assert!(
            result.is_err(),
            "finalize should fail when block has no terminator"
        );
        let err = result.err().unwrap();
        assert!(
            matches!(err, BuildError::NoTerminator { block: 0 }),
            "expected NoTerminator for block 0, got {err}"
        );
    }

    // Double-terminator panics.
    #[test]
    #[should_panic(expected = "already has a terminator")]
    fn double_terminator_panics() {
        let mut builder = FunctionBuilder::new("double_term", &[], &[]);
        builder.ret(None);
        builder.ret(None); // should panic
    }

    // Jump arg count mismatch detected at finalize.
    #[test]
    fn jump_arg_count_mismatch_at_finalize() {
        let mut builder = FunctionBuilder::new("mismatch", &[Type::I64], &[]);
        let params = builder.params().to_vec();
        let (bb2, _params2) = builder.create_block_with_params(&[Type::I64, Type::I64]);
        // Jump with only 1 arg when 2 expected.
        builder.jump(bb2, &[params[0]]);
        builder.set_block(bb2);
        builder.ret(None);
        let result = builder.finalize();
        assert!(
            matches!(result, Err(BuildError::ArgCountMismatch { .. })),
            "expected ArgCountMismatch, got {result:?}"
        );
    }

    #[test]
    fn current_block_returns_entry() {
        let builder = FunctionBuilder::new("test", &[], &[]);
        assert_eq!(builder.current_block(), Some(0));
    }

    #[test]
    fn is_current_block_terminated_false_then_true() {
        let mut builder = FunctionBuilder::new("test", &[], &[]);
        assert!(!builder.is_current_block_terminated());
        builder.ret(None);
        assert!(builder.is_current_block_terminated());
    }

    #[test]
    fn neg_emits_sub_zero() {
        let mut builder = FunctionBuilder::new("neg_test", &[Type::I64], &[Type::I64]);
        let p = builder.params()[0];
        let n = builder.neg(p);
        builder.ret(Some(n));
        let result = builder.finalize();
        assert!(result.is_ok(), "{:?}", result.err());
    }

    #[test]
    fn const_i64_shorthand() {
        let mut builder = FunctionBuilder::new("const_test", &[], &[Type::I64]);
        let v = builder.const_i64(42);
        builder.ret(Some(v));
        let result = builder.finalize();
        assert!(result.is_ok(), "{:?}", result.err());
    }

    #[test]
    fn icmp_val_returns_i64() {
        let mut builder =
            FunctionBuilder::new("icmp_val_test", &[Type::I64, Type::I64], &[Type::I64]);
        let params = builder.params().to_vec();
        let r = builder.icmp_val(CondCode::Slt, params[0], params[1]);
        builder.ret(Some(r));
        let result = builder.finalize();
        assert!(result.is_ok(), "{:?}", result.err());
    }

    // create_block_with_params returns correct number of values.
    #[test]
    fn block_params_returned() {
        let mut builder = FunctionBuilder::new("params_test", &[], &[]);
        let (bb1, params) = builder.create_block_with_params(&[Type::I64, Type::I64]);
        assert_eq!(params.len(), 2);

        // Finalize entry block with a jump supplying the params.
        let v1 = builder.iconst(1, Type::I64);
        let v2 = builder.iconst(2, Type::I64);
        builder.jump(bb1, &[v1, v2]);

        builder.set_block(bb1);
        let result_val = builder.add(params[0], params[1]);
        builder.ret(Some(result_val));

        let result = builder.finalize();
        assert!(result.is_ok(), "{:?}", result.err());
    }

    // ── Variable API tests ───────────────────────────────────────────────────

    #[test]
    fn var_api_straight_line() {
        let mut b = FunctionBuilder::new("test", &[], &[Type::I64]);
        let x = b.declare_var(Type::I64);
        let five = b.iconst(5, Type::I64);
        b.def_var(x, five);
        let val = b.use_var(x);
        b.ret(Some(val));
        let f = b.finalize();
        assert!(f.is_ok(), "{:?}", f.err());
    }

    #[test]
    fn var_api_diamond() {
        let mut b = FunctionBuilder::new("test", &[Type::I64], &[Type::I64]);
        let p = b.params()[0];
        let x = b.declare_var(Type::I64);
        b.def_var(x, p);

        let zero = b.iconst(0, Type::I64);
        let cond = b.icmp(CondCode::Sgt, p, zero);
        let bb_then = b.create_block();
        let bb_else = b.create_block();
        let bb_merge = b.create_block();

        b.branch(cond, bb_then, bb_else, &[], &[]);

        // Then: redefine x
        b.set_block(bb_then);
        b.seal_block(bb_then);
        let ten = b.iconst(10, Type::I64);
        b.def_var(x, ten);
        b.jump(bb_merge, &[]);

        // Else: x not modified
        b.set_block(bb_else);
        b.seal_block(bb_else);
        b.jump(bb_merge, &[]);

        // Merge: use_var should create a block param
        b.seal_block(bb_merge);
        b.set_block(bb_merge);
        let result = b.use_var(x);
        b.ret(Some(result));

        let f = b.finalize();
        assert!(f.is_ok(), "{:?}", f.err());
        let func = f.unwrap();
        // Merge block should have 1 block param (the phi for x)
        assert_eq!(func.blocks[3].param_types.len(), 1);
    }

    #[test]
    fn var_api_while_loop() {
        let mut b = FunctionBuilder::new("test", &[Type::I64], &[Type::I64]);
        let n = b.params()[0];
        let i_var = b.declare_var(Type::I64);
        let acc_var = b.declare_var(Type::I64);
        let zero = b.iconst(0, Type::I64);
        b.def_var(i_var, zero);
        b.def_var(acc_var, zero);

        let header = b.create_block();
        let body = b.create_block();
        let exit = b.create_block();

        b.jump(header, &[]);

        // Header (don't seal yet -- back edge not known)
        b.set_block(header);
        let i = b.use_var(i_var);
        let cond = b.icmp(CondCode::Slt, i, n);
        b.branch(cond, body, exit, &[], &[]);

        // Body
        b.set_block(body);
        b.seal_block(body);
        let acc = b.use_var(acc_var);
        let i = b.use_var(i_var);
        let new_acc = b.add(acc, i);
        let one = b.iconst(1, Type::I64);
        let new_i = b.add(i, one);
        b.def_var(acc_var, new_acc);
        b.def_var(i_var, new_i);
        b.jump(header, &[]);

        // Now seal header (both predecessors known)
        b.seal_block(header);

        // Exit
        b.set_block(exit);
        b.seal_block(exit);
        let result = b.use_var(acc_var);
        b.ret(Some(result));

        let f = b.finalize();
        assert!(f.is_ok(), "{:?}", f.err());
    }

    #[test]
    fn var_api_trivial_phi_elimination() {
        let mut b = FunctionBuilder::new("test", &[Type::I64], &[Type::I64]);
        let p = b.params()[0];
        let x = b.declare_var(Type::I64);
        b.def_var(x, p);

        let zero = b.iconst(0, Type::I64);
        let cond = b.icmp(CondCode::Sgt, p, zero);
        let bb_then = b.create_block();
        let bb_else = b.create_block();
        let bb_merge = b.create_block();

        b.branch(cond, bb_then, bb_else, &[], &[]);

        // Neither branch modifies x
        b.set_block(bb_then);
        b.seal_block(bb_then);
        b.jump(bb_merge, &[]);

        b.set_block(bb_else);
        b.seal_block(bb_else);
        b.jump(bb_merge, &[]);

        b.seal_block(bb_merge);
        b.set_block(bb_merge);
        let result = b.use_var(x);
        b.ret(Some(result));

        let f = b.finalize();
        assert!(f.is_ok(), "{:?}", f.err());
        // The trivial phi should have been eliminated via e-graph union,
        // but the block param may still exist structurally. What matters
        // is that the function compiles correctly.
    }

    #[test]
    fn var_api_unsealed_block_error() {
        let mut b = FunctionBuilder::new("test", &[], &[Type::I64]);
        let x = b.declare_var(Type::I64);
        let zero = b.iconst(0, Type::I64);
        b.def_var(x, zero);
        let block = b.create_block();
        b.jump(block, &[]);
        b.set_block(block);
        let val = b.use_var(x);
        b.ret(Some(val));
        // block is never sealed
        let result = b.finalize();
        assert!(
            matches!(result, Err(BuildError::UnsealedBlock { .. })),
            "expected UnsealedBlock, got {result:?}"
        );
    }

    #[test]
    #[should_panic(expected = "undefined variable")]
    fn var_api_undefined_variable_panics() {
        let mut b = FunctionBuilder::new("test", &[], &[Type::I64]);
        let x = b.declare_var(Type::I64);
        // Never define x, try to use it in entry block
        let _ = b.use_var(x);
    }

    #[test]
    fn var_api_multiple_defs_same_block() {
        // Last write wins within a block
        let mut b = FunctionBuilder::new("test", &[], &[Type::I64]);
        let x = b.declare_var(Type::I64);
        let one = b.iconst(1, Type::I64);
        let two = b.iconst(2, Type::I64);
        b.def_var(x, one);
        b.def_var(x, two);
        let val = b.use_var(x);
        b.ret(Some(val));
        let f = b.finalize();
        assert!(f.is_ok(), "{:?}", f.err());
    }

    /// A select reads a comparison with a constant on the left through the
    /// swapped comparison and the swapped condition, together.
    #[test]
    fn a_select_on_a_constant_lhs_swaps_the_comparison_and_the_condition() {
        let mut b = FunctionBuilder::new("test", &[Type::I64], &[Type::I64]);
        let x = b.params()[0];
        let five = b.iconst(5, Type::I64);
        let flags = b.icmp(CondCode::Slt, five, x);
        let v = b.select(CondCode::Slt, flags, x, five);

        let node = |v: ClassId| {
            let canon = b.egraph.unionfind.find_immutable(v);
            b.egraph.class(canon).nodes[0].clone()
        };
        let select = node(v.0);
        assert_eq!(select.op, Op::Pure(PureOp::Select(CondCode::Sgt)));
        let node = node(select.children[0]);
        assert_eq!(node.op, Op::Pure(PureOp::Icmp(CondCode::Sgt)));
        assert_eq!(node.children[0], x.0);
        assert_eq!(node.children[1], five.0);
    }

    /// Two source spellings of one comparison are one e-class, so the
    /// comparison is emitted once.
    #[test]
    fn icmp_both_operand_orders_share_an_e_class() {
        let mut b = FunctionBuilder::new("test", &[Type::I64], &[Type::I64]);
        let x = b.params()[0];
        let five = b.iconst(5, Type::I64);
        let (lhs_const, _) = b.icmp_canonical(CondCode::Slt, five, x);
        let (rhs_const, _) = b.icmp_canonical(CondCode::Sgt, x, five);
        assert_eq!(
            b.egraph.unionfind.find_immutable(lhs_const.0),
            b.egraph.unionfind.find_immutable(rhs_const.0)
        );
    }

    /// A constant too wide for a `cmp r, imm32` gains nothing from the swap,
    /// and two constants are constant folding's business.
    #[test]
    fn icmp_keeps_its_operand_order_when_the_swap_buys_nothing() {
        let mut b = FunctionBuilder::new("test", &[Type::I64], &[Type::I64]);
        let x = b.params()[0];
        let wide = b.iconst(i64::from(i32::MAX) + 1, Type::I64);
        let (flags, _) = b.icmp_canonical(CondCode::Slt, wide, x);
        let canon = b.egraph.unionfind.find_immutable(flags.0);
        let node = b.egraph.class(canon).nodes[0].clone();
        assert_eq!(node.op, Op::Pure(PureOp::Icmp(CondCode::Slt)));
        assert_eq!(node.children[0], wide.0);
    }

    /// Swapping the operands twice is the identity, for every code that has a
    /// swapped form.
    #[test]
    fn swapping_a_condition_code_twice_is_the_identity() {
        use CondCode::*;
        for cc in [Eq, Ne, Slt, Sle, Sgt, Sge, Ult, Ule, Ugt, Uge] {
            let swapped = cc.swapped().expect("integer codes swap");
            assert_eq!(swapped.swapped(), Some(cc), "{cc:?}");
        }
        for cc in [Parity, NotParity, OrdEq, UnordNe] {
            assert_eq!(cc.swapped(), None, "{cc:?}");
        }
    }
}
