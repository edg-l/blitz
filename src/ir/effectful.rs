use smallvec::{SmallVec, smallvec};

use super::machine_code::AsmOp;
use super::source::Line;
use crate::egraph::extract::VReg;
use crate::ir::call_conv::{ArgType, CallConv};
use crate::ir::condcode::CondCode;
use crate::ir::op::ClassId;
use crate::ir::types::Type;
use crate::x86::inst::AluOp;

pub type Symbol = String;
pub type BlockId = u32;

/// What a call calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Callee {
    /// The function of this name.
    Symbol(Symbol),
    /// The function whose address this value is.
    Value(EffOperand),
    /// The one that returns the address of the running thread's copy of this thread-local
    /// variable. It takes no arguments and returns an `I64`.
    ThreadLocal(Symbol),
}

impl Callee {
    pub fn symbol(&self) -> Option<&Symbol> {
        match self {
            Callee::Symbol(name) => Some(name),
            Callee::Value(_) | Callee::ThreadLocal(_) => None,
        }
    }

    pub fn value(&self) -> Option<&EffOperand> {
        match self {
            Callee::Symbol(_) | Callee::ThreadLocal(_) => None,
            Callee::Value(address) => Some(address),
        }
    }

    pub fn value_mut(&mut self) -> Option<&mut EffOperand> {
        match self {
            Callee::Symbol(_) | Callee::ThreadLocal(_) => None,
            Callee::Value(address) => Some(address),
        }
    }
}

impl std::fmt::Display for Callee {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Callee::Symbol(name) => write!(f, "{name}"),
            Callee::Value(address) => write!(f, "*{:?}", address.class()),
            Callee::ThreadLocal(name) => write!(f, "thread_local({name})"),
        }
    }
}

/// One block argument after linearization has chosen its storage.
///
/// Both fields, because they answer different questions and neither is
/// derivable from the other. `vreg` is which register carries the value here;
/// `class` is which expression it is, which lowering asks to tell an argument
/// that *is* the parameter it feeds from one that merely equals it. Nothing
/// resolves `class` to a VReg -- that is what `vreg` already is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermArg {
    pub class: ClassId,
    pub vreg: VReg,
}

/// One operand of a non-terminator effectful op, after linearization has chosen
/// which register carries it.
///
/// The single-operand form of [`TermArgs`], for the same reason and with the
/// same discriminant: a `ClassId` is expression identity and has no position,
/// while "which register holds this value here" is a per-block fact. Committing
/// linearization's choice into the CFG leaves one resolution instead of one per
/// consumer.
///
/// `Committed` keeps the class beside the VReg because they answer different
/// questions and neither is derivable from the other: the class is what every
/// pass before linearization reads and what canonicalization rewrites, the VReg
/// is what the schedule carries.
///
/// Like `TermArgs::Committed`, this records what linearization decided and is
/// not the authority past the splitter, which routes an operand through a slot
/// or a reload. The post-split carrier is the barrier instruction's role
/// operands, which every rewrite preserves by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffOperand {
    Class(ClassId),
    Committed {
        class: ClassId,
        vreg: VReg,
    },
    /// A Load or Store address computed inside the access itself.
    Folded(FoldedAddr),
}

/// A Load or Store address committed as its components rather than a register.
///
/// Linearization commits this form when the address class extracts to
/// `PureOp::Addr` and the block computes it itself: the access encodes
/// `[base + index*scale + disp]`, so the address never occupies a register of
/// its own, and only `base` (when it is one) and `index` are read at the access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoldedAddr {
    pub class: ClassId,
    pub base: FoldedBase,
    pub index: Option<VReg>,
    pub scale: u8,
    pub disp: i32,
}

/// Where a folded address's base comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldedBase {
    Reg(VReg),
    /// A user stack slot (`PseudoOp::StackAddr`): the frame register plus the
    /// slot's offset, which needs no register either.
    StackSlot(u32),
}

impl FoldedAddr {
    /// The VRegs the access reads, base first: the barrier's role operands.
    pub fn role_vregs(&self) -> Vec<VReg> {
        let base = match self.base {
            FoldedBase::Reg(v) => Some(v),
            FoldedBase::StackSlot(_) => None,
        };
        base.into_iter().chain(self.index).collect()
    }
}

impl EffOperand {
    /// The class, whichever form the operand is in.
    pub fn class(&self) -> ClassId {
        match self {
            EffOperand::Class(cid) => *cid,
            EffOperand::Committed { class, .. } => *class,
            EffOperand::Folded(f) => f.class,
        }
    }

    /// The class, mutably, whichever form the operand is in.
    pub fn class_mut(&mut self) -> &mut ClassId {
        match self {
            EffOperand::Class(cid) => cid,
            EffOperand::Committed { class, .. } => class,
            EffOperand::Folded(f) => &mut f.class,
        }
    }

    /// The VReg linearization chose, or `None` before the commit.
    ///
    /// Every caller runs after it and could unwrap; returning an option keeps a
    /// pass that is moved before it from reading the absence as "this op has no
    /// operand".
    ///
    /// `None` for a folded address too: no register holds it. Its components
    /// are [`Self::role_vregs`].
    pub fn vreg(&self) -> Option<VReg> {
        match self {
            EffOperand::Class(_) | EffOperand::Folded(_) => None,
            EffOperand::Committed { vreg, .. } => Some(*vreg),
        }
    }

    /// The VRegs this operand contributes to its barrier's role operands, in
    /// order: one for a committed operand, base then index for a folded address,
    /// none before the commit.
    pub fn role_vregs(&self) -> Vec<VReg> {
        match self {
            EffOperand::Class(_) => Vec::new(),
            EffOperand::Committed { vreg, .. } => vec![*vreg],
            EffOperand::Folded(f) => f.role_vregs(),
        }
    }

    /// Drop back to `Class`, keeping the class the operand carries.
    ///
    /// For a pass that changes the CFG after the commit and hands it back to
    /// linearization: the class is still what the operand *is*, while the VReg
    /// describes a linearization that is about to be replaced.
    pub fn uncommit(&mut self) {
        *self = EffOperand::Class(self.class());
    }
}

/// The values a terminator passes to one successor, as block arguments.
///
/// `Classes` while the IR is still being transformed, `Committed` once
/// linearization has chosen which register carries each value.
///
/// A `ClassId` is expression identity and has no position, while a block
/// argument needs occurrence identity -- which register holds this value, in
/// this block, at this point. One e-class maps to several VRegs and which one is
/// right depends on the block, so a consumer holding only the class has to
/// reconstruct the answer from a position-keyed map. Committing the choice into
/// the CFG the moment linearization makes it leaves one resolution instead of
/// one per consumer.
///
/// One discriminant per argument list, so a half-committed list cannot be built.
///
/// `Committed` records what linearization decided and is not maintained past the
/// splitter: slot routing takes an argument out of the register file entirely,
/// which a list of VRegs cannot express. The post-split carrier is
/// `Op::TerminatorArgs`, whose operands are tagged with argument indices and so
/// can be missing one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TermArgs {
    Classes(Vec<ClassId>),
    Committed(Vec<TermArg>),
}

impl Default for TermArgs {
    fn default() -> Self {
        TermArgs::Classes(Vec::new())
    }
}

impl TermArgs {
    /// An argument list of `ClassId`s, the form every pass before linearization
    /// builds and reads.
    pub fn classes(cids: impl IntoIterator<Item = ClassId>) -> Self {
        TermArgs::Classes(cids.into_iter().collect())
    }

    pub fn len(&self) -> usize {
        match self {
            TermArgs::Classes(v) => v.len(),
            TermArgs::Committed(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `ClassId`s, in argument order, whichever form the list is in.
    pub fn class_ids(&self) -> impl Iterator<Item = ClassId> + '_ {
        let (pre, post) = match self {
            TermArgs::Classes(v) => (Some(v.iter().copied()), None),
            TermArgs::Committed(v) => (None, Some(v.iter().map(|a| a.class))),
        };
        pre.into_iter().flatten().chain(post.into_iter().flatten())
    }

    /// The `ClassId`s, for a caller that runs before the commit by construction.
    ///
    /// # Panics
    /// If the list has been committed.
    pub fn expect_classes(&self) -> &[ClassId] {
        match self {
            TermArgs::Classes(v) => v.as_slice(),
            TermArgs::Committed(_) => {
                panic!("terminator arguments are already committed")
            }
        }
    }

    pub fn expect_classes_mut(&mut self) -> &mut Vec<ClassId> {
        match self {
            TermArgs::Classes(v) => v,
            TermArgs::Committed(_) => {
                panic!("terminator arguments are already committed")
            }
        }
    }

    /// The `ClassId`s, mutably, whichever form the list is in.
    pub fn class_ids_mut(&mut self) -> impl Iterator<Item = &mut ClassId> {
        let (pre, post) = match self {
            TermArgs::Classes(v) => (Some(v.iter_mut()), None),
            TermArgs::Committed(v) => (None, Some(v.iter_mut().map(|a| &mut a.class))),
        };
        pre.into_iter().flatten().chain(post.into_iter().flatten())
    }

    /// The committed arguments, or `None` before the commit.
    ///
    /// Every caller runs after it and could unwrap; returning an option keeps a
    /// pass that is moved before it from reading an empty list as "this edge
    /// passes nothing".
    pub fn as_committed(&self) -> Option<&[TermArg]> {
        match self {
            TermArgs::Classes(_) => None,
            TermArgs::Committed(v) => Some(v.as_slice()),
        }
    }

    /// Drop back to `Classes`, keeping the class each argument carries.
    ///
    /// For a pass that changes the CFG after the commit and hands it back to
    /// linearization: the classes are still what the arguments *are*, while the
    /// VRegs describe a linearization that is about to be replaced. Keeping them
    /// would be keeping an answer to a question the next pass re-asks.
    pub fn uncommit(&mut self) {
        if let TermArgs::Committed(v) = self {
            *self = TermArgs::Classes(v.iter().map(|a| a.class).collect());
        }
    }
}

/// What an [`EffectfulOp::Sync`] does: an access to the memory at its address, a fence, or
/// code that the compiler did not make. No pass moves one, drops it or runs it twice, or
/// moves another access to memory across it.
///
/// Atomic accesses are sequentially consistent, the strongest order C11 has
/// (7.17.3), but for what [`SyncOp::Store`] says of itself. On x86-64 a plain load already has it, and so does every locked
/// instruction (Intel SDM volume 3, 10.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SyncOp {
    /// Reads memory exactly once, where the program says. Serves an atomic load too.
    Load,
    /// Writes memory exactly once, where the program says. Serves an atomic store with
    /// release order too, since processors see a store after every access before it (Intel
    /// SDM volume 3, 10.2.2).
    Store,
    /// Writes memory and waits until every processor can see it.
    AtomicStore,
    /// Writes operand 0 and returns what was there.
    Exchange,
    /// Writes operand 1 if memory holds operand 0, and returns what was there.
    CompareExchange,
    /// Changes memory by operand 0 and returns what was there.
    Fetch(AluOp),
    /// Changes memory by operand 0. A `Fetch` whose result nobody reads becomes one.
    Update(AluOp),
    /// Orders every access before it against every access after it.
    Fence,
    /// Orders them as a fence with acquire and release order does, which leaves only that a
    /// store may be seen after a later load. The processor does that unasked, so it holds
    /// back the compiler alone.
    CompilerFence,
    /// Moves RSP down by operand 0 bytes, rounded up to a multiple of 16, and returns the
    /// address of that memory. It is the function's until it returns or restores RSP.
    StackAllocate,
    /// Returns what RSP holds.
    StackSave,
    /// Sets RSP to operand 0, which a `StackSave` returned. That frees all that was allocated
    /// since.
    StackRestore,
    /// Runs a [`MachineCode`](super::machine_code::MachineCode) on its operands.
    Asm(AsmOp),
}

impl SyncOp {
    pub fn has_result(self) -> bool {
        match self {
            SyncOp::Load
            | SyncOp::Exchange
            | SyncOp::CompareExchange
            | SyncOp::Fetch(_)
            | SyncOp::StackAllocate
            | SyncOp::StackSave => true,
            SyncOp::Store
            | SyncOp::AtomicStore
            | SyncOp::Update(_)
            | SyncOp::Fence
            | SyncOp::CompilerFence
            | SyncOp::StackRestore => false,
            SyncOp::Asm(asm) => asm.has_output,
        }
    }

    /// Whether its first operand is the address of the one place in memory it accesses.
    pub fn has_address(self) -> bool {
        !matches!(
            self,
            SyncOp::Fence
                | SyncOp::CompilerFence
                | SyncOp::StackAllocate
                | SyncOp::StackSave
                | SyncOp::StackRestore
                | SyncOp::Asm(_)
        )
    }

    /// The number of operands it has.
    pub fn operand_count(self) -> usize {
        usize::from(self.has_address()) + self.value_count()
    }

    /// The same op in a function whose machine code starts at `offset` in the list.
    pub(crate) fn with_code_offset(self, offset: u32) -> Self {
        match self {
            SyncOp::Asm(asm) => SyncOp::Asm(AsmOp {
                code: asm.code + offset,
                ..asm
            }),
            other => other,
        }
    }

    /// The number of values it reads besides the address.
    pub fn value_count(self) -> usize {
        match self {
            SyncOp::Load | SyncOp::Fence | SyncOp::CompilerFence | SyncOp::StackSave => 0,
            SyncOp::Store
            | SyncOp::AtomicStore
            | SyncOp::Exchange
            | SyncOp::Fetch(_)
            | SyncOp::Update(_)
            | SyncOp::StackAllocate
            | SyncOp::StackRestore => 1,
            SyncOp::CompareExchange => 2,
            SyncOp::Asm(asm) => usize::from(asm.inputs),
        }
    }
}

/// Where in an object an access lands: `offset` bytes into `size` of them.
///
/// It promises that whenever the access runs, all `size` bytes can be read. A pass
/// may then read another part of the object where the program reads this one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Within {
    pub offset: u32,
    pub size: u32,
}

/// Effectful operations that must appear in the CFG skeleton (not the e-graph).
///
/// All operands that are pure computed values are referenced by `ClassId`,
/// pointing into the e-graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffectfulOp {
    /// Load a value of type `ty` from the given address e-class.
    /// `result` is the e-graph ClassId of the `Op::LoadResult` node that
    /// represents the loaded value in the pure-op world.
    Load {
        addr: EffOperand,
        ty: Type,
        result: EffOperand,
        /// The object it reads a part of, where the frontend says.
        within: Option<Within>,
        /// The source line this was written on.
        line: Line,
    },

    /// Store a value e-class to an address e-class.
    /// `ty` is the type of the value being stored (determines store width).
    Store {
        addr: EffOperand,
        val: EffOperand,
        ty: Type,
        /// The source line this was written on.
        line: Line,
    },

    /// A volatile or atomic access, or a fence.
    ///
    /// An op of its own and not a flag on `Load` and `Store`: what moves, merges
    /// or drops accesses looks for those two by name, and what has not heard of
    /// this one leaves it alone.
    Sync {
        op: SyncOp,
        /// The address, unless `op` is a fence, then the values `op` reads.
        args: Vec<EffOperand>,
        /// The type of the memory accessed.
        ty: Type,
        /// The class of the `PseudoOp::SyncResult` node standing for the result.
        result: Option<EffOperand>,
        /// The source line this was written on.
        line: Line,
    },

    /// Call a function with the given argument e-classes.
    /// `arg_tys` lists the types of the arguments (determines ABI register assignment).
    /// `ret_tys` lists the types of the return values.
    /// `results` holds the e-graph ClassIds of the `Op::CallResult` nodes that
    /// represent the return values in the pure-op world (one per ret_ty).
    Call {
        callee: Callee,
        args: Vec<EffOperand>,
        arg_tys: Vec<ArgType>,
        ret_tys: Vec<Type>,
        results: Vec<EffOperand>,
        /// The callee's calling convention.
        conv: CallConv,
        /// The callee was declared with a trailing `...`.
        ///
        /// SysV passes the count of vector argument registers in AL and a
        /// variadic callee branches on it, so only these calls have to set it.
        /// A caller that does not know cannot leave it out: the callee reads AL
        /// whatever the prototype said, so a fixed declaration of a function
        /// that is really variadic must be corrected rather than trusted.
        variadic: bool,
        /// The call has to leave the function by a jump, with the frame gone. The return of its
        /// results comes right after it, and it reaches no slot of the frame.
        must_tail: bool,
        /// The source line this was written on.
        line: Line,
    },

    /// Conditional branch to `bb_true` or `bb_false` depending on flags.
    /// `true_args` / `false_args` are passed as block parameters.
    Branch {
        cond: EffOperand,
        cc: CondCode,
        bb_true: BlockId,
        bb_false: BlockId,
        true_args: TermArgs,
        false_args: TermArgs,
        /// The source line this was written on.
        line: Line,
    },

    /// Unconditional jump to `target` with block arguments.
    Jump { target: BlockId, args: TermArgs },

    /// Go to `targets[index]`, through a table of their addresses.
    ///
    /// `index` is an `I64` below `targets.len()`: whoever builds this has checked it. The
    /// edges pass no arguments, so a target has no parameters.
    Switch {
        index: EffOperand,
        targets: Vec<BlockId>,
        line: Line,
    },

    /// Return from the function, with a value for each of its return types.
    Ret {
        vals: Vec<EffOperand>,
        /// The source line this was written on.
        line: Line,
    },
}

impl EffectfulOp {
    /// Visit every `ClassId` this op references, in operand order.
    ///
    /// Exhaustive over the enum on purpose: a new variant, or a new `ClassId`
    /// field on an existing one, must fail to compile here rather than be
    /// silently skipped by every walker in the pipeline.
    pub fn for_each_class_id(&self, mut f: impl FnMut(ClassId)) {
        match self {
            EffectfulOp::Load { addr, result, .. } => {
                f(addr.class());
                f(result.class());
            }
            EffectfulOp::Store { addr, val, .. } => {
                f(addr.class());
                f(val.class());
            }
            EffectfulOp::Sync { args, result, .. } => {
                args.iter().map(EffOperand::class).for_each(&mut f);
                result.iter().map(EffOperand::class).for_each(&mut f);
            }
            EffectfulOp::Call {
                callee,
                args,
                results,
                ..
            } => {
                args.iter().map(EffOperand::class).for_each(&mut f);
                callee
                    .value()
                    .map(EffOperand::class)
                    .into_iter()
                    .for_each(&mut f);
                results.iter().map(EffOperand::class).for_each(&mut f);
            }
            EffectfulOp::Branch {
                cond,
                true_args,
                false_args,
                ..
            } => {
                f(cond.class());
                for args in [true_args, false_args] {
                    args.class_ids().for_each(&mut f);
                }
            }
            EffectfulOp::Jump { args, .. } => args.class_ids().for_each(&mut f),
            EffectfulOp::Switch { index, .. } => f(index.class()),
            EffectfulOp::Ret { vals, .. } => vals.iter().for_each(|v| f(v.class())),
        }
    }

    /// Visit every `ClassId` this op references, allowing rewrites.
    ///
    /// Same exhaustiveness rationale as [`Self::for_each_class_id`].
    pub fn for_each_class_id_mut(&mut self, mut f: impl FnMut(&mut ClassId)) {
        match self {
            EffectfulOp::Load { addr, result, .. } => {
                f(addr.class_mut());
                f(result.class_mut());
            }
            EffectfulOp::Store { addr, val, .. } => {
                f(addr.class_mut());
                f(val.class_mut());
            }
            EffectfulOp::Sync { args, result, .. } => {
                args.iter_mut().map(EffOperand::class_mut).for_each(&mut f);
                result
                    .iter_mut()
                    .map(EffOperand::class_mut)
                    .for_each(&mut f);
            }
            EffectfulOp::Call {
                callee,
                args,
                results,
                ..
            } => {
                args.iter_mut().map(EffOperand::class_mut).for_each(&mut f);
                let address = callee.value_mut().map(EffOperand::class_mut);
                address.into_iter().for_each(&mut f);
                results
                    .iter_mut()
                    .map(EffOperand::class_mut)
                    .for_each(&mut f);
            }
            EffectfulOp::Branch {
                cond,
                true_args,
                false_args,
                ..
            } => {
                f(cond.class_mut());
                for args in [true_args, false_args] {
                    args.class_ids_mut().for_each(&mut f);
                }
            }
            EffectfulOp::Jump { args, .. } => args.class_ids_mut().for_each(&mut f),
            EffectfulOp::Switch { index, .. } => f(index.class_mut()),
            EffectfulOp::Ret { vals, .. } => vals.iter_mut().for_each(|v| f(v.class_mut())),
        }
    }

    /// The values a load, a store, a call or a [`SyncOp`] reads, in the order of its roles: an
    /// address before what is stored there, and a call's arguments before the address it calls.
    /// Empty for a terminator.
    ///
    /// Exhaustive for the reason [`Self::for_each_class_id`] is.
    pub fn reads(&self) -> SmallVec<[&EffOperand; 4]> {
        match self {
            EffectfulOp::Load { addr, .. } => smallvec![addr],
            EffectfulOp::Store { addr, val, .. } => smallvec![addr, val],
            EffectfulOp::Sync { args, .. } => args.iter().collect(),
            EffectfulOp::Call { callee, args, .. } => args.iter().chain(callee.value()).collect(),
            EffectfulOp::Branch { .. }
            | EffectfulOp::Jump { .. }
            | EffectfulOp::Switch { .. }
            | EffectfulOp::Ret { .. } => smallvec![],
        }
    }

    /// The values this op defines: what a load read or a call returned.
    ///
    /// Exhaustive for the reason [`Self::for_each_class_id`] is.
    pub fn results(&self) -> &[EffOperand] {
        match self {
            EffectfulOp::Load { result, .. } => std::slice::from_ref(result),
            EffectfulOp::Sync { result, .. } => result.as_slice(),
            EffectfulOp::Call { results, .. } => results,
            EffectfulOp::Store { .. }
            | EffectfulOp::Branch { .. }
            | EffectfulOp::Jump { .. }
            | EffectfulOp::Switch { .. }
            | EffectfulOp::Ret { .. } => &[],
        }
    }

    /// Visits every block this op leads to, allowing rewrites.
    pub fn for_each_target_mut(&mut self, mut f: impl FnMut(&mut BlockId)) {
        match self {
            EffectfulOp::Branch {
                bb_true, bb_false, ..
            } => {
                f(bb_true);
                f(bb_false);
            }
            EffectfulOp::Jump { target, .. } => f(target),
            EffectfulOp::Switch { targets, .. } => targets.iter_mut().for_each(f),
            EffectfulOp::Load { .. }
            | EffectfulOp::Store { .. }
            | EffectfulOp::Sync { .. }
            | EffectfulOp::Call { .. }
            | EffectfulOp::Ret { .. } => {}
        }
    }

    /// The source line this op was written on. A jump has none: it belongs to no
    /// statement, only to the layout of the blocks.
    pub fn line(&self) -> Line {
        match self {
            EffectfulOp::Load { line, .. }
            | EffectfulOp::Store { line, .. }
            | EffectfulOp::Sync { line, .. }
            | EffectfulOp::Call { line, .. }
            | EffectfulOp::Branch { line, .. }
            | EffectfulOp::Switch { line, .. }
            | EffectfulOp::Ret { line, .. } => *line,
            EffectfulOp::Jump { .. } => Line::NONE,
        }
    }

    pub fn line_mut(&mut self) -> Option<&mut Line> {
        match self {
            EffectfulOp::Load { line, .. }
            | EffectfulOp::Store { line, .. }
            | EffectfulOp::Sync { line, .. }
            | EffectfulOp::Call { line, .. }
            | EffectfulOp::Branch { line, .. }
            | EffectfulOp::Switch { line, .. }
            | EffectfulOp::Ret { line, .. } => Some(line),
            EffectfulOp::Jump { .. } => None,
        }
    }

    /// Whether running this can write below RSP, as a push and a call do.
    pub(crate) fn uses_stack(&self) -> bool {
        match self {
            EffectfulOp::Call { .. } => true,
            EffectfulOp::Sync {
                op: SyncOp::Asm(asm),
                ..
            } => asm.uses_stack,
            _ => false,
        }
    }

    /// Returns `true` if this operation is a block terminator.
    pub fn is_terminator(&self) -> bool {
        matches!(
            self,
            EffectfulOp::Branch { .. }
                | EffectfulOp::Jump { .. }
                | EffectfulOp::Switch { .. }
                | EffectfulOp::Ret { .. }
        )
    }

    /// Returns a mutable reference to this op if it is a terminator.
    pub fn as_terminator_mut(&mut self) -> Option<&mut Self> {
        if self.is_terminator() {
            Some(self)
        } else {
            None
        }
    }
}
