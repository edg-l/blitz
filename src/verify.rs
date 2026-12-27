//! Structural IR verification, run at pipeline pass boundaries.
//!
//! Off by default, so a normal compile pays nothing beyond one `OnceLock` read
//! per boundary. When a check fails the compiler panics naming the stage that
//! produced the broken IR, which is what makes a fuzzed miscompile attributable
//! to a single pass instead of to the pipeline as a whole.
//!
//! # Levels
//!
//! - `BLITZ_VERIFY=1` (also `on`, `normal`): structural invariants.
//! - `BLITZ_VERIFY=strict`: additionally requires every `ClassId` the CFG holds
//!   to be canonical.
//! - `BLITZ_VERIFY=run`: the structural invariants, and the IR is run at every
//!   boundary on inputs at the edges of their types. The one level that sees a
//!   value that is wrong rather than absent; see `compile::interp`.
//!
//! All must stay green; a failure at any level is a bug.
//!
//! # Scope
//!
//! CFG structure and the CFG/e-graph interface:
//!
//! - blocks are well-formed (exactly one terminator, in final position)
//! - block ids are unique and below `next_block_id`
//! - every branch/jump target exists
//! - every edge passes exactly as many arguments as the target declares, with
//!   matching types
//! - the entry block takes no parameters
//! - `Ret` arity agrees with the function signature
//! - `Call` operand/result vectors agree with their type vectors
//! - every `ClassId` an effectful op references resolves to a real class
//! - (strict) those `ClassId`s are canonical
//!
//! # Why canonicality is a separate level
//!
//! A stale `ClassId` in the CFG is harmless while every reader resolves it with
//! `find_immutable`, and a wrong answer in the first one that forgets.
//! `compile::canon::canonicalize_class_refs` runs after each merging pass, and
//! strict mode catches a pass that leaves stale ids before a reader does.
//!
//! # Machine level
//!
//! [`verify_machinsts`] checks the emitted instruction stream: no virtual
//! register survives, and nothing reads a physical register that was never
//! written. The second one shows up as a folded addressing mode using the array base as its
//! own index, a load reading a register whose value had been spilled away, a
//! store through a register the following `lea` had not written yet.
//!
//! [`verify_register_sharing`] adds the check that two VRegs live at once must
//! not hold the same register, which it does against liveness recomputed from
//! the schedules as emitted rather than against the allocator's own graph.
//!
//! Not covered yet: callee-saved preservation, and a value that is wrong rather
//! than absent -- the register is written on every path to the read, just with
//! somebody else's value. Emission-order divergences of that shape stay the
//! differential harness's job.

use crate::ir::call_conv::CallConv;
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::compile::barrier::terminator_edges;
use crate::compile::cfg::find_block;
use crate::egraph::EGraph;
use crate::ir::effectful::{BlockId, EffectfulOp, TermArgs};
use crate::ir::function::Function;
use crate::ir::op::ClassId;
use crate::ir::types::Type;

static LEVEL: OnceLock<VerifyLevel> = OnceLock::new();

/// How much the verifier checks. Parsed once from `BLITZ_VERIFY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyLevel {
    /// No checking (default).
    Off,
    /// Invariants the pipeline guarantees today.
    Normal,
    /// Also requires canonical `ClassId`s in the CFG.
    Strict,
    /// Also runs the IR after every pass and compares the answers
    /// (`compile::interp`).
    Run,
}

/// The configured verification level.
pub fn level() -> VerifyLevel {
    *LEVEL.get_or_init(|| match std::env::var("BLITZ_VERIFY") {
        Ok(val) => match val.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" => VerifyLevel::Off,
            "1" | "on" | "normal" => VerifyLevel::Normal,
            "2" | "strict" => VerifyLevel::Strict,
            "run" => VerifyLevel::Run,
            other => {
                eprintln!(
                    "warning: unknown BLITZ_VERIFY value '{other}', valid: 0, 1, strict, run; \
                     treating as 1"
                );
                VerifyLevel::Normal
            }
        },
        Err(_) => VerifyLevel::Off,
    })
}

/// Returns true if verification is on at any level.
pub fn is_enabled() -> bool {
    level() != VerifyLevel::Off
}

/// The stage that follows the rewrite rules and extraction. `compile::interp`
/// tries more inputs there than elsewhere.
pub const REWRITE_STAGE: &str = "rewrite+extraction";

/// Verify `func` and panic if any invariant is broken. No-op unless
/// `BLITZ_VERIFY` is set.
///
/// `stage` names the pass that just ran, and is what the panic reports.
pub fn verify_stage(stage: &str, func: &Function, egraph: &EGraph) {
    let level = level();
    if level == VerifyLevel::Off {
        return;
    }
    let errors = verify_function_at(func, egraph, level);
    if !errors.is_empty() {
        panic!(
            "BLITZ_VERIFY: {} invariant violation(s) in function '{}' after stage '{}':\n  - {}",
            errors.len(),
            func.name,
            stage,
            errors.join("\n  - ")
        );
    }
    if level == VerifyLevel::Run {
        crate::compile::interp::check_stage(stage, func, egraph);
    }
}

/// Check every `Normal`-level invariant and return one message per violation.
///
/// Always runs regardless of `BLITZ_VERIFY`; the env var only gates the
/// automatic pass-boundary calls. Tests call this directly.
pub fn verify_function(func: &Function, egraph: &EGraph) -> Vec<String> {
    verify_function_at(func, egraph, VerifyLevel::Normal)
}

/// Check invariants at an explicit level and return one message per violation.
pub fn verify_function_at(func: &Function, egraph: &EGraph, level: VerifyLevel) -> Vec<String> {
    let mut v = Verifier {
        func,
        egraph,
        strict: level == VerifyLevel::Strict,
        entered_from: OnceCell::new(),
        errors: Vec::new(),
    };
    v.run();
    v.errors
}

struct Verifier<'a> {
    func: &'a Function,
    egraph: &'a EGraph,
    strict: bool,
    /// The blocks with an edge to each block, by index. Only a `Switch` asks.
    entered_from: OnceCell<BTreeMap<BlockId, BTreeSet<usize>>>,
    errors: Vec<String>,
}

/// The indices of the blocks with an edge to each block.
fn entered_from(func: &Function) -> BTreeMap<BlockId, BTreeSet<usize>> {
    let mut from: BTreeMap<BlockId, BTreeSet<usize>> = BTreeMap::new();
    for (index, block) in func.blocks.iter().enumerate() {
        for (target, _) in block.ops.last().into_iter().flat_map(terminator_edges) {
            from.entry(target).or_default().insert(index);
        }
    }
    from
}

impl Verifier<'_> {
    fn error(&mut self, msg: String) {
        self.errors.push(msg);
    }

    fn run(&mut self) {
        if self.func.blocks.is_empty() {
            self.error("function has no blocks".to_string());
            return;
        }

        self.check_block_ids();
        self.check_entry_block();

        for (idx, block) in self.func.blocks.iter().enumerate() {
            self.check_block_shape(idx);
            for (op_idx, op) in block.ops.iter().enumerate() {
                self.check_op(idx, op_idx, op);
            }
        }
    }

    /// Block ids must be unique, and `next_block_id` must not hand out an id
    /// that is already taken (LICM and the inliner both allocate through it).
    fn check_block_ids(&mut self) {
        let mut seen = std::collections::BTreeSet::new();
        for block in &self.func.blocks {
            if !seen.insert(block.id) {
                self.error(format!("duplicate block id {}", block.id));
            }
            if block.id >= self.func.next_block_id {
                self.error(format!(
                    "block {} is at or above next_block_id {} (fresh_block_id would collide)",
                    block.id, self.func.next_block_id
                ));
            }
        }
    }

    /// The entry block takes no parameters: nothing jumps to it, so nothing
    /// could supply arguments.
    fn check_entry_block(&mut self) {
        let entry = &self.func.blocks[0];
        if !entry.param_types.is_empty() {
            self.error(format!(
                "entry block {} declares {} parameter(s); the entry block takes none",
                entry.id,
                entry.param_types.len()
            ));
        }
    }

    /// Exactly one terminator, in final position.
    fn check_block_shape(&mut self, idx: usize) {
        let block = &self.func.blocks[idx];
        if block.ops.is_empty() {
            self.error(format!("block {} has no operations", block.id));
            return;
        }
        if !block.ops.last().unwrap().is_terminator() {
            self.error(format!("block {} does not end with a terminator", block.id));
        }
        let last = block.ops.len() - 1;
        for (op_idx, op) in block.ops[..last].iter().enumerate() {
            if op.is_terminator() {
                self.error(format!(
                    "block {} has a terminator at op {} (before the final position {})",
                    block.id, op_idx, last
                ));
            }
        }
    }

    fn check_op(&mut self, block_idx: usize, op_idx: usize, op: &EffectfulOp) {
        let block_id = self.func.blocks[block_idx].id;
        let at = format!("block {block_id} op {op_idx}");

        match op {
            EffectfulOp::Load { addr, result, .. } => {
                self.check_class(addr.class(), &format!("{at}: Load addr"));
                self.check_class(result.class(), &format!("{at}: Load result"));
            }
            EffectfulOp::Store { addr, val, .. } => {
                self.check_class(addr.class(), &format!("{at}: Store addr"));
                self.check_class(val.class(), &format!("{at}: Store val"));
            }
            EffectfulOp::Sync {
                op,
                args,
                ty: _,
                result,
                ..
            } => {
                if args.len() != op.operand_count() || result.is_some() != op.has_result() {
                    self.error(format!(
                        "{at}: {op:?} with {} operands and result {result:?}",
                        args.len()
                    ));
                }
                for (i, operand) in args.iter().chain(result).enumerate() {
                    self.check_class(operand.class(), &format!("{at}: {op:?} operand {i}"));
                }
            }
            EffectfulOp::Call {
                callee,
                args,
                arg_tys,
                ret_tys,
                results,
                ..
            } => {
                if args.len() != arg_tys.len() {
                    self.error(format!(
                        "{at}: Call '{callee}' has {} args but {} arg types",
                        args.len(),
                        arg_tys.len()
                    ));
                }
                if results.len() != ret_tys.len() {
                    self.error(format!(
                        "{at}: Call '{callee}' has {} results but {} return types",
                        results.len(),
                        ret_tys.len()
                    ));
                }
                for (i, arg) in args.iter().enumerate() {
                    self.check_class(arg.class(), &format!("{at}: Call '{callee}' arg {i}"));
                }
                if let Some(address) = callee.value() {
                    self.check_class(address.class(), &format!("{at}: Call '{callee}' address"));
                }
                for (i, res) in results.iter().enumerate() {
                    self.check_class(res.class(), &format!("{at}: Call '{callee}' result {i}"));
                }
            }
            EffectfulOp::Branch {
                cond,
                bb_true,
                bb_false,
                true_args,
                false_args,
                ..
            } => {
                self.check_class(cond.class(), &format!("{at}: Branch cond"));
                self.check_edge(&at, "true", *bb_true, true_args);
                self.check_edge(&at, "false", *bb_false, false_args);
            }
            EffectfulOp::Jump { target, args } => {
                self.check_edge(&at, "jump", *target, args);
            }
            EffectfulOp::Switch { index, targets, .. } => {
                self.check_class(index.class(), &format!("{at}: Switch index"));
                self.check_switch_targets(&at, block_idx, targets);
            }
            EffectfulOp::Ret { vals, .. } => {
                let expected = self.func.return_types.len();
                let actual = vals.len();
                if actual != expected {
                    self.error(format!(
                        "{at}: Ret returns {actual} value(s) but function '{}' declares {expected}",
                        self.func.name
                    ));
                }
                for (i, v) in vals.iter().enumerate() {
                    self.check_class(v.class(), &format!("{at}: Ret value {i}"));
                }
            }
        }
    }

    /// A `Switch` leads somewhere, and what it leads to is entered by nothing else: its edges
    /// have no place for a copy, so a block with parameters cannot be on one.
    fn check_switch_targets(&mut self, at: &str, block_idx: usize, targets: &[BlockId]) {
        if targets.is_empty() {
            self.error(format!("{at}: Switch has no targets"));
        }
        for &target in targets.iter().collect::<BTreeSet<_>>() {
            self.check_edge(at, "switch", target, &TermArgs::default());
            let entered_from = self.entered_from.get_or_init(|| entered_from(self.func));
            let mut from = entered_from.get(&target).into_iter().flatten();
            if let Some(&other) = from.find(|&&from| from != block_idx) {
                let id = self.func.blocks[other].id;
                self.error(format!(
                    "{at}: Switch target block {target} is also entered from block {id}"
                ));
            }
        }
    }

    /// A CFG edge must target an existing block and pass exactly the arguments
    /// that block declares, with matching types.
    fn check_edge(&mut self, at: &str, which: &str, target: u32, args: &TermArgs) {
        let Some(target_block) = find_block(self.func, target).map(|idx| &self.func.blocks[idx])
        else {
            self.error(format!(
                "{at}: {which} target block {target} does not exist"
            ));
            return;
        };

        let param_types = target_block.param_types.clone();
        if args.len() != param_types.len() {
            self.error(format!(
                "{at}: {which} edge to block {target} passes {} arg(s) but the block declares {} param(s)",
                args.len(),
                param_types.len()
            ));
        }

        for (i, arg) in args.class_ids().enumerate() {
            let arg_ty = self.check_class(arg, &format!("{at}: {which} edge arg {i}"));
            if let (Some(arg_ty), Some(param_ty)) = (arg_ty, param_types.get(i))
                && arg_ty != *param_ty
            {
                self.error(format!(
                    "{at}: {which} edge arg {i} to block {target} has type {arg_ty:?} but the block parameter is {param_ty:?}",
                ));
            }
        }
    }

    /// A `ClassId` referenced by an effectful op must resolve to a real class,
    /// and under `strict` must already be canonical. Returns the resolved type
    /// when the reference is valid.
    fn check_class(&mut self, id: ClassId, what: &str) -> Option<Type> {
        if id == ClassId::NONE {
            self.error(format!("{what}: ClassId::NONE used as an operand"));
            return None;
        }
        if id.0 as usize >= self.egraph.arena_len() {
            self.error(format!(
                "{what}: ClassId({}) is out of range (e-graph has {} classes)",
                id.0,
                self.egraph.arena_len()
            ));
            return None;
        }
        let canon = self.egraph.find_immutable(id);
        if self.strict && canon != id {
            self.error(format!(
                "{what}: ClassId({}) is not canonical (canonical form is ClassId({}))",
                id.0, canon.0
            ));
        }
        Some(self.egraph.class(canon).ty.clone())
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::ir::source::Line;
    use crate::test_utils::{jump, ret, ret_value};

    use crate::ir::builder::FunctionBuilder;
    use crate::ir::effectful::{Callee, EffOperand, EffectfulOp};
    use crate::ir::function::BasicBlock;
    use crate::ir::op::{Op, PureOp};
    use crate::regalloc::interference::VRegSet;

    /// `fn f(a: I64) -> I64 { return a + 1; }`
    fn simple_function() -> (Function, EGraph) {
        let mut b = FunctionBuilder::new("f", &[Type::I64], &[Type::I64]);
        let p = b.params().to_vec();
        let one = b.iconst(1, Type::I64);
        let sum = b.add(p[0], one);
        b.ret(Some(sum));
        let mut func = b.finalize().expect("finalize");
        let egraph = func.egraph.take().expect("builder attaches an e-graph");
        (func, egraph)
    }

    #[test]
    fn clean_function_verifies() {
        let (func, egraph) = simple_function();
        assert_eq!(verify_function(&func, &egraph), Vec::<String>::new());
    }

    #[test]
    fn detects_missing_terminator() {
        let (mut func, egraph) = simple_function();
        func.blocks[0].ops.pop();
        let errors = verify_function(&func, &egraph);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("does not end with a terminator")
                    || e.contains("has no operations")),
            "{errors:?}"
        );
    }

    /// Two blocks: block 0 defines VReg 1 and VReg 2 and jumps to block 1, whose
    /// parameters are `block1_params`. Block 0's terminator passes `passed`, and
    /// block 1 reads `block1_uses`.
    fn two_values_across_an_edge(
        assignment: &[(u32, Reg)],
        passed: &[u32],
        block1_params: &[u32],
        block1_uses: &[u32],
    ) -> Vec<String> {
        let inst = |dst: u32, operands: Vec<u32>| ScheduledInst {
            op: Op::Pure(PureOp::Iconst(0, Type::I32)),
            dst: VReg(dst),
            operands: operands.into_iter().map(VReg).collect(),
            line: Line::NONE,
        };
        let schedules = vec![
            vec![
                inst(1, vec![]),
                inst(2, vec![]),
                ScheduledInst {
                    op: Op::Pseudo(crate::ir::op::PseudoOp::TerminatorArgs(
                        (0..passed.len() as u32).collect(),
                    )),
                    dst: VReg(9),
                    operands: passed.iter().copied().map(VReg).collect(),
                    line: Line::NONE,
                },
            ],
            vec![inst(3, block1_uses.to_vec())],
        ];
        let block_params = vec![
            VRegSet::new(),
            block1_params.iter().map(|&v| v as usize).collect(),
        ];
        verify_register_sharing(
            &schedules,
            &block_params,
            &[vec![1].into(), vec![].into()],
            &assignment
                .iter()
                .map(|&(v, r)| (VReg(v), crate::regalloc::Assignment::Reg(r)))
                .collect(),
            &CoalesceAliases::default(),
            &[],
        )
    }

    #[test]
    fn detects_two_live_values_in_one_register() {
        let errors =
            two_values_across_an_edge(&[(1, Reg::RBX), (2, Reg::RBX)], &[1, 2], &[], &[1, 2]);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("VReg 1 and VReg 2 are both live and both hold RBX")),
            "{errors:?}"
        );
    }

    #[test]
    fn distinct_registers_verify() {
        assert_eq!(
            two_values_across_an_edge(&[(1, Reg::RBX), (2, Reg::RCX)], &[1, 2], &[], &[1, 2]),
            Vec::<String>::new()
        );
    }

    /// A parameter of the successor is written by the phi copy on the edge, so a
    /// def of that same VReg in the predecessor is dead and its register is free
    /// for anything else there. Reporting it is what kept two correct programs
    /// out of `tests/lit`.
    #[test]
    fn a_successors_parameter_is_not_live_in_its_predecessor() {
        assert_eq!(
            two_values_across_an_edge(&[(1, Reg::RBX), (2, Reg::RBX)], &[2], &[1], &[1]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn detects_terminator_before_final_position() {
        let (mut func, egraph) = simple_function();
        let term = func.blocks[0].ops.last().unwrap().clone();
        func.blocks[0].ops.insert(0, term);
        let errors = verify_function(&func, &egraph);
        assert!(
            errors.iter().any(|e| e.contains("terminator at op 0")),
            "{errors:?}"
        );
    }

    #[test]
    fn detects_a_second_way_into_a_switch_target() {
        let (mut func, egraph) = simple_function();
        let switch = |targets| EffectfulOp::Switch {
            index: EffOperand::Class(ClassId(0)),
            targets,
            line: Line::NONE,
        };
        let block = |id, op| BasicBlock {
            id,
            param_types: vec![],
            param_vregs: vec![],
            rare: false,
            ops: vec![op],
        };
        func.blocks = vec![
            block(0, switch(vec![1, 2, 1])),
            block(1, jump(2)),
            block(2, switch(vec![])),
        ];
        let errors = verify_function(&func, &egraph);
        for expected in [
            "block 2 is also entered from block 1",
            "Switch has no targets",
        ] {
            assert!(errors.iter().any(|e| e.contains(expected)), "{errors:?}");
        }
    }

    #[test]
    fn detects_missing_jump_target() {
        let (mut func, egraph) = simple_function();
        *func.blocks[0].ops.last_mut().unwrap() = jump(99);
        let errors = verify_function(&func, &egraph);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("target block 99 does not exist")),
            "{errors:?}"
        );
    }

    #[test]
    fn detects_block_param_arity_mismatch() {
        let (mut func, egraph) = simple_function();
        let ret_val = match func.blocks[0].ops.last().unwrap() {
            EffectfulOp::Ret { vals, .. } => vals[0],
            other => panic!("expected Ret, got {other:?}"),
        };
        // Add a block taking one param, then jump to it passing none.
        let target_id = func.fresh_block_id();
        let mut target = BasicBlock::new(target_id, vec![Type::I64]);
        target.ops.push(EffectfulOp::Ret {
            vals: vec![ret_val],
            line: Line::NONE,
        });
        func.blocks.push(target);
        *func.blocks[0].ops.last_mut().unwrap() = jump(target_id);

        let errors = verify_function(&func, &egraph);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("passes 0 arg(s) but the block declares 1 param(s)")),
            "{errors:?}"
        );
    }

    #[test]
    fn detects_out_of_range_class() {
        let (mut func, egraph) = simple_function();
        *func.blocks[0].ops.last_mut().unwrap() = ret_value(ClassId(9999));
        let errors = verify_function(&func, &egraph);
        assert!(
            errors.iter().any(|e| e.contains("is out of range")),
            "{errors:?}"
        );
    }

    #[test]
    fn detects_ret_arity_mismatch() {
        let (mut func, egraph) = simple_function();
        *func.blocks[0].ops.last_mut().unwrap() = ret();
        let errors = verify_function(&func, &egraph);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("Ret returns 0 value(s) but function 'f' declares 1")),
            "{errors:?}"
        );
    }

    #[test]
    fn detects_duplicate_block_id() {
        let (mut func, egraph) = simple_function();
        let dup = func.blocks[0].clone();
        func.blocks.push(dup);
        let errors = verify_function(&func, &egraph);
        assert!(
            errors.iter().any(|e| e.contains("duplicate block id")),
            "{errors:?}"
        );
    }

    #[test]
    fn detects_entry_block_with_params() {
        let (mut func, egraph) = simple_function();
        func.blocks[0].param_types.push(Type::I64);
        let errors = verify_function(&func, &egraph);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("the entry block takes none")),
            "{errors:?}"
        );
    }

    /// Merging classes leaves the CFG holding a pre-merge id. Normal accepts
    /// it (that is how the pipeline runs today); strict reports it.
    #[test]
    fn stale_class_id_is_strict_only() {
        let (mut func, mut egraph) = simple_function();
        let returned = match func.blocks[0].ops.last().unwrap() {
            EffectfulOp::Ret { vals, .. } => vals[0],
            other => panic!("expected Ret, got {other:?}"),
        };
        // Merge the returned class with a fresh one; whichever of the two loses
        // union-find is now a stale id that still resolves. Point the CFG at it.
        let other = egraph.add_op(PureOp::Iconst(4242, Type::I64), &[]);
        egraph.merge(returned.class(), other);
        egraph.rebuild();
        let stale = if egraph.find_immutable(returned.class()) != returned.class() {
            returned
        } else {
            EffOperand::Class(other)
        };
        assert_ne!(
            egraph.find_immutable(stale.class()),
            stale.class(),
            "merge should have left one of the two ids non-canonical"
        );
        *func.blocks[0].ops.last_mut().unwrap() = EffectfulOp::Ret {
            vals: vec![stale],
            line: Line::NONE,
        };

        assert_eq!(
            verify_function_at(&func, &egraph, VerifyLevel::Normal),
            Vec::<String>::new(),
            "normal level must tolerate stale ids"
        );

        let strict = verify_function_at(&func, &egraph, VerifyLevel::Strict);
        assert!(
            strict.iter().any(|e| e.contains("is not canonical")),
            "{strict:?}"
        );
    }

    #[test]
    fn detects_call_arity_mismatch() {
        let (mut func, egraph) = simple_function();
        let call = EffectfulOp::Call {
            callee: Callee::Symbol("g".to_string()),
            args: vec![EffOperand::Class(ClassId(0)), EffOperand::Class(ClassId(0))],
            arg_tys: vec![Type::I64.into()],
            ret_tys: vec![],
            results: vec![],
            conv: CallConv::SysV,
            variadic: false,
            must_tail: false,
            line: Line::NONE,
        };
        func.blocks[0].ops.insert(0, call);
        let errors = verify_function(&func, &egraph);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("has 2 args but 1 arg types")),
            "{errors:?}"
        );
    }
}

use crate::egraph::extract::VReg;
use crate::regalloc::coalesce::CoalesceAliases;
use crate::regalloc::interference::VRegSet;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::abi::FrameLayout;
use crate::x86::inst::MachInst;
use crate::x86::reg::{Reg, RegSet};

// ── Machine level ────────────────────────────────────────────────────────────

/// Registers that already hold something on entry to a function: the stack and
/// frame pointers, and the argument registers. Reading one of these before
/// the function writes it is normal.
fn entry_live(conv: CallConv, uses_frame_pointer: bool) -> BTreeSet<Reg> {
    let mut set: BTreeSet<Reg> = conv.int_args().iter().copied().collect();
    set.extend(conv.float_args());
    set.insert(Reg::RSP);
    if uses_frame_pointer {
        set.insert(Reg::RBP);
    }
    set
}

/// Check the emitted instruction stream for a function.
///
/// Returns one message per violation. `insts` is the final, fully lowered
/// stream in emission order.
///
/// The use-before-def check is deliberately conservative about control flow.
/// Reading a register that *no* instruction in the function writes is always a
/// bug. Reading one before its first write in emission order is only reported
/// when the function has no backward branch, because a loop can legitimately
/// read on iteration two what the bottom of the body wrote on iteration one.
pub fn verify_machinsts(
    insts: &[MachInst],
    labels: &BTreeMap<u32, usize>,
    conv: CallConv,
    uses_frame_pointer: bool,
) -> Vec<String> {
    let mut errors = Vec::new();

    for (i, inst) in insts.iter().enumerate() {
        if has_vreg(inst) {
            errors.push(format!(
                "inst {i}: a virtual register survived register allocation: {inst:?}"
            ));
        }
    }

    // "Written on every path from entry" per instruction, by forward dataflow
    // over the control-flow graph recovered from labels and branches. Meeting
    // predecessors with intersection is what makes this sound: a register
    // written on only one arm of a branch is not written at the join.
    let live_in = entry_live(conv, uses_frame_pointer);
    let leaders = block_leaders(insts, labels);
    let (blocks, succs) = build_cfg(insts, labels, &leaders);

    let mut entry_state: Vec<Option<BTreeSet<Reg>>> = vec![None; blocks.len()];
    if !blocks.is_empty() {
        entry_state[0] = Some(live_in);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..blocks.len() {
            let Some(state) = entry_state[b].clone() else {
                continue;
            };
            let mut out = state;
            for i in blocks[b].clone() {
                out.extend(insts[i].defs());
            }
            for &s in &succs[b] {
                let merged = match &entry_state[s] {
                    // Intersection: only registers written on *both* paths.
                    Some(existing) => existing.intersection(&out).copied().collect(),
                    None => out.clone(),
                };
                if entry_state[s].as_ref() != Some(&merged) {
                    entry_state[s] = Some(merged);
                    changed = true;
                }
            }
        }
    }

    for (b, range) in blocks.iter().enumerate() {
        // A block the dataflow never reached is unreachable code; nothing it
        // reads can be executed, so there is nothing to check.
        let Some(state) = entry_state[b].clone() else {
            continue;
        };
        let mut written = state;
        for i in range.clone() {
            for r in insts[i].uses() {
                if !written.contains(&r) {
                    errors.push(format!(
                        "inst {i}: reads {r:?} on a path where nothing writes it: {:?}",
                        insts[i]
                    ));
                }
            }
            written.extend(insts[i].defs());
        }
    }

    errors
}

/// Two VRegs live at the same program point must not hold the same physical
/// register. One of them would be reading the other's value.
///
/// This is the invariant a graph colorer exists to maintain, so checking it
/// against the allocator's own interference graph would be circular and always
/// pass. Liveness is therefore recomputed here from the schedules **as emitted**
/// -- after splitting, after coalescing, in final order -- and compared against
/// the final assignment. What it catches is precisely a divergence between the
/// liveness the allocator colored and the code that came out:
///
/// - a value emitted somewhere its interference was never measured, so the
///   allocator never knew the two overlap;
/// - a VReg whose live range has a *hole* -- the splitter truncates a segment at
///   its SpillStore -- coalesced with a later VReg, so the merged value is valid
///   over only part of its own range while the allocator fills the hole with
///   something else.
///
/// The machine-level checks cannot see either: the register is written on every
/// path to the read, just with the wrong value.
///
/// VRegs absent from `assignment`, and those living in a slot, are skipped. They hold no register to share:
/// spill pseudo-op destinations are dummies, and a coalesced-away VReg no longer
/// appears in the emitted operands at all.
///
/// The terminator half of liveness is read off `block_schedules` here rather
/// than taken as an argument. It is a function of the schedules at the moment it
/// is asked -- see `compile::barrier::terminator_uses` -- so a copy
/// made before the allocator's spill loop names the pre-spill VReg of every
/// argument that loop rematerialized. That VReg's real range ends at its
/// SpillStore, and carrying it to the block exit instead makes every value
/// holding its register in between read as a clash.
pub fn verify_register_sharing(
    block_schedules: &[Vec<ScheduledInst>],
    block_params: &[VRegSet],
    cfg_succs: &[smallvec::SmallVec<[usize; 2]>],
    assignment: &BTreeMap<VReg, crate::regalloc::Assignment>,
    coalesce_aliases: &CoalesceAliases,
    copy_pairs: &[(VReg, VReg)],
) -> Vec<String> {
    use crate::regalloc::global_liveness::compute_global_liveness_excluding;

    let mut errors = Vec::new();
    if block_schedules.len() != block_params.len() || block_schedules.len() != cfg_succs.len() {
        return errors;
    }
    let phi_uses = crate::compile::barrier::terminator_uses(block_schedules);

    // Everything is named by its coalesce representative, which is what the
    // emitted code uses. A schedule operand naming a VReg coalescing merged away
    // has no register of its own, and skipping it would skip the interesting
    // case, since the emitted code reads the *alias's* register. `phi_uses` comes
    // off those same operands and needs the same treatment: a merged-away VReg
    // there is a use with no def in any schedule, and liveness would carry it
    // back to the function entry and report a clash at every point on the way.
    //
    // A value without a register cannot clash. At `-O0` that is nearly every value, and
    // carrying them through liveness takes a gigabyte on a function of 60,000 lines.
    let in_register = |v: usize| {
        let assigned = assignment.get(&VReg(v as u32)).copied();
        assigned
            .and_then(crate::regalloc::Assignment::reg)
            .is_some()
    };
    let rename_set = |set: &VRegSet| -> VRegSet {
        let renamed = coalesce_aliases.apply_to_set(set);
        renamed.iter().filter(|&v| in_register(v)).collect()
    };
    let phi_uses_canon: Vec<VRegSet> = phi_uses.iter().map(rename_set).collect();
    let schedules_canon: Vec<Vec<ScheduledInst>> = block_schedules
        .iter()
        .map(|sched| coalesce_aliases.apply(sched))
        .collect();
    // A block parameter is written by the phi copy on the edge, so it is not live
    // at a predecessor's exit; what is live there is whatever the predecessor's
    // terminator passes, which `phi_uses` carries. Without this, a VReg that is
    // both a parameter of some block and the destination of a dead def in a
    // predecessor reads as live across that predecessor, and every value holding
    // its register in between reads as a clash.
    let block_params_canon: Vec<VRegSet> = block_params.iter().map(rename_set).collect();
    let without_register: VRegSet = schedules_canon
        .iter()
        .flatten()
        .flat_map(|inst| inst.operands.iter().chain([&inst.dst]))
        .map(|v| v.0 as usize)
        .filter(|&v| !in_register(v))
        .collect();
    let liveness = compute_global_liveness_excluding(
        &schedules_canon,
        cfg_succs,
        &phi_uses_canon,
        &block_params_canon,
        &without_register,
    );

    // A phi copy's source and destination hold the SAME value, so sharing a
    // register is not a clash -- it is what coalescing the pair achieves, and
    // both are live at the copy point by construction. Only directly related
    // pairs are exempt: two different arguments of one target block are two
    // distinct values, and a source coalesced transitively onto some later
    // value is the bug this check exists to find.
    let phi_related: BTreeSet<(VReg, VReg)> = copy_pairs
        .iter()
        .map(|&(a, b)| (a.min(b), a.max(b)))
        .collect();

    // One report per (register, lower VReg, higher VReg): the same clash is live
    // over a range of points and would otherwise be reported at each of them.
    let mut seen: BTreeSet<(Reg, VReg, VReg)> = BTreeSet::new();

    // Where each of the two values actually is, on the failure path only.
    //
    // A clash is either the assignment's fault or this check's own liveness
    // reaching too far, and the report cannot say which -- but the two look
    // nothing alike once the value's definition and uses are beside it. A range
    // that ends well before the reported point, with the value live out of the
    // block anyway, is liveness carrying something the emitted code does not:
    // `def b2[148], uses b2[149], live out of b2` under a clash reported at
    // `[167]`. **Both times this check has fired, that was the answer**, and both
    // times it was read as an allocator bug first.
    let evidence = |v: VReg| -> String {
        let mut defs = Vec::new();
        let mut uses = Vec::new();
        for (b, sched) in schedules_canon.iter().enumerate() {
            for (i, inst) in sched.iter().enumerate() {
                if inst.dst == v {
                    defs.push(format!("b{b}[{i}] {:?}", inst.op));
                }
                if inst.operands.contains(&v) {
                    uses.push(format!("b{b}[{i}]"));
                }
            }
        }
        let carried: Vec<String> = (0..schedules_canon.len())
            .filter(|&b| liveness.live_out[b].contains(v.0 as usize))
            .map(|b| format!("b{b}"))
            .collect();
        let or_nowhere = |parts: Vec<String>| {
            if parts.is_empty() {
                "nowhere".to_string()
            } else {
                parts.join(" ")
            }
        };
        format!(
            "v{}: def {}, uses {}, live out of {}",
            v.0,
            or_nowhere(defs),
            or_nowhere(uses),
            or_nowhere(carried),
        )
    };

    let check = |live: &crate::regalloc::interference::VRegSet,
                 where_: &str,
                 errors: &mut Vec<String>,
                 seen: &mut BTreeSet<(Reg, VReg, VReg)>| {
        let mut by_reg: BTreeMap<Reg, VReg> = BTreeMap::new();
        for v in live {
            let v = VReg(v as u32);
            let Some(reg) = assignment
                .get(&v)
                .copied()
                .and_then(crate::regalloc::Assignment::reg)
            else {
                continue;
            };
            match by_reg.get(&reg) {
                None => {
                    by_reg.insert(reg, v);
                }
                Some(&other) => {
                    let key = (reg, other.min(v), other.max(v));
                    if phi_related.contains(&(key.1, key.2)) {
                        continue;
                    }
                    if seen.insert(key) {
                        errors.push(format!(
                            "{where_}: VReg {} and VReg {} are both live and both hold {:?}\n      \
                             {}\n      {}",
                            key.1.0,
                            key.2.0,
                            reg,
                            evidence(key.1),
                            evidence(key.2),
                        ));
                    }
                }
            }
        }
    };

    for (b, schedule) in schedules_canon.iter().enumerate() {
        // Backward walk, so `live` is the live-before set of each instruction.
        let mut live = liveness.live_out[b].clone();
        check(&live, &format!("block {b} exit"), &mut errors, &mut seen);
        for (i, inst) in schedule.iter().enumerate().rev() {
            live.remove(inst.dst.0 as usize);
            for &op in &inst.operands {
                if !without_register.contains(op.0 as usize) {
                    live.insert(op.0 as usize);
                }
            }
            check(
                &live,
                &format!("block {b} before [{i}] {:?}", inst.op),
                &mut errors,
                &mut seen,
            );
        }
    }

    errors
}

/// Same forward dataflow as the register check, keyed by frame displacement
/// instead: meet predecessors with intersection, so a slot written on one arm of
/// a branch is not written at the join. A reload from a slot nothing wrote is a
/// value the allocator believes it saved and did not, which no register-level
/// check can see -- the register the reload writes is written, just with
/// whatever the caller left on the stack.
///
/// Scoped to `[spill_lo, spill_hi)`, the slot region of the frame. The rest of
/// the frame is off limits for this: user stack slots hold arrays and structs
/// written through computed addresses this pass does not track, and the outgoing
/// argument area and anything above the frame belong to the caller, which
/// legitimately wrote them before the call.
fn verify_spill_slots(
    insts: &[MachInst],
    labels: &BTreeMap<u32, usize>,
    spill_base: Reg,
    spill_lo: i32,
    spill_hi: i32,
) -> Vec<String> {
    if spill_hi <= spill_lo {
        return Vec::new();
    }
    // The frame displacement a memory operand names, when it is a plain
    // `[spill_base + disp]` inside the slot region. An indexed address is not a
    // slot reference: nothing addresses a spill slot that way.
    //
    // `drift` is how far RSP has moved below where the frame was laid out, and it
    // is subtracted before the window is tested: the call sequence pushes stack
    // arguments, and a slot read between two pushes names the same cell at a
    // larger displacement. Without this the check cannot see either half of that
    // -- a correct read looks like a slot nothing wrote, and a wrong one looks
    // like any other displacement. RBP-relative frames never drift, which is why
    // the base is checked first.
    let slot_of = |addr: &crate::x86::addr::Addr, drift: i32| -> Option<i32> {
        if addr.base != Some(spill_base) || addr.index.is_some() {
            return None;
        }
        let disp = if spill_base == Reg::RSP {
            addr.disp - drift
        } else {
            addr.disp
        };
        (disp >= spill_lo && disp < spill_hi).then_some(disp)
    };

    // The eight-byte cells an access starting at `slot` covers, counted from `spill_lo`. A
    // slot is one, and a `V128` lives in two consecutive ones that `movdqu` reads or writes
    // at once, and a `V256` in four.
    let cells = |inst: &MachInst, slot: i32| -> std::ops::Range<usize> {
        let count = match inst {
            MachInst::MovdquRM { .. } | MachInst::MovdquMR { .. } => 2,
            MachInst::YmmLoad { .. } | MachInst::YmmStore { .. } => 4,
            _ => 1,
        };
        let first = (slot - spill_lo) as usize;
        assert!(
            first.is_multiple_of(8),
            "{inst:?} is between two spill slots"
        );
        first / 8..first / 8 + count
    };
    // A `V256` in the last slot reaches three cells further.
    let words = ((spill_hi - spill_lo) as usize / 8 + 3).div_ceil(64);
    let write = |set: &mut [u64], cells: std::ops::Range<usize>| {
        for c in cells {
            set[c / 64] |= 1 << (c % 64);
        }
    };

    struct Access {
        inst: usize,
        cells: std::ops::Range<usize>,
        stores: bool,
    }
    let leaders = block_leaders(insts, labels);
    let (blocks, succs) = build_cfg(insts, labels, &leaders);
    let accesses_in = |range: &std::ops::Range<usize>| {
        let mut accesses = Vec::new();
        let mut drift = 0i32;
        for i in range.clone() {
            let inst = &insts[i];
            // A load comes first, since an instruction that does both reads the old value.
            for (addr, stores) in [(inst.mem_load_addr(), false), (inst.mem_store_addr(), true)] {
                if let Some(slot) = addr.and_then(|addr| slot_of(addr, drift)) {
                    let cells = cells(inst, slot);
                    accesses.push(Access {
                        inst: i,
                        cells,
                        stores,
                    });
                }
            }
            match inst.stack_growth() {
                Some(d) => drift += d,
                None if spill_base == Reg::RSP => break,
                None => {}
            }
        }
        accesses
    };
    let accesses: Vec<Vec<Access>> = blocks.iter().map(accesses_in).collect();
    // What each block stores, as one bit for each cell.
    let stored: Vec<Vec<u64>> = accesses
        .iter()
        .map(|block| {
            let mut set = vec![0; words];
            for access in block.iter().filter(|a| a.stores) {
                write(&mut set, access.cells.clone());
            }
            set
        })
        .collect();

    let mut entry_state: Vec<Option<Vec<u64>>> = vec![None; blocks.len()];
    if !blocks.is_empty() {
        entry_state[0] = Some(vec![0; words]);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..blocks.len() {
            let Some(mut out) = entry_state[b].clone() else {
                continue;
            };
            for (word, stores) in out.iter_mut().zip(&stored[b]) {
                *word |= stores;
            }
            for &s in &succs[b] {
                let Some(state) = &mut entry_state[s] else {
                    entry_state[s] = Some(out.clone());
                    changed = true;
                    continue;
                };
                for (word, reaching) in state.iter_mut().zip(&out) {
                    changed |= *word & !reaching != 0;
                    *word &= reaching;
                }
            }
        }
    }

    let mut errors = Vec::new();
    for (state, accesses) in entry_state.into_iter().zip(&accesses) {
        let Some(mut written) = state else {
            continue;
        };
        for access in accesses {
            if access.stores {
                write(&mut written, access.cells.clone());
                continue;
            }
            let mut cells = access.cells.clone();
            if let Some(unwritten) = cells.find(|c| written[c / 64] >> (c % 64) & 1 == 0) {
                errors.push(format!(
                    "inst {}: reloads spill slot at {spill_base:?}{:+} on a path where nothing stored it: {:?}",
                    access.inst,
                    spill_lo + 8 * unwritten as i32,
                    insts[access.inst]
                ));
            }
        }
    }
    errors
}

/// Instruction indices that begin a basic block: the entry, every label a branch
/// targets, and whatever follows a branch or return.
///
/// Every IR block binds a label, so most name a point control only falls into;
/// starting a block there would split a straight line in two.
pub(crate) fn block_leaders(insts: &[MachInst], labels: &BTreeMap<u32, usize>) -> Vec<usize> {
    let mut set: BTreeSet<usize> = BTreeSet::new();
    if !insts.is_empty() {
        set.insert(0);
    }
    for (i, inst) in insts.iter().enumerate() {
        let targets = inst.jump_targets().iter();
        set.extend(targets.filter_map(|t| labels.get(t).copied().filter(|&pos| pos < insts.len())));
        if matches!(
            inst,
            MachInst::Jmp { .. }
                | MachInst::Jcc { .. }
                | MachInst::TableJmp { .. }
                | MachInst::Ret
                | MachInst::TailCallDirect { .. }
                | MachInst::TailCallIndirect { .. }
        ) && i + 1 < insts.len()
        {
            set.insert(i + 1);
        }
    }
    set.into_iter().collect()
}

pub(crate) type Cfg = (Vec<std::ops::Range<usize>>, Vec<Vec<usize>>);

/// Basic block ranges and their successor lists.
pub(crate) fn build_cfg(
    insts: &[MachInst],
    labels: &BTreeMap<u32, usize>,
    leaders: &[usize],
) -> Cfg {
    let mut blocks: Vec<std::ops::Range<usize>> = Vec::new();
    for (n, &start) in leaders.iter().enumerate() {
        let end = leaders.get(n + 1).copied().unwrap_or(insts.len());
        blocks.push(start..end);
    }
    let block_of = |i: usize| {
        let after = blocks.partition_point(|r| r.end <= i);
        blocks.get(after).filter(|r| r.contains(&i)).map(|_| after)
    };
    let mut succs = vec![Vec::new(); blocks.len()];
    for (b, range) in blocks.iter().enumerate() {
        let Some(last) = range.clone().last() else {
            continue;
        };
        match &insts[last] {
            MachInst::Jmp { target } => {
                if let Some(t) = labels.get(target).and_then(|&p| block_of(p)) {
                    succs[b].push(t);
                }
            }
            MachInst::Jcc { target, .. } => {
                if let Some(t) = labels.get(target).and_then(|&p| block_of(p)) {
                    succs[b].push(t);
                }
                if b + 1 < blocks.len() {
                    succs[b].push(b + 1);
                }
            }
            MachInst::TableJmp { targets, .. } => {
                let mut blocks: Vec<usize> = targets
                    .iter()
                    .filter_map(|target| block_of(*labels.get(target)?))
                    .collect();
                blocks.sort_unstable();
                blocks.dedup();
                succs[b].extend(blocks);
            }
            // Control does not come back from either, so neither falls through.
            MachInst::Ret | MachInst::TailCallDirect { .. } | MachInst::TailCallIndirect { .. } => {
            }
            _ => {
                if b + 1 < blocks.len() {
                    succs[b].push(b + 1);
                }
            }
        }
    }
    (blocks, succs)
}

fn has_vreg(inst: &MachInst) -> bool {
    // Operands are not enumerable without another exhaustive match, and the
    // Debug form names the variant, so match on the rendered text. This runs
    // only under BLITZ_VERIFY.
    format!("{inst:?}").contains("VReg(")
}

/// Every register the caller expects back is one the prologue saves before `insts`
/// overwrites it, a call to a function that saves fewer included.
fn verify_saved_registers(insts: &[MachInst], frame: &FrameLayout) -> Vec<String> {
    let mut saved: RegSet = frame.callee_saved.iter().copied().collect();
    saved.extend(frame.saved_xmm.iter().map(|&(reg, _)| reg));
    if frame.uses_frame_pointer {
        saved.extend([Reg::RBP]);
    }
    let owed = frame.gives_back.difference(saved);
    let mut errors = Vec::new();
    for (i, inst) in insts.iter().enumerate() {
        let lost: RegSet = inst
            .defs()
            .into_iter()
            .filter(|&r| owed.contains(r))
            .collect();
        if !lost.is_empty() {
            errors.push(format!(
                "inst {i}: overwrites {lost:?}, which the caller expects back: {inst:?}"
            ));
        }
    }
    errors
}

/// Verify an emitted function and panic on any violation. No-op unless
/// `BLITZ_VERIFY` is set.
pub fn verify_machinsts_stage(
    stage: &str,
    func_name: &str,
    insts: &[MachInst],
    labels: &BTreeMap<u32, usize>,
    frame: &FrameLayout,
    spill_slots: u32,
) {
    if level() == VerifyLevel::Off {
        return;
    }
    let mut errors = verify_machinsts(insts, labels, frame.conv, frame.uses_frame_pointer);
    errors.extend(verify_saved_registers(insts, frame));
    errors.extend(verify_spill_slots(
        insts,
        labels,
        frame.spill_base,
        frame.spill_offset,
        frame.spill_offset + (spill_slots as i32) * 8,
    ));
    if !errors.is_empty() {
        panic!(
            "BLITZ_VERIFY: {} machine-level violation(s) in function '{}' after stage '{}':\n  - {}",
            errors.len(),
            func_name,
            stage,
            errors.join("\n  - ")
        );
    }
}

#[cfg(test)]
mod machine_tests {
    use super::*;
    use crate::x86::abi::{FrameRules, compute_frame_layout};
    use crate::x86::addr::Addr;
    use crate::x86::inst::{MachInst, OpSize, Operand};
    use crate::x86::reg::Reg;

    fn reg(r: Reg) -> Operand {
        Operand::Reg(r)
    }

    fn at(base: Reg) -> Addr {
        Addr {
            base: Some(base),
            index: None,
            scale: 1,
            disp: 0,
        }
    }

    fn verify(insts: &[MachInst]) -> Vec<String> {
        verify_machinsts(insts, &BTreeMap::new(), CallConv::SysV, false)
    }

    #[test]
    fn clean_stream_verifies() {
        // rdi is an argument register, so reading it needs no local write.
        let insts = vec![
            MachInst::MovRR {
                size: OpSize::S64,
                dst: reg(Reg::RAX),
                src: reg(Reg::RDI),
            },
            MachInst::Ret,
        ];
        assert_eq!(verify(&insts), Vec::<String>::new());
    }

    /// The shape of the reload-before-store bug: a store through a register
    /// nothing ever writes.
    #[test]
    fn detects_read_of_never_written_register() {
        let insts = vec![
            MachInst::MovMR {
                size: OpSize::S32,
                addr: at(Reg::R15),
                src: reg(Reg::RDI),
            },
            MachInst::Ret,
        ];
        let errors = verify(&insts);
        assert!(errors.iter().any(|e| e.contains("R15")), "{errors:?}");
    }

    /// The shape of the barrier-ordering bug: the address computation emitted
    /// after the store that uses it.
    #[test]
    fn detects_use_before_def_in_order() {
        let insts = vec![
            MachInst::MovMR {
                size: OpSize::S32,
                addr: at(Reg::RBX),
                src: reg(Reg::RDI),
            },
            MachInst::Lea {
                size: OpSize::S64,
                dst: reg(Reg::RBX),
                addr: at(Reg::RDI),
            },
            MachInst::Ret,
        ];
        let errors = verify(&insts);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("inst 0") && e.contains("RBX")),
            "{errors:?}"
        );
    }

    /// Written on one arm of a branch only: not written at the join, so the
    /// meet has to be intersection rather than union.
    #[test]
    fn detects_register_written_on_only_one_path() {
        let mut labels = BTreeMap::new();
        labels.insert(1u32, 3usize); // join block starts at inst 3
        let insts = vec![
            MachInst::Jcc {
                cc: crate::ir::condcode::CondCode::Eq,
                target: 1,
            },
            MachInst::MovRI {
                size: OpSize::S64,
                dst: reg(Reg::RBX),
                imm: 7,
            },
            MachInst::Jmp { target: 1 },
            MachInst::MovRR {
                size: OpSize::S64,
                dst: reg(Reg::RAX),
                src: reg(Reg::RBX),
            },
            MachInst::Ret,
        ];
        let errors = verify_machinsts(&insts, &labels, CallConv::SysV, false);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("inst 3") && e.contains("RBX")),
            "{errors:?}"
        );
    }

    /// The same shape, but written on both arms of a real diamond: no
    /// violation, which is what keeps the check from crying wolf on every
    /// if/else.
    #[test]
    fn accepts_register_written_on_all_paths() {
        let mut labels = BTreeMap::new();
        labels.insert(1u32, 3usize); // taken arm
        labels.insert(2u32, 4usize); // join
        let insts = vec![
            MachInst::Jcc {
                cc: crate::ir::condcode::CondCode::Eq,
                target: 1,
            },
            MachInst::MovRI {
                size: OpSize::S64,
                dst: reg(Reg::RBX),
                imm: 7,
            },
            MachInst::Jmp { target: 2 },
            MachInst::MovRI {
                size: OpSize::S64,
                dst: reg(Reg::RBX),
                imm: 9,
            },
            MachInst::MovRR {
                size: OpSize::S64,
                dst: reg(Reg::RAX),
                src: reg(Reg::RBX),
            },
            MachInst::Ret,
        ];
        assert_eq!(
            verify_machinsts(&insts, &labels, CallConv::SysV, false),
            Vec::<String>::new()
        );
    }

    #[test]
    fn zeroing_idiom_is_not_a_read() {
        let insts = vec![
            MachInst::XorRR {
                size: OpSize::S64,
                dst: reg(Reg::RAX),
                src: reg(Reg::RAX),
            },
            MachInst::Ret,
        ];
        assert_eq!(verify(&insts), Vec::<String>::new());
    }

    #[test]
    fn detects_surviving_vreg() {
        let insts = vec![
            MachInst::MovRR {
                size: OpSize::S64,
                dst: Operand::VReg(crate::egraph::extract::VReg(7)),
                src: reg(Reg::RDI),
            },
            MachInst::Ret,
        ];
        let errors = verify(&insts);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("virtual register survived")),
            "{errors:?}"
        );
    }

    /// A SysV callee may overwrite XMM6, which a Win64 function gives back.
    #[test]
    fn a_call_can_lose_a_register_the_caller_expects_back() {
        let insts = [MachInst::CallDirect {
            thread_local: false,
            target: "f".to_string(),
            conv: CallConv::SysV,
            reads: vec![],
        }];
        let lost = |conv, saved: &[Reg]| {
            let rules = FrameRules {
                conv,
                ..Default::default()
            };
            let frame = compute_frame_layout(0, saved, 0, true, rules, &[]);
            !verify_saved_registers(&insts, &frame).is_empty()
        };
        assert!(!lost(CallConv::SysV, &[]));
        assert!(lost(CallConv::Win64, &[]));
        let all: Vec<Reg> = CallConv::Win64.callee_saved().iter().collect();
        assert!(!lost(CallConv::Win64, &all));
    }

    /// A call leaves its result in RAX, so reading RAX afterwards is fine.
    #[test]
    fn call_defines_caller_saved_registers() {
        let insts = vec![
            MachInst::CallDirect {
                thread_local: false,
                target: "f".to_string(),
                conv: CallConv::SysV,
                reads: vec![],
            },
            MachInst::MovRR {
                size: OpSize::S64,
                dst: reg(Reg::RBX),
                src: reg(Reg::RAX),
            },
            MachInst::Ret,
        ];
        assert_eq!(verify(&insts), Vec::<String>::new());
    }
}

/// Every read of a Flags value happens before anything else writes EFLAGS.
///
/// EFLAGS is in no register file and no store reaches it, so a Flags value
/// cannot be spilled and reloaded the way an ordinary one can. It survives only
/// by nothing writing flags between the comparison and its consumer -- and the
/// scheduler sinks each consumer to its own use, so a `call` gets in between as
/// soon as one comparison has two of them. The result is a `cmov` reading a
/// stranger's flags, which is wrong code with no crash and no verifier to catch
/// it: the register-level checks are blind here, because EFLAGS is not a
/// register they model.
///
/// `compile::flags_remat` establishes this by re-emitting the comparison where
/// it is needed, and this is that pass proving its own result rather than
/// predicting it -- the shape `phi_removal` already uses.
///
/// Block-local on purpose. A Flags value is never a block parameter and no pass
/// creates one that crosses a block boundary; a use whose definition is in
/// another block is reported rather than assumed benign.
pub fn verify_flags_liveness(
    block_schedules: &[Vec<ScheduledInst>],
    classes: &BTreeMap<VReg, crate::x86::reg::RegClass>,
) -> Vec<String> {
    use crate::x86::reg::RegClass;

    let mut errors = Vec::new();
    let is_flags = |v: &VReg| classes.get(v) == Some(&RegClass::Flags);

    for (b, sched) in block_schedules.iter().enumerate() {
        // Where every VReg was defined, and the last index at which anything
        // wrote EFLAGS. A Flags value is written where its pair's producer ran,
        // not where the `Proj1` naming it sits: `flags_origin` says which.
        let mut defs: BTreeMap<VReg, usize> = BTreeMap::new();
        let mut clobbered_at: Option<usize> = None;

        for (i, inst) in sched.iter().enumerate() {
            for op in &inst.operands {
                if !is_flags(op) {
                    continue;
                }
                let Some((def, _)) = crate::compile::flags_origin(sched, &defs, *op) else {
                    errors.push(format!(
                        "block {b} inst {i} ({:?}): reads flags {op:?} defined in another block",
                        inst.op
                    ));
                    continue;
                };
                if let Some(c) = clobbered_at
                    && c > def
                {
                    errors.push(format!(
                        "block {b} inst {i} ({:?}) reads flags {op:?} defined at {def}, \
                         but inst {c} ({:?}) wrote EFLAGS in between",
                        inst.op, sched[c].op
                    ));
                }
            }

            if crate::compile::flags_writer(&inst.op) {
                clobbered_at = Some(i);
            }
            defs.insert(inst.dst, i);
        }
    }

    errors
}
