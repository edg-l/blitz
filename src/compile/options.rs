//! What a caller chooses about a compilation: the level and its pass switches.

use crate::stress::{self, Part};
use crate::x86::features::CpuFeatures;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptLevel {
    /// No optimizations: fast compilation, minimal rewrites.
    O0,
    /// Full optimizations: inlining, e-graph rewriting, peephole.
    O1,
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub opt_level: OptLevel,
    pub enable_peephole: bool,
    /// Replace multiplies by a constant in loops with two-cycle forms ([`crate::emit::const_mul`]).
    pub enable_const_mul: bool,
    /// Pad loop headers onto 16-byte boundaries with multi-byte NOPs.
    ///
    /// **On at `-O1`, off at `-O0`**: it buys speed with bytes, and it is the
    /// only thing that makes a loop's distance from a fetch boundary a property
    /// of the loop rather than of everything emitted before it.
    /// `BLITZ_PASSES=-loop-align` turns it off.
    pub enable_nop_alignment: bool,
    /// Copy a loop's test onto its back edge, so the back edge is the
    /// conditional and the loop closes on no unconditional `jmp`.
    ///
    /// **On at `-O1`, off at `-O0`.** It is a code-quality transform and `-O0`
    /// buys nothing with it, and keeping it off there leaves `run_diff.sh`'s
    /// `-O0`-vs-`-O1` leg able to see a bug in it. `BLITZ_PASSES=-loop-rotation`
    /// turns it off.
    pub enable_loop_rotation: bool,
    /// Copy a short returning block over a jump to it; see
    /// `jumps::duplicate_return_tails`.
    pub enable_tail_dup: bool,
    pub verbosity: Verbosity,
    /// Force the frame pointer (push rbp / mov rbp, rsp / pop rbp) to always be emitted.
    /// Defaults to `false`: the frame pointer is omitted when not needed, freeing RBP as a
    /// general-purpose register. Set to `true` for debuggability or when a frame pointer is
    /// required (e.g. kernel code).
    pub force_frame_pointer: bool,
    /// Keep small frames of functions that call none in the 128 bytes below RSP. An
    /// interrupt taken on the same stack overwrites those, so a kernel turns this off.
    pub red_zone: bool,
    /// Use SSE registers. Without them no loop is vectorized and a floating-point value
    /// does not compile. A kernel turns this off to leave the program's registers alone.
    pub sse: bool,
    /// What the processor has besides the x86-64 baseline. The code runs only on one that has
    /// all of it.
    pub cpu: CpuFeatures,
    /// Enable Loop-Invariant Code Motion (LICM) before e-graph optimization.
    pub enable_licm: bool,
    /// Turn an address recomputed from the induction variable into a pointer the
    /// loop carries, before e-graph optimization. On at -O1; `docs/MEASURED.md`
    /// has the measurement.
    pub enable_lsr: bool,
    /// Keep a value a loop stores in a register for the next iteration's load
    /// of it, instead of reloading it (`compile::carry`).
    pub enable_carry: bool,
    /// Make a load that every round of a loop repeats once, in front of it
    /// (`compile::load_hoist`).
    pub enable_load_hoist: bool,
    /// Eliminate dead loads. The CFG half of DCE -- constant branch folding and
    /// unreachable-block removal -- is not gated on this and runs at every level.
    pub enable_dce: bool,
    /// Do counted loops a vector at a time (`compile::vectorize`).
    pub enable_vectorize: bool,
    /// Prove counting loops' indices non-negative from their exit tests, so a
    /// sign extension of one becomes a zero extension.
    pub enable_index_range: bool,
    /// Put every value in a frame slot and borrow registers one instruction at
    /// a time (`regalloc::fast`), instead of the Chaitin-Briggs colouring
    /// allocator.
    ///
    /// **On at `-O0`, off at `-O1`.** That is the point: the two levels stop
    /// sharing an allocator, so an allocation bug becomes a disagreement
    /// `run_diff.sh` can see rather than an answer both levels give, and the
    /// bug priors put regalloc first by a wide margin. It also skips the
    /// pressure splitter, which an allocator holding nothing across an
    /// instruction has no use for -- worth 1.41x on a 6048-line input.
    ///
    /// `BLITZ_PASSES=-fast-regalloc` puts `-O0` back on the colouring path.
    pub enable_fast_regalloc: bool,
    /// Order each block with the list scheduler (`compile::list_schedule`). Off, an
    /// instruction goes in the earliest place between two effectful ops that its
    /// dependences allow: a second implementation of the same contract, with no
    /// heuristic. Off at `-O0`, for the reason `regalloc::fast` is on there: the two
    /// levels then disagree about any scheduling bug instead of giving the same wrong
    /// answer, which is the comparison `run_diff.sh` already makes.
    /// `BLITZ_PASSES=+list-sched` at `-O0` and `-list-sched` at `-O1` swap them.
    pub enable_list_scheduling: bool,
    /// Extract the cheapest node of each class. Off, extraction keeps the
    /// first legal one (`extract::ExtractPolicy::FirstLegal`), the operation as
    /// written: a second implementation of extraction, and with it an oracle
    /// for every rewrite rule, since a rule that changes a value then makes the
    /// two levels disagree. Off at `-O0`, for that reason and the one
    /// `enable_list_scheduling` gives. `BLITZ_PASSES=+cost-extract` at `-O0`
    /// and `-cost-extract` at `-O1` swap them.
    pub enable_cost_extraction: bool,
    /// Enable intra-block store-to-load and load-to-load forwarding.
    pub enable_store_forwarding: bool,
    /// Enable intra-block dead store elimination.
    pub enable_dse: bool,
    /// Stores to one address that end every way into a join become one store at
    /// the join; see `compile::store_join`.
    pub enable_store_join: bool,
    /// A block that is the only way into the next becomes one block with it; see
    /// `compile::block_join`.
    pub enable_block_join: bool,
    /// A branch whose arms only choose the value a join receives becomes a
    /// `Select`; see `compile::ifconv`.
    pub enable_ifconv: bool,
    /// Copy a loop's body per value of a parameter that only holds constants;
    /// see `compile::specialize`.
    pub enable_specialize: bool,
    /// Copy the body of a short loop once per iteration;
    /// see `compile::unroll`.
    pub enable_unroll: bool,
    /// Run the first or the last round of a loop apart, where a choice by the counter changes
    /// there (`compile::split_rounds`).
    pub enable_split_rounds: bool,
    /// Mask a running total where it is read rather than on every iteration;
    /// see `compile::mask_sink`.
    pub enable_mask_sink: bool,
    /// Compute what a loop that only counts and sums would; see
    /// `compile::closed_form`.
    pub enable_closed_form: bool,
    /// Read a chain of shifts and xors, such as a CRC's, from small tables; see
    /// `compile::xor_tables`.
    pub enable_xor_tables: bool,
    /// Compute what a loop that only shifts and xors would leave; see
    /// `compile::linear_loop`.
    pub enable_linear_loop: bool,
    /// Take the operand of a loop's sum that is ready last, last; see
    /// `compile::reassociate`.
    pub enable_reassociate: bool,
    /// A branch on a condition read out as a value branches on the condition;
    /// see `compile::branch_cond`.
    pub enable_branch_cond: bool,
    /// A value a branch proves not negative is divided and widened unsigned below it; see
    /// `compile::branch_facts`.
    pub enable_branch_facts: bool,
    /// Load a constant a loop passes on its way out on the way out. See
    /// `compile::exit_edges`.
    pub enable_exit_edges: bool,
    /// Two branches that hold a value between two constants become one unsigned compare;
    /// see `compile::range_check`.
    pub enable_range_check: bool,
    /// Remove block parameters whose predecessors all pass one VReg, and
    /// linearize again over the reduced CFG.
    ///
    /// A canonicalization rather than an optimization: SSA construction creates a
    /// parameter for every variable live across an edge and never revisits it, and
    /// 85-94% of them turn out to name a single value.
    pub enable_phi_removal: bool,
    /// Remove block parameters whose predecessors all pass the same constant,
    /// before the rewrite, so the rules fold through them.
    ///
    /// **Off at `-O0`, for the same reason the dead-load half of DCE is.** A
    /// parameter carrying a merged constant is a source variable at the merge,
    /// and removing it takes away the storage a debugger would read it from;
    /// `-O0` is the level that maps to source. Being an `-O1`-only pass also
    /// puts it inside what `run_diff.sh`'s `-O0`-vs-`-O1` leg can see, where a
    /// transform running at both levels is visible only to the `cc` oracle.
    pub enable_sccp: bool,
    /// Enable function inlining before optimization.
    pub enable_inlining: bool,
    /// This module is the entire program being linked, so a function no path
    /// from `main` reaches is dead and can be dropped.
    ///
    /// **Defaults to `false`, and the default is the safe one.** A module is a
    /// translation unit; nothing inside the compiler can tell whether a
    /// definition it holds is the one another object needs at link time. Only
    /// the driver knows, and only when it is producing an executable from this
    /// module alone -- with `-c`, or with a second input file, an unreferenced
    /// definition must survive or the object is unlinkable, unless it is
    /// [`Linkage::Local`](crate::ir::function::Linkage).
    pub whole_program: bool,
    /// Turn a tail call to this same function into a jump to the top of its own
    /// body. Off at `-O0`: the recursion's frames are what a debugger walks.
    pub enable_tail_calls: bool,
    /// Turn calls of `memcpy`, `memmove` and `memset` for a few bytes into loads and stores,
    /// and `strlen` of a constant into its length;
    /// see `compile::memory_calls`.
    pub enable_memory_calls: bool,
    /// Call the C library's `sincos` once instead of `sin` and `cos` of one angle
    /// (`compile::sincos`). A program without a C library that gets `sin` and `cos` from elsewhere
    /// has to turn this off or to have a `sincos` too.
    pub enable_sincos: bool,
    /// Give the values that are spilled to the frame a slot in common where they are not
    /// needed at once (`compile::slot_sharing`).
    pub enable_slot_sharing: bool,
    /// Read a spilled value from a register that is free where it is needed; see
    /// `emit::slot_registers`.
    pub enable_slot_registers: bool,
    /// Turn a self tail call into a loop in the IR; see `compile::tail_loop`.
    pub enable_tail_loop: bool,
    /// Make functions that call each other in tail position one loop; see
    /// `compile::tail_cycle`.
    pub enable_tail_cycle: bool,
    /// Drop instructions from the final stream whose result nothing reads.
    /// Off at `-O0`, where a value nobody reads is still one somebody may inspect.
    pub enable_dead_insts: bool,
    /// Turn a load, an operation and a store back into one instruction:
    /// `emit::mem_fold`.
    pub enable_mem_fold: bool,
    /// Maximum inlining rescan iterations per caller function. Each rescan inlines one level
    /// of calls; a depth-3 chain A->B->C->D needs 3 rescans. Note: this limits rescans,
    /// not true nesting depth; a function with many independent leaf calls also consumes
    /// iterations. Default 3 handles most practical transitive inlining.
    pub max_inline_depth: u32,
    /// Maximum callee e-graph node count (before rewriting) for inlining eligibility.
    /// Measures raw e-nodes from IR construction, not post-optimization size. Rough proxy
    /// for code complexity. Default 50 corresponds to roughly 20-30 IR instructions.
    pub max_inline_nodes: usize,
    /// Maximum weighted cost for inlining a callee. Each IR operation has a weight
    /// (e.g. Add=1, SDiv=10, Call=20). If the total cost exceeds this threshold,
    /// the callee is not inlined (unless it has a single caller). Default 100.
    pub inline_cost_threshold: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verbosity {
    Silent,
    Normal,
    Verbose,
}

/// The switch a pass name in `BLITZ_PASSES` stands for.
type PassSwitch = fn(&mut CompileOptions) -> &mut bool;

/// Every name `BLITZ_PASSES` accepts.
const PASSES: &[(&str, PassSwitch)] = &[
    ("licm", |o| &mut o.enable_licm),
    ("lsr", |o| &mut o.enable_lsr),
    ("carry", |o| &mut o.enable_carry),
    ("load-hoist", |o| &mut o.enable_load_hoist),
    ("dce", |o| &mut o.enable_dce),
    ("store-forwarding", |o| &mut o.enable_store_forwarding),
    ("dse", |o| &mut o.enable_dse),
    ("store-join", |o| &mut o.enable_store_join),
    ("block-join", |o| &mut o.enable_block_join),
    ("ifconv", |o| &mut o.enable_ifconv),
    ("specialize", |o| &mut o.enable_specialize),
    ("unroll", |o| &mut o.enable_unroll),
    ("split-rounds", |o| &mut o.enable_split_rounds),
    ("mask-sink", |o| &mut o.enable_mask_sink),
    ("closed-form", |o| &mut o.enable_closed_form),
    ("xor-tables", |o| &mut o.enable_xor_tables),
    ("linear-loop", |o| &mut o.enable_linear_loop),
    ("reassociate", |o| &mut o.enable_reassociate),
    ("branch-cond", |o| &mut o.enable_branch_cond),
    ("branch-facts", |o| &mut o.enable_branch_facts),
    ("exit-edges", |o| &mut o.enable_exit_edges),
    ("range-check", |o| &mut o.enable_range_check),
    ("phi-removal", |o| &mut o.enable_phi_removal),
    ("sccp", |o| &mut o.enable_sccp),
    ("inlining", |o| &mut o.enable_inlining),
    ("memory-calls", |o| &mut o.enable_memory_calls),
    ("sincos", |o| &mut o.enable_sincos),
    ("slot-sharing", |o| &mut o.enable_slot_sharing),
    ("slot-registers", |o| &mut o.enable_slot_registers),
    ("tail-calls", |o| &mut o.enable_tail_calls),
    ("tail-loop", |o| &mut o.enable_tail_loop),
    ("tail-cycle", |o| &mut o.enable_tail_cycle),
    ("dead-insts", |o| &mut o.enable_dead_insts),
    ("mem-fold", |o| &mut o.enable_mem_fold),
    ("peephole", |o| &mut o.enable_peephole),
    ("const-mul", |o| &mut o.enable_const_mul),
    ("vectorize", |o| &mut o.enable_vectorize),
    ("index-range", |o| &mut o.enable_index_range),
    ("fast-regalloc", |o| &mut o.enable_fast_regalloc),
    ("list-sched", |o| &mut o.enable_list_scheduling),
    ("cost-extract", |o| &mut o.enable_cost_extraction),
    ("loop-align", |o| &mut o.enable_nop_alignment),
    ("loop-rotation", |o| &mut o.enable_loop_rotation),
    ("tail-dup", |o| &mut o.enable_tail_dup),
];

impl CompileOptions {
    /// Apply `BLITZ_PASSES` to the pipeline this level configured.
    ///
    /// The optimization level is the only pipeline *configuration* this compiler
    /// offers: `-O0` and `-O1` are what it claims to compile correctly, and every
    /// gate runs those two. Deviating from a level is a debugging facility, for
    /// bisecting the pass set to attribute a miscompile. It lives in the
    /// environment beside `BLITZ_DEBUG` and `BLITZ_VERIFY` for that reason.
    ///
    /// `BLITZ_CPU` names a processor as `-march=` does, and wins over it.
    ///
    /// The syntax of `BLITZ_PASSES` is signed deltas against the level, comma separated:
    ///
    /// ```text
    /// BLITZ_PASSES=-licm            # -O1 without LICM
    /// BLITZ_PASSES=+inlining        # -O0 with inlining
    /// BLITZ_PASSES=-dse,-dce
    /// ```
    ///
    /// Both directions are needed: `-O0 +inlining` is as much a bisection step as
    /// `-O1 -licm`, so a disable-only list could not express half of them.
    ///
    /// An unknown pass name is a hard error rather than a silent no-op. A typo in
    /// a bisection step that quietly changes nothing would attribute a bug to the
    /// wrong pass, which is worse than not bisecting.
    ///
    /// `BLITZ_STRESS` turns on half of what this processor has past the baseline, and flips one
    /// pass in six first, and what `BLITZ_PASSES` names wins.
    pub fn apply_pass_overrides(&mut self) -> Result<(), String> {
        for (salt, (_, field)) in PASSES.iter().enumerate() {
            if stress::choice(Part::Passes, salt as u64).is_some_and(|r| r % 6 == 0) {
                *field(self) = !*field(self);
            }
        }
        #[cfg(target_arch = "x86_64")]
        for (salt, name) in ["popcnt", "lzcnt", "bmi", "bmi2", "sse4.1", "avx2"]
            .iter()
            .enumerate()
        {
            let is_on = stress::choice(Part::Cpu, salt as u64).is_some_and(|r| r % 2 == 0);
            let has_it = CpuFeatures::native().switch(name).is_some_and(|on| *on);
            if is_on && has_it {
                *self.cpu.switch(name).expect("a known name") = true;
            }
        }
        if let Ok(level) = std::env::var("BLITZ_CPU") {
            self.cpu = CpuFeatures::of_level(&level)
                .ok_or_else(|| format!("BLITZ_CPU: unknown processor `{level}`"))?;
        }
        let Ok(spec) = std::env::var("BLITZ_PASSES") else {
            return Ok(());
        };
        for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (on, name) = match item.split_at(1) {
                ("+", rest) => (true, rest),
                ("-", rest) => (false, rest),
                _ => {
                    return Err(format!(
                        "BLITZ_PASSES: `{item}` must start with `+` or `-` (e.g. `-licm`)"
                    ));
                }
            };
            let Some((_, field)) = PASSES.iter().find(|(known, _)| *known == name) else {
                let known: Vec<&str> = PASSES.iter().map(|(name, _)| *name).collect();
                return Err(format!(
                    "BLITZ_PASSES: unknown pass `{name}`; known: {}",
                    known.join(", ")
                ));
            };
            *field(self) = on;
        }
        Ok(())
    }

    pub fn o0() -> Self {
        CompileOptions {
            opt_level: OptLevel::O0,
            enable_peephole: false,
            enable_const_mul: false,
            enable_nop_alignment: false,
            enable_loop_rotation: false,
            enable_tail_dup: false,
            verbosity: Verbosity::Silent,
            force_frame_pointer: false,
            red_zone: true,
            sse: true,
            cpu: CpuFeatures::BASELINE,
            enable_licm: false,
            enable_lsr: false,
            enable_carry: false,
            enable_load_hoist: false,
            enable_dce: false,
            enable_vectorize: false,
            enable_index_range: false,
            enable_fast_regalloc: true,
            enable_list_scheduling: false,
            enable_cost_extraction: false,
            enable_store_forwarding: false,
            enable_dse: false,
            enable_store_join: false,
            enable_block_join: false,
            enable_ifconv: false,
            enable_specialize: false,
            enable_unroll: false,
            enable_split_rounds: false,
            enable_mask_sink: false,
            enable_closed_form: false,
            enable_xor_tables: false,
            enable_linear_loop: false,
            enable_reassociate: false,
            enable_branch_cond: false,
            enable_branch_facts: false,
            enable_exit_edges: false,
            enable_range_check: false,
            enable_phi_removal: true,
            enable_sccp: false,
            enable_inlining: false,
            whole_program: false,
            enable_tail_calls: false,
            enable_memory_calls: false,
            enable_sincos: false,
            enable_slot_sharing: false,
            enable_slot_registers: false,
            enable_tail_loop: false,
            enable_tail_cycle: false,
            enable_dead_insts: false,
            enable_mem_fold: false,
            max_inline_depth: 3,
            max_inline_nodes: 50,
            inline_cost_threshold: 0,
        }
    }

    pub fn o1() -> Self {
        CompileOptions {
            opt_level: OptLevel::O1,
            enable_peephole: true,
            enable_const_mul: true,
            enable_nop_alignment: true,
            enable_loop_rotation: true,
            enable_tail_dup: true,
            verbosity: Verbosity::Silent,
            force_frame_pointer: false,
            red_zone: true,
            sse: true,
            cpu: CpuFeatures::BASELINE,
            enable_licm: true,
            enable_lsr: true,
            enable_carry: true,
            enable_load_hoist: true,
            enable_dce: true,
            enable_vectorize: true,
            enable_index_range: true,
            enable_fast_regalloc: false,
            enable_list_scheduling: true,
            enable_cost_extraction: true,
            enable_store_forwarding: true,
            enable_dse: true,
            enable_store_join: true,
            enable_block_join: true,
            enable_ifconv: true,
            enable_specialize: true,
            enable_unroll: true,
            enable_split_rounds: true,
            enable_mask_sink: true,
            enable_closed_form: true,
            enable_xor_tables: true,
            enable_linear_loop: true,
            enable_reassociate: true,
            enable_branch_cond: true,
            enable_branch_facts: true,
            enable_exit_edges: true,
            enable_range_check: true,
            enable_phi_removal: true,
            enable_sccp: true,
            enable_inlining: true,
            whole_program: false,
            enable_tail_calls: true,
            enable_memory_calls: true,
            enable_sincos: true,
            enable_slot_sharing: true,
            enable_slot_registers: true,
            enable_tail_loop: true,
            enable_tail_cycle: true,
            enable_dead_insts: true,
            enable_mem_fold: true,
            max_inline_depth: 3,
            max_inline_nodes: 50,
            inline_cost_threshold: 100,
        }
    }
}

impl Default for CompileOptions {
    fn default() -> Self {
        CompileOptions::o1()
    }
}
