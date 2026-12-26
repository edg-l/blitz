//! End-to-end compilation pipeline for Blitz.
//!
//! [`compile`] runs one function through the phases below, one module each.
//! `docs/LAYOUT.md` lists the passes inside them.
//!
//! 1. `ir_passes`: IR optimizations, e-graph rewriting, extraction, and the
//!    linear form that gives each value its virtual registers
//! 2. `order`: the order each block's instructions run in
//! 3. `allocate`: live-range splitting and register allocation
//! 4. `blocks`: machine instructions for each block
//! 5. `body`: passes over the machine code, and its encoding

use crate::egraph::EGraph;
use crate::emit::object::ObjectFile;
use crate::ir::call_conv::CallConv;
use crate::ir::effectful::EffectfulOp;
use crate::ir::function::Function;
use crate::ir::source::Line;
use crate::ir::types::Type;
use crate::schedule::scheduler::schedule_in_order;
use crate::trace;
use crate::x86::abi::{FrameRules, check_signature, compute_frame_layout};
use crate::x86::inst::{LabelId, MachInst};
use crate::x86::reg::RegClass;

mod accesses;
pub mod alias;
mod allocate;
mod availability;
pub(crate) mod barrier;
mod block_join;
mod blocks;
mod body;
mod branch_cond;
mod branch_facts;
mod call_args;
mod canon;
mod carry;
pub(crate) mod cfg;
mod closed_form;
mod copy_loop;
mod dce;
pub(crate) mod dead_arms;
mod dependence;
pub mod dse;
mod edge_copies;
mod effectful;
mod entry_loads;
mod error;
mod escape;
mod exit_edges;
mod flags_remat;
pub mod forward;
mod ifconv;
mod indvar;
pub(crate) mod interp;
mod ir_passes;
mod ir_print;
mod jumps;
mod late_reads;
mod latency;
mod licm;
mod linear_loop;
mod linearize;
mod list_schedule;
mod load_hoist;
pub(crate) mod lower;
mod lsr;
mod mask_sink;
mod memory_calls;
mod module;
mod options;
mod order;
mod phi_removal;
mod precolor;
pub(crate) mod pressure;
pub mod program_point;
mod range_check;
mod ranges;
mod reassociate;
mod rotate;
mod sccp;
mod sincos;
mod slot_args;
mod slot_sharing;
mod specialize;
pub(crate) mod split;
mod split_rounds;
mod state;
mod store_join;
pub(crate) mod tail_call;
mod tail_cycle;
mod tail_loop;
mod target;
mod terminator;
mod traps;
mod unroll;
mod vectorize;
mod xor_tables;

pub use alias::{AddrBase, AliasInfo};
pub use error::{CompileError, DiagnosticSink, IrLocation};
pub(crate) use flags_remat::{flags_origin, writes_flags as flags_writer};
#[doc(hidden)]
pub use interp::byte_results;
pub use ir_print::{compile_module_to_ir, compile_to_ir_string};
pub use module::{compile_module, compile_module_with_globals};
pub use options::{CompileOptions, OptLevel, Verbosity};

use blocks::lower_blocks;
use body::Body;
use ir_passes::{linearize_function, run_ir_passes};
use state::{FnState, LowerCtx};

/// One entry of a block's machine code.
pub(crate) enum BlockItem {
    /// An instruction and the source line it is for.
    Inst(MachInst, Line),
    BindLabel(LabelId),
}

/// Compiles a single function to an object file.
///
/// Consumes the `Function`, its embedded e-graph included.
pub fn compile(
    mut func: Function,
    opts: &CompileOptions,
    mut sink: Option<&mut dyn DiagnosticSink>,
) -> Result<ObjectFile, CompileError> {
    trace::init_tracing();
    check_abi(&func)?;
    target::fit(&mut func, opts.cpu);
    let mut egraph = func
        .egraph
        .take()
        .expect("Function must contain an EGraph; use FunctionBuilder::finalize()");

    let passes = run_ir_passes(&mut func, &mut egraph, opts, &mut sink)?;
    let linear = linearize_function(&mut func, &mut egraph, passes, opts)?;
    let func = &func;

    let insts = &linear.lin.block_vreg_insts;
    let schedules: Vec<_> = insts.iter().map(|i| schedule_in_order(i)).collect();
    if let Some(sink) = sink.as_mut() {
        let insts: usize = schedules.iter().map(Vec::len).sum();
        sink.phase_stats("schedule", &format!("insts={insts}"));
    }
    let mut st = FnState::new(func, &egraph, opts, &linear, schedules);
    if cfg!(debug_assertions) {
        order::assert_every_vreg_is_typed(&st);
    }
    let in_sse = |ty: &Type| ty.reg_class() == RegClass::XMM;
    if !opts.sse && st.vreg_types.values().any(in_sse) {
        let why = "a value needs an SSE register, and the options rule those out";
        return Err(CompileError::new("regalloc", &func.name, why));
    }
    let groups = order::order_blocks(&mut st, &linear.lin.block_snapshots);
    order::attach_effectful_operands(&mut st, groups)?;
    order::hoist_param_markers(&mut st.schedules);
    order::rematerialize_flags(&mut st);

    let allocated = allocate::allocate(&mut st)?;
    if let Some(sink) = sink.as_mut() {
        let stats = format!(
            "regs_used={}, spill_slots={}",
            allocated.regs.assignment.len(),
            st.slots.count()
        );
        sink.phase_stats("regalloc", &stats);
    }

    check_must_tails(func, &egraph)?;
    let tail_calls = tail_call::tail_calls(func, &egraph, opts.enable_tail_calls);
    if tail_calls.iter().any(Option::is_some) {
        trace::fired("tail-call");
    }
    // A tail call pushes no return address and runs after the frame is gone, so
    // only a call that returns here needs RSP moved and aligned. Machine code that
    // uses the stack does too.
    let returning_calls = func.blocks.iter().zip(&tail_calls).any(|(block, tail)| {
        let uses_stack = |op: &&EffectfulOp| op.uses_stack();
        let pushes = |op: &EffectfulOp| match op {
            EffectfulOp::Call { arg_tys, conv, .. } => conv.stack_words(arg_tys) > 0,
            _ => false,
        };
        block.ops.iter().filter(uses_stack).count() > usize::from(tail.is_some())
            || block.ops.iter().any(pushes)
    });
    let shadow_space = func
        .blocks
        .iter()
        .flat_map(|block| &block.ops)
        .map(|op| match op {
            EffectfulOp::Call { conv, .. } => conv.shadow_space() as u32,
            _ => 0,
        });
    let frame = compute_frame_layout(
        st.slots.count(),
        &allocated.regs.callee_saved_used,
        shadow_space.max().unwrap_or(0),
        returning_calls,
        FrameRules {
            frame_pointer: st.frame_pointer,
            red_zone: opts.red_zone,
            sse: opts.sse,
            conv: func.conv,
            moves_stack: func.moves_stack(),
        },
        &func.stack_slots,
    );
    let ctx = LowerCtx {
        st: &st,
        regs: &allocated.regs,
        frame: &frame,
        param_vregs: allocated.param_vregs.iter().map(|&(v, _)| v).collect(),
        latency_bound: allocated.latency_bound,
    };
    // Which block dominates which is the reverse postorder's question. What
    // should follow a block in memory is another, and only that matters here.
    let layout_order = cfg::block_layout_order(func);
    let lowered = lower_blocks(&ctx, &layout_order, &tail_calls)?;

    let mut body = Body::new(&ctx, &layout_order, lowered);
    if opts.enable_slot_registers {
        body.read_slots_from_registers();
    }
    if opts.enable_dead_insts || opts.enable_mem_fold {
        body.drop_dead_insts();
    }
    if opts.enable_nop_alignment {
        body.align_loops();
    }
    let object = body.encode();
    if let Some(sink) = sink.as_mut() {
        sink.phase_stats("encoding", &format!("bytes={}", object.code.len()));
    }
    Ok(object)
}

/// Rejects a call that has to leave the function by a jump and cannot.
fn check_must_tails(func: &Function, egraph: &EGraph) -> Result<(), CompileError> {
    for block in &func.blocks {
        for (at, op) in block.ops.iter().enumerate() {
            let EffectfulOp::Call { callee, .. } = op else {
                continue;
            };
            if !tail_call::is_must_tail(op) {
                continue;
            }
            tail_call::check_must_tail(func, egraph, &block.ops, at).map_err(|why| {
                let message = format!("tail call to '{callee}': {why}");
                CompileError::new("tail-call", &func.name, message).in_block(block.id)
            })?;
        }
    }
    Ok(())
}

/// Rejects a signature the ABI layer cannot implement, the function's own or a
/// callee's, before any pass assumes every argument has a register class. Rejects
/// a return that does not match the function's signature too, and what an interrupt's
/// handler cannot be.
fn check_abi(func: &Function) -> Result<(), CompileError> {
    let error = |message: String| CompileError::new("abi", &func.name, message);
    check_signature(func.conv, &func.param_types, &func.return_types)
        .map_err(|why| error(format!("signature of '{}': {why}", func.name)))?;
    if let CallConv::Interrupt { error_code } = func.conv {
        let pushed = 1 + usize::from(error_code);
        let all_words = func.param_types.iter().all(|ty| *ty == Type::I64.into());
        if func.param_types.len() > pushed || !all_words || !func.return_types.is_empty() {
            return Err(error(format!(
                "'{}' is entered by an interrupt: it has at most {pushed} parameter(s), all I64, \
                 and returns nothing",
                func.name
            )));
        }
    }
    for block in &func.blocks {
        for op in &block.ops {
            match op {
                EffectfulOp::Call {
                    callee,
                    conv: CallConv::Interrupt { .. },
                    ..
                } => {
                    let why = format!("'{callee}' is entered by an interrupt and cannot be called");
                    return Err(error(why).in_block(block.id));
                }
                EffectfulOp::Call {
                    callee,
                    arg_tys,
                    ret_tys,
                    conv,
                    ..
                } => check_signature(*conv, arg_tys, ret_tys).map_err(|why| {
                    error(format!("call to '{callee}': {why}")).in_block(block.id)
                })?,
                EffectfulOp::Ret { vals, .. } if vals.len() != func.return_types.len() => {
                    let (returned, declared) = (vals.len(), func.return_types.len());
                    return Err(error(format!(
                        "'{}' returns {returned} value(s) and declares {declared}",
                        func.name
                    ))
                    .in_block(block.id));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
