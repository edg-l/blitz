//! The IR as text: the values and their order just before register allocation.

use std::collections::BTreeSet;

use crate::ir::function::Function;
use crate::ir::print::{PrintableBlock, PrintableGroup, ValueNames, print_function_ir};
use crate::schedule::scheduler::schedule_in_order;
use crate::trace;

use super::ir_passes::{linearize_function, run_ir_passes};
use super::module::run_module_passes;
use super::order::order_blocks;
use super::state::FnState;
use super::{CompileError, CompileOptions};

/// Runs `func` through the same phases as [`super::compile`], up to the order of
/// its instructions, and prints it.
pub fn compile_to_ir_string(
    mut func: Function,
    opts: &CompileOptions,
) -> Result<String, CompileError> {
    trace::init_tracing();
    let mut egraph = func
        .egraph
        .take()
        .expect("Function must contain an EGraph; use FunctionBuilder::finalize()");

    let passes = run_ir_passes(&mut func, &mut egraph, opts, &mut None)?;
    let linear = linearize_function(&mut func, &mut egraph, passes, opts)?;
    let insts = &linear.lin.block_vreg_insts;
    let schedules = insts.iter().map(|i| schedule_in_order(i)).collect();
    let mut st = FnState::new(&func, &egraph, opts, &linear, schedules);
    let groups = order_blocks(&mut st, &linear.lin.block_snapshots);

    let blocks: Vec<PrintableBlock> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(block_idx, block)| {
            // Group `k` runs before effectful op `k`, and the last one before the
            // terminator.
            let (terminator, effectful) =
                block.ops.split_last().expect("block must have terminator");
            let mut printed: Vec<PrintableGroup> = effectful
                .iter()
                .cloned()
                .map(Some)
                .chain([None])
                .map(|barrier| PrintableGroup {
                    pure_ops: Vec::new(),
                    barrier,
                })
                .collect();
            for inst in &st.schedules[block_idx] {
                let group = groups[block_idx].get(&inst.dst).copied();
                let group = group.unwrap_or(0);
                printed[group].pure_ops.push(inst.clone());
            }
            PrintableBlock {
                id: block.id,
                param_types: block.param_types.clone(),
                groups: printed,
                terminator: terminator.clone(),
            }
        })
        .collect();
    Ok(print_function_ir(
        &func,
        &blocks,
        &ValueNames {
            class_to_vreg: &st.class_to_vreg,
            extraction: st.extraction,
            unionfind: &egraph.unionfind,
        },
    ))
}

/// Prints the IR of every function of a module, after the passes that see all of
/// them at once.
pub fn compile_module_to_ir(
    mut functions: Vec<Function>,
    opts: &CompileOptions,
) -> Result<String, CompileError> {
    run_module_passes(&mut functions, opts, &BTreeSet::new(), &[]);
    let printed: Result<Vec<String>, CompileError> = functions
        .into_iter()
        .map(|func| compile_to_ir_string(func, opts))
        .collect();
    Ok(printed?.join("\n"))
}
