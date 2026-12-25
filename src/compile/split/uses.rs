//! How the values of a function are used, which says what moving one to a slot costs.

use crate::compile::cfg::block_loop_depths;
use crate::ir::op::{Op, PureOp};

use super::{SplitRequest, call_args};

/// How a value is used, over the whole function.
#[derive(Default, Clone)]
pub(super) struct Uses {
    /// What reloading it at every read would cost. A read counts 8 for each loop
    /// around it, a guess at the trip count. The order is all that matters: one
    /// level has to outweigh any number of reads a level further out.
    pub cost: u64,
    /// The blocks that read it, ascending.
    pub blocks: Vec<usize>,
    /// The block, instruction and operand of each read, ascending.
    reads: Vec<(usize, usize, usize)>,
    /// The block defining it, unless a `BlockParam` marker does.
    ///
    /// A parameter that passes a dominating definition straight through has no
    /// marker: it and that value are one VReg. Routing it moves the value, so the
    /// block defining it keeps it in a register, and every predecessor stores it.
    pub def_block: Option<usize>,
    /// The block and position of the first instruction that names it as its result, a
    /// marker among them.
    pub first_def: Option<(usize, usize)>,
    /// It can be emitted again at each use for nothing.
    pub recomputable: bool,
}

impl Uses {
    /// The instruction and operand of each read in `block`, ascending.
    pub(super) fn in_block(&self, block: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let from = self.reads.partition_point(|read| read.0 < block);
        let reads = self.reads[from..].iter();
        reads
            .take_while(move |read| read.0 == block)
            .map(|&(_, inst, operand)| (inst, operand))
    }

    /// What taking the value out of the register file costs, wherever it is read.
    pub(super) fn cost_to_move(&self) -> u64 {
        if self.recomputable { 0 } else { self.cost }
    }
}

/// Indexed by VReg, of which there are `vreg_count`. This runs every split round, and a map
/// node per value would be most of what those rounds spend.
pub(super) fn collect_uses(req: &SplitRequest, vreg_count: usize) -> Vec<Uses> {
    let mut uses = vec![Uses::default(); vreg_count];
    let depths = block_loop_depths(req.func);
    for (block_idx, schedule) in req.schedules.iter().enumerate() {
        let weight = 8u64.pow(depths[block_idx].min(8));
        for (at, inst) in schedule.iter().enumerate() {
            for (operand_idx, operand) in inst.operands.iter().enumerate() {
                let uses = &mut uses[operand.0 as usize];
                uses.reads.push((block_idx, at, operand_idx));
                uses.cost = uses.cost.saturating_add(weight);
                if uses.blocks.last() != Some(&block_idx) {
                    uses.blocks.push(block_idx);
                }
            }
            let defined = &mut uses[inst.dst.0 as usize];
            defined.first_def.get_or_insert((block_idx, at));
            defined.recomputable |= inst.op.is_rematerializable();
            if !matches!(inst.op, Op::Pure(PureOp::BlockParam(..))) && !inst.op.has_no_result() {
                defined.def_block = Some(block_idx);
            }
        }
    }
    // A call argument has to be live at its call, so it is never emitted again.
    for vreg in req.schedules.iter().flat_map(|sched| call_args(sched)) {
        uses[vreg.0 as usize].recomputable = false;
    }
    uses
}
