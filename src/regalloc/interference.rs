use std::collections::{BTreeMap, BTreeSet};

use crate::egraph::extract::VReg;
use crate::ir::effectful::SyncOp;
use crate::ir::op::{MachOp, Op, PseudoOp, PureOp};
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::inst::AluOp;
use crate::x86::reg::{Reg, RegClass, RegSet};

use super::liveness::LivenessInfo;

/// A set of VReg indices held as a sorted `Vec`.
///
/// The interference graph is the allocator's densest structure -- every program
/// point contributes an all-pairs edge insert over its live set, and coalescing
/// unions whole neighbourhoods -- so the per-element cost of the set is what the
/// pass costs. A `BTreeSet` pays an allocation and a tree descent per insert; a
/// sorted `Vec` pays a binary search and a memmove over a contiguous run, and
/// stores four bytes per neighbour instead of a node.
///
/// `LivenessInfo` holds its per-program-point sets in the same form, for the
/// same reason: it copies the running live set once per instruction. So does
/// `GlobalLiveness`, whose fixpoint rebuilds a block's live-out from every
/// successor's live-in on every round; there the whole update is one
/// [`VRegSet::union_minus`] merge per edge rather than an insert per member.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct VRegSet {
    elems: Vec<u32>,
}

impl VRegSet {
    pub fn new() -> Self {
        Self { elems: Vec::new() }
    }

    /// Insert `v`; returns whether it was absent.
    pub fn insert(&mut self, v: usize) -> bool {
        match self.elems.binary_search(&(v as u32)) {
            Ok(_) => false,
            Err(i) => {
                self.elems.insert(i, v as u32);
                true
            }
        }
    }

    /// Remove `v`; returns whether it was present.
    pub fn remove(&mut self, v: usize) -> bool {
        match self.elems.binary_search(&(v as u32)) {
            Ok(i) => {
                self.elems.remove(i);
                true
            }
            Err(_) => false,
        }
    }

    pub fn contains(&self, v: usize) -> bool {
        self.elems.binary_search(&(v as u32)).is_ok()
    }

    pub fn len(&self) -> usize {
        self.elems.len()
    }

    pub fn is_empty(&self) -> bool {
        self.elems.is_empty()
    }

    pub fn clear(&mut self) {
        self.elems.clear();
    }

    /// Ascending, which is what every caller that cares about order wants.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.elems.iter().map(|&v| v as usize)
    }

    /// Add every member of `other` that is not a member of `minus`.
    ///
    /// The dataflow in [`super::global_liveness`] is written entirely in this
    /// shape -- `live_out(B) = union of live_in(S) - params(S)`, `live_in(B) =
    /// use(B) + (live_out(B) - def(B))` -- and doing it a member at a time costs
    /// a binary search and a memmove each. Both operands are sorted, so one
    /// merge pass builds the answer.
    pub fn union_minus(&mut self, other: &VRegSet, minus: &VRegSet) {
        let mut merged = Vec::with_capacity(self.elems.len() + other.elems.len());
        let (mut i, mut j, mut k) = (0, 0, 0);
        while j < other.elems.len() {
            let v = other.elems[j];
            // Advance the exclusion cursor to the first member >= v.
            while k < minus.elems.len() && minus.elems[k] < v {
                k += 1;
            }
            j += 1;
            if minus.elems.get(k) == Some(&v) {
                continue;
            }
            while i < self.elems.len() && self.elems[i] < v {
                merged.push(self.elems[i]);
                i += 1;
            }
            if self.elems.get(i) == Some(&v) {
                i += 1;
            }
            merged.push(v);
        }
        merged.extend_from_slice(&self.elems[i..]);
        self.elems = merged;
    }

    /// Add every member of `other`.
    pub fn union_with(&mut self, other: &VRegSet) {
        self.union_minus(other, &VRegSet::new());
    }
}

impl FromIterator<usize> for VRegSet {
    fn from_iter<I: IntoIterator<Item = usize>>(iter: I) -> Self {
        let mut elems: Vec<u32> = iter.into_iter().map(|v| v as u32).collect();
        elems.sort_unstable();
        elems.dedup();
        Self { elems }
    }
}

impl<'a> IntoIterator for &'a VRegSet {
    type Item = usize;
    type IntoIter = std::iter::Map<std::slice::Iter<'a, u32>, fn(&u32) -> usize>;

    fn into_iter(self) -> Self::IntoIter {
        self.elems.iter().map(|&v| v as usize)
    }
}

pub struct InterferenceGraph {
    pub num_vregs: usize,
    /// Adjacency list: VReg index -> set of interfering VReg indices.
    pub adj: Vec<VRegSet>,
    /// Register class of each VReg.
    pub reg_class: Vec<RegClass>,
}

impl InterferenceGraph {
    /// A graph of `num_vregs` nodes and no edges. A VReg `classes` leaves out is a
    /// GPR.
    pub fn new(num_vregs: usize, classes: &BTreeMap<VReg, RegClass>) -> Self {
        let mut reg_class = vec![RegClass::GPR; num_vregs];
        for (vreg, &class) in classes {
            reg_class[vreg.0 as usize] = class;
        }
        InterferenceGraph {
            num_vregs,
            adj: vec![VRegSet::new(); num_vregs],
            reg_class,
        }
    }

    /// Adds a node with no edges, and returns its index.
    pub fn add_node(&mut self, class: RegClass) -> usize {
        let node = self.num_vregs;
        self.adj.push(VRegSet::new());
        self.reg_class.push(class);
        self.num_vregs += 1;
        node
    }

    /// Add an interference edge between two VRegs (undirected).
    /// No-op if they are the same or already adjacent.
    pub fn add_edge(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        self.adj[a].insert(b);
        self.adj[b].insert(a);
    }

    /// Adds an edge between two VRegs that compete for the same registers, and none
    /// between two of different classes.
    pub fn add_edge_in_class(&mut self, a: usize, b: usize) {
        if self.reg_class[a] == self.reg_class[b] {
            self.add_edge(a, b);
        }
    }

    /// Makes every two members of `set` interfere, within each class.
    pub fn add_clique(&mut self, set: &VRegSet) {
        for (i, &a) in set.elems.iter().enumerate() {
            for &b in &set.elems[i + 1..] {
                self.add_edge_in_class(a as usize, b as usize);
            }
        }
    }
}

/// The operand index whose register this instruction's result is meant to reuse,
/// so that lowering emits no copy for it.
///
/// Two shapes qualify and they are the same shape from different directions.
///
/// **A two-address op**: `add dst, src` reads and writes `dst`, so the result
/// and `operands[0]` want one register and `lower` emits `mov dst,
/// operands[0]` when they do not get it. `Op::two_address_src` names those.
///
/// **A `Proj0`**: a pair-producing x86 op keeps its result in the pair VReg and
/// the projection reads it out, so lowering emits `mov proj, pair` for exactly
/// the same reason. Leaving it out of this rule gave every projection's result
/// an edge to the value it is a copy of -- which made the interference graph
/// state that a value and its own copy cannot share a register, and put the
/// copy beyond coalescing's reach as well, since a pair that interferes is
/// refused. It was the largest group of surviving copies on `bench`.
///
/// A division is the exception, and it is why this cannot be a property of `Op`
/// alone: `X86Idiv`/`X86Div` leave their results in RAX and RDX, so the
/// projection copies out of a fixed register and the pair VReg holds nothing.
/// Claiming reuse there would let the colourer place the projection on the
/// pair's register and lowering would then emit no copy at all, leaving the
/// value in RAX.
pub fn result_shares_operand(inst: &ScheduledInst, div_dsts: &BTreeSet<VReg>) -> Option<usize> {
    if matches!(inst.op, Op::Pure(PureOp::Proj0)) {
        let pair = inst.operands.first()?;
        return (!div_dsts.contains(pair)).then_some(0);
    }
    inst.op.two_address_src()
}

/// Adds the interferences of one block's instructions.
///
/// `graph` already has a node, with its class, for every VReg named here.
pub fn build_interference_into(
    graph: &mut InterferenceGraph,
    liveness: &LivenessInfo,
    insts: &[ScheduledInst],
) {
    // For each program point (live_at[i] = live before inst i):
    // all simultaneously live VRegs of the same register class interfere. Two that are live
    // at the point before as well have their edge from there.
    let nothing = VRegSet::new();
    let mut before = &nothing;
    for live in &liveness.live_at {
        for new in live.iter().filter(|&v| !before.contains(v)) {
            for other in live {
                graph.add_edge_in_class(new, other);
            }
        }
        before = live;
    }

    // The def interferes with everything live at its program point, except the
    // one operand it is supposed to overwrite.
    //
    // x86 arithmetic is two-address: `add dst, src` reads and writes `dst`, so
    // the result and `operands[0]` of every op `result_shares_operand` names are
    // meant to be one register, and `lower` emits `mov dst, operands[0]`
    // when they are not. `live_at[i]` is the set live *before* instruction i,
    // which contains that operand, so the blanket rule gave the def an edge to
    // the very value it wants to reuse -- making the two-address form
    // unsatisfiable by construction and every such op cost a copy. On the
    // `bench` kernels that was 246 of 875 emitted register-to-register moves,
    // against `gcc -O2`'s 345 in total.
    //
    // The exception is exactly one operand and only when it dies here. Two
    // things do not qualify, and both would be miscompiles:
    //
    // - an operand still live after this point. It is not being consumed, so
    //   the register cannot be taken from it.
    // - any *other* operand, dying or not. Lowering writes `dst` with the copy
    //   from `operands[0]` before the instruction reads them, so a second
    //   operand sharing `dst` is read after it has been overwritten.
    //
    // The same value named twice is not another operand. `x + x` and
    // `punpcklbw x, x` read one VReg in both places; when the result takes its
    // register no copy is emitted, and the instruction reads the register
    // before it writes it, so both reads see `x`.
    //
    // An op whose operands can trade places (`Op::swapped_two_address_src`)
    // widens this: the other operand qualifies when the first does not, because
    // lowering then swaps them and emits the op with no copy -- nothing reads
    // `dst` before the instruction writes it.
    //
    // A one-instruction op that reads all its operands first
    // (`Op::reads_operands_before_writing`: `lea`, `movsx`, `movzx`) widens it
    // to every operand that dies here, since no copy into `dst` precedes the
    // read. Two of them dying together still interfere with each other, so
    // the colourer gives the result at most one of their registers.
    let div_dsts = division_results(insts);
    for (i, inst) in insts.iter().enumerate() {
        if inst.op.has_no_result() {
            continue;
        }
        let dst_idx = inst.dst.0 as usize;
        let live_after = liveness.live_after(i);
        let dies_here = |v: &&VReg| !live_after.contains(v.0 as usize);
        let reusable: Vec<usize> = if inst.op.reads_operands_before_writing() {
            inst.operands
                .iter()
                .filter(dies_here)
                .map(|v| v.0 as usize)
                .collect()
        } else {
            let commuted = inst.op.swapped_two_address_src();
            result_shares_operand(inst, &div_dsts)
                .into_iter()
                .chain(commuted)
                .filter_map(|k| inst.operands.get(k))
                .find(dies_here)
                .map(|v| v.0 as usize)
                .into_iter()
                .collect()
        };
        let dst_class = graph.reg_class[dst_idx];
        for live_idx in &liveness.live_at[i] {
            if graph.reg_class[live_idx] == dst_class
                && live_idx != dst_idx
                && !reusable.contains(&live_idx)
            {
                graph.add_edge(dst_idx, live_idx);
            }
        }
    }
}

/// The registers a machine instruction overwrites besides its own result,
/// fixed by its encoding rather than chosen by the allocator.
///
/// - A division takes its dividend in RAX and leaves quotient and remainder in
///   RAX and RDX (`cqo; idiv`).
/// - A variable shift reads its count from CL. Lowering moves the count there
///   when the allocator placed it elsewhere (`mov rcx, count`), and that move
///   overwrites whatever RCX held. Without this the allocator could leave a
///   value in RCX across the shift, the shift's own result included: `c << n`
///   with `n` live past a call came out as `n << n`.
/// - Machine code says which it overwrites.
///
/// Calls are not here: what a call clobbers is its convention's caller-saved set,
/// handled with its own phantoms.
pub fn instruction_clobbers(op: &Op) -> RegSet {
    const DIVISION: RegSet = RegSet::of(&[Reg::RAX, Reg::RDX]);
    const COMPARE_EXCHANGE: RegSet = RegSet::of(&[Reg::RAX]);
    const SHIFT: RegSet = RegSet::of(&[Reg::RCX]);
    if let Some(asm) = op.machine_code() {
        return asm.overwritten;
    }
    match op {
        op if op.uses_rax_rdx() => DIVISION,
        // The expected value goes in RAX and the old one comes back there.
        Op::Pseudo(PseudoOp::SyncResult(_, SyncOp::CompareExchange, _)) => COMPARE_EXCHANGE,
        // So does what a loop around one returns.
        Op::Pseudo(PseudoOp::SyncResult(
            _,
            SyncOp::Fetch(AluOp::And | AluOp::Or | AluOp::Xor),
            _,
        )) => COMPARE_EXCHANGE,
        Op::Mach(MachOp::X86Shl) | Op::Mach(MachOp::X86Shr) | Op::Mach(MachOp::X86Sar) => SHIFT,
        _ => RegSet::EMPTY,
    }
}

/// Whether `op` copies its operands to where it reads them from wherever each is, all
/// before it overwrites anything: a call and machine code do. So an operand that dies there
/// may be in a register it overwrites.
pub fn gathers_operands(op: &Op) -> bool {
    op.is_call() || op.machine_code().is_some()
}

/// The operand a machine instruction reads in a register of its own, and that
/// register: a division's dividend, a variable shift's count, the value a
/// compare-exchange expects. Lowering moves the operand there from wherever it is.
pub fn fixed_operand(op: &Op) -> Option<(usize, Reg)> {
    match op {
        op if op.uses_rax_rdx() => Some((0, Reg::RAX)),
        Op::Mach(MachOp::X86Shl) | Op::Mach(MachOp::X86Shr) | Op::Mach(MachOp::X86Sar) => {
            Some((1, Reg::RCX))
        }
        Op::Pseudo(PseudoOp::SyncResult(_, SyncOp::CompareExchange, _)) => Some((1, Reg::RAX)),
        _ => None,
    }
}

/// Every register `op` may leave with something else in it, apart from its result's.
pub fn clobbered_registers(op: &Op) -> RegSet {
    match op.call_conv() {
        Some(conv) => conv.caller_saved(),
        None => instruction_clobbers(op),
    }
}

/// Whether executing `op` can leave `reg` holding something other than what it
/// held before, apart from the result `op` writes: a call takes every
/// caller-saved register, and some instructions have registers of their own.
pub fn op_clobbers(op: &Op, reg: Reg) -> bool {
    clobbered_registers(op).contains(reg)
}

/// Whether the instruction's own result must stay out of the registers it
/// clobbers. A division's results *are* in its clobbered registers. A shift's
/// result is written from the value operand before the count is moved into
/// RCX, so a result in RCX would be overwritten by the count.
pub fn result_avoids_clobbers(op: &Op) -> bool {
    matches!(
        op,
        Op::Mach(MachOp::X86Shl) | Op::Mach(MachOp::X86Shr) | Op::Mach(MachOp::X86Sar)
    )
}

/// The operands a clobbering instruction consumes in the clobbered register,
/// which its clobber phantoms must therefore *not* interfere with.
///
/// A phantom says "this register is overwritten here, so nothing living across
/// this point may hold it". An operand the instruction reads in that register
/// is not in the way of the clobber: it is supposed to be there. Excluding it
/// removes an edge that is not real, and a spurious edge against a pre-colored
/// operand is unresolvable -- the colorer honours both pre-colorings and the
/// conflict passes silently into the assignment.
///
/// Which operands qualify depends on the instruction:
///
/// - a call consumes every argument in its ABI register, and machine code every
///   operand in the one it names, so all dying operands qualify;
/// - a division consumes only the dividend (operand 0) in RAX, and only when it
///   dies there. The divisor is *not* excluded even though it usually dies
///   there too: `cqo` writes RDX and `idiv` writes both RAX and RDX before
///   reading the divisor is finished, so a divisor in either register is
///   destroyed mid-instruction.
/// - a variable shift consumes its count (operand 1) in RCX, live after it or
///   not: the shift only reads CL, and the move that fills RCX writes the count
///   itself, so a count that stays live keeps its value there.
/// - a compare-exchange consumes the expected value (operand 1) in RAX, and only
///   when it dies there, since the old value comes back in RAX.
///
/// `live_after` is the live set at the following program point.
pub fn clobber_exempt_operands(inst: &ScheduledInst, live_after: &VRegSet) -> BTreeSet<usize> {
    let dying = |operands: &[VReg]| -> BTreeSet<usize> {
        operands
            .iter()
            .filter(|v| !live_after.contains(v.0 as usize))
            .map(|v| v.0 as usize)
            .collect()
    };
    match inst.op {
        ref op if gathers_operands(op) => dying(&inst.operands),
        ref op if op.uses_rax_rdx() => {
            // `x / x` names one VReg as both, and as the divisor it may not be
            // in RAX.
            match inst.operands[..] {
                [dividend, divisor] if dividend != divisor => dying(&[dividend]),
                _ => BTreeSet::new(),
            }
        }
        Op::Pseudo(PseudoOp::SyncResult(_, SyncOp::CompareExchange, _)) => {
            // The address and the new value may not be in RAX.
            let expected = inst.operands[1];
            let read_elsewhere = inst.operands.iter().filter(|&&v| v == expected).count() > 1;
            if read_elsewhere {
                BTreeSet::new()
            } else {
                dying(&[expected])
            }
        }
        Op::Mach(MachOp::X86Shl) | Op::Mach(MachOp::X86Shr) | Op::Mach(MachOp::X86Sar) => inst
            .operands
            .get(1)
            .map(|v| v.0 as usize)
            .into_iter()
            .collect(),
        _ => BTreeSet::new(),
    }
}

/// Pick pre-colorings to drop so that no two that remain interfere while
/// sharing a color. Returns the dropped VReg indices; the caller does its own
/// bookkeeping for them.
///
/// Two *phantom* pre-colorings never collide -- a phantom takes edges only to
/// the values live across its point, never to another phantom -- and a phantom
/// against a real value is handled before this, by dropping the real one. What
/// is left is two real pre-colorings claiming one register over a range where
/// both are live, and the later definition destroys the earlier.
///
/// The reachable case is a call result. `add_call_precolors_for_block` pins the
/// first result of a call to RAX under a `call_count == 1` guard, which holds
/// for the block it examines but not once `allocate_global` aggregates every
/// block's pre-colors into one function-wide list: two results from two
/// single-call blocks then both claim RAX.
///
/// Dropping either side is safe, because every pre-coloring reaching here is a
/// preference the lowering can restore with a move -- `mov dst, rax` after a
/// call, `mov rcx, count` before a variable shift, the entry move for a
/// parameter. The parameter is kept where the choice arises, since its move is
/// the one that costs a prologue instruction.
pub fn resolve_precoloring_conflicts(
    pre_coloring: &BTreeMap<usize, u32>,
    graph: &InterferenceGraph,
    param_vreg_indices: &BTreeSet<usize>,
) -> Vec<usize> {
    let entries: Vec<(usize, u32)> = pre_coloring.iter().map(|(&v, &c)| (v, c)).collect();
    let mut dropped: BTreeSet<usize> = BTreeSet::new();

    for (i, &(va, ca)) in entries.iter().enumerate() {
        if dropped.contains(&va) || va >= graph.num_vregs {
            continue;
        }
        for &(vb, cb) in &entries[i + 1..] {
            if ca != cb
                || dropped.contains(&vb)
                || vb >= graph.num_vregs
                || !graph.adj[va].contains(vb)
            {
                continue;
            }
            let a_is_param = param_vreg_indices.contains(&va);
            let b_is_param = param_vreg_indices.contains(&vb);
            let victim = match (a_is_param, b_is_param) {
                (true, false) => vb,
                (false, true) => va,
                _ => va.max(vb),
            };
            dropped.insert(victim);
            if victim == va {
                break;
            }
        }
    }

    dropped.into_iter().collect()
}

/// The VRegs a division defines.
///
/// A division leaves its quotient in RAX and its remainder in RDX whatever the
/// allocator says, so a projection of one is a copy out of a fixed register and
/// shares nothing with its operand, whose VReg names no register at all.
pub(crate) fn division_results(insts: &[ScheduledInst]) -> BTreeSet<VReg> {
    insts
        .iter()
        .filter(|i| i.op.uses_rax_rdx())
        .map(|i| i.dst)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::call_conv::CallConv;
    use crate::test_utils::{add_inst, iconst_inst, inst};

    fn set(elems: &[usize]) -> VRegSet {
        elems.iter().copied().collect()
    }

    #[test]
    fn a_projection_shares_the_register_of_the_pair_it_reads() {
        let proj = inst(Op::Pure(PureOp::Proj0), 8, &[7]);
        assert_eq!(result_shares_operand(&proj, &BTreeSet::new()), Some(0));
    }

    #[test]
    fn a_projection_of_a_division_shares_nothing() {
        // The quotient is in RAX whatever the pair VReg was given, so lowering
        // copies out of RAX and the pair's register never held the value.
        let proj = inst(Op::Pure(PureOp::Proj0), 8, &[7]);
        let divs: BTreeSet<VReg> = [VReg(7)].into_iter().collect();
        assert_eq!(result_shares_operand(&proj, &divs), None);
    }

    #[test]
    fn a_two_address_op_still_shares_its_first_operand() {
        let add = inst(Op::Mach(MachOp::X86Add), 3, &[1, 2]);
        assert_eq!(result_shares_operand(&add, &BTreeSet::new()), Some(0));
    }

    #[test]
    fn an_op_that_is_not_two_address_shares_nothing() {
        let lea = inst(Op::Mach(MachOp::X86Lea2), 3, &[1, 2]);
        assert_eq!(result_shares_operand(&lea, &BTreeSet::new()), None);
    }

    #[test]
    fn union_minus_adds_what_the_exclusion_does_not_cover() {
        let mut a = set(&[1, 5, 9]);
        a.union_minus(&set(&[0, 5, 6, 7]), &set(&[6]));
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![0, 1, 5, 7, 9]);
    }

    #[test]
    fn union_minus_keeps_a_member_the_exclusion_names_but_the_addend_does_not() {
        // The exclusion applies to `other`, not to what `self` already holds:
        // in the dataflow, `def(B)` removes a value from what flows in from
        // below, and says nothing about `use(B)`.
        let mut a = set(&[3]);
        a.union_minus(&set(&[3, 4]), &set(&[3, 4]));
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![3]);
    }

    #[test]
    fn union_with_is_a_union() {
        let mut a = set(&[2, 4]);
        a.union_with(&set(&[1, 4, 8]));
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![1, 2, 4, 8]);
        let mut empty = VRegSet::new();
        empty.union_with(&set(&[7]));
        assert_eq!(empty.iter().collect::<Vec<_>>(), vec![7]);
    }
    use crate::ir::op::{Op, PureOp};

    use crate::regalloc::liveness::compute_liveness;
    use crate::schedule::scheduler::ScheduledInst;

    fn graph_with(
        insts: &[ScheduledInst],
        liveness: &LivenessInfo,
        classes: &BTreeMap<VReg, RegClass>,
    ) -> InterferenceGraph {
        let vregs = insts.iter().flat_map(|i| i.operands.iter().chain([&i.dst]));
        let highest = vregs.map(|v| v.0).max().expect("some instruction");
        let mut graph = InterferenceGraph::new(highest as usize + 1, classes);
        build_interference_into(&mut graph, liveness, insts);
        graph
    }

    fn graph_of(insts: &[ScheduledInst], liveness: &LivenessInfo) -> InterferenceGraph {
        graph_with(insts, liveness, &BTreeMap::new())
    }

    /// `v2 = op(v0, v1)` where `v0` lives on (read again by `v3`) and `v1`
    /// dies at it: whether `v2` interferes with `v1`.
    fn result_interferes_with_dying_second_operand(op: MachOp) -> bool {
        let insts = vec![
            iconst_inst(0, 0),
            iconst_inst(1, 1),
            inst(Op::Mach(op), 2, &[0, 1]),
            add_inst(3, 0, 2),
        ];
        let liveness = compute_liveness(&insts, &VRegSet::new());
        let graph = graph_of(&insts, &liveness);
        assert!(graph.adj[2].contains(0), "v0 is live past the op");
        graph.adj[2].contains(1)
    }

    #[test]
    fn a_commutative_result_may_reuse_its_dying_second_operand() {
        assert!(!result_interferes_with_dying_second_operand(MachOp::X86Add));
    }

    #[test]
    fn a_non_commutative_result_may_not_reuse_its_second_operand() {
        assert!(result_interferes_with_dying_second_operand(MachOp::X86Sub));
    }

    // Overlapping ranges interfere.
    #[test]
    fn overlapping_ranges_interfere() {
        // v0 = iconst  (inst 0)
        // v1 = iconst  (inst 1)
        // v2 = add(v0, v1)  (inst 2) -- v0 and v1 live simultaneously
        let insts = vec![iconst_inst(0, 0), iconst_inst(1, 1), add_inst(2, 0, 1)];
        let live_out = VRegSet::new();
        let liveness = compute_liveness(&insts, &live_out);
        let graph = graph_of(&insts, &liveness);

        // v0 and v1 are both live before inst 2, so they should interfere.
        assert!(
            graph.adj[0].contains(1),
            "v0 and v1 should interfere (both live before add)"
        );
    }

    /// A call takes the caller-saved registers and no others, which
    /// `instruction_clobbers` does not say.
    #[test]
    fn a_call_clobbers_what_the_abi_lets_it() {
        let call = Op::Pseudo(crate::ir::op::PseudoOp::VoidCallBarrier(CallConv::SysV));
        assert!(op_clobbers(&call, Reg::RCX));
        assert!(!op_clobbers(&call, Reg::RBX));
        assert!(!op_clobbers(&Op::Pure(PureOp::Proj0), Reg::RCX));
    }

    // Non-overlapping ranges don't interfere.
    #[test]
    fn non_overlapping_no_interference() {
        // v0 = iconst  (inst 0) -- only used at inst 1
        // v1 = proj0(v0)  (inst 1) -- v0 dies here
        // v2 = iconst  (inst 2) -- v1 not used after inst 3
        // v3 = proj0(v2)  (inst 3)
        let insts = vec![
            iconst_inst(0, 0),
            inst(Op::Pure(PureOp::Proj0), 1, &[0]),
            iconst_inst(2, 2),
            inst(Op::Pure(PureOp::Proj0), 3, &[2]),
        ];
        let live_out = VRegSet::new();
        let liveness = compute_liveness(&insts, &live_out);
        let graph = graph_of(&insts, &liveness);

        // v0 is used at inst 1 and then dead; v2 is defined at inst 2.
        // v0 and v2 should not be simultaneously live.
        assert!(
            !graph.adj[0].contains(2),
            "v0 and v2 should NOT interfere (non-overlapping live ranges)"
        );
    }

    // Cross-class: GPR and XMM don't interfere even with overlapping ranges.
    #[test]
    fn cross_class_no_interference() {
        let insts = vec![
            iconst_inst(0, 0), // v0 = GPR
            iconst_inst(1, 1), // v1 = XMM
            add_inst(2, 0, 1),
        ];
        let live_out = VRegSet::new();
        let liveness = compute_liveness(&insts, &live_out);
        let mut classes = BTreeMap::new();
        classes.insert(VReg(0), RegClass::GPR);
        classes.insert(VReg(1), RegClass::XMM);
        classes.insert(VReg(2), RegClass::GPR);
        let graph = graph_with(&insts, &liveness, &classes);

        // v0 (GPR) and v1 (XMM) are simultaneously live but different classes.
        assert!(
            !graph.adj[0].contains(1),
            "GPR v0 and XMM v1 should NOT interfere"
        );
    }
}
