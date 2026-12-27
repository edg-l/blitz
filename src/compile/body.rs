//! The function's instruction stream: the passes that work on machine code, and
//! its encoding.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::slice;

use crate::disasm::objdump_disasm;
use crate::emit::align::LoopSpan;
use crate::emit::copies::forward_copies;
use crate::emit::dead_inst::{Exit, dead_value_moves, extends_in_place, extensions_of_clear_bits};
use crate::emit::lines::{Place, SourceMap, places, push_row, start_row};
use crate::emit::loop_header_pads;
use crate::emit::mem_fold::fold_memory_updates;
use crate::emit::object::{FunctionInfo, GlobalAddress, GlobalInfo, ObjectFile};
use crate::emit::relax::relax_branches;
use crate::emit::slot_registers::{Edits, Limits, SpillArea, read_slots_from_registers};
use crate::emit::unwind::UnwindRecorder;
use crate::emit::waste::find_waste;
use crate::ir::call_conv::CallConv;
use crate::ir::function::{Function, Linkage, Placement};
use crate::ir::op::{MachOp, Op, XorTable};
use crate::ir::source::{Line, LocalVariable};
use crate::ir::types::Type;
use crate::regalloc::SlotAllocator;
use crate::schedule::scheduler::ScheduledInst;
use crate::x86::abi::{FrameLayout, frame_teardown, prologue, return_regs};
use crate::x86::encode::{Encoder, inst_size};
use crate::x86::inst::{LabelId, MachInst, vconst_symbol};
use crate::x86::reg::{Reg, RegSet};
use crate::{trace, verify};

use super::blocks::LoweredBlocks;
use super::cfg::{
    DomOrder, block_loop_depths, compute_idom, compute_rpo, natural_loops, predecessor_indices,
    rare_blocks,
};
use super::jumps::{duplicate_return_tails, remove_fallthrough_jumps, thread_branches};
use super::lower::slot_addr_in;
use super::rotate::rotate_loops;
use super::state::LowerCtx;
use super::{BlockItem, CompileOptions};

/// A function's machine code, block by block in layout order.
pub(super) struct Body<'a> {
    func: &'a Function,
    frame: &'a FrameLayout,
    slots: &'a SlotAllocator,
    opts: &'a CompileOptions,
    /// The operations each block came from.
    schedules: &'a [Vec<ScheduledInst>],
    /// Block indices in the order they are emitted.
    layout_order: &'a [usize],
    /// What each block emits, parallel to `layout_order`. A block's own label
    /// binds before its first item.
    items: Vec<Vec<BlockItem>>,
    /// The body block each rotated loop's header now falls into, by label.
    rotated_headers: BTreeMap<LabelId, LabelId>,
    /// Whether a vector register holds 32 bytes anywhere.
    has_ymm: bool,
}

/// The body as one instruction list.
struct Flat {
    insts: Vec<MachInst>,
    /// The index of the instruction each label binds in front of.
    labels: BTreeMap<LabelId, usize>,
    /// The block position and item index each instruction came from.
    origin: Vec<(usize, usize)>,
}

impl<'a> Body<'a> {
    /// Settles which jumps the blocks end in.
    pub(super) fn new(
        ctx: &LowerCtx<'a>,
        layout_order: &'a [usize],
        lowered: LoweredBlocks,
    ) -> Self {
        let mut body = Body {
            func: ctx.st.func,
            frame: ctx.frame,
            slots: &ctx.st.slots,
            opts: ctx.st.opts,
            schedules: &ctx.st.schedules,
            layout_order,
            items: lowered.items,
            rotated_headers: BTreeMap::new(),
            has_ymm: ctx.st.vreg_types.values().any(|ty| *ty == Type::V256),
        };
        let func = body.func;
        thread_branches(&mut body.items, func, layout_order);
        // Threading can leave a jump to the block that follows.
        remove_fallthrough_jumps(&mut body.items, func, layout_order);
        if body.opts.enable_loop_rotation {
            // Needs a header that is a bare test ending in one conditional,
            // which the removal above leaves. The jump to the exit it appends is
            // a fallthrough whenever the exit is laid out next.
            body.rotated_headers = rotate_loops(&mut body.items, func, layout_order);
            if !body.rotated_headers.is_empty() {
                trace::fired("rotate");
                remove_fallthrough_jumps(&mut body.items, func, layout_order);
            }
        }
        if body.opts.enable_tail_dup {
            // After rotation, which reads the jumps the blocks end in.
            let epilogue_size = body.inst_size(&MachInst::Ret);
            duplicate_return_tails(
                &mut body.items,
                func,
                layout_order,
                epilogue_size,
                body.has_ymm,
            );
        }
        // Behind the last block, which ends in a `ret` or a `jmp`. Last, because
        // the passes above read a block's shape and must not see these.
        if let Some(last) = body.items.last_mut() {
            last.extend(lowered.out_of_line);
        }
        body
    }

    fn block_label(&self, layout_pos: usize) -> LabelId {
        self.func.blocks[self.layout_order[layout_pos]].id
    }

    fn exit(&self) -> Exit {
        Exit {
            frame_pointer: self.frame.uses_frame_pointer,
            returned: return_regs(&self.func.return_types).into_iter().collect(),
        }
    }

    fn flatten(&self) -> Flat {
        let mut flat = Flat {
            insts: Vec::new(),
            labels: BTreeMap::new(),
            origin: Vec::new(),
        };
        for (layout_pos, items) in self.items.iter().enumerate() {
            flat.labels
                .insert(self.block_label(layout_pos), flat.insts.len());
            for (item_idx, item) in items.iter().enumerate() {
                match item {
                    BlockItem::Inst(inst, _) => {
                        flat.origin.push((layout_pos, item_idx));
                        flat.insts.push(inst.clone());
                    }
                    BlockItem::BindLabel(label) => {
                        flat.labels.insert(*label, flat.insts.len());
                    }
                }
            }
        }
        flat
    }

    /// Reads spilled values from registers that are free where the values are needed.
    pub(super) fn read_slots_from_registers(&mut self) {
        // A register gets back what it held at the first return, and the slot does not.
        if self.func.calls_returning_twice || self.slots.count() == 0 {
            return;
        }
        let mut flat = self.flatten();
        let depths = block_loop_depths(self.func);
        let rare = rare_blocks(self.func);
        let weight = |&block: &usize| {
            // A rotated loop's header runs once, as the guard in front of it.
            let guards = self
                .rotated_headers
                .contains_key(&self.func.blocks[block].id);
            let common = u32::from(!rare[block]);
            8i64.pow((depths[block] - u32::from(guards) + common).min(8))
        };
        let block_weights: Vec<i64> = self.layout_order.iter().map(weight).collect();
        let weights: Vec<i64> = flat
            .origin
            .iter()
            .map(|&(layout_pos, _)| block_weights[layout_pos])
            .collect();
        let frame = self.frame;
        let mut usable = RegSet::ALL.difference(frame.gives_back);
        usable.extend(frame.callee_saved.iter().copied());
        usable.extend(frame.saved_xmm.iter().map(|&(reg, _)| reg));
        usable.remove(Reg::RSP);
        if frame.uses_frame_pointer {
            usable.remove(Reg::RBP);
        }
        let limits = Limits {
            area: SpillArea {
                base: frame.spill_base,
                offset: frame.spill_offset,
                cells: self.slots.count(),
            },
            usable,
            exit: self.exit(),
            weights: &weights,
        };
        let edits = read_slots_from_registers(&mut flat.insts, &flat.labels, &limits);
        if edits.removed.is_empty() && edits.before.is_empty() && edits.after.is_empty() {
            return;
        }
        trace::fired("slot-in-register");
        self.apply(flat, edits);
    }

    /// Puts back the instructions of `flat` with what a pass changed about them.
    fn apply(&mut self, flat: Flat, mut edits: Edits) {
        let mut insts = flat.insts.into_iter().enumerate();
        for items in &mut self.items {
            let old = std::mem::take(items);
            for item in old {
                let BlockItem::Inst(_, line) = item else {
                    items.push(item);
                    continue;
                };
                let (at, inst) = insts.next().expect("the items are what was flattened");
                let lined = |inst| BlockItem::Inst(inst, line);
                items.extend(edits.before.remove(&at).into_iter().flatten().map(lined));
                if !edits.removed.contains(&at) {
                    items.push(lined(inst));
                }
                items.extend(edits.after.remove(&at).into_iter().flatten().map(lined));
            }
        }
    }

    /// Drops instructions whose result nothing reads, and folds a load, one
    /// operation and a store back into one instruction.
    ///
    /// Address folding is what leaves the dead ones. Each load decides on its own
    /// to put `[base + idx*4]` in its addressing mode, and once all of them have,
    /// nothing reads the `lea`. Memory updates fold second, since a dead `lea`
    /// would count as a use of a loaded register.
    pub(super) fn drop_dead_insts(&mut self) {
        let mut flat = self.flatten();
        let exit = self.exit();
        let mut dead: BTreeSet<usize> = BTreeSet::new();
        if self.opts.enable_dead_insts {
            dead = dead_value_moves(&flat.insts, &flat.labels, exit);
            if !dead.is_empty() {
                trace::fired("dead-inst");
            }
            let extensions = extensions_of_clear_bits(&flat.insts, &flat.labels);
            let before = dead.len();
            dead.extend(
                extensions
                    .iter()
                    .filter(|&&i| extends_in_place(&flat.insts[i])),
            );
            if dead.len() > before {
                trace::fired("repeated-extension");
            }
            let before = dead.len();
            forward_copies(&mut flat.insts, &flat.labels, exit, &extensions, &mut dead);
            if dead.len() > before {
                trace::fired("forward-copy");
            }
        }
        if self.opts.enable_mem_fold {
            let before = dead.len();
            fold_memory_updates(&mut flat.insts, &flat.labels, exit, &mut dead);
            if dead.len() > before {
                trace::fired("mem-fold");
            }
        }
        if dead.is_empty() {
            return;
        }
        // Labels are items of their own, so removing instructions moves none.
        let mut dead_items: BTreeSet<(usize, usize)> = BTreeSet::new();
        for (idx, inst) in flat.insts.into_iter().enumerate() {
            let (layout_pos, item_idx) = flat.origin[idx];
            if dead.contains(&idx) {
                dead_items.insert((layout_pos, item_idx));
            } else {
                let BlockItem::Inst(place, _) = &mut self.items[layout_pos][item_idx] else {
                    unreachable!("an instruction came from an item that is one");
                };
                *place = inst;
            }
        }
        for (layout_pos, items) in self.items.iter_mut().enumerate() {
            let mut item_idx = 0;
            items.retain(|_| {
                item_idx += 1;
                !dead_items.contains(&(layout_pos, item_idx - 1))
            });
        }
    }

    /// Pads loop headers onto a `LOOP_ALIGN` boundary, and where no 64-byte line
    /// of the loop holds more branches than the op cache serves.
    ///
    /// Where a hot loop falls relative to a fetch boundary is otherwise whatever
    /// the instructions before it add up to, and that is worth up to 20%.
    ///
    /// Before branch relaxation, which only ever widens a jump, so that it counts
    /// these bytes. Widening can move a header off its boundary, which
    /// `loop_header_pads` iterates against.
    pub(super) fn align_loops(&mut self) {
        let flat = self.flatten();
        let pads = loop_header_pads(
            &flat.insts,
            &flat.labels,
            &self.loop_spans(&flat),
            encoded_size(&prologue(self.frame), self.has_ymm),
            &|inst| self.inst_size(inst),
        );
        self.insert_pads(&pads);
    }

    /// Each natural loop as the stream holds it: the label its back edges jump to, the
    /// instruction ranges of its blocks, and which of them run every iteration.
    ///
    /// A rotated loop is entered at its body. Its header runs once as a guard, so
    /// it is neither the label to pad nor part of the iteration.
    fn loop_spans(&self, flat: &Flat) -> Vec<LoopSpan> {
        let start_of = |layout_pos: usize| flat.labels[&self.block_label(layout_pos)];
        let mut spans: Vec<Range<usize>> = vec![0..0; self.func.blocks.len()];
        for (layout_pos, &block_idx) in self.layout_order.iter().enumerate() {
            let end = if layout_pos + 1 < self.layout_order.len() {
                start_of(layout_pos + 1)
            } else {
                flat.insts.len()
            };
            spans[block_idx] = start_of(layout_pos)..end;
        }
        let preds = predecessor_indices(self.func);
        let dom = DomOrder::new(&compute_idom(self.func, &compute_rpo(self.func)));
        natural_loops(self.func)
            .into_iter()
            .map(|(header_idx, mut body)| {
                let latches: Vec<usize> = preds[header_idx]
                    .iter()
                    .copied()
                    .filter(|p| body.contains(p))
                    .collect();
                let header: LabelId = self.func.blocks[header_idx].id;
                let rotated = self.rotated_headers.get(&header).copied();
                if rotated.is_some() {
                    body.remove(&header_idx);
                }
                let every_round = body
                    .iter()
                    .filter(|&&idx| latches.iter().all(|&latch| dom.dominates(idx, latch)));
                LoopSpan {
                    header: rotated.unwrap_or(header),
                    every_round: every_round.map(|&idx| spans[idx].clone()).collect(),
                    body: body.iter().map(|&idx| spans[idx].clone()).collect(),
                }
            })
            .collect()
    }

    /// Puts each pad immediately before the point its label binds, since padding
    /// after it would run on every iteration.
    ///
    /// A block's label binds before its first item, so its pad ends the block in
    /// front. The first block has none in front and needs no pad: the function
    /// starts aligned, and no loop here is headed by the entry block.
    fn insert_pads(&mut self, pads: &BTreeMap<LabelId, u8>) {
        let mut sites: Vec<(usize, usize, u8)> = Vec::new();
        for (layout_pos, items) in self.items.iter().enumerate() {
            if layout_pos > 0
                && let Some(&pad) = pads.get(&self.block_label(layout_pos))
            {
                sites.push((layout_pos - 1, self.items[layout_pos - 1].len(), pad));
            }
            for (item_idx, item) in items.iter().enumerate() {
                if let BlockItem::BindLabel(label) = item
                    && let Some(&pad) = pads.get(label)
                {
                    sites.push((layout_pos, item_idx, pad));
                }
            }
        }
        // Descending, so an insertion never shifts one still to be made.
        sites.sort_by_key(|&(layout_pos, at, _)| Reverse((layout_pos, at)));
        for (layout_pos, at, size) in sites {
            self.items[layout_pos].insert(at, BlockItem::Inst(MachInst::Nop { size }, Line::NONE));
        }
    }

    /// The bytes `inst` takes with a long jump form.
    ///
    /// Measured by the function that encodes it, so no instruction can come out
    /// longer than relaxation was told and leave a short jump out of range.
    fn inst_size(&self, inst: &MachInst) -> usize {
        let encoded = slice::from_ref(as_encoded(inst, self.frame));
        encoded_size(&self.put_before(inst), self.has_ymm) + encoded_size(encoded, self.has_ymm)
    }

    /// What goes in front of `inst` on its way out: the teardown of the frame, and what
    /// clears the upper halves for code that may be encoded the older way.
    fn put_before(&self, inst: &MachInst) -> Vec<MachInst> {
        let leaves = matches!(
            inst,
            MachInst::Ret
                | MachInst::CallDirect { .. }
                | MachInst::CallIndirect { .. }
                | MachInst::TailCallDirect { .. }
                | MachInst::TailCallIndirect { .. }
        );
        let clear = (self.has_ymm && leaves).then_some(MachInst::ZeroUpper);
        let teardown = teardown_before(inst, self.frame);
        clear.into_iter().chain(teardown).collect()
    }

    /// Encodes the function into an object of its own.
    pub(super) fn encode(self) -> ObjectFile {
        let flat = self.flatten();
        let (insts, is_short) =
            relax_branches(&flat.insts, &flat.labels, &|inst| self.inst_size(inst));
        let name = &self.func.name;
        verify::verify_machinsts_stage(
            "encode",
            name,
            &insts,
            &flat.labels,
            self.frame,
            self.slots.count(),
        );

        let mut encoder = Encoder::new();
        encoder.has_ymm = self.has_ymm;
        let mut unwind = UnwindRecorder::new(self.func.conv);
        for inst in prologue(self.frame) {
            encoder.encode_inst(&inst);
            unwind.prologue(&inst, encoder.buf.len());
        }
        // The prologue is for the line the function starts on.
        let mut rows = Vec::new();
        let opening = Place {
            line: self.func.source.header.line,
            is_statement: true,
        };
        push_row(&mut rows, 0, opening);
        let places = self.places();
        let targets = jump_targets(&insts);
        let mut idx = 0;
        for (layout_pos, items) in self.items.iter().enumerate() {
            encoder.bind_label(self.block_label(layout_pos));
            if targets.contains(&self.block_label(layout_pos)) {
                let place = first_place(&insts[idx..], &places[idx..]);
                start_row(&mut rows, encoder.buf.len(), place);
            }
            for item in items {
                match item {
                    BlockItem::Inst(inst, _) => {
                        push_row(&mut rows, encoder.buf.len(), places[idx]);
                        debug_assert_eq!(*inst, insts[idx]);
                        for torn_down in self.put_before(inst) {
                            encoder.encode_inst(&torn_down);
                            unwind.body(&torn_down, encoder.buf.len());
                        }
                        let encoded = as_encoded(inst, self.frame);
                        encoder.encode_inst_with_form(encoded, is_short[idx]);
                        unwind.body(inst, encoder.buf.len());
                        idx += 1;
                    }
                    BlockItem::BindLabel(label) => {
                        encoder.bind_label(*label);
                        if targets.contains(label) {
                            let place = first_place(&insts[idx..], &places[idx..]);
                            start_row(&mut rows, encoder.buf.len(), place);
                        }
                    }
                }
            }
        }
        encoder.resolve_fixups();

        self.report(&insts, &flat.labels, &encoder.buf);
        let jump_tables = jump_tables(name, &insts, &encoder);
        ObjectFile {
            relocations: encoder.relocations,
            functions: vec![FunctionInfo {
                name: name.clone(),
                offset: 0,
                size: encoder.buf.len(),
                linkage: self.func.linkage,
                placement: self.func.placement.clone(),
                unwind: Some(unwind.finish(encoder.buf.len())),
                source: SourceMap {
                    source: self.func.source.clone(),
                    rows,
                    variable_offsets: self.variable_offsets(),
                },
            }],
            code: encoder.buf,
            globals: vec![],
            weak_references: BTreeSet::new(),
            rodata: vector_constants(&insts)
                .into_iter()
                .chain(self.xor_tables())
                .chain(jump_tables)
                .collect(),
            module_source: None,
        }
    }

    /// The `.rodata` entry for every table the function reads, once each, under the name
    /// `XorTable::symbol` gives it.
    fn xor_tables(&self) -> Vec<GlobalInfo> {
        let ops = self.schedules.iter().flatten().map(|inst| &inst.op);
        let tables: BTreeSet<&XorTable> = ops
            .filter_map(|op| match op {
                Op::Mach(MachOp::X86Lookup(table)) => Some(table),
                _ => None,
            })
            .collect();
        let entries = tables.into_iter().map(|table| {
            let bytes = table.bytes();
            GlobalInfo {
                name: table.symbol(),
                size: bytes.len(),
                // Whole in one cache line.
                placement: Placement::aligned(bytes.len().min(64)),
                init: Some(bytes),
                ..Default::default()
            }
        });
        entries.collect()
    }

    /// What debuggers make of each instruction of the body.
    fn places(&self) -> Vec<Place> {
        let lined = |item| match item {
            &BlockItem::Inst(ref inst, line) => Some((inst, line)),
            BlockItem::BindLabel(_) => None,
        };
        let blocks = self.items.iter();
        places(
            &blocks
                .map(|items| items.iter().filter_map(lined).collect())
                .collect::<Vec<_>>(),
        )
    }

    /// How far each variable the source names is from the canonical frame address.
    fn variable_offsets(&self) -> Vec<i32> {
        let offset = |variable: &LocalVariable| {
            let slot = variable.slot.0;
            let addr = slot_addr_in(self.frame, slot);
            addr.disp - self.frame.cfa_offset()
        };
        self.func.source.variables.iter().map(offset).collect()
    }

    /// Prints what `BLITZ_DEBUG` asks for about the finished function.
    fn report(&self, insts: &[MachInst], labels: &BTreeMap<LabelId, usize>, code: &[u8]) {
        let name = &self.func.name;
        let frame = self.frame;
        if trace::enabled_for("slots", name) {
            tracing::debug!(
                target: "blitz::slots",
                "[{name}] spill slot traffic:\n{}",
                trace::format_slot_traffic(insts, frame.spill_base, frame.spill_offset, self.slots),
            );
        }
        // `tests/run_codesize.sh` parses this line. `insts` counts the body: the
        // prologue and epilogue come from the frame layout and are only in
        // `bytes`.
        if trace::enabled_for("stats", name) {
            let (spills, reloads) =
                trace::count_slot_traffic(insts, frame.spill_base, frame.spill_offset, self.slots);
            let copies = trace::classify_copies(insts, labels);
            tracing::debug!(
                target: "blitz::stats",
                "name={name} insts={} bytes={} spills={spills} reloads={reloads} \
                 copies={} two_addr={} cp_edge={} cp_arg={} \
                 cp_entry={} cp_other={} waste={} frame={} slots={}",
                insts.len(),
                code.len(),
                copies.total,
                copies.two_address,
                copies.edge,
                copies.call_arg,
                copies.entry,
                copies.other,
                find_waste(insts, labels, self.exit()).len(),
                frame.frame_size,
                self.slots.count(),
            );
        }
        if trace::enabled_for("waste", name) {
            for found in find_waste(insts, labels, self.exit()) {
                let because = found.because_of.map_or(String::new(), |i| {
                    format!("  after {i}: {}", trace::disasm_one(&insts[i]))
                });
                eprintln!(
                    "[waste] fn={name} {:<9} {}: {}{because}",
                    found.kind.name(),
                    found.at,
                    trace::disasm_one(&insts[found.at]),
                );
            }
        }
        trace::report_fired(name);
        if trace::enabled_for("asm", name) {
            let size = code.len();
            match objdump_disasm(code) {
                Some(disasm) => tracing::debug!(
                    target: "blitz::asm",
                    "[{name}] disassembly ({size} bytes):\n{disasm}",
                ),
                None => tracing::debug!(
                    target: "blitz::asm",
                    "[{name}] disassembly unavailable (objdump not found), {size} bytes",
                ),
            }
        }
    }
}

/// The bytes `insts` take, with every jump in its long form.
fn encoded_size(insts: &[MachInst], has_ymm: bool) -> usize {
    insts.iter().map(|inst| inst_size(inst, has_ymm)).sum()
}

/// What the function's frame needs in front of `inst`: both ways of leaving the
/// function restore RSP and the saved registers first.
///
/// A tail call to another function does so because the callee's prologue builds
/// its own frame, and RSP has to be back on the return address the original
/// `call` pushed for the callee to return past this function.
fn teardown_before(inst: &MachInst, frame: &FrameLayout) -> Vec<MachInst> {
    match inst {
        MachInst::Ret | MachInst::TailCallDirect { .. } | MachInst::TailCallIndirect { .. } => {
            frame_teardown(frame)
        }
        _ => Vec::new(),
    }
}

/// The instruction that `inst` is in a function of this frame. The body has one return,
/// and the convention says which instruction that is.
fn as_encoded<'a>(inst: &'a MachInst, frame: &FrameLayout) -> &'a MachInst {
    match (inst, frame.conv) {
        (MachInst::Ret, CallConv::Interrupt { .. }) => &MachInst::Iretq,
        _ => inst,
    }
}

/// The `.rodata` entry for every vector constant the instructions load, once
/// each, under the name `vconst_symbol` gives the load's relocation.
fn vector_constants(insts: &[MachInst]) -> Vec<GlobalInfo> {
    let bits: BTreeSet<u128> = insts
        .iter()
        .filter_map(|inst| match inst {
            MachInst::MovdquConst { bits, .. } | MachInst::YmmTwiceConst { bits, .. } => {
                Some(*bits)
            }
            _ => None,
        })
        .collect();
    bits.into_iter()
        .map(|bits| GlobalInfo {
            name: vconst_symbol(bits),
            size: 16,
            placement: Placement::aligned(16),
            init: Some(bits.to_le_bytes().to_vec()),
            ..Default::default()
        })
        .collect()
}

/// The `.rodata` entry for every table the function jumps through.
fn jump_tables(function: &str, insts: &[MachInst], encoder: &Encoder) -> Vec<GlobalInfo> {
    const ENTRY: usize = 8;
    let tables = insts.iter().filter_map(|inst| match inst {
        MachInst::TableJmp { table, targets, .. } => Some((table, targets)),
        _ => None,
    });
    let globals = tables.map(|(&table, targets)| GlobalInfo {
        name: MachInst::jump_table(function, table),
        size: ENTRY * targets.len(),
        linkage: Linkage::Local,
        placement: Placement::aligned(ENTRY),
        init: Some(vec![0; ENTRY * targets.len()]),
        addresses: (0..)
            .step_by(ENTRY)
            .zip(targets)
            .map(|(offset, &target)| GlobalAddress {
                offset,
                symbol: function.to_string(),
                addend: encoder.label_offset(target) as i64,
            })
            .collect(),
        ..Default::default()
    });
    globals.collect()
}

/// The place of the first instruction that has a line, of those that run from here on
/// until control goes elsewhere for certain.
fn first_place(insts: &[MachInst], places: &[Place]) -> Place {
    for (inst, &place) in insts.iter().zip(places) {
        if place.line != Line::NONE {
            return place;
        }
        if matches!(
            inst,
            MachInst::Jmp { .. } | MachInst::TableJmp { .. } | MachInst::Ret
        ) {
            break;
        }
    }
    Place {
        line: Line::NONE,
        is_statement: true,
    }
}

/// The labels that some instruction jumps to.
fn jump_targets(insts: &[MachInst]) -> BTreeSet<LabelId> {
    insts
        .iter()
        .flat_map(MachInst::jump_targets)
        .copied()
        .collect()
}
