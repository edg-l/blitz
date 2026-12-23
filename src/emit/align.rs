use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use crate::x86::inst::{LabelId, MachInst};

/// Loop headers are padded to this boundary.
pub const LOOP_ALIGN: usize = 16;

/// The largest padding worth paying for alignment alone, in the max-skip form
/// of gcc's `-falign-loops`. At `LOOP_ALIGN - 1` nothing is ever skipped and
/// every header is aligned. A loop moved off an overflowing op-cache line, or
/// into one line from across two, pads past this by whole `LOOP_ALIGN` steps;
/// see [`loop_header_pads`].
///
/// **Capping this was measured twice and the answer inverted.** Against the
/// code blitz emitted before optimistic coalescing, capping at 8 aligned 54% of
/// headers and measured `x2.797` cycles where no cap aligned 99% and measured
/// `x2.819` -- so the cap won, on half the bytes. Against the code with 28%
/// fewer copies it loses: `x2.725` capped against `x2.685` uncapped, over two
/// samples each that reproduce to 0.15%.
///
/// The lesson is about the measurement, not the constant. **A padding budget is
/// priced against the code it pads**, and 7% fewer instructions is enough to
/// move where the trade lands -- so this is not a number to carry forward
/// through a change that moves code size. Re-measure it.
pub const MAX_SKIP: usize = LOOP_ALIGN - 1;

/// The fetch block, and the region an op-cache line is built from: an aligned
/// 64 bytes on Family 19h (AMD 56665, section 2.8.1.1).
///
/// Functions and `.text` are aligned to it (`compile::module`,
/// `emit::object`), because every placement here reasons in offsets from the
/// function's first byte: those name a line only when that byte starts one.
/// Aligned to 16 instead, a function at 32 mod 64 had every line this pass
/// computed off by half a line, and a loop it moved "into one line" landed
/// across two.
pub const FETCH_LINE: usize = 64;

/// A loop's 64-byte line holding this many branches stops being served from the
/// op cache, and every iteration pays a switch back to fetch-and-decode.
///
/// Measured on Zen 3 over the 24 `live` kernels at three header alignments, 72
/// binaries: every hot line holding 8 branches switched to I-cache mode 0.8 to
/// 41 times per thousand cycles, and every hot line holding 7 or fewer at most
/// 0.41. `branchy_filter`'s loop packed into one line cost it `+48.7%` cycles.
/// AMD 56665, section 2.9.1, documents 64 sets of 8 ways and re-entry to the op
/// cache only at a branch target, but states no per-line limit; this one is the
/// measured threshold.
pub const OC_BRANCHES_PER_LINE: usize = 8;

/// A loop as the instruction stream holds it.
#[derive(Clone, Debug)]
pub struct LoopSpan {
    /// The label the loop's back edges jump to.
    pub header: LabelId,
    /// Instruction-index ranges of its blocks. They need not be contiguous: the
    /// layout can place an arm after the back edge, with a jump back into the body.
    pub body: Vec<Range<usize>>,
    /// The ranges among them of the blocks that run on every iteration, whichever
    /// way its branches go.
    pub every_round: Vec<Range<usize>>,
}

/// How many align/relax rounds to run before taking what the last one produced.
/// Each round only moves an offset when relaxation widened a jump, and widening
/// is monotone, so the sequence settles quickly or not at all.
const MAX_ROUNDS: usize = 8;

/// Byte offset of every instruction, given which jumps are short.
fn offsets(
    insts: &[MachInst],
    is_short: &[bool],
    start: usize,
    inst_sizes: &dyn Fn(&MachInst) -> usize,
) -> Vec<usize> {
    let mut out = Vec::with_capacity(insts.len() + 1);
    let mut cur = start;
    for (i, inst) in insts.iter().enumerate() {
        out.push(cur);
        cur += super::relax::branch_size(inst, is_short[i], inst_sizes);
    }
    out.push(cur);
    out
}

/// Padding to insert before each loop header.
///
/// Each loop's pad follows three rules, each deciding only among placements
/// the one before it left equal:
///
/// - its header lands on a [`LOOP_ALIGN`] boundary, if that takes at most
///   [`MAX_SKIP`] bytes;
/// - the [`FETCH_LINE`]s its body touches hold as few branches past
///   [`OC_BRANCHES_PER_LINE`] as any placement allows. Every branch in a line
///   counts, the loop's own or not: the op cache serves lines, not loops;
/// - where what runs every iteration is small enough for one [`FETCH_LINE`], it
///   lands in one. Each line is an op-cache line delivered per iteration, so such a
///   loop straddling two is fetch-bound at twice the cost: `array_stride`'s 21-byte
///   loop, moved from `0x10` into a line to `0x30` across one, ran 13% slower with
///   identical code, and `sieve`'s 22-byte scan 17%, whose loop also holds an arm it
///   rarely takes. A larger body touches several lines wherever it goes, and moving it
///   for one line fewer shifts every loop nested in it: `call_hot`'s call loop
///   was pushed across a line that way and ran 14% slower.
///
/// The last two move the loop by whole [`LOOP_ALIGN`] steps, so they never undo
/// the first, and of equally good placements the smallest pad wins. A loop
/// whose arms alone overflow a line cannot be fixed by placing it, only
/// improved, which is why the rule minimizes the excess rather than requiring
/// none.
///
/// `prologue_size` is the distance from the function's first byte to the first
/// instruction of `insts`. The prologue is encoded separately from the
/// instruction stream and is part of every absolute offset; a function's own
/// first byte is [`LOOP_ALIGN`]-aligned by `compile::module`, which is what makes
/// the answer stable at all.
///
/// The result maps a header label to the number of NOP bytes that must precede
/// its binding point.
///
/// **Padding and relaxation each move the other**, so this iterates them.
/// Inserting bytes can push a jump out of rel8 range, which widens it by 3 or 4
/// and moves every header after it; re-padding for the new offsets can in turn
/// widen another jump. The caller must relax the *final* padded stream --
/// correctness does not rest on this converging, only the quality of the
/// placement does.
pub fn loop_header_pads(
    insts: &[MachInst],
    label_positions: &BTreeMap<LabelId, usize>,
    loops: &[LoopSpan],
    prologue_size: usize,
    inst_sizes: &dyn Fn(&MachInst) -> usize,
) -> BTreeMap<LabelId, u8> {
    // One loop per binding point. Two labels can bind at the same instruction
    // -- a trampoline label at the top of a block shares its position with the
    // block label -- and padding both would pad twice for one boundary.
    let mut sites: BTreeMap<usize, LoopSpan> = BTreeMap::new();
    for l in loops {
        if let Some(&pos) = label_positions.get(&l.header) {
            sites
                .entry(pos)
                .and_modify(|site| {
                    site.body.extend(l.body.iter().cloned());
                    site.every_round.extend(l.every_round.iter().cloned());
                })
                .or_insert_with(|| l.clone());
        }
    }
    if sites.is_empty() {
        return BTreeMap::new();
    }

    let mut pads: BTreeMap<LabelId, u8> = BTreeMap::new();
    for _ in 0..MAX_ROUNDS {
        let mut layout = Layout::of(insts, label_positions, &pads, prologue_size, inst_sizes);
        let mut changed = false;
        // One loop at a time, in program order, each against the layout every
        // decision so far produces. A loop's pad moves everything after its
        // header, so deciding all of them from one layout and then applying
        // them together leaves each decided against positions the others have
        // since moved: nested loops chased each other that way and never
        // settled, and the last round's mix left `branchy_filter`'s inner loop
        // off its alignment with eight branches in one line.
        for (&pos, l) in &sites {
            let current = pads.get(&l.header).copied().unwrap_or(0) as usize;
            let pad = layout.choose_pad(pos, l, current);
            if pad != current {
                changed = true;
                layout.repad(pos, current, pad);
                if pad > 0 {
                    pads.insert(l.header, pad as u8);
                } else {
                    pads.remove(&l.header);
                }
            }
        }
        if !changed {
            break;
        }
    }

    pads
}

/// Where every instruction of the padded stream starts, for deciding pads.
///
/// Built once a round, with relaxation run on the round's pads. A pad decided
/// within the round shifts the offsets after its header in place
/// ([`Layout::repad`]) instead of re-encoding the function, which made the
/// pass quadratic in the number of loops; a jump the shift pushes out of rel8
/// range is widened by the next round's relaxation, as it always was.
struct Layout {
    /// Each original instruction's index in the padded stream.
    index: Vec<usize>,
    /// Byte offset of each padded instruction, and of the end of the stream.
    offs: Vec<usize>,
    /// The padded indices of the branches.
    branches: Vec<usize>,
}

impl Layout {
    fn of(
        insts: &[MachInst],
        label_positions: &BTreeMap<LabelId, usize>,
        pads: &BTreeMap<LabelId, u8>,
        prologue_size: usize,
        inst_sizes: &dyn Fn(&MachInst) -> usize,
    ) -> Self {
        let padded = apply_pads(insts, label_positions, pads);
        let index = padded_indices(label_positions, insts.len(), pads);
        let (_, is_short) = super::relax::relax_branches(
            &padded,
            &shift_positions(label_positions, insts.len(), pads),
            inst_sizes,
        );
        let offs = offsets(&padded, &is_short, prologue_size, inst_sizes);
        let branches = (0..padded.len())
            .filter(|&i| is_branch(&padded[i]))
            .collect();
        Layout {
            index,
            offs,
            branches,
        }
    }

    /// The header at instruction `pos` padded by `new` bytes instead of
    /// `current`: everything from the header on moves by the difference.
    fn repad(&mut self, pos: usize, current: usize, new: usize) {
        let header = self.index[pos];
        for off in &mut self.offs[header..] {
            *off = *off + new - current;
        }
    }

    /// The pad for the loop whose header binds at instruction `pos`, padded by
    /// `current` bytes in this layout.
    fn choose_pad(&self, pos: usize, l: &LoopSpan, current: usize) -> usize {
        let (index, offs) = (&self.index, &self.offs);
        // Every offset with this loop's own pad taken out, so each candidate
        // pad can be tried without re-encoding.
        let header = index[pos];
        let bare = |i: usize, at: usize| Bare {
            at: if i >= header { at - current } else { at },
            moves: i >= header,
        };
        // A block lies wholly on one side of the header, which starts a block,
        // so its first instruction says whether the whole block moves. Its end
        // is where its last instruction ends, not where the next one starts: a
        // pad may sit between the two.
        let bytes = |ranges: &[Range<usize>]| -> Vec<(Bare, Bare)> {
            ranges
                .iter()
                .filter(|r| !r.is_empty())
                .map(|r| {
                    let (first, last) = (index[r.start], index[r.end - 1]);
                    (bare(first, offs[first]), bare(first, offs[last + 1]))
                })
                .collect()
        };
        // Each branch by the byte its last byte is at: the BTB and the op
        // cache place a branch by the line its last byte is in (AMD 56665,
        // section 2.8.1.2).
        //
        // Only those near the body: a pad is a `u8`, so no other can share a line
        // with it, and reading them all costs every branch for every loop.
        let reach = usize::from(u8::MAX) + FETCH_LINE;
        let ends = |i: usize| offs[i + 1];
        let from = l.body.iter().map(|r| offs[index[r.start]]).min();
        let to = l.body.iter().map(|r| offs[index[r.end]]).max();
        let (from, to) = (from.unwrap_or(0), to.unwrap_or(0));
        let near = self.branches.partition_point(|&i| ends(i) + reach < from)
            ..self.branches.partition_point(|&i| ends(i) <= to + reach);
        let branch_ends: Vec<Bare> = self.branches[near]
            .iter()
            .map(|&i| bare(i, offs[i + 1] - 1))
            .collect();
        choose_pad(
            bare(header, offs[header]).at,
            &bytes(&l.body),
            &bytes(&l.every_round),
            &branch_ends,
        )
    }
}

fn is_branch(inst: &MachInst) -> bool {
    matches!(inst, MachInst::Jcc { .. } | MachInst::Jmp { .. })
}

/// A byte offset with one loop's own pad taken out, and whether that pad moves
/// it: everything from the header on does, everything before it does not.
#[derive(Clone, Copy, Debug)]
struct Bare {
    at: usize,
    moves: bool,
}

impl Bare {
    fn with(self, pad: usize) -> usize {
        if self.moves { self.at + pad } else { self.at }
    }
}

/// The pad for a header at `header` bytes, whose body occupies the byte ranges
/// `body` and runs through `every_round` each iteration, in a stream whose branches end
/// at `branch_ends`. See [`loop_header_pads`] for the rules.
fn choose_pad(
    header: usize,
    body: &[(Bare, Bare)],
    every_round: &[(Bare, Bare)],
    branch_ends: &[Bare],
) -> usize {
    let want = (LOOP_ALIGN - header % LOOP_ALIGN) % LOOP_ALIGN;
    let align = if want <= MAX_SKIP { want } else { 0 };
    let lines_of = |ranges: &[(Bare, Bare)], pad: usize| -> BTreeSet<usize> {
        ranges
            .iter()
            .flat_map(|&(start, end)| {
                start.with(pad) / FETCH_LINE..=(end.with(pad) - 1) / FETCH_LINE
            })
            .collect()
    };
    // Branches past the limit, summed over the lines the body touches.
    let excess = |pad: usize| -> usize {
        let lines = lines_of(body, pad);
        let mut per_line: BTreeMap<usize, usize> = BTreeMap::new();
        for end in branch_ends {
            let line = end.with(pad) / FETCH_LINE;
            if lines.contains(&line) {
                *per_line.entry(line).or_default() += 1;
            }
        }
        per_line
            .values()
            .map(|&n| (n + 1).saturating_sub(OC_BRANCHES_PER_LINE))
            .sum()
    };
    let round_bytes: usize = every_round.iter().map(|(from, to)| to.at - from.at).sum();
    let straddles = |pad: usize| round_bytes <= FETCH_LINE && lines_of(every_round, pad).len() > 1;
    (0..FETCH_LINE / LOOP_ALIGN)
        .map(|step| align + step * LOOP_ALIGN)
        .min_by_key(|&pad| (excess(pad), straddles(pad), pad))
        .expect("at least one candidate")
}

/// The instruction stream with each pad inserted immediately before the
/// instruction its header label binds to.
pub fn apply_pads(
    insts: &[MachInst],
    label_positions: &BTreeMap<LabelId, usize>,
    pads: &BTreeMap<LabelId, u8>,
) -> Vec<MachInst> {
    if pads.is_empty() {
        return insts.to_vec();
    }
    let mut at: BTreeMap<usize, u8> = BTreeMap::new();
    for (label, &pad) in pads {
        let pos = label_positions[label];
        at.insert(pos, pad);
    }
    let mut out = Vec::with_capacity(insts.len() + at.len());
    for (i, inst) in insts.iter().enumerate() {
        if let Some(&pad) = at.get(&i) {
            out.push(MachInst::Nop { size: pad });
        }
        out.push(inst.clone());
    }
    if let Some(&pad) = at.get(&insts.len()) {
        out.push(MachInst::Nop { size: pad });
    }
    out
}

/// Where each original instruction index lands after [`apply_pads`]: entry
/// `i` is the padded index of original instruction `i`, and entry `len` is the
/// padded length.
///
/// A pad goes in *before* the instruction at its position, so that instruction
/// and every label bound there move past it: the padding belongs to the
/// boundary.
pub fn padded_indices(
    label_positions: &BTreeMap<LabelId, usize>,
    inst_count: usize,
    pads: &BTreeMap<LabelId, u8>,
) -> Vec<usize> {
    let padded_at: BTreeSet<usize> = pads.keys().map(|l| label_positions[l]).collect();
    let mut running = 0usize;
    (0..=inst_count)
        .map(|i| {
            if padded_at.contains(&i) {
                running += 1;
            }
            i + running
        })
        .collect()
}

/// Label positions after [`apply_pads`] inserted its NOPs.
pub fn shift_positions(
    label_positions: &BTreeMap<LabelId, usize>,
    inst_count: usize,
    pads: &BTreeMap<LabelId, u8>,
) -> BTreeMap<LabelId, usize> {
    let index = padded_indices(label_positions, inst_count, pads);
    label_positions
        .iter()
        .map(|(&label, &pos)| (label, index[pos]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::condcode::CondCode;

    /// Toy size function: each instruction is 4 bytes except Nop (its size field).
    fn size(inst: &MachInst) -> usize {
        match inst {
            MachInst::Nop { size } => *size as usize,
            _ => 4,
        }
    }

    fn positions(pairs: &[(LabelId, usize)]) -> BTreeMap<LabelId, usize> {
        pairs.iter().copied().collect()
    }

    /// One loop headed by `header`, its body the contiguous `body`.
    fn one_loop(header: LabelId, body: Range<usize>) -> Vec<LoopSpan> {
        vec![LoopSpan {
            header,
            body: vec![body.clone()],
            every_round: vec![body],
        }]
    }

    /// `n` pairs of a 4-byte instruction and a short conditional back to
    /// `header`: 6 bytes a pair under [`size`], branch ends at 6k - 1.
    fn branchy_body(header: LabelId, n: usize) -> Vec<MachInst> {
        (0..n)
            .flat_map(|_| {
                [
                    MachInst::Ret,
                    MachInst::Jcc {
                        cc: CondCode::Ne,
                        target: header,
                    },
                ]
            })
            .collect()
    }

    /// `total` filler instructions, then a backward jump to `label`.
    fn loop_at(label: LabelId, total: usize) -> Vec<MachInst> {
        let mut insts = vec![MachInst::Ret; total];
        insts.push(MachInst::Jcc {
            cc: CondCode::Ne,
            target: label,
        });
        insts
    }

    /// Nested loops whose pads each move the other's best placement: an
    /// outer loop around a branchy inner one, then a sibling. Whatever the
    /// prologue, the pads returned are settled -- every loop, re-decided
    /// against the layout they produce, keeps the pad it has.
    #[test]
    fn nested_loop_pads_are_settled() {
        let mut insts = vec![MachInst::Ret; 2];
        let outer_start = insts.len();
        insts.extend(vec![MachInst::Ret; 3]);
        let inner_start = insts.len();
        insts.extend(branchy_body(2, 7));
        let inner_end = insts.len();
        insts.extend(vec![MachInst::Ret; 5]);
        insts.push(MachInst::Jcc {
            cc: CondCode::Ne,
            target: 1,
        });
        let outer_end = insts.len();
        insts.push(MachInst::Ret);
        let sibling_start = insts.len();
        insts.extend(branchy_body(3, 6));
        let sibling_end = insts.len();

        let pos = positions(&[(1, outer_start), (2, inner_start), (3, sibling_start)]);
        let loops: Vec<LoopSpan> = [
            one_loop(1, outer_start..outer_end),
            one_loop(2, inner_start..inner_end),
            one_loop(3, sibling_start..sibling_end),
        ]
        .concat();
        for prologue in 0..FETCH_LINE {
            let pads = loop_header_pads(&insts, &pos, &loops, prologue, &size);
            let layout = Layout::of(&insts, &pos, &pads, prologue, &size);
            for l in &loops {
                let current = pads.get(&l.header).copied().unwrap_or(0) as usize;
                assert_eq!(
                    layout.choose_pad(pos[&l.header], l, current),
                    current,
                    "loop {} at prologue {prologue}: pads {pads:?}",
                    l.header
                );
            }
        }
    }

    #[test]
    fn header_already_aligned_gets_no_pad() {
        // Prologue 0, four 4-byte instructions, header at 16.
        let insts = loop_at(1, 8);
        let pos = positions(&[(1, 4)]);
        let loops = one_loop(1, 4..insts.len());
        let pads = loop_header_pads(&insts, &pos, &loops, 0, &size);
        assert!(pads.is_empty(), "got {pads:?}");
    }

    #[test]
    fn prologue_is_part_of_the_offset() {
        // Header at instruction index 4, which is 16 bytes into the stream: it
        // needs nothing with no prologue, and the prologue's own length with one.
        let insts = loop_at(1, 8);
        let pos = positions(&[(1, 4)]);
        let loops = one_loop(1, 4..insts.len());
        assert!(loop_header_pads(&insts, &pos, &loops, 0, &size).is_empty());

        // A prologue of 8 leaves the header at 24, wanting 8.
        let pads = loop_header_pads(&insts, &pos, &loops, 8, &size);
        assert_eq!(pads.get(&1), Some(&8), "got {pads:?}");

        // And of 4, at 20, wanting 12.
        let pads = loop_header_pads(&insts, &pos, &loops, 4, &size);
        assert_eq!(pads.get(&1), Some(&12), "got {pads:?}");
    }

    #[test]
    fn no_alignment_pad_exceeds_max_skip() {
        // Every distance from a boundary, so the widest pad the rule can want is
        // among them. A pad is the alignment, at most `MAX_SKIP`, plus whole
        // `LOOP_ALIGN` steps that move the loop to a better line.
        let insts = loop_at(1, 8);
        let pos = positions(&[(1, 4)]);
        let loops = one_loop(1, 4..insts.len());
        for prologue in 0..64 {
            for &pad in loop_header_pads(&insts, &pos, &loops, prologue, &size).values() {
                assert!(
                    pad as usize % LOOP_ALIGN <= MAX_SKIP && (pad as usize) < FETCH_LINE,
                    "pad {pad} at prologue {prologue}"
                );
            }
        }
    }

    #[test]
    fn padding_lands_the_header_on_a_boundary() {
        // Prologue 12, header at instruction index 5 -> 12 + 20 = 32. Aligned.
        // Move it: prologue 10 -> 30, wants 2.
        let insts = loop_at(1, 10);
        let pos = positions(&[(1, 5)]);
        let loops = one_loop(1, 5..insts.len());
        let pads = loop_header_pads(&insts, &pos, &loops, 10, &size);
        assert_eq!(pads.get(&1), Some(&2));

        // Verify by re-encoding: the padded stream puts the label at 32.
        let padded = apply_pads(&insts, &pos, &pads);
        let padded_pos = shift_positions(&pos, insts.len(), &pads);
        let (_, is_short) = super::super::relax::relax_branches(&padded, &padded_pos, &size);
        let offs = offsets(&padded, &is_short, 10, &size);
        assert!(offs[padded_pos[&1]].is_multiple_of(LOOP_ALIGN));
    }

    #[test]
    fn two_labels_at_one_position_are_padded_once() {
        let insts = loop_at(1, 10);
        let mut pos = positions(&[(1, 5)]);
        pos.insert(2, 5);
        let mut loops = one_loop(1, 5..insts.len());
        loops.extend(one_loop(2, 5..insts.len()));
        let pads = loop_header_pads(&insts, &pos, &loops, 10, &size);
        assert_eq!(pads.len(), 1, "one boundary, one pad: got {pads:?}");
    }

    #[test]
    fn relaxation_after_padding_is_accounted_for() {
        // A conditional jump whose target is just inside rel8 range, followed by
        // a loop header. Padding pushes the target out of range, the jump widens
        // by 4, and the header must still come out aligned.
        let label_fwd: LabelId = 20;
        let label_hdr: LabelId = 21;

        let mut insts = vec![MachInst::Jcc {
            cc: CondCode::Eq,
            target: label_fwd,
        }];
        insts.extend(vec![MachInst::Ret; 31]);
        // Forward target lands here.
        insts.push(MachInst::Ret);
        // Loop header a little further on, with a back edge to it.
        insts.extend(vec![MachInst::Ret; 3]);
        let hdr_idx = insts.len();
        insts.push(MachInst::Ret);
        insts.push(MachInst::Jcc {
            cc: CondCode::Ne,
            target: label_hdr,
        });

        let pos = positions(&[(label_fwd, 32), (label_hdr, hdr_idx)]);
        let loops = one_loop(label_hdr, hdr_idx..insts.len());

        let pads = loop_header_pads(&insts, &pos, &loops, 6, &size);
        let padded = apply_pads(&insts, &pos, &pads);
        let padded_pos = shift_positions(&pos, insts.len(), &pads);
        let (_, is_short) = super::super::relax::relax_branches(&padded, &padded_pos, &size);
        let offs = offsets(&padded, &is_short, 6, &size);
        let landed = offs[padded_pos[&label_hdr]];
        assert!(
            landed.is_multiple_of(LOOP_ALIGN) || pads.is_empty(),
            "header at {landed}, pads {pads:?}"
        );
    }

    #[test]
    fn eight_branches_in_one_line_move_the_loop() {
        // Eight 6-byte pairs from an aligned header: 48 bytes, all eight branch
        // ends in line 0. A 16-byte shift still holds them in one line; at 32
        // five end in line 0 and three in line 1.
        let insts = branchy_body(1, 8);
        let pos = positions(&[(1, 0)]);
        let pads = loop_header_pads(&insts, &pos, &one_loop(1, 0..insts.len()), 0, &size);
        assert_eq!(pads.get(&1), Some(&32), "got {pads:?}");
    }

    #[test]
    fn seven_branches_in_one_line_stay() {
        let insts = branchy_body(1, 7);
        let pos = positions(&[(1, 0)]);
        let pads = loop_header_pads(&insts, &pos, &one_loop(1, 0..insts.len()), 0, &size);
        assert!(pads.is_empty(), "got {pads:?}");
    }

    #[test]
    fn an_arm_laid_after_the_back_edge_counts_toward_its_loop() {
        // A two-branch body in line 0, filler to byte 128, then an arm of eight
        // branches filling line 2. The arm's line is one the loop runs through
        // only if the arm is part of the loop. The arm's branches target its own
        // start, so they stay short.
        let mut insts = branchy_body(1, 2);
        let filler = insts.len();
        insts.extend(vec![MachInst::Ret; 29]);
        let arm = insts.len();
        insts.extend(branchy_body(2, 8));
        let pos = positions(&[(1, 0), (2, arm)]);

        let body_only = one_loop(1, 0..filler);
        assert!(loop_header_pads(&insts, &pos, &body_only, 0, &size).is_empty());

        // At 16 the arm still ends all eight branches in line 2; at 32 five
        // stay and three move to line 3.
        let with_arm = vec![LoopSpan {
            header: 1,
            body: vec![0..filler, arm..insts.len()],
            every_round: vec![0..filler, arm..insts.len()],
        }];
        let pads = loop_header_pads(&insts, &pos, &with_arm, 0, &size);
        assert_eq!(pads.get(&1), Some(&32), "got {pads:?}");
    }

    #[test]
    fn a_line_no_shift_can_clear_takes_the_least_excess() {
        // Eleven branches within 22 bytes of a header at 4. At pads 12 and 28
        // all eleven share a line, four past the limit; at 44 eight are in one
        // line and three in the next, one past; at 60 all eleven again.
        let moving = |at| Bare { at, moves: true };
        let body = [(moving(4), moving(26))];
        let ends: Vec<Bare> = (0..11).map(|k| moving(4 + 2 * k + 1)).collect();
        assert_eq!(choose_pad(4, &body, &body, &ends), 44);
    }

    #[test]
    fn a_loop_that_fits_one_line_is_not_left_across_two() {
        // A 21-byte loop with two branches, its header at 48: aligned there it
        // runs to 69 and straddles lines 0 and 1. Padding 16 puts it at 64..85,
        // inside line 1, and no placement has any branch excess to weigh.
        let moving = |at| Bare { at, moves: true };
        let body = [(moving(48), moving(69))];
        let ends = vec![moving(56), moving(68)];
        assert_eq!(choose_pad(48, &body, &body, &ends), 16);
        // Already inside one line, it stays put.
        let body = [(moving(16), moving(37))];
        let ends = vec![moving(24), moving(36)];
        assert_eq!(choose_pad(16, &body, &body, &ends), 0);
    }

    #[test]
    fn a_rare_arm_does_not_hide_that_the_rest_fits_a_line() {
        // 22 bytes run every iteration from a header at 48. With the arm behind them the
        // loop is 72 bytes, more than any line holds.
        let moving = |at| Bare { at, moves: true };
        let every_round = [(moving(48), moving(70))];
        let body = [every_round[0], (moving(74), moving(124))];
        let ends = vec![moving(57), moving(69), moving(123)];
        assert_eq!(choose_pad(48, &body, &every_round, &ends), 16);
        assert_eq!(choose_pad(48, &body, &body, &ends), 0);
    }

    #[test]
    fn branches_outside_the_loop_count_in_a_line_it_shares() {
        // Four branches before the header and four in the body, all in line 0:
        // eight in a line the loop runs from. Moving the loop by 48 takes its
        // body into line 1 and leaves the four outside behind.
        let fixed = |at| Bare { at, moves: false };
        let moving = |at| Bare { at, moves: true };
        let body = [(moving(16), moving(40))];
        let mut ends: Vec<Bare> = (0..4).map(|k| fixed(2 + 2 * k)).collect();
        ends.extend((0..4).map(|k| moving(20 + 4 * k)));
        let pad = choose_pad(16, &body, &body, &ends);
        assert!(pad > 0, "eight branches share line 0");
        // The body's four alone are under the limit wherever they land.
        assert!(choose_pad(16, &body, &body, &ends[4..]) == 0);
    }
}
