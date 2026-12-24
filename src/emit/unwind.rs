//! Unwind tables: how to leave each function from any of its instructions, in the
//! form debuggers, profilers and exception handling read.
//!
//! The table names the canonical frame address, which is RSP as the caller had it
//! before its `call`, and where under it each saved register lies (DWARF 5, section
//! 6.4). `.eh_frame` is the variant of that table the x86-64 psABI, section 4.2.4,
//! loads with the program.

use std::collections::BTreeMap;

use super::object::FunctionInfo;
use super::placement::Placed;
use crate::ir::call_conv::CallConv;
use crate::x86::inst::{MachInst, OpSize, Operand};
use crate::x86::reg::Reg;

/// Where the canonical frame address is: `offset` bytes above `reg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cfa {
    pub reg: Reg,
    pub offset: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnwindRule {
    Cfa(Cfa),
    /// The caller's value of `reg` is `below` bytes under the canonical frame
    /// address.
    Saved {
        reg: Reg,
        below: i32,
    },
}

/// How to leave a function from each of its instructions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnwindTable {
    pub conv: CallConv,
    pub steps: Vec<UnwindStep>,
}

/// A rule that holds from the byte `at` of its function onwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnwindStep {
    pub at: usize,
    pub rule: UnwindRule,
}

/// Follows a function's instructions in the order they are emitted and notes each
/// change to how it unwinds.
pub struct UnwindRecorder {
    conv: CallConv,
    now: State,
    /// The state the prologue left, which every block of the body starts in.
    body: State,
    steps: Vec<UnwindStep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct State {
    cfa: Cfa,
    /// How far RSP is below the canonical frame address.
    depth: i32,
}

impl State {
    /// How a function is entered, with the address it goes back to pushed.
    const fn entry(conv: CallConv) -> State {
        let depth = conv.entry_depth();
        State {
            cfa: Cfa {
                reg: Reg::RSP,
                offset: depth,
            },
            depth,
        }
    }
}

impl UnwindRecorder {
    pub fn new(conv: CallConv) -> Self {
        let entry = State::entry(conv);
        UnwindRecorder {
            conv,
            now: entry,
            body: entry,
            steps: Vec::new(),
        }
    }

    /// Notes a prologue instruction, which ends at byte `end`.
    ///
    /// Only here does a `push` save its register and a move into RBP make it the
    /// frame pointer. A body pushes arguments, and RBP is an ordinary register to it
    /// unless the prologue took it.
    pub fn prologue(&mut self, inst: &MachInst, end: usize) {
        self.step(inst, end);
        match inst {
            MachInst::Push {
                src: Operand::Reg(reg),
            } => self.steps.push(UnwindStep {
                at: end,
                rule: UnwindRule::Saved {
                    reg: *reg,
                    below: self.now.depth,
                },
            }),
            MachInst::MovRR {
                size: OpSize::S64,
                dst: Operand::Reg(Reg::RBP),
                src: Operand::Reg(Reg::RSP),
            } => self.find_cfa_by(Reg::RBP, end),
            MachInst::MovdquMR {
                addr,
                src: Operand::Reg(reg),
            } => {
                let cfa = self.now.cfa;
                assert_eq!(
                    addr.base,
                    Some(cfa.reg),
                    "the prologue saves {reg:?} elsewhere"
                );
                self.steps.push(UnwindStep {
                    at: end,
                    rule: UnwindRule::Saved {
                        reg: *reg,
                        below: cfa.offset - addr.disp,
                    },
                });
            }
            _ => {}
        }
        self.body = self.now;
    }

    /// Notes an instruction of the body or of an epilogue, which ends at byte `end`.
    pub fn body(&mut self, inst: &MachInst, end: usize) {
        self.step(inst, end);
        match inst {
            MachInst::Pop {
                dst: Operand::Reg(Reg::RBP),
            } if self.now.cfa.reg == Reg::RBP => self.find_cfa_by(Reg::RSP, end),
            // Control has left, and what follows is another block of the body.
            MachInst::Ret | MachInst::TailCallDirect { .. } | MachInst::TailCallIndirect { .. } => {
                self.now.depth = self.body.depth;
                self.set_cfa(self.body.cfa, end);
            }
            _ => {}
        }
    }

    /// The rules, in order, for a function of `size` bytes.
    pub fn finish(mut self, size: usize) -> UnwindTable {
        self.steps.retain(|step| step.at < size);
        UnwindTable {
            conv: self.conv,
            steps: self.steps,
        }
    }

    fn step(&mut self, inst: &MachInst, end: usize) {
        if self.now.cfa.reg == Reg::RSP {
            self.now.depth += inst
                .stack_growth()
                .unwrap_or_else(|| panic!("{inst:?} moves RSP by an unknown amount"));
            self.find_cfa_by(Reg::RSP, end);
        } else if let Some(growth) = inst.stack_growth() {
            self.now.depth += growth;
        }
    }

    /// Measures the canonical frame address from `reg`, which holds what RSP does.
    fn find_cfa_by(&mut self, reg: Reg, at: usize) {
        let offset = self.now.depth;
        self.set_cfa(Cfa { reg, offset }, at);
    }

    fn set_cfa(&mut self, cfa: Cfa, at: usize) {
        if self.now.cfa != cfa {
            self.now.cfa = cfa;
            self.steps.push(UnwindStep {
                at,
                rule: UnwindRule::Cfa(cfa),
            });
        }
    }
}

// Call frame instructions (DWARF 5, table 7.29). The first two carry an operand in
// their low six bits.
const DW_CFA_ADVANCE_LOC: u8 = 0x40;
const DW_CFA_OFFSET: u8 = 0x80;
const DW_CFA_NOP: u8 = 0x00;
const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
const DW_CFA_ADVANCE_LOC2: u8 = 0x03;
const DW_CFA_ADVANCE_LOC4: u8 = 0x04;
const DW_CFA_DEF_CFA: u8 = 0x0c;
const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0e;
const DW_CFA_OFFSET_EXTENDED_SF: u8 = 0x11;

/// A pointer stored as a signed 32-bit distance from itself.
const DW_EH_PE_PCREL_SDATA4: u8 = 0x1b;

/// The column of the return address (x86-64 psABI, figure 3.36).
const RETURN_ADDRESS: u8 = 16;

/// Every saved register is stored a multiple of this under the canonical frame
/// address.
const DATA_ALIGN: i32 = 8;

/// An `.eh_frame` section.
pub struct EhFrame {
    pub bytes: Vec<u8>,
    /// Where a function's address goes, as a 32-bit distance from the field itself,
    /// the function's section in the [`Layout`](super::placement::Layout) and where in it
    /// the function is.
    pub(super) addresses: Vec<(usize, usize, usize)>,
}

/// The unwind table of `functions`.
pub(super) fn eh_frame(functions: &[Placed<FunctionInfo>]) -> EhFrame {
    let mut bytes = Vec::new();
    let mut addresses = Vec::new();
    // Where the entry with what the functions of each convention have in common starts.
    let mut common: BTreeMap<CallConv, usize> = BTreeMap::new();
    for placed in functions {
        let func = placed.item;
        let Some(table) = &func.unwind else {
            continue;
        };
        // Calls are all alike here.
        let entered = match table.conv {
            CallConv::SysV | CallConv::Win64 => CallConv::SysV,
            interrupt @ CallConv::Interrupt { .. } => interrupt,
        };
        let shared = *common.entry(entered).or_insert_with(|| {
            let start = bytes.len();
            write_entry(&mut bytes, |out| write_common(out, entered));
            start
        });
        write_entry(&mut bytes, |out| {
            // The distance back to the entry shared.
            out.extend(((out.len() - shared) as u32).to_le_bytes());
            addresses.push((out.len(), placed.section, placed.offset));
            out.extend([0; 4]);
            out.extend((func.size as u32).to_le_bytes());
            uleb(out, 0); // Bytes of augmentation data.
            write_steps(out, table);
        });
    }
    EhFrame { bytes, addresses }
}

/// What functions entered by `conv` have in common (DWARF 5, section 6.4.1).
fn write_common(out: &mut Vec<u8>, conv: CallConv) {
    let is_interrupt = matches!(conv, CallConv::Interrupt { .. });
    out.extend([0; 4]); // Marks the entry the others refer to.
    out.push(1); // Version.
    // `S`: what it goes back to is an instruction that has not run, where a return address
    // is behind the call that has.
    out.extend(if is_interrupt { &b"zRS\0"[..] } else { b"zR\0" });
    uleb(out, 1); // Code alignment factor.
    sleb(out, -DATA_ALIGN);
    out.push(RETURN_ADDRESS);
    uleb(out, 1); // Bytes of augmentation data.
    out.push(DW_EH_PE_PCREL_SDATA4);
    write_cfa(out, State::entry(conv).cfa, None);
    write_saved(out, RETURN_ADDRESS, 8);
    if is_interrupt {
        // The processor pushed RSP too, two words above.
        out.extend([DW_CFA_OFFSET_EXTENDED_SF, dwarf_number(Reg::RSP)]);
        sleb(out, 16 / -DATA_ALIGN);
    }
}

/// Appends a length, what `body` writes, and the padding that keeps entries eight
/// bytes apart.
fn write_entry(out: &mut Vec<u8>, body: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend([0; 4]);
    body(out);
    out.resize(out.len().next_multiple_of(8), DW_CFA_NOP);
    let length = (out.len() - start - 4) as u32;
    out[start..start + 4].copy_from_slice(&length.to_le_bytes());
}

fn write_steps(out: &mut Vec<u8>, table: &UnwindTable) {
    let mut at = 0;
    let mut cfa = State::entry(table.conv).cfa;
    for step in &table.steps {
        write_advance(out, step.at - at);
        at = step.at;
        match step.rule {
            UnwindRule::Cfa(new) => {
                write_cfa(out, new, Some(cfa));
                cfa = new;
            }
            UnwindRule::Saved { reg, below } => write_saved(out, dwarf_number(reg), below),
        }
    }
}

fn write_advance(out: &mut Vec<u8>, by: usize) {
    match by {
        0 => {}
        1..0x40 => out.push(DW_CFA_ADVANCE_LOC | by as u8),
        0x40..0x100 => out.extend([DW_CFA_ADVANCE_LOC1, by as u8]),
        0x100..0x1_0000 => {
            out.push(DW_CFA_ADVANCE_LOC2);
            out.extend((by as u16).to_le_bytes());
        }
        _ => {
            out.push(DW_CFA_ADVANCE_LOC4);
            out.extend((by as u32).to_le_bytes());
        }
    }
}

fn write_cfa(out: &mut Vec<u8>, cfa: Cfa, before: Option<Cfa>) {
    if before.is_some_and(|before| before.reg == cfa.reg) {
        out.push(DW_CFA_DEF_CFA_OFFSET);
    } else {
        out.push(DW_CFA_DEF_CFA);
        uleb(out, dwarf_number(cfa.reg).into());
    }
    uleb(out, cfa.offset as u32);
}

fn write_saved(out: &mut Vec<u8>, column: u8, below: i32) {
    out.push(DW_CFA_OFFSET | column);
    uleb(out, (below / DATA_ALIGN) as u32);
}

/// The number DWARF knows a register by (x86-64 psABI, figure 3.36), which
/// is not its encoding.
fn dwarf_number(reg: Reg) -> u8 {
    match reg {
        Reg::RDX => 1,
        Reg::RCX => 2,
        Reg::RSI => 4,
        Reg::RDI => 5,
        Reg::RBP => 6,
        Reg::RSP => 7,
        _ if reg.is_xmm() => 17 + (reg as u8 - Reg::XMM0 as u8),
        _ => reg.hw_enc(),
    }
}

/// Appends `value` as an unsigned LEB128 (DWARF 5, section 7.6).
pub(super) fn uleb(out: &mut Vec<u8>, mut value: u32) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Appends `value` as a signed LEB128 (DWARF 5, section 7.6).
pub(super) fn sleb(out: &mut Vec<u8>, mut value: i32) {
    while !(-0x40..0x40).contains(&value) {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8 & 0x7f);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86::addr::Addr;

    fn push(reg: Reg) -> MachInst {
        MachInst::Push {
            src: Operand::Reg(reg),
        }
    }

    fn pop(reg: Reg) -> MachInst {
        MachInst::Pop {
            dst: Operand::Reg(reg),
        }
    }

    fn cfa(at: usize, reg: Reg, offset: i32) -> UnwindStep {
        let rule = UnwindRule::Cfa(Cfa { reg, offset });
        UnwindStep { at, rule }
    }

    fn saved(at: usize, reg: Reg, below: i32) -> UnwindStep {
        let rule = UnwindRule::Saved { reg, below };
        UnwindStep { at, rule }
    }

    #[test]
    fn a_pushed_argument_moves_the_frame_address_and_saves_nothing() {
        let mut unwind = UnwindRecorder::new(CallConv::SysV);
        unwind.prologue(&push(Reg::RBX), 1);
        unwind.body(&push(Reg::RDI), 2);
        unwind.body(&pop(Reg::RBX), 3);
        assert_eq!(
            unwind.finish(9).steps,
            [
                cfa(1, Reg::RSP, 16),
                saved(1, Reg::RBX, 16),
                cfa(2, Reg::RSP, 24),
                cfa(3, Reg::RSP, 16),
            ]
        );
    }

    #[test]
    fn code_after_a_return_unwinds_as_the_body_does() {
        let mut unwind = UnwindRecorder::new(CallConv::SysV);
        unwind.prologue(&push(Reg::RBX), 1);
        unwind.body(&pop(Reg::RBX), 5);
        unwind.body(&MachInst::Ret, 6);
        unwind.body(&pop(Reg::RBX), 8);
        unwind.body(&MachInst::Ret, 9);
        // Nothing follows the last return.
        assert_eq!(
            unwind.finish(9).steps[2..],
            [
                cfa(5, Reg::RSP, 8),
                cfa(6, Reg::RSP, 16),
                cfa(8, Reg::RSP, 8),
            ]
        );
    }

    #[test]
    fn a_frame_pointer_holds_the_frame_address_until_it_is_popped() {
        let mut unwind = UnwindRecorder::new(CallConv::SysV);
        unwind.prologue(&push(Reg::RBP), 1);
        let to_rbp = MachInst::MovRR {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RBP),
            src: Operand::Reg(Reg::RSP),
        };
        unwind.prologue(&to_rbp, 4);
        unwind.prologue(&push(Reg::RBX), 5);
        unwind.body(&pop(Reg::RBX), 6);
        unwind.body(&pop(Reg::RBP), 7);
        assert_eq!(
            unwind.finish(9).steps,
            [
                cfa(1, Reg::RSP, 16),
                saved(1, Reg::RBP, 16),
                cfa(4, Reg::RBP, 16),
                saved(5, Reg::RBX, 24),
                cfa(7, Reg::RSP, 8),
            ]
        );
    }

    #[test]
    fn an_xmm_register_is_found_where_the_prologue_stored_it() {
        let mut unwind = UnwindRecorder::new(CallConv::SysV);
        let reserve = MachInst::SubRI {
            size: OpSize::S64,
            dst: Operand::Reg(Reg::RSP),
            imm: 56,
        };
        unwind.prologue(&reserve, 4);
        let store = MachInst::MovdquMR {
            addr: Addr::new(Some(Reg::RSP), None, 1, 32),
            src: Operand::Reg(Reg::XMM6),
        };
        unwind.prologue(&store, 10);
        assert_eq!(
            unwind.finish(20).steps,
            [cfa(4, Reg::RSP, 64), saved(10, Reg::XMM6, 32)]
        );
        assert_eq!(dwarf_number(Reg::XMM6), 23);
    }

    #[test]
    fn numbers_past_seven_bits_take_more_bytes() {
        let mut out = Vec::new();
        uleb(&mut out, 624_485);
        assert_eq!(out, [0xe5, 0x8e, 0x26]);
        out.clear();
        sleb(&mut out, -8);
        sleb(&mut out, -129);
        assert_eq!(out, [0x78, 0xff, 0x7e]);
    }
}
