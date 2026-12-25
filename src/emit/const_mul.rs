//! Multiplies by a constant that two one-cycle instructions can do.
//!
//! `imul` takes three cycles and its shift-and-add forms two, so the shorter form wins
//! wherever something waits for the product. The e-graph holds those forms too, and there
//! they cost a register: `(x << 3) - x` reads `x` twice, and the scheduler is free to put
//! other work between the shift and the subtraction. Choosing them here keeps the multiply
//! one instruction with one operand until every register is assigned.

use super::lines::LinedInst;
use super::peephole::flags_dead_after;
use crate::x86::addr::Addr;
use crate::x86::inst::{MachInst, OpSize, Operand};
use crate::x86::reg::Reg;

/// Whether `x * imm` has a two-cycle form that takes more instructions than `imul`.
pub fn has_short_form(imm: i32) -> bool {
    let Some(factor) = u32::try_from(imm).ok().filter(|&k| k > 1) else {
        return false;
    };
    let odd = factor >> factor.trailing_zeros();
    match odd {
        3 | 5 | 9 => odd != factor,
        _ => {
            (factor + 1).is_power_of_two()
                || (factor - 1).is_power_of_two()
                || two_leas(factor).is_some()
        }
    }
}

/// A `lea` of `scale` 2, 4 or 8 on each side of `x`: how two of them make `x * factor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Leas {
    /// `y = x + x * first`, then `y + y * second`.
    Product { first: u8, second: u8 },
    /// `y = x + x * first`, then `x + y * second`.
    Added { first: u8, second: u8 },
}

/// The two `lea`s that make `x * factor`, where there are such.
fn two_leas(factor: u32) -> Option<Leas> {
    const SCALES: [u8; 3] = [2, 4, 8];
    SCALES.iter().find_map(|&first| {
        SCALES.iter().find_map(|&second| {
            let once = 1 + u32::from(first);
            if factor == once * (1 + u32::from(second)) {
                Some(Leas::Product { first, second })
            } else {
                (factor == 1 + once * u32::from(second)).then_some(Leas::Added { first, second })
            }
        })
    })
}

/// Replaces `imul dst, src, imm` by `lea` where one does it, and where `latency_bound` is
/// set by the other two-cycle forms too.
///
/// A multiply whose overflow flag is read stays. `tail` is what follows `insts` in the
/// block.
pub fn expand_const_muls(
    insts: Vec<LinedInst>,
    tail: &[MachInst],
    latency_bound: bool,
) -> Vec<LinedInst> {
    if !insts.iter().any(|(inst, _)| expansion(inst).is_some()) {
        return insts;
    }
    let block: Vec<MachInst> = insts
        .iter()
        .map(|(inst, _)| inst)
        .chain(tail)
        .cloned()
        .collect();
    let mut out = Vec::with_capacity(insts.len());
    for (at, (inst, line)) in insts.into_iter().enumerate() {
        match expansion(&inst) {
            Some(form) if (latency_bound || form.len() == 1) && flags_dead_after(&block, at) => {
                crate::trace::fired("const-mul");
                out.extend(form.into_iter().map(|inst| (inst, line)));
            }
            _ => out.push((inst, line)),
        }
    }
    out
}

/// The shift-and-add form of one multiply, or `None` where there is none of two
/// instructions and a copy.
fn expansion(inst: &MachInst) -> Option<Vec<MachInst>> {
    let &MachInst::Imul3RRI {
        size: size @ (OpSize::S32 | OpSize::S64),
        dst: Operand::Reg(dst),
        src: Operand::Reg(src),
        imm,
    } = inst
    else {
        return None;
    };
    let factor = u32::try_from(imm).ok().filter(|&k| k > 1)?;
    let shl = |by: u32| MachInst::ShlRI {
        size,
        dst: Operand::Reg(dst),
        imm: by as u8,
    };

    // `x * (3, 5 or 9) << n`. The first instruction reads `src` for the last time, so
    // this one works in place.
    let shift = factor.trailing_zeros();
    if let odd @ (3 | 5 | 9) = factor >> shift {
        let lea = MachInst::Lea {
            size,
            dst: Operand::Reg(dst),
            addr: Addr::new(Some(src), Some(src), odd as u8 - 1, 0),
        };
        return Some(match shift {
            0 => vec![lea],
            _ => vec![lea, shl(shift)],
        });
    }
    let copy = MachInst::MovRR {
        size,
        dst: Operand::Reg(dst),
        src: Operand::Reg(src),
    };
    if dst != src && (factor + 1).is_power_of_two() {
        let sub = MachInst::SubRR {
            size,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src),
        };
        return Some(vec![copy, shl((factor + 1).trailing_zeros()), sub]);
    }
    if dst != src && (factor - 1).is_power_of_two() {
        let add = MachInst::AddRR {
            size,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src),
        };
        return Some(vec![copy, shl((factor - 1).trailing_zeros()), add]);
    }
    let lea = |base: Reg, index: Reg, scale: u8| MachInst::Lea {
        size,
        dst: Operand::Reg(dst),
        addr: Addr::new(Some(base), Some(index), scale, 0),
    };
    match two_leas(factor) {
        Some(Leas::Product { first, second }) => {
            Some(vec![lea(src, src, first), lea(dst, dst, second)])
        }
        Some(Leas::Added { first, second }) if dst != src => {
            Some(vec![lea(src, src, first), lea(src, dst, second)])
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86::reg::Reg;

    /// Runs one form on `x` in `src` and returns what it leaves in `dst`.
    fn run(form: &[MachInst], dst: Reg, src: Reg, x: u64) -> u64 {
        let (mut d, s) = (if dst == src { x } else { 0xdead }, x);
        for inst in form {
            // An in-place form overwrites what a later read of `src` would want.
            let read = |r: &Operand| match r {
                Operand::Reg(r) if *r == dst => d,
                Operand::Reg(r) if *r == src => s,
                other => panic!("reads {other:?}"),
            };
            let (size, value) = match inst {
                MachInst::MovRR { size, src, .. } => (size, read(src)),
                MachInst::ShlRI { size, dst, imm } => (size, read(dst) << imm),
                MachInst::AddRR { size, dst, src } => (size, read(dst).wrapping_add(read(src))),
                MachInst::SubRR { size, dst, src } => (size, read(dst).wrapping_sub(read(src))),
                MachInst::Lea { size, addr, .. } => {
                    let base = read(&Operand::Reg(addr.base.unwrap()));
                    let index = read(&Operand::Reg(addr.index.unwrap()));
                    let scaled = index.wrapping_mul(u64::from(addr.scale));
                    (size, base.wrapping_add(scaled))
                }
                other => panic!("unexpected {other:?}"),
            };
            d = match size {
                OpSize::S32 => value & 0xffff_ffff,
                _ => value,
            };
        }
        d
    }

    #[test]
    fn every_form_multiplies() {
        let near_powers = (1..31).flat_map(|n| [(1i32 << n) - 1, 1 << n, (1 << n) + 1]);
        let factors = (-20..3000).chain(near_powers).chain([i32::MIN, i32::MAX]);
        let mut formed = 0;
        for imm in factors {
            for size in [OpSize::S32, OpSize::S64] {
                for (dst, src) in [(Reg::RAX, Reg::RCX), (Reg::RAX, Reg::RAX)] {
                    let inst = MachInst::Imul3RRI {
                        size,
                        dst: Operand::Reg(dst),
                        src: Operand::Reg(src),
                        imm,
                    };
                    let Some(form) = expansion(&inst) else {
                        assert!(dst == src || !has_short_form(imm), "no form for {imm}");
                        continue;
                    };
                    assert!(
                        form.len() == 1 || has_short_form(imm),
                        "{imm} not announced"
                    );
                    formed += 1;
                    for x in [
                        0,
                        1,
                        7,
                        0x7fff_ffff,
                        0xffff_ffff,
                        u64::MAX,
                        0x1234_5678_9abc,
                    ] {
                        let product = x.wrapping_mul(imm as i64 as u64);
                        let want = match size {
                            OpSize::S32 => product & 0xffff_ffff,
                            _ => product,
                        };
                        assert_eq!(run(&form, dst, src, x), want, "{x} * {imm} at {size:?}");
                    }
                }
            }
        }
        assert!(formed > 250, "only {formed} forms");
    }
}
