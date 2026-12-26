//! The instructions of one pure op, given the registers the allocator chose.

use crate::ir::condcode::CondCode;
use crate::ir::op::{MachOp, Op, PseudoOp, PureOp, SymbolModel, TlsModel};
use crate::ir::types::Type;
use crate::ir::vector::{FloatLanes, Lanes, SseOp};
use crate::x86::abi::SCRATCH_GPR;
use crate::x86::addr::Addr;
use crate::x86::features::CpuFeatures;
use crate::x86::inst::{MachInst, OpSize, Operand, SseBinary, SseShift};
use crate::x86::reg::{Reg, RegClass};

use super::memory::load;

/// What an op lowers to, or what is wrong with it. The caller names the
/// instruction and its registers.
type Lowered = Result<Vec<MachInst>, String>;

/// An op with the registers of its result and operands, `None` where the
/// allocator gave none.
pub(super) struct PlacedOp<'a> {
    pub op: &'a Op,
    /// The width of the result.
    pub size: OpSize,
    pub dst: Option<Reg>,
    pub srcs: &'a [Option<Reg>],
    pub cpu: CpuFeatures,
    /// Whether the result is a `V256`.
    pub is_ymm: bool,
}

fn mov(size: OpSize, dst: Reg, src: Reg) -> MachInst {
    MachInst::MovRR {
        size,
        dst: Operand::Reg(dst),
        src: Operand::Reg(src),
    }
}

fn movaps(dst: Reg, src: Reg) -> MachInst {
    MachInst::MovapsRR {
        dst: Operand::Reg(dst),
        src: Operand::Reg(src),
    }
}

/// The narrowest width `size` can be computed in by an instruction that has no
/// byte form. The low byte of the wider result is the byte result.
fn without_byte_form(size: OpSize) -> OpSize {
    if size == OpSize::S8 {
        OpSize::S32
    } else {
        size
    }
}

impl PlacedOp<'_> {
    fn dst(&self) -> Result<Reg, String> {
        self.dst.ok_or_else(|| "no register for the result".into())
    }

    fn src(&self, i: usize) -> Result<Reg, String> {
        let reg = self.srcs.get(i).copied().flatten();
        reg.ok_or_else(|| format!("no register for operand {i}"))
    }

    /// The register of an operand the op may go without. One it has must have a
    /// register.
    fn optional_src(&self, i: usize) -> Result<Option<Reg>, String> {
        (i < self.srcs.len()).then(|| self.src(i)).transpose()
    }

    pub(super) fn lower(&self) -> Lowered {
        match self.op {
            Op::Pure(op) => self.pure(op),
            Op::Mach(op) => self.mach(op),
            Op::Pseudo(PseudoOp::GlobalAddr(symbol, SymbolModel::Got)) => {
                Ok(vec![MachInst::LoadGotEntry {
                    dst: Operand::Reg(self.dst()?),
                    symbol: symbol.clone(),
                }])
            }
            Op::Pseudo(PseudoOp::GlobalAddr(symbol, SymbolModel::Direct)) => {
                Ok(vec![MachInst::LeaRipRelative {
                    dst: Operand::Reg(self.dst()?),
                    symbol: symbol.clone(),
                }])
            }
            Op::Pseudo(PseudoOp::ThreadLocalAddr(symbol, model)) => {
                Ok(thread_local_addr(self.dst()?, symbol, *model))
            }
            Op::Pseudo(_) => Err("a pseudo-op has no instruction of its own".into()),
        }
    }

    fn pure(&self, op: &PureOp) -> Lowered {
        match op {
            PureOp::Iconst(value, ty) => Ok(vec![MachInst::MovRI {
                size: OpSize::from_int_type(ty),
                dst: Operand::Reg(self.dst()?),
                imm: *value,
            }]),
            // Clearing a register needs no unit and no other register.
            PureOp::Fconst(0, _) => {
                let dst = Operand::Reg(self.dst()?);
                let src = dst.clone();
                Ok(vec![MachInst::PxorRR { dst, src }])
            }
            PureOp::Fconst(bits, _) => Ok(vec![
                MachInst::MovRI {
                    size: OpSize::S64,
                    dst: Operand::Reg(SCRATCH_GPR),
                    imm: *bits as i64,
                },
                MachInst::MovqToXmm {
                    dst: Operand::Reg(self.dst()?),
                    src: Operand::Reg(SCRATCH_GPR),
                },
            ]),
            // Loads and stores fold an address where they can. This one is
            // wanted in a register.
            PureOp::Addr { scale, disp } => self.lea(self.optional_src(1)?, *scale, *disp),
            // The pair's register holds the value. With no register for the
            // result, nothing reads it.
            PureOp::Proj0 => match self.dst {
                Some(dst) => Ok(self.copied(dst, self.src(0)?, Vec::new())),
                None => Ok(Vec::new()),
            },
            // The flags are in EFLAGS already.
            PureOp::Proj1 => Ok(Vec::new()),
            _ => Err("generic IR must be lowered by isel before lowering".into()),
        }
    }

    #[expect(clippy::too_many_lines, reason = "an exhaustive table, one arm per op")]
    fn mach(&self, op: &MachOp) -> Lowered {
        let size = self.size;
        let double = |dst, src| MachInst::MovsdRR { dst, src };
        let single = |dst, src| MachInst::MovssRR { dst, src };
        match op {
            MachOp::X86Add => self.alu(|dst, src| MachInst::AddRR { size, dst, src }),
            MachOp::X86Sub => self.alu(|dst, src| MachInst::SubRR { size, dst, src }),
            MachOp::X86And => self.alu(|dst, src| MachInst::AndRR { size, dst, src }),
            MachOp::X86Or => self.alu(|dst, src| MachInst::OrRR { size, dst, src }),
            MachOp::X86Xor => self.alu(|dst, src| MachInst::XorRR { size, dst, src }),
            MachOp::X86Bts => self.alu(|dst, src| MachInst::BtsRR { size, dst, src }),
            MachOp::X86Btr => self.alu(|dst, src| MachInst::BtrRR { size, dst, src }),
            MachOp::X86Btc => self.alu(|dst, src| MachInst::BtcRR { size, dst, src }),
            &MachOp::X86ShldImm(imm) => self.alu(|dst, src| MachInst::ShldRRI {
                size,
                dst,
                src,
                imm,
            }),

            &MachOp::X86AddI(imm) => self.unary(|dst| MachInst::AddRI { size, dst, imm }),
            &MachOp::X86SubI(imm) => self.unary(|dst| MachInst::SubRI { size, dst, imm }),
            &MachOp::X86AndI(imm) => self.unary(|dst| MachInst::AndRI { size, dst, imm }),
            &MachOp::X86OrI(imm) => self.unary(|dst| MachInst::OrRI { size, dst, imm }),
            &MachOp::X86XorI(imm) => self.unary(|dst| MachInst::XorRI { size, dst, imm }),
            &MachOp::X86ShlImm(imm) => self.unary(|dst| MachInst::ShlRI { size, dst, imm }),
            &MachOp::X86ShrImm(imm) => self.unary(|dst| MachInst::ShrRI { size, dst, imm }),
            &MachOp::X86SarImm(imm) => self.unary(|dst| MachInst::SarRI { size, dst, imm }),
            &MachOp::X86RolImm(imm)
                if self.cpu.bmi2
                    && matches!(size, OpSize::S32 | OpSize::S64)
                    && self.dst != self.srcs[0] =>
            {
                Ok(vec![MachInst::Rorx {
                    size,
                    dst: Operand::Reg(self.dst()?),
                    src: Operand::Reg(self.src(0)?),
                    imm: size.byte_width() as u8 * 8 - imm,
                }])
            }
            &MachOp::X86RolImm(imm) => self.unary(|dst| MachInst::RolRI { size, dst, imm }),
            &MachOp::X86BtsI(imm) => self.unary(|dst| MachInst::BtsRI { size, dst, imm }),
            &MachOp::X86BtrI(imm) => self.unary(|dst| MachInst::BtrRI { size, dst, imm }),
            &MachOp::X86BtcI(imm) => self.unary(|dst| MachInst::BtcRI { size, dst, imm }),
            MachOp::X86Neg => self.unary(|dst| MachInst::Neg { size, dst }),

            MachOp::X86Shl => self.shift_by_cl(|dst| MachInst::ShlRCL { size, dst }),
            MachOp::X86Shr => self.shift_by_cl(|dst| MachInst::ShrRCL { size, dst }),
            MachOp::X86Sar => self.shift_by_cl(|dst| MachInst::SarRCL { size, dst }),

            MachOp::X86Rol => self.shift_by_cl(|dst| MachInst::RolRCL { size, dst }),
            MachOp::X86Bswap => self.unary(|dst| MachInst::Bswap { size, dst }),

            MachOp::X86Adc => self.with_carry(true),
            MachOp::X86Sbb => self.with_carry(false),
            &MachOp::X86AdcI(imm) => {
                let (dst, src) = (self.dst()?, self.src(1)?);
                let add = MachInst::AdcRI {
                    size,
                    dst: Operand::Reg(dst),
                    imm,
                };
                Ok(self.copied(dst, src, vec![add]))
            }
            &MachOp::X86SbbI(imm) => {
                let (dst, src) = (self.dst()?, self.src(1)?);
                let subtract = MachInst::SbbRI {
                    size,
                    dst: Operand::Reg(dst),
                    imm,
                };
                Ok(self.copied(dst, src, vec![subtract]))
            }

            MachOp::X86Imul3 => self.multiply(),
            &MachOp::X86Bits(op) => {
                let second = (op.arity() == 2).then(|| self.src(1)).transpose()?;
                Ok(vec![MachInst::Bits {
                    op,
                    size,
                    dst: Operand::Reg(self.dst()?),
                    src: Operand::Reg(self.src(0)?),
                    second: second.map(Operand::Reg),
                }])
            }
            &MachOp::X86BitScan(end) => Ok(vec![MachInst::BitScan {
                end,
                size: without_byte_form(size),
                dst: Operand::Reg(self.dst()?),
                src: Operand::Reg(self.src(0)?),
            }]),
            // Three-address, so there is no copy of the operand to make first.
            MachOp::X86ImulI(imm) => Ok(vec![MachInst::Imul3RRI {
                size: without_byte_form(size),
                dst: Operand::Reg(self.dst()?),
                src: Operand::Reg(self.src(0)?),
                imm: *imm,
            }]),
            MachOp::X86Idiv(ty) => self.divide(OpSize::from_int_type(ty), true),
            MachOp::X86Div(ty) => self.divide(OpSize::from_int_type(ty), false),
            MachOp::X86MulWide { signed } => self.multiply_wide(*signed),

            MachOp::X86CmpI { imm, ty } => self.compare_with(*imm, OpSize::from_int_type(ty)),
            MachOp::X86Test { ty } => Ok(vec![MachInst::TestRR {
                size: OpSize::from_int_type(ty),
                dst: Operand::Reg(self.src(0)?),
                src: Operand::Reg(self.src(1)?),
            }]),
            MachOp::X86TestI { imm, ty } => self.test_with(*imm, OpSize::from_int_type(ty)),
            MachOp::X86Cmov(cc) => self.cmov(*cc),
            MachOp::X86Setcc(cc) => self.setcc(*cc),
            MachOp::X86SbbSelf(ty) => Ok(vec![MachInst::SbbSelf {
                size: OpSize::from_int_type(ty),
                dst: Operand::Reg(self.dst()?),
            }]),

            MachOp::X86Lea2 => self.lea(Some(self.src(1)?), 1, 0),
            MachOp::X86Lea3 { scale } => self.lea(Some(self.src(1)?), *scale, 0),
            MachOp::X86Lea4 { scale, disp } => self.lea(self.optional_src(1)?, *scale, *disp),

            MachOp::X86Lookup(table) => {
                let entry = Addr {
                    base: Some(self.src(0)?),
                    index: Some(self.src(1)?),
                    scale: OpSize::from_int_type(&table.ty).byte_width() as u8,
                    disp: 0,
                };
                Ok(vec![load(&table.ty, self.dst()?, entry)])
            }

            MachOp::X86Movsx { from, .. } => self.sign_extend(from),
            MachOp::X86Movzx { from, .. } => self.zero_extend(from),
            // The bits above a value's width belong to nobody, so narrowing one
            // is at most a copy.
            MachOp::X86Trunc { .. } => {
                let (dst, src) = (self.dst()?, self.src(0)?);
                Ok(if dst == src {
                    Vec::new()
                } else {
                    vec![mov(OpSize::S64, dst, src)]
                })
            }
            MachOp::X86Bitcast { from, to } => self.bitcast(from, to),

            MachOp::X86Sse(sse) if self.is_ymm => self.ymm(sse),
            MachOp::X86Sse(sse) => self.sse(sse),

            MachOp::X86Addsd => self.float(double, |dst, src| MachInst::AddsdRR { dst, src }),
            MachOp::X86Subsd => self.float(double, |dst, src| MachInst::SubsdRR { dst, src }),
            MachOp::X86Mulsd => self.float(double, |dst, src| MachInst::MulsdRR { dst, src }),
            MachOp::X86Divsd => self.float(double, |dst, src| MachInst::DivsdRR { dst, src }),
            MachOp::X86Addss => self.float(single, |dst, src| MachInst::AddssRR { dst, src }),
            MachOp::X86Subss => self.float(single, |dst, src| MachInst::SubssRR { dst, src }),
            MachOp::X86Mulss => self.float(single, |dst, src| MachInst::MulssRR { dst, src }),
            MachOp::X86Divss => self.float(single, |dst, src| MachInst::DivssRR { dst, src }),

            MachOp::X86Sqrtsd => self.merging(|dst, src| MachInst::SqrtsdRR { dst, src }),
            MachOp::X86Sqrtss => self.merging(|dst, src| MachInst::SqrtssRR { dst, src }),
            MachOp::X86Cvtsd2ss => self.merging(|dst, src| MachInst::Cvtsd2ssRR { dst, src }),
            MachOp::X86Cvtss2sd => self.merging(|dst, src| MachInst::Cvtss2sdRR { dst, src }),
            MachOp::X86Cvtsi2sd(from) => {
                let size = OpSize::from_int_type(from);
                self.merging(|dst, src| MachInst::Cvtsi2sdRR { size, dst, src })
            }
            MachOp::X86Cvtsi2ss(from) => {
                let size = OpSize::from_int_type(from);
                self.merging(|dst, src| MachInst::Cvtsi2ssRR { size, dst, src })
            }

            MachOp::X86Cvttsd2si(_) => Ok(vec![MachInst::Cvttsd2siRR {
                dst: Operand::Reg(self.dst()?),
                src: Operand::Reg(self.src(0)?),
            }]),
            MachOp::X86Cvttss2si(_) => Ok(vec![MachInst::Cvttss2siRR {
                dst: Operand::Reg(self.dst()?),
                src: Operand::Reg(self.src(0)?),
            }]),

            // The condition an op carries is read by whoever consumes the flags.
            MachOp::X86Ucomisd | MachOp::X86UcomisdCc(_) => Ok(vec![MachInst::UcomisdRR {
                src1: Operand::Reg(self.src(0)?),
                src2: Operand::Reg(self.src(1)?),
            }]),
            MachOp::X86Ucomiss | MachOp::X86UcomissCc(_) => Ok(vec![MachInst::UcomissRR {
                src1: Operand::Reg(self.src(0)?),
                src2: Operand::Reg(self.src(1)?),
            }]),
        }
    }

    /// Puts a copy from `src` to `dst` before `then`, unless they are one register.
    fn copied(&self, dst: Reg, src: Reg, then: Vec<MachInst>) -> Vec<MachInst> {
        if dst == src {
            return then;
        }
        let mut insts = vec![mov(self.size, dst, src)];
        insts.extend(then);
        insts
    }

    /// `op dst, src` for a two-address op on general registers.
    ///
    /// The result starts as a copy of operand 0, or of operand 1 for an op whose
    /// operands trade places (`Op::swapped_two_address_src`) when that is the
    /// register it was given. Any other op in operand 1's register would read it
    /// after the copy overwrote it, so operand 1 is saved first.
    fn alu(&self, make: impl FnOnce(Operand, Operand) -> MachInst) -> Lowered {
        let (dst, a, b) = (self.dst()?, self.src(0)?, self.src(1)?);
        let make = |src| make(Operand::Reg(dst), Operand::Reg(src));
        if dst != b || dst == a {
            return Ok(self.copied(dst, a, vec![make(b)]));
        }
        if self.op.swapped_two_address_src().is_some() {
            return Ok(vec![make(a)]);
        }
        Ok(vec![
            mov(self.size, SCRATCH_GPR, b),
            mov(self.size, dst, a),
            make(SCRATCH_GPR),
        ])
    }

    /// `adc` or `sbb` of operands 1 and 2, behind the flags. The copies in front of it leave
    /// those alone.
    fn with_carry(&self, is_add: bool) -> Lowered {
        let (dst, a, b) = (self.dst()?, self.src(1)?, self.src(2)?);
        let size = self.size;
        let make = |src| {
            let (dst, src) = (Operand::Reg(dst), Operand::Reg(src));
            if is_add {
                MachInst::AdcRR { size, dst, src }
            } else {
                MachInst::SbbRR { size, dst, src }
            }
        };
        if dst != b || dst == a {
            return Ok(self.copied(dst, a, vec![make(b)]));
        }
        if is_add {
            return Ok(vec![make(a)]);
        }
        Ok(vec![
            mov(size, SCRATCH_GPR, b),
            mov(size, dst, a),
            make(SCRATCH_GPR),
        ])
    }

    /// `op dst`, or `op dst, imm`, on a copy of operand 0.
    fn unary(&self, make: impl FnOnce(Operand) -> MachInst) -> Lowered {
        let (dst, src) = (self.dst()?, self.src(0)?);
        Ok(self.copied(dst, src, vec![make(Operand::Reg(dst))]))
    }

    /// `op dst, cl`. The count is moved into RCX when the allocator left it
    /// elsewhere, as it does for a parameter pinned to another register.
    fn shift_by_cl(&self, make: impl FnOnce(Operand) -> MachInst) -> Lowered {
        let (dst, src, count) = (self.dst()?, self.src(0)?, self.src(1)?);
        if (dst == count && dst != src) || (dst == Reg::RCX && count != Reg::RCX) {
            return Err("the shifted value and the count are after one register".into());
        }
        let mut insts = Vec::new();
        if count != Reg::RCX {
            insts.push(mov(OpSize::S64, Reg::RCX, count));
        }
        insts.push(make(Operand::Reg(dst)));
        Ok(self.copied(dst, src, insts))
    }

    fn multiply(&self) -> Lowered {
        let (dst, a, b) = (self.dst()?, self.src(0)?, self.src(1)?);
        let size = without_byte_form(self.size);
        let by = |src| MachInst::Imul2RR {
            size,
            dst: Operand::Reg(dst),
            src: Operand::Reg(src),
        };
        Ok(if dst == a {
            vec![by(b)]
        } else if dst == b {
            vec![by(a)]
        } else {
            vec![mov(size, dst, a), by(b)]
        })
    }

    /// Leaves the 128-bit product in RDX:RAX.
    fn multiply_wide(&self, signed: bool) -> Lowered {
        let (a, b) = (self.src(0)?, self.src(1)?);
        if b == Reg::RAX {
            return Err("the second factor is in the register the first one takes".into());
        }
        let mut insts = Vec::new();
        if a != Reg::RAX {
            insts.push(mov(OpSize::S64, Reg::RAX, a));
        }
        insts.push(MachInst::MulWide {
            signed,
            src: Operand::Reg(b),
        });
        Ok(insts)
    }

    /// Divides RDX:RAX, leaving the quotient in RAX and the remainder in RDX.
    ///
    /// `size` is the op's own. The type of the result would not do: a reload or
    /// a re-emitted copy has none recorded, and at 64 bits a negative divisor
    /// that a 32-bit `mov` zero-extended is a large positive one.
    fn divide(&self, size: OpSize, is_signed: bool) -> Lowered {
        let (dividend, divisor) = (self.src(0)?, self.src(1)?);
        if matches!(divisor, Reg::RAX | Reg::RDX) {
            return Err("the divisor is in a register the dividend takes".into());
        }
        let mut insts = Vec::new();
        if dividend != Reg::RAX {
            insts.push(mov(size, Reg::RAX, dividend));
        }
        insts.push(match (is_signed, size) {
            (_, OpSize::S8) => return Err("a byte division was not widened".into()),
            (true, OpSize::S16) => MachInst::Cwd,
            (true, OpSize::S32) => MachInst::Cdq,
            (true, OpSize::S64) => MachInst::Cqo,
            (false, _) => MachInst::XorRR {
                size: OpSize::S64,
                dst: Operand::Reg(Reg::RDX),
                src: Operand::Reg(Reg::RDX),
            },
        });
        let src = Operand::Reg(divisor);
        insts.push(if is_signed {
            MachInst::Idiv { size, src }
        } else {
            MachInst::Div { size, src }
        });
        Ok(insts)
    }

    /// The width is the op's own, for the reason given on `divide`.
    fn compare_with(&self, imm: i32, size: OpSize) -> Lowered {
        let dst = Operand::Reg(self.src(0)?);
        Ok(vec![if imm == 0 {
            MachInst::TestRR {
                size,
                src: dst.clone(),
                dst,
            }
        } else {
            MachInst::CmpRI { size, dst, imm }
        }])
    }

    /// Reads the least that a mask with a clear sign bit covers: the sign flag is then clear at
    /// either width. A byte takes an immediate of one byte, and 32 bits need no prefix.
    fn test_with(&self, imm: i32, size: OpSize) -> Lowered {
        let size = match (imm, size) {
            (0..=0x7F, _) => OpSize::S8,
            (0.., OpSize::S64) => OpSize::S32,
            _ => size,
        };
        let dst = Operand::Reg(self.src(0)?);
        Ok(vec![MachInst::TestRI { size, dst, imm }])
    }

    /// Starts with one value in the result's register and moves the other over
    /// it: the false one first, unless the register is already the true one's.
    fn cmov(&self, cc: CondCode) -> Lowered {
        let (dst, if_true, if_false) = (self.dst()?, self.src(1)?, self.src(2)?);
        let (cc, start, over) = if dst == if_true {
            (cc.negated(), if_true, if_false)
        } else {
            (cc, if_false, if_true)
        };
        let cmov = MachInst::Cmov {
            size: without_byte_form(self.size),
            cc,
            dst: Operand::Reg(dst),
            src: Operand::Reg(over),
        };
        Ok(self.copied(dst, start, vec![cmov]))
    }

    /// Float equality needs ZF and PF together, so it takes a second `setcc`.
    fn setcc(&self, cc: CondCode) -> Lowered {
        let dst = Operand::Reg(self.dst()?);
        let scratch = Operand::Reg(SCRATCH_GPR);
        let set = |cc, dst: &Operand| MachInst::Setcc {
            cc,
            dst: dst.clone(),
        };
        let size = OpSize::S8;
        Ok(match cc {
            CondCode::OrdEq => vec![
                set(CondCode::Eq, &dst),
                set(CondCode::NotParity, &scratch),
                MachInst::AndRR {
                    size,
                    dst,
                    src: scratch,
                },
            ],
            CondCode::UnordNe => vec![
                set(CondCode::Ne, &dst),
                set(CondCode::Parity, &scratch),
                MachInst::OrRR {
                    size,
                    dst,
                    src: scratch,
                },
            ],
            _ => vec![set(cc, &dst)],
        })
    }

    /// `lea dst, [operand 0 + index * scale + disp]`.
    fn lea(&self, index: Option<Reg>, scale: u8, disp: i32) -> Lowered {
        Ok(vec![MachInst::Lea {
            size: self.size,
            dst: Operand::Reg(self.dst()?),
            addr: Addr {
                base: Some(self.src(0)?),
                index,
                scale,
                disp,
            },
        }])
    }

    fn sign_extend(&self, from: &Type) -> Lowered {
        let (dst, src) = (Operand::Reg(self.dst()?), Operand::Reg(self.src(0)?));
        Ok(vec![match from {
            Type::I8 => MachInst::MovsxBR { dst, src },
            Type::I16 => MachInst::MovsxWR { dst, src },
            Type::I32 => MachInst::MovsxDR { dst, src },
            _ => return Err(format!("no sign extension from {from:?}")),
        }])
    }

    fn zero_extend(&self, from: &Type) -> Lowered {
        let (dst, src) = (Operand::Reg(self.dst()?), Operand::Reg(self.src(0)?));
        Ok(vec![match from {
            Type::I8 => MachInst::MovzxBR { dst, src },
            Type::I16 => MachInst::MovzxWR { dst, src },
            // A 32-bit `mov` clears the upper half, and is needed even from a
            // register to itself. An `I32` value's register does not have a
            // clear upper half: `X86Trunc` leaves the 64-bit value it narrowed
            // in place, and SysV leaves the upper half of an `int` undefined.
            Type::I32 => MachInst::MovRR {
                size: OpSize::S32,
                dst,
                src,
            },
            _ => return Err(format!("no zero extension from {from:?}")),
        }])
    }

    /// `movq` between the register files, a copy inside one.
    fn bitcast(&self, from: &Type, to: &Type) -> Lowered {
        let (to_reg, from_reg) = (self.dst()?, self.src(0)?);
        let (dst, src) = (Operand::Reg(to_reg), Operand::Reg(from_reg));
        let in_xmm = |ty: &Type| ty.reg_class() == RegClass::XMM;
        Ok(match (in_xmm(from), in_xmm(to)) {
            (false, true) => vec![MachInst::MovqToXmm { dst, src }],
            (true, false) => vec![MachInst::MovqFromXmm { dst, src }],
            _ if to_reg == from_reg => Vec::new(),
            (false, false) => vec![mov(self.size, to_reg, from_reg)],
            (true, true) => vec![MachInst::MovsdRR { dst, src }],
        })
    }

    /// A two-address scalar float op. `copy` moves operand 0 into place.
    ///
    /// None of them trades its operands (`Op::swapped_two_address_src`), so the
    /// result can never be in operand 1's register.
    fn float(
        &self,
        copy: impl FnOnce(Operand, Operand) -> MachInst,
        make: impl FnOnce(Operand, Operand) -> MachInst,
    ) -> Lowered {
        let (dst, a, b) = (self.dst()?, self.src(0)?, self.src(1)?);
        let mut insts = Vec::new();
        if dst != a {
            if dst == b {
                return Err(clobbers_operand_1(b));
            }
            insts.push(copy(Operand::Reg(dst), Operand::Reg(a)));
        }
        insts.push(make(Operand::Reg(dst), Operand::Reg(b)));
        Ok(insts)
    }

    /// A scalar SSE instruction that writes only the low lane of its result's
    /// register and keeps the rest, preceded by `pxor dst, dst` when `dst` is not
    /// also what it reads.
    ///
    /// These merge into the destination, so they wait for whatever last wrote it
    /// (Intel SDM vol. 2, each instruction's operation; `MachInst::uses` lists
    /// `dst` for them). In a loop that is a dependence on the previous
    /// iteration's value of the register: `float_convert`'s convert-multiply-add
    /// ran at 10.2 cycles an iteration with the temporary in a register it had
    /// written the iteration before, against 3.7 where it happened not to. A
    /// zeroing idiom breaks it at no execution cost.
    fn merging(&self, make: impl FnOnce(Operand, Operand) -> MachInst) -> Lowered {
        let (dst, src) = (self.dst()?, self.src(0)?);
        let mut insts = Vec::new();
        if dst != src {
            insts.push(MachInst::PxorRR {
                dst: Operand::Reg(dst),
                src: Operand::Reg(dst),
            });
        }
        insts.push(make(Operand::Reg(dst), Operand::Reg(src)));
        Ok(insts)
    }

    /// An instruction whose result is 32 bytes wide. None of them overwrites an operand.
    fn ymm(&self, sse: &SseOp) -> Lowered {
        let dst = Operand::Reg(self.dst()?);
        let src = |i| self.src(i).map(Operand::Reg);
        let shift = |op, lanes, imm| {
            Ok(MachInst::YmmShiftI {
                op,
                lanes,
                dst: Operand::Reg(self.dst()?),
                src: src(0)?,
                imm,
            })
        };
        let inst = match *sse {
            SseOp::PsllI(lanes, imm) => shift(SseShift::Left, lanes, imm),
            SseOp::PsrlI(lanes, imm) => shift(SseShift::RightLogical, lanes, imm),
            SseOp::PsraI(lanes, imm) => shift(SseShift::RightArith, lanes, imm),
            SseOp::TwiceConst(0) => Ok(MachInst::PxorRR {
                dst: dst.clone(),
                src: dst,
            }),
            SseOp::TwiceConst(bits) => Ok(MachInst::YmmTwiceConst { dst, bits }),
            SseOp::Twice => Ok(MachInst::YmmJoin {
                dst,
                low: src(0)?,
                high: src(0)?,
            }),
            SseOp::Broadcast(lanes) => Ok(MachInst::YmmBroadcast {
                lanes,
                dst,
                src: src(0)?,
            }),
            SseOp::Join => Ok(MachInst::YmmJoin {
                dst,
                low: src(0)?,
                high: src(1)?,
            }),
            SseOp::Pshufd(imm) => Ok(MachInst::YmmPshufd {
                dst,
                src: src(0)?,
                imm,
            }),
            SseOp::IntsToFloats(FloatLanes::F32x4) => {
                Ok(MachInst::YmmIntsToFloats { dst, src: src(0)? })
            }
            ref other => match two_operand(other) {
                Some(op) => Ok(MachInst::YmmRR {
                    op,
                    dst,
                    a: src(0)?,
                    b: src(1)?,
                }),
                None => Err(format!("{} has no form of 32 bytes", other.name())),
            },
        };
        inst.map(|inst| vec![inst])
    }

    fn sse(&self, sse: &SseOp) -> Lowered {
        if let Some(op) = two_operand(sse) {
            return self.sse_binary(op);
        }
        let shift = |op, lanes, imm| {
            let (dst, src) = (self.dst()?, self.src(0)?);
            let mut insts = Vec::new();
            if dst != src {
                insts.push(movaps(dst, src));
            }
            insts.push(MachInst::SseShiftI {
                op,
                lanes,
                dst: Operand::Reg(dst),
                imm,
            });
            Ok(insts)
        };
        let dst = Operand::Reg(self.dst()?);
        let src = || self.src(0).map(Operand::Reg);
        let inst = match *sse {
            SseOp::PsllI(lanes, imm) => return shift(SseShift::Left, lanes, imm),
            SseOp::PsrlI(lanes, imm) => return shift(SseShift::RightLogical, lanes, imm),
            SseOp::PsraI(lanes, imm) => return shift(SseShift::RightArith, lanes, imm),
            SseOp::Const(0) => {
                let src = dst.clone();
                MachInst::PxorRR { dst, src }
            }
            SseOp::Const(bits) => MachInst::MovdquConst { dst, bits },
            SseOp::Pshufd(imm) => MachInst::Pshufd {
                dst,
                src: src()?,
                imm,
            },
            SseOp::IntsToFloats(to) => MachInst::IntsToFloats {
                dst,
                src: src()?,
                to,
            },
            SseOp::FromGpr(Lanes::I64x2) => MachInst::MovqToXmm { dst, src: src()? },
            SseOp::FromGpr(_) => MachInst::MovdToXmm { dst, src: src()? },
            SseOp::LowHalf if src()? == dst => return Ok(Vec::new()),
            SseOp::LowHalf => MachInst::YmmLow { dst, src: src()? },
            SseOp::HighHalf => MachInst::YmmHigh { dst, src: src()? },
            SseOp::ToGpr(Lanes::I64x2) => MachInst::MovqFromXmm { dst, src: src()? },
            SseOp::ToGpr(_) => MachInst::MovdFromXmm { dst, src: src()? },
            ref other => return Err(format!("{} has no form of 16 bytes", other.name())),
        };
        Ok(vec![inst])
    }

    /// A two-address op on whole XMM registers. The result shares operand 1's
    /// register only when the operands trade places.
    fn sse_binary(&self, op: SseBinary) -> Lowered {
        let (dst, a, b) = (self.dst()?, self.src(0)?, self.src(1)?);
        let (a, b) = if dst != b || dst == a {
            (a, b)
        } else if self.op.swapped_two_address_src().is_some() {
            (b, a)
        } else {
            return Err(clobbers_operand_1(b));
        };
        let mut insts = Vec::new();
        if dst != a {
            insts.push(movaps(dst, a));
        }
        insts.push(MachInst::SseRR {
            op,
            dst: Operand::Reg(dst),
            src: Operand::Reg(b),
        });
        Ok(insts)
    }
}

/// The instruction on two vector registers `sse` is, if it is one.
fn two_operand(sse: &SseOp) -> Option<SseBinary> {
    Some(match *sse {
        SseOp::Padd(l) => SseBinary::Padd(l),
        SseOp::Psub(l) => SseBinary::Psub(l),
        SseOp::Pmulld => SseBinary::Pmulld,
        SseOp::Extreme(which, l) => SseBinary::Extreme(which, l),
        SseOp::Pmullw => SseBinary::Pmullw,
        SseOp::Pand => SseBinary::Pand,
        SseOp::Por => SseBinary::Por,
        SseOp::Pxor => SseBinary::Pxor,
        SseOp::Psadbw => SseBinary::Psadbw,
        SseOp::Pmaddwd => SseBinary::Pmaddwd,
        SseOp::Pmuludq => SseBinary::Pmuludq,
        SseOp::Pandn => SseBinary::Pandn,
        SseOp::Pcmpeq(l) => SseBinary::Pcmpeq(l),
        SseOp::Pcmpgt(l) => SseBinary::Pcmpgt(l),
        SseOp::Punpckl(l) => SseBinary::Punpckl(l),
        SseOp::Punpckh(l) => SseBinary::Punpckh(l),
        SseOp::Pack(l) => SseBinary::Pack(l),
        SseOp::Shufps(imm) => SseBinary::Shufps(imm),
        SseOp::Float(op, l) => SseBinary::Float(op, l),
        SseOp::FloatCmp(cmp, l) => SseBinary::FloatCmp(cmp, l),
        _ => return None,
    })
}

/// The address of a thread-local variable. None of this writes a flag, since the address can
/// be computed again at any point.
fn thread_local_addr(dst: Reg, symbol: &str, model: TlsModel) -> Vec<MachInst> {
    let pointer = MachInst::LoadThreadPointer {
        dst: Operand::Reg(dst),
    };
    let symbol = symbol.to_string();
    match model {
        TlsModel::LocalExec => vec![
            pointer,
            MachInst::LeaThreadLocal {
                dst: Operand::Reg(dst),
                symbol,
            },
        ],
        TlsModel::InitialExec => vec![
            MachInst::LoadThreadOffset {
                dst: Operand::Reg(SCRATCH_GPR),
                symbol,
            },
            pointer,
            MachInst::Lea {
                size: OpSize::S64,
                dst: Operand::Reg(dst),
                addr: Addr::new(Some(dst), Some(SCRATCH_GPR), 1, 0),
            },
        ],
    }
}

fn clobbers_operand_1(reg: Reg) -> String {
    format!(
        "the result shares operand 1's register {reg:?}, which the copy of operand 0 \
         would overwrite before the instruction reads it"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lower(op: MachOp, dst: Reg, srcs: [Reg; 2]) -> Vec<MachInst> {
        PlacedOp {
            op: &Op::Mach(op),
            size: OpSize::S32,
            dst: Some(dst),
            srcs: &srcs.map(Some),
            cpu: CpuFeatures::BASELINE,
            is_ymm: false,
        }
        .lower()
        .unwrap()
    }

    #[test]
    fn a_commutative_op_on_its_second_operand_register_is_one_instruction() {
        assert_eq!(
            lower(MachOp::X86Add, Reg::RCX, [Reg::RAX, Reg::RCX]),
            [MachInst::AddRR {
                size: OpSize::S32,
                dst: Operand::Reg(Reg::RCX),
                src: Operand::Reg(Reg::RAX),
            }]
        );
    }

    #[test]
    fn a_non_commutative_op_on_its_second_operand_register_saves_it_first() {
        assert_eq!(
            lower(MachOp::X86Sub, Reg::RCX, [Reg::RAX, Reg::RCX]),
            [
                mov(OpSize::S32, SCRATCH_GPR, Reg::RCX),
                mov(OpSize::S32, Reg::RCX, Reg::RAX),
                MachInst::SubRR {
                    size: OpSize::S32,
                    dst: Operand::Reg(Reg::RCX),
                    src: Operand::Reg(SCRATCH_GPR),
                },
            ]
        );
    }

    /// An `add` would do for the last step but writes the flags, which something may be
    /// waiting for where the address is computed again.
    #[test]
    fn a_thread_local_address_is_made_of_moves_and_lea() {
        let dst = || Operand::Reg(Reg::RCX);
        let symbol = || "x".to_string();
        assert_eq!(
            thread_local_addr(Reg::RCX, "x", TlsModel::LocalExec),
            [
                MachInst::LoadThreadPointer { dst: dst() },
                MachInst::LeaThreadLocal {
                    dst: dst(),
                    symbol: symbol(),
                },
            ]
        );
        assert_eq!(
            thread_local_addr(Reg::RCX, "x", TlsModel::InitialExec),
            [
                MachInst::LoadThreadOffset {
                    dst: Operand::Reg(SCRATCH_GPR),
                    symbol: symbol(),
                },
                MachInst::LoadThreadPointer { dst: dst() },
                MachInst::Lea {
                    size: OpSize::S64,
                    dst: dst(),
                    addr: Addr::new(Some(Reg::RCX), Some(SCRATCH_GPR), 1, 0),
                },
            ]
        );
    }

    #[test]
    fn a_float_op_refuses_its_second_operand_register() {
        let refused = PlacedOp {
            op: &Op::Mach(MachOp::X86Subsd),
            size: OpSize::S64,
            dst: Some(Reg::XMM1),
            srcs: &[Some(Reg::XMM0), Some(Reg::XMM1)],
            cpu: CpuFeatures::BASELINE,
            is_ymm: false,
        }
        .lower();
        assert!(refused.is_err());
    }
}
