use crate::egraph::egraph::EGraph;
use crate::egraph::enode::ENode;
use crate::ir::op::{BitEnd, ClassId, MachOp, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::stress::{self, Part};

/// Per-operation cost tuple (latency cycles, reciprocal throughput, code size in bytes).
struct CostTuple {
    latency: f64,
    throughput: f64,
    size: f64,
}

impl CostTuple {
    /// The one scalar extraction compares: latency plus reciprocal throughput,
    /// with code size charged at a tenth of a cycle per byte.
    fn weighted(&self) -> f64 {
        self.latency + self.throughput + self.size * 0.1
    }
}

/// Cost model that assigns a scalar cost to each e-node operation.
///
/// Generic IR operations that have no x86-64 encoding return `f64::INFINITY`.
/// Costs are based on Agner Fog's instruction tables for modern x86-64.
#[derive(Default)]
pub struct CostModel {
    /// Nodes `BLITZ_FORCE` makes extraction take whatever they cost.
    forced: Vec<(ClassId, String)>,
}

impl CostModel {
    pub fn new() -> Self {
        Self::default()
    }

    /// The model `func_name` is compiled under: this one, plus the choices
    /// `BLITZ_FORCE` names where `BLITZ_DEBUG_FN` admits the function.
    pub fn for_function(func_name: &str) -> Self {
        let forced = if crate::trace::fn_matches(func_name) {
            crate::trace::forced_nodes()
        } else {
            vec![]
        };
        Self { forced }
    }

    /// Whether `BLITZ_FORCE` names `node` as the choice for `class`.
    pub fn is_forced(&self, egraph: &EGraph, class: ClassId, node: &ENode) -> bool {
        self.forced
            .iter()
            .any(|(c, text)| *c == class && *text == super::dump::node_text(egraph, node))
    }

    /// Cost of getting a constant into a register with `mov r, imm32`.
    ///
    /// `Iconst` is priced at 0.0 because a constant that ends up in an
    /// instruction's immediate field costs nothing of its own. Whether it does
    /// is the consumer's question, not the constant's, which is why this is
    /// charged at the parent. See [`Self::operand_needs_register`].
    pub fn const_materialization(&self) -> f64 {
        CostTuple {
            latency: 1.0,
            throughput: 0.25,
            size: 7.0,
        }
        .weighted()
    }

    /// Whether an operand of `op` has to be a register, so a constant there is
    /// paid for at [`Self::const_materialization`] rather than being free.
    ///
    /// **Every machine op's operands do**, and that is a fact about how this
    /// e-graph represents immediates rather than about x86-64: an immediate
    /// rides on the *op* -- `X86AddI(i32)`, `X86ShlImm(u8)`, `X86CmpI { imm }`,
    /// `X86Lea4 { disp }` -- so an operand that is still a child class is one
    /// the encoding will read from a register. A constant there needs a `mov`
    /// to fill it, and the parent is the only node that knows.
    ///
    /// `PureOp::Addr` joins them because it lowers into a load or store's
    /// addressing mode, which encodes a displacement and never an immediate
    /// base or index. Every other `PureOp` is priced `INFINITY` and never
    /// extracted, so it cannot be a parent of anything.
    ///
    /// **This charges the same constant once per parent**, where a shared one
    /// is materialized once and read from its register. Overstating it is what
    /// makes the immediate forms win, and they do measure better -- but the
    /// exact credit is owed only to a constant with a single use, and the
    /// e-graph has no parents map to ask.
    pub fn operand_needs_register(op: &Op) -> bool {
        matches!(op, Op::Mach(_) | Op::Pure(PureOp::Addr { .. }))
    }

    /// Cost of the `i`th node of `class`: [`Self::cost`], which `BLITZ_STRESS` scales so
    /// that forms that seldom win are taken too.
    pub fn cost_in_class(&self, class: ClassId, i: usize, op: &Op) -> f64 {
        let cost = self.cost(op);
        match stress::choice(Part::Forms, u64::from(class.0) << 16 | i as u64) {
            Some(r) => cost * [1.0, 1.0, 0.1, 10.0][(r % 4) as usize],
            None => cost,
        }
    }

    /// Cost of a single node (not including children).
    ///
    /// Returns `f64::INFINITY` for generic IR ops that have no x86-64 encoding.
    #[expect(clippy::too_many_lines, reason = "an exhaustive table, one arm per op")]
    pub fn cost(&self, op: &Op) -> f64 {
        match op {
            // ── Constants: free (materialized as immediate or folded into insn) ──
            Op::Pure(PureOp::Iconst(..)) | Op::Pure(PureOp::Fconst(_, _)) => 0.0,

            // ── Function parameters: free (value lives in an ABI register on entry) ──
            Op::Pure(PureOp::Param(..)) => 0.0,

            // ── Stack slot address: free (LEA emitted during lowering) ───────────
            Op::Pseudo(PseudoOp::StackAddr(..)) => 0.0,

            // ── Global variable address: free (LEA [RIP+disp32] emitted during lowering) ──
            Op::Pseudo(PseudoOp::GlobalAddr(..) | PseudoOp::ThreadLocalAddr(..)) => 0.0,

            // ── Block parameters: free (value comes from predecessor block) ──────────
            Op::Pure(PureOp::BlockParam(..)) => 0.0,

            // ── Load result placeholder: free (instruction emitted by effectful lowering) ──
            Op::Pseudo(PseudoOp::LoadResult(_, _)) => 0.0,

            // ── Call result placeholder: free (result captured after CallDirect) ──
            Op::Pseudo(
                PseudoOp::CallResult(..) | PseudoOp::SecondResult(..) | PseudoOp::SyncResult(..),
            ) => 0.0,

            // ── Addr: inlined into load/store, no separate instruction ───────────
            Op::Pure(PureOp::Addr { .. }) => 0.0,

            // ── Projections: no separate instruction ─────────────────────────────
            Op::Pure(PureOp::Proj0) | Op::Pure(PureOp::Proj1) => 0.0,

            // ── x86-64 ALU: latency=1, throughput=0.25, size=3 ──────────────────
            Op::Mach(MachOp::X86Adc)
            | Op::Mach(MachOp::X86Sbb)
            | Op::Mach(MachOp::X86Add)
            | Op::Mach(MachOp::X86Sub)
            | Op::Mach(MachOp::X86And)
            | Op::Mach(MachOp::X86Or)
            | Op::Mach(MachOp::X86Xor) => CostTuple {
                latency: 1.0,
                throughput: 0.25,
                size: 3.0,
            }
            .weighted(),

            // ── x86-64 immediate-form ALU ────────────────────────────────────────
            //
            // `size` is the true encoding -- three bytes, six -- less the
            // register form's own `3.0`, so an immediate form is credited the
            // difference twice: once here and once as the `mov r, imm32` that
            // `operand_needs_register` charges the register form for its
            // `Iconst` operand. Removing the credit here leaves the model
            // truthful and is worth nothing: 11 of 1004 rows move, `-0.6%`
            // instructions on `lit`, `-2.6%` on `bench`, `-1.5%` on `live`,
            // `+0.1%` on `fuzz`.
            //
            // What it does cost is the single-bit forms below. On honest sizes
            // `or r, imm32` beats `bts r, imm8` under `Balanced`, and correctly
            // so -- Skylake's reciprocal throughput is 0.25 against 0.5, which
            // at `size * 0.1` outweighs the two bytes. A wash in aggregate that
            // gives up an x86-64 form for a generic one is the wrong trade, so
            // the relative pricing stays.
            Op::Mach(MachOp::X86AdcI(imm))
            | Op::Mach(MachOp::X86SbbI(imm))
            | Op::Mach(MachOp::X86AddI(imm))
            | Op::Mach(MachOp::X86SubI(imm))
            | Op::Mach(MachOp::X86AndI(imm))
            | Op::Mach(MachOp::X86OrI(imm))
            | Op::Mach(MachOp::X86XorI(imm)) => CostTuple {
                latency: 1.0,
                throughput: 0.25,
                size: if (-128..=127).contains(imm) { 1.0 } else { 4.0 },
            }
            .weighted(),

            // ── x86-64 shifts (variable count via CL): latency=1, throughput=0.5, size=3 ──
            Op::Mach(
                MachOp::X86Shl
                | MachOp::X86Sar
                | MachOp::X86Shr
                | MachOp::X86Rol
                | MachOp::X86Bswap,
            ) => CostTuple {
                latency: 1.0,
                throughput: 0.5,
                size: 3.0,
            }
            .weighted(),

            // ── x86-64 immediate-form shifts: slightly cheaper (no CL constraint) ─
            Op::Mach(MachOp::X86ShlImm(_))
            | Op::Mach(MachOp::X86ShrImm(_))
            | Op::Mach(MachOp::X86SarImm(_))
            | Op::Mach(MachOp::X86Neg)
            | Op::Mach(MachOp::X86RolImm(_)) => {
                CostTuple {
                    latency: 1.0,
                    throughput: 0.5,
                    size: 3.0, // same encoding size as CL form
                }
                .weighted()
                    * 0.9
            } // small discount to prefer imm form when available

            // ── x86-64 double shift ──────────────────────────────────────────
            //
            // One instruction, but a multi-uop one: latency 3 and reciprocal
            // throughput 1 are Skylake's numbers for `shld r,r,imm8`, which is
            // no faster than the shift pair it replaces (those run in parallel,
            // then the `or`). What it wins is four bytes against eight and one
            // read of each operand instead of a destructive copy of both, so it
            // is priced to win under `Balanced` and to lose under `Latency`.
            Op::Mach(MachOp::X86ShldImm(_)) => CostTuple {
                latency: 3.0,
                throughput: 1.0,
                size: 4.0,
            }
            .weighted(),

            // ── x86-64 single-bit ops ────────────────────────────────────────
            //
            // Skylake's `bts r,r` is latency 1 and reciprocal throughput 0.5, and
            // four bytes of encoding. It is priced as one instruction against the
            // three the shift form needs, and it takes the bit index from any
            // register rather than CL.
            Op::Mach(MachOp::X86Bts) | Op::Mach(MachOp::X86Btr) | Op::Mach(MachOp::X86Btc) => {
                CostTuple {
                    latency: 1.0,
                    throughput: 0.5,
                    size: 4.0,
                }
                .weighted()
            }

            // The constant-index forms are priced against the register form they
            // replace, as the immediate-form ALU is, and `0.0` is that
            // difference clamped: `bts r, imm8` is four bytes where the
            // register form is a `mov r, imm32` and an `or` -- eight, or
            // thirteen for a 64-bit mask.
            //
            // Four is what this should read on its own encoding, and it loses
            // there: `or r, imm32` is one `size` step worse and one throughput
            // step better, and `Balanced` weights throughput ten times as
            // heavily. The register form it is priced against no longer exists
            // by then, because the `imm32` ALU form takes it first.
            Op::Mach(MachOp::X86BtsI(_))
            | Op::Mach(MachOp::X86BtrI(_))
            | Op::Mach(MachOp::X86BtcI(_)) => CostTuple {
                latency: 1.0,
                throughput: 0.5,
                size: 0.0,
            }
            .weighted(),

            // ── x86 flag-only compare with immediate: no register output; slightly
            //    cheaper than Proj1(X86Sub) since we don't pay for the sub's
            //    dst register write. imm=0 lowers to `test r, r` (2 bytes, even
            //    cheaper). imm!=0 lowers to `cmp r, imm8/imm32`.
            Op::Mach(MachOp::X86Test { .. }) => {
                CostTuple {
                    latency: 1.0,
                    throughput: 0.25,
                    size: 2.0,
                }
                .weighted()
                    * 0.9
            }
            Op::Mach(MachOp::X86CmpI { imm, .. } | MachOp::X86TestI { imm, .. }) => {
                let size = if *imm == 0 {
                    2.0
                } else if (-128..=127).contains(imm) {
                    3.0
                } else {
                    6.0
                };
                CostTuple {
                    latency: 1.0,
                    throughput: 0.25,
                    size,
                }
                .weighted()
                    * 0.9
            } // discount so extraction prefers it over Proj1(X86Sub) when possible

            // ── A table entry: a load that finds its line in L1 ───────────────────
            Op::Mach(MachOp::X86Lookup(_)) => CostTuple {
                latency: 4.0,
                throughput: 0.5,
                size: 4.0,
            }
            .weighted(),

            // ── LEA variants ─────────────────────────────────────────────────────
            Op::Mach(MachOp::X86Lea2) => CostTuple {
                latency: 1.0,
                throughput: 0.5,
                size: 4.0,
            }
            .weighted(),
            Op::Mach(MachOp::X86Lea3 { .. }) => CostTuple {
                latency: 1.0,
                throughput: 0.5,
                size: 5.0,
            }
            .weighted(),
            Op::Mach(MachOp::X86Lea4 { .. }) => CostTuple {
                latency: 1.0,
                throughput: 0.5,
                size: 7.0,
            }
            .weighted(),

            // ── X86Idiv / X86Div: latency=35, throughput=21, size=5 (64-bit div) ──
            Op::Mach(MachOp::X86Idiv(..)) | Op::Mach(MachOp::X86Div(..)) => CostTuple {
                latency: 35.0,
                throughput: 21.0,
                size: 5.0,
            }
            .weighted(),

            // ── The high half of a wide multiply is ready a cycle after the low one ──
            Op::Mach(MachOp::X86MulWide { .. }) => CostTuple {
                latency: 4.0,
                throughput: 1.0,
                size: 3.0,
            }
            .weighted(),

            // ── X86Imul3: latency=3, throughput=1.0, size=4 ──────────────────────
            Op::Mach(MachOp::X86Imul3) => CostTuple {
                latency: 3.0,
                throughput: 1.0,
                size: 4.0,
            }
            .weighted(),

            // `imul dst, src, imm` is the same multiply on the same ports, and
            // it is priced against the register form as the ALU immediates are:
            // three bytes for the `imm8` encoding and six for `imm32`, less the
            // register form's own 4.0. It saves more than they do, because it is
            // the one immediate form that is *not* two-address -- the register
            // form needs a `mov dst, a` before the multiply as well as the
            // `mov r, imm32` that `operand_needs_register` charges it.
            // A shift by any register is worth more than its five bytes: no `mov` to CL and no
            // copy of what it shifts.
            Op::Mach(MachOp::X86Bits(op)) => CostTuple {
                latency: 1.0,
                throughput: 0.5,
                size: if op.is_shift() { 2.5 } else { 5.0 },
            }
            .weighted(),
            // Zen runs `bsr` as eight micro-operations.
            Op::Mach(MachOp::X86BitScan(end)) => {
                let (latency, throughput) = match end {
                    BitEnd::Low => (2.0, 0.5),
                    BitEnd::High => (4.0, 4.0),
                };
                CostTuple {
                    latency,
                    throughput,
                    size: 0.0,
                }
                .weighted()
            }

            Op::Mach(MachOp::X86ImulI(imm)) => CostTuple {
                latency: 3.0,
                throughput: 1.0,
                size: if (-128..=127).contains(imm) { 0.0 } else { 2.0 },
            }
            .weighted(),

            // ── X86Cmov: latency=1, throughput=0.5, size=4 ───────────────────────
            Op::Mach(MachOp::X86Cmov(_)) => CostTuple {
                latency: 1.0,
                throughput: 0.5,
                size: 4.0,
            }
            .weighted(),

            // ── X86Setcc: latency=1, throughput=0.5, size=3 ──────────────────────
            Op::Mach(MachOp::X86Setcc(_)) => CostTuple {
                latency: 1.0,
                throughput: 0.5,
                size: 3.0,
            }
            .weighted(),

            // ── X86SbbSelf: latency=1, throughput=0.33, size=2 ───────────────────
            Op::Mach(MachOp::X86SbbSelf(_)) => CostTuple {
                latency: 1.0,
                throughput: 0.33,
                size: 2.0,
            }
            .weighted(),

            // ── x86 FP ops SSE2 double (sd) ───────────────────────────────────────
            Op::Mach(MachOp::X86Addsd) | Op::Mach(MachOp::X86Subsd) => CostTuple {
                latency: 3.0,
                throughput: 0.5,
                size: 4.0,
            }
            .weighted(),
            Op::Mach(MachOp::X86Mulsd) => CostTuple {
                latency: 5.0,
                throughput: 0.5,
                size: 4.0,
            }
            .weighted(),
            Op::Mach(MachOp::X86Divsd) | Op::Mach(MachOp::X86Sqrtsd) => CostTuple {
                latency: 13.0,
                throughput: 4.0,
                size: 4.0,
            }
            .weighted(),

            Op::Mach(MachOp::X86Sse(sse)) => {
                let (latency, throughput, size) = sse.cost();
                CostTuple {
                    latency,
                    throughput,
                    size,
                }
                .weighted()
            }

            // ── x86 FP ops SSE single (ss) ────────────────────────────────────────
            Op::Mach(MachOp::X86Addss) | Op::Mach(MachOp::X86Subss) => CostTuple {
                latency: 3.0,
                throughput: 0.5,
                size: 4.0,
            }
            .weighted(),
            Op::Mach(MachOp::X86Mulss) => CostTuple {
                latency: 5.0,
                throughput: 0.5,
                size: 4.0,
            }
            .weighted(),
            Op::Mach(MachOp::X86Divss) | Op::Mach(MachOp::X86Sqrtss) => CostTuple {
                latency: 13.0,
                throughput: 4.0,
                size: 4.0,
            }
            .weighted(),

            // ── x86 FP conversion ops ─────────────────────────────────────────────
            Op::Mach(MachOp::X86Cvtsi2sd(_)) | Op::Mach(MachOp::X86Cvtsi2ss(_)) => CostTuple {
                latency: 4.0,
                throughput: 1.0,
                size: 5.0,
            }
            .weighted(),
            Op::Mach(MachOp::X86Cvttsd2si(_)) | Op::Mach(MachOp::X86Cvttss2si(_)) => CostTuple {
                latency: 4.0,
                throughput: 1.0,
                size: 5.0,
            }
            .weighted(),
            Op::Mach(MachOp::X86Cvtsd2ss) | Op::Mach(MachOp::X86Cvtss2sd) => CostTuple {
                latency: 3.0,
                throughput: 1.0,
                size: 4.0,
            }
            .weighted(),

            // ── x86 FP comparison ops ─────────────────────────────────────────────
            Op::Mach(MachOp::X86Ucomisd)
            | Op::Mach(MachOp::X86Ucomiss)
            | Op::Mach(MachOp::X86UcomisdCc(_))
            | Op::Mach(MachOp::X86UcomissCc(_)) => CostTuple {
                latency: 3.0,
                throughput: 1.0,
                size: 4.0,
            }
            .weighted(),

            // ── X86Movzx from I32: `mov r32, r32`, two bytes to `movsxd`'s three,
            // and a move the renamer can eliminate where `movsxd` is an ALU op.
            // Priced at its encoding and no lower: a near-zero price makes the
            // class an attractor that extraction routes other subtrees through.
            Op::Mach(MachOp::X86Movzx {
                from: Type::I32, ..
            }) => CostTuple {
                latency: 1.0,
                throughput: 0.25,
                size: 2.0,
            }
            .weighted(),

            // ── X86Movsx/X86Movzx: latency=1, throughput=0.25, size=4 ────────────
            Op::Mach(MachOp::X86Movsx { .. }) | Op::Mach(MachOp::X86Movzx { .. }) => CostTuple {
                latency: 1.0,
                throughput: 0.25,
                size: 4.0,
            }
            .weighted(),

            // ── X86Trunc: free — upper bits are simply ignored on x86-64 ──────────
            Op::Mach(MachOp::X86Trunc { .. }) => 0.0,

            // ── X86Bitcast: one MOVQ instruction for cross-class, or free for same ─
            Op::Mach(MachOp::X86Bitcast { from, to }) => {
                if from.is_integer() == to.is_integer() {
                    // Same register class (int->int or float->float same size): just a copy.
                    0.0
                } else {
                    // Cross-class (int<->float): MOVQ instruction.
                    CostTuple {
                        latency: 1.0,
                        throughput: 0.33,
                        size: 5.0,
                    }
                    .weighted()
                }
            }

            // ── Generic IR ops: must be lowered before extraction ─────────────────
            //
            // One arm for the whole type, with no exceptions: `compile::lower`
            // rejects every pure op, so none may win extraction.
            Op::Pure(_) => f64::INFINITY,
            // Spill pseudo-ops are never costed by the e-graph.
            Op::Pseudo(PseudoOp::SpillStore(_))
            | Op::Pseudo(PseudoOp::SpillLoad(_))
            | Op::Pseudo(PseudoOp::XmmSpillStore(_))
            | Op::Pseudo(PseudoOp::XmmSpillLoad(_)) => {
                unreachable!("spill pseudo-ops are not part of the e-graph")
            }

            Op::Pseudo(PseudoOp::StoreBarrier)
            | Op::Pseudo(PseudoOp::SyncBarrier(_))
            | Op::Pseudo(PseudoOp::VoidCallBarrier(..))
            | Op::Pseudo(PseudoOp::TerminatorArgs(_))
            | Op::Pseudo(PseudoOp::BranchCond) => {
                unreachable!("barrier pseudo-ops are not part of the e-graph")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86add_balanced_is_finite() {
        let cm = CostModel::new();
        let c = cm.cost(&Op::Mach(MachOp::X86Add));
        assert!(c.is_finite(), "X86Add should have finite balanced cost");
    }

    #[test]
    fn add_is_infinite() {
        let cm = CostModel::new();
        assert_eq!(cm.cost(&Op::Pure(PureOp::Add)), f64::INFINITY);
    }

    #[test]
    fn iconst_is_free() {
        let cm = CostModel::new();
        assert_eq!(cm.cost(&Op::Pure(PureOp::Iconst(42, Type::I64))), 0.0);
    }

    #[test]
    fn addr_is_free() {
        let cm = CostModel::new();
        assert_eq!(cm.cost(&Op::Pure(PureOp::Addr { scale: 4, disp: 0 })), 0.0);
    }

    #[test]
    fn add_cheaper_than_lea2() {
        let cm = CostModel::new();
        let add_cost = cm.cost(&Op::Mach(MachOp::X86Add));
        let lea2_cost = cm.cost(&Op::Mach(MachOp::X86Lea2));
        // Same latency; add issues on more ports and is a byte shorter.
        assert!(add_cost < lea2_cost);
    }

    #[test]
    fn x86imul3_higher_latency_than_add() {
        let cm = CostModel::new();
        let add_cost = cm.cost(&Op::Mach(MachOp::X86Add));
        let imul_cost = cm.cost(&Op::Mach(MachOp::X86Imul3));
        assert!(
            imul_cost > add_cost,
            "imul3 latency=3 should exceed add latency=1"
        );
    }

    #[test]
    fn proj0_proj1_free() {
        let cm = CostModel::new();
        assert_eq!(cm.cost(&Op::Pure(PureOp::Proj0)), 0.0);
        assert_eq!(cm.cost(&Op::Pure(PureOp::Proj1)), 0.0);
    }

    #[test]
    fn select_is_infinite() {
        let cm = CostModel::new();
        assert_eq!(
            cm.cost(&Op::Pure(PureOp::Select(crate::ir::condcode::CondCode::Ne))),
            f64::INFINITY
        );
    }

    #[test]
    fn x86movsx_has_finite_cost() {
        let cm = CostModel::new();
        let cost = cm.cost(&Op::Mach(MachOp::X86Movsx {
            from: Type::I32,
            to: Type::I64,
        }));
        assert!(cost.is_finite(), "X86Movsx should have finite cost");
    }

    #[test]
    fn x86movzx_has_finite_cost() {
        let cm = CostModel::new();
        let cost = cm.cost(&Op::Mach(MachOp::X86Movzx {
            from: Type::I8,
            to: Type::I64,
        }));
        assert!(cost.is_finite(), "X86Movzx should have finite cost");
    }

    #[test]
    fn x86trunc_is_free() {
        let cm = CostModel::new();
        let cost = cm.cost(&Op::Mach(MachOp::X86Trunc {
            from: Type::I64,
            to: Type::I32,
        }));
        assert_eq!(cost, 0.0, "X86Trunc should be free");
    }

    #[test]
    fn sext_is_infinite() {
        let cm = CostModel::new();
        assert_eq!(
            cm.cost(&Op::Pure(PureOp::Sext(Type::I64))),
            f64::INFINITY,
            "generic Sext should have infinite cost"
        );
    }
}
