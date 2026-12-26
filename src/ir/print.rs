use crate::egraph::extract::{ClassVRegMap, ExtractionResult};
use crate::egraph::unionfind::UnionFind;
use crate::ir::call_conv::{ArgType, CallConv};
use crate::ir::effectful::{Callee, EffectfulOp};
use crate::ir::function::Function;
use crate::ir::op::{BitEnd, ClassId, MachOp, Op, PseudoOp, PureOp};
use crate::ir::types::Type;
use crate::schedule::scheduler::ScheduledInst;

/// Format a single Op variant as a human-readable string.
#[expect(clippy::too_many_lines, reason = "an exhaustive table, one arm per op")]
pub fn fmt_op(op: &Op) -> String {
    match op {
        // Arithmetic
        Op::Pure(PureOp::Add) => "add".into(),
        Op::Pure(PureOp::Sub) => "sub".into(),
        Op::Pure(PureOp::Mul) => "mul".into(),
        Op::Pure(PureOp::UDiv) => "udiv".into(),
        Op::Pure(PureOp::SDiv) => "sdiv".into(),
        Op::Pure(PureOp::URem) => "urem".into(),
        Op::Pure(PureOp::SRem) => "srem".into(),

        // Bitwise
        Op::Pure(PureOp::And) => "and".into(),
        Op::Pure(PureOp::Or) => "or".into(),
        Op::Pure(PureOp::Xor) => "xor".into(),
        Op::Pure(PureOp::Shl) => "shl".into(),
        Op::Pure(PureOp::Shr) => "shr".into(),
        Op::Pure(PureOp::Sar) => "sar".into(),

        // Conversion
        Op::Pure(PureOp::Sext(ty)) => format!("sext({ty:?})"),
        Op::Pure(PureOp::Zext(ty)) => format!("zext({ty:?})"),
        Op::Pure(PureOp::Trunc(ty)) => format!("trunc({ty:?})"),
        Op::Pure(PureOp::Bitcast(ty)) => format!("bitcast({ty:?})"),

        // Constants
        Op::Pure(PureOp::Iconst(val, ty)) => format!("iconst({val}, {ty:?})"),
        Op::Pure(PureOp::Fconst(bits, ty)) => format!("fconst(0x{bits:x}, {ty:?})"),

        // Parameters
        Op::Pure(PureOp::Param(idx, ty)) => format!("param({idx}, {ty:?})"),
        Op::Pure(PureOp::BlockParam(bid, pidx, ty)) => {
            format!("block_param(b{bid}, {pidx}, {ty:?})")
        }

        // Comparison
        Op::Pure(PureOp::Icmp(cc)) => format!("icmp({cc:?})"),
        Op::Pure(PureOp::Fcmp(cc)) => format!("fcmp({cc:?})"),

        // Float/int conversions
        Op::Pure(PureOp::IntToFloat(ty)) => format!("int_to_float({ty:?})"),
        Op::Pure(PureOp::FloatToInt(ty)) => format!("float_to_int({ty:?})"),
        Op::Pure(PureOp::FloatExt) => "float_ext".into(),
        Op::Pure(PureOp::FloatTrunc) => "float_trunc".into(),

        // FP ops
        Op::Pure(PureOp::Fadd) => "fadd".into(),
        Op::Pure(PureOp::Fsub) => "fsub".into(),
        Op::Pure(PureOp::Fmul) => "fmul".into(),
        Op::Pure(PureOp::Fdiv) => "fdiv".into(),
        Op::Pure(PureOp::Fsqrt) => "fsqrt".into(),

        // Select
        Op::Pure(PureOp::Select(cc)) => format!("select({cc:?})"),

        Op::Pure(PureOp::Lookup(table)) => format!("lookup({})", table.symbol()),
        Op::Mach(MachOp::X86Lookup(table)) => format!("x86_lookup({})", table.symbol()),

        // Projections
        Op::Pure(PureOp::Proj0) => "proj0".into(),
        Op::Pure(PureOp::Proj1) => "proj1".into(),

        // x86 ALU
        Op::Mach(MachOp::X86Add) => "x86_add".into(),
        Op::Mach(MachOp::X86Sub) => "x86_sub".into(),
        Op::Mach(MachOp::X86And) => "x86_and".into(),
        Op::Mach(MachOp::X86Or) => "x86_or".into(),
        Op::Mach(MachOp::X86Xor) => "x86_xor".into(),
        Op::Mach(MachOp::X86Shl) => "x86_shl".into(),
        Op::Mach(MachOp::X86Sar) => "x86_sar".into(),
        Op::Mach(MachOp::X86Shr) => "x86_shr".into(),

        // x86 immediate shifts
        Op::Mach(MachOp::X86AddI(n)) => format!("x86_add_imm({n})"),
        Op::Pure(PureOp::BitScan(BitEnd::Low)) => "lowest_bit".into(),
        Op::Pure(PureOp::BitScan(BitEnd::High)) => "highest_bit".into(),
        Op::Mach(MachOp::X86BitScan(BitEnd::Low)) => "x86_tzcnt".into(),
        Op::Mach(MachOp::X86BitScan(BitEnd::High)) => "x86_bsr".into(),
        Op::Mach(MachOp::X86ImulI(n)) => format!("x86_imul_imm({n})"),
        Op::Mach(MachOp::X86SubI(n)) => format!("x86_sub_imm({n})"),
        Op::Mach(MachOp::X86AndI(n)) => format!("x86_and_imm({n})"),
        Op::Mach(MachOp::X86OrI(n)) => format!("x86_or_imm({n})"),
        Op::Mach(MachOp::X86XorI(n)) => format!("x86_xor_imm({n})"),
        Op::Mach(MachOp::X86ShlImm(n)) => format!("x86_shl_imm({n})"),
        Op::Mach(MachOp::X86ShrImm(n)) => format!("x86_shr_imm({n})"),
        Op::Mach(MachOp::X86SarImm(n)) => format!("x86_sar_imm({n})"),
        Op::Mach(MachOp::X86Neg) => "x86_neg".to_string(),
        Op::Mach(MachOp::X86RolImm(n)) => format!("x86_rol_imm({n})"),
        Op::Mach(MachOp::X86ShldImm(n)) => format!("x86_shld_imm({n})"),
        Op::Mach(MachOp::X86Bts) => "x86_bts".to_string(),
        Op::Mach(MachOp::X86Btr) => "x86_btr".to_string(),
        Op::Mach(MachOp::X86Btc) => "x86_btc".to_string(),
        Op::Mach(MachOp::X86BtsI(n)) => format!("x86_bts_imm({n})"),
        Op::Mach(MachOp::X86BtrI(n)) => format!("x86_btr_imm({n})"),
        Op::Mach(MachOp::X86BtcI(n)) => format!("x86_btc_imm({n})"),

        // x86 flag-only compare with immediate
        Op::Mach(MachOp::X86CmpI { imm, ty }) => format!("x86_cmp_imm({imm}, {ty:?})"),
        Op::Mach(MachOp::X86Test { ty }) => format!("x86_test({ty:?})"),
        Op::Mach(MachOp::X86TestI { imm, ty }) => format!("x86_test_imm({imm}, {ty:?})"),

        // x86 LEA
        Op::Mach(MachOp::X86Lea2) => "x86_lea2".into(),
        Op::Mach(MachOp::X86Lea3 { scale }) => format!("x86_lea3(scale={scale})"),
        Op::Mach(MachOp::X86Lea4 { scale, disp }) => {
            format!("x86_lea4(scale={scale}, disp={disp})")
        }

        // x86 multiply/divide
        Op::Mach(MachOp::X86Imul3) => "x86_imul3".into(),
        Op::Mach(MachOp::X86Idiv(..)) => "x86_idiv".into(),
        Op::Mach(MachOp::X86Div(..)) => "x86_div".into(),
        Op::Mach(MachOp::X86MulWide { signed: true }) => "x86_imul_wide".into(),
        Op::Mach(MachOp::X86MulWide { signed: false }) => "x86_mul_wide".into(),
        Op::Pure(PureOp::MulLow { signed: true }) => "smullow".into(),
        Op::Pure(PureOp::MulLow { signed: false }) => "umullow".into(),
        Op::Pure(PureOp::CountOnes) => "count_ones".into(),
        Op::Mach(MachOp::X86Bits(op)) => format!("x86_{}", op.name()),
        Op::Pure(PureOp::ByteSwap) => "bswap".into(),
        Op::Pure(PureOp::Rotl) => "rotl".into(),
        Op::Pure(PureOp::ArithFlags(op)) => format!("flags_of({op:?})"),
        Op::Pure(PureOp::AddCarry) => "add_carry".into(),
        Op::Pure(PureOp::SubBorrow) => "sub_borrow".into(),
        Op::Mach(MachOp::X86Rol) => "x86_rol".into(),
        Op::Mach(MachOp::X86Bswap) => "x86_bswap".into(),
        Op::Mach(MachOp::X86Adc) => "x86_adc".into(),
        Op::Mach(MachOp::X86Sbb) => "x86_sbb".into(),
        Op::Mach(MachOp::X86AdcI(n)) => format!("x86_adc_imm({n})"),
        Op::Mach(MachOp::X86SbbI(n)) => format!("x86_sbb_imm({n})"),
        Op::Pure(PureOp::MulHi { signed: true }) => "smulhi".into(),
        Op::Pure(PureOp::MulHi { signed: false }) => "umulhi".into(),

        // x86 conditional ops
        Op::Mach(MachOp::X86Cmov(cc)) => format!("x86_cmov({cc:?})"),
        Op::Mach(MachOp::X86Setcc(cc)) => format!("x86_setcc({cc:?})"),
        Op::Mach(MachOp::X86SbbSelf(ty)) => format!("x86_sbb_self({ty:?})"),

        // Addressing
        Op::Pure(PureOp::Addr { scale, disp }) => format!("addr(scale={scale}, disp={disp})"),

        // Load/Call result placeholders
        Op::Pseudo(PseudoOp::LoadResult(id, ty)) => format!("load_result({id}, {ty:?})"),
        Op::Pseudo(PseudoOp::SyncResult(id, op, ty)) => {
            format!("sync_result({id}, {op:?}, {ty:?})")
        }
        Op::Pseudo(PseudoOp::CallResult(id, ty, conv)) => {
            format!("call_result({id}, {ty:?}{})", conv_name(*conv, ", "))
        }

        Op::Pseudo(PseudoOp::SecondResult(id, ty, reg)) => {
            format!("second_result({id}, {ty:?}, {reg:?})")
        }

        // x86 FP double
        Op::Mach(MachOp::X86Addsd) => "x86_addsd".into(),
        Op::Mach(MachOp::X86Subsd) => "x86_subsd".into(),
        Op::Mach(MachOp::X86Mulsd) => "x86_mulsd".into(),
        Op::Mach(MachOp::X86Divsd) => "x86_divsd".into(),
        Op::Mach(MachOp::X86Sqrtsd) => "x86_sqrtsd".into(),
        Op::Mach(MachOp::X86Sse(sse)) => sse.name(),
        Op::Pure(PureOp::Vec(v)) => v.to_string(),

        // x86 FP single
        Op::Mach(MachOp::X86Addss) => "x86_addss".into(),
        Op::Mach(MachOp::X86Subss) => "x86_subss".into(),
        Op::Mach(MachOp::X86Mulss) => "x86_mulss".into(),
        Op::Mach(MachOp::X86Divss) => "x86_divss".into(),
        Op::Mach(MachOp::X86Sqrtss) => "x86_sqrtss".into(),

        // x86 FP conversion
        Op::Mach(MachOp::X86Cvtsi2sd(ty)) => format!("x86_cvtsi2sd({ty:?})"),
        Op::Mach(MachOp::X86Cvtsi2ss(ty)) => format!("x86_cvtsi2ss({ty:?})"),
        Op::Mach(MachOp::X86Cvttsd2si(ty)) => format!("x86_cvttsd2si({ty:?})"),
        Op::Mach(MachOp::X86Cvttss2si(ty)) => format!("x86_cvttss2si({ty:?})"),
        Op::Mach(MachOp::X86Cvtsd2ss) => "x86_cvtsd2ss".into(),
        Op::Mach(MachOp::X86Cvtss2sd) => "x86_cvtss2sd".into(),

        // x86 FP comparison
        Op::Mach(MachOp::X86Ucomisd) => "x86_ucomisd".into(),
        Op::Mach(MachOp::X86UcomisdCc(cc)) => format!("x86_ucomisd_cc({cc:?})"),
        Op::Mach(MachOp::X86UcomissCc(cc)) => format!("x86_ucomiss_cc({cc:?})"),
        Op::Mach(MachOp::X86Ucomiss) => "x86_ucomiss".into(),

        // Stack address
        Op::Pseudo(PseudoOp::StackAddr(slot)) => format!("stack_addr({slot})"),

        // Global address
        Op::Pseudo(PseudoOp::GlobalAddr(name, _)) => format!("global_addr(\"{}\")", name),
        Op::Pseudo(PseudoOp::ThreadLocalAddr(name, _)) => format!("thread_local_addr(\"{name}\")"),

        // x86 conversion ops
        Op::Mach(MachOp::X86Movsx { from, to }) => format!("x86_movsx({from:?} -> {to:?})"),
        Op::Mach(MachOp::X86Movzx { from, to }) => format!("x86_movzx({from:?} -> {to:?})"),
        Op::Mach(MachOp::X86Trunc { from, to }) => format!("x86_trunc({from:?} -> {to:?})"),
        Op::Mach(MachOp::X86Bitcast { from, to }) => format!("x86_bitcast({from:?} -> {to:?})"),

        // Spill ops
        Op::Pseudo(PseudoOp::SpillStore(s)) => format!("spill_store({s})"),
        Op::Pseudo(PseudoOp::SpillLoad(s)) => format!("spill_load({s})"),
        Op::Pseudo(PseudoOp::XmmSpillStore(s)) => format!("xmm_spill_store({s})"),
        Op::Pseudo(PseudoOp::XmmSpillLoad(s)) => format!("xmm_spill_load({s})"),

        // Barrier pseudo-ops
        Op::Pseudo(PseudoOp::SyncBarrier(op)) => format!("sync_barrier({op:?})"),
        Op::Pseudo(PseudoOp::StoreBarrier) => "store_barrier".into(),
        Op::Pseudo(PseudoOp::TerminatorArgs(_)) => "terminator_args".into(),
        Op::Pseudo(PseudoOp::BranchCond) => "branch_cond".into(),
        Op::Pseudo(PseudoOp::VoidCallBarrier(conv)) => {
            format!("void_call_barrier{}", conv_name(*conv, " "))
        }
    }
}

/// Data for a group of pure ops followed by an optional effectful op.
pub struct PrintableGroup {
    pub pure_ops: Vec<ScheduledInst>,
    pub barrier: Option<EffectfulOp>,
}

/// Data for a printable block.
pub struct PrintableBlock {
    pub id: u32,
    pub param_types: Vec<Type>,
    pub groups: Vec<PrintableGroup>,
    pub terminator: EffectfulOp,
}

/// How to write the value an effectful op names by its class.
pub struct ValueNames<'a> {
    pub class_to_vreg: &'a ClassVRegMap,
    pub extraction: &'a ExtractionResult,
    pub unionfind: &'a UnionFind,
}

impl ValueNames<'_> {
    /// The value's VReg, or its expression where it has none, as an address folded
    /// into the instruction that uses it does.
    fn name(&self, class: ClassId) -> String {
        let canon = self.unionfind.find_immutable(class);
        if let Some(vreg) = self.class_to_vreg.lookup_any(canon) {
            return format!("v{}", vreg.0);
        }
        let Some(node) = self.extraction.choices.get(&canon) else {
            return format!("?{}", class.0);
        };
        let children: Vec<ClassId> = node
            .children
            .iter()
            .copied()
            .filter(|&child| child != ClassId::NONE)
            .collect();
        if children.is_empty() {
            return fmt_op(&node.op);
        }
        format!("{}({})", fmt_op(&node.op), self.list(children))
    }

    fn list(&self, classes: impl IntoIterator<Item = ClassId>) -> String {
        let names: Vec<String> = classes.into_iter().map(|c| self.name(c)).collect();
        names.join(", ")
    }
}

/// Formats an effectful op for printing.
fn fmt_effectful(op: &EffectfulOp, names: &ValueNames) -> String {
    match op {
        EffectfulOp::Load {
            addr,
            ty,
            result,
            within,
            ..
        } => {
            let object = within.map_or(String::new(), |w| {
                format!(" (byte {} of {})", w.offset, w.size)
            });
            format!(
                "load {ty:?} {} -> {}{object}",
                names.name(addr.class()),
                names.name(result.class())
            )
        }
        EffectfulOp::Store { addr, val, ty, .. } => format!(
            "store {ty:?} {}, {}",
            names.name(addr.class()),
            names.name(val.class())
        ),
        EffectfulOp::Sync {
            op,
            args,
            ty,
            result,
            ..
        } => format!(
            "sync {op:?} {ty:?} ({}) -> [{}]",
            names.list(args.iter().map(|a| a.class())),
            names.list(result.iter().map(|r| r.class()))
        ),
        EffectfulOp::Call {
            callee,
            args,
            results,
            conv,
            must_tail,
            ..
        } => format!(
            "{}call{} {}({}) -> [{}]",
            if *must_tail { "tail " } else { "" },
            conv_name(*conv, " "),
            match callee {
                Callee::Symbol(name) => name.clone(),
                Callee::Value(address) => format!("*{}", names.name(address.class())),
                Callee::ThreadLocal(name) => format!("thread_local({name})"),
            },
            names.list(args.iter().map(|a| a.class())),
            names.list(results.iter().map(|r| r.class()))
        ),
        EffectfulOp::Branch {
            cond,
            cc,
            bb_true,
            bb_false,
            true_args,
            false_args,
            ..
        } => format!(
            "branch {cc:?} {} block{bb_true}({}) block{bb_false}({})",
            names.name(cond.class()),
            names.list(true_args.class_ids()),
            names.list(false_args.class_ids())
        ),
        EffectfulOp::Jump { target, args } => {
            format!("jump block{target}({})", names.list(args.class_ids()))
        }
        EffectfulOp::Switch { index, targets, .. } => {
            let targets: Vec<String> = targets.iter().map(|t| format!("block{t}")).collect();
            format!(
                "switch {} [{}]",
                names.name(index.class()),
                targets.join(", ")
            )
        }
        EffectfulOp::Ret { vals, .. } if vals.is_empty() => "ret".into(),
        EffectfulOp::Ret { vals, .. } => {
            let vals: Vec<String> = vals.iter().map(|val| names.name(val.class())).collect();
            format!("ret {}", vals.join(", "))
        }
    }
}

fn arg_type_name(arg: &ArgType) -> String {
    match arg {
        ArgType::Value(ty) => format!("{ty:?}"),
        ArgType::Copy { bytes } => format!("copy of {bytes} bytes"),
    }
}

/// Names a convention that is not the usual one, after `before`.
fn conv_name(conv: CallConv, before: &str) -> String {
    match conv {
        CallConv::SysV => String::new(),
        CallConv::Win64 => format!("{before}win64"),
        CallConv::Interrupt { error_code: false } => format!("{before}interrupt"),
        CallConv::Interrupt { error_code: true } => format!("{before}interrupt_with_error"),
    }
}

/// Print the complete IR for a function given pre-computed printable blocks.
pub fn print_function_ir(func: &Function, blocks: &[PrintableBlock], names: &ValueNames) -> String {
    let param_types_str: Vec<String> = func.param_types.iter().map(arg_type_name).collect();
    let mut out = format!(
        "function {}({}){}:\n",
        func.name,
        param_types_str.join(", "),
        conv_name(func.conv, " ")
    );

    for block in blocks {
        // Block header with parameters
        let param_strs: Vec<String> = block
            .param_types
            .iter()
            .enumerate()
            .map(|(i, t)| format!("p{i}: {t:?}"))
            .collect();
        if param_strs.is_empty() {
            out.push_str(&format!("  block{}:\n", block.id));
        } else {
            out.push_str(&format!(
                "  block{}({}):\n",
                block.id,
                param_strs.join(", ")
            ));
        }

        // Print groups: pure ops, then barrier
        for (k, group) in block.groups.iter().enumerate() {
            // Pure ops (skip barrier pseudo-ops)
            for inst in &group.pure_ops {
                if inst.op.has_no_result() && !inst.op.is_spill_store() {
                    continue;
                }
                let op_text = fmt_op(&inst.op);
                let operand_strs: Vec<String> =
                    inst.operands.iter().map(|v| format!("v{}", v.0)).collect();
                if operand_strs.is_empty() {
                    out.push_str(&format!("    v{} = {}\n", inst.dst.0, op_text));
                } else {
                    out.push_str(&format!(
                        "    v{} = {}({})\n",
                        inst.dst.0,
                        op_text,
                        operand_strs.join(", ")
                    ));
                }
            }
            // Effectful op (barrier)
            if let Some(ref barrier) = group.barrier {
                out.push_str(&format!(
                    "    ; effectful op {k}\n    {}\n",
                    fmt_effectful(barrier, names)
                ));
            }
        }

        // Terminator
        out.push_str(&format!(
            "    ; terminator\n    {}\n",
            fmt_effectful(&block.terminator, names)
        ));
    }

    out
}
