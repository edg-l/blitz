use smallvec::{SmallVec, smallvec};

use crate::egraph::egraph::{EGraph, NodeSnap};
use crate::egraph::enode::ENode;
use crate::egraph::rewrite::{Equivalents, NodeRule};
use crate::ir::condcode::CondCode;
use crate::ir::op::{Arith, BitEnd, BitInst, ClassId, MachOp, Op, PureOp};
use crate::ir::types::Type;

/// Every isel rule, in the order a round runs them.
pub(crate) const RULES: &[(&str, NodeRule)] = &[
    ("alu", alu),
    ("shift", shift),
    ("shift_imm", shift_imm),
    ("funnel_shift", funnel_shift),
    ("bit", bit),
    ("alu_imm", alu_imm),
    ("select", select),
    ("carry_mask", carry_mask),
    ("icmp", icmp),
    ("fcmp", fcmp),
    ("sext_zext_trunc", sext_zext_trunc),
    ("bitcast", bitcast),
    ("fp", fp),
    ("conv", conv),
    ("div", div),
    ("lookup", lookup),
    ("multiply_high", multiply_high),
    ("arith_flags", arith_flags),
    ("carry", carry),
    ("byte_swap", byte_swap),
    ("rotate", rotate),
    ("rotate_of_shifts", rotate_of_shifts),
    ("bit_scan", bit_scan),
    ("count_ones", count_ones),
    ("bit_inst", bit_inst),
    ("shift_by_any", shift_by_any),
    ("vector", super::vector::isel),
];

/// BitScan(x) -> Proj0(X86BitScan(x))
fn bit_scan(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::BitScan(end)) = snap.op else {
        return smallvec![];
    };
    let scan = egraph.add_op(MachOp::X86BitScan(end), &snap.children);
    let mut equal = smallvec![egraph.add_op(PureOp::Proj0, &[scan])];
    if end == BitEnd::High
        && let Some(ty) = infer_class_type(egraph, snap.children[0])
        && let Some(above) = offered(egraph, BitInst::Lzcnt, &snap.children)
    {
        let last = i64::from(ty.bit_width()) - 1;
        let last = egraph.add_op(PureOp::Iconst(last, ty), &[]);
        equal.push(egraph.add_op(PureOp::Xor, &[above, last]));
    }
    equal
}

/// `op` of `children`, if the processor has it for their width.
fn offered(egraph: &mut EGraph, op: BitInst, children: &[ClassId]) -> Option<ClassId> {
    let has_form = op.is_in(egraph.features)
        && matches!(
            infer_class_type(egraph, children[0]),
            Some(Type::I32 | Type::I64)
        );
    has_form.then(|| egraph.add_op(MachOp::X86Bits(op), children))
}

/// CountOnes(x) -> X86Bits(Popcnt)(x), and the value it is of a constant. A processor without
/// it has none left by now.
fn count_ones(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.op != Op::Pure(PureOp::CountOnes) {
        return smallvec![];
    }
    if let Some((value, ty)) = egraph.get_constant(snap.children[0]) {
        let count = match ty {
            Type::I32 => (value as i32).count_ones(),
            _ => value.count_ones(),
        };
        return smallvec![egraph.add_op(PureOp::Iconst(count.into(), ty), &[])];
    }
    offered(egraph, BitInst::Popcnt, &snap.children)
        .into_iter()
        .collect()
}

/// The instructions of BMI1, in either order of the operands:
///
/// - `And(x, x - 1)`  -> `Blsr(x)`
/// - `And(x, -x)`     -> `Blsi(x)`
/// - `Xor(x, x - 1)`  -> `Blsmsk(x)`
/// - `And(x, !y)`     -> `Andn(y, x)`
fn bit_inst(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let is_and = match snap.op {
        Op::Pure(PureOp::And) => true,
        Op::Pure(PureOp::Xor) => false,
        _ => return smallvec![],
    };
    if !egraph.features.bmi1 {
        return smallvec![];
    }
    let canon = |c| egraph.unionfind.find_immutable(c);
    let is = |c, value| egraph.get_constant(c).is_some_and(|(v, _)| v == value);
    let mut found: SmallVec<[(BitInst, SmallVec<[ClassId; 2]>); 2]> = smallvec![];
    let (a, b) = (canon(snap.children[0]), canon(snap.children[1]));
    for (x, other) in [(a, b), (b, a)] {
        for node in &egraph.class(other).nodes {
            let (Op::Pure(op), &[l, r]) = (&node.op, &node.children[..]) else {
                continue;
            };
            let (l, r) = (canon(l), canon(r));
            let one_less = match op {
                PureOp::Add => l == x && is(r, -1) || r == x && is(l, -1),
                PureOp::Sub => l == x && is(r, 1),
                _ => false,
            };
            let negated = *op == PureOp::Sub && is(l, 0) && r == x;
            match op {
                _ if one_less && is_and => found.push((BitInst::Blsr, smallvec![x])),
                _ if one_less => found.push((BitInst::Blsmsk, smallvec![x])),
                _ if negated && is_and => found.push((BitInst::Blsi, smallvec![x])),
                PureOp::Xor if is_and && is(r, -1) => found.push((BitInst::Andn, smallvec![l, x])),
                PureOp::Xor if is_and && is(l, -1) => found.push((BitInst::Andn, smallvec![r, x])),
                _ => {}
            }
        }
    }
    found
        .into_iter()
        .filter_map(|(op, children)| offered(egraph, op, &children))
        .collect()
}

/// A shift by an amount that is no constant, with the instructions of BMI2, which take it from
/// any register.
fn shift_by_any(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let op = match snap.op {
        Op::Pure(PureOp::Shl) => BitInst::Shlx,
        Op::Pure(PureOp::Shr) => BitInst::Shrx,
        Op::Pure(PureOp::Sar) => BitInst::Sarx,
        _ => return smallvec![],
    };
    let (x, by) = (snap.children[0], snap.children[1]);
    if egraph.get_constant(by).is_some() {
        return smallvec![];
    }
    let by = shift_count(egraph, x, by);
    offered(egraph, op, &[x, by]).into_iter().collect()
}

/// MulHi(a, b) -> Proj1(X86MulWide(a, b)), MulLow(a, b) -> Proj0(X86MulWide(a, b))
fn multiply_high(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let (signed, half) = match snap.op {
        Op::Pure(PureOp::MulHi { signed }) => (signed, PureOp::Proj1),
        Op::Pure(PureOp::MulLow { signed }) => (signed, PureOp::Proj0),
        _ => return smallvec![],
    };
    let product = egraph.add_op(MachOp::X86MulWide { signed }, &snap.children);
    smallvec![egraph.add_op(half, &[product])]
}

/// ArithFlags(op)(a, b) -> Proj1 of the instruction that computes `a op b`, which is the one
/// that value's own forms name. A constant `b` gives the immediate form too.
fn arith_flags(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let Op::Pure(PureOp::ArithFlags(op)) = snap.op else {
        return smallvec![];
    };
    let (a, b) = (snap.children[0], snap.children[1]);
    let (registers, immediate): (MachOp, fn(i32) -> MachOp) = match op {
        Arith::Add => (MachOp::X86Add, MachOp::X86AddI),
        Arith::Sub => (MachOp::X86Sub, MachOp::X86SubI),
        Arith::Mul => (MachOp::X86Imul3, MachOp::X86ImulI),
    };
    let pair = egraph.add_op(registers, &[a, b]);
    let mut equal = smallvec![egraph.add_op(PureOp::Proj1, &[pair])];
    if let Some(imm) = immediate_of(egraph, b) {
        let pair = egraph.add_op(immediate(imm), &[a]);
        equal.push(egraph.add_op(PureOp::Proj1, &[pair]));
    }
    equal
}

/// AddCarry(flags, a, b) -> Proj0(X86Adc(flags, a, b)), and SubBorrow to X86Sbb, with an
/// immediate form where an operand is a constant.
fn carry(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let is_add = match snap.op {
        Op::Pure(PureOp::AddCarry) => true,
        Op::Pure(PureOp::SubBorrow) => false,
        _ => return smallvec![],
    };
    let (flags, a, b) = (snap.children[0], snap.children[1], snap.children[2]);
    let (registers, immediate): (MachOp, fn(i32) -> MachOp) = if is_add {
        (MachOp::X86Adc, MachOp::X86AdcI)
    } else {
        (MachOp::X86Sbb, MachOp::X86SbbI)
    };
    let pair = egraph.add_op(registers, &[flags, a, b]);
    let mut equal = smallvec![egraph.add_op(PureOp::Proj0, &[pair])];
    let with_constant = match immediate_of(egraph, b) {
        Some(imm) => Some((a, imm)),
        None if is_add => immediate_of(egraph, a).map(|imm| (b, imm)),
        None => None,
    };
    if let Some((value, imm)) = with_constant {
        let pair = egraph.add_op(immediate(imm), &[flags, value]);
        equal.push(egraph.add_op(PureOp::Proj0, &[pair]));
    }
    equal
}

/// The constant `class` is, where an instruction can hold it.
fn immediate_of(egraph: &EGraph, class: ClassId) -> Option<i32> {
    let (value, _) = egraph.get_constant(class)?;
    i32::try_from(value).ok()
}

/// ByteSwap(x) -> X86Bswap(x), and the value it is of a constant.
fn byte_swap(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.op != Op::Pure(PureOp::ByteSwap) {
        return smallvec![];
    }
    if let Some((value, ty)) = egraph.get_constant(snap.children[0]) {
        let swapped = match ty {
            Type::I32 => i64::from((value as i32).swap_bytes()),
            _ => value.swap_bytes(),
        };
        return smallvec![egraph.add_op(PureOp::Iconst(swapped, ty), &[])];
    }
    smallvec![egraph.add_op(MachOp::X86Bswap, &snap.children)]
}

/// Rotl(x, n) -> Proj0(X86Rol(x, n)), or by an immediate where `n` is a constant.
fn rotate(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    if snap.op != Op::Pure(PureOp::Rotl) {
        return smallvec![];
    }
    let (x, by) = (snap.children[0], snap.children[1]);
    let Some(width) = infer_class_type(egraph, x).map(|ty| ty.bit_width()) else {
        return smallvec![];
    };
    let rotated = match egraph.get_constant(by) {
        Some((by, _)) => match by.rem_euclid(i64::from(width)) {
            0 => return smallvec![x],
            by => egraph.add_op(MachOp::X86RolImm(by as u8), &[x]),
        },
        None => egraph.add_op(MachOp::X86Rol, &[x, by]),
    };
    smallvec![egraph.add_op(PureOp::Proj0, &[rotated])]
}

/// `Or(Shl(x, n), Shr(x, m))` -> `Rotl(x, n)`, where `n` and `m` add up to a multiple of the
/// width whatever they are: one is `width - other`, each perhaps masked to below the width. A
/// constant amount is [`funnel_shift`]'s.
///
/// A count of the whole width has no meaning as a shift, so the two agree wherever the shifts
/// have one.
fn rotate_of_shifts(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    fn operands(egraph: &EGraph, class: ClassId, want: &PureOp) -> Option<(ClassId, ClassId)> {
        let class = egraph.unionfind.find_immutable(class);
        let mut nodes = egraph.class(class).nodes.iter();
        nodes.find_map(|node| match (&node.op, &node.children[..]) {
            (Op::Pure(op), &[a, b]) if op == want => Some((
                egraph.unionfind.find_immutable(a),
                egraph.unionfind.find_immutable(b),
            )),
            _ => None,
        })
    }
    /// `count` without a mask that leaves it alone modulo `width`.
    fn unmasked(egraph: &EGraph, count: ClassId, width: i64) -> ClassId {
        let is_mask = |c| egraph.get_constant(c).is_some_and(|(v, _)| v == width - 1);
        match operands(egraph, count, &PureOp::And) {
            Some((n, mask)) if is_mask(mask) => n,
            Some((mask, n)) if is_mask(mask) => n,
            _ => count,
        }
    }
    /// Whether `a` is a multiple of `width` less `b`.
    fn completes(egraph: &EGraph, a: ClassId, b: ClassId, width: i64) -> bool {
        operands(egraph, a, &PureOp::Sub).is_some_and(|(whole, n)| {
            let whole = egraph.get_constant(whole);
            whole.is_some_and(|(v, _)| v % width == 0) && unmasked(egraph, n, width) == b
        })
    }

    if snap.op != Op::Pure(PureOp::Or) || snap.children.len() != 2 {
        return smallvec![];
    }
    let Some(ty) = infer_class_type(egraph, snap.class_id).filter(Type::is_integer) else {
        return smallvec![];
    };
    let width = i64::from(ty.bit_width());
    let (a, b) = (snap.children[0], snap.children[1]);
    for (left, right) in [(a, b), (b, a)] {
        let (Some((x, n)), Some((y, m))) = (
            operands(egraph, left, &PureOp::Shl),
            operands(egraph, right, &PureOp::Shr),
        ) else {
            continue;
        };
        if x != y || egraph.get_constant(n).is_some() {
            continue;
        }
        let (n, m) = (unmasked(egraph, n, width), unmasked(egraph, m, width));
        if completes(egraph, m, n, width) || completes(egraph, n, m, width) {
            return smallvec![egraph.add_op(PureOp::Rotl, &[x, n])];
        }
    }
    smallvec![]
}

/// Lookup(address, i) -> X86Lookup(address, i)
fn lookup(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    match &snap.op {
        Op::Pure(PureOp::Lookup(table)) => {
            smallvec![egraph.add_op(MachOp::X86Lookup(table.clone()), &snap.children)]
        }
        _ => smallvec![],
    }
}

/// SDiv(a,b) -> Proj0(X86Idiv(a,b))
/// SRem(a,b) -> Proj1(X86Idiv(a,b))
/// UDiv(a,b) -> Proj0(X86Div(a,b))
/// URem(a,b) -> Proj1(X86Div(a,b))
///
/// Egraph memoization ensures that SDiv and SRem on the same operands share
/// one X86Idiv node.
///
/// Bytes are divided as 32-bit values. The byte form takes its dividend in AX
/// and leaves the remainder in AH, a register the allocator cannot name.
fn div(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let (is_signed, result) = match &snap.op {
        Op::Pure(PureOp::SDiv) => (true, PureOp::Proj0),
        Op::Pure(PureOp::SRem) => (true, PureOp::Proj1),
        Op::Pure(PureOp::UDiv) => (false, PureOp::Proj0),
        Op::Pure(PureOp::URem) => (false, PureOp::Proj1),
        _ => return smallvec![],
    };
    let mut a = snap.children[0];
    let mut b = snap.children[1];

    let mut ty = egraph.class(egraph.unionfind.find_immutable(a)).ty.clone();
    let is_byte = ty == Type::I8;
    if is_byte {
        ty = Type::I32;
        for operand in [&mut a, &mut b] {
            let widen = if is_signed {
                PureOp::Sext(Type::I32)
            } else {
                PureOp::Zext(Type::I32)
            };
            *operand = egraph.add_op(widen, &[*operand]);
        }
    }
    let x86_op = if is_signed {
        MachOp::X86Idiv(ty)
    } else {
        MachOp::X86Div(ty)
    };

    // Create (or reuse) X86Idiv/X86Div(a, b) — memo dedup handles sharing.
    let div_node = egraph.add_op(x86_op, &[a, b]);
    let proj = egraph.add_op(result, &[div_node]);
    let value = if is_byte {
        egraph.add_op(PureOp::Trunc(Type::I8), &[proj])
    } else {
        proj
    };
    smallvec![value]
}

/// Map IR ALU binary ops to their x86 equivalents.
fn alu_x86_op(op: &Op) -> Option<Op> {
    match op {
        Op::Pure(PureOp::Add) => Some(Op::Mach(MachOp::X86Add)),
        Op::Pure(PureOp::Sub) => Some(Op::Mach(MachOp::X86Sub)),
        Op::Pure(PureOp::And) => Some(Op::Mach(MachOp::X86And)),
        Op::Pure(PureOp::Or) => Some(Op::Mach(MachOp::X86Or)),
        Op::Pure(PureOp::Xor) => Some(Op::Mach(MachOp::X86Xor)),
        Op::Pure(PureOp::Mul) => Some(Op::Mach(MachOp::X86Imul3)),
        _ => None,
    }
}

/// Add(a,b) -> Proj0(X86Add(a,b)), Sub(a,b) -> Proj0(X86Sub(a,b)), etc.
///
/// `Sub(0, x)` is also `Proj0(X86Neg(x))`: `neg` sets the flags `sub` from zero
/// does, and needs no register holding the zero.
fn alu(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    if snap.children.len() != 2 {
        return equal;
    }
    let Some(x86_op) = alu_x86_op(&snap.op) else {
        return equal;
    };

    let a = snap.children[0];
    let b = snap.children[1];

    // Create X86Op(a, b)
    let x86_node = egraph.add_op(x86_op, &[a, b]);

    // Proj0 extracts the value result
    let proj0 = egraph.add_op(PureOp::Proj0, &[x86_node]);

    equal.push(proj0);

    if snap.op == Op::Pure(PureOp::Sub) && egraph.get_constant(a).is_some_and(|(v, _)| v == 0) {
        let neg = egraph.add_op(MachOp::X86Neg, &[b]);
        equal.push(egraph.add_op(PureOp::Proj0, &[neg]));
    }
    equal
}

/// What holds the bits of `count` that a shift of `shifted` reads: `count` without what
/// extends it, cuts it off or masks it above them.
///
/// The hardware takes the count modulo 64 for a value of 64 bits and modulo 32 for any other
/// (Intel SDM vol. 2B, SAL/SAR/SHL/SHR). All of those bits are in the lowest byte.
fn shift_count(egraph: &EGraph, shifted: ClassId, count: ClassId) -> ClassId {
    let read = match infer_class_type(egraph, shifted) {
        Some(Type::I64) => 63,
        _ => 31,
    };
    let keeps = |c: ClassId| {
        egraph
            .get_constant(c)
            .is_some_and(|(v, _)| v & read == read)
    };
    let is_integer = |c: ClassId| infer_class_type(egraph, c).is_some_and(|ty| ty.is_integer());
    let mut count = egraph.unionfind.find_immutable(count);
    // Each step leaves a class for one it was computed from. A graph may have a cycle.
    for _ in 0..4 {
        let inner = egraph.class(count).nodes.iter().find_map(|node| {
            match (&node.op, &node.children[..]) {
                (Op::Pure(PureOp::Sext(_) | PureOp::Zext(_) | PureOp::Trunc(_)), &[n]) => Some(n),
                (Op::Pure(PureOp::And), &[n, mask]) if keeps(mask) => Some(n),
                (Op::Pure(PureOp::And), &[mask, n]) if keeps(mask) => Some(n),
                _ => None,
            }
        });
        match inner.filter(|&n| is_integer(n)) {
            Some(n) => count = egraph.unionfind.find_immutable(n),
            None => break,
        }
    }
    count
}

/// Shl/Sar/Shr -> X86Shl/X86Sar/X86Shr (as Proj0)
fn shift(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    if snap.children.len() != 2 {
        return equal;
    }
    let x86_op = match &snap.op {
        Op::Pure(PureOp::Shl) => Op::Mach(MachOp::X86Shl),
        Op::Pure(PureOp::Sar) => Op::Mach(MachOp::X86Sar),
        Op::Pure(PureOp::Shr) => Op::Mach(MachOp::X86Shr),
        _ => return equal,
    };

    let a = snap.children[0];
    let b = shift_count(egraph, a, snap.children[1]);

    let x86_node = egraph.add_op(x86_op, &[a, b]);
    let proj0 = egraph.add_op(PureOp::Proj0, &[x86_node]);

    equal.push(proj0);
    equal
}

/// `X86Add(a, Iconst(n))` -> add `X86AddI(n)(a)` as an alternative in the same
/// class, and the same for Sub/And/Or/Xor and the 3-operand multiply.
///
/// Both forms are one instruction, so what the immediate form saves is the
/// other operand: an `Iconst` selected as a register operand costs a register
/// and the `mov` that fills it, for the whole of its live range. The cost model
/// prices only the node, so it carries a small discount to break the tie; the
/// real win shows up as one fewer value live.
///
/// `X86Imul3` saves one more instruction than the rest. `imul dst, src, imm` is
/// not two-address, so where the register form is `mov r, imm32`, `mov dst, a`
/// and `imul dst, r`, the immediate form is the multiply alone.
///
/// `Sub` takes the constant on the right only. `c - x` has no immediate form --
/// the immediate is the subtrahend -- and the algebraic rules do not turn one
/// into the other, so matching either side here would emit `sub x, c` for
/// `c - x`.
fn alu_imm(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    /// A constructor for the immediate form of an ALU op, and whether its
    /// operands commute.
    type ImmForm = (fn(i32) -> Op, bool);

    fn imm_form(op: &Op) -> Option<ImmForm> {
        match op {
            Op::Mach(MachOp::X86Add) => {
                Some(((|n| Op::Mach(MachOp::X86AddI(n))) as fn(i32) -> Op, true))
            }
            Op::Mach(MachOp::X86Sub) => {
                Some(((|n| Op::Mach(MachOp::X86SubI(n))) as fn(i32) -> Op, false))
            }
            Op::Mach(MachOp::X86Imul3) => {
                Some(((|n| Op::Mach(MachOp::X86ImulI(n))) as fn(i32) -> Op, true))
            }
            Op::Mach(MachOp::X86And) => {
                Some(((|n| Op::Mach(MachOp::X86AndI(n))) as fn(i32) -> Op, true))
            }
            Op::Mach(MachOp::X86Or) => {
                Some(((|n| Op::Mach(MachOp::X86OrI(n))) as fn(i32) -> Op, true))
            }
            Op::Mach(MachOp::X86Xor) => {
                Some(((|n| Op::Mach(MachOp::X86XorI(n))) as fn(i32) -> Op, true))
            }
            _ => None,
        }
    }

    let mut equal = Equivalents::new();

    // The pair itself is not the value; `Proj0` of it is, and that is the
    // class an alternative has to join.
    if snap.op != Op::Pure(PureOp::Proj0) || snap.children.len() != 1 {
        return equal;
    }
    let alu_canon = egraph.unionfind.find_immutable(snap.children[0]);
    if alu_canon == ClassId::NONE {
        return equal;
    }

    // Take the operands and the form out of the class before touching the
    // e-graph: `egraph.add` below invalidates this borrow.
    let found = egraph.class(alu_canon).nodes.iter().find_map(|n| {
        let (mk, commutes) = imm_form(&n.op)?;
        if n.children.len() != 2 {
            return None;
        }
        Some((mk, commutes, n.children[0], n.children[1]))
    });
    let Some((mk, commutes, a, b)) = found else {
        return equal;
    };

    // The register operand and the constant, whichever side the constant is
    // on. A node with two constants is left alone: folding it is the
    // algebraic rules' job, and selecting one operand as an immediate would
    // keep the other in a register for nothing.
    let rhs_const = egraph.get_constant(b).map(|(v, _)| v);
    let lhs_const = commutes
        .then(|| egraph.get_constant(a).map(|(v, _)| v))
        .flatten();
    let (reg_operand, konst) = match (lhs_const, rhs_const) {
        (_, Some(v)) => (a, v),
        (Some(v), None) => (b, v),
        (None, None) => return equal,
    };
    let Ok(imm) = i32::try_from(konst) else {
        return equal;
    };

    let imm_node = egraph.add_op(mk(imm), &[reg_operand]);
    let proj0_imm = egraph.add_op(PureOp::Proj0, &[imm_node]);

    equal.push(proj0_imm);
    equal
}

/// X86Shl(a, Iconst(n)) -> add X86ShlImm(n)(a) as an alternative in the same class.
/// Looks for Proj0(X86Shl(a, b)) where b has a constant value, and merges that
/// Proj0 class with Proj0(X86ShlImm(n)(a)). Same for Shr/Sar.
fn shift_imm(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();

    // Look for Proj0 nodes whose child is X86Shl/X86Shr/X86Sar.
    if snap.op != Op::Pure(PureOp::Proj0) || snap.children.len() != 1 {
        return equal;
    }
    let shift_class = snap.children[0];
    let shift_canon = egraph.unionfind.find_immutable(shift_class);
    if shift_canon == ClassId::NONE {
        return equal;
    }

    // Find an X86Shl/Shr/Sar node in the shift class with its operands.
    let shift_class_data = egraph.class(shift_canon);
    let shift_node = shift_class_data.nodes.iter().find(|n| {
        matches!(
            n.op,
            Op::Mach(MachOp::X86Shl) | Op::Mach(MachOp::X86Shr) | Op::Mach(MachOp::X86Sar)
        ) && n.children.len() == 2
    });
    let Some(shift_node) = shift_node else {
        return equal;
    };

    let mk_imm_op: fn(u8) -> Op = match &shift_node.op {
        Op::Mach(MachOp::X86Shl) => |n| Op::Mach(MachOp::X86ShlImm(n)),
        Op::Mach(MachOp::X86Shr) => |n| Op::Mach(MachOp::X86ShrImm(n)),
        Op::Mach(MachOp::X86Sar) => |n| Op::Mach(MachOp::X86SarImm(n)),
        _ => unreachable!(),
    };

    let a = shift_node.children[0];
    let b = shift_node.children[1];

    // Check if b is a constant that fits in shift count range 0..=63.
    let Some(val) = egraph.get_constant(b).map(|(v, _)| v) else {
        return equal;
    };
    if !(0..=63).contains(&val) {
        return equal;
    }
    let n = val as u8;

    // Create X86ShlImm(n)(a), then Proj0 of it.
    let imm_node = egraph.add_op(mk_imm_op(n), &[a]);
    let proj0_imm = egraph.add_op(PureOp::Proj0, &[imm_node]);

    // Merge the existing Proj0(X86Shl) class with Proj0(X86ShlImm).
    equal.push(proj0_imm);
    equal
}

/// `Or(Shl(x, k), Shr(y, w - k))` on `w`-bit operands -> one funnel shift. `Xor` and `Add` of the
/// two are the same value, since no bit is set in both. The funnel shift is
/// `Proj0(X86RolImm(k)(x))` where `x` and `y` are the same value, and
/// `Proj0(X86ShldImm(k)(x, y))` where they differ.
///
/// Either is one instruction where the shift pair is three, and the rotate reads
/// `x` once rather than twice, so the value it rotates does not have to stay live
/// across a second shift. `Shr` and not `Sar`: an arithmetic shift feeds the sign
/// bit into the high end, which is what neither form puts there.
///
/// The two amounts must sum to the width of the shifted values' own type, so a
/// `w`-bit funnel shift expressed on a wider type is not matched -- there the high
/// bits of the shift-left result survive and the single instruction would drop
/// them.
fn funnel_shift(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    /// The two shifted values and the left shift amount, read off one operand
    /// class pair taken in the order (shifted left, shifted right).
    fn funnel_parts(
        egraph: &EGraph,
        shl_class: ClassId,
        shr_class: ClassId,
        width: u32,
    ) -> Option<(ClassId, ClassId, u8)> {
        let shift = |class: ClassId, want: PureOp| -> Option<(ClassId, i64)> {
            let canon = egraph.unionfind.find_immutable(class);
            if canon == ClassId::NONE {
                return None;
            }
            egraph.class(canon).nodes.iter().find_map(|n| {
                (n.op == Op::Pure(want.clone()) && n.children.len() == 2)
                    .then(|| {
                        egraph
                            .get_constant(n.children[1])
                            .map(|(v, _)| (n.children[0], v))
                    })
                    .flatten()
            })
        };

        let (x, k) = shift(shl_class, PureOp::Shl)?;
        let (y, j) = shift(shr_class, PureOp::Shr)?;
        let x_canon = egraph.unionfind.find_immutable(x);
        let y_canon = egraph.unionfind.find_immutable(y);
        if x_canon == ClassId::NONE || y_canon == ClassId::NONE {
            return None;
        }
        if k <= 0 || j <= 0 || k + j != i64::from(width) {
            return None;
        }
        // The funnel shift is over the whole of its own type, so both values it
        // reads must have that type and not a wider one truncated into it.
        let full_width = |class: ClassId| {
            infer_class_type(egraph, class)
                .is_some_and(|ty| ty.is_integer() && ty.bit_width() == width)
        };
        (full_width(x_canon) && full_width(y_canon)).then_some((x_canon, y_canon, k as u8))
    }

    let mut equal = Equivalents::new();
    let joins = matches!(snap.op, Op::Pure(PureOp::Or | PureOp::Xor | PureOp::Add));
    if !joins || snap.children.len() != 2 {
        return equal;
    }
    let Some(ty) = infer_class_type(egraph, snap.class_id) else {
        return equal;
    };
    if !ty.is_integer() {
        return equal;
    }
    let width = ty.bit_width();
    let (a, b) = (snap.children[0], snap.children[1]);
    let Some((x, y, k)) =
        funnel_parts(egraph, a, b, width).or_else(|| funnel_parts(egraph, b, a, width))
    else {
        return equal;
    };

    // `shld` has no byte form, so an 8-bit funnel shift of two values stays
    // as the shift pair; an 8-bit rotate is still a rotate.
    let node = if x == y {
        ENode {
            op: Op::Mach(MachOp::X86RolImm(k)),
            children: smallvec![x],
        }
    } else if width > 8 {
        ENode {
            op: Op::Mach(MachOp::X86ShldImm(k)),
            children: smallvec![x, y],
        }
    } else {
        return equal;
    };

    let funnel = egraph.add(node);
    let proj0 = egraph.add_op(PureOp::Proj0, &[funnel]);

    equal.push(proj0);
    equal
}

/// A one-bit mask built at run time collapses into the single-bit instruction
/// that reads its index directly:
///
/// - `Or(x, Shl(1, n))`             -> `Proj0(X86Bts(x, n))`
/// - `Xor(x, Shl(1, n))`            -> `Proj0(X86Btc(x, n))`
/// - `And(x, Xor(Shl(1, n), -1))`   -> `Proj0(X86Btr(x, n))`
///
/// The mask form costs three instructions: the `1` into a register, a shift that
/// must route `n` through CL, and the ALU op itself; `btr` pays a fourth for the
/// complement. The bit instructions take the index from any register, so the
/// whole sequence becomes one instruction and CL stops being contended.
///
/// A constant `n` folds the shift away, leaving the mask itself, which the
/// same three take by immediate:
///
/// - `Or(x, 1 << k)`     -> `Proj0(X86BtsI(k)(x))`
/// - `Xor(x, 1 << k)`    -> `Proj0(X86BtcI(k)(x))`
/// - `And(x, !(1 << k))` -> `Proj0(X86BtrI(k)(x))`
///
/// only from bit 7 up. Below that the mask is an `imm8` and the immediate-form
/// ALU already has it in three bytes where `bts` needs four; at 7 and above the
/// register form has to materialize the mask, five bytes for a `mov r, imm32`
/// and ten for a 64-bit one.
///
/// The bit index is taken modulo the operand width by the hardware. A `1 << n`
/// whose `n` reaches the width is undefined in C, so the two agree wherever the
/// source has a meaning. There is no byte form, so 8-bit masks stay as they are.
fn bit(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    /// The bit index of a `Shl(1, n)` in `class`, with `n` not a constant.
    fn bit_index(egraph: &EGraph, class: ClassId) -> Option<ClassId> {
        let canon = egraph.unionfind.find_immutable(class);
        if canon == ClassId::NONE {
            return None;
        }
        egraph.class(canon).nodes.iter().find_map(|node| {
            if node.op != Op::Pure(PureOp::Shl) || node.children.len() != 2 {
                return None;
            }
            let (one, n) = (node.children[0], node.children[1]);
            if egraph.get_constant(one)?.0 != 1 || egraph.get_constant(n).is_some() {
                return None;
            }
            let n = egraph.unionfind.find_immutable(n);
            (n != ClassId::NONE).then_some(n)
        })
    }

    /// The bit a constant one-bit mask in `class` sets, on a `width`-bit
    /// operand, taking the mask's complement first for the `And` form.
    fn const_bit_index(
        egraph: &EGraph,
        class: ClassId,
        width: u32,
        complement: bool,
    ) -> Option<u8> {
        let mask = if width == 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let v = egraph.get_constant(class)?.0 as u64 & mask;
        let v = if complement { !v & mask } else { v };
        (v.count_ones() == 1).then(|| v.trailing_zeros() as u8)
    }

    /// The bit index of an all-ones complement of a one-bit mask, `Xor(Shl(1, n), -1)`.
    fn complemented_bit_index(egraph: &EGraph, class: ClassId) -> Option<ClassId> {
        let canon = egraph.unionfind.find_immutable(class);
        if canon == ClassId::NONE {
            return None;
        }
        egraph.class(canon).nodes.iter().find_map(|node| {
            if node.op != Op::Pure(PureOp::Xor) || node.children.len() != 2 {
                return None;
            }
            let (a, b) = (node.children[0], node.children[1]);
            let ones = |c: ClassId| egraph.get_constant(c).is_some_and(|(v, _)| v == -1);
            if ones(b) {
                bit_index(egraph, a)
            } else if ones(a) {
                bit_index(egraph, b)
            } else {
                None
            }
        })
    }

    let mut equal = Equivalents::new();
    let mach = match snap.op {
        Op::Pure(PureOp::Or) => MachOp::X86Bts,
        Op::Pure(PureOp::Xor) => MachOp::X86Btc,
        Op::Pure(PureOp::And) => MachOp::X86Btr,
        _ => return equal,
    };
    if snap.children.len() != 2 {
        return equal;
    }
    // `bt` has no byte form, and the value operated on must be the whole of
    // its own type: a mask on a wider type truncated into this one would set
    // a bit the single instruction cannot reach.
    let Some(ty) = infer_class_type(egraph, snap.class_id) else {
        return equal;
    };
    if !ty.is_integer() || ty.bit_width() < 16 {
        return equal;
    }
    let width = ty.bit_width();
    let complement = mach == MachOp::X86Btr;
    let index = if complement {
        complemented_bit_index
    } else {
        bit_index
    };

    let (a, b) = (snap.children[0], snap.children[1]);
    // The value operated on is read at the instruction's own width, and so
    // is a register index: a narrower one would be read together with
    // whatever sits above it.
    let full_width = |c: ClassId| {
        let c = egraph.unionfind.find_immutable(c);
        c != ClassId::NONE
            && infer_class_type(egraph, c).is_some_and(|t| t.is_integer() && t.bit_width() == width)
    };

    let variable = index(egraph, b)
        .map(|n| (a, n))
        .or_else(|| index(egraph, a).map(|n| (b, n)))
        .filter(|&(x, n)| full_width(x) && full_width(n));
    // A one-bit constant mask below bit 7 is left alone: the immediate-form
    // ALU reaches it in three bytes where `bts` needs four. At 7 and above
    // the mask no longer fits an `imm8` and the register form has to
    // materialize it.
    let constant = const_bit_index(egraph, b, width, complement)
        .map(|k| (a, k))
        .or_else(|| const_bit_index(egraph, a, width, complement).map(|k| (b, k)))
        .filter(|&(x, k)| k >= 7 && full_width(x) && egraph.get_constant(x).is_none());

    let (op, children) = if let Some((x, n)) = variable {
        let (x, n) = (
            egraph.unionfind.find_immutable(x),
            egraph.unionfind.find_immutable(n),
        );
        (Op::Mach(mach), smallvec![x, n])
    } else if let Some((x, k)) = constant {
        let mach = match mach {
            MachOp::X86Bts => MachOp::X86BtsI(k),
            MachOp::X86Btc => MachOp::X86BtcI(k),
            _ => MachOp::X86BtrI(k),
        };
        (
            Op::Mach(mach),
            smallvec![egraph.unionfind.find_immutable(x)],
        )
    } else {
        return equal;
    };

    let bit = egraph.add(ENode { op, children });
    let proj0 = egraph.add_op(PureOp::Proj0, &[bit]);

    equal.push(proj0);
    equal
}

/// Icmp(cc, a, b) -> Proj1(X86Sub(a, b))
/// Multiple Icmps on same (a,b) share the same X86Sub.
///
/// Additionally, when b is an Iconst whose value fits in i32, add an
/// X86CmpI(imm) alternative to the flags class. The cost model makes that
/// cheaper than Proj1(X86Sub) (no register output, no iconst vreg), so
/// extraction picks it when the Sub's difference isn't otherwise needed.
fn icmp(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    if snap.children.len() != 2 {
        return equal;
    }
    let Op::Pure(PureOp::Icmp(_cc)) = &snap.op else {
        return equal;
    };

    let a = snap.children[0];
    let b = snap.children[1];

    // Create (or reuse) X86Sub(a, b) — memo dedup handles reuse
    let x86sub = egraph.add_op(MachOp::X86Sub, &[a, b]);

    // Proj1 is the FLAGS output
    let proj1 = egraph.add_op(PureOp::Proj1, &[x86sub]);

    equal.push(proj1);

    // If RHS is an iconst fitting in i32, offer an X86CmpI alternative.
    // Extraction compares costs and picks X86CmpI when the Sub's
    // difference is unused (common: bare `if (x > n)` patterns).
    if let Some((v, _)) = egraph.get_constant(b)
        && let Ok(imm) = i32::try_from(v)
    {
        // The operand's integer type drives the compare width at lowering.
        // Grab it from the e-class `a` (all Icmp operands are integers).
        let a_canon = egraph.unionfind.find_immutable(a);
        let a_ty = egraph.class(a_canon).ty.clone();
        if a_ty.is_integer() {
            let x86cmpi = egraph.add_op(MachOp::X86CmpI { imm, ty: a_ty }, &[a]);
            equal.push(x86cmpi);
            if imm == 0 {
                equal.extend(test_of_and(egraph, a));
            }
        }
    }
    equal
}

/// The flags of `x & y` compared with zero, as `test x, y`.
///
/// Subtracting zero neither carries nor overflows, and `test` clears both flags. The others
/// follow from the value, so every condition reads the same.
///
/// A mask that leaves the top bit of a narrower type out reads the same bits before a value was
/// widened from it or cut down to it.
fn test_of_and(egraph: &mut EGraph, class: ClassId) -> Equivalents {
    let class = egraph.unionfind.find_immutable(class);
    let ands: SmallVec<[(ClassId, ClassId); 2]> = (egraph.class(class).nodes.iter())
        .filter(|node| node.op == Op::Pure(PureOp::And))
        .map(|node| (node.children[0], node.children[1]))
        .collect();
    let mut equal = Equivalents::new();
    for (x, y) in ands {
        let (value, mask) = if egraph.get_constant(x).is_some() {
            (y, x)
        } else {
            (x, y)
        };
        let ty = |egraph: &EGraph, v| egraph.class(egraph.unionfind.find_immutable(v)).ty.clone();
        let of = ty(egraph, value);
        let Some(imm) = immediate_of(egraph, mask) else {
            equal.push(egraph.add_op(MachOp::X86Test { ty: of }, &[value, mask]));
            continue;
        };
        let from = egraph.class(egraph.unionfind.find_immutable(value));
        let sources: SmallVec<[ClassId; 2]> = (from.nodes.iter())
            .filter(|node| {
                matches!(
                    node.op,
                    Op::Pure(PureOp::Zext(_) | PureOp::Sext(_) | PureOp::Trunc(_))
                )
            })
            .map(|node| node.children[0])
            .collect();
        for source in sources {
            let narrow = ty(egraph, source).bit_width().min(of.bit_width());
            if imm >= 0 && i64::from(imm) < 1 << (narrow - 1) {
                let ty = ty(egraph, source);
                equal.push(egraph.add_op(MachOp::X86TestI { imm, ty }, &[source]));
            }
        }
        equal.push(egraph.add_op(MachOp::X86TestI { imm, ty: of }, &[value]));
    }
    equal
}

/// `Fcmp(cc, a, b)` -> `X86Ucomisd(a, b)` for F64, `X86Ucomiss(a, b)` for F32.
///
/// The condition code stays on the `Fcmp` node for later extraction, except for
/// the composite codes, which carry it on the machine node instead -- see
/// [`MachOp::X86UcomisdCc`].
fn fcmp(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    if snap.children.len() != 2 {
        return equal;
    }
    let Op::Pure(PureOp::Fcmp(cc)) = &snap.op else {
        return equal;
    };
    let cc = *cc;

    let a = snap.children[0];
    let b = snap.children[1];

    // Determine F32 vs F64 from the first operand type.
    let child_ty = infer_class_type(egraph, a);
    let is_f32 = matches!(child_ty, Some(Type::F32));

    // A composite condition code needs two flag tests, so it cannot share the
    // plain `X86Ucomisd` node with the one-test codes: hashconsing would give
    // every comparison of the same pair one class and the code would be lost.
    // Carrying it on the node keeps them distinct, which is what lets these
    // reach `compile::lower` like any other machine op instead of being lowered by
    // a separate path that bypasses isel.
    let composite = matches!(cc, CondCode::OrdEq | CondCode::UnordNe);
    let x86_op = match (composite, is_f32) {
        (true, true) => Op::Mach(MachOp::X86UcomissCc(cc)),
        (true, false) => Op::Mach(MachOp::X86UcomisdCc(cc)),
        (false, true) => Op::Mach(MachOp::X86Ucomiss),
        (false, false) => Op::Mach(MachOp::X86Ucomisd),
    };

    let ucomis = egraph.add_op(x86_op, &[a, b]);

    equal.push(ucomis);
    equal
}

/// `Select(cc, flags, t, f)` -> `X86Cmov(cc, flags, t, f)`
///
/// The cc comes off the `Select` node. It cannot come from the flags class:
/// every `Icmp` over the same operands is merged onto one shared compare by
/// `apply_icmp_isel`, which is right -- `a == b` and `a != b` set identical
/// flags -- so that class names a comparison, not a condition.
///
/// `cmov` moves between general registers on one flag test. Floats are chosen
/// through their bits, and a condition that takes two tests takes two `cmov`s,
/// or a `setcc` pair when the values are 1 and 0. A vector has no form.
fn select(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    let Op::Pure(PureOp::Select(cc)) = snap.op else {
        return equal;
    };
    if snap.children.len() != 3 {
        return equal;
    }

    let flags = snap.children[0];
    let t = snap.children[1];
    let f = snap.children[2];
    let ty = egraph.class(egraph.unionfind.find_immutable(t)).ty.clone();

    let bits = match ty {
        Type::F64 => Some(Type::I64),
        Type::F32 => Some(Type::I32),
        _ => None,
    };
    if let Some(bits) = bits {
        let mut cast = |to: &Type, v| egraph.add_op(PureOp::Bitcast(to.clone()), &[v]);
        let (t, f) = (cast(&bits, t), cast(&bits, f));
        let chosen = choose(egraph, cc, flags, t, f);
        equal.push(egraph.add_op(PureOp::Bitcast(ty), &[chosen]));
        return equal;
    }
    if !ty.is_integer() {
        return equal;
    }

    let is = |v, want| egraph.get_constant(v).is_some_and(|(c, _)| c == want);
    equal.push(match cc {
        CondCode::OrdEq | CondCode::UnordNe if is(t, 1) && is(f, 0) => {
            let bit = egraph.add_op(MachOp::X86Setcc(cc), &[flags]);
            if ty == Type::I8 {
                bit
            } else {
                egraph.add_op(PureOp::Zext(ty), &[bit])
            }
        }
        CondCode::OrdEq => {
            let if_ordered = choose(egraph, CondCode::Eq, flags, t, f);
            choose(egraph, CondCode::NotParity, flags, if_ordered, f)
        }
        CondCode::UnordNe => {
            let if_ordered = choose(egraph, CondCode::Ne, flags, t, f);
            choose(egraph, CondCode::Parity, flags, t, if_ordered)
        }
        _ => egraph.add_op(MachOp::X86Cmov(cc), &[flags, t, f]),
    });
    equal
}

fn choose(egraph: &mut EGraph, cc: CondCode, flags: ClassId, t: ClassId, f: ClassId) -> ClassId {
    egraph.add_op(PureOp::Select(cc), &[flags, t, f])
}

/// `Sub(0, Select(Ult)(flags, 1, 0))` -> `X86SbbSelf(flags)`.
///
/// `sbb r, r` subtracts a register from itself with borrow, so it leaves `-CF`:
/// all ones when the carry flag is set, zero when it is clear. After
/// `cmp a, b` the carry flag *is* `a < b` unsigned, so the whole 0/-1 mask is
/// two bytes and one instruction where the select form is five -- the two
/// constants into registers, the `cmov`, and the subtract -- and it holds no
/// register but its own result across the compare.
///
/// Only `Ult`, and the select is what says so: one class of flags answers every
/// condition asked of its two operands. The other conditions are not the carry flag: `Ugt` and `Ule`
/// would need the compare's operands swapped, which is a different compare,
/// and the signed ones are not carry at all.
///
/// A widening between the select and the subtract is transparent. C gives the
/// comparison type `int`, so a mask wider than that arrives as
/// `Sub(0, Sext(Select(..)))`, and extending a value that is already 0 or 1
/// leaves it 0 or 1 whichever way the extension fills.
fn carry_mask(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    /// The flags class of a `Select(Ult)(flags, 1, 0)` in `class`, looking through
    /// up to `exts` extensions.
    fn below_as_zero_one(egraph: &EGraph, class: ClassId, exts: u32) -> Option<ClassId> {
        let canon = egraph.unionfind.find_immutable(class);
        if canon == ClassId::NONE {
            return None;
        }
        let mut extended = None;
        for node in &egraph.class(canon).nodes {
            match &node.op {
                Op::Pure(PureOp::Select(CondCode::Ult))
                    if node.children.len() == 3
                        && egraph.get_constant(node.children[1]).map(|(v, _)| v) == Some(1)
                        && egraph.get_constant(node.children[2]).map(|(v, _)| v) == Some(0) =>
                {
                    return Some(node.children[0]);
                }
                Op::Pure(PureOp::Sext(_) | PureOp::Zext(_))
                    if exts > 0 && node.children.len() == 1 =>
                {
                    extended.get_or_insert(node.children[0]);
                }
                _ => {}
            }
        }
        extended.and_then(|inner| below_as_zero_one(egraph, inner, exts - 1))
    }

    let mut equal = Equivalents::new();
    let class_id = snap.class_id;
    if snap.op != Op::Pure(PureOp::Sub) || snap.children.len() != 2 {
        return equal;
    }
    if egraph.get_constant(snap.children[0]).map(|(v, _)| v) != Some(0) {
        return equal;
    }

    // The flags class, taken before `egraph.add` invalidates the borrow.
    let Some(flags) = below_as_zero_one(egraph, snap.children[1], 1) else {
        return equal;
    };

    let ty = egraph
        .class(egraph.unionfind.find_immutable(class_id))
        .ty
        .clone();
    if !ty.is_integer() {
        return equal;
    }

    let sbb = egraph.add_op(MachOp::X86SbbSelf(ty), &[flags]);

    equal.push(sbb);
    equal
}

/// Infer the result type of a class by inspecting its nodes.
///
/// Returns `Some(ty)` if any node in the class has a directly-determinable type
/// (constants, params, x86 machine ops, conversion ops). Returns `None` only if
/// no such node is found.
fn infer_class_type(egraph: &EGraph, class_id: ClassId) -> Option<Type> {
    let canon = egraph.unionfind.find_immutable(class_id);
    if canon == ClassId::NONE {
        return None;
    }
    let class = egraph.class(canon);
    // Use the type stored directly on the e-class (always available after `add`).
    Some(class.ty.clone())
}

/// Sext(ty)(a) -> X86Movsx{from, to}(a)
/// Zext(ty)(a) -> X86Movzx{from, to}(a)
/// Trunc(ty)(a) -> X86Trunc{from, to}(a)
fn sext_zext_trunc(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    if snap.children.len() != 1 {
        return equal;
    }

    let child = snap.children[0];
    let Some(from_ty) = infer_class_type(egraph, child) else {
        return equal;
    };

    let machine_op = match &snap.op {
        Op::Pure(PureOp::Sext(to)) => Op::Mach(MachOp::X86Movsx {
            from: from_ty,
            to: to.clone(),
        }),
        Op::Pure(PureOp::Zext(to)) => Op::Mach(MachOp::X86Movzx {
            from: from_ty,
            to: to.clone(),
        }),
        Op::Pure(PureOp::Trunc(to)) => Op::Mach(MachOp::X86Trunc {
            from: from_ty,
            to: to.clone(),
        }),
        _ => return equal,
    };

    let machine_node = egraph.add_op(machine_op, &[child]);

    equal.push(machine_node);
    equal
}

/// Bitcast(to)(a) -> X86Bitcast{from, to}(a)
fn bitcast(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    if snap.children.len() != 1 {
        return equal;
    }
    let Op::Pure(PureOp::Bitcast(to)) = &snap.op else {
        return equal;
    };

    let child = snap.children[0];
    let Some(from_ty) = infer_class_type(egraph, child) else {
        return equal;
    };

    let machine_node = egraph.add_op(
        MachOp::X86Bitcast {
            from: from_ty,
            to: to.clone(),
        },
        &[child],
    );

    equal.push(machine_node);
    equal
}

/// Fadd/Fsub/Fmul/Fdiv/Fsqrt -> X86Addsd/X86Subsd/X86Mulsd/X86Divsd/X86Sqrtsd (F64)
///                             -> X86Addss/X86Subss/X86Mulss/X86Divss/X86Sqrtss (F32)
fn fp(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();

    // Determine the operand type from the first child to choose sd vs ss.
    let child_ty = if !snap.children.is_empty() {
        infer_class_type(egraph, snap.children[0])
    } else {
        None
    };
    let is_f32 = matches!(child_ty, Some(Type::F32));

    let (machine_op, expected_children) = match &snap.op {
        Op::Pure(PureOp::Fadd) if snap.children.len() == 2 => {
            if is_f32 {
                (Op::Mach(MachOp::X86Addss), 2)
            } else {
                (Op::Mach(MachOp::X86Addsd), 2)
            }
        }
        Op::Pure(PureOp::Fsub) if snap.children.len() == 2 => {
            if is_f32 {
                (Op::Mach(MachOp::X86Subss), 2)
            } else {
                (Op::Mach(MachOp::X86Subsd), 2)
            }
        }
        Op::Pure(PureOp::Fmul) if snap.children.len() == 2 => {
            if is_f32 {
                (Op::Mach(MachOp::X86Mulss), 2)
            } else {
                (Op::Mach(MachOp::X86Mulsd), 2)
            }
        }
        Op::Pure(PureOp::Fdiv) if snap.children.len() == 2 => {
            if is_f32 {
                (Op::Mach(MachOp::X86Divss), 2)
            } else {
                (Op::Mach(MachOp::X86Divsd), 2)
            }
        }
        Op::Pure(PureOp::Fsqrt) if snap.children.len() == 1 => {
            if is_f32 {
                (Op::Mach(MachOp::X86Sqrtss), 1)
            } else {
                (Op::Mach(MachOp::X86Sqrtsd), 1)
            }
        }
        _ => return equal,
    };

    let children: smallvec::SmallVec<[ClassId; 2]> =
        snap.children[..expected_children].iter().copied().collect();
    let machine_node = egraph.add(ENode {
        op: machine_op,
        children,
    });

    equal.push(machine_node);
    equal
}

/// IntToFloat / FloatToInt / FloatExt / FloatTrunc -> x86 conversion ops
fn conv(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    if snap.children.len() != 1 {
        return equal;
    }

    let mut child = snap.children[0];

    let machine_op = match &snap.op {
        Op::Pure(PureOp::IntToFloat(target)) => {
            // cvtsi2sd/ss encode a 32- or 64-bit source only. Anything
            // narrower has to be widened first: the high bits of a register
            // holding an i8/i16 are undefined, and so is the high half of
            // one holding an i32, so picking the wrong width converts
            // whatever the caller happened to leave behind.
            let src_ty = match infer_class_type(egraph, child) {
                Some(Type::I64) => Type::I64,
                Some(Type::I32) | None => Type::I32,
                Some(narrow) => {
                    debug_assert!(
                        matches!(narrow, Type::I8 | Type::I16),
                        "unexpected integer source {narrow:?} for IntToFloat"
                    );
                    // Emit the machine op, not `Sext`: this runs inside
                    // isel, so a generic node added here would still need
                    // its own lowering alternative and extraction would
                    // find the class has none.
                    child = egraph.add_op(
                        MachOp::X86Movsx {
                            from: narrow,
                            to: Type::I32,
                        },
                        &[child],
                    );
                    Type::I32
                }
            };
            match target {
                Type::F64 => Op::Mach(MachOp::X86Cvtsi2sd(src_ty)),
                Type::F32 => Op::Mach(MachOp::X86Cvtsi2ss(src_ty)),
                other => {
                    unreachable!("IntToFloat target must be F32 or F64, got {:?}", other);
                }
            }
        }
        Op::Pure(PureOp::FloatToInt(target)) => {
            let child_ty = infer_class_type(egraph, child);
            let is_f32 = matches!(child_ty, Some(Type::F32));
            if is_f32 {
                Op::Mach(MachOp::X86Cvttss2si(target.clone()))
            } else {
                Op::Mach(MachOp::X86Cvttsd2si(target.clone()))
            }
        }
        Op::Pure(PureOp::FloatExt) => Op::Mach(MachOp::X86Cvtss2sd),
        Op::Pure(PureOp::FloatTrunc) => Op::Mach(MachOp::X86Cvtsd2ss),
        _ => return equal,
    };

    let machine_node = egraph.add_op(machine_op, &[child]);

    equal.push(machine_node);
    equal
}

#[cfg(test)]
mod tests {

    use super::*;

    use crate::ir::types::Type;

    fn iconst(g: &mut EGraph, v: i64) -> ClassId {
        g.add_op(PureOp::Iconst(v, Type::I64), &[])
    }

    /// An opaque `I64` value, which no rule folds the way it folds a constant.
    fn param(g: &mut EGraph, idx: u32) -> ClassId {
        g.add_op(PureOp::Param(idx, Type::I64), &[])
    }

    // Add(a,b) -> merges with Proj0(X86Add(a,b))
    #[test]
    fn add_isel_to_x86add() {
        let mut g = EGraph::with_rules();
        let a = param(&mut g, 0);
        let b = param(&mut g, 1);
        let ir_add = g.add_op(PureOp::Add, &[a, b]);
        g.rebuild();

        let x86add = g.add_op(MachOp::X86Add, &[a, b]);
        let proj0 = g.add_op(PureOp::Proj0, &[x86add]);
        assert_eq!(g.find(ir_add), g.find(proj0));
    }

    // Sub(a,b) and Icmp(Slt,a,b) share X86Sub
    #[test]
    fn sub_and_icmp_share_x86sub() {
        let mut g = EGraph::with_rules();
        let a = param(&mut g, 0);
        let b = param(&mut g, 1);
        let ir_sub = g.add_op(PureOp::Sub, &[a, b]);
        let icmp = g.add_op(PureOp::Icmp(CondCode::Slt), &[a, b]);
        g.rebuild();

        // Both should reference the same X86Sub
        let x86sub = g.add_op(MachOp::X86Sub, &[a, b]);
        let proj0 = g.add_op(PureOp::Proj0, &[x86sub]);
        let proj1 = g.add_op(PureOp::Proj1, &[x86sub]);
        assert_eq!(g.find(ir_sub), g.find(proj0));
        assert_eq!(g.find(icmp), g.find(proj1));
    }

    // Two Icmp with different cc on same operands share one X86Sub
    #[test]
    fn two_icmps_share_x86sub() {
        let mut g = EGraph::with_rules();
        let a = iconst(&mut g, 10);
        let b = iconst(&mut g, 5);
        let icmp_slt = g.add_op(PureOp::Icmp(CondCode::Slt), &[a, b]);
        let icmp_ult = g.add_op(PureOp::Icmp(CondCode::Ult), &[a, b]);
        g.rebuild();

        let x86sub = g.add_op(MachOp::X86Sub, &[a, b]);
        let proj1 = g.add_op(PureOp::Proj1, &[x86sub]);
        // Both icmp classes merge with the same Proj1(X86Sub)
        assert_eq!(g.find(icmp_slt), g.find(proj1));
        assert_eq!(g.find(icmp_ult), g.find(proj1));
    }

    // Select(flags, t, f) -> X86Cmov
    #[test]
    fn select_isel_to_cmov() {
        let mut g = EGraph::with_rules();
        let a = param(&mut g, 0);
        let b = param(&mut g, 1);
        let flags = g.add_op(PureOp::Icmp(CondCode::Eq), &[a, b]);
        let t = iconst(&mut g, 1);
        let f = iconst(&mut g, 0);
        let sel = g.add_op(PureOp::Select(CondCode::Eq), &[flags, t, f]);
        g.rebuild();

        let cmov = g.add_op(MachOp::X86Cmov(CondCode::Eq), &[flags, t, f]);
        assert_eq!(g.find(sel), g.find(cmov));
    }

    // Sext(I64) on an I32 value merges with X86Movsx{I32, I64}
    #[test]
    fn sext_i32_to_i64_isel() {
        let mut g = EGraph::with_rules();
        let val = g.add_op(PureOp::Iconst(42, Type::I32), &[]);
        let sext = g.add_op(PureOp::Sext(Type::I64), &[val]);
        g.rebuild();

        let movsx = g.add_op(
            MachOp::X86Movsx {
                from: Type::I32,
                to: Type::I64,
            },
            &[val],
        );
        assert_eq!(g.find(sext), g.find(movsx));
    }

    // A byte shifted by a wider count has nothing extended for a division.
    #[test]
    fn only_a_division_of_bytes_widens_them() {
        let mut g = EGraph::with_rules();
        let byte = g.add_op(PureOp::Param(0, Type::I8), &[]);
        let count = g.add_op(PureOp::Param(1, Type::I64), &[]);
        let widened = |g: &EGraph| {
            let mut nodes = g.classes.iter().flat_map(|class| &class.nodes);
            nodes.any(|node| node.op == Op::Pure(PureOp::Zext(Type::I32)))
        };
        g.add_op(MachOp::X86Shl, &[byte, count]);
        assert!(!widened(&g));
        g.add_op(PureOp::UDiv, &[byte, byte]);
        assert!(widened(&g));
    }

    // Zext(I64) on an I8 value merges with X86Movzx{I8, I64}
    #[test]
    fn zext_i8_to_i64_isel() {
        let mut g = EGraph::with_rules();
        let val = g.add_op(PureOp::Iconst(1, Type::I8), &[]);
        let zext = g.add_op(PureOp::Zext(Type::I64), &[val]);
        g.rebuild();

        let movzx = g.add_op(
            MachOp::X86Movzx {
                from: Type::I8,
                to: Type::I64,
            },
            &[val],
        );
        assert_eq!(g.find(zext), g.find(movzx));
    }

    // Trunc(I32) on an I64 value merges with X86Trunc{I64, I32}
    #[test]
    fn trunc_i64_to_i32_isel() {
        let mut g = EGraph::with_rules();
        let val = g.add_op(PureOp::Iconst(0xFF_FFFF_FFFFi64, Type::I64), &[]);
        let trunc = g.add_op(PureOp::Trunc(Type::I32), &[val]);
        g.rebuild();

        let x86trunc = g.add_op(
            MachOp::X86Trunc {
                from: Type::I64,
                to: Type::I32,
            },
            &[val],
        );
        assert_eq!(g.find(trunc), g.find(x86trunc));
    }
}
