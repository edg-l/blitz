use super::*;
use crate::ir::condcode::CondCode;
use crate::ir::types::Type;

// ── Pure arithmetic ───────────────────────────────────────────────────────

#[test]
fn add_i32() {
    let ty = Op::Pure(PureOp::Add).result_type(&[Type::I32, Type::I32]);
    assert_eq!(ty, Type::I32);
}

#[test]
fn add_i64() {
    let ty = Op::Pure(PureOp::Add).result_type(&[Type::I64, Type::I64]);
    assert_eq!(ty, Type::I64);
}

#[test]
#[should_panic]
fn add_type_mismatch() {
    Op::Pure(PureOp::Add).result_type(&[Type::I32, Type::I64]);
}

#[test]
#[should_panic]
fn add_float_rejected() {
    Op::Pure(PureOp::Add).result_type(&[Type::F64, Type::F64]);
}

#[test]
fn sub_i64() {
    assert_eq!(
        Op::Pure(PureOp::Sub).result_type(&[Type::I64, Type::I64]),
        Type::I64
    );
}

#[test]
fn mul_i16() {
    assert_eq!(
        Op::Pure(PureOp::Mul).result_type(&[Type::I16, Type::I16]),
        Type::I16
    );
}

#[test]
fn udiv_i32() {
    assert_eq!(
        Op::Pure(PureOp::UDiv).result_type(&[Type::I32, Type::I32]),
        Type::I32
    );
}

#[test]
fn urem_i8() {
    assert_eq!(
        Op::Pure(PureOp::URem).result_type(&[Type::I8, Type::I8]),
        Type::I8
    );
}

// ── Bitwise ───────────────────────────────────────────────────────────────

#[test]
fn and_i64() {
    assert_eq!(
        Op::Pure(PureOp::And).result_type(&[Type::I64, Type::I64]),
        Type::I64
    );
}

#[test]
fn xor_i32() {
    assert_eq!(
        Op::Pure(PureOp::Xor).result_type(&[Type::I32, Type::I32]),
        Type::I32
    );
}

#[test]
fn shl_different_widths() {
    // shift amount can differ from value type
    let ty = Op::Pure(PureOp::Shl).result_type(&[Type::I64, Type::I8]);
    assert_eq!(ty, Type::I64);
}

#[test]
fn sar_i32() {
    assert_eq!(
        Op::Pure(PureOp::Sar).result_type(&[Type::I32, Type::I32]),
        Type::I32
    );
}

// ── Conversion ────────────────────────────────────────────────────────────

#[test]
fn sext_i32_to_i64() {
    assert_eq!(
        Op::Pure(PureOp::Sext(Type::I64)).result_type(&[Type::I32]),
        Type::I64
    );
}

#[test]
fn zext_i8_to_i64() {
    assert_eq!(
        Op::Pure(PureOp::Zext(Type::I64)).result_type(&[Type::I8]),
        Type::I64
    );
}

#[test]
fn trunc_i64_to_i32() {
    assert_eq!(
        Op::Pure(PureOp::Trunc(Type::I32)).result_type(&[Type::I64]),
        Type::I32
    );
}

#[test]
fn bitcast_i64_to_f64() {
    assert_eq!(
        Op::Pure(PureOp::Bitcast(Type::F64)).result_type(&[Type::I64]),
        Type::F64
    );
}

// ── Constants ─────────────────────────────────────────────────────────────

#[test]
fn iconst_i64() {
    assert_eq!(
        Op::Pure(PureOp::Iconst(42, Type::I64)).result_type(&[]),
        Type::I64
    );
}

#[test]
fn iconst_i32() {
    assert_eq!(
        Op::Pure(PureOp::Iconst(0, Type::I32)).result_type(&[]),
        Type::I32
    );
}

#[test]
fn fconst_is_f64() {
    assert_eq!(
        Op::Pure(PureOp::Fconst(0u64, Type::F64)).result_type(&[]),
        Type::F64
    );
}

#[test]
fn fconst_is_f32() {
    assert_eq!(
        Op::Pure(PureOp::Fconst(0u64, Type::F32)).result_type(&[]),
        Type::F32
    );
}

// ── Comparison ────────────────────────────────────────────────────────────

#[test]
fn icmp_produces_flags() {
    assert_eq!(
        Op::Pure(PureOp::Icmp(CondCode::Slt)).result_type(&[Type::I64, Type::I64]),
        Type::Flags
    );
}

#[test]
fn icmp_eq_i32() {
    assert_eq!(
        Op::Pure(PureOp::Icmp(CondCode::Eq)).result_type(&[Type::I32, Type::I32]),
        Type::Flags
    );
}

#[test]
#[should_panic]
fn icmp_type_mismatch() {
    Op::Pure(PureOp::Icmp(CondCode::Eq)).result_type(&[Type::I32, Type::I64]);
}

// ── FP ops ────────────────────────────────────────────────────────────────

#[test]
fn fadd_f64() {
    assert_eq!(
        Op::Pure(PureOp::Fadd).result_type(&[Type::F64, Type::F64]),
        Type::F64
    );
}

#[test]
fn fsqrt_f64() {
    assert_eq!(Op::Pure(PureOp::Fsqrt).result_type(&[Type::F64]), Type::F64);
}

#[test]
#[should_panic]
fn fadd_wrong_type() {
    Op::Pure(PureOp::Fadd).result_type(&[Type::I64, Type::I64]);
}

// ── Select ────────────────────────────────────────────────────────────────

#[test]
fn select_i64() {
    let ty =
        Op::Pure(PureOp::Select(CondCode::Ne)).result_type(&[Type::Flags, Type::I64, Type::I64]);
    assert_eq!(ty, Type::I64);
}

#[test]
#[should_panic]
fn select_branch_mismatch() {
    Op::Pure(PureOp::Select(CondCode::Ne)).result_type(&[Type::Flags, Type::I32, Type::I64]);
}

// ── Projections ───────────────────────────────────────────────────────────

#[test]
fn proj0_pair() {
    let pair = Type::Pair(Box::new(Type::I64), Box::new(Type::Flags));
    assert_eq!(Op::Pure(PureOp::Proj0).result_type(&[pair]), Type::I64);
}

#[test]
fn proj1_pair() {
    let pair = Type::Pair(Box::new(Type::I64), Box::new(Type::Flags));
    assert_eq!(Op::Pure(PureOp::Proj1).result_type(&[pair]), Type::Flags);
}

#[test]
#[should_panic]
fn proj0_non_pair() {
    Op::Pure(PureOp::Proj0).result_type(&[Type::I64]);
}

// ── x86-64 machine ops ────────────────────────────────────────────────────

#[test]
fn x86add_produces_pair() {
    let ty = Op::Mach(MachOp::X86Add).result_type(&[Type::I64, Type::I64]);
    assert_eq!(ty, Type::Pair(Box::new(Type::I64), Box::new(Type::Flags)));
}

#[test]
fn x86sub_produces_pair() {
    let ty = Op::Mach(MachOp::X86Sub).result_type(&[Type::I64, Type::I64]);
    assert_eq!(ty, Type::Pair(Box::new(Type::I64), Box::new(Type::Flags)));
}

#[test]
fn x86and_i32() {
    let ty = Op::Mach(MachOp::X86And).result_type(&[Type::I32, Type::I32]);
    assert_eq!(ty, Type::Pair(Box::new(Type::I32), Box::new(Type::Flags)));
}

#[test]
fn x86shl_produces_pair() {
    let ty = Op::Mach(MachOp::X86Shl).result_type(&[Type::I64, Type::I8]);
    assert_eq!(ty, Type::Pair(Box::new(Type::I64), Box::new(Type::Flags)));
}

#[test]
fn x86lea2_i64() {
    assert_eq!(
        Op::Mach(MachOp::X86Lea2).result_type(&[Type::I64, Type::I64]),
        Type::I64
    );
}

#[test]
fn x86lea3_i64() {
    assert_eq!(
        Op::Mach(MachOp::X86Lea3 { scale: 2 }).result_type(&[Type::I64, Type::I64]),
        Type::I64
    );
}

#[test]
fn x86lea4_i64() {
    assert_eq!(
        Op::Mach(MachOp::X86Lea4 { scale: 4, disp: 16 }).result_type(&[Type::I64, Type::I64]),
        Type::I64
    );
}

#[test]
fn x86imul3_pair() {
    let ty = Op::Mach(MachOp::X86Imul3).result_type(&[Type::I64, Type::I64]);
    assert_eq!(ty, Type::Pair(Box::new(Type::I64), Box::new(Type::Flags)));
}

#[test]
fn x86cmov_i64() {
    let ty =
        Op::Mach(MachOp::X86Cmov(CondCode::Ne)).result_type(&[Type::Flags, Type::I64, Type::I64]);
    assert_eq!(ty, Type::I64);
}

#[test]
fn x86setcc_i8() {
    assert_eq!(
        Op::Mach(MachOp::X86Setcc(CondCode::Eq)).result_type(&[Type::Flags]),
        Type::I8
    );
}

#[test]
fn addr_i64() {
    assert_eq!(
        Op::Pure(PureOp::Addr { scale: 4, disp: 8 }).result_type(&[Type::I64, Type::I64]),
        Type::I64
    );
}

#[test]
#[should_panic]
fn x86add_flags_rejected() {
    Op::Mach(MachOp::X86Add).result_type(&[Type::Flags, Type::Flags]);
}

#[test]
#[should_panic]
fn x86cmov_wrong_flags() {
    Op::Mach(MachOp::X86Cmov(CondCode::Eq)).result_type(&[Type::I64, Type::I64, Type::I64]);
}

// ── ClassId sentinel ──────────────────────────────────────────────────────

#[test]
fn classid_none_is_max() {
    assert_eq!(ClassId::NONE, ClassId(u32::MAX));
}
