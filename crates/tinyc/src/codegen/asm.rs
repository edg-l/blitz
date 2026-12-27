//! Statements of assembly: gcc's `asm`, compiled to one operation of machine code.

use blitzgen::ir::MachineCode;
use blitzgen::ir::builder::Value;
use blitzgen::ir::types::Type;
use blitzgen::x86::reg::Reg;

use crate::asm::{self, AsmOperand, AsmStmt, Registers, clobbered, fill_in};
use crate::assembler::assemble;
use crate::ast::{CType, Expr, SpannedExpr, UnaryOp};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::place::Place;
use super::{FnCtx, err};

/// A register the statement writes and the object its value goes to.
struct Output {
    reg: Reg,
    place: Place,
}

/// The registers the machine code reads, each with its value.
#[derive(Default)]
struct Inputs {
    regs: Vec<Reg>,
    values: Vec<Value>,
}

impl Inputs {
    fn push(&mut self, reg: Reg, value: Value) {
        self.regs.push(reg);
        self.values.push(value);
    }
}

/// How far apart the outputs are that leave the machine code through memory.
const SPILLED_OUTPUT: u32 = 8;

impl FnCtx<'_> {
    pub(super) fn compile_asm(&mut self, stmt: &AsmStmt, span: Span) -> Result<(), TinyErr> {
        let at_stmt = |msg: String| err(span, msg);
        let mut clobbers = clobbered(&stmt.clobbers).map_err(at_stmt)?;
        let own_register = stmt
            .operands()
            .map(|operand| &operand.constraint)
            .filter(|constraint| constraint.matching().is_none());
        let mut registers = Registers::new(&clobbers, own_register).map_err(at_stmt)?;

        let mut inputs = Inputs::default();
        let mut outputs = Vec::new();
        let mut places = Vec::new();
        for operand in &stmt.outputs {
            let place = self.asm_output(operand, &mut registers, &mut inputs, &mut outputs)?;
            places.push((operand.name.as_deref(), place));
        }
        for operand in &stmt.inputs {
            let place = self.asm_input(operand, &places, &mut registers, &mut inputs)?;
            places.push((operand.name.as_deref(), place));
        }
        check_distinct(&inputs.regs, &outputs).map_err(at_stmt)?;

        let mut text = if stmt.has_operands {
            fill_in(&stmt.text, &places).map_err(at_stmt)?
        } else {
            stmt.text.clone()
        };

        // The machine code has one result. Every other output is stored to a slot at its end.
        let mut outputs = outputs.into_iter();
        let first = outputs.next();
        let spilled: Vec<Output> = outputs.collect();
        let slot = if spilled.is_empty() {
            None
        } else {
            let size = SPILLED_OUTPUT * spilled.len() as u32;
            let slot = self.builder.create_stack_slot(size, SPILLED_OUTPUT);
            let base = registers.take_any().map_err(at_stmt)?;
            inputs.push(base, self.builder.stack_addr(slot));
            for (i, output) in spilled.iter().enumerate() {
                let to = asm::spell_store(output.reg, base, SPILLED_OUTPUT * i as u32);
                text.push_str(&format!("\n{to}"));
            }
            Some(slot)
        };
        clobbers.extend(spilled.iter().map(|output| output.reg));

        let uses_stack = asm::uses_stack(&text);
        let assembled = assemble(None, &text).map_err(at_stmt)?;
        let code = MachineCode {
            code: assembled.code,
            relocations: assembled.relocations,
            inputs: inputs.regs,
            output: first.as_ref().map(|output| output.reg),
            clobbers,
            uses_stack,
        };
        let ty = first.as_ref().map_or(Type::I64, |o| o.place.scalar_type());
        let result = self.builder.machine_code(code, &inputs.values, ty);
        if let Some((output, value)) = first.zip(result) {
            self.store_place(&output.place, value);
        }
        for (i, output) in spilled.iter().enumerate() {
            let slot = self.builder.stack_addr(slot.expect("it holds the outputs"));
            let offset = i64::from(SPILLED_OUTPUT) * i as i64;
            let offset = self.builder.iconst(offset, Type::I64);
            let from = self.builder.add(slot, offset);
            let value = self.builder.load(from, output.place.scalar_type());
            self.store_place(&output.place, value);
        }
        Ok(())
    }

    fn asm_output(
        &mut self,
        operand: &AsmOperand,
        registers: &mut Registers,
        inputs: &mut Inputs,
        outputs: &mut Vec<Output>,
    ) -> Result<asm::Place, TinyErr> {
        let at_operand = |msg: String| err(operand.value.span, msg);
        if operand.constraint.is_memory() {
            return self.asm_memory(operand, registers, inputs);
        }
        let place = self.compile_place(&operand.value)?;
        let size = register_size(place.ty()).map_err(at_operand)?;
        let reg = registers.take(&operand.constraint).map_err(at_operand)?;
        if operand.constraint.is_read {
            let value = self.read_scalar(&place);
            inputs.push(reg, value);
        }
        outputs.push(Output { reg, place });
        Ok(asm::Place::Register(reg, size))
    }

    /// `places` are those of the outputs, and of the inputs before this one.
    fn asm_input(
        &mut self,
        operand: &AsmOperand,
        places: &[(Option<&str>, asm::Place)],
        registers: &mut Registers,
        inputs: &mut Inputs,
    ) -> Result<asm::Place, TinyErr> {
        let at_operand = |msg: String| err(operand.value.span, msg);
        let constraint = &operand.constraint;
        if constraint.is_memory() {
            return self.asm_memory(operand, registers, inputs);
        }
        if let Some(value) = constant(&operand.value)
            && constraint.allows_immediate(value)
        {
            return Ok(asm::Place::Immediate(value));
        }
        if constraint.needs_immediate() {
            return Err(at_operand("this operand has to be a constant".into()));
        }
        let reg = match constraint.matching() {
            None => registers.take(constraint).map_err(at_operand)?,
            Some(output) => match places.get(output) {
                Some((_, asm::Place::Register(reg, _))) => *reg,
                _ => return Err(at_operand(format!("operand {output} is in no register"))),
            },
        };
        // The statement is one step to a debugger, however many lines it takes.
        let (value, ty) = self.compile_expr_here(&operand.value)?;
        let size = register_size(&ty).map_err(at_operand)?;
        inputs.push(reg, value);
        Ok(asm::Place::Register(reg, size))
    }

    /// Passes the address of an operand in memory.
    fn asm_memory(
        &mut self,
        operand: &AsmOperand,
        registers: &mut Registers,
        inputs: &mut Inputs,
    ) -> Result<asm::Place, TinyErr> {
        let (addr, _) = self.compile_addr_of(&operand.value)?;
        let reg = registers
            .take_any()
            .map_err(|msg| err(operand.value.span, msg))?;
        inputs.push(reg, addr);
        Ok(asm::Place::Memory(reg))
    }
}

/// Fails if two operands that hold different values are in one register.
fn check_distinct(inputs: &[Reg], outputs: &[Output]) -> Result<(), String> {
    let repeats = |regs: &[Reg]| (1..regs.len()).any(|i| regs[..i].contains(&regs[i]));
    let written: Vec<Reg> = outputs.iter().map(|output| output.reg).collect();
    if repeats(inputs) || repeats(&written) {
        return Err("two operands are in one register".into());
    }
    Ok(())
}

/// The bytes a value of type `ty` takes up in a general register.
fn register_size(ty: &CType) -> Result<usize, String> {
    match ty.to_ir_type() {
        Some(ir) if ir.is_integer() && !ty.is_struct() && !ty.is_array() => {
            Ok(ir.byte_size().expect("an integer has a size"))
        }
        _ => Err(format!("{ty:?} does not go in a general register")),
    }
}

/// The value of a constant written as a number, negated or not.
pub(super) fn constant(expr: &SpannedExpr) -> Option<i64> {
    match &expr.expr {
        Expr::IntLit(constant) => Some(constant.bits as i64),
        Expr::UnaryOp {
            op: UnaryOp::Neg,
            expr,
        } => constant(expr).map(i64::wrapping_neg),
        _ => None,
    }
}
