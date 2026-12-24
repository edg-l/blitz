//! Processor instructions that a function asks for by name, because no operation of the IR
//! means what they do.

use super::machine_code::MachineCode;
use super::types::Type;
use crate::x86::reg::Reg;

/// An instruction for [`FunctionBuilder::instruction`].
///
/// All but `Pause` and `Rdtsc` are for kernels: a program that runs one is killed.
///
/// [`FunctionBuilder::instruction`]: super::builder::FunctionBuilder::instruction
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instruction {
    /// Reads a value of 8, 16 or 32 bits from a port. The operand is the port.
    In,
    /// Writes a value of 8, 16 or 32 bits to a port. The operands are the port and the value.
    Out,
    /// Keeps interrupts from arriving.
    Cli,
    /// Lets interrupts arrive, from after the next instruction on.
    Sti,
    /// Waits for the next interrupt.
    Hlt,
    /// Sets the interrupt descriptor table. The operand is the address of its limit, two
    /// bytes, with its address, eight bytes, right behind.
    Lidt,
    /// Tells the processor that the loop it is in waits for another thread.
    Pause,
    /// Reads the 64-bit time-stamp counter. It can run before instructions in front of it are
    /// done.
    Rdtsc,
}

impl Instruction {
    /// Returns the instruction as machine code, for a value of type `ty` where it moves one.
    ///
    /// # Panics
    ///
    /// If no port has values of type `ty`.
    pub(super) fn machine_code(self, ty: &Type) -> MachineCode {
        let (code, inputs, output, clobbers): (Vec<u8>, &[Reg], Option<Reg>, &[Reg]) = match self {
            Instruction::In => (port_access(0xEC, ty), &[Reg::RDX], Some(Reg::RAX), &[]),
            Instruction::Out => (port_access(0xEE, ty), &[Reg::RDX, Reg::RAX], None, &[]),
            Instruction::Cli => (vec![0xFA], &[], None, &[]),
            Instruction::Sti => (vec![0xFB], &[], None, &[]),
            Instruction::Hlt => (vec![0xF4], &[], None, &[]),
            // lidt [rax]
            Instruction::Lidt => (vec![0x0F, 0x01, 0x18], &[Reg::RAX], None, &[]),
            Instruction::Pause => (vec![0xF3, 0x90], &[], None, &[]),
            Instruction::Rdtsc => {
                // The halves come in EDX and EAX: rdtsc; shl rdx, 32; or rax, rdx
                let code = [0x0F, 0x31, 0x48, 0xC1, 0xE2, 0x20, 0x48, 0x09, 0xD0];
                (code.into(), &[], Some(Reg::RAX), &[Reg::RDX])
            }
        };
        MachineCode {
            code,
            relocations: Vec::new(),
            inputs: inputs.into(),
            output,
            clobbers: clobbers.into(),
            uses_stack: false,
        }
    }
}

/// `in` or `out` with the port in DX, given the opcode that moves one byte.
fn port_access(byte: u8, ty: &Type) -> Vec<u8> {
    match ty {
        Type::I8 => vec![byte],
        Type::I16 => vec![0x66, byte + 1],
        Type::I32 => vec![byte + 1],
        _ => panic!("a port has values of 8, 16 or 32 bits, not {ty:?}"),
    }
}
