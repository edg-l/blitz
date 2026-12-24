//! Functions that are one processor instruction, by the names gcc or Microsoft's compiler
//! has for them.

use blitzgen::ir::builder::Value;
use blitzgen::ir::call_conv::CallConv;
use blitzgen::ir::instruction::Instruction;
use blitzgen::ir::op::BitEnd;
use blitzgen::ir::types::Type;

use crate::ast::{CType, FunctionType, SpannedExpr};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::{FnCtx, err};

/// The instruction `name` stands for, if it is one, the types of its parameters and that of
/// its result.
fn named(name: &str) -> Option<(Instruction, Vec<CType>, CType)> {
    use CType::{UChar, UInt, ULong, UShort, Void};
    let address = || CType::Ptr(Box::new(Void));
    Some(match name {
        "__builtin_ia32_pause" => (Instruction::Pause, vec![], Void),
        "__builtin_ia32_rdtsc" => (Instruction::Rdtsc, vec![], ULong),
        "__inbyte" => (Instruction::In, vec![UShort], UChar),
        "__inword" => (Instruction::In, vec![UShort], UShort),
        "__indword" => (Instruction::In, vec![UShort], UInt),
        "__outbyte" => (Instruction::Out, vec![UShort, UChar], Void),
        "__outword" => (Instruction::Out, vec![UShort, UShort], Void),
        "__outdword" => (Instruction::Out, vec![UShort, UInt], Void),
        "__lidt" => (Instruction::Lidt, vec![address()], Void),
        "__halt" => (Instruction::Hlt, vec![], Void),
        "_disable" => (Instruction::Cli, vec![], Void),
        "_enable" => (Instruction::Sti, vec![], Void),
        _ => return None,
    })
}

/// The C library function that the gcc built-in `name` is, which nothing has to declare.
pub(super) fn library_builtin(name: &str) -> Option<(&str, FunctionType)> {
    let name = name.strip_prefix("__builtin_")?;
    let address = || CType::Ptr(Box::new(CType::Void));
    let (ret, second) = match name {
        "memcpy" | "memmove" => (address(), address()),
        "memset" => (address(), CType::Int),
        "memcmp" => (CType::Int, address()),
        _ => return None,
    };
    let function = FunctionType {
        ret,
        params: vec![address(), second, CType::ULong],
        variadic: false,
        conv: CallConv::SysV,
    };
    Some((name, function))
}

impl FnCtx<'_> {
    /// Compiles a call of a gcc built-in that is no library function, or returns `None` if
    /// `name` is not one. As there, the number of zeros in 0 is any value.
    pub(super) fn compile_builtin(
        &mut self,
        name: &str,
        args: &[SpannedExpr],
        span: Span,
    ) -> Result<Option<(Value, CType)>, TinyErr> {
        let (end, ty) = match name {
            // Says that control never gets here, which nothing makes use of.
            "__builtin_unreachable" => {
                return Ok(Some((self.builder.iconst(0, Type::I32), CType::Int)));
            }
            "__builtin_ctz" => (BitEnd::Low, CType::UInt),
            "__builtin_ctzl" | "__builtin_ctzll" => (BitEnd::Low, CType::ULong),
            "__builtin_clz" => (BitEnd::High, CType::UInt),
            "__builtin_clzl" | "__builtin_clzll" => (BitEnd::High, CType::ULong),
            _ => return Ok(None),
        };
        let [arg] = args else {
            let message = format!("'{name}' expects 1 argument(s), got {}", args.len());
            return Err(err(span, message));
        };
        let (value, from) = self.compile_expr(arg)?;
        let value = self.emit_convert(value, &from, &ty);
        let bit = match end {
            BitEnd::Low => self.builder.lowest_bit(value),
            BitEnd::High => self.builder.highest_bit(value),
        };
        let bit = self.emit_convert(bit, &ty, &CType::Int);
        let count = match end {
            BitEnd::Low => bit,
            BitEnd::High => {
                let last = i64::from(ty.bit_width() - 1);
                let last = self.builder.iconst(last, Type::I32);
                self.builder.xor(bit, last)
            }
        };
        Ok(Some((count, CType::Int)))
    }

    /// Compiles a call of a function that is an instruction, or returns `None` if `name` is
    /// not one.
    pub(super) fn compile_instruction(
        &mut self,
        name: &str,
        args: &[SpannedExpr],
        span: Span,
    ) -> Result<Option<(Value, CType)>, TinyErr> {
        let Some((instruction, params, returned)) = named(name) else {
            return Ok(None);
        };
        if args.len() != params.len() {
            let message = format!(
                "'{name}' expects {} argument(s), got {}",
                params.len(),
                args.len()
            );
            return Err(err(span, message));
        }
        let mut values = Vec::new();
        for (arg, param) in args.iter().zip(&params) {
            let (value, ty) = self.compile_expr(arg)?;
            values.push(self.emit_convert(value, &ty, param));
        }
        // What is moved: the result, or what goes to a port.
        let moved = returned
            .to_ir_type()
            .or_else(|| params.last()?.to_ir_type());
        let moved = moved.unwrap_or(Type::I64);
        Ok(Some(
            match self.builder.instruction(instruction, &values, moved) {
                Some(result) => (result, returned),
                None => (self.builder.iconst(0, Type::I32), CType::Int),
            },
        ))
    }
}
