//! The arguments behind the `...` of a function, and lists of them (System V AMD64 ABI,
//! section 3.5.7).

use blitzgen::ir::builder::Value;
use blitzgen::ir::call_conv::{ArgType, CallConv};
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::types::Type;

use crate::ast::{CType, SpannedExpr};
use crate::error::TinyErr;
use crate::lexer::Span;

use super::convention::{Convention, INT_REGS, Part, SSE_REGS, parts_of};
use super::int128::wide_parts;
use super::{FnCtx, err};

/// The struct a `va_list` is an array of one of.
pub(crate) const VA_LIST_TAG: &str = "__va_list_tag";

// Where its members are.
const GP_OFFSET: u32 = 0;
const FP_OFFSET: u32 = 4;
const OVERFLOW_AREA: u32 = 8;
const SAVE_AREA: u32 = 16;

/// The bytes of the save area that hold the integer registers. The SSE registers follow.
const INT_BYTES: u32 = INT_REGS as u32 * 8;
const SAVE_BYTES: u32 = INT_BYTES + SSE_REGS as u32 * 16;

/// Where a function finds its unnamed arguments.
#[derive(Clone, Copy)]
pub(super) struct Unnamed {
    /// Holds every argument register that no named parameter took.
    save_area: Value,
    /// The first unnamed argument on the stack.
    on_stack: Value,
    /// How many registers of each kind the named parameters took.
    taken: (usize, usize),
}

impl Convention {
    /// What a function with `...` receives behind its named parameters: the argument
    /// registers that are left, and then the address of the stack arguments that are left,
    /// as a copy of no bytes.
    pub(super) fn unnamed_types(&self, sse: bool) -> Vec<ArgType> {
        let (ints, floats) = self.taken;
        let floats = if sse { SSE_REGS - floats } else { 0 };
        let ints = std::iter::repeat_n(Type::I64, INT_REGS - ints);
        ints.chain(std::iter::repeat_n(Type::F64, floats))
            .map(ArgType::Value)
            .chain([ArgType::Copy { bytes: 0 }])
            .collect()
    }
}

impl FnCtx<'_> {
    /// Saves what [`Convention::unnamed_types`] describes. The caller says in AL whether it
    /// passed anything in SSE registers, and saving them regardless reads nothing it may not.
    pub(super) fn save_unnamed(&mut self, convention: &Convention, values: &[Value]) {
        let (&on_stack, registers) = values.split_last().expect("the stack's address is last");
        let (ints, floats) = convention.taken;
        let (int_values, float_values) = registers.split_at(INT_REGS - ints);
        let slot = self.builder.create_stack_slot(SAVE_BYTES, 16);
        let save_area = self.builder.stack_addr(slot);
        for (&value, at) in int_values.iter().zip((ints as u32 * 8..).step_by(8)) {
            self.store_at(save_area, at, value);
        }
        let first = INT_BYTES + floats as u32 * 16;
        for (&value, at) in float_values.iter().zip((first..).step_by(16)) {
            self.store_at(save_area, at, value);
        }
        self.unnamed = Some(Unnamed {
            save_area,
            on_stack,
            taken: convention.taken,
        });
    }

    /// Compiles a call of `va_start`, `va_end` or `va_copy`, or returns `None` if `name` is
    /// none of them.
    pub(super) fn compile_va_call(
        &mut self,
        name: &str,
        args: &[SpannedExpr],
        span: Span,
    ) -> Result<Option<(Value, CType)>, TinyErr> {
        let arity = match name {
            "__builtin_va_start" | "__builtin_va_copy" => 2,
            "__builtin_va_end" => 1,
            _ => return Ok(None),
        };
        if args.len() != arity {
            let msg = format!("'{name}' expects {arity} argument(s), got {}", args.len());
            return Err(err(span, msg));
        }
        let list = self.va_list(&args[0])?;
        match name {
            // The second argument names the last parameter, and is not evaluated.
            "__builtin_va_start" => {
                let msg = "va_start in a function without '...'";
                let unnamed = self.unnamed.ok_or_else(|| err(span, msg))?;
                let (ints, floats) = unnamed.taken;
                let used = [
                    (GP_OFFSET, ints as i64 * 8),
                    (FP_OFFSET, i64::from(INT_BYTES) + floats as i64 * 16),
                ];
                for (at, offset) in used {
                    let offset = self.builder.iconst(offset, Type::I32);
                    self.store_at(list, at, offset);
                }
                self.store_at(list, OVERFLOW_AREA, unnamed.on_stack);
                self.store_at(list, SAVE_AREA, unnamed.save_area);
            }
            "__builtin_va_copy" => {
                let from = self.va_list(&args[1])?;
                for at in [0, 8, 16] {
                    let word = self.load_at(from, at, Type::I64);
                    self.store_at(list, at, word);
                }
            }
            _ => {}
        }
        Ok(Some((self.builder.iconst(0, Type::I32), CType::Int)))
    }

    /// `va_arg(list, ty)`: takes the next argument, of type `ty`, from the list.
    pub(super) fn compile_va_arg(
        &mut self,
        list: &SpannedExpr,
        ty: &CType,
        span: Span,
    ) -> Result<(Value, CType), TinyErr> {
        let ty = ty.unqualified();
        let list = self.va_list(list)?;
        let parts = if ty.is_struct() {
            self.struct_registry.check_complete(ty, span)?;
            parts_of(ty, CallConv::SysV, self.struct_registry)
        } else if ty.is_wide() {
            Some(wide_parts())
        } else {
            let passed_as_is = !ty.is_array() && *ty != CType::Float && ty.promoted() == *ty;
            let Some(scalar) = ty.to_ir_type().filter(|_| passed_as_is) else {
                let msg = format!("no argument behind '...' has the type {ty:?}");
                return Err(err(span, msg));
            };
            Some(vec![Part::whole(scalar)])
        };
        let address = match parts {
            Some(parts) if !parts.is_empty() => self.next_in_registers(list, ty, &parts),
            _ => self.next_on_stack(list, ty),
        };
        let value = match ty.to_ir_type() {
            None if ty.is_wide() => self.load_wide(address),
            Some(scalar) if !ty.is_struct() => self.builder.load(address, scalar),
            // The value of a struct is its address.
            _ => address,
        };
        Ok((value, ty.clone()))
    }

    /// The address of the next argument, whose `parts` are in registers if enough were left.
    fn next_in_registers(&mut self, list: Value, ty: &CType, parts: &[Part]) -> Value {
        let floats = parts.iter().filter(|part| part.ty.is_float()).count() as u32;
        let ints = parts.len() as u32 - floats;
        let on_stack = self.builder.create_block();
        let (found, address) = self.builder.create_block_with_params(&[Type::I64]);

        // Each kind that is needed: where its offset is, how far that goes, and the step.
        let kinds = [
            (ints, GP_OFFSET, INT_BYTES, 8),
            (floats, FP_OFFSET, SAVE_BYTES, 16),
        ];
        let mut offsets = [None; 2];
        for ((count, member, end, step), found) in kinds.into_iter().zip(&mut offsets) {
            if count == 0 {
                continue;
            }
            let offset = self.load_at(list, member, Type::I32);
            let last = self
                .builder
                .iconst(i64::from(end - count * step), Type::I32);
            let fits = self.builder.icmp(CondCode::Ule, offset, last);
            let next = self.builder.create_block();
            self.builder.branch(fits, next, on_stack, &[], &[]);
            self.builder.seal_block(next);
            self.builder.set_block(next);
            *found = Some(offset);
        }
        self.builder.seal_block(on_stack);

        let save_area = self.load_at(list, SAVE_AREA, Type::I64);
        let mut registers = [None; 2];
        for (kind, (count, member, _, step)) in kinds.into_iter().enumerate() {
            let Some(offset) = offsets[kind] else {
                continue;
            };
            let wide = self.builder.zext(offset, Type::I64);
            registers[kind] = Some(self.builder.add(save_area, wide));
            let used = self.builder.iconst(i64::from(count * step), Type::I32);
            let rest = self.builder.add(offset, used);
            self.store_at(list, member, rest);
        }
        let in_registers = match registers {
            [Some(ints), None] => ints,
            [None, Some(floats)] if parts.len() == 1 => floats,
            // The parts are not next to one another.
            [ints, floats] => {
                let whole = self.make_room(ty);
                let (mut int_at, mut float_at) = (0, 0);
                let mut values = Vec::new();
                for part in parts {
                    let (from, at, step) = if part.ty.is_float() {
                        (floats, &mut float_at, 16)
                    } else {
                        (ints, &mut int_at, 8)
                    };
                    let from = from.expect("a part of this kind was counted");
                    values.push(self.load_at(from, *at, part.ty.clone()));
                    *at += step;
                }
                self.store_parts(whole, parts, &values);
                whole
            }
        };
        self.builder.jump(found, &[in_registers]);

        self.builder.set_block(on_stack);
        let passed = self.next_on_stack(list, ty);
        self.builder.jump(found, &[passed]);
        self.builder.seal_block(found);
        self.builder.set_block(found);
        address[0]
    }

    /// The address of the next argument on the stack.
    fn next_on_stack(&mut self, list: Value, ty: &CType) -> Value {
        let bytes = self.struct_registry.size_of(ty).next_multiple_of(8);
        let mut address = self.load_at(list, OVERFLOW_AREA, Type::I64);
        if self.struct_registry.alignment_of(ty) > 8 {
            let above = self.at(address, 15);
            let mask = self.builder.iconst(-16, Type::I64);
            address = self.builder.and(above, mask);
        }
        let next = self.at(address, bytes);
        self.store_at(list, OVERFLOW_AREA, next);
        address
    }

    /// The address of the `va_list` that `expr` is.
    fn va_list(&mut self, expr: &SpannedExpr) -> Result<Value, TinyErr> {
        let (list, ty) = self.compile_expr(expr)?;
        let is_list = ty.is_pointer() && ty.pointee().struct_name() == Some(VA_LIST_TAG);
        if !is_list {
            return Err(err(expr.span, format!("{ty:?} is not a va_list")));
        }
        Ok(list)
    }

    fn load_at(&mut self, base: Value, offset: u32, ty: Type) -> Value {
        let from = self.at(base, offset);
        self.builder.load(from, ty)
    }

    fn store_at(&mut self, base: Value, offset: u32, value: Value) {
        let to = self.at(base, offset);
        self.builder.store(to, value);
    }
}
