//! How the calling conventions pass and return each C type, structs among them.

use blitzgen::ir::builder::{Arg, Value};
use blitzgen::ir::call_conv::{ArgType, CallConv};
use blitzgen::ir::types::Type;

use crate::ast::{CType, FunctionType};
use crate::error::TinyErr;
use crate::layout::StructRegistry;
use crate::lexer::Span;

use super::int128::wide_parts;
use super::structs::emit_struct_copy;
use super::{FnCtx, err};

/// The integer and the SSE registers that pass arguments (System V AMD64 ABI, section 3.2.3).
pub(super) const INT_REGS: usize = 6;
pub(super) const SSE_REGS: usize = 8;

/// Up to eight bytes of a struct, which one register holds.
#[derive(Debug, Clone)]
pub(super) struct Part {
    offset: u32,
    bytes: u32,
    pub(super) ty: Type,
}

impl Part {
    /// A scalar, which is the only part it has.
    pub(super) fn whole(ty: Type) -> Self {
        let bytes = ty.byte_size().expect("a scalar has a size") as u32;
        Part {
            offset: 0,
            bytes,
            ty,
        }
    }

    /// The eight bytes at `offset`.
    pub(super) fn word(offset: u32) -> Self {
        Part {
            offset,
            bytes: 8,
            ty: Type::I64,
        }
    }
}

/// How an argument is passed.
#[derive(Debug, Clone)]
pub(super) enum Passing {
    Scalar(Type),
    /// A struct in registers.
    Parts(Vec<Part>),
    /// A copy of a struct on the stack, of its size in whole eightbytes.
    OnStack {
        bytes: u32,
        /// Eight bytes are left empty before it, which make it start at a multiple of 16
        /// (System V AMD64 ABI, section 3.2.3). They are passed as a copy of their own.
        padded: bool,
    },
    /// The address of a copy the caller made, which is the callee's to change.
    ByAddress,
}

/// How a result is returned.
#[derive(Debug, Clone)]
pub(super) enum Returning {
    Nothing,
    Scalar(Type),
    Parts(Vec<Part>),
    /// Written to the address the caller passes ahead of the arguments, which is returned.
    ByAddress,
}

/// Where the arguments and the result of a function are.
#[derive(Debug, Clone)]
pub(super) struct Convention {
    pub(super) params: Vec<Passing>,
    pub(super) returning: Returning,
    /// How many integer and SSE registers the parameters take.
    pub(super) taken: (usize, usize),
}

impl Convention {
    /// The convention of a call of `function` with arguments of the types `args`, which are
    /// more than its parameters where it takes `...`.
    pub(super) fn new(
        function: &FunctionType,
        args: &[CType],
        structs: &StructRegistry,
        span: Span,
    ) -> Result<Self, TinyErr> {
        for ty in args.iter().chain([&function.ret]) {
            if ty.is_struct() {
                structs.check_complete(ty, span)?;
            }
        }
        let conv = function.conv;
        let mut types = args.iter().chain([&function.ret]);
        if conv != CallConv::SysV && types.any(CType::is_wide) {
            let msg = "__int128 is passed by the System V convention only";
            return Err(err(span, msg));
        }
        let returning = match &function.ret {
            CType::Void => Returning::Nothing,
            ty if ty.is_struct() => match parts_of(ty, conv, structs) {
                Some(parts) => Returning::Parts(parts),
                None => Returning::ByAddress,
            },
            ty if ty.is_wide() => Returning::Parts(wide_parts()),
            ty => Returning::Scalar(scalar(ty)),
        };
        let (mut ints, mut floats) = (0, 0);
        if matches!(returning, Returning::ByAddress) {
            ints += 1;
        }
        let mut take = |types: &[&Type]| {
            let sse = types.iter().filter(|ty| ty.is_float()).count();
            let int = types.len() - sse;
            let fits = ints + int <= INT_REGS && floats + sse <= SSE_REGS;
            if fits {
                ints += int;
                floats += sse;
            }
            fits
        };
        // Where the next argument on the stack goes.
        let mut stack = 0;
        let params = args.iter().map(|ty| {
            if !ty.is_struct() && !ty.is_wide() {
                let ty = scalar(ty);
                if !take(&[&ty]) {
                    stack += 8;
                }
                return Passing::Scalar(ty);
            }
            let parts = if ty.is_wide() {
                Some(wide_parts())
            } else {
                parts_of(ty, conv, structs)
            };
            if conv == CallConv::Win64 {
                return parts.map_or(Passing::ByAddress, Passing::Parts);
            }
            // A struct is in registers as a whole or not at all, and a later argument can
            // still get those it does not fit.
            match parts {
                Some(parts) if take(&parts.iter().map(|part| &part.ty).collect::<Vec<_>>()) => {
                    Passing::Parts(parts)
                }
                _ => {
                    let bytes = structs.size_of(ty).next_multiple_of(8);
                    let padded = structs.alignment_of(ty) > 8 && stack % 16 != 0;
                    stack += bytes + if padded { 8 } else { 0 };
                    Passing::OnStack { bytes, padded }
                }
            }
        });
        let params = params.collect();
        Ok(Convention {
            params,
            returning,
            taken: (ints, floats),
        })
    }

    /// The parameters of the function in the IR.
    pub(super) fn param_types(&self) -> Vec<ArgType> {
        let address = matches!(self.returning, Returning::ByAddress).then_some(Type::I64);
        let mut types: Vec<ArgType> = address.into_iter().map(ArgType::Value).collect();
        for passing in &self.params {
            match passing {
                Passing::Scalar(ty) => types.push(ty.clone().into()),
                Passing::Parts(parts) => {
                    types.extend(parts.iter().map(|part| ArgType::Value(part.ty.clone())));
                }
                Passing::OnStack { bytes, padded } => {
                    types.extend(padded.then_some(ArgType::Copy { bytes: 8 }));
                    types.push(ArgType::Copy { bytes: *bytes });
                }
                Passing::ByAddress => types.push(Type::I64.into()),
            }
        }
        types
    }
}

impl Returning {
    /// The results of the function in the IR.
    pub(super) fn types(&self) -> Vec<Type> {
        match self {
            Returning::Nothing => Vec::new(),
            Returning::Scalar(ty) => vec![ty.clone()],
            Returning::Parts(parts) => parts.iter().map(|part| part.ty.clone()).collect(),
            Returning::ByAddress => vec![Type::I64],
        }
    }
}

fn scalar(ty: &CType) -> Type {
    ty.to_ir_type().expect("a scalar type")
}

/// The registers' worth of parts a struct of type `ty` is passed in, or `None` if it is
/// passed in memory.
pub(super) fn parts_of(ty: &CType, conv: CallConv, structs: &StructRegistry) -> Option<Vec<Part>> {
    let size = structs.size_of(ty);
    if conv == CallConv::Win64 {
        // One integer register, whatever the members are.
        return matches!(size, 1 | 2 | 4 | 8).then(|| {
            vec![Part {
                offset: 0,
                bytes: size,
                ty: Type::I64,
            }]
        });
    }
    if size > 16 || !structs.is_aligned(ty, 0) {
        return None;
    }
    let mut holds_integer = [false; 2];
    find_integers(ty, 0, structs, &mut holds_integer);
    let part = |offset: u32| {
        let bytes = (size - offset).min(8);
        let ty = match (holds_integer[offset as usize / 8], bytes) {
            (true, _) => Type::I64,
            (false, 4) => Type::F32,
            (false, _) => Type::F64,
        };
        Part { offset, bytes, ty }
    };
    Some((0..size).step_by(8).map(part).collect())
}

/// Notes which eightbytes of an object of type `ty` at `offset` hold a part of an integer or
/// a pointer: those are of class INTEGER, whatever else they hold.
fn find_integers(ty: &CType, offset: u32, structs: &StructRegistry, found: &mut [bool; 2]) {
    match ty.unqualified() {
        CType::Array(elem, count) => {
            let size = structs.size_of(elem);
            for n in 0..*count as u32 {
                find_integers(elem, offset + n * size, structs, found);
            }
        }
        CType::Struct(name) => {
            let layout = structs.get(name).expect("the struct is complete");
            for field in &layout.fields {
                find_integers(&field.ty, offset + field.offset, structs, found);
            }
        }
        ty if ty.is_float() => {}
        ty if ty.is_wide() => *found = [true; 2],
        _ => found[offset as usize / 8] = true,
    }
}

impl FnCtx<'_> {
    pub(super) fn at(&mut self, base: Value, offset: u32) -> Value {
        if offset == 0 {
            return base;
        }
        let offset = self.builder.iconst(offset.into(), Type::I64);
        self.builder.add(base, offset)
    }

    /// Makes room for an object of type `ty` in whole eightbytes, and returns its address.
    pub(super) fn make_room(&mut self, ty: &CType) -> Value {
        let size = self.struct_registry.size_of(ty).next_multiple_of(8);
        let align = self.struct_registry.alignment_of(ty).max(8);
        let slot = self.builder.create_stack_slot(size, align);
        self.builder.stack_addr(slot)
    }

    /// Reads the parts of the struct at `addr`, and no byte behind it.
    pub(super) fn load_parts(&mut self, addr: Value, parts: &[Part]) -> Vec<Value> {
        parts
            .iter()
            .map(|part| self.load_part(addr, part))
            .collect()
    }

    fn load_part(&mut self, addr: Value, part: &Part) -> Value {
        if part.ty != Type::I64 || part.bytes == 8 {
            let from = self.at(addr, part.offset);
            return self.builder.load(from, part.ty.clone());
        }
        let mut whole = None;
        let mut done = 0;
        for (ty, width) in [(Type::I32, 4), (Type::I16, 2), (Type::I8, 1)] {
            if part.bytes - done < width {
                continue;
            }
            let from = self.at(addr, part.offset + done);
            let piece = self.builder.load(from, ty);
            let piece = self.builder.zext(piece, Type::I64);
            whole = Some(match whole {
                None => piece,
                Some(low) => {
                    let by = self.builder.iconst(i64::from(done) * 8, Type::I64);
                    let high = self.builder.shl(piece, by);
                    self.builder.or(low, high)
                }
            });
            done += width;
        }
        whole.expect("a part has bytes")
    }

    /// Writes the parts of a struct to `addr`, where there is room for whole eightbytes.
    pub(super) fn store_parts(&mut self, addr: Value, parts: &[Part], values: &[Value]) {
        for (part, &value) in parts.iter().zip(values) {
            let to = self.at(addr, part.offset);
            self.builder.store(to, value);
        }
    }

    /// Adds what passes the struct of type `ty` at `addr` to `args`.
    pub(super) fn pass_struct(
        &mut self,
        addr: Value,
        ty: &CType,
        passing: &Passing,
        args: &mut Vec<Arg>,
        span: Span,
    ) -> Result<(), TinyErr> {
        let size = self.struct_registry.size_of(ty);
        match passing {
            Passing::Parts(parts) => {
                args.extend(self.load_parts(addr, parts).into_iter().map(Arg::Value));
            }
            Passing::OnStack { bytes, padded } => {
                if *padded {
                    // What is in the empty bytes does not matter.
                    let address = addr;
                    args.push(Arg::CopyOf { address, bytes: 8 });
                }
                // The call copies whole eightbytes, which can be more than the object has.
                let address = if *bytes == size {
                    addr
                } else {
                    self.copy_of(addr, ty, span)?
                };
                args.push(Arg::CopyOf {
                    address,
                    bytes: *bytes,
                });
            }
            Passing::ByAddress => args.push(Arg::Value(self.copy_of(addr, ty, span)?)),
            Passing::Scalar(_) => unreachable!("a struct is not a scalar"),
        }
        Ok(())
    }

    fn copy_of(&mut self, addr: Value, ty: &CType, span: Span) -> Result<Value, TinyErr> {
        let copy = self.make_room(ty);
        let name = ty.struct_name().expect("a struct");
        emit_struct_copy(self, copy, addr, name, span)?;
        Ok(copy)
    }

    /// `return value;`, for a value of type `ty`.
    pub(super) fn compile_return(
        &mut self,
        value: Value,
        ty: &CType,
        span: Span,
    ) -> Result<(), TinyErr> {
        let expected = self.fn_return_type.clone();
        if (ty.is_struct() || expected.is_struct()) && *ty != expected {
            let msg = format!("returning {ty:?} from a function that returns {expected:?}");
            return Err(err(span, msg));
        }
        match self.returning.clone() {
            Returning::Nothing => self.builder.ret(None),
            Returning::Scalar(_) => {
                let converted = self.emit_convert(value, ty, &expected);
                self.builder.ret(Some(converted));
            }
            Returning::Parts(_) if expected.is_wide() => {
                let converted = self.emit_convert(value, ty, &expected);
                self.builder.ret_values(&self.halves_of(converted));
            }
            Returning::Parts(parts) => {
                let values = self.load_parts(value, &parts);
                self.builder.ret_values(&values);
            }
            Returning::ByAddress => {
                let to = self.result_address.expect("the caller passes an address");
                let name = expected.struct_name().expect("a struct");
                emit_struct_copy(self, to, value, name, span)?;
                self.builder.ret(Some(to));
            }
        }
        Ok(())
    }

    /// Ends a function that runs off its end: what it returns is not to be used
    /// (C17, section 6.9.1p12).
    pub(super) fn return_zeros(&mut self) {
        let types = self.returning.types();
        let zeros: Vec<Value> = types
            .into_iter()
            .map(|ty| match ty {
                Type::F32 => self.builder.fconst_f32(0.0),
                Type::F64 => self.builder.fconst(0.0),
                ty => self.builder.iconst(0, ty),
            })
            .collect();
        self.builder.ret_values(&zeros);
    }
}
