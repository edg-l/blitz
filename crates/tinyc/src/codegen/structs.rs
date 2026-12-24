use blitzgen::ir::builder::Value;
use blitzgen::ir::types::Type;

use crate::ast::CType;
use crate::error::TinyErr;
use crate::layout::{Field, StructRegistry};
use crate::lexer::Span;

use super::{FnCtx, err};

pub(super) fn resolve_field(
    registry: &StructRegistry,
    struct_name: &str,
    field_name: &str,
    span: Span,
) -> Result<Field, TinyErr> {
    if registry.get(struct_name).is_none() {
        return Err(err(span, format!("unknown struct '{struct_name}'")));
    }
    registry.field(struct_name, field_name).ok_or_else(|| {
        let msg = format!("struct '{struct_name}' has no field '{field_name}'");
        err(span, msg)
    })
}

pub(super) fn emit_struct_copy(
    ctx: &mut FnCtx,
    dst_addr: Value,
    src_addr: Value,
    struct_name: &str,
    span: Span,
) -> Result<(), TinyErr> {
    let layout = ctx.struct_registry.get(struct_name).ok_or_else(|| {
        err(
            span,
            format!("unknown struct '{struct_name}' in emit_struct_copy"),
        )
    })?;
    if layout.is_union {
        let size = layout.byte_size;
        copy_bytes(ctx, dst_addr, src_addr, size);
        return Ok(());
    }
    let fields: Vec<_> = layout.fields.clone();
    for field in &fields {
        let fty = &field.ty;
        let offset_val = ctx.builder.iconst(field.offset.into(), Type::I64);
        let src_field = ctx.builder.add(src_addr, offset_val);
        let dst_field = ctx.builder.add(dst_addr, offset_val);
        if let Some(bits) = field.bits {
            if fty.is_volatile() {
                let msg = "copying a struct that holds a volatile bit-field is not supported";
                return Err(err(span, msg));
            }
            // The other bits in those bytes are of bit-fields that are copied as well.
            copy_bytes(ctx, dst_field, src_field, bits.bytes());
        } else if fty.is_array() {
            let mut elem = fty;
            while elem.is_array() {
                elem = elem.array_element();
            }
            if elem.is_volatile() {
                let msg = "copying a struct that holds a volatile array is not supported";
                return Err(err(span, msg));
            }
            copy_bytes(ctx, dst_field, src_field, ctx.struct_registry.size_of(fty));
        } else if let CType::Struct(inner_name) = fty {
            emit_struct_copy(ctx, dst_field, src_field, inner_name, span)?;
        } else {
            let val = ctx.load_object(src_field, fty);
            ctx.store_object(dst_field, fty, val);
        }
    }
    Ok(())
}

/// Copies `size` bytes in the widest steps that fit.
fn copy_bytes(ctx: &mut FnCtx, dst: Value, src: Value, size: u32) {
    let mut pos = 0;
    while pos < size {
        let (ty, width) = match size - pos {
            8.. => (Type::I64, 8),
            4.. => (Type::I32, 4),
            2.. => (Type::I16, 2),
            _ => (Type::I8, 1),
        };
        let (from, to) = if pos > 0 {
            let offset = ctx.builder.iconst(pos.into(), Type::I64);
            (ctx.builder.add(src, offset), ctx.builder.add(dst, offset))
        } else {
            (src, dst)
        };
        let val = ctx.builder.load(from, ty);
        ctx.builder.store(to, val);
        pos += width;
    }
}
