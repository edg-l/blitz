//! How structs, unions and the other types lie in memory.

use std::collections::{HashMap, HashSet};

use crate::ast::CType;
use crate::error::TinyErr;
use crate::lexer::Span;

pub struct StructLayout {
    /// The name, type and offset of each member. One without a name is a struct or a union
    /// whose members count as this one's (C17, section 6.7.2.1p13).
    pub fields: Vec<(String, CType, u32)>,
    pub byte_size: u32,
    pub alignment: u32,
    /// Whether the members share their storage.
    pub is_union: bool,
}

/// The structs and unions defined so far, by tag.
#[derive(Default)]
pub struct StructRegistry {
    layouts: HashMap<String, StructLayout>,
}

impl StructRegistry {
    pub fn get(&self, name: &str) -> Option<&StructLayout> {
        self.layouts.get(name)
    }

    /// Lays out the struct or union `name`.
    pub fn define(
        &mut self,
        name: &str,
        fields: Vec<(String, CType)>,
        is_union: bool,
        span: Span,
    ) -> Result<(), TinyErr> {
        let error = |msg| Err(TinyErr::at(span, msg));
        if self.layouts.contains_key(name) {
            return error(format!("duplicate struct definition '{name}'"));
        }
        if fields.is_empty() {
            return error(format!("struct '{name}' has no fields"));
        }
        let mut seen = HashSet::new();
        let (mut offset, mut alignment, mut end) = (0u32, 1, 0);
        let mut laid_out = Vec::new();
        for (field, ty) in fields {
            if !field.is_empty() && !seen.insert(field.clone()) {
                return error(format!("duplicate field '{field}' in struct '{name}'"));
            }
            let mut element = &ty;
            while let CType::Array(inner, _) = element {
                element = inner;
            }
            if *element == CType::Struct(name.to_string()) {
                return error(format!(
                    "struct '{name}' has recursive field '{field}' (use a pointer instead)"
                ));
            }
            if *element == CType::Void {
                return error(format!("field '{field}' has type void"));
            }
            if let CType::Struct(inner) = element
                && !self.layouts.contains_key(inner)
            {
                return error(format!("unknown struct '{inner}'"));
            }
            let align = self.alignment_of(&ty);
            offset = if is_union {
                0
            } else {
                offset.next_multiple_of(align)
            };
            let size = self.size_of(&ty);
            laid_out.push((field, ty, offset));
            offset += size;
            end = end.max(offset);
            alignment = alignment.max(align);
        }
        let layout = StructLayout {
            fields: laid_out,
            byte_size: end.next_multiple_of(alignment),
            alignment,
            is_union,
        };
        self.layouts.insert(name.to_string(), layout);
        Ok(())
    }

    /// The size of an object of the complete type `ty`.
    pub fn size_of(&self, ty: &CType) -> u32 {
        match ty {
            CType::Array(elem, count) => *count as u32 * self.size_of(elem),
            CType::Struct(name) => self.layout_of(name).byte_size,
            CType::Void => panic!("void has no size"),
            _ => ty.bit_width() / 8,
        }
    }

    pub fn alignment_of(&self, ty: &CType) -> u32 {
        match ty {
            CType::Array(elem, _) => self.alignment_of(elem),
            CType::Struct(name) => self.layout_of(name).alignment,
            CType::Void => panic!("void has no alignment"),
            _ => ty.bit_width() / 8,
        }
    }

    fn layout_of(&self, name: &str) -> &StructLayout {
        self.get(name)
            .unwrap_or_else(|| panic!("the struct '{name}' is not defined"))
    }

    /// Whether objects can have the type `ty`: its size is known.
    pub fn check_complete(&self, ty: &CType, span: Span) -> Result<(), TinyErr> {
        match ty {
            CType::Void => Err(TinyErr::at(span, "an object cannot have type void")),
            CType::Function(_) => Err(TinyErr::at(span, "a function is not an object")),
            CType::Array(elem, _) => self.check_complete(elem, span),
            CType::Struct(name) if self.get(name).is_none() => {
                Err(TinyErr::at(span, format!("unknown struct '{name}'")))
            }
            _ => Ok(()),
        }
    }

    /// The offset and type of `field`, looked for in members without a name as well.
    pub fn field(&self, name: &str, field: &str) -> Option<(u32, CType)> {
        self.get(name)?
            .fields
            .iter()
            .find_map(|(member, ty, offset)| match ty {
                _ if member == field => Some((*offset, ty.clone())),
                CType::Struct(inner) if member.is_empty() => {
                    let (within, ty) = self.field(inner, field)?;
                    Some((offset + within, ty))
                }
                _ => None,
            })
    }
}
