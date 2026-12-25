//! The program's types as debuggers are told of them.

use std::collections::HashMap;

use blitzgen::ir::source::{BitRange, Encoding, Member, SourceType, SourceTypeId};

use crate::ast::CType;

use crate::layout::{Field, StructRegistry};

/// The types described so far.
#[derive(Default)]
pub(super) struct SourceTypes {
    ids: HashMap<CType, SourceTypeId>,
    pub(super) types: Vec<SourceType>,
}

impl SourceTypes {
    /// The id of the type of an object or a function, which is described with all it is made of.
    pub(super) fn id(&mut self, ty: &CType, structs: &StructRegistry) -> SourceTypeId {
        if let Some(&id) = self.ids.get(ty) {
            return id;
        }
        // A struct can point to itself, so it has its id before its members are looked
        // at.
        let id = SourceTypeId(self.types.len() as u32);
        self.ids.insert(ty.clone(), id);
        self.types.push(SourceType::Pointer(None));
        self.types[id.0 as usize] = self.describe(ty, structs);
        id
    }

    fn describe(&mut self, ty: &CType, structs: &StructRegistry) -> SourceType {
        let (name, encoding) = match ty {
            CType::Char => ("char", Encoding::SignedChar),
            CType::Short => ("short", Encoding::Signed),
            CType::Int => ("int", Encoding::Signed),
            CType::Long => ("long", Encoding::Signed),
            CType::UChar => ("unsigned char", Encoding::UnsignedChar),
            CType::UShort => ("unsigned short", Encoding::Unsigned),
            CType::UInt => ("unsigned int", Encoding::Unsigned),
            CType::ULong => ("unsigned long", Encoding::Unsigned),
            CType::Int128 => ("__int128", Encoding::Signed),
            CType::UInt128 => ("__int128 unsigned", Encoding::Unsigned),
            CType::Float => ("float", Encoding::Float),
            CType::Double => ("double", Encoding::Float),
            CType::Ptr(target) => {
                let is_void = **target == CType::Void;
                return SourceType::Pointer((!is_void).then(|| self.id(target, structs)));
            }
            CType::Array(element, count) => {
                return SourceType::Array {
                    element: self.id(element, structs),
                    count: *count as u32,
                };
            }
            CType::Function(function) => {
                let ret = Some(&function.ret).filter(|ret| **ret != CType::Void);
                return SourceType::Function {
                    ret: ret.map(|ret| self.id(ret, structs)),
                    params: function
                        .params
                        .iter()
                        .map(|param| self.id(param, structs))
                        .collect(),
                    variadic: function.variadic,
                };
            }
            CType::Volatile(ty) => return SourceType::Volatile(self.id(ty, structs)),
            CType::Struct(name) => {
                let layout = structs.get(name).expect("an object's struct is defined");
                let mut member = |field: &Field| Member {
                    name: field.name.clone(),
                    ty: self.id(&field.ty, structs),
                    offset: field.offset,
                    bits: field.bits.map(|bits| BitRange {
                        start: bits.start,
                        width: bits.width,
                    }),
                };
                return SourceType::Struct {
                    // The parser's own names for those without one are not C's.
                    name: if name.starts_with('<') {
                        String::new()
                    } else {
                        name.clone()
                    },
                    is_union: layout.is_union,
                    size: layout.byte_size,
                    members: layout.fields.iter().map(&mut member).collect(),
                };
            }
            CType::Void => unreachable!("no object has type void"),
        };
        SourceType::Base {
            name: name.to_string(),
            size: ty.bit_width() / 8,
            encoding,
        }
    }
}
