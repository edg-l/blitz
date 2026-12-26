//! How structs, unions and the other types lie in memory.

use std::collections::{HashMap, HashSet};

use crate::ast::CType;
use crate::error::TinyErr;
use crate::lexer::Span;

/// A member as it is declared.
pub struct MemberDecl {
    /// Empty for one without a name.
    pub name: String,
    pub ty: CType,
    /// How many bits a bit-field has.
    pub width: Option<u32>,
    /// What `_Alignas` or `aligned` asks for past the alignment of the type, or zero.
    pub align: u32,
}

/// What there is to say of a struct or a union beside its members.
#[derive(Clone, Copy, Default)]
pub struct RecordKind {
    pub is_union: bool,
    /// Whether no member is aligned, as `__attribute__((packed))` asks for.
    pub packed: bool,
    /// What `aligned` asks for past the alignment of its members, or zero.
    pub align: u32,
}

/// A member of a struct or a union, and where it is.
#[derive(Clone)]
pub struct Field {
    /// Empty for a struct or a union whose members count as those of the one it is in
    /// (C17, section 6.7.2.1p13).
    pub name: String,
    pub ty: CType,
    /// The first byte that holds a part of it.
    pub offset: u32,
    /// Which bits from that byte on are a bit-field's.
    pub bits: Option<Bits>,
}

/// The bits of a bit-field, counted from the lowest of its first byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bits {
    /// Less than eight.
    pub start: u32,
    pub width: u32,
    /// The bytes of the bit-fields it is adjacent to, itself included. They are one memory
    /// location (C17, section 3.14), and a write to one may write them all.
    pub run: Run,
}

/// Where a run of adjacent bit-fields lies, counted from the first byte of one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// How many bytes of the run are in front.
    pub before: u32,
    /// How many are from there on.
    pub after: u32,
}

impl Bits {
    /// How many bytes hold a part of it: eight at most, since it lies within an object of its
    /// type.
    pub fn bytes(self) -> u32 {
        (self.start + self.width).div_ceil(8)
    }

    /// The pieces in which a write to it takes its bytes, each as where it starts, counted from
    /// the first byte, and its size. Every bit-field of a run gets the same ones. A load right
    /// behind a store to a neighbour would otherwise be wider than the store, and wait until
    /// that is in the cache.
    pub fn units(self) -> impl Iterator<Item = (i32, u32)> {
        let end = self.run.before + self.run.after;
        let mut at = 0;
        let units = std::iter::from_fn(move || {
            let size = [8, 4, 2, 1]
                .into_iter()
                .find(|size| at + size <= end && at.is_multiple_of(*size))?;
            at += size;
            Some((at - size, size))
        });
        let first = self.run.before;
        units
            .filter(move |&(at, size)| at + size > first && at < first + self.bytes())
            .map(move |(at, size)| (at as i32 - first as i32, size))
    }

    /// Ones for its bits, as the value holds them and not where they are in memory.
    pub fn mask(self) -> u64 {
        u64::MAX >> (64 - self.width)
    }

    /// The type of the value of a bit-field declared with type `ty`: `int` where that has
    /// every value it can have (C17, section 6.3.1.1p2).
    pub fn value_type(self, ty: &CType) -> CType {
        match ty.unqualified() {
            _ if self.width < 32 => CType::Int,
            ty if self.width > 32 => ty.clone(),
            ty if ty.is_unsigned() => CType::UInt,
            _ => CType::Int,
        }
    }
}

pub struct StructLayout {
    /// The members, without the bit-fields that have no name.
    pub fields: Vec<Field>,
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
        members: Vec<MemberDecl>,
        kind: RecordKind,
        span: Span,
    ) -> Result<(), TinyErr> {
        let RecordKind {
            is_union,
            packed,
            align: asked,
        } = kind;
        let error = |msg| Err(TinyErr::at(span, msg));
        if self.layouts.contains_key(name) {
            return error(format!("duplicate struct definition '{name}'"));
        }
        let mut seen = HashSet::new();
        let (mut bit, mut end, mut alignment) = (0u32, 0, asked.max(1));
        let mut fields: Vec<Field> = Vec::new();
        // The first bit of the run of bit-fields so far, and the first of its fields.
        let mut run: Option<(u32, usize)> = None;
        for member in members {
            let MemberDecl {
                name: field,
                ty,
                width,
                align: asked,
            } = member;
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
            if packed && width.is_some() {
                return error(format!("a bit-field in the packed struct '{name}'"));
            }
            let align = if packed { 1 } else { self.alignment_of(&ty) };
            let align = align.max(asked);
            let size = self.size_of(&ty) * 8;
            if is_union {
                bit = 0;
            }
            // A bit-field takes the next free bits, unless it would then lie in two objects of
            // its type. One without a width ends the object (System V AMD64 ABI, section 3.1.2).
            let starts_anew = width.is_none_or(|width| width == 0 || bit % size + width > size);
            if starts_anew {
                bit = bit.next_multiple_of(align * 8);
            }
            let start = bit;
            bit += width.unwrap_or(size);
            if is_union || width.is_none_or(|width| width == 0) {
                run = None;
            }
            end = end.max(bit);
            if width.is_some() && field.is_empty() {
                continue;
            }
            alignment = alignment.max(align);
            let (run_start, first) = *run.get_or_insert((start, fields.len()));
            fields.push(Field {
                name: field,
                ty,
                offset: start / 8,
                bits: width.map(|width| Bits {
                    start: start % 8,
                    width,
                    run: Run {
                        before: (start - run_start) / 8,
                        after: 0,
                    },
                }),
            });
            for field in &mut fields[first..] {
                if let Some(bits) = &mut field.bits {
                    bits.run.after = bit.div_ceil(8) - field.offset;
                }
            }
        }
        if fields.is_empty() {
            return error(format!("struct '{name}' has no fields"));
        }
        let layout = StructLayout {
            fields,
            byte_size: end.div_ceil(8).next_multiple_of(alignment),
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

    /// Whether every scalar in an object of type `ty` at `offset` is at a multiple of its
    /// size, which `packed` can prevent.
    pub fn is_aligned(&self, ty: &CType, offset: u32) -> bool {
        match ty.unqualified() {
            CType::Array(elem, count) => {
                let size = self.size_of(elem);
                (0..*count as u32).all(|n| self.is_aligned(elem, offset + n * size))
            }
            CType::Struct(name) => {
                let fields = &self.layout_of(name).fields;
                let aligned = |f: &Field| self.is_aligned(&f.ty, offset + f.offset);
                fields.iter().all(|f| f.bits.is_some() || aligned(f))
            }
            ty => offset.is_multiple_of(self.alignment_of(ty)),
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

    /// The member `field`, looked for in members without a name as well. Its offset is the one
    /// in the struct `name`.
    pub fn field(&self, name: &str, field: &str) -> Option<Field> {
        self.get(name)?
            .fields
            .iter()
            .find_map(|member| match &member.ty {
                _ if member.name == field => Some(member.clone()),
                CType::Struct(inner) if member.name.is_empty() => {
                    let within = self.field(inner, field)?;
                    Some(Field {
                        offset: member.offset + within.offset,
                        ..within
                    })
                }
                _ => None,
            })
    }
}
