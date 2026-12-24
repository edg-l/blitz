//! Initializers (C17, section 6.7.9): which value goes to which part of an object.

use crate::ast::{CType, Expr, IntConst, SpannedExpr};
use crate::error::TinyErr;
use crate::layout::{Bits, StructRegistry};
use crate::lexer::Span;

#[derive(Clone)]
pub(crate) enum Initializer {
    Value(SpannedExpr),
    List(Vec<Member>, Span),
}

impl Initializer {
    fn span(&self) -> Span {
        match self {
            Initializer::Value(value) => value.span,
            Initializer::List(_, span) => *span,
        }
    }
}

/// One entry of a braced list.
#[derive(Clone)]
pub(crate) struct Member {
    /// From the outermost in: `.corners[1].x` is three.
    pub(crate) designators: Vec<Designator>,
    pub(crate) value: Initializer,
}

#[derive(Clone)]
pub(crate) enum Designator {
    Field(String),
    Index(usize),
}

/// A value and the scalar or struct it initializes.
#[derive(Clone)]
pub struct Item {
    pub offset: u32,
    pub ty: CType,
    /// Which bits from `offset` on it is, for a bit-field.
    pub bits: Option<Bits>,
    pub value: SpannedExpr,
}

/// What an initializer comes to.
pub(crate) struct Flattened {
    /// In order. A later one replaces what an earlier one wrote.
    pub(crate) items: Vec<Item>,
    /// How many elements the object has if it is an array.
    pub(crate) length: usize,
}

/// Takes `init` apart for an object of type `ty`. An array of length zero is one whose
/// length the initializer gives. `is_struct` says whether an expression is a struct, which
/// then initializes a whole member and not its first scalar.
pub(crate) fn flatten(
    ty: &CType,
    init: &Initializer,
    structs: &StructRegistry,
    is_struct: &dyn Fn(&SpannedExpr) -> bool,
) -> Result<Flattened, TinyErr> {
    let mut flattener = Flattener {
        structs,
        is_struct,
        items: Vec::new(),
    };
    let length = flattener.object(&Target::whole(ty, 0), init)?;
    Ok(Flattened {
        items: flattener.items,
        length,
    })
}

/// An object that is initialized, or a part of one.
struct Target {
    ty: CType,
    offset: u32,
    bits: Option<Bits>,
}

impl Target {
    fn whole(ty: &CType, offset: u32) -> Self {
        Target {
            ty: ty.clone(),
            offset,
            bits: None,
        }
    }
}

/// The entries of one braced list that are still to be used.
type Entries<'a> = std::iter::Peekable<std::slice::Iter<'a, Member>>;

struct Flattener<'a> {
    structs: &'a StructRegistry,
    is_struct: &'a dyn Fn(&SpannedExpr) -> bool,
    items: Vec<Item>,
}

impl Flattener<'_> {
    /// Initializes `target` with the whole of `init`.
    fn object(&mut self, target: &Target, init: &Initializer) -> Result<usize, TinyErr> {
        let (ty, offset) = (&target.ty, target.offset);
        match init {
            Initializer::Value(value) => {
                if let Some(length) = self.string(ty, offset, value)? {
                    return Ok(length);
                }
                if ty.is_array() {
                    return Err(TinyErr::at(
                        value.span,
                        "an array is initialized by a list or a string",
                    ));
                }
                self.item(target, value);
                Ok(1)
            }
            Initializer::List(members, span) => {
                // A string may stand in braces of its own (6.7.9p14).
                if let [
                    Member {
                        designators,
                        value: Initializer::Value(value),
                    },
                ] = members.as_slice()
                    && designators.is_empty()
                    && let Some(length) = self.string(ty, offset, value)?
                {
                    return Ok(length);
                }
                // The list sets all of the object, also what an earlier entry did (6.7.9p19).
                // A scalar's one value replaces the earlier one, and other bit-fields can
                // begin in the same byte.
                if ty.is_array() || ty.is_struct() {
                    let end = offset + self.structs.size_of(ty);
                    self.items
                        .retain(|item| item.offset < offset || item.offset >= end);
                }
                let mut entries = members.iter().peekable();
                let length = if ty.is_array() || ty.is_struct() {
                    self.members(ty, offset, &mut entries, None)?
                } else {
                    if entries.peek().is_some() {
                        self.part(target, &mut entries)?;
                    }
                    1
                };
                match entries.next() {
                    Some(_) => Err(TinyErr::at(*span, "too many initializers")),
                    None => Ok(length),
                }
            }
        }
    }

    /// Initializes the members of an array or a struct from `entries`, as many as there are
    /// of either, and returns one more than the last that was.
    ///
    /// `within` is how many of the first entry's designators name what holds this object. It
    /// is `None` for the object the braces are of, where every entry may have designators.
    /// Elsewhere an entry that starts over ends the object (6.7.9p17).
    fn members(
        &mut self,
        ty: &CType,
        offset: u32,
        entries: &mut Entries,
        within: Option<usize>,
    ) -> Result<usize, TinyErr> {
        let (mut next, mut length) = (0, 0);
        let mut is_first = true;
        while let Some(&entry) = entries.peek() {
            let used = match within {
                Some(used) if is_first => used,
                Some(_) if !entry.designators.is_empty() => break,
                _ => 0,
            };
            is_first = false;
            let mut used_here = used;
            if let Some(designator) = entry.designators.get(used) {
                let (position, is_named) = self
                    .designated(ty, designator)
                    .ok_or_else(|| TinyErr::at(entry.value.span(), "there is no such member"))?;
                next = position;
                used_here += usize::from(is_named);
            } else if next > 0 && self.is_union(ty) {
                // Only a union's first member is initialized without a designator.
                break;
            }
            let Some(member) = self.member(ty, offset, next) else {
                break;
            };
            if used_here < entry.designators.len() {
                self.members(&member.ty, member.offset, entries, Some(used_here))?;
            } else {
                self.part(&member, entries)?;
            }
            next += 1;
            length = length.max(next);
        }
        Ok(length)
    }

    /// Initializes one member from the front of `entries`: with one entry, or where that is
    /// a scalar for an array or a struct without braces of its own, with as many as it has
    /// members (6.7.9p20).
    fn part(&mut self, target: &Target, entries: &mut Entries) -> Result<(), TinyErr> {
        let (ty, offset) = (&target.ty, target.offset);
        let &entry = entries.peek().expect("the caller saw an entry");
        if let Initializer::Value(value) = &entry.value {
            let is_whole =
                (ty.is_struct() && (self.is_struct)(value)) || !(ty.is_struct() || ty.is_array());
            if is_whole {
                self.item(target, value);
            } else if self.string(ty, offset, value)?.is_none() {
                self.members(ty, offset, entries, Some(entry.designators.len()))?;
                return Ok(());
            }
        } else {
            self.object(target, &entry.value)?;
        }
        entries.next();
        Ok(())
    }

    /// A member of the object of type `ty` at `offset`, by position.
    fn member(&self, ty: &CType, offset: u32, at: usize) -> Option<Target> {
        match ty {
            CType::Array(elem, count) => {
                let exists = *count == 0 || at < *count;
                exists.then(|| Target::whole(elem, offset + at as u32 * self.structs.size_of(elem)))
            }
            CType::Struct(name) => {
                let layout = self.structs.get(name)?;
                let field = layout.fields.get(at)?;
                Some(Target {
                    ty: field.ty.clone(),
                    offset: offset + field.offset,
                    bits: field.bits,
                })
            }
            _ => None,
        }
    }

    fn is_union(&self, ty: &CType) -> bool {
        matches!(ty, CType::Struct(name) if self.structs.get(name).is_some_and(|l| l.is_union))
    }

    /// The position of the member `designator` names, and whether it is that member itself:
    /// a name may be one of a struct or union that has none (6.7.2.1p13).
    fn designated(&self, ty: &CType, designator: &Designator) -> Option<(usize, bool)> {
        match (ty, designator) {
            (CType::Array(_, count), Designator::Index(at)) => {
                (*count == 0 || at < count).then_some((*at, true))
            }
            (CType::Struct(name), Designator::Field(field)) => {
                let fields = &self.structs.get(name)?.fields;
                if let Some(at) = fields.iter().position(|member| member.name == *field) {
                    return Some((at, true));
                }
                let at = fields.iter().position(|member| {
                    member.name.is_empty() && self.designated(&member.ty, designator).is_some()
                })?;
                Some((at, false))
            }
            _ => None,
        }
    }

    fn item(&mut self, target: &Target, value: &SpannedExpr) {
        self.items.push(Item {
            offset: target.offset,
            ty: target.ty.clone(),
            bits: target.bits,
            value: value.clone(),
        });
    }

    /// Initializes an array of characters from a string, and returns its length if that is
    /// what `ty` and `value` are. The null goes in where there is room (6.7.9p14).
    fn string(
        &mut self,
        ty: &CType,
        offset: u32,
        value: &SpannedExpr,
    ) -> Result<Option<usize>, TinyErr> {
        let (CType::Array(elem, count), Expr::StringLit(bytes)) = (ty, &value.expr) else {
            return Ok(None);
        };
        if elem.bit_width_if_scalar() != Some(8) {
            return Ok(None);
        }
        if *count != 0 && bytes.len() > *count {
            return Err(TinyErr::at(value.span, "the string does not fit the array"));
        }
        let with_null = bytes.iter().chain([&0]);
        let limit = if *count == 0 { usize::MAX } else { *count };
        for (at, &byte) in with_null.take(limit).enumerate() {
            let byte = Expr::IntLit(IntConst::char_constant(byte));
            let value = SpannedExpr::new(byte, value.span);
            self.item(&Target::whole(elem, offset + at as u32), &value);
        }
        Ok(Some(bytes.len() + 1))
    }
}
