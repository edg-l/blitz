//! Declarations (C17, section 6.7) and what stands outside of functions (6.9).

use super::*;
use std::cell::Cell;

use crate::ast::{BinOp, Expr, LabelTable, SpannedExpr, Stmt};
use crate::constant::{Constant, evaluate};
use crate::initializer::{Designator, Initializer, Item, Member, flatten};
use crate::layout::{MemberDecl, RecordKind};

/// One entry of a parameter list.
#[derive(Clone)]
struct ParsedParam {
    ty: CType,
    name: Option<String>,
    span: Span,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Storage {
    /// None is named.
    Default,
    Typedef,
    Extern,
    Static,
}

/// What a declaration says before its first declarator, which goes for all of them.
struct Specifiers {
    ty: CType,
    storage: Storage,
    thread_local: bool,
    attributes: Attributes,
}

/// What a declaration declares, or the type an abstract declarator names.
struct Declarator {
    /// Empty when it is abstract.
    name: String,
    ty: CType,
    /// The parameters with their names, when `ty` is a function.
    params: Vec<ParsedParam>,
    span: Span,
}

/// The arithmetic type specifiers seen so far. C makes a type a multiset of them, in any
/// order (6.7.2p2): `long unsigned int` is `unsigned long`.
#[derive(Default)]
struct Arithmetic {
    void: u32,
    char: u32,
    short: u32,
    int: u32,
    long: u32,
    signed: u32,
    unsigned: u32,
    float: u32,
    double: u32,
    int128: u32,
}

impl Arithmetic {
    /// Counts `token`, or returns false when it is not one of them.
    fn count(&mut self, token: &Token) -> bool {
        let count = match token {
            Token::Void => &mut self.void,
            Token::Char => &mut self.char,
            Token::Short => &mut self.short,
            Token::Int => &mut self.int,
            Token::Long => &mut self.long,
            Token::Signed => &mut self.signed,
            Token::Unsigned => &mut self.unsigned,
            Token::Float => &mut self.float,
            Token::Double => &mut self.double,
            _ => return false,
        };
        *count += 1;
        true
    }

    fn is_empty(&self) -> bool {
        self.int128 == 0 && self.key() == (0, 0, 0, 0, 0, 0, 0, 0)
    }

    fn key(&self) -> (u32, u32, u32, u32, u32, u32, u32, u32) {
        let sign = self.signed + self.unsigned;
        (
            self.void,
            self.char,
            self.short,
            self.int,
            self.long,
            sign,
            self.float,
            self.double,
        )
    }

    /// The type they denote. `long long` is 64 bits here, the same as `long`.
    fn ty(&self) -> Option<CType> {
        if self.int128 > 0 {
            let alone = matches!(self.key(), (0, 0, 0, 0, 0, 0 | 1, 0, 0));
            return match (self.int128, self.unsigned) {
                (1, 0) if alone => Some(CType::Int128),
                (1, 1) if alone && self.signed == 0 => Some(CType::UInt128),
                _ => None,
            };
        }
        let signed = match self.key() {
            (1, 0, 0, 0, 0, 0, 0, 0) => CType::Void,
            (0, 0, 0, 0, 0, 0, 1, 0) => CType::Float,
            (0, 0, 0, 0, 0, 0, 0, 1) => CType::Double,
            (0, 1, 0, 0, 0, 0 | 1, 0, 0) => CType::Char,
            (0, 0, 1, 0 | 1, 0, 0 | 1, 0, 0) => CType::Short,
            (0, 0, 0, 0 | 1, 0, 0 | 1, 0, 0) if !self.is_empty() => CType::Int,
            (0, 0, 0, 0 | 1, 1 | 2, 0 | 1, 0, 0) => CType::Long,
            _ => return None,
        };
        Some(match (signed, self.unsigned) {
            (CType::Char, 1) => CType::UChar,
            (CType::Short, 1) => CType::UShort,
            (CType::Int, 1) => CType::UInt,
            (CType::Long, 1) => CType::ULong,
            (signed, _) => signed,
        })
    }
}

impl Parser {
    /// Whether `token` begins a declaration or a type name.
    pub(super) fn starts_type(&self, token: &Token) -> bool {
        match token {
            Token::Ident(name) => {
                matches!(
                    name.as_str(),
                    "_Thread_local"
                        | "__thread"
                        | "__extension__"
                        | "__int128"
                        | "__attribute__"
                        | "_Alignas"
                ) || matches!(self.meaning(name), Some(Meaning::Type(_)))
            }
            Token::Struct
            | Token::Union
            | Token::Enum
            | Token::Volatile
            | Token::Ignored
            | Token::Inline
            | Token::Static
            | Token::Extern
            | Token::Typedef => true,
            _ => Arithmetic::default().count(token),
        }
    }

    /// A type as a cast, `sizeof` or a parameter without a name writes it (6.7.7).
    pub(super) fn parse_type(&mut self) -> Result<CType, TinyErr> {
        let span = *self.span();
        let specifiers = self.parse_specifiers()?;
        if specifiers.storage != Storage::Default {
            return Err(TinyErr::at(span, "a storage class has no place here"));
        }
        let mut attributes = specifiers.attributes;
        let declarator = self.parse_any_declarator(specifiers.ty, &mut attributes)?;
        if !declarator.name.is_empty() {
            return Err(TinyErr::at(
                declarator.span,
                "a type has no name of its own here",
            ));
        }
        let mut ty = declarator.ty;
        attributes.apply_conv(&mut ty, span)?;
        Ok(ty)
    }

    fn parse_specifiers(&mut self) -> Result<Specifiers, TinyErr> {
        let start = *self.span();
        let mut attributes = Attributes::default();
        let mut storage = Storage::Default;
        let (mut thread_local, mut volatile) = (false, false);
        let mut arithmetic = Arithmetic::default();
        let mut named = None;
        loop {
            let is_first = named.is_none() && arithmetic.is_empty();
            match self.peek().clone() {
                Token::Ignored => {}
                Token::Inline if attributes.inlining == Inlining::ByCost => {
                    attributes.inlining = Inlining::Hinted;
                }
                Token::Inline => {}
                Token::Volatile => volatile = true,
                Token::Typedef => storage = Storage::Typedef,
                Token::Extern => storage = Storage::Extern,
                Token::Static => storage = Storage::Static,
                Token::Struct | Token::Union if is_first => {
                    named = Some(self.parse_record(&mut attributes)?);
                    continue;
                }
                Token::Enum if is_first => {
                    named = Some(self.parse_enum()?);
                    continue;
                }
                Token::Ident(name) => match (name.as_str(), self.meaning(&name)) {
                    ("__attribute__", _) => {
                        self.parse_attributes(&mut attributes)?;
                        continue;
                    }
                    ("_Alignas", _) => {
                        self.advance();
                        self.parse_alignment(&mut attributes)?;
                        continue;
                    }
                    ("_Thread_local" | "__thread", _) => thread_local = true,
                    ("__extension__", _) => {}
                    ("__int128", _) if named.is_none() => arithmetic.int128 += 1,
                    (_, Some(Meaning::Type(ty))) if is_first => named = Some(ty.clone()),
                    _ => break,
                },
                token if named.is_none() && arithmetic.count(&token) => {}
                _ => break,
            }
            self.advance();
        }
        let ty = match named {
            Some(ty) => ty,
            None if arithmetic.is_empty() => {
                let msg = format!("expected type, got {:?}", self.peek());
                return Err(TinyErr::at(start, msg));
            }
            None => arithmetic.ty().ok_or_else(|| {
                let msg = "invalid or unsupported combination of type specifiers";
                TinyErr::at(start, msg)
            })?,
        };
        Ok(Specifiers {
            ty: self.qualify(ty, volatile)?,
            storage,
            thread_local,
            attributes,
        })
    }

    /// The `*`s of a declarator, each with its qualifiers (6.7.6.1).
    fn parse_pointers(&mut self, mut ty: CType) -> Result<CType, TinyErr> {
        while self.eat(Token::Star) {
            let mut volatile = false;
            loop {
                match self.peek() {
                    Token::Volatile => volatile = true,
                    Token::Ignored => {}
                    _ => break,
                }
                self.advance();
            }
            ty = self.qualify(CType::Ptr(Box::new(ty)), volatile)?;
        }
        Ok(ty)
    }

    fn qualify(&self, ty: CType, volatile: bool) -> Result<CType, TinyErr> {
        // No access has the type `void`, so its qualifier has nothing to say.
        if !volatile || ty.is_volatile() || ty == CType::Void {
            return Ok(ty);
        }
        if ty.is_struct() || ty.is_wide() {
            let msg = format!("volatile {ty:?} is not supported");
            return Err(TinyErr::at(*self.span(), msg));
        }
        Ok(CType::Volatile(Box::new(ty)))
    }

    /// Any number of `[N]` behind an element type. The first is the outermost:
    /// `int m[2][3]` is 2 arrays of 3 (6.5.2.1p3). It may be empty, and its length is then
    /// zero until an initializer gives it. So it is where it varies, and goes to
    /// `varying_length`.
    fn parse_array_dims(&mut self, element: CType) -> Result<CType, TinyErr> {
        let may_vary = std::mem::take(&mut self.may_vary);
        let mut dims = Vec::new();
        while self.eat(Token::LBracket) {
            let span = *self.span();
            if self.at(Token::RBracket) && dims.is_empty() {
                dims.push(0);
            } else {
                // `[static 9]` in a parameter promises as many elements (6.7.6.3p7).
                self.eat(Token::Static);
                let length = self.parse_assignment_expr()?;
                let length = match evaluate(&length, self.structs()) {
                    Some(Constant::Int(value)) => value.bits as i64,
                    _ if may_vary && dims.is_empty() => {
                        self.varying_length = Some(length);
                        self.expect(Token::RBracket)?;
                        dims.push(0);
                        continue;
                    }
                    _ => return Err(TinyErr::at(span, "expected an integer constant")),
                };
                // gcc's older way to write a length that is left open, `[]`.
                if length < 0 {
                    let msg = format!("array size must not be negative, got {length}");
                    return Err(TinyErr::at(span, msg));
                }
                dims.push(length as usize);
            }
            self.expect(Token::RBracket)?;
        }
        let array_of = |ty, dim| CType::Array(Box::new(ty), dim);
        Ok(dims.into_iter().rev().fold(element, array_of))
    }

    /// An integer constant expression (6.6p6).
    pub(super) fn parse_constant(&mut self) -> Result<i64, TinyErr> {
        let span = *self.span();
        let expr = self.parse_assignment_expr()?;
        match evaluate(&expr, self.structs()) {
            Some(Constant::Int(value)) => Ok(value.bits as i64),
            _ => Err(TinyErr::at(span, "expected an integer constant")),
        }
    }

    /// A declarator that has to have a name, of an object or a function whose declaration
    /// says `base` (C17, section 6.7.6).
    fn parse_declarator(
        &mut self,
        base: &CType,
        attributes: &mut Attributes,
    ) -> Result<Declarator, TinyErr> {
        let mut declarator = self.parse_any_declarator(base.clone(), attributes)?;
        if declarator.name.is_empty() {
            let msg = format!("expected identifier, got {:?}", self.peek());
            return Err(TinyErr::at(*self.span(), msg));
        }
        self.parse_attributes(attributes)?;
        if attributes.packed {
            let msg = "'packed' goes on a struct or a union, next to its members";
            return Err(TinyErr::at(declarator.span, msg));
        }
        attributes.apply_conv(&mut declarator.ty, declarator.span)?;
        Ok(declarator)
    }

    /// A declarator with or without a name (6.7.6, 6.7.7).
    ///
    /// It reads from the inside out: in `*(*f)(int)`, what is behind the parentheses says
    /// what `*f` is, so that is read first.
    fn parse_any_declarator(
        &mut self,
        base: CType,
        attributes: &mut Attributes,
    ) -> Result<Declarator, TinyErr> {
        let span = *self.span();
        let ty = self.parse_pointers(base)?;
        self.parse_attributes(attributes)?;
        if !self.opens_declarator() {
            let name = match self.peek().clone() {
                Token::Ident(name) => {
                    self.advance();
                    name
                }
                _ => String::new(),
            };
            let (ty, params) = self.parse_suffix(ty)?;
            return Ok(Declarator {
                name,
                ty,
                params,
                span,
            });
        }
        self.advance();
        let inside = self.pos;
        self.skip_to_closing()?;
        let (mut ty, params) = self.parse_suffix(ty)?;
        let behind = self.pos;
        self.pos = inside;
        let mut of_inner = Attributes::default();
        self.parse_attributes(&mut of_inner)?;
        of_inner.apply_conv(&mut ty, span)?;
        let mut inner = self.parse_any_declarator(ty, attributes)?;
        self.expect(Token::RParen)?;
        self.pos = behind;
        // In `(f)(int)` they are behind the parentheses.
        if inner.ty.is_function() && inner.params.is_empty() {
            inner.params = params;
        }
        Ok(inner)
    }

    /// Whether the next token is a parenthesis around a part of a declarator, and not the one
    /// of a parameter list, which begins with a type or is empty.
    fn opens_declarator(&self) -> bool {
        let inside = self.peek_second();
        let has_attributes = matches!(inside, Token::Ident(name) if name == "__attribute__");
        self.at(Token::LParen)
            && *inside != Token::RParen
            && (has_attributes || !self.starts_type(inside))
    }

    /// Skips the rest of what a parenthesis opened, and the one that closes it.
    fn skip_to_closing(&mut self) -> Result<(), TinyErr> {
        let span = *self.span();
        let mut open = 1;
        while open > 0 {
            match self.advance().token {
                Token::LParen => open += 1,
                Token::RParen => open -= 1,
                Token::Eof => return Err(TinyErr::at(span, "a parenthesis is not closed")),
                _ => {}
            }
        }
        Ok(())
    }

    /// Runs `parse` on a declarator that can be an array of variable length, and returns the
    /// length if it is.
    fn varying<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, TinyErr>,
    ) -> Result<(T, Option<SpannedExpr>), TinyErr> {
        let outer = std::mem::replace(&mut self.may_vary, true);
        let parsed = parse(self);
        self.may_vary = outer;
        Ok((parsed?, self.varying_length.take()))
    }

    /// Declares the array `declarator` of variable length: a variable for the length, and a
    /// pointer to memory that the function allocates here.
    fn declare_varying(
        &mut self,
        declarator: Declarator,
        length: SpannedExpr,
        storage: Storage,
    ) -> Result<[Stmt; 3], TinyErr> {
        let Declarator { name, ty, span, .. } = declarator;
        let error = |msg: &str| Err(TinyErr::at(span, msg));
        let element = match ty {
            CType::Array(element, 0) if storage == Storage::Default => *element,
            _ => return error("only a local array itself can have a variable length"),
        };
        if self.at(Token::Assign) {
            return error("an array of variable length has no initializer");
        }
        self.structs().check_complete(&element, span)?;
        let length_name = format!("{name}.{}", self.unique());
        let spanned = |expr| SpannedExpr::new(expr, span);
        let init = Initializer::Value(length);
        let (ty, init) = self.initialized(CType::ULong, &init, span)?;
        let length = Stmt::VarDecl {
            align: 0,
            ty,
            name: length_name.clone(),
            init: Some(init),
            span,
        };
        self.declare(&length_name, Meaning::Declared(CType::ULong));
        let size = spanned(varying_size(&length_name, &element, span));
        let pointer = Stmt::VarDecl {
            align: 0,
            ty: CType::Ptr(Box::new(element.clone())),
            name: name.clone(),
            init: None,
            span,
        };
        let meaning = Meaning::Varying {
            element,
            length: length_name,
        };
        self.declare(&name, meaning);
        self.varying += 1;
        Ok([length, pointer, Stmt::Allocate { name, size, span }])
    }

    /// The type of the elements and the variable with the length of the array of variable length
    /// that `expr` is, if it is one.
    pub(super) fn varying_array(&self, expr: &SpannedExpr) -> Option<(&CType, &String)> {
        let Expr::Var(name) = &expr.expr else {
            return None;
        };
        match self.meaning(name)? {
            Meaning::Varying { element, length } => Some((element, length)),
            _ => None,
        }
    }

    /// The parameters or the array lengths behind a name, which make a function or an array
    /// of `ty`.
    fn parse_suffix(&mut self, ty: CType) -> Result<(CType, Vec<ParsedParam>), TinyErr> {
        let span = *self.span();
        if !self.at(Token::LParen) {
            if self.at(Token::LBracket) && ty.is_function() {
                return Err(TinyErr::at(span, "an array cannot hold functions"));
            }
            return Ok((self.parse_array_dims(ty)?, Vec::new()));
        }
        if ty.is_function() || ty.is_array() {
            let msg = "a function cannot return a function or an array";
            return Err(TinyErr::at(span, msg));
        }
        self.check_on_stack(&ty, 0, span)?;
        let (params, variadic) = self.parse_param_list()?;
        let function = FunctionType {
            ret: ty.unqualified().clone(),
            params: params.iter().map(|param| param.ty.clone()).collect(),
            variadic,
            conv: CallConv::default(),
        };
        Ok((CType::Function(Box::new(function)), params))
    }

    /// `struct` or `union`, a tag, members, or both of the last two (6.7.2.1).
    /// Attributes for what is declared with it go to `attributes`.
    fn parse_record(&mut self, attributes: &mut Attributes) -> Result<CType, TinyErr> {
        let span = *self.span();
        let is_union = self.advance().token == Token::Union;
        let of_declared = std::mem::take(&mut attributes.placement.align);
        self.parse_attributes(attributes)?;
        let name = if self.at(Token::LBrace) {
            format!("<unnamed {}>", self.unique())
        } else {
            self.expect_ident("struct name")?
        };
        if self.eat(Token::LBrace) {
            let mut members = Vec::new();
            while !self.eat(Token::RBrace) {
                if self.take_static_assert()? {
                    continue;
                }
                self.parse_members(&mut members)?;
            }
            self.parse_attributes(attributes)?;
            let kind = RecordKind {
                is_union,
                packed: std::mem::take(&mut attributes.packed),
                align: std::mem::take(&mut attributes.placement.align) as u32,
            };
            self.program.structs.define(&name, members, kind, span)?;
        }
        attributes.placement.align = attributes.placement.align.max(of_declared);
        Ok(CType::Struct(name))
    }

    fn parse_members(&mut self, members: &mut Vec<MemberDecl>) -> Result<(), TinyErr> {
        let Specifiers {
            ty: base,
            attributes,
            ..
        } = self.parse_specifiers()?;
        if base.is_struct() && self.at(Token::Semi) {
            members.push(MemberDecl {
                name: String::new(),
                ty: base.clone(),
                width: None,
                align: attributes.placement.align as u32,
            });
        }
        while !self.at(Token::Semi) {
            let span = *self.span();
            let mut attributes = attributes.clone();
            // Only a bit-field can be without a name.
            let (name, ty) = if self.at(Token::Colon) {
                (String::new(), base.clone())
            } else {
                let declarator = self.parse_declarator(&base, &mut attributes)?;
                (declarator.name, declarator.ty)
            };
            if ty.is_function() {
                return Err(TinyErr::at(span, "a member cannot be a function"));
            }
            let width = self.parse_width(&name, &ty, span)?;
            self.parse_attributes(&mut attributes)?;
            let align = attributes.placement.align as u32;
            if width.is_some() && align > 0 {
                return Err(TinyErr::at(span, "an aligned bit-field is not supported"));
            }
            members.push(MemberDecl {
                name,
                ty,
                width,
                align,
            });
            if !self.eat(Token::Comma) {
                break;
            }
        }
        self.expect(Token::Semi)?;
        Ok(())
    }

    /// The width of the bit-field `name`, if a colon says that it is one (6.7.2.1p4).
    fn parse_width(&mut self, name: &str, ty: &CType, span: Span) -> Result<Option<u32>, TinyErr> {
        if !self.eat(Token::Colon) {
            return Ok(None);
        }
        if !ty.unqualified().is_integer() || ty.unqualified().is_wide() {
            let msg = "a bit-field has an integer type of 64 bits at most";
            return Err(TinyErr::at(span, msg));
        }
        let width = u32::try_from(self.parse_constant()?)
            .ok()
            .filter(|&width| width <= ty.bit_width())
            .ok_or_else(|| TinyErr::at(span, "the width does not fit the bit-field's type"))?;
        if width == 0 && !name.is_empty() {
            return Err(TinyErr::at(span, "a bit-field of no bits has no name"));
        }
        Ok(Some(width))
    }

    /// `enum`, whose constants are ints (6.7.2.2). The type is the one gcc picks:
    /// `unsigned int`, or `int` when a constant is negative.
    fn parse_enum(&mut self) -> Result<CType, TinyErr> {
        self.advance();
        if !self.at(Token::LBrace) {
            self.expect_ident("the name of an enum")?;
        }
        let mut signed = false;
        if self.eat(Token::LBrace) {
            let mut next = 0;
            while !self.eat(Token::RBrace) {
                let span = *self.span();
                let name = self.expect_ident("an enumeration constant")?;
                if self.eat(Token::Assign) {
                    next = self.parse_constant()?;
                }
                let value = i32::try_from(next)
                    .map_err(|_| TinyErr::at(span, "an enumeration constant is an int"))?;
                signed |= value < 0;
                self.declare(&name, Meaning::Constant(IntConst::int(value)));
                next += 1;
                if !self.eat(Token::Comma) {
                    self.expect(Token::RBrace)?;
                    break;
                }
            }
        }
        Ok(if signed { CType::Int } else { CType::UInt })
    }

    /// Parse a parenthesized parameter list (6.7.6.3): `(void)` for none,
    /// otherwise types each with an optional name, and an optional trailing
    /// `...`. An array or a function is adjusted to a pointer. Returns the
    /// parameters and whether the list ends in `...`.
    fn parse_param_list(&mut self) -> Result<(Vec<ParsedParam>, bool), TinyErr> {
        self.expect(Token::LParen)?;
        let mut params = Vec::new();
        if self.at(Token::Void) && *self.peek_second() == Token::RParen {
            self.advance();
            self.advance();
            return Ok((params, false));
        }
        let mut variadic = false;
        while !self.at(Token::RParen) {
            let span = *self.span();
            if self.eat(Token::Ellipsis) {
                variadic = true;
                // `...` is the last thing in the list, and C89 wants a named
                // parameter before it for `va_start` to work from.
                if params.is_empty() {
                    let msg = "'...' needs at least one parameter before it";
                    return Err(TinyErr::at(span, msg));
                }
                break;
            }
            params.push(self.parse_param(span)?);
            if !self.eat(Token::Comma) {
                break;
            }
        }
        self.expect(Token::RParen)?;
        Ok((params, variadic))
    }

    fn parse_param(&mut self, span: Span) -> Result<ParsedParam, TinyErr> {
        let specifiers = self.parse_specifiers()?;
        let mut attributes = specifiers.attributes;
        let (declarator, length) =
            self.varying(|parser| parser.parse_any_declarator(specifiers.ty, &mut attributes))?;
        // Its own length means nothing for an array that is a pointer (6.7.6.3p7).
        if length.is_some() && !matches!(declarator.ty, CType::Array(_, 0)) {
            let msg = "a parameter with a variable length in its type is not supported";
            return Err(TinyErr::at(span, msg));
        }
        let name = Some(declarator.name).filter(|name| !name.is_empty());
        let mut ty = declarator.ty.decay();
        attributes.apply_conv(&mut ty, span)?;
        if ty == CType::Void {
            return Err(TinyErr::at(span, "a parameter cannot have type void"));
        }
        self.check_on_stack(&ty, 0, span)?;
        if ty.is_volatile() {
            let msg = format!("volatile parameter {name:?} is not supported");
            return Err(TinyErr::at(span, msg));
        }
        Ok(ParsedParam { ty, name, span })
    }

    /// The initializer behind a declarator's `=`, and the type the declared object then has:
    /// an array without a length gets the one its initializer gives (6.7.9p22).
    fn parse_initialized(&mut self, ty: CType) -> Result<(CType, Option<Vec<Item>>), TinyErr> {
        let span = *self.span();
        if !self.eat(Token::Assign) {
            return Ok((ty, None));
        }
        let init = self.parse_initializer()?;
        let (ty, items) = self.initialized(ty, &init, span)?;
        Ok((ty, Some(items)))
    }

    /// Refuses an object on the stack that has to be at a multiple of more than 16, as `align` or
    /// its type asks. A frame starts at a multiple of 16.
    fn check_on_stack(&self, ty: &CType, align: u32, span: Span) -> Result<(), TinyErr> {
        let is_known = match ty {
            CType::Struct(name) => self.structs().get(name).is_some(),
            ty => *ty != CType::Void && !ty.is_function(),
        };
        if align > 16 || is_known && self.structs().alignment_of(ty) > 16 {
            let msg = "an object on the stack aligned to more than 16 bytes is not supported";
            return Err(TinyErr::at(span, msg));
        }
        Ok(())
    }

    /// The braces of a compound literal of type `ty`, behind the parentheses (6.5.2.5).
    pub(super) fn parse_compound_literal(&mut self, ty: CType) -> Result<Expr, TinyErr> {
        let span = *self.span();
        let init = self.parse_initializer()?;
        let (ty, init) = self.initialized(ty, &init, span)?;
        // Outside of functions it is there as long as the program runs (6.5.2.5p5).
        if self.scopes.len() == 1 {
            let name = format!("<unnamed {}>", self.unique());
            self.declare(&name, Meaning::Declared(ty.clone()));
            self.program.global_vars.push(GlobalVar {
                name: name.clone(),
                declared_in: None,
                ty,
                init: Some(init),
                linkage: Linkage::Local,
                placement: Placement::default(),
                thread_local: false,
                span,
            });
            return Ok(Expr::Var(name));
        }
        self.check_on_stack(&ty, 0, span)?;
        Ok(Expr::CompoundLiteral { ty, init })
    }

    /// What `init` puts where in an object of type `ty`, and the type with its length.
    fn initialized(
        &self,
        ty: CType,
        init: &Initializer,
        span: Span,
    ) -> Result<(CType, Vec<Item>), TinyErr> {
        self.structs().check_complete(&ty, span)?;
        let flattened = self.typing(|typing| {
            let is_struct = |expr: &SpannedExpr| typing.of(expr).is_some_and(|ty| ty.is_struct());
            flatten(&ty, init, typing.structs, &is_struct)
        })?;
        let ty = match ty {
            CType::Array(elem, 0) => CType::Array(elem, flattened.length),
            ty => ty,
        };
        Ok((ty, flattened.items))
    }

    fn parse_initializer(&mut self) -> Result<Initializer, TinyErr> {
        let span = *self.span();
        if !self.eat(Token::LBrace) {
            return Ok(Initializer::Value(self.parse_assignment_expr()?));
        }
        let mut members = Vec::new();
        while !self.eat(Token::RBrace) {
            let (designators, elements) = self.parse_designators()?;
            let value = self.parse_initializer()?;
            for further in 0..elements {
                let mut designators = designators.clone();
                if let Some(Designator::Index(index)) = designators.last_mut() {
                    *index += further;
                }
                let value = value.clone();
                members.push(Member { designators, value });
            }
            if !self.eat(Token::Comma) {
                self.expect(Token::RBrace)?;
                break;
            }
        }
        Ok(Initializer::List(members, span))
    }

    /// What stands before a member's value, through the `=`, as in `.corners[1].x = `, and how
    /// many elements the value is for: more than one behind gcc's `[2 ... 5] = `.
    fn parse_designators(&mut self) -> Result<(Vec<Designator>, usize), TinyErr> {
        let mut designators = Vec::new();
        let mut elements = 1;
        while elements == 1 {
            if self.eat(Token::Dot) {
                let field = self.expect_ident("a member's name")?;
                designators.push(Designator::Field(field));
            } else if self.eat(Token::LBracket) {
                let at = *self.span();
                let index = usize::try_from(self.parse_constant()?)
                    .map_err(|_| TinyErr::at(at, "an index cannot be negative"))?;
                if self.eat(Token::Ellipsis) {
                    let last = usize::try_from(self.parse_constant()?).ok();
                    elements = last
                        .and_then(|last| last.checked_sub(index))
                        .ok_or_else(|| TinyErr::at(at, "this range is empty"))?
                        + 1;
                }
                self.expect(Token::RBracket)?;
                designators.push(Designator::Index(index));
            } else {
                break;
            }
        }
        if !designators.is_empty() {
            self.expect(Token::Assign)?;
        }
        Ok((designators, elements))
    }

    /// A declaration in a function, through its `;`. Each declarator becomes a `VarDecl` of
    /// its own, in order, so that each initializer sees the names declared before it.
    pub(super) fn parse_declaration(&mut self) -> Result<Vec<Stmt>, TinyErr> {
        let specifiers = self.parse_specifiers()?;
        let mut decls = Vec::new();
        while !self.at(Token::Semi) {
            let mut attributes = specifiers.attributes.clone();
            let (declarator, length) =
                self.varying(|parser| parser.parse_declarator(&specifiers.ty, &mut attributes))?;
            if let Some(length) = length {
                decls.extend(self.declare_varying(declarator, length, specifiers.storage)?);
                if !self.eat(Token::Comma) {
                    break;
                }
                continue;
            }
            let is_linked = declarator.ty.is_function() || specifiers.storage == Storage::Extern;
            if is_linked && specifiers.storage != Storage::Typedef {
                self.note_symbol(&declarator, &mut attributes)?;
                self.declare_linked(&declarator, &attributes, &specifiers)?;
                if !self.eat(Token::Comma) {
                    break;
                }
                continue;
            }
            let Declarator { name, ty, span, .. } = declarator;
            if ty == CType::Void && specifiers.storage != Storage::Typedef {
                let msg = format!("variable '{name}' has type void");
                return Err(TinyErr::at(span, msg));
            }
            match specifiers.storage {
                Storage::Typedef => {
                    attributes.check_type_name(span)?;
                    self.declare(&name, Meaning::Type(ty));
                }
                Storage::Static => {
                    let global = format!("{name}.{}", self.unique());
                    self.declare(&name, Meaning::Global(global.clone()));
                    self.scopes[0].insert(global.clone(), Meaning::Declared(ty.clone()));
                    let (ty, init) = self.parse_initialized(ty)?;
                    self.scopes[0].insert(global.clone(), Meaning::Declared(ty.clone()));
                    self.structs().check_complete(&ty, span)?;
                    if let Some(labels) = self.label_numbers(&ty, init.as_deref()) {
                        let table = LabelTable {
                            labels,
                            mentions: Cell::new(0),
                            jumps: 0,
                        };
                        self.jumps.tables.insert(global.clone(), table);
                    }
                    decls.push(Stmt::Static(global.clone(), span));
                    self.program.global_vars.push(GlobalVar {
                        name: global,
                        declared_in: Some((self.function.clone(), name)),
                        ty,
                        init,
                        linkage: Linkage::Local,
                        placement: attributes.placement,
                        thread_local: specifiers.thread_local,
                        span,
                    });
                }
                _ => {
                    // In scope from here, its own initializer included (6.2.1p7).
                    self.declare(&name, Meaning::Declared(ty.clone()));
                    let (ty, init) = self.parse_initialized(ty)?;
                    self.declare(&name, Meaning::Declared(ty.clone()));
                    self.structs().check_complete(&ty, span)?;
                    if let CType::Array(_, 0) = ty {
                        let msg = format!("the array '{name}' has no length");
                        return Err(TinyErr::at(span, msg));
                    }
                    let align = attributes.placement.align as u32;
                    self.check_on_stack(&ty, align, span)?;
                    decls.push(Stmt::VarDecl {
                        ty,
                        name,
                        align,
                        init,
                        span,
                    });
                }
            }
            if !self.eat(Token::Comma) {
                break;
            }
        }
        self.expect(Token::Semi)?;
        Ok(decls)
    }

    /// A function or an `extern` variable that is declared in a function, which stands for the
    /// one of that name outside of it (6.2.2p4).
    fn declare_linked(
        &mut self,
        declarator: &Declarator,
        attributes: &Attributes,
        specifiers: &Specifiers,
    ) -> Result<(), TinyErr> {
        let Declarator { name, ty, span, .. } = declarator;
        let (name, span) = (name.clone(), *span);
        let error = |msg: String| Err(TinyErr::at(span, msg));
        let of_function = attributes.inlining == Inlining::Never || attributes.naked;
        if of_function || attributes.placement != Placement::default() {
            return error("this attribute goes on a definition".into());
        }
        if self.at(Token::Assign) || self.at(Token::LBrace) {
            return error(format!(
                "'{name}' is only declared here, and cannot be defined"
            ));
        }
        if let Some(Meaning::Declared(_)) = self.meaning(&name)
            && !self.is_global(&name)
        {
            return error(format!("'{name}' is a local variable here"));
        }
        self.declare(&name, Meaning::Global(name.clone()));
        let outside = Meaning::Declared(ty.clone());
        self.scopes[0].entry(name.clone()).or_insert(outside);
        if ty.is_function() {
            if specifiers.thread_local || specifiers.storage == Storage::Static {
                return error(format!("the function '{name}' can only be extern here"));
            }
            let declared = declared_function(declarator, span);
            self.program.extern_decls.push(declared);
        } else {
            self.program.extern_globals.push(ExternGlobalVar {
                name,
                ty: ty.clone(),
                thread_local: specifiers.thread_local,
                span,
            });
        }
        Ok(())
    }

    /// Notes what `attributes` say of the symbol `name`, on whichever of its declarations they
    /// are.
    fn note_symbol(
        &mut self,
        declarator: &Declarator,
        attributes: &mut Attributes,
    ) -> Result<(), TinyErr> {
        let name = &declarator.name;
        let program = &mut self.program;
        if attributes.returns_twice {
            program.returning_twice.insert(name.clone());
        }
        if attributes.weak {
            program.weak.insert(name.clone());
        }
        if attributes.hidden {
            program.hidden.insert(name.clone());
        }
        let runs_from = std::mem::take(&mut attributes.runs_from);
        if !runs_from.is_empty() && !declarator.ty.is_function() {
            let msg = "only a function can be a constructor or a destructor";
            return Err(TinyErr::at(declarator.span, msg));
        }
        for section in runs_from {
            let name = name.clone();
            let known = |f: &StartFunction| f.name == name && f.section == section;
            if !program.start_functions.iter().any(known) {
                program
                    .start_functions
                    .push(StartFunction { name, section });
            }
        }
        Ok(())
    }

    /// Whether `name` means what it does outside of functions.
    fn is_global(&self, name: &str) -> bool {
        self.scopes[1..]
            .iter()
            .all(|scope| !scope.contains_key(name))
    }

    /// A function, or a declaration outside of one.
    pub(super) fn parse_external_declaration(&mut self) -> Result<(), TinyErr> {
        let start = *self.span();
        let specifiers = self.parse_specifiers()?;
        while !self.at(Token::Semi) {
            let mut attributes = specifiers.attributes.clone();
            let declarator = self.parse_declarator(&specifiers.ty, &mut attributes)?;
            if specifiers.storage == Storage::Typedef {
                attributes.check_type_name(declarator.span)?;
                self.declare(&declarator.name, Meaning::Type(declarator.ty));
            } else {
                let ty = declarator.ty.clone();
                self.declare(&declarator.name, Meaning::Declared(ty));
                if specifiers.storage == Storage::Static {
                    self.local.insert(declarator.name.clone());
                }
                self.note_symbol(&declarator, &mut attributes)?;
                if !declarator.ty.is_function() {
                    self.finish_global(declarator, attributes, &specifiers)?;
                } else if specifiers.thread_local {
                    return Err(TinyErr::at(start, "a function cannot be thread-local"));
                } else if self.at(Token::LBrace) {
                    return self.finish_function(declarator, attributes, start);
                } else {
                    let outside = attributes.naked || attributes.placement != Placement::default();
                    if outside {
                        let msg = "this attribute goes on the function's definition";
                        return Err(TinyErr::at(start, msg));
                    }
                    let declared = declared_function(&declarator, start);
                    self.program.extern_decls.push(declared);
                }
            }
            if !self.eat(Token::Comma) {
                break;
            }
        }
        self.expect(Token::Semi)?;
        Ok(())
    }

    /// The rest of a global variable, whose declarator has been read.
    fn finish_global(
        &mut self,
        declarator: Declarator,
        attributes: Attributes,
        specifiers: &Specifiers,
    ) -> Result<(), TinyErr> {
        let Declarator { name, ty, span, .. } = declarator;
        if attributes.inlining == Inlining::Never || attributes.naked {
            let msg = "this attribute cannot be applied to a global variable";
            return Err(TinyErr::at(span, msg));
        }
        let (ty, init) = self.parse_initialized(ty)?;
        self.declare(&name, Meaning::Declared(ty.clone()));
        let thread_local = specifiers.thread_local;
        if specifiers.storage == Storage::Extern && init.is_none() {
            if attributes.placement != Placement::default() {
                return Err(TinyErr::at(span, "this attribute goes on a definition"));
            }
            self.program.extern_globals.push(ExternGlobalVar {
                name,
                ty,
                thread_local,
                span,
            });
            return Ok(());
        }
        self.structs().check_complete(&ty, span)?;
        if let CType::Array(_, 0) = ty {
            let msg = format!("the array '{name}' has no length");
            return Err(TinyErr::at(span, msg));
        }
        let global = GlobalVar {
            linkage: self.linkage(&name, span)?,
            name,
            declared_in: None,
            ty,
            init,
            placement: attributes.placement,
            thread_local,
            span,
        };
        // Of the declarations without an initializer and the one that can have it, all are the
        // same variable (6.9.2p2).
        let earlier = self.program.global_vars.iter_mut().find(|earlier| {
            earlier.name == global.name
                && earlier.ty == global.ty
                && earlier.thread_local == global.thread_local
                && (earlier.init.is_none() || global.init.is_none())
        });
        match earlier {
            Some(earlier) => {
                let placement = &mut earlier.placement;
                placement.align = placement.align.max(global.placement.align);
                placement.section = placement.section.take().or(global.placement.section);
                earlier.init = earlier.init.take().or(global.init);
            }
            None => self.program.global_vars.push(global),
        }
        Ok(())
    }

    /// The body of a function, whose declarator has been read.
    fn finish_function(
        &mut self,
        declarator: Declarator,
        attributes: Attributes,
        span: Span,
    ) -> Result<(), TinyErr> {
        let declared = declared_function(&declarator, span);
        if declared.ty.variadic && declared.ty.conv != CallConv::SysV && !attributes.naked {
            let msg = "a function with '...' is defined for the System V convention only";
            return Err(TinyErr::at(span, msg));
        }
        if attributes.naked {
            let text = self.parse_asm_block()?;
            self.program.naked_functions.push(NakedFn {
                linkage: self.linkage(&declarator.name, span)?,
                name: declarator.name,
                text,
                placement: attributes.placement,
                span,
            });
            self.program.extern_decls.push(declared);
            return Ok(());
        }
        let mut params = Vec::new();
        for param in declarator.params {
            let msg = "a parameter of a function definition needs a name";
            let name = param.name.ok_or_else(|| TinyErr::at(param.span, msg))?;
            params.push((param.ty, name));
        }
        let body_span = *self.span();
        self.function.clone_from(&declarator.name);
        self.jumps = Jumps::default();
        let body = self.in_scope(|parser| {
            for (ty, name) in &params {
                parser.declare(name, Meaning::Declared(ty.clone()));
            }
            parser.parse_block()
        })?;
        self.program.functions.push(FnDef {
            linkage: self.linkage(&declarator.name, span)?,
            name: declarator.name,
            return_type: declared.ty.ret,
            params,
            variadic: declared.ty.variadic,
            body,
            inlining: attributes.inlining,
            conv: declared.ty.conv,
            placement: attributes.placement,
            span,
            body_span,
            jumps: std::mem::take(&mut self.jumps),
        });
        Ok(())
    }

    /// The linkage of the definition of `name` outside of functions. One declaration that says
    /// `static` is enough: those after it need not repeat it (6.2.2p5).
    fn linkage(&self, name: &str, span: Span) -> Result<Linkage, TinyErr> {
        let error = |msg: &str| Err(TinyErr::at(span, format!("'{name}' is {msg}")));
        let is_local = self.local.contains(name);
        let is_weak = self.program.weak.contains(name);
        Ok(match (is_weak, self.program.hidden.contains(name)) {
            (true, true) => return error("both weak and hidden, which is not supported"),
            (true, false) if is_local => return error("weak, and has to be public"),
            (true, false) => Linkage::Weak,
            _ if is_local => Linkage::Local,
            (false, true) => Linkage::Hidden,
            (false, false) => Linkage::Global,
        })
    }

    /// The number of the label each element of an array of label addresses names.
    fn label_numbers(&self, ty: &CType, init: Option<&[Item]>) -> Option<Vec<usize>> {
        let CType::Array(element, length) = ty else {
            return None;
        };
        if !matches!(element.unqualified(), CType::Ptr(_)) {
            return None;
        }
        let mut labels = vec![0; *length];
        for item in init? {
            let Constant::Int(number) = evaluate(&item.value, self.structs())? else {
                return None;
            };
            let number = usize::try_from(number.bits).ok()?;
            if number > self.jumps.addressed.len() {
                return None;
            }
            *labels.get_mut(item.offset as usize / 8)? = number;
        }
        Some(labels)
    }

    /// What `name` is in an expression.
    pub(super) fn named(&self, name: String) -> Expr {
        match self.meaning(&name) {
            Some(Meaning::Constant(value)) => Expr::IntLit(value.clone()),
            Some(Meaning::Global(global)) => {
                if let Some(table) = self.jumps.tables.get(global) {
                    table.mentions.set(table.mentions.get() + 1);
                }
                Expr::Var(global.clone())
            }
            _ => Expr::Var(name),
        }
    }

    /// Reads and checks a `_Static_assert` (6.7.10), if one is here.
    pub(super) fn take_static_assert(&mut self) -> Result<bool, TinyErr> {
        let span = *self.span();
        if !matches!(self.peek(), Token::Ident(name) if name == "_Static_assert") {
            return Ok(false);
        }
        self.advance();
        self.expect(Token::LParen)?;
        let holds = self.parse_constant()? != 0;
        let message = if self.eat(Token::Comma) {
            self.parse_strings()?
        } else {
            String::new()
        };
        self.expect(Token::RParen)?;
        self.expect(Token::Semi)?;
        if !holds {
            return Err(TinyErr::at(span, format!("assertion failed: {message}")));
        }
        Ok(true)
    }

    /// `_Alignof` of a type (6.5.3.4), which has been read up to the parenthesis.
    pub(super) fn parse_alignof(&mut self, span: Span) -> Result<SpannedExpr, TinyErr> {
        self.expect(Token::LParen)?;
        let ty = self.parse_type()?;
        self.structs().check_complete(&ty, span)?;
        self.expect(Token::RParen)?;
        let align = IntConst {
            bits: self.structs().alignment_of(&ty).into(),
            ty: CType::ULong,
        };
        Ok(SpannedExpr::new(Expr::IntLit(align), span))
    }

    /// `sizeof`, of a type or of an expression (6.5.3.4).
    pub(super) fn parse_sizeof(&mut self, span: Span) -> Result<SpannedExpr, TinyErr> {
        self.advance();
        let is_type = self.at(Token::LParen) && self.starts_type(self.peek_second());
        let expr = if is_type {
            self.advance();
            let ty = self.parse_type()?;
            self.expect(Token::RParen)?;
            Expr::Sizeof(ty)
        } else {
            let value = self.parse_unary()?;
            if self.typing(|typing| typing.is_bit_field(&value)) {
                return Err(TinyErr::at(value.span, "sizeof of a bit-field"));
            }
            if let Some((element, length)) = self.varying_array(&value) {
                let size = varying_size(length, element, span);
                return Ok(SpannedExpr::new(size, span));
            }
            let ty = self.typing(|typing| typing.of(&value));
            let msg = "the type of this operand of sizeof is not known";
            Expr::Sizeof(ty.ok_or_else(|| TinyErr::at(value.span, msg))?)
        };
        Ok(SpannedExpr::new(expr, span))
    }
}

/// How many bytes an array has whose length the variable `length` holds.
fn varying_size(length: &str, element: &CType, span: Span) -> Expr {
    let boxed = |expr| Box::new(SpannedExpr::new(expr, span));
    Expr::BinOp {
        op: BinOp::Mul,
        lhs: boxed(Expr::Var(length.to_string())),
        rhs: boxed(Expr::Sizeof(element.clone())),
    }
}

fn declared_function(declarator: &Declarator, span: Span) -> ExternDecl {
    let CType::Function(ty) = &declarator.ty else {
        unreachable!("'{}' is a function", declarator.name);
    };
    ExternDecl {
        name: declarator.name.clone(),
        ty: (**ty).clone(),
        span,
    }
}
