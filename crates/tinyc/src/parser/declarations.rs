//! Declarations (C17, section 6.7) and what stands outside of functions (6.9).

use super::*;
use crate::ast::{Expr, SpannedExpr, Stmt};
use crate::constant::{Constant, evaluate};
use crate::initializer::{Designator, Initializer, Item, Member, flatten};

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

/// One name a declaration declares.
struct Declarator {
    name: String,
    /// What a function returns, or the type of anything else.
    ty: CType,
    /// The parameters of a function, and whether `...` follows them.
    params: Option<(Vec<ParsedParam>, bool)>,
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
        self.key() == (0, 0, 0, 0, 0, 0, 0, 0)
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
                    "_Thread_local" | "__thread" | "__extension__"
                ) || matches!(self.meaning(name), Some(Meaning::Type(_)))
            }
            Token::Struct
            | Token::Union
            | Token::Enum
            | Token::Volatile
            | Token::Ignored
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
        let ty = self.parse_pointers(specifiers.ty)?;
        self.parse_array_dims(ty)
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
                Token::Volatile => volatile = true,
                Token::Typedef => storage = Storage::Typedef,
                Token::Extern => storage = Storage::Extern,
                Token::Static => storage = Storage::Static,
                Token::Struct | Token::Union if is_first => {
                    named = Some(self.parse_record()?);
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
                    ("_Thread_local" | "__thread", _) => thread_local = true,
                    ("__extension__", _) => {}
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
        if !volatile || ty.is_volatile() {
            return Ok(ty);
        }
        if ty.is_struct() || ty == CType::Void {
            let msg = format!("volatile {ty:?} is not supported");
            return Err(TinyErr::at(*self.span(), msg));
        }
        Ok(CType::Volatile(Box::new(ty)))
    }

    /// Any number of `[N]` behind an element type. The first is the outermost:
    /// `int m[2][3]` is 2 arrays of 3 (6.5.2.1p3). It may be empty, and its length is then
    /// zero until an initializer gives it.
    fn parse_array_dims(&mut self, element: CType) -> Result<CType, TinyErr> {
        let mut dims = Vec::new();
        while self.eat(Token::LBracket) {
            let span = *self.span();
            if self.at(Token::RBracket) && dims.is_empty() {
                dims.push(0);
            } else {
                let length = self.parse_constant()?;
                if length <= 0 {
                    let msg = format!("array size must be positive, got {length}");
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
            Some(Constant::Int(value)) => Ok(value.bits),
            _ => Err(TinyErr::at(span, "expected an integer constant")),
        }
    }

    fn parse_declarator(
        &mut self,
        base: &CType,
        attributes: &mut Attributes,
    ) -> Result<Declarator, TinyErr> {
        let span = *self.span();
        let ty = self.parse_pointers(base.clone())?;
        self.parse_attributes(attributes)?;
        if self.at(Token::LParen) {
            let msg = "pointers to functions and to arrays are not supported";
            return Err(TinyErr::at(span, msg));
        }
        let name = self.expect_ident("identifier")?;
        let (ty, params) = if self.at(Token::LParen) {
            (ty, Some(self.parse_param_list()?))
        } else {
            (self.parse_array_dims(ty)?, None)
        };
        self.parse_attributes(attributes)?;
        Ok(Declarator {
            name,
            ty,
            params,
            span,
        })
    }

    /// `struct` or `union`, a tag, members, or both of the last two (6.7.2.1).
    fn parse_record(&mut self) -> Result<CType, TinyErr> {
        let span = *self.span();
        let is_union = self.advance().token == Token::Union;
        let name = if self.at(Token::LBrace) {
            format!("<unnamed {}>", self.unique())
        } else {
            self.expect_ident("struct name")?
        };
        if self.eat(Token::LBrace) {
            let mut fields = Vec::new();
            while !self.eat(Token::RBrace) {
                self.parse_members(&mut fields)?;
            }
            self.program.structs.define(&name, fields, is_union, span)?;
        }
        Ok(CType::Struct(name))
    }

    fn parse_members(&mut self, fields: &mut Vec<(String, CType)>) -> Result<(), TinyErr> {
        let base = self.parse_specifiers()?.ty;
        if base.is_struct() && self.at(Token::Semi) {
            fields.push((String::new(), base.clone()));
        }
        while !self.at(Token::Semi) {
            let declarator = self.parse_declarator(&base, &mut Attributes::default())?;
            if self.at(Token::Colon) {
                return Err(TinyErr::at(*self.span(), "bit-fields are not supported"));
            }
            if declarator.params.is_some() {
                return Err(TinyErr::at(
                    declarator.span,
                    "a member cannot be a function",
                ));
            }
            fields.push((declarator.name, declarator.ty));
            if !self.eat(Token::Comma) {
                break;
            }
        }
        self.expect(Token::Semi)?;
        Ok(())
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
    /// `...`. An array parameter is adjusted to a pointer. Returns the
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
        let base = self.parse_specifiers()?.ty;
        let ty = self.parse_pointers(base)?;
        if ty == CType::Void {
            return Err(TinyErr::at(span, "a parameter cannot have type void"));
        }
        if self.at(Token::LParen) {
            let msg = "pointers to functions and to arrays are not supported";
            return Err(TinyErr::at(span, msg));
        }
        let name = match self.peek().clone() {
            Token::Ident(name) => {
                self.advance();
                Some(name)
            }
            _ => None,
        };
        let ty = self.parse_array_dims(ty)?.decay();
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
        self.structs().check_complete(&ty, span)?;
        let flattened = self.typing(|typing| {
            let is_struct = |expr: &SpannedExpr| typing.of(expr).is_some_and(|ty| ty.is_struct());
            flatten(&ty, &init, typing.structs, &is_struct)
        })?;
        let ty = match ty {
            CType::Array(elem, 0) => CType::Array(elem, flattened.length),
            ty => ty,
        };
        Ok((ty, Some(flattened.items)))
    }

    fn parse_initializer(&mut self) -> Result<Initializer, TinyErr> {
        let span = *self.span();
        if !self.eat(Token::LBrace) {
            return Ok(Initializer::Value(self.parse_assignment_expr()?));
        }
        let mut members = Vec::new();
        while !self.eat(Token::RBrace) {
            let designators = self.parse_designators()?;
            let value = self.parse_initializer()?;
            members.push(Member { designators, value });
            if !self.eat(Token::Comma) {
                self.expect(Token::RBrace)?;
                break;
            }
        }
        Ok(Initializer::List(members, span))
    }

    /// What stands before a member's value, through the `=`, as in `.corners[1].x = `.
    fn parse_designators(&mut self) -> Result<Vec<Designator>, TinyErr> {
        let mut designators = Vec::new();
        loop {
            if self.eat(Token::Dot) {
                let field = self.expect_ident("a member's name")?;
                designators.push(Designator::Field(field));
            } else if self.eat(Token::LBracket) {
                let at = *self.span();
                let index = usize::try_from(self.parse_constant()?)
                    .map_err(|_| TinyErr::at(at, "an index cannot be negative"))?;
                self.expect(Token::RBracket)?;
                designators.push(Designator::Index(index));
            } else {
                break;
            }
        }
        if !designators.is_empty() {
            self.expect(Token::Assign)?;
        }
        Ok(designators)
    }

    /// A declaration in a function, through its `;`. Each declarator becomes a `VarDecl` of
    /// its own, in order, so that each initializer sees the names declared before it.
    pub(super) fn parse_declaration(&mut self) -> Result<Vec<Stmt>, TinyErr> {
        let specifiers = self.parse_specifiers()?;
        let mut decls = Vec::new();
        while !self.at(Token::Semi) {
            let mut attributes = specifiers.attributes.clone();
            let declarator = self.parse_declarator(&specifiers.ty, &mut attributes)?;
            let Declarator { name, ty, span, .. } = declarator;
            if declarator.params.is_some() || specifiers.storage == Storage::Extern {
                let msg = "a function or an extern variable is declared outside of functions";
                return Err(TinyErr::at(span, msg));
            }
            if ty == CType::Void && specifiers.storage != Storage::Typedef {
                let msg = format!("variable '{name}' has type void");
                return Err(TinyErr::at(span, msg));
            }
            match specifiers.storage {
                Storage::Typedef => self.declare(&name, Meaning::Type(ty)),
                Storage::Static => {
                    let global = format!("{name}.{}", self.unique());
                    self.declare(&name, Meaning::Static(global.clone()));
                    self.scopes[0].insert(global.clone(), Meaning::Variable(ty.clone()));
                    let (ty, init) = self.parse_initialized(ty)?;
                    self.scopes[0].insert(global.clone(), Meaning::Variable(ty.clone()));
                    self.structs().check_complete(&ty, span)?;
                    self.program.global_vars.push(GlobalVar {
                        name: global,
                        declared_in: Some((self.function.clone(), name)),
                        ty,
                        init,
                        placement: attributes.placement,
                        thread_local: specifiers.thread_local,
                        span,
                    });
                }
                _ => {
                    // In scope from here, its own initializer included (6.2.1p7).
                    self.declare(&name, Meaning::Variable(ty.clone()));
                    let (ty, init) = self.parse_initialized(ty)?;
                    self.declare(&name, Meaning::Variable(ty.clone()));
                    self.structs().check_complete(&ty, span)?;
                    if let CType::Array(_, 0) = ty {
                        let msg = format!("the array '{name}' has no length");
                        return Err(TinyErr::at(span, msg));
                    }
                    decls.push(Stmt::VarDecl {
                        ty,
                        name,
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

    /// A function, or a declaration outside of one.
    pub(super) fn parse_external_declaration(&mut self) -> Result<(), TinyErr> {
        let start = *self.span();
        let specifiers = self.parse_specifiers()?;
        while !self.at(Token::Semi) {
            let mut attributes = specifiers.attributes.clone();
            let declarator = self.parse_declarator(&specifiers.ty, &mut attributes)?;
            if specifiers.storage == Storage::Typedef {
                if declarator.params.is_some() {
                    let msg = "a type of functions is not supported";
                    return Err(TinyErr::at(declarator.span, msg));
                }
                self.declare(&declarator.name, Meaning::Type(declarator.ty));
            } else {
                let ty = declarator.ty.clone();
                let meaning = if declarator.params.is_some() {
                    Meaning::Function(ty)
                } else {
                    Meaning::Variable(ty)
                };
                self.declare(&declarator.name, meaning);
                if declarator.params.is_none() {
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
                    let declared = declared_function(&declarator, &attributes, start);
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
        if attributes.noinline || attributes.naked || attributes.conv.is_some() {
            let msg = "this attribute cannot be applied to a global variable";
            return Err(TinyErr::at(span, msg));
        }
        let (ty, init) = self.parse_initialized(ty)?;
        self.declare(&name, Meaning::Variable(ty.clone()));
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
        self.program.global_vars.push(GlobalVar {
            name,
            declared_in: None,
            ty,
            init,
            placement: attributes.placement,
            thread_local,
            span,
        });
        Ok(())
    }

    /// The body of a function, whose declarator has been read.
    fn finish_function(
        &mut self,
        declarator: Declarator,
        attributes: Attributes,
        span: Span,
    ) -> Result<(), TinyErr> {
        let declared = declared_function(&declarator, &attributes, span);
        // Only the caller's half is implemented. Naming the callee-side gap
        // here beats compiling a body whose `...` arguments it cannot read.
        if declared.variadic {
            let msg = "variadic function definitions are not supported";
            return Err(TinyErr::at(span, msg));
        }
        if attributes.naked {
            let text = self.parse_asm_block()?;
            self.program.naked_functions.push(NakedFn {
                name: declarator.name,
                text,
                placement: attributes.placement,
                span,
            });
            self.program.extern_decls.push(declared);
            return Ok(());
        }
        let mut params = Vec::new();
        for param in declarator.params.into_iter().flat_map(|(params, _)| params) {
            let msg = "a parameter of a function definition needs a name";
            let name = param.name.ok_or_else(|| TinyErr::at(param.span, msg))?;
            params.push((param.ty, name));
        }
        let body_span = *self.span();
        self.function.clone_from(&declarator.name);
        let body = self.in_scope(|parser| {
            for (ty, name) in &params {
                parser.declare(name, Meaning::Variable(ty.clone()));
            }
            parser.parse_block()
        })?;
        self.program.functions.push(FnDef {
            name: declarator.name,
            return_type: declarator.ty,
            params,
            body,
            noinline: attributes.noinline,
            conv: declared.conv,
            placement: attributes.placement,
            span,
            body_span,
        });
        Ok(())
    }

    /// What `name` is in an expression.
    pub(super) fn named(&self, name: String) -> Expr {
        match self.meaning(&name) {
            Some(Meaning::Constant(value)) => Expr::IntLit(value.clone()),
            Some(Meaning::Static(global)) => Expr::Var(global.clone()),
            _ => Expr::Var(name),
        }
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
            let ty = self.typing(|typing| typing.of(&value));
            let msg = "the type of this operand of sizeof is not known";
            Expr::Sizeof(ty.ok_or_else(|| TinyErr::at(value.span, msg))?)
        };
        Ok(SpannedExpr::new(expr, span))
    }
}

/// What the callers of a function need to know of it.
fn declared_function(declarator: &Declarator, attributes: &Attributes, span: Span) -> ExternDecl {
    let (params, variadic) = declarator.params.as_ref().expect("it is a function");
    ExternDecl {
        name: declarator.name.clone(),
        return_type: declarator.ty.clone(),
        params: params.iter().map(|param| param.ty.clone()).collect(),
        variadic: *variadic,
        conv: attributes.conv_with(params.len()),
        span,
    }
}
