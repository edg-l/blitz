//! From tokens to a syntax tree. What a name means decides how C is read, so the parser
//! keeps the scopes: which names are types, and which are constants.

use std::collections::{HashMap, HashSet};

use blitzgen::ir::call_conv::CallConv;
use blitzgen::ir::function::{Inlining, Linkage, Placement};

use crate::ast::{
    CType, ExternDecl, ExternGlobalVar, FnDef, FunctionType, GlobalVar, IntConst, Jumps, NakedFn,
    Program, SpannedExpr, StartFunction,
};
use crate::codegen::VA_LIST_TAG;
use crate::error::TinyErr;
use crate::layout::{MemberDecl, RecordKind, StructRegistry};
use crate::lexer::{Span, SpannedToken, Token};
use crate::typing::Typing;

mod asm;
mod declarations;
mod expressions;
mod statements;

/// What the `__attribute__((...))` of a definition say.
#[derive(Clone, Default)]
struct Attributes {
    inlining: Inlining,
    naked: bool,
    returns_twice: bool,
    /// Goes on a struct or a union and not on what is declared with it.
    packed: bool,
    conv: Option<CallConv>,
    placement: Placement,
    weak: bool,
    hidden: bool,
    /// The sections that the function's address goes in, to run before `main` or after it.
    runs_from: Vec<String>,
}

impl Attributes {
    /// Refuses an alignment on the name of a type, which has none of its own.
    fn check_type_name(&self, span: Span) -> Result<(), TinyErr> {
        if self.placement.align > 0 {
            let msg = "an alignment on a typedef is not supported";
            return Err(TinyErr::at(span, msg));
        }
        Ok(())
    }

    /// Gives `ty`, a function or a pointer to one, the calling convention that is named, if
    /// one is.
    fn apply_conv(&self, ty: &mut CType, span: Span) -> Result<(), TinyErr> {
        let Some(conv) = self.conv else {
            return Ok(());
        };
        match ty {
            CType::Function(function) => {
                function.conv = match conv {
                    // As in gcc, the second parameter of a handler is the error code.
                    CallConv::Interrupt { .. } => CallConv::Interrupt {
                        error_code: function.params.len() > 1,
                    },
                    conv => conv,
                };
                Ok(())
            }
            CType::Ptr(target) => self.apply_conv(target, span),
            _ => Err(TinyErr::at(span, "this attribute goes on a function")),
        }
    }
}

/// What a name stands for in a scope.
#[derive(Clone)]
enum Meaning {
    Type(CType),
    /// An enumeration constant.
    Constant(IntConst),
    /// In a function, the function or the variable outside of it of this name: what `extern`
    /// declares, or a `static` variable.
    Global(String),
    /// A variable or a function of this type.
    Declared(CType),
    /// An array of `element`s whose length the variable `length` holds. The name is that of a
    /// pointer to the first.
    Varying {
        element: CType,
        length: String,
    },
}

pub struct Parser {
    tokens: Vec<SpannedToken>,
    pos: usize,
    /// The innermost scope last.
    scopes: Vec<HashMap<String, Meaning>>,
    /// Numbers the structs, unions and static variables that need a name of their own.
    next_unique: usize,
    /// The functions and variables declared `static` outside of functions.
    local: HashSet<String>,
    /// The function whose body is being parsed.
    function: String,
    /// The labels and switches of that function so far.
    jumps: Jumps,
    /// How many arrays of variable length are in scope.
    varying: usize,
    /// Whether the array lengths parsed next may start with one that varies.
    may_vary: bool,
    /// That length, once it has been parsed.
    varying_length: Option<SpannedExpr>,
    program: Program,
}

impl Parser {
    pub fn parse(tokens: Vec<SpannedToken>) -> Result<Program, TinyErr> {
        let mut parser = Parser {
            tokens,
            pos: 0,
            scopes: vec![HashMap::new()],
            next_unique: 0,
            local: HashSet::new(),
            function: String::new(),
            jumps: Jumps::default(),
            varying: 0,
            may_vary: false,
            varying_length: None,
            program: Program::default(),
        };
        parser.declare_builtin_types()?;
        while !parser.at(Token::Eof) {
            if !parser.eat(Token::Semi) && !parser.take_static_assert()? {
                parser.parse_external_declaration()?;
            }
        }
        Ok(parser.program)
    }

    /// Declares the types that are built in: `__builtin_va_list` as section 3.5.7 of the System V
    /// AMD64 ABI does, and the other names of `__int128`.
    fn declare_builtin_types(&mut self) -> Result<(), TinyErr> {
        let address = || CType::Ptr(Box::new(CType::Void));
        let member = |name: &str, ty| MemberDecl {
            name: name.to_string(),
            ty,
            width: None,
            align: 0,
        };
        let members = vec![
            member("gp_offset", CType::UInt),
            member("fp_offset", CType::UInt),
            member("overflow_arg_area", address()),
            member("reg_save_area", address()),
        ];
        let span = *self.span();
        let structs = &mut self.program.structs;
        structs.define(VA_LIST_TAG, members, RecordKind::default(), span)?;
        let list = CType::Array(Box::new(CType::Struct(VA_LIST_TAG.to_string())), 1);
        self.declare("__builtin_va_list", Meaning::Type(list));
        self.declare("__int128_t", Meaning::Type(CType::Int128));
        self.declare("__uint128_t", Meaning::Type(CType::UInt128));
        Ok(())
    }

    fn structs(&self) -> &StructRegistry {
        &self.program.structs
    }

    fn unique(&mut self) -> usize {
        self.next_unique += 1;
        self.next_unique
    }

    fn meaning(&self, name: &str) -> Option<&Meaning> {
        self.scopes.iter().rev().find_map(|scope| scope.get(name))
    }

    fn typing<T>(&self, ask: impl FnOnce(Typing) -> T) -> T {
        let names = |name: &str| match self.meaning(name)? {
            Meaning::Declared(ty) => Some(ty.clone()),
            Meaning::Varying { element, .. } => Some(CType::Ptr(Box::new(element.clone()))),
            Meaning::Global(global) => match self.scopes[0].get(global)? {
                Meaning::Declared(ty) => Some(ty.clone()),
                _ => None,
            },
            _ => None,
        };
        ask(Typing {
            structs: self.structs(),
            names: &names,
        })
    }

    fn declare(&mut self, name: &str, meaning: Meaning) {
        let scope = self.scopes.last_mut().expect("the file's scope is open");
        scope.insert(name.to_string(), meaning);
    }

    /// Runs `parse` in a scope of its own.
    fn in_scope<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, TinyErr>,
    ) -> Result<T, TinyErr> {
        self.scopes.push(HashMap::new());
        let varying = self.varying;
        let parsed = parse(self);
        self.varying = varying;
        self.scopes.pop();
        parsed
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos].token
    }

    /// The token after the next one.
    fn peek_second(&self) -> &Token {
        let last = self.tokens.len() - 1;
        &self.tokens[(self.pos + 1).min(last)].token
    }

    fn span(&self) -> &Span {
        &self.tokens[self.pos].span
    }

    fn at(&self, tok: Token) -> bool {
        self.peek() == &tok
    }

    fn advance(&mut self) -> &SpannedToken {
        let t = &self.tokens[self.pos];
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    /// Takes the next token if it is `tok`, and returns whether it was.
    fn eat(&mut self, tok: Token) -> bool {
        let found = self.at(tok);
        if found {
            self.advance();
        }
        found
    }

    fn expect_ident(&mut self, context: &str) -> Result<String, TinyErr> {
        let tok = self.advance().clone();
        match tok.token {
            Token::Ident(name) => Ok(name),
            other => Err(TinyErr::at(
                tok.span,
                format!("expected {context}, got {other:?}"),
            )),
        }
    }

    fn expect(&mut self, tok: Token) -> Result<&SpannedToken, TinyErr> {
        if self.peek() == &tok {
            Ok(self.advance())
        } else {
            let msg = format!("expected {tok:?}, got {:?}", self.peek());
            Err(TinyErr::at(*self.span(), msg))
        }
    }

    /// One or more string literals in a row, which are one (C17 5.1.1.2, phase 6).
    fn parse_string_bytes(&mut self) -> Result<Vec<u8>, TinyErr> {
        let span = *self.span();
        let mut bytes = Vec::new();
        let mut found = false;
        while let Token::StringLit(part) = self.peek().clone() {
            self.advance();
            bytes.extend(part);
            found = true;
        }
        if !found {
            return Err(TinyErr::at(span, "expected a string"));
        }
        Ok(bytes)
    }

    fn parse_strings(&mut self) -> Result<String, TinyErr> {
        let bytes = self.parse_string_bytes()?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Reads any number of `__attribute__((...))` into `attributes`.
    fn parse_attributes(&mut self, attributes: &mut Attributes) -> Result<(), TinyErr> {
        while matches!(self.peek(), Token::Ident(s) if s == "__attribute__") {
            self.advance();
            self.expect(Token::LParen)?;
            self.expect(Token::LParen)?;
            self.parse_attribute(attributes)?;
            while self.at(Token::Comma) {
                self.advance();
                self.parse_attribute(attributes)?;
            }
            self.expect(Token::RParen)?;
            self.expect(Token::RParen)?;
        }
        Ok(())
    }

    /// The parentheses of `_Alignas` or `aligned`, with a number or a type (6.7.5).
    fn parse_alignment(&mut self, attributes: &mut Attributes) -> Result<(), TinyErr> {
        self.expect(Token::LParen)?;
        let span = *self.span();
        let align = if self.starts_type(self.peek()) {
            let ty = self.parse_type()?;
            self.structs().check_complete(&ty, span)?;
            self.structs().alignment_of(&ty) as usize
        } else {
            usize::try_from(self.parse_constant()?).unwrap_or(0)
        };
        if !align.is_power_of_two() {
            return Err(TinyErr::at(span, "an alignment has to be a power of two"));
        }
        attributes.placement.align = attributes.placement.align.max(align);
        self.expect(Token::RParen)?;
        Ok(())
    }

    /// Passes over the arguments of an attribute, if it has any.
    fn skip_arguments(&mut self) -> Result<(), TinyErr> {
        if !self.eat(Token::LParen) {
            return Ok(());
        }
        let mut open = 1;
        while open > 0 {
            match self.peek() {
                Token::LParen => open += 1,
                Token::RParen => open -= 1,
                Token::Eof => return Err(TinyErr::at(*self.span(), "an attribute does not end")),
                _ => {}
            }
            self.advance();
        }
        Ok(())
    }

    fn parse_attribute(&mut self, attributes: &mut Attributes) -> Result<(), TinyErr> {
        let span = *self.span();
        let error = |msg| TinyErr {
            line: span.line,
            col: span.col,
            msg,
        };
        // `const` is a keyword everywhere else, which the lexer passes on without its name.
        let name = if self.eat(Token::Ignored) {
            "const".to_string()
        } else {
            self.expect_ident("attribute")?
        };
        // Each has a name that no macro of a program can take, `__weak__` for `weak`.
        let plain = name
            .strip_prefix("__")
            .and_then(|name| name.strip_suffix("__"));
        let name = plain.unwrap_or(&name);
        match name {
            "noinline" => attributes.inlining = Inlining::Never,
            "always_inline" => attributes.inlining = Inlining::Always,
            // Changes nothing a program can see.
            "noreturn" | "unused" | "cold" | "hot" | "pure" | "const" | "malloc" | "nonnull"
            | "returns_nonnull" | "warn_unused_result" | "deprecated" | "format" | "alloc_size"
            | "no_sanitize" | "optimize" | "gnu_inline" | "artificial" | "fallthrough"
            | "nothrow" | "leaf" => self.skip_arguments()?,
            "returns_twice" => attributes.returns_twice = true,
            "naked" => attributes.naked = true,
            "packed" => attributes.packed = true,
            "ms_abi" => attributes.conv = Some(CallConv::Win64),
            "sysv_abi" => attributes.conv = Some(CallConv::SysV),
            "interrupt" => attributes.conv = Some(CallConv::Interrupt { error_code: false }),
            "weak" => attributes.weak = true,
            "visibility" => {
                self.expect(Token::LParen)?;
                let visibility = self.parse_strings()?;
                attributes.hidden = match visibility.as_str() {
                    // An internal function is a hidden one that no other module enters by its
                    // address.
                    "hidden" | "internal" => true,
                    "default" => false,
                    other => return Err(error(format!("unsupported visibility: {other}"))),
                };
                self.expect(Token::RParen)?;
            }
            "constructor" | "destructor" => {
                let section = if name == "constructor" {
                    ".init_array"
                } else {
                    ".fini_array"
                };
                let section = if self.eat(Token::LParen) {
                    let priority = self.parse_constant()?;
                    self.expect(Token::RParen)?;
                    format!("{section}.{priority:05}")
                } else {
                    section.to_string()
                };
                attributes.runs_from.push(section);
            }
            "section" => {
                self.expect(Token::LParen)?;
                attributes.placement.section = Some(self.parse_strings()?);
                self.expect(Token::RParen)?;
            }
            "aligned" => {
                // Without a number, the most any type of the target needs.
                if self.at(Token::LParen) {
                    self.parse_alignment(attributes)?;
                } else {
                    attributes.placement.align = attributes.placement.align.max(16);
                }
            }
            other => return Err(error(format!("unsupported attribute: {other}"))),
        }
        Ok(())
    }
}
