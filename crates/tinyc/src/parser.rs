use crate::asm::{AsmOperand, AsmStmt, Constraint};
use crate::ast::{
    BinOp, CType, Expr, ExternDecl, ExternGlobalVar, FnDef, GlobalVar, IntConst, NakedFn, Program,
    SpannedExpr, Stmt, StructDef, UnaryOp,
};
use crate::error::TinyErr;
use crate::lexer::{Span, SpannedToken, Token};
use blitzgen::ir::call_conv::CallConv;
use blitzgen::ir::function::Placement;

/// What the `__attribute__((...))` of a definition say.
#[derive(Default)]
struct Attributes {
    noinline: bool,
    naked: bool,
    conv: Option<CallConv>,
    placement: Placement,
}

impl Attributes {
    /// The calling convention of a function with `params` parameters. As in gcc, the
    /// second one of an interrupt handler is the error code.
    fn conv_with(&self, params: usize) -> CallConv {
        match self.conv.unwrap_or_default() {
            CallConv::Interrupt { .. } => CallConv::Interrupt {
                error_code: params > 1,
            },
            conv => conv,
        }
    }
}

enum FnOrForward {
    Fn(FnDef),
    /// The declaration is what its callers need.
    Naked(NakedFn, ExternDecl),
    Forward(ExternDecl),
}

enum ExternItem {
    Func(ExternDecl),
    Global(ExternGlobalVar),
}

// Pratt binding powers. An operator is taken only while its left power is
// above the level the caller parses at; `infix_bp` holds the binary ones.

/// The comma operator, the loosest.
const BP_COMMA: u8 = 0;
/// An assignment-expression: above the comma, below everything else.
const BP_ASSIGN: u8 = 1;
/// The conditional operator. Taken at `BP_COMMA` and `BP_ASSIGN` only.
const BP_TERNARY: u8 = 2;
/// Operands of the prefix operators and casts, above every binary operator.
const BP_UNARY: u8 = 23;
/// Postfix `[]`, `.`, `->`, `++` and `--`.
const BP_POSTFIX: u8 = 25;

/// One entry of a parameter list, as `parse_param_list` reads it.
struct ParsedParam {
    ty: CType,
    name: Option<String>,
    span: Span,
}

/// The value of a macro that gcc defines for a memory order, which there is no preprocessor
/// to replace.
fn memory_order(name: &str) -> Option<i32> {
    let orders = [
        "RELAXED", "CONSUME", "ACQUIRE", "RELEASE", "ACQ_REL", "SEQ_CST",
    ];
    let name = name.strip_prefix("__ATOMIC_")?;
    orders.iter().position(|&o| o == name).map(|i| i as i32)
}

pub struct Parser {
    tokens: Vec<SpannedToken>,
    pos: usize,
}

impl Parser {
    pub fn parse(tokens: Vec<SpannedToken>) -> Result<Program, TinyErr> {
        let mut p = Parser { tokens, pos: 0 };
        let mut functions = Vec::new();
        let mut naked_functions = Vec::new();
        let mut extern_decls = Vec::new();
        let mut extern_globals = Vec::new();
        let mut struct_defs = Vec::new();
        let mut global_vars = Vec::new();
        while !p.at(Token::Eof) {
            if p.at(Token::Extern) {
                match p.parse_extern()? {
                    ExternItem::Func(d) => extern_decls.push(d),
                    ExternItem::Global(g) => extern_globals.push(g),
                }
            } else if p.at(Token::Struct)
                && p.pos + 2 < p.tokens.len()
                && p.tokens[p.pos + 2].token == Token::LBrace
            {
                struct_defs.push(p.parse_struct_def()?);
            } else {
                let mut attributes = Attributes::default();
                p.parse_attributes(&mut attributes)?;
                let thread_local = p.take_thread_local();

                // Save position to disambiguate function vs global variable.
                let save_pos = p.pos;
                let ty = p.parse_type()?;

                let name_span = *p.span();
                let name = p.expect_ident("identifier")?;

                if p.at(Token::LParen) && !thread_local {
                    // Function definition or forward declaration: restore and re-parse.
                    p.pos = save_pos;
                    match p.parse_function_or_forward_decl(attributes)? {
                        FnOrForward::Fn(f) => functions.push(f),
                        FnOrForward::Naked(f, declared) => {
                            naked_functions.push(f);
                            extern_decls.push(declared);
                        }
                        FnOrForward::Forward(d) => extern_decls.push(d),
                    }
                } else {
                    // Global variable declaration.
                    if attributes.noinline || attributes.naked || attributes.conv.is_some() {
                        return Err(TinyErr {
                            line: name_span.line,
                            col: name_span.col,
                            msg: "this attribute cannot be applied to a global variable".into(),
                        });
                    }
                    // Parse optional array dimensions.
                    let ty = p.parse_array_dims(ty)?;
                    p.parse_attributes(&mut attributes)?;

                    // Parse optional initializer.
                    let init = if p.at(Token::Assign) {
                        p.advance();
                        let init_tok = p.advance().clone();
                        match &init_tok.token {
                            Token::IntLit(c) => Some(c.bits),
                            other => {
                                return Err(TinyErr {
                                    line: init_tok.span.line,
                                    col: init_tok.span.col,
                                    msg: format!(
                                        "global initializer must be an integer constant, got {other:?}"
                                    ),
                                });
                            }
                        }
                    } else {
                        None
                    };

                    p.expect(Token::Semi)?;
                    global_vars.push(GlobalVar {
                        name,
                        ty,
                        init,
                        placement: attributes.placement,
                        thread_local,
                        span: name_span,
                    });
                }
            }
        }
        Ok(Program {
            functions,
            naked_functions,
            extern_decls,
            extern_globals,
            struct_defs,
            global_vars,
        })
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos].token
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

    fn expect_ident(&mut self, context: &str) -> Result<String, TinyErr> {
        let tok = self.advance().clone();
        match &tok.token {
            Token::Ident(s) => Ok(s.clone()),
            other => Err(TinyErr {
                line: tok.span.line,
                col: tok.span.col,
                msg: format!("expected {context}, got {other:?}"),
            }),
        }
    }

    fn expect(&mut self, tok: Token) -> Result<&SpannedToken, TinyErr> {
        if self.peek() == &tok {
            Ok(self.advance())
        } else {
            let span = *self.span();
            Err(TinyErr {
                line: span.line,
                col: span.col,
                msg: format!("expected {tok:?}, got {:?}", self.peek()),
            })
        }
    }

    /// Returns true if the current token starts a type specifier.
    /// Whether `tok` begins a type name: a type specifier keyword or `struct`.
    fn starts_type(tok: &Token) -> bool {
        matches!(
            tok,
            Token::Void
                | Token::Char
                | Token::Short
                | Token::Int
                | Token::Long
                | Token::Signed
                | Token::Unsigned
                | Token::Volatile
                | Token::Float
                | Token::Double
                | Token::Struct
        )
    }

    fn peek_is_type(&self) -> bool {
        Self::starts_type(self.peek())
    }

    /// Parse zero or more `[N]` array dimension suffixes behind an element type. The first
    /// is the outermost: `int m[2][3]` is 2 arrays of 3 (C11, section 6.5.2.1p3).
    fn parse_array_dims(&mut self, element: CType) -> Result<CType, TinyErr> {
        let mut dims = Vec::new();
        while self.at(Token::LBracket) {
            self.advance();
            let dim_tok = self.advance().clone();
            let dim = match &dim_tok.token {
                Token::IntLit(c) if c.bits > 0 => c.bits as usize,
                Token::IntLit(c) => {
                    let n = c.bits;
                    return Err(TinyErr {
                        line: dim_tok.span.line,
                        col: dim_tok.span.col,
                        msg: format!("array size must be positive, got {n}"),
                    });
                }
                other => {
                    return Err(TinyErr {
                        line: dim_tok.span.line,
                        col: dim_tok.span.col,
                        msg: format!("expected array size, got {other:?}"),
                    });
                }
            };
            self.expect(Token::RBracket)?;
            dims.push(dim);
        }
        let array_of = |ty, dim| CType::Array(Box::new(ty), dim);
        Ok(dims.into_iter().rev().fold(element, array_of))
    }

    /// Parse a type specifier, advancing past all consumed tokens.
    /// A type name: base specifiers, then any `*`s and array dimensions, as a
    /// cast, `sizeof` or a parameter writes it.
    fn parse_type(&mut self) -> Result<CType, TinyErr> {
        let base = self.parse_base_type()?;
        let ty = self.parse_pointers(base)?;
        // Parse array dimensions in type context (e.g. sizeof(int[10]))
        self.parse_array_dims(ty)
    }

    /// The specifiers a declaration shares between its declarators: `struct
    /// S` or a run of arithmetic specifiers. The `*`s belong to each
    /// declarator, not to this (C17 6.7.6): `int *p, q` declares one pointer.
    fn parse_base_type(&mut self) -> Result<CType, TinyErr> {
        let before = self.eat_volatile();
        let ty = self.parse_unqualified_type()?;
        let after = self.eat_volatile();
        self.qualify(ty, before || after)
    }

    /// The `*`s of a declarator, each with its qualifier (C17 6.7.6.1).
    fn parse_pointers(&mut self, mut ty: CType) -> Result<CType, TinyErr> {
        while self.at(Token::Star) {
            self.advance();
            let volatile = self.eat_volatile();
            ty = self.qualify(CType::Ptr(Box::new(ty)), volatile)?;
        }
        Ok(ty)
    }

    fn eat_volatile(&mut self) -> bool {
        let mut found = false;
        while self.at(Token::Volatile) {
            self.advance();
            found = true;
        }
        found
    }

    fn qualify(&self, ty: CType, volatile: bool) -> Result<CType, TinyErr> {
        if !volatile {
            return Ok(ty);
        }
        if ty.is_struct() || ty == CType::Void {
            let span = *self.span();
            return Err(TinyErr {
                line: span.line,
                col: span.col,
                msg: format!("volatile {ty:?} is not supported"),
            });
        }
        Ok(CType::Volatile(Box::new(ty)))
    }

    fn parse_unqualified_type(&mut self) -> Result<CType, TinyErr> {
        let base = if self.at(Token::Struct) {
            self.advance();
            let name_tok = self.advance().clone();
            match &name_tok.token {
                Token::Ident(s) => CType::Struct(s.clone()),
                other => {
                    return Err(TinyErr {
                        line: name_tok.span.line,
                        col: name_tok.span.col,
                        msg: format!("expected struct name, got {other:?}"),
                    });
                }
            }
        } else {
            self.parse_arithmetic_specifiers()?
        };
        Ok(base)
    }

    /// A local declaration with one or more declarators, through its `;`
    /// (C17 6.7): `int a = 1, *p = &a, buf[4];`. Each declarator becomes a
    /// `VarDecl` of its own, in order, so each initializer sees the names
    /// declared before it. An initializer is an assignment-expression, so the
    /// comma between declarators is never taken for the comma operator.
    fn parse_declaration(&mut self) -> Result<Vec<Stmt>, TinyErr> {
        let base = self.parse_base_type()?;
        let mut decls = Vec::new();
        loop {
            let span = *self.span();
            let ty = self.parse_pointers(base.clone())?;
            let name = self.expect_ident("variable name")?;
            let ty = self.parse_array_dims(ty)?;
            if ty == CType::Void {
                return Err(TinyErr {
                    line: span.line,
                    col: span.col,
                    msg: format!("variable '{name}' has type void"),
                });
            }
            let init = if self.at(Token::Assign) {
                if ty.is_array() {
                    let at = *self.span();
                    return Err(TinyErr {
                        line: at.line,
                        col: at.col,
                        msg: "array initializers are not supported".into(),
                    });
                }
                self.advance();
                Some(self.parse_assignment_expr()?)
            } else {
                None
            };
            decls.push(Stmt::VarDecl {
                ty,
                name,
                init,
                span,
            });
            if !self.at(Token::Comma) {
                break;
            }
            self.advance();
        }
        self.expect(Token::Semi)?;
        Ok(decls)
    }

    /// Read a run of type specifier keywords and name the type they denote.
    ///
    /// C17 6.7.2p2 makes a type a multiset of specifiers, in any order:
    /// `long unsigned int` is `unsigned long`, `short int` is `short`, a bare
    /// `signed` is `int`. `long long` is 64 bits here, the same as `long`.
    fn parse_arithmetic_specifiers(&mut self) -> Result<CType, TinyErr> {
        let span = *self.span();
        let (mut void, mut char, mut short, mut int, mut long) = (0, 0, 0, 0, 0);
        let (mut signed, mut unsigned, mut float, mut double) = (0, 0, 0, 0);
        loop {
            let count = match self.peek() {
                Token::Void => &mut void,
                Token::Char => &mut char,
                Token::Short => &mut short,
                Token::Int => &mut int,
                Token::Long => &mut long,
                Token::Signed => &mut signed,
                Token::Unsigned => &mut unsigned,
                Token::Float => &mut float,
                Token::Double => &mut double,
                _ => break,
            };
            *count += 1;
            self.advance();
        }
        let ty = match (
            void,
            char,
            short,
            int,
            long,
            signed + unsigned,
            float,
            double,
        ) {
            (0, 0, 0, 0, 0, 0, 0, 0) => {
                return Err(TinyErr {
                    line: span.line,
                    col: span.col,
                    msg: format!("expected type, got {:?}", self.peek()),
                });
            }
            (1, 0, 0, 0, 0, 0, 0, 0) => Some(CType::Void),
            (0, 0, 0, 0, 0, 0, 1, 0) => Some(CType::Float),
            (0, 0, 0, 0, 0, 0, 0, 1) => Some(CType::Double),
            (0, 1, 0, 0, 0, 0 | 1, 0, 0) => Some(CType::Char),
            (0, 0, 1, 0 | 1, 0, 0 | 1, 0, 0) => Some(CType::Short),
            (0, 0, 0, 0 | 1, 0, 0 | 1, 0, 0) => Some(CType::Int),
            (0, 0, 0, 0 | 1, 1 | 2, 0 | 1, 0, 0) => Some(CType::Long),
            _ => None,
        };
        let ty = match (ty, unsigned) {
            (Some(ty), 0) => ty,
            (Some(CType::Char), 1) => CType::UChar,
            (Some(CType::Short), 1) => CType::UShort,
            (Some(CType::Int), 1) => CType::UInt,
            (Some(CType::Long), 1) => CType::ULong,
            _ => {
                return Err(TinyErr {
                    line: span.line,
                    col: span.col,
                    msg: "invalid or unsupported combination of type specifiers".into(),
                });
            }
        };
        Ok(ty)
    }

    fn parse_struct_def(&mut self) -> Result<StructDef, TinyErr> {
        let struct_span = *self.span();
        self.expect(Token::Struct)?;
        let name = self.expect_ident("struct name")?;
        self.expect(Token::LBrace)?;
        let mut fields = Vec::new();
        while !self.at(Token::RBrace) {
            let field_ty = self.parse_type()?;
            let field_name = self.expect_ident("field name")?;
            // Parse array dimensions on struct fields
            let field_ty = self.parse_array_dims(field_ty)?;
            self.expect(Token::Semi)?;
            fields.push((field_name, field_ty));
        }
        self.expect(Token::RBrace)?;
        self.expect(Token::Semi)?;
        Ok((name, fields, struct_span))
    }

    fn parse_extern(&mut self) -> Result<ExternItem, TinyErr> {
        let extern_span = *self.span();
        self.expect(Token::Extern)?;
        let mut attributes = Attributes::default();
        self.parse_attributes(&mut attributes)?;
        if attributes.naked || attributes.placement != Placement::default() {
            return Err(TinyErr {
                line: extern_span.line,
                col: extern_span.col,
                msg: "this attribute goes on a definition".into(),
            });
        }
        let thread_local = self.take_thread_local();
        let ty = self.parse_type()?;
        let name = self.expect_ident("identifier")?;

        if self.at(Token::LParen) && !thread_local {
            // Extern function declaration: extern <type> <name>(<params>);
            let (params, variadic) = self.parse_param_list()?;
            let conv = attributes.conv_with(params.len());
            let params = params.into_iter().map(|p| p.ty).collect();
            self.expect(Token::Semi)?;
            Ok(ExternItem::Func(ExternDecl {
                name,
                return_type: ty,
                params,
                variadic,
                conv,
                span: extern_span,
            }))
        } else {
            // Extern global variable declaration: extern <type> <name>;
            // Parse optional array dimensions.
            let ty = self.parse_array_dims(ty)?;
            self.expect(Token::Semi)?;
            Ok(ExternItem::Global(ExternGlobalVar {
                name,
                ty,
                thread_local,
                span: extern_span,
            }))
        }
    }

    /// Parse a parenthesized parameter list (C17 6.7.6.3): `(void)` for none,
    /// otherwise types each with an optional name, and an optional trailing
    /// `...`. An array parameter is adjusted to a pointer. Returns the
    /// parameters and whether the list ends in `...`.
    fn parse_param_list(&mut self) -> Result<(Vec<ParsedParam>, bool), TinyErr> {
        self.expect(Token::LParen)?;
        let mut params = Vec::new();
        let mut variadic = false;
        if self.at(Token::Void) && self.tokens[self.pos + 1].token == Token::RParen {
            self.advance();
            self.advance();
            return Ok((params, variadic));
        }
        while !self.at(Token::RParen) {
            let span = *self.span();
            if self.at(Token::Ellipsis) {
                self.advance();
                variadic = true;
                // `...` is the last thing in the list, and C89 wants a named
                // parameter before it for `va_start` to work from.
                if params.is_empty() {
                    return Err(TinyErr {
                        line: span.line,
                        col: span.col,
                        msg: "'...' needs at least one parameter before it".into(),
                    });
                }
                break;
            }
            let ty = self.parse_type()?;
            if ty == CType::Void {
                return Err(TinyErr {
                    line: span.line,
                    col: span.col,
                    msg: "a parameter cannot have type void".into(),
                });
            }
            let name = match self.peek() {
                Token::Ident(name) => {
                    let name = name.clone();
                    self.advance();
                    Some(name)
                }
                _ => None,
            };
            let ty = self.parse_array_dims(ty)?.decay();
            if ty.is_volatile() {
                return Err(TinyErr {
                    line: span.line,
                    col: span.col,
                    msg: format!("volatile parameter {name:?} is not supported"),
                });
            }
            params.push(ParsedParam { ty, name, span });
            if self.at(Token::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(Token::RParen)?;
        Ok((params, variadic))
    }

    /// Whether a `_Thread_local` is next (C11, section 6.7.1), or gcc's name for it, which
    /// is then taken.
    fn take_thread_local(&mut self) -> bool {
        let found = matches!(self.peek(), Token::Ident(s) if matches!(s.as_str(), "_Thread_local" | "__thread"));
        if found {
            self.advance();
        }
        found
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

    fn parse_attribute(&mut self, attributes: &mut Attributes) -> Result<(), TinyErr> {
        let span = *self.span();
        let error = |msg| TinyErr {
            line: span.line,
            col: span.col,
            msg,
        };
        let name = self.expect_ident("attribute")?;
        match name.as_str() {
            "noinline" => attributes.noinline = true,
            "naked" => attributes.naked = true,
            "ms_abi" => attributes.conv = Some(CallConv::Win64),
            "sysv_abi" => attributes.conv = Some(CallConv::SysV),
            "interrupt" => attributes.conv = Some(CallConv::Interrupt { error_code: false }),
            "section" => {
                self.expect(Token::LParen)?;
                attributes.placement.section = Some(self.parse_strings()?);
                self.expect(Token::RParen)?;
            }
            "aligned" => {
                self.expect(Token::LParen)?;
                let align = match self.advance().token {
                    Token::IntLit(ref c) => usize::try_from(c.bits).unwrap_or(0),
                    _ => 0,
                };
                if !align.is_power_of_two() {
                    return Err(error("an alignment has to be a power of two".into()));
                }
                attributes.placement.align = attributes.placement.align.max(align);
                self.expect(Token::RParen)?;
            }
            other => return Err(error(format!("unsupported attribute: {other}"))),
        }
        Ok(())
    }

    fn at_asm(&self) -> bool {
        matches!(self.peek(), Token::Ident(s) if matches!(s.as_str(), "asm" | "__asm__" | "__asm"))
    }

    /// The body of a naked function: `asm` statements without operands, and nothing that
    /// would need a frame.
    fn parse_asm_block(&mut self) -> Result<String, TinyErr> {
        self.expect(Token::LBrace)?;
        let mut text = String::new();
        while !self.at(Token::RBrace) {
            let span = *self.span();
            let stmt = if self.at_asm() {
                Some(self.parse_asm()?).filter(|stmt| !stmt.has_operands)
            } else {
                None
            };
            let stmt = stmt.ok_or_else(|| TinyErr {
                line: span.line,
                col: span.col,
                msg: "a naked function holds only asm statements without operands".into(),
            })?;
            text.push_str(&stmt.text);
            text.push('\n');
        }
        self.advance();
        Ok(text)
    }

    /// An `asm` statement as gcc has it (Using GCC, 6.47).
    fn parse_asm(&mut self) -> Result<AsmStmt, TinyErr> {
        self.advance();
        // None is ever dropped or moved, whether it says so or not.
        while self.at(Token::Volatile)
            || matches!(self.peek(), Token::Ident(s) if matches!(s.as_str(), "__volatile__" | "inline"))
        {
            self.advance();
        }
        self.expect(Token::LParen)?;
        let mut stmt = AsmStmt {
            text: self.parse_strings()?,
            has_operands: self.at(Token::Colon),
            outputs: Vec::new(),
            inputs: Vec::new(),
            clobbers: Vec::new(),
        };
        if self.next_asm_part() {
            stmt.outputs = self.parse_asm_operands(Constraint::output)?;
        }
        if self.next_asm_part() {
            stmt.inputs = self.parse_asm_operands(Constraint::input)?;
        }
        if self.next_asm_part() {
            while matches!(self.peek(), Token::StringLit(_)) {
                stmt.clobbers.push(self.parse_strings()?);
                if self.at(Token::Comma) {
                    self.advance();
                }
            }
        }
        self.expect(Token::RParen)?;
        self.expect(Token::Semi)?;
        Ok(stmt)
    }

    fn next_asm_part(&mut self) -> bool {
        let found = self.at(Token::Colon);
        if found {
            self.advance();
        }
        found
    }

    fn parse_asm_operands(
        &mut self,
        constraint: fn(&str) -> Result<Constraint, String>,
    ) -> Result<Vec<AsmOperand>, TinyErr> {
        let mut operands = Vec::new();
        while !self.at(Token::Colon) && !self.at(Token::RParen) {
            if !operands.is_empty() {
                self.expect(Token::Comma)?;
            }
            let name = if self.at(Token::LBracket) {
                self.advance();
                let name = self.expect_ident("the name of an operand")?;
                self.expect(Token::RBracket)?;
                Some(name)
            } else {
                None
            };
            let span = *self.span();
            let constraint = constraint(&self.parse_strings()?).map_err(|msg| TinyErr {
                line: span.line,
                col: span.col,
                msg,
            })?;
            self.expect(Token::LParen)?;
            let value = self.parse_expr()?;
            self.expect(Token::RParen)?;
            operands.push(AsmOperand {
                name,
                constraint,
                value,
            });
        }
        Ok(operands)
    }

    /// One or more string literals in a row, which are one (C17 5.1.1.2, phase 6).
    fn parse_strings(&mut self) -> Result<String, TinyErr> {
        let span = *self.span();
        let mut text = Vec::new();
        let mut found = false;
        while let Token::StringLit(bytes) = self.peek().clone() {
            self.advance();
            text.extend(bytes);
            found = true;
        }
        if !found {
            return Err(TinyErr {
                line: span.line,
                col: span.col,
                msg: "expected a string".into(),
            });
        }
        Ok(String::from_utf8_lossy(&text).into_owned())
    }

    fn parse_function_or_forward_decl(
        &mut self,
        attributes: Attributes,
    ) -> Result<FnOrForward, TinyErr> {
        // <type> name(<params>) { body }   -- function definition
        // <type> name(<params>) ;          -- forward declaration
        let fn_span = *self.span();
        let return_type = self.parse_type()?;

        let name = self.expect_ident("function name")?;

        let (params, variadic) = self.parse_param_list()?;
        let conv = attributes.conv_with(params.len());

        // Forward declaration: semicolon instead of body
        if self.at(Token::Semi) {
            if attributes.placement != Placement::default() {
                return Err(TinyErr {
                    line: fn_span.line,
                    col: fn_span.col,
                    msg: "a section or an alignment goes on the function's definition".into(),
                });
            }
            self.advance();
            let param_types = params.into_iter().map(|p| p.ty).collect();
            return Ok(FnOrForward::Forward(ExternDecl {
                name,
                return_type,
                params: param_types,
                variadic,
                conv,
                span: fn_span,
            }));
        }

        // Only the caller's half is implemented. Naming the callee-side gap
        // here beats compiling a body whose `...` arguments it cannot read.
        if variadic {
            return Err(TinyErr {
                line: fn_span.line,
                col: fn_span.col,
                msg: "variadic function definitions are not supported".into(),
            });
        }
        if attributes.naked {
            let declared = ExternDecl {
                name: name.clone(),
                return_type,
                params: params.into_iter().map(|p| p.ty).collect(),
                variadic,
                conv,
                span: fn_span,
            };
            let text = self.parse_asm_block()?;
            let naked = NakedFn {
                name,
                text,
                placement: attributes.placement,
                span: fn_span,
            };
            return Ok(FnOrForward::Naked(naked, declared));
        }
        let params = params
            .into_iter()
            .map(|p| match p.name {
                Some(name) => Ok((p.ty, name)),
                None => Err(TinyErr {
                    line: p.span.line,
                    col: p.span.col,
                    msg: "a parameter of a function definition needs a name".into(),
                }),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let body_span = *self.span();
        let body = self.parse_block()?;
        Ok(FnOrForward::Fn(FnDef {
            name,
            return_type,
            params,
            body,
            noinline: attributes.noinline,
            conv,
            placement: attributes.placement,
            span: fn_span,
            body_span,
        }))
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, TinyErr> {
        self.expect(Token::LBrace)?;
        let mut stmts = Vec::new();
        while !self.at(Token::RBrace) {
            if self.peek_is_type() {
                stmts.extend(self.parse_declaration()?);
            } else {
                stmts.push(self.parse_stmt()?);
            }
        }
        self.expect(Token::RBrace)?;
        Ok(stmts)
    }

    /// Parse `for(init; cond; update) { body }`.
    ///
    /// An init becomes `{ init; for (; cond; update) { body } }`: C scopes a
    /// declaration in the init to the loop (C11 6.8.5p5), so it must not shadow
    /// a variable of the same name for the rest of the enclosing block.
    fn parse_for(&mut self) -> Result<Stmt, TinyErr> {
        let for_span = *self.span();
        self.advance(); // consume `for`
        self.expect(Token::LParen)?;

        // init: variable declaration, expression statement, or empty
        let mut init = if self.at(Token::Semi) {
            self.advance();
            Vec::new()
        } else if self.peek_is_type() {
            self.parse_declaration()?
        } else {
            let e_span = *self.span();
            let e = self.parse_expr()?;
            self.expect(Token::Semi)?;
            vec![Stmt::ExprStmt(e, e_span)]
        };

        // cond: expression or empty (infinite loop)
        let cond = if self.at(Token::Semi) {
            let s = *self.span();
            self.advance();
            SpannedExpr::new(Expr::IntLit(IntConst::int(1)), s) // always true
        } else {
            let c = self.parse_expr()?;
            self.expect(Token::Semi)?;
            c
        };

        // update: assignment or expression or empty (no trailing semicolon)
        let update = if self.at(Token::RParen) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(Token::RParen)?;

        let body = self.parse_block()?;

        let for_stmt = Stmt::For {
            cond,
            update,
            body,
            span: for_span,
        };
        Ok(if init.is_empty() {
            for_stmt
        } else {
            init.push(for_stmt);
            Stmt::Block(init, for_span)
        })
    }

    /// The operator of an assignment token: `Some(None)` for `=`, `Some(Some(op))`
    /// for a compound assignment, `None` for anything else.
    fn assignment_op(tok: &Token) -> Option<Option<BinOp>> {
        Some(Some(match tok {
            Token::Assign => return Some(None),
            Token::PlusAssign => BinOp::Add,
            Token::MinusAssign => BinOp::Sub,
            Token::StarAssign => BinOp::Mul,
            Token::SlashAssign => BinOp::Div,
            Token::PercentAssign => BinOp::Mod,
            Token::AmpAssign => BinOp::BitAnd,
            Token::PipeAssign => BinOp::BitOr,
            Token::CaretAssign => BinOp::BitXor,
            Token::ShlAssign => BinOp::Shl,
            Token::ShrAssign => BinOp::Shr,
            _ => return None,
        }))
    }

    fn parse_stmt(&mut self) -> Result<Stmt, TinyErr> {
        let stmt_span = *self.span();
        // A bare compound statement. Its own scope, which is the whole reason
        // to write one.
        if self.at(Token::LBrace) {
            return Ok(Stmt::Block(self.parse_block()?, stmt_span));
        }
        if self.at(Token::For) {
            return self.parse_for();
        }
        if self.at_asm() {
            return Ok(Stmt::Asm(self.parse_asm()?, stmt_span));
        }
        match self.peek().clone() {
            Token::Break => {
                let break_span = *self.span();
                self.advance();
                self.expect(Token::Semi)?;
                Ok(Stmt::Break(break_span))
            }
            Token::Continue => {
                let continue_span = *self.span();
                self.advance();
                self.expect(Token::Semi)?;
                Ok(Stmt::Continue(continue_span))
            }
            Token::Return => {
                self.advance();
                if self.at(Token::Semi) {
                    self.advance();
                    Ok(Stmt::Return(None, stmt_span))
                } else {
                    let e = self.parse_expr()?;
                    self.expect(Token::Semi)?;
                    Ok(Stmt::Return(Some(e), stmt_span))
                }
            }
            Token::If => {
                self.advance();
                self.expect(Token::LParen)?;
                let cond = self.parse_expr()?;
                self.expect(Token::RParen)?;
                let then_body = self.parse_block()?;
                let else_body = if self.at(Token::Else) {
                    self.advance();
                    // `else if`: the else branch is the `if` statement itself.
                    // Every other body still needs its braces.
                    if self.at(Token::If) {
                        Some(vec![self.parse_stmt()?])
                    } else {
                        Some(self.parse_block()?)
                    }
                } else {
                    None
                };
                Ok(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    span: stmt_span,
                })
            }
            Token::While => {
                self.advance();
                self.expect(Token::LParen)?;
                let cond = self.parse_expr()?;
                self.expect(Token::RParen)?;
                let body = self.parse_block()?;
                Ok(Stmt::While {
                    cond,
                    body,
                    span: stmt_span,
                })
            }
            Token::Do => {
                self.advance();
                let body = self.parse_block()?;
                self.expect(Token::While)?;
                self.expect(Token::LParen)?;
                let cond = self.parse_expr()?;
                self.expect(Token::RParen)?;
                self.expect(Token::Semi)?;
                Ok(Stmt::DoWhile {
                    body,
                    cond,
                    span: stmt_span,
                })
            }
            _ => {
                let e = self.parse_expr()?;
                self.expect(Token::Semi)?;
                Ok(Stmt::ExprStmt(e, stmt_span))
            }
        }
    }

    /// A full expression, comma operator included (C17 6.5.17).
    pub fn parse_expr(&mut self) -> Result<SpannedExpr, TinyErr> {
        self.parse_expr_bp(BP_COMMA)
    }

    /// An assignment-expression (C17 6.5.16): everything but the comma
    /// operator. What a function argument is (6.5.2.2p1), so the comma there
    /// stays a separator.
    fn parse_assignment_expr(&mut self) -> Result<SpannedExpr, TinyErr> {
        self.parse_expr_bp(BP_ASSIGN)
    }

    /// Returns a binary operator and its left binding power, C17 6.5.5 through
    /// 6.5.14, tightest last. Its right operand binds one tighter, since all of
    /// them associate to the left. Every power is above `BP_TERNARY`, so an
    /// operand parsed at the assignment level still takes all of them.
    fn infix_op(tok: &Token) -> Option<(BinOp, u8)> {
        Some(match tok {
            Token::Or => (BinOp::Or, 3),
            Token::And => (BinOp::And, 5),
            Token::Pipe => (BinOp::BitOr, 7),
            Token::Caret => (BinOp::BitXor, 9),
            Token::Amp => (BinOp::BitAnd, 11),
            Token::Eq => (BinOp::Eq, 13),
            Token::Ne => (BinOp::Ne, 13),
            Token::Lt => (BinOp::Lt, 15),
            Token::Gt => (BinOp::Gt, 15),
            Token::Le => (BinOp::Le, 15),
            Token::Ge => (BinOp::Ge, 15),
            Token::Shl => (BinOp::Shl, 17),
            Token::Shr => (BinOp::Shr, 17),
            Token::Plus => (BinOp::Add, 19),
            Token::Minus => (BinOp::Sub, 19),
            Token::Star => (BinOp::Mul, 21),
            Token::Slash => (BinOp::Div, 21),
            Token::Percent => (BinOp::Mod, 21),
            _ => return None,
        })
    }

    fn parse_expr_bp(&mut self, min_bp: u8) -> Result<SpannedExpr, TinyErr> {
        let mut lhs = self.parse_prefix()?;
        loop {
            let span = *self.span();
            let left = Box::new(lhs);
            let expr = match self.peek() {
                Token::LBracket
                | Token::Dot
                | Token::Arrow
                | Token::Increment
                | Token::Decrement
                    if BP_POSTFIX > min_bp =>
                {
                    self.parse_postfix(left, span)?
                }
                // Taken at the assignment level too, since an
                // assignment-expression includes a conditional-expression.
                Token::Question if BP_TERNARY > min_bp => {
                    self.advance();
                    let then_expr = self.parse_expr()?;
                    self.expect(Token::Colon)?;
                    // Right-associative, and a conditional-expression rather than
                    // an expression (6.5.15): `f(a ? b : c, d)` passes two.
                    let else_expr = self.parse_assignment_expr()?;
                    Expr::Ternary {
                        cond: left,
                        then_expr: Box::new(then_expr),
                        else_expr: Box::new(else_expr),
                    }
                }
                Token::Comma if min_bp == BP_COMMA => {
                    self.advance();
                    Expr::Comma(left, Box::new(self.parse_assignment_expr()?))
                }
                tok => {
                    // Right-associative: `a = b = c` stores c in b, then b's new
                    // value in a. The target is checked to be an lvalue when it
                    // is compiled.
                    if let Some(op) = Self::assignment_op(tok)
                        && min_bp <= BP_ASSIGN
                    {
                        self.advance();
                        Expr::Assign {
                            target: left,
                            op,
                            value: Box::new(self.parse_assignment_expr()?),
                        }
                    } else if let Some((op, power)) = Self::infix_op(tok)
                        && power > min_bp
                    {
                        self.advance();
                        Expr::BinOp {
                            op,
                            lhs: left,
                            rhs: Box::new(self.parse_expr_bp(power + 1)?),
                        }
                    } else {
                        return Ok(*left);
                    }
                }
            };
            lhs = SpannedExpr::new(expr, span);
        }
    }

    /// Parses the postfix operator the parser stands at, applied to `base`.
    fn parse_postfix(&mut self, base: Box<SpannedExpr>, span: Span) -> Result<Expr, TinyErr> {
        Ok(match self.advance().token.clone() {
            Token::LBracket => {
                let index = Box::new(self.parse_expr()?);
                self.expect(Token::RBracket)?;
                Expr::Index { base, index }
            }
            Token::Dot => Expr::FieldAccess {
                expr: base,
                field: self.expect_ident("field name after '.'")?,
            },
            // `p->field` is `(*p).field`.
            Token::Arrow => {
                let field = self.expect_ident("field name after '->'")?;
                let op = UnaryOp::Deref;
                let deref = SpannedExpr::new(Expr::UnaryOp { op, expr: base }, span);
                Expr::FieldAccess {
                    expr: Box::new(deref),
                    field,
                }
            }
            Token::Increment => Expr::PostIncrement(base),
            Token::Decrement => Expr::PostDecrement(base),
            other => unreachable!("{other:?} is not a postfix operator"),
        })
    }

    fn parse_prefix(&mut self) -> Result<SpannedExpr, TinyErr> {
        let span = *self.span();
        match self.peek().clone() {
            Token::Increment => {
                self.advance();
                let expr = self.parse_expr_bp(BP_UNARY)?;
                Ok(SpannedExpr::new(Expr::PreIncrement(Box::new(expr)), span))
            }
            Token::Decrement => {
                self.advance();
                let expr = self.parse_expr_bp(BP_UNARY)?;
                Ok(SpannedExpr::new(Expr::PreDecrement(Box::new(expr)), span))
            }
            Token::Minus => {
                self.advance();
                let expr = self.parse_expr_bp(BP_UNARY)?;
                Ok(SpannedExpr::new(
                    Expr::UnaryOp {
                        op: UnaryOp::Neg,
                        expr: Box::new(expr),
                    },
                    span,
                ))
            }
            Token::Bang => {
                self.advance();
                let expr = self.parse_expr_bp(BP_UNARY)?;
                Ok(SpannedExpr::new(
                    Expr::UnaryOp {
                        op: UnaryOp::Not,
                        expr: Box::new(expr),
                    },
                    span,
                ))
            }
            Token::Tilde => {
                self.advance();
                let expr = self.parse_expr_bp(BP_UNARY)?;
                Ok(SpannedExpr::new(
                    Expr::UnaryOp {
                        op: UnaryOp::BitNot,
                        expr: Box::new(expr),
                    },
                    span,
                ))
            }
            Token::Star => {
                self.advance();
                let expr = self.parse_expr_bp(BP_UNARY)?;
                Ok(SpannedExpr::new(
                    Expr::UnaryOp {
                        op: UnaryOp::Deref,
                        expr: Box::new(expr),
                    },
                    span,
                ))
            }
            Token::Amp => {
                self.advance();
                let expr = self.parse_expr_bp(BP_UNARY)?;
                Ok(SpannedExpr::new(
                    Expr::UnaryOp {
                        op: UnaryOp::AddrOf,
                        expr: Box::new(expr),
                    },
                    span,
                ))
            }
            Token::Sizeof => {
                self.advance();
                self.expect(Token::LParen)?;
                let ty = self.parse_type()?;
                self.expect(Token::RParen)?;
                Ok(SpannedExpr::new(Expr::Sizeof(ty), span))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<SpannedExpr, TinyErr> {
        let span = *self.span();
        match self.peek().clone() {
            Token::IntLit(constant) => {
                self.advance();
                Ok(SpannedExpr::new(Expr::IntLit(constant), span))
            }
            Token::FloatLit(bits, has_f_suffix) => {
                self.advance();
                Ok(SpannedExpr::new(Expr::FloatLit(bits, has_f_suffix), span))
            }
            Token::StringLit(bytes) => {
                self.advance();
                Ok(SpannedExpr::new(Expr::StringLit(bytes), span))
            }
            Token::Ident(name) => {
                self.advance();
                // Check for function call
                if self.at(Token::LParen) {
                    self.advance();
                    let mut args = Vec::new();
                    while !self.at(Token::RParen) {
                        args.push(self.parse_assignment_expr()?);
                        if self.at(Token::Comma) {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    self.expect(Token::RParen)?;
                    Ok(SpannedExpr::new(Expr::Call { name, args }, span))
                } else if let Some(order) = memory_order(&name) {
                    Ok(SpannedExpr::new(Expr::IntLit(IntConst::int(order)), span))
                } else {
                    Ok(SpannedExpr::new(Expr::Var(name), span))
                }
            }
            Token::LParen => {
                // Disambiguate: `(type)expr` (cast) vs `(expr)` (grouping).
                let next_is_type = self
                    .tokens
                    .get(self.pos + 1)
                    .is_some_and(|t| Self::starts_type(&t.token));
                if next_is_type {
                    self.advance(); // consume '('
                    let ty = self.parse_type()?;
                    self.expect(Token::RParen)?;
                    let expr = self.parse_expr_bp(BP_UNARY)?;
                    Ok(SpannedExpr::new(
                        Expr::Cast {
                            ty,
                            expr: Box::new(expr),
                        },
                        span,
                    ))
                } else {
                    self.advance(); // consume '('
                    let e = self.parse_expr()?;
                    self.expect(Token::RParen)?;
                    Ok(e)
                }
            }
            other => {
                let span = *self.span();
                Err(TinyErr {
                    line: span.line,
                    col: span.col,
                    msg: format!("unexpected token {other:?}"),
                })
            }
        }
    }
}
