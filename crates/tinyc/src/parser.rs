use crate::ast::{
    BinOp, CType, Expr, ExternDecl, ExternGlobalVar, FnDef, GlobalVar, Program, SpannedExpr, Stmt,
    StructDef, UnaryOp,
};
use crate::error::TinyErr;
use crate::lexer::{Span, SpannedToken, Token};

enum FnOrForward {
    Fn(FnDef),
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

pub struct Parser {
    tokens: Vec<SpannedToken>,
    pos: usize,
}

impl Parser {
    pub fn parse(tokens: Vec<SpannedToken>) -> Result<Program, TinyErr> {
        let mut p = Parser { tokens, pos: 0 };
        let mut functions = Vec::new();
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
                let noinline = p.try_parse_attribute_noinline()?;

                // Save position to disambiguate function vs global variable.
                let save_pos = p.pos;
                let ty = p.parse_type()?;

                let name_span = *p.span();
                let name = p.expect_ident("identifier")?;

                if p.at(Token::LParen) {
                    // Function definition or forward declaration: restore and re-parse.
                    p.pos = save_pos;
                    match p.parse_function_or_forward_decl(noinline)? {
                        FnOrForward::Fn(f) => functions.push(f),
                        FnOrForward::Forward(d) => extern_decls.push(d),
                    }
                } else {
                    // Global variable declaration.
                    if noinline {
                        return Err(TinyErr {
                            line: name_span.line,
                            col: name_span.col,
                            msg: "__attribute__((noinline)) cannot be applied to a global variable"
                                .into(),
                        });
                    }
                    // Parse optional array dimensions.
                    let ty = p.parse_array_dims(ty)?;

                    // Parse optional initializer.
                    let init = if p.at(Token::Assign) {
                        p.advance();
                        let init_tok = p.advance().clone();
                        match &init_tok.token {
                            Token::IntLit(n, _) => Some(*n),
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
                        span: name_span,
                    });
                }
            }
        }
        Ok(Program {
            functions,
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
    fn peek_is_type(&self) -> bool {
        matches!(
            self.peek(),
            Token::Void
                | Token::Char
                | Token::Short
                | Token::Int
                | Token::Long
                | Token::Unsigned
                | Token::Float
                | Token::Double
                | Token::Struct
        )
    }

    /// Parse zero or more `[N]` array dimension suffixes, wrapping `ty` in CType::Array.
    fn parse_array_dims(&mut self, mut ty: CType) -> Result<CType, TinyErr> {
        while self.at(Token::LBracket) {
            self.advance();
            let dim_tok = self.advance().clone();
            let dim = match &dim_tok.token {
                Token::IntLit(n, _) if *n > 0 => *n as usize,
                Token::IntLit(n, _) => {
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
            ty = CType::Array(Box::new(ty), dim);
        }
        Ok(ty)
    }

    /// Parse a type specifier, advancing past all consumed tokens.
    fn parse_type(&mut self) -> Result<CType, TinyErr> {
        let base = match self.peek().clone() {
            Token::Void => {
                self.advance();
                CType::Void
            }
            Token::Char => {
                self.advance();
                CType::Char
            }
            Token::Short => {
                self.advance();
                CType::Short
            }
            Token::Int => {
                self.advance();
                CType::Int
            }
            Token::Long => {
                self.advance();
                CType::Long
            }
            Token::Float => {
                self.advance();
                CType::Float
            }
            Token::Double => {
                self.advance();
                CType::Double
            }
            Token::Struct => {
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
            }
            Token::Unsigned => {
                self.advance();
                match self.peek() {
                    Token::Char => {
                        self.advance();
                        CType::UChar
                    }
                    Token::Short => {
                        self.advance();
                        CType::UShort
                    }
                    Token::Int => {
                        self.advance();
                        CType::UInt
                    }
                    Token::Long => {
                        self.advance();
                        CType::ULong
                    }
                    // Bare `unsigned` == `unsigned int` per C standard.
                    _ => CType::UInt,
                }
            }
            other => {
                let span = *self.span();
                return Err(TinyErr {
                    line: span.line,
                    col: span.col,
                    msg: format!("expected type, got {other:?}"),
                });
            }
        };

        // Consume trailing `*` tokens to build pointer types.
        let mut ty = base;
        while self.at(Token::Star) {
            self.advance();
            ty = CType::Ptr(Box::new(ty));
        }
        // Parse array dimensions in type context (e.g. sizeof(int[10]))
        let ty = self.parse_array_dims(ty)?;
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
        let ty = self.parse_type()?;
        let name = self.expect_ident("identifier")?;

        if self.at(Token::LParen) {
            // Extern function declaration: extern <type> <name>(<params>);
            self.expect(Token::LParen)?;
            let mut params = Vec::new();
            let mut variadic = false;
            while !self.at(Token::RParen) {
                if self.at(Token::Ellipsis) {
                    self.advance();
                    variadic = true;
                    // `...` is the last thing in the list, and C89 wants a
                    // named parameter before it for `va_start` to work from.
                    if params.is_empty() {
                        let sp = *self.span();
                        return Err(TinyErr {
                            line: sp.line,
                            col: sp.col,
                            msg: "'...' needs at least one parameter before it".into(),
                        });
                    }
                    break;
                }
                let mut param_type = self.parse_type()?;
                // Optional parameter name -- discard if present
                if let Token::Ident(_) = self.peek() {
                    self.advance();
                    // Parse array dimensions and decay to pointer
                    param_type = self.parse_array_dims(param_type)?.decay();
                }
                params.push(param_type);
                if self.at(Token::Comma) {
                    self.advance();
                } else {
                    break;
                }
            }
            self.expect(Token::RParen)?;
            self.expect(Token::Semi)?;
            Ok(ExternItem::Func(ExternDecl {
                name,
                return_type: ty,
                params,
                variadic,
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
                span: extern_span,
            }))
        }
    }

    /// Try to parse `__attribute__((noinline))`. Returns true if found.
    fn try_parse_attribute_noinline(&mut self) -> Result<bool, TinyErr> {
        if !matches!(self.peek(), Token::Ident(s) if s == "__attribute__") {
            return Ok(false);
        }
        self.advance(); // __attribute__
        self.expect(Token::LParen)?;
        self.expect(Token::LParen)?;
        let attr_tok = self.advance().clone();
        match &attr_tok.token {
            Token::Ident(s) if s == "noinline" => {}
            other => {
                return Err(TinyErr {
                    line: attr_tok.span.line,
                    col: attr_tok.span.col,
                    msg: format!("unsupported attribute: {other:?}"),
                });
            }
        }
        self.expect(Token::RParen)?;
        self.expect(Token::RParen)?;
        Ok(true)
    }

    fn parse_function_or_forward_decl(&mut self, noinline: bool) -> Result<FnOrForward, TinyErr> {
        // <type> name(<params>) { body }   -- function definition
        // <type> name(<params>) ;          -- forward declaration
        let fn_span = *self.span();
        let return_type = self.parse_type()?;

        let name = self.expect_ident("function name")?;

        self.expect(Token::LParen)?;
        let mut params = Vec::new();
        let mut variadic = false;
        while !self.at(Token::RParen) {
            if self.at(Token::Ellipsis) {
                self.advance();
                variadic = true;
                if params.is_empty() {
                    let sp = *self.span();
                    return Err(TinyErr {
                        line: sp.line,
                        col: sp.col,
                        msg: "'...' needs at least one parameter before it".into(),
                    });
                }
                break;
            }
            let mut param_type = self.parse_type()?;
            let param_name = self.expect_ident("parameter name")?;
            // Parse array dimensions and decay to pointer
            param_type = self.parse_array_dims(param_type)?.decay();
            params.push((param_type, param_name));
            if self.at(Token::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(Token::RParen)?;

        // Forward declaration: semicolon instead of body
        if self.at(Token::Semi) {
            self.advance();
            let param_types = params.into_iter().map(|(ty, _)| ty).collect();
            return Ok(FnOrForward::Forward(ExternDecl {
                name,
                return_type,
                params: param_types,
                variadic,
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
        let body = self.parse_block()?;
        Ok(FnOrForward::Fn(FnDef {
            name,
            return_type,
            params,
            body,
            noinline,
            span: fn_span,
        }))
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, TinyErr> {
        self.expect(Token::LBrace)?;
        let mut stmts = Vec::new();
        while !self.at(Token::RBrace) {
            stmts.push(self.parse_stmt()?);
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
        let init = if self.at(Token::Semi) {
            self.advance();
            None
        } else if self.peek_is_type() {
            let stmt = self.parse_stmt()?; // parses VarDecl including trailing `;`
            Some(stmt)
        } else {
            let stmt = self.parse_expr_or_assign()?;
            self.expect(Token::Semi)?;
            Some(stmt)
        };

        // cond: expression or empty (infinite loop)
        let cond = if self.at(Token::Semi) {
            let s = *self.span();
            self.advance();
            SpannedExpr::new(Expr::IntLit(1, false), s) // always true
        } else {
            let c = self.parse_expr()?;
            self.expect(Token::Semi)?;
            c
        };

        // update: assignment or expression or empty (no trailing semicolon)
        let update = if self.at(Token::RParen) {
            None
        } else {
            Some(self.parse_expr_or_assign()?)
        };
        self.expect(Token::RParen)?;

        let body = self.parse_block()?;

        let for_stmt = Stmt::For {
            cond,
            update: update.map(Box::new),
            body,
            span: for_span,
        };
        Ok(match init {
            Some(init) => Stmt::Block(vec![init, for_stmt], for_span),
            None => for_stmt,
        })
    }

    fn try_compound_assign_op(&mut self) -> Option<BinOp> {
        let op = match self.peek() {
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
        };
        self.advance();
        Some(op)
    }

    /// Parse an expression, then optionally an `= value` or `op= value` turning it into an assignment statement.
    fn parse_expr_or_assign(&mut self) -> Result<Stmt, TinyErr> {
        let lhs_span = *self.span();
        let sexpr = self.parse_expr()?;

        // Check for compound assignment (+=, -=, etc.)
        if let Some(bin_op) = self.try_compound_assign_op() {
            let rhs = self.parse_expr()?;
            // Desugar: lhs op= rhs -> lhs = lhs op rhs
            let lhs_copy = SpannedExpr::new(sexpr.expr.clone(), sexpr.span);
            let combined = SpannedExpr::new(
                Expr::BinOp {
                    op: bin_op,
                    lhs: Box::new(lhs_copy),
                    rhs: Box::new(rhs),
                },
                lhs_span,
            );
            return match sexpr.expr {
                Expr::Var(name) => Ok(Stmt::Assign {
                    name,
                    expr: combined,
                    span: lhs_span,
                }),
                Expr::Index { base, index } => Ok(Stmt::IndexAssign {
                    base: *base,
                    index: *index,
                    value: combined,
                    span: lhs_span,
                }),
                Expr::FieldAccess { expr: e, field } => Ok(Stmt::FieldAssign {
                    expr: *e,
                    field,
                    value: combined,
                    span: lhs_span,
                }),
                Expr::UnaryOp {
                    op: UnaryOp::Deref, ..
                } => Ok(Stmt::DerefAssign {
                    addr_expr: sexpr,
                    value: combined,
                    span: lhs_span,
                }),
                _ => Err(TinyErr {
                    line: lhs_span.line,
                    col: lhs_span.col,
                    msg: "invalid compound assignment target".into(),
                }),
            };
        }

        if self.at(Token::Assign) {
            self.advance();
            let value = self.parse_expr()?;
            match sexpr.expr {
                Expr::Var(name) => Ok(Stmt::Assign {
                    name,
                    expr: value,
                    span: lhs_span,
                }),
                Expr::Index { base, index } => Ok(Stmt::IndexAssign {
                    base: *base,
                    index: *index,
                    value,
                    span: lhs_span,
                }),
                Expr::FieldAccess { expr: e, field } => Ok(Stmt::FieldAssign {
                    expr: *e,
                    field,
                    value,
                    span: lhs_span,
                }),
                Expr::UnaryOp {
                    op: UnaryOp::Deref, ..
                } => Ok(Stmt::DerefAssign {
                    addr_expr: sexpr,
                    value,
                    span: lhs_span,
                }),
                _ => {
                    let span = *self.span();
                    Err(TinyErr {
                        line: span.line,
                        col: span.col,
                        msg: "invalid assignment target".into(),
                    })
                }
            }
        } else {
            Ok(Stmt::ExprStmt(sexpr, lhs_span))
        }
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
        // Check for type-started variable declaration first.
        if self.peek_is_type() {
            let ty = self.parse_type()?;
            let name = self.expect_ident("variable name")?;
            // Parse array dimensions: e.g. `int arr[3][4]`
            let ty = self.parse_array_dims(ty)?;
            if ty.is_array() && self.at(Token::Assign) {
                let span = *self.span();
                return Err(TinyErr {
                    line: span.line,
                    col: span.col,
                    msg: "array initializers are not supported".into(),
                });
            }
            if self.at(Token::Semi) {
                self.advance();
                return Ok(Stmt::VarDecl {
                    ty,
                    name,
                    init: None,
                    span: stmt_span,
                });
            }
            self.expect(Token::Assign)?;
            let init = self.parse_expr()?;
            self.expect(Token::Semi)?;
            return Ok(Stmt::VarDecl {
                ty,
                name,
                init: Some(init),
                span: stmt_span,
            });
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
                    Some(self.parse_block()?)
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
            Token::Star | Token::Ident(_) | Token::Increment | Token::Decrement => {
                // Parse LHS expression, then decide: assign, compound assign, or expr stmt.
                let stmt = self.parse_expr_or_assign()?;
                self.expect(Token::Semi)?;
                Ok(stmt)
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

    /// Binding powers of the binary operators, C17 6.5.5 through 6.5.14,
    /// tightest last. Every left power is above `BP_TERNARY`, so an operand
    /// parsed at the assignment level still takes all of them.
    fn infix_bp(tok: &Token) -> Option<(u8, u8)> {
        match tok {
            Token::Or => Some((3, 4)),
            Token::And => Some((5, 6)),
            Token::Pipe => Some((7, 8)),
            Token::Caret => Some((9, 10)),
            Token::Amp => Some((11, 12)),
            Token::Eq | Token::Ne => Some((13, 14)),
            Token::Lt | Token::Gt | Token::Le | Token::Ge => Some((15, 16)),
            Token::Shl | Token::Shr => Some((17, 18)),
            Token::Plus | Token::Minus => Some((19, 20)),
            Token::Star | Token::Slash | Token::Percent => Some((21, 22)),
            _ => None,
        }
    }

    fn parse_expr_bp(&mut self, min_bp: u8) -> Result<SpannedExpr, TinyErr> {
        let mut lhs = self.parse_prefix()?;

        loop {
            let op_span = *self.span();

            // Postfix operators bind tighter than any prefix or binary one.
            if self.at(Token::LBracket) {
                if BP_POSTFIX <= min_bp {
                    break;
                }
                self.advance();
                let index = self.parse_expr()?;
                self.expect(Token::RBracket)?;
                lhs = SpannedExpr::new(
                    Expr::Index {
                        base: Box::new(lhs),
                        index: Box::new(index),
                    },
                    op_span,
                );
                continue;
            }

            // Postfix `.field`
            if self.at(Token::Dot) {
                if BP_POSTFIX <= min_bp {
                    break;
                }
                self.advance();
                let field = self.expect_ident("field name after '.'")?;
                lhs = SpannedExpr::new(
                    Expr::FieldAccess {
                        expr: Box::new(lhs),
                        field,
                    },
                    op_span,
                );
                continue;
            }

            // Postfix `->field` desugars to `(*lhs).field`
            if self.at(Token::Arrow) {
                if BP_POSTFIX <= min_bp {
                    break;
                }
                self.advance();
                let field = self.expect_ident("field name after '->'")?;
                let deref = SpannedExpr::new(
                    Expr::UnaryOp {
                        op: UnaryOp::Deref,
                        expr: Box::new(lhs),
                    },
                    op_span,
                );
                lhs = SpannedExpr::new(
                    Expr::FieldAccess {
                        expr: Box::new(deref),
                        field,
                    },
                    op_span,
                );
                continue;
            }

            // Postfix `++` and `--`
            if self.at(Token::Increment) {
                if BP_POSTFIX <= min_bp {
                    break;
                }
                self.advance();
                lhs = SpannedExpr::new(Expr::PostIncrement(Box::new(lhs)), op_span);
                continue;
            }
            if self.at(Token::Decrement) {
                if BP_POSTFIX <= min_bp {
                    break;
                }
                self.advance();
                lhs = SpannedExpr::new(Expr::PostDecrement(Box::new(lhs)), op_span);
                continue;
            }

            // Ternary operator: cond ? then : else, below `||`. Taken at the
            // assignment level too, since an assignment-expression includes a
            // conditional-expression.
            if self.at(Token::Question) {
                if BP_TERNARY <= min_bp {
                    break;
                }
                self.advance();
                let then_expr = self.parse_expr()?;
                self.expect(Token::Colon)?;
                // Right-associative, and a conditional-expression rather than
                // an expression (6.5.15): `f(a ? b : c, d)` passes two.
                let else_expr = self.parse_assignment_expr()?;
                lhs = SpannedExpr::new(
                    Expr::Ternary {
                        cond: Box::new(lhs),
                        then_expr: Box::new(then_expr),
                        else_expr: Box::new(else_expr),
                    },
                    op_span,
                );
                continue;
            }

            // Comma operator: left-to-right sequencing, returns rightmost value (lowest precedence)
            if self.at(Token::Comma) {
                if min_bp > BP_COMMA {
                    break;
                }
                self.advance();
                let rhs = self.parse_assignment_expr()?;
                lhs = SpannedExpr::new(Expr::Comma(Box::new(lhs), Box::new(rhs)), op_span);
                continue;
            }

            // Infix binary operators.
            if let Some((l_bp, r_bp)) = Self::infix_bp(self.peek()) {
                if l_bp <= min_bp {
                    break;
                }
                let op_tok = self.advance().token.clone();
                let rhs = self.parse_expr_bp(r_bp)?;
                let op = match op_tok {
                    Token::Plus => BinOp::Add,
                    Token::Minus => BinOp::Sub,
                    Token::Star => BinOp::Mul,
                    Token::Slash => BinOp::Div,
                    Token::Percent => BinOp::Mod,
                    Token::Eq => BinOp::Eq,
                    Token::Ne => BinOp::Ne,
                    Token::Lt => BinOp::Lt,
                    Token::Gt => BinOp::Gt,
                    Token::Le => BinOp::Le,
                    Token::Ge => BinOp::Ge,
                    Token::And => BinOp::And,
                    Token::Or => BinOp::Or,
                    Token::Amp => BinOp::BitAnd,
                    Token::Pipe => BinOp::BitOr,
                    Token::Caret => BinOp::BitXor,
                    Token::Shl => BinOp::Shl,
                    Token::Shr => BinOp::Shr,
                    _ => unreachable!(),
                };
                lhs = SpannedExpr::new(
                    Expr::BinOp {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    op_span,
                );
                continue;
            }

            break;
        }

        Ok(lhs)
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
            Token::IntLit(v, uns) => {
                self.advance();
                Ok(SpannedExpr::new(Expr::IntLit(v, uns), span))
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
                        // Parse at precedence 1 to skip comma operator (comma in arg list is a separator)
                        args.push(self.parse_assignment_expr()?);
                        if self.at(Token::Comma) {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    self.expect(Token::RParen)?;
                    Ok(SpannedExpr::new(Expr::Call { name, args }, span))
                } else {
                    Ok(SpannedExpr::new(Expr::Var(name), span))
                }
            }
            Token::LParen => {
                // Disambiguate: `(type)expr` (cast) vs `(expr)` (grouping).
                let next_is_type = self.pos + 1 < self.tokens.len()
                    && matches!(
                        self.tokens[self.pos + 1].token,
                        Token::Void
                            | Token::Char
                            | Token::Short
                            | Token::Int
                            | Token::Long
                            | Token::Unsigned
                            | Token::Float
                            | Token::Double
                            | Token::Struct
                    );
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
