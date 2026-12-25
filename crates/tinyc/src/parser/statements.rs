//! Statements (C17, section 6.8).

use super::*;
use crate::ast::{Expr, SpannedExpr, Stmt};

impl Parser {
    pub(super) fn parse_block(&mut self) -> Result<Vec<Stmt>, TinyErr> {
        self.expect(Token::LBrace)?;
        self.in_scope(Self::parse_block_items)
    }

    /// `({ ... })` behind its first parenthesis.
    pub(super) fn parse_block_expr(&mut self) -> Result<Expr, TinyErr> {
        self.expect(Token::LBrace)?;
        let expr = self.in_scope(|parser| {
            let body = parser.parse_block_items()?;
            // The names of the block mean what they do in it until here.
            let ty = match body.last() {
                Some(Stmt::ExprStmt(value, _)) => parser.typing(|typing| typing.value(value)),
                _ => Some(CType::Void),
            };
            Ok(Expr::Block { body, ty })
        })?;
        self.expect(Token::RParen)?;
        Ok(expr)
    }

    /// What is in a block, through its closing brace.
    fn parse_block_items(&mut self) -> Result<Vec<Stmt>, TinyErr> {
        let mut stmts = Vec::new();
        while !self.eat(Token::RBrace) {
            // `name:` is a label, whatever the name means elsewhere (6.2.3).
            let is_label = *self.peek_second() == Token::Colon;
            if self.take_attributes_alone()? || self.take_static_assert()? {
                continue;
            }
            if self.starts_type(self.peek()) && !is_label && !self.at_musttail() {
                stmts.extend(self.parse_declaration()?);
            } else {
                self.parse_stmt(&mut stmts)?;
            }
        }
        Ok(stmts)
    }

    /// What a loop or an `if` governs: a block, or one statement in a scope of its own.
    fn parse_body(&mut self) -> Result<Vec<Stmt>, TinyErr> {
        if self.at(Token::LBrace) {
            return self.parse_block();
        }
        self.in_scope(|parser| {
            let mut stmts = Vec::new();
            parser.parse_stmt(&mut stmts)?;
            Ok(stmts)
        })
    }

    fn parse_condition(&mut self) -> Result<SpannedExpr, TinyErr> {
        self.expect(Token::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(Token::RParen)?;
        Ok(cond)
    }

    /// Parse `for(init; cond; update) body`.
    ///
    /// An init becomes `{ init; for (; cond; update) { body } }`: C scopes a
    /// declaration in the init to the loop (6.8.5p5), so it must not shadow
    /// a variable of the same name for the rest of the enclosing block.
    fn parse_for(&mut self, span: Span) -> Result<Stmt, TinyErr> {
        self.expect(Token::LParen)?;
        let mut init = if self.eat(Token::Semi) {
            Vec::new()
        } else if self.starts_type(self.peek()) {
            self.parse_declaration()?
        } else {
            let at = *self.span();
            let value = self.parse_expr()?;
            self.expect(Token::Semi)?;
            vec![Stmt::ExprStmt(value, at)]
        };
        let cond = if self.at(Token::Semi) {
            // Without one, it loops for ever (6.8.5.3p2).
            SpannedExpr::new(Expr::IntLit(IntConst::int(1)), *self.span())
        } else {
            self.parse_expr()?
        };
        self.expect(Token::Semi)?;
        let update = if self.at(Token::RParen) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(Token::RParen)?;
        let body = self.parse_body()?;
        let loop_stmt = Stmt::For {
            cond,
            update,
            body,
            span,
        };
        Ok(if init.is_empty() {
            loop_stmt
        } else {
            init.push(loop_stmt);
            Stmt::Block(init, span)
        })
    }

    /// Whether the `__attribute__` here is `((musttail))`, the one a statement can have.
    fn at_musttail(&self) -> bool {
        let is_word = |ahead: usize, words: [&str; 2]| {
            let token = self.tokens.get(self.pos + ahead).map(|t| &t.token);
            matches!(token, Some(Token::Ident(name)) if words.contains(&name.as_str()))
        };
        is_word(0, ["__attribute__"; 2]) && is_word(3, ["musttail", "__musttail__"])
    }

    /// Reads the attributes of a statement that has nothing else, `__attribute__((fallthrough));`,
    /// if this is one.
    fn take_attributes_alone(&mut self) -> Result<bool, TinyErr> {
        let is_attribute = |token: &Token| matches!(token, Token::Ident(n) if n == "__attribute__");
        if !is_attribute(self.peek()) || self.at_musttail() {
            return Ok(false);
        }
        let start = self.pos;
        self.parse_attributes(&mut Attributes::default())?;
        if self.eat(Token::Semi) {
            return Ok(true);
        }
        self.pos = start;
        Ok(false)
    }

    /// Reads `__attribute__((musttail)) return`.
    fn expect_musttail(&mut self) -> Result<(), TinyErr> {
        self.advance();
        self.expect(Token::LParen)?;
        self.expect(Token::LParen)?;
        self.advance();
        self.expect(Token::RParen)?;
        self.expect(Token::RParen)?;
        self.expect(Token::Return)?;
        Ok(())
    }

    /// Reads one statement and the labels before it onto `stmts`.
    fn parse_stmt(&mut self, stmts: &mut Vec<Stmt>) -> Result<(), TinyErr> {
        let span = *self.span();
        let stmt = match self.peek().clone() {
            Token::LBrace => Stmt::Block(self.parse_block()?, span),
            Token::Semi => {
                self.advance();
                return Ok(());
            }
            Token::Case => {
                self.advance();
                let first = self.parse_constant()?;
                // gcc's `case 1 ... 5:`, with a space before the dots.
                let last = if self.eat(Token::Ellipsis) {
                    self.parse_constant()?
                } else {
                    first
                };
                if !(0..1 << 16).contains(&last.saturating_sub(first)) {
                    return Err(TinyErr::at(span, "this range is empty or too long"));
                }
                self.expect(Token::Colon)?;
                stmts.extend((first..=last).map(|value| Stmt::Case(value, span)));
                return self.parse_labelled(stmts);
            }
            Token::Default => {
                self.advance();
                self.expect(Token::Colon)?;
                stmts.push(Stmt::Default(span));
                return self.parse_labelled(stmts);
            }
            Token::Ident(_) if self.at_musttail() => {
                self.expect_musttail()?;
                let call = self.parse_expr()?;
                self.expect(Token::Semi)?;
                Stmt::TailCall(call, span)
            }
            Token::Ident(name) if *self.peek_second() == Token::Colon => {
                self.advance();
                self.advance();
                self.jumps.has_targets = true;
                self.jumps.varying.insert(name.clone(), self.varying);
                stmts.push(Stmt::Label(name, span));
                return self.parse_labelled(stmts);
            }
            Token::Goto => {
                self.advance();
                if self.eat(Token::Star) {
                    let address = self.parse_expr()?;
                    self.expect(Token::Semi)?;
                    self.jumps.computed += 1;
                    if let Expr::Index { base, .. } = &address.expr
                        && let Expr::Var(name) = &base.expr
                        && let Some(table) = self.jumps.tables.get_mut(name)
                    {
                        table.jumps += 1;
                    }
                    stmts.push(Stmt::GotoAddress(address, span));
                    return Ok(());
                }
                let label = self.expect_ident("a label")?;
                self.expect(Token::Semi)?;
                Stmt::Goto(label, span)
            }
            Token::Break | Token::Continue => {
                let is_break = self.advance().token == Token::Break;
                self.expect(Token::Semi)?;
                if is_break {
                    Stmt::Break(span)
                } else {
                    Stmt::Continue(span)
                }
            }
            Token::Return => {
                self.advance();
                let value = if self.at(Token::Semi) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(Token::Semi)?;
                Stmt::Return(value, span)
            }
            Token::If => {
                self.advance();
                let cond = self.parse_condition()?;
                let then_body = self.parse_body()?;
                let else_body = if self.eat(Token::Else) {
                    Some(self.parse_body()?)
                } else {
                    None
                };
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    span,
                }
            }
            Token::Switch => {
                self.advance();
                self.jumps.has_targets = true;
                let value = self.parse_condition()?;
                let body = self.parse_body()?;
                Stmt::Switch { value, body, span }
            }
            Token::While => {
                self.advance();
                let cond = self.parse_condition()?;
                let body = self.parse_body()?;
                Stmt::While { cond, body, span }
            }
            Token::Do => {
                self.advance();
                let body = self.parse_body()?;
                self.expect(Token::While)?;
                let cond = self.parse_condition()?;
                self.expect(Token::Semi)?;
                Stmt::DoWhile { body, cond, span }
            }
            Token::For => {
                self.advance();
                self.in_scope(|parser| parser.parse_for(span))?
            }
            _ if self.at_asm() => Stmt::Asm(self.parse_asm()?, span),
            _ => {
                let value = self.parse_expr()?;
                self.expect(Token::Semi)?;
                Stmt::ExprStmt(value, span)
            }
        };
        stmts.push(stmt);
        Ok(())
    }

    /// The statement behind a label. There is none before the end of a block, which gcc
    /// takes too.
    fn parse_labelled(&mut self, stmts: &mut Vec<Stmt>) -> Result<(), TinyErr> {
        if self.at(Token::RBrace) {
            return Ok(());
        }
        self.parse_stmt(stmts)
    }
}
