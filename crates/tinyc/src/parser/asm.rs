//! `asm` statements, as gcc has them (Using GCC, 6.47).

use crate::asm::{AsmOperand, AsmStmt, Constraint};
use crate::error::TinyErr;
use crate::lexer::Token;

use super::Parser;

impl Parser {
    pub(super) fn at_asm(&self) -> bool {
        matches!(self.peek(), Token::Ident(s) if matches!(s.as_str(), "asm" | "__asm__" | "__asm"))
    }

    /// The body of a naked function: `asm` statements without operands, and nothing that
    /// would need a frame.
    pub(super) fn parse_asm_block(&mut self) -> Result<String, TinyErr> {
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
    pub(super) fn parse_asm(&mut self) -> Result<AsmStmt, TinyErr> {
        self.advance();
        // None is ever dropped or moved, whether it says so or not.
        while matches!(
            self.peek(),
            Token::Volatile | Token::Ignored | Token::Inline
        ) {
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
}
