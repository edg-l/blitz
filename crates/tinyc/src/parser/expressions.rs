//! Expressions (C17, section 6.5).

use crate::ast::{BinOp, CType, Expr, IntConst, SpannedExpr, UnaryOp};
use crate::error::TinyErr;
use crate::lexer::{Span, Token};

use super::Parser;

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

/// The value of a macro that gcc defines for a memory order, which there is no preprocessor
/// to replace.
fn memory_order(name: &str) -> Option<i32> {
    let orders = [
        "RELAXED", "CONSUME", "ACQUIRE", "RELEASE", "ACQ_REL", "SEQ_CST",
    ];
    let name = name.strip_prefix("__ATOMIC_")?;
    orders.iter().position(|&o| o == name).map(|i| i as i32)
}

impl Parser {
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

    /// A full expression, comma operator included (C17 6.5.17).
    pub fn parse_expr(&mut self) -> Result<SpannedExpr, TinyErr> {
        self.parse_expr_bp(BP_COMMA)
    }

    /// An assignment-expression (C17 6.5.16): everything but the comma
    /// operator. What a function argument is (6.5.2.2p1), so the comma there
    /// stays a separator.
    pub(super) fn parse_assignment_expr(&mut self) -> Result<SpannedExpr, TinyErr> {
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
                Token::LParen
                | Token::LBracket
                | Token::Dot
                | Token::Arrow
                | Token::Increment
                | Token::Decrement
                    if BP_POSTFIX > min_bp =>
                {
                    // A call is on the line of what it calls.
                    let of_call = matches!(self.peek(), Token::LParen).then_some(left.span);
                    let expr = self.parse_postfix(left, span)?;
                    lhs = SpannedExpr::new(expr, of_call.unwrap_or(span));
                    continue;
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
            Token::LParen => {
                let mut args = Vec::new();
                while !self.at(Token::RParen) {
                    args.push(self.parse_assignment_expr()?);
                    if !self.eat(Token::Comma) {
                        break;
                    }
                }
                self.expect(Token::RParen)?;
                Expr::Call { callee: base, args }
            }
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

    /// An operand of a prefix operator, with the postfix operators behind it.
    pub(super) fn parse_unary(&mut self) -> Result<SpannedExpr, TinyErr> {
        self.parse_expr_bp(BP_UNARY)
    }

    /// The operator that the parser is at, and its operand.
    fn parse_operand(&mut self, op: UnaryOp, span: Span) -> Result<SpannedExpr, TinyErr> {
        self.advance();
        let expr = Box::new(self.parse_expr_bp(BP_UNARY)?);
        Ok(SpannedExpr::new(Expr::UnaryOp { op, expr }, span))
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
            Token::Plus => self.parse_operand(UnaryOp::Plus, span),
            Token::Minus => self.parse_operand(UnaryOp::Neg, span),
            Token::Bang => self.parse_operand(UnaryOp::Not, span),
            Token::Tilde => self.parse_operand(UnaryOp::BitNot, span),
            Token::Star => self.parse_operand(UnaryOp::Deref, span),
            Token::Amp => {
                let expr = self.parse_operand(UnaryOp::AddrOf, span)?;
                if let Expr::UnaryOp { expr: of, .. } = &expr.expr
                    && self.varying_array(of).is_some()
                {
                    let msg = "the address of an array of variable length is not supported";
                    return Err(TinyErr::at(span, msg));
                }
                Ok(expr)
            }
            // The address of a label, gcc's "Labels as Values".
            Token::And => {
                self.advance();
                let label = self.expect_ident("a label")?;
                Ok(SpannedExpr::new(self.label_address(label, span), span))
            }
            Token::Sizeof => self.parse_sizeof(span),
            Token::Ident(name)
                if matches!(name.as_str(), "_Alignof" | "__alignof__" | "__alignof") =>
            {
                self.advance();
                self.parse_alignof(span)
            }
            _ => self.parse_primary(),
        }
    }

    /// The address of `label`, which only `goto *` gives a meaning: the label's number.
    fn label_address(&mut self, label: String, span: Span) -> Expr {
        let addressed = &mut self.jumps.addressed;
        let known = addressed.iter().position(|(name, _)| *name == label);
        let number = known.unwrap_or_else(|| {
            addressed.push((label, span));
            addressed.len() - 1
        });
        let number = Expr::IntLit(IntConst::int(number as i32 + 1));
        Expr::Cast {
            ty: CType::Ptr(Box::new(CType::Void)),
            expr: Box::new(SpannedExpr::new(number, span)),
        }
    }

    /// The rest of `_Generic(value, type: expression, default: expression)`, which is the
    /// expression next to the type of `value` (C17, section 6.5.1.1).
    fn parse_generic(&mut self, span: Span) -> Result<SpannedExpr, TinyErr> {
        self.expect(Token::LParen)?;
        let value = self.parse_assignment_expr()?;
        let ty = self.typing(|typing| typing.value(&value));
        let msg = "the type of what _Generic chooses by is not known";
        let ty = ty.ok_or_else(|| TinyErr::at(value.span, msg))?;
        let (mut chosen, mut default) = (None, None);
        while self.eat(Token::Comma) {
            let found = if self.eat(Token::Default) {
                &mut default
            } else if self.parse_type()? == ty && chosen.is_none() {
                &mut chosen
            } else {
                &mut None
            };
            self.expect(Token::Colon)?;
            *found = Some(self.parse_assignment_expr()?);
        }
        self.expect(Token::RParen)?;
        let msg = || format!("_Generic has nothing for {ty:?}");
        chosen.or(default).ok_or_else(|| TinyErr::at(span, msg()))
    }

    /// The rest of `__builtin_va_arg(list, type)`.
    fn parse_va_arg(&mut self, span: Span) -> Result<SpannedExpr, TinyErr> {
        self.expect(Token::LParen)?;
        let list = Box::new(self.parse_assignment_expr()?);
        self.expect(Token::Comma)?;
        let ty = self.parse_type()?;
        self.expect(Token::RParen)?;
        Ok(SpannedExpr::new(Expr::VaArg { list, ty }, span))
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
            Token::StringLit(_) => {
                let bytes = self.parse_string_bytes()?;
                Ok(SpannedExpr::new(Expr::StringLit(bytes), span))
            }
            Token::Ident(name) => {
                self.advance();
                if name == "__builtin_va_arg" {
                    return self.parse_va_arg(span);
                }
                if name == "_Generic" {
                    return self.parse_generic(span);
                }
                if let Some(order) = memory_order(&name) {
                    Ok(SpannedExpr::new(Expr::IntLit(IntConst::int(order)), span))
                } else {
                    Ok(SpannedExpr::new(self.named(name), span))
                }
            }
            Token::LParen => {
                // Disambiguate: `(type)expr` (cast) vs `(expr)` (grouping).
                if self.starts_type(self.peek_second()) {
                    self.advance(); // consume '('
                    let ty = self.parse_type()?;
                    self.expect(Token::RParen)?;
                    if self.at(Token::LBrace) {
                        let literal = self.parse_compound_literal(ty)?;
                        return Ok(SpannedExpr::new(literal, span));
                    }
                    let expr = self.parse_expr_bp(BP_UNARY)?;
                    Ok(SpannedExpr::new(
                        Expr::Cast {
                            ty,
                            expr: Box::new(expr),
                        },
                        span,
                    ))
                } else if *self.peek_second() == Token::LBrace {
                    self.advance();
                    Ok(SpannedExpr::new(self.parse_block_expr()?, span))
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
