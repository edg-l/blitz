use std::fmt;

use crate::lexer::Span;

#[derive(Debug)]
pub struct TinyErr {
    pub line: u32,
    pub col: u32,
    pub msg: String,
}

impl TinyErr {
    pub fn at(span: Span, msg: impl Into<String>) -> Self {
        TinyErr {
            line: span.line,
            col: span.col,
            msg: msg.into(),
        }
    }
}

impl fmt::Display for TinyErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}:{}: {}", self.line, self.col, self.msg)
    }
}

impl std::error::Error for TinyErr {}

impl From<blitzgen::compile::CompileError> for TinyErr {
    fn from(e: blitzgen::compile::CompileError) -> Self {
        // Backend errors (regalloc failures, encoding errors, etc.) are not tied
        // to source lines. line/col 0 signals a compiler-internal error.
        TinyErr {
            line: 0,
            col: 0,
            msg: e.to_string(),
        }
    }
}
