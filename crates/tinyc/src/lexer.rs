use crate::ast::IntConst;
use crate::error::TinyErr;

#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    // Type keywords
    Int,
    Char,
    Short,
    Long,
    Unsigned,
    Signed,
    Void,
    Float,
    Double,
    // Other keywords
    If,
    Else,
    While,
    For,
    Do,
    Break,
    Continue,
    Return,
    Sizeof,
    Extern,
    // Literals and names
    /// An integer or character constant, already given its C type.
    IntLit(IntConst),
    /// Float literal: (value, has_f_suffix)
    FloatLit(u64, bool),
    StringLit(Vec<u8>),
    Ident(String),
    // Arithmetic operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Increment,
    Decrement,
    // Compound assignment
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    PercentAssign,
    AmpAssign,
    PipeAssign,
    CaretAssign,
    ShlAssign,
    ShrAssign,
    // Comparison operators
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    // Logical operators
    And,
    Or,
    Bang,
    // Bitwise operators
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    Tilde,
    // Struct
    Struct,
    Dot,
    Ellipsis,
    Arrow,
    // Punctuation
    Question,
    Colon,
    Assign,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Eof,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Span {
    pub line: u32,
    pub col: u32,
}

#[derive(Debug, Clone)]
pub struct SpannedToken {
    pub token: Token,
    pub span: Span,
}

/// Consume an integer literal's suffix (C17 6.4.4.1): an optional `u` and an
/// optional `l` or `ll` in either order, either case, the two `l`s matching.
/// Returns `(unsigned, long)`; `ll` is `long`, which is 64 bits here too.
fn take_int_suffix(
    chars: &[char],
    pos: &mut usize,
    col: &mut u32,
    line: u32,
    start_col: u32,
) -> Result<(bool, bool), TinyErr> {
    let start = *pos;
    while *pos < chars.len() && (chars[*pos].is_alphanumeric() || chars[*pos] == '_') {
        *pos += 1;
        *col += 1;
    }
    let suffix: String = chars[start..*pos].iter().collect();
    let width = suffix.trim_start_matches(['u', 'U']);
    let width = width.trim_end_matches(['u', 'U']);
    let unsigned = width.len() < suffix.len();
    let valid = matches!(width, "" | "l" | "L" | "ll" | "LL") && suffix.len() - width.len() <= 1;
    if !valid {
        return Err(TinyErr {
            line,
            col: start_col,
            msg: format!("invalid suffix '{suffix}' on integer constant"),
        });
    }
    Ok((unsigned, !width.is_empty()))
}

/// Decode the escape sequence whose backslash is just behind `pos` (C17
/// 6.4.4.4): the simple escapes, up to three octal digits, or `x` and hex
/// digits. Leaves `pos` after it.
fn lex_escape(chars: &[char], pos: &mut usize, col: &mut u32, line: u32) -> Result<u8, TinyErr> {
    let err = |col: u32, msg: String| TinyErr { line, col, msg };
    let Some(&esc) = chars.get(*pos) else {
        return Err(err(*col, "unterminated escape sequence".into()));
    };
    let esc_col = *col;
    *pos += 1;
    *col += 1;
    let simple = match esc {
        'n' => Some(b'\n'),
        't' => Some(b'\t'),
        'r' => Some(b'\r'),
        'a' => Some(0x07),
        'b' => Some(0x08),
        'f' => Some(0x0C),
        'v' => Some(0x0B),
        '\\' | '\'' | '"' | '?' => Some(esc as u8),
        _ => None,
    };
    if let Some(byte) = simple {
        return Ok(byte);
    }
    let (radix, max_digits, first) = match esc {
        '0'..='7' => (8, 3, Some(esc)),
        'x' => (16, usize::MAX, None),
        other => return Err(err(esc_col, format!("unknown escape sequence '\\{other}'"))),
    };
    let mut digits: String = first.into_iter().collect();
    while digits.len() < max_digits && chars.get(*pos).is_some_and(|c| c.is_digit(radix)) {
        digits.push(chars[*pos]);
        *pos += 1;
        *col += 1;
    }
    if digits.is_empty() {
        return Err(err(esc_col, "'\\x' with no hex digits".into()));
    }
    u32::from_str_radix(&digits, radix)
        .ok()
        .and_then(|v| u8::try_from(v).ok())
        .ok_or_else(|| {
            err(
                esc_col,
                format!("escape sequence '\\{esc}' out of range for a byte"),
            )
        })
}

/// Parse the exponent, optional f/F suffix, and convert accumulated float string to a token.
/// `start` is the index in `chars` where the float literal began (for building the string).
/// `pos` and `col` are advanced past the exponent and suffix.
fn finish_float_literal(
    chars: &[char],
    pos: &mut usize,
    col: &mut u32,
    start: usize,
    line: u32,
    start_col: u32,
) -> Result<Token, TinyErr> {
    // Optional exponent
    if *pos < chars.len() && (chars[*pos] == 'e' || chars[*pos] == 'E') {
        *pos += 1;
        *col += 1;
        if *pos < chars.len() && (chars[*pos] == '+' || chars[*pos] == '-') {
            *pos += 1;
            *col += 1;
        }
        while *pos < chars.len() && chars[*pos].is_ascii_digit() {
            *pos += 1;
            *col += 1;
        }
    }
    let s: String = chars[start..*pos].iter().collect();
    // Optional f/F suffix
    let has_f_suffix = if *pos < chars.len() && (chars[*pos] == 'f' || chars[*pos] == 'F') {
        *pos += 1;
        *col += 1;
        true
    } else {
        false
    };
    let val: f64 = s.parse().map_err(|_| TinyErr {
        line,
        col: start_col,
        msg: format!("invalid float literal '{s}'"),
    })?;
    Ok(Token::FloatLit(val.to_bits(), has_f_suffix))
}

pub fn tokenize(input: &str) -> Result<Vec<SpannedToken>, TinyErr> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut pos = 0usize;
    let mut line = 1u32;
    let mut col = 1u32;

    while pos < chars.len() {
        let ch = chars[pos];

        // Skip whitespace
        if ch.is_whitespace() {
            if ch == '\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            pos += 1;
            continue;
        }

        // Skip line comments
        if ch == '/' && pos + 1 < chars.len() && chars[pos + 1] == '/' {
            while pos < chars.len() && chars[pos] != '\n' {
                pos += 1;
            }
            continue;
        }

        let span = Span { line, col };

        let tok = match ch {
            '+' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '+' {
                    pos += 2;
                    col += 2;
                    Token::Increment
                } else if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::PlusAssign
                } else {
                    pos += 1;
                    col += 1;
                    Token::Plus
                }
            }
            '-' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '-' {
                    pos += 2;
                    col += 2;
                    Token::Decrement
                } else if pos + 1 < chars.len() && chars[pos + 1] == '>' {
                    pos += 2;
                    col += 2;
                    Token::Arrow
                } else if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::MinusAssign
                } else {
                    pos += 1;
                    col += 1;
                    Token::Minus
                }
            }
            '*' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::StarAssign
                } else {
                    pos += 1;
                    col += 1;
                    Token::Star
                }
            }
            '/' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::SlashAssign
                } else {
                    pos += 1;
                    col += 1;
                    Token::Slash
                }
            }
            '%' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::PercentAssign
                } else {
                    pos += 1;
                    col += 1;
                    Token::Percent
                }
            }
            '(' => {
                pos += 1;
                col += 1;
                Token::LParen
            }
            ')' => {
                pos += 1;
                col += 1;
                Token::RParen
            }
            '{' => {
                pos += 1;
                col += 1;
                Token::LBrace
            }
            '}' => {
                pos += 1;
                col += 1;
                Token::RBrace
            }
            '[' => {
                pos += 1;
                col += 1;
                Token::LBracket
            }
            ']' => {
                pos += 1;
                col += 1;
                Token::RBracket
            }
            ',' => {
                pos += 1;
                col += 1;
                Token::Comma
            }
            ';' => {
                pos += 1;
                col += 1;
                Token::Semi
            }
            '.' => {
                // `...` first: the float-literal lookahead below would take the
                // second dot for the start of `.5`.
                if pos + 2 < chars.len() && chars[pos + 1] == '.' && chars[pos + 2] == '.' {
                    pos += 3;
                    col += 3;
                    Token::Ellipsis
                }
                // Check if this is a float literal starting with '.' (e.g. `.5`)
                else if pos + 1 < chars.len() && chars[pos + 1].is_ascii_digit() {
                    // Parse as float literal starting with '.'
                    let start = pos;
                    pos += 1; // consume '.'
                    col += 1;
                    while pos < chars.len() && chars[pos].is_ascii_digit() {
                        pos += 1;
                        col += 1;
                    }
                    finish_float_literal(&chars, &mut pos, &mut col, start, line, span.col)?
                } else {
                    pos += 1;
                    col += 1;
                    Token::Dot
                }
            }
            '?' => {
                pos += 1;
                col += 1;
                Token::Question
            }
            ':' => {
                pos += 1;
                col += 1;
                Token::Colon
            }
            '=' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::Eq
                } else {
                    pos += 1;
                    col += 1;
                    Token::Assign
                }
            }
            '!' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::Ne
                } else {
                    pos += 1;
                    col += 1;
                    Token::Bang
                }
            }
            '<' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '<' {
                    if pos + 2 < chars.len() && chars[pos + 2] == '=' {
                        pos += 3;
                        col += 3;
                        Token::ShlAssign
                    } else {
                        pos += 2;
                        col += 2;
                        Token::Shl
                    }
                } else if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::Le
                } else {
                    pos += 1;
                    col += 1;
                    Token::Lt
                }
            }
            '>' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '>' {
                    if pos + 2 < chars.len() && chars[pos + 2] == '=' {
                        pos += 3;
                        col += 3;
                        Token::ShrAssign
                    } else {
                        pos += 2;
                        col += 2;
                        Token::Shr
                    }
                } else if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::Ge
                } else {
                    pos += 1;
                    col += 1;
                    Token::Gt
                }
            }
            '&' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '&' {
                    pos += 2;
                    col += 2;
                    Token::And
                } else if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::AmpAssign
                } else {
                    pos += 1;
                    col += 1;
                    Token::Amp
                }
            }
            '|' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '|' {
                    pos += 2;
                    col += 2;
                    Token::Or
                } else if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::PipeAssign
                } else {
                    pos += 1;
                    col += 1;
                    Token::Pipe
                }
            }
            '^' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    pos += 2;
                    col += 2;
                    Token::CaretAssign
                } else {
                    pos += 1;
                    col += 1;
                    Token::Caret
                }
            }
            '~' => {
                pos += 1;
                col += 1;
                Token::Tilde
            }
            c if c.is_ascii_digit() => {
                let token_start = pos;
                let hex = c == '0' && matches!(chars.get(pos + 1), Some('x' | 'X'));
                let start = if hex { pos + 2 } else { pos };
                let is_digit = |c: char| {
                    if hex {
                        c.is_ascii_hexdigit()
                    } else {
                        c.is_ascii_digit()
                    }
                };
                pos = start;
                while chars.get(pos).is_some_and(|&c| is_digit(c)) {
                    pos += 1;
                }
                col += (pos - token_start) as u32;
                let is_float = !hex
                    && (matches!(chars.get(pos), Some('e' | 'E'))
                        || (chars.get(pos) == Some(&'.') && chars.get(pos + 1) != Some(&'.')));
                if is_float {
                    if chars.get(pos) == Some(&'.') {
                        pos += 1;
                        col += 1;
                        while pos < chars.len() && chars[pos].is_ascii_digit() {
                            pos += 1;
                            col += 1;
                        }
                    }
                    finish_float_literal(&chars, &mut pos, &mut col, start, line, span.col)?
                } else {
                    let digits: String = chars[start..pos].iter().collect();
                    if hex && digits.is_empty() {
                        return Err(TinyErr {
                            line,
                            col: span.col,
                            msg: "expected hex digits after '0x'".into(),
                        });
                    }
                    // A leading 0 makes the constant octal (6.4.4.1p3).
                    let (radix, digits) = if hex {
                        (16, digits.as_str())
                    } else if digits.len() > 1 && digits.starts_with('0') {
                        (8, &digits[1..])
                    } else {
                        (10, digits.as_str())
                    };
                    let value = u64::from_str_radix(digits, radix).map_err(|e| TinyErr {
                        line,
                        col: span.col,
                        msg: match e.kind() {
                            std::num::IntErrorKind::PosOverflow => {
                                "integer constant does not fit in 64 bits".into()
                            }
                            _ => format!("invalid digit in octal constant '0{digits}'"),
                        },
                    })?;
                    let (unsigned, long) =
                        take_int_suffix(&chars, &mut pos, &mut col, line, span.col)?;
                    let constant = IntConst::from_literal(value, radix == 10, unsigned, long)
                        .ok_or_else(|| TinyErr {
                            line,
                            col: span.col,
                            msg: "decimal constant does not fit in long; add a 'u' suffix \
                                  to make it unsigned long"
                                .into(),
                        })?;
                    Token::IntLit(constant)
                }
            }
            '\'' => {
                pos += 1;
                col += 1;
                let byte = match chars.get(pos) {
                    Some('\\') => {
                        pos += 1;
                        col += 1;
                        lex_escape(&chars, &mut pos, &mut col, line)?
                    }
                    Some(&c) if c != '\'' && c != '\n' && c.is_ascii() => {
                        pos += 1;
                        col += 1;
                        c as u8
                    }
                    Some(&c) if c != '\'' && c != '\n' => {
                        return Err(TinyErr {
                            line,
                            col: span.col,
                            msg: format!("character constant '{c}' is not a single byte"),
                        });
                    }
                    _ => {
                        return Err(TinyErr {
                            line,
                            col: span.col,
                            msg: "empty or unterminated character constant".into(),
                        });
                    }
                };
                if chars.get(pos) != Some(&'\'') {
                    return Err(TinyErr {
                        line,
                        col: span.col,
                        msg: "character constant holds more than one character, or is \
                              unterminated"
                            .into(),
                    });
                }
                pos += 1;
                col += 1;
                Token::IntLit(IntConst::char_constant(byte))
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = pos;
                while pos < chars.len() && (chars[pos].is_alphanumeric() || chars[pos] == '_') {
                    pos += 1;
                    col += 1;
                }
                let s: String = chars[start..pos].iter().collect();
                match s.as_str() {
                    "int" => Token::Int,
                    "char" => Token::Char,
                    "short" => Token::Short,
                    "long" => Token::Long,
                    "unsigned" => Token::Unsigned,
                    "signed" => Token::Signed,
                    "void" => Token::Void,
                    "float" => Token::Float,
                    "double" => Token::Double,
                    "if" => Token::If,
                    "else" => Token::Else,
                    "while" => Token::While,
                    "for" => Token::For,
                    "do" => Token::Do,
                    "break" => Token::Break,
                    "continue" => Token::Continue,
                    "return" => Token::Return,
                    "sizeof" => Token::Sizeof,
                    "extern" => Token::Extern,
                    "struct" => Token::Struct,
                    _ => Token::Ident(s),
                }
            }
            '"' => {
                pos += 1;
                col += 1;
                let mut bytes = Vec::new();
                loop {
                    if pos >= chars.len() {
                        return Err(TinyErr {
                            line,
                            col: span.col,
                            msg: "unterminated string literal".into(),
                        });
                    }
                    let c = chars[pos];
                    if c == '"' {
                        pos += 1;
                        col += 1;
                        break;
                    }
                    if c == '\\' {
                        pos += 1;
                        col += 1;
                        bytes.push(lex_escape(&chars, &mut pos, &mut col, line)?);
                    } else {
                        let mut buf = [0u8; 4];
                        let encoded = c.encode_utf8(&mut buf);
                        bytes.extend_from_slice(encoded.as_bytes());
                        pos += 1;
                        col += 1;
                    }
                }
                Token::StringLit(bytes)
            }
            other => {
                return Err(TinyErr {
                    line,
                    col,
                    msg: format!("unexpected character '{other}'"),
                });
            }
        };

        tokens.push(SpannedToken { token: tok, span });
    }

    tokens.push(SpannedToken {
        token: Token::Eof,
        span: Span { line, col },
    });

    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::CType;

    fn constant(src: &str) -> IntConst {
        match &tokenize(src).expect("lexes")[0].token {
            Token::IntLit(c) => c.clone(),
            other => panic!("{src}: lexed as {other:?}"),
        }
    }

    fn error(src: &str) -> String {
        tokenize(src).expect_err(src).msg
    }

    #[test]
    fn integer_constant_types() {
        let cases = [
            ("7", 7, CType::Int),
            ("2147483648", 2147483648, CType::Long),
            ("0x7fffffff", 0x7fffffff, CType::Int),
            ("0x80000000", 0x80000000, CType::UInt),
            ("0x100000000", 0x100000000, CType::Long),
            ("0xffffffffffffffff", -1, CType::ULong),
            ("010", 8, CType::Int),
            ("0", 0, CType::Int),
            ("1u", 1, CType::UInt),
            ("1L", 1, CType::Long),
            ("1ll", 1, CType::Long),
            ("1uLL", 1, CType::ULong),
            ("1LLu", 1, CType::ULong),
            ("18446744073709551615u", -1, CType::ULong),
            ("'a'", 97, CType::Int),
            ("'\\xff'", -1, CType::Int),
            ("'\\0'", 0, CType::Int),
            ("'\\''", 39, CType::Int),
        ];
        for (src, bits, ty) in cases {
            assert_eq!(constant(src), IntConst { bits, ty }, "{src}");
        }
    }

    #[test]
    fn malformed_constants_are_diagnosed() {
        assert!(error("18446744073709551615").contains("add a 'u' suffix"));
        assert!(error("18446744073709551616u").contains("64 bits"));
        assert!(error("09").contains("octal"));
        assert!(error("1lL").contains("invalid suffix"));
        assert!(error("1uu").contains("invalid suffix"));
        assert!(error("12abc").contains("invalid suffix"));
        assert!(error("0x").contains("hex digits"));
        assert!(error("''").contains("empty"));
        assert!(error("'ab'").contains("more than one"));
        assert!(error("'\\q'").contains("unknown escape"));
        assert!(error("'\\x100'").contains("out of range"));
    }

    #[test]
    fn string_escapes() {
        let Token::StringLit(bytes) = &tokenize(r#""\a\x41\101\r\"\?""#).unwrap()[0].token else {
            panic!("not a string");
        };
        assert_eq!(bytes, &[7, b'A', b'A', b'\r', b'"', b'?']);
    }
}
