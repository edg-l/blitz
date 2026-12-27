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
    Switch,
    Case,
    Default,
    Goto,
    Sizeof,
    Extern,
    Static,
    Typedef,
    /// A word that changes nothing here, such as `const`.
    Ignored,
    Inline,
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
    Union,
    Enum,
    Volatile,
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

/// Every operator and punctuator. [`Lexer::punctuation`] takes the longest that
/// matches, so their order here does not matter (C17 6.4p4).
const PUNCTUATION: &[(&str, Token)] = &[
    ("+", Token::Plus),
    ("++", Token::Increment),
    ("+=", Token::PlusAssign),
    ("-", Token::Minus),
    ("--", Token::Decrement),
    ("->", Token::Arrow),
    ("-=", Token::MinusAssign),
    ("*", Token::Star),
    ("*=", Token::StarAssign),
    ("/", Token::Slash),
    ("/=", Token::SlashAssign),
    ("%", Token::Percent),
    ("%=", Token::PercentAssign),
    ("(", Token::LParen),
    (")", Token::RParen),
    ("{", Token::LBrace),
    ("}", Token::RBrace),
    ("[", Token::LBracket),
    ("]", Token::RBracket),
    (",", Token::Comma),
    (";", Token::Semi),
    (".", Token::Dot),
    ("...", Token::Ellipsis),
    ("?", Token::Question),
    (":", Token::Colon),
    ("=", Token::Assign),
    ("==", Token::Eq),
    ("!", Token::Bang),
    ("!=", Token::Ne),
    ("<", Token::Lt),
    ("<=", Token::Le),
    ("<<", Token::Shl),
    ("<<=", Token::ShlAssign),
    (">", Token::Gt),
    (">=", Token::Ge),
    (">>", Token::Shr),
    (">>=", Token::ShrAssign),
    ("&", Token::Amp),
    ("&&", Token::And),
    ("&=", Token::AmpAssign),
    ("|", Token::Pipe),
    ("||", Token::Or),
    ("|=", Token::PipeAssign),
    ("^", Token::Caret),
    ("^=", Token::CaretAssign),
    ("~", Token::Tilde),
];

fn keyword(word: &str) -> Option<Token> {
    Some(match word {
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
        "static" => Token::Static,
        "typedef" => Token::Typedef,
        "switch" => Token::Switch,
        "case" => Token::Case,
        "default" => Token::Default,
        "goto" => Token::Goto,
        "struct" => Token::Struct,
        "union" => Token::Union,
        "enum" => Token::Enum,
        "volatile" | "__volatile__" => Token::Volatile,
        "const" | "__const" | "__const__" | "restrict" | "__restrict" | "__restrict__"
        | "register" | "auto" => Token::Ignored,
        "inline" | "__inline" | "__inline__" => Token::Inline,
        _ => return None,
    })
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The source and the position reached in it.
struct Lexer {
    chars: Vec<char>,
    pos: usize,
    here: Span,
}

pub fn tokenize(input: &str) -> Result<Vec<SpannedToken>, TinyErr> {
    let mut lexer = Lexer {
        chars: input.chars().collect(),
        pos: 0,
        here: Span { line: 1, col: 1 },
    };
    let mut tokens = Vec::new();
    loop {
        lexer.skip_blanks();
        let span = lexer.here;
        let token = lexer.token(span)?;
        let done = token == Token::Eof;
        tokens.push(SpannedToken { token, span });
        if done {
            return Ok(tokens);
        }
    }
}

impl Lexer {
    fn peek(&self, ahead: usize) -> Option<char> {
        self.chars.get(self.pos + ahead).copied()
    }

    /// Steps over `n` characters of the current line.
    fn advance(&mut self, n: usize) {
        self.pos += n;
        self.here.col += n as u32;
    }

    /// Takes characters while `accept` holds.
    fn take_while(&mut self, accept: impl Fn(char) -> bool) -> String {
        let start = self.pos;
        while self.peek(0).is_some_and(&accept) {
            self.advance(1);
        }
        self.chars[start..self.pos].iter().collect()
    }

    /// Takes the next character if `accept` holds of it.
    fn take_if(&mut self, accept: impl Fn(char) -> bool) -> Option<char> {
        let c = self.peek(0).filter(|&c| accept(c))?;
        self.advance(1);
        Some(c)
    }

    /// Skips white space, line comments and directives. After the preprocessor, only
    /// `#pragma` is left of those.
    fn skip_blanks(&mut self) {
        while let Some(c) = self.peek(0) {
            if c == '\n' {
                self.pos += 1;
                self.here = Span {
                    line: self.here.line + 1,
                    col: 1,
                };
            } else if c.is_whitespace() {
                self.advance(1);
            } else if c == '/' && self.peek(1) == Some('/') || c == '#' && self.here.col == 1 {
                self.take_while(|c| c != '\n');
            } else {
                return;
            }
        }
    }

    /// Lexes the token starting at `span`, the current position.
    fn token(&mut self, span: Span) -> Result<Token, TinyErr> {
        let Some(c) = self.peek(0) else {
            return Ok(Token::Eof);
        };
        let digit_after_dot = c == '.' && self.peek(1).is_some_and(|c| c.is_ascii_digit());
        if c.is_ascii_digit() || digit_after_dot {
            return self.number(span);
        }
        if c.is_alphabetic() || c == '_' {
            let word = self.take_while(is_word);
            let word = match word.as_str() {
                "__attribute" => "__attribute__".to_string(),
                _ => word,
            };
            return Ok(keyword(&word).unwrap_or(Token::Ident(word)));
        }
        match c {
            '\'' => self.character(span),
            '"' => self.string(span),
            _ => self
                .punctuation()
                .ok_or_else(|| error(span, format!("unexpected character '{c}'"))),
        }
    }

    fn punctuation(&mut self) -> Option<Token> {
        let here = |text: &str| {
            let mut ahead = text.chars().enumerate();
            ahead.all(|(i, c)| self.peek(i) == Some(c))
        };
        let (text, token) = PUNCTUATION
            .iter()
            .filter(|(text, _)| here(text))
            .max_by_key(|(text, _)| text.len())?;
        self.advance(text.len());
        Some(token.clone())
    }

    fn number(&mut self, span: Span) -> Result<Token, TinyErr> {
        if self.peek(0) == Some('0') && matches!(self.peek(1), Some('x' | 'X')) {
            self.advance(2);
            let digits = self.take_while(|c| c.is_ascii_hexdigit());
            if matches!(self.peek(0), Some('.' | 'p' | 'P')) {
                return self.hex_float(span, &digits);
            }
            if digits.is_empty() {
                return Err(error(span, "expected hex digits after '0x'"));
            }
            return self.integer(span, &digits, 16);
        }
        if self.peek(0) == Some('0') && matches!(self.peek(1), Some('b' | 'B')) {
            self.advance(2);
            let digits = self.take_while(|c| c.is_ascii_digit());
            return self.integer(span, &digits, 2);
        }
        let digits = self.take_while(|c| c.is_ascii_digit());
        // `1..` is no float: the second dot starts another token.
        let fraction = self.peek(0) == Some('.') && self.peek(1) != Some('.');
        if fraction || matches!(self.peek(0), Some('e' | 'E')) {
            return self.float(span, digits);
        }
        // A leading 0 makes the constant octal (C17 6.4.4.1p3).
        match digits.strip_prefix('0') {
            Some(octal) if !octal.is_empty() => self.integer(span, octal, 8),
            _ => self.integer(span, &digits, 10),
        }
    }

    /// Lexes the rest of a floating constant whose digits before the point are
    /// `text`: a fraction, an exponent and an `f` suffix, each optional.
    fn float(&mut self, span: Span, mut text: String) -> Result<Token, TinyErr> {
        if let Some(dot) = self.take_if(|c| c == '.') {
            text.push(dot);
            text += &self.take_while(|c| c.is_ascii_digit());
        }
        if let Some(e) = self.take_if(|c| matches!(c, 'e' | 'E')) {
            text.push(e);
            text.extend(self.take_if(|c| matches!(c, '+' | '-')));
            text += &self.take_while(|c| c.is_ascii_digit());
        }
        let single = self.take_if(|c| matches!(c, 'f' | 'F')).is_some();
        let value: f64 = text
            .parse()
            .map_err(|_| error(span, format!("invalid float literal '{text}'")))?;
        Ok(Token::FloatLit(value.to_bits(), single))
    }

    /// Lexes the rest of a hexadecimal floating constant whose digits before the point are
    /// `whole` (6.4.4.2): a fraction, the exponent of two it must have, and an `f` suffix.
    fn hex_float(&mut self, span: Span, whole: &str) -> Result<Token, TinyErr> {
        let fraction = match self.take_if(|c| c == '.') {
            Some(_) => self.take_while(|c| c.is_ascii_hexdigit()),
            None => String::new(),
        };
        let digits = format!("{whole}{fraction}");
        let has_exponent = self.take_if(|c| matches!(c, 'p' | 'P')).is_some();
        let sign = self.take_if(|c| matches!(c, '+' | '-'));
        let exponent = self.take_while(|c| c.is_ascii_digit()).parse::<i32>();
        let (Ok(exponent), true, false) = (exponent, has_exponent, digits.is_empty()) else {
            return Err(error(span, "invalid hexadecimal float literal"));
        };
        let exponent = if sign == Some('-') {
            -exponent
        } else {
            exponent
        };
        let single = self.take_if(|c| matches!(c, 'f' | 'F')).is_some();
        // A double holds 53 bits exactly, so what fits them is scaled without a rounding
        // unless the result is subnormal.
        let mantissa = u64::from_str_radix(&digits, 16)
            .ok()
            .filter(|&m| m >> m.trailing_zeros().min(63) < 1 << 53)
            .ok_or_else(|| error(span, "hexadecimal float literal has more than 53 bits"))?;
        let scale = exponent - 4 * fraction.len() as i32;
        let value = scaled(mantissa as f64, scale);
        Ok(Token::FloatLit(value.to_bits(), single))
    }

    /// Lexes the suffix of the integer constant whose digits are `digits`.
    fn integer(&mut self, span: Span, digits: &str, radix: u32) -> Result<Token, TinyErr> {
        let value = u64::from_str_radix(digits, radix).map_err(|e| match e.kind() {
            std::num::IntErrorKind::PosOverflow => {
                error(span, "integer constant does not fit in 64 bits")
            }
            _ if radix == 2 => error(span, format!("invalid binary constant '0b{digits}'")),
            _ => error(span, format!("invalid digit in octal constant '0{digits}'")),
        })?;
        let (unsigned, long) = self.integer_suffix(span)?;
        IntConst::from_literal(value, radix == 10, unsigned, long)
            .map(Token::IntLit)
            .ok_or_else(|| {
                error(
                    span,
                    "decimal constant does not fit in long; add a 'u' suffix \
                     to make it unsigned long",
                )
            })
    }

    /// Takes an integer constant's suffix (C17 6.4.4.1): an optional `u` and an
    /// optional `l` or `ll` in either order, either case, the two `l`s matching.
    /// Returns `(unsigned, long)`; `ll` is `long`, which is 64 bits here too.
    fn integer_suffix(&mut self, span: Span) -> Result<(bool, bool), TinyErr> {
        let suffix = self.take_while(is_word);
        let width = suffix.trim_start_matches(['u', 'U']);
        let width = width.trim_end_matches(['u', 'U']);
        let unsigned = width.len() < suffix.len();
        let valid =
            matches!(width, "" | "l" | "L" | "ll" | "LL") && suffix.len() - width.len() <= 1;
        if !valid {
            return Err(error(
                span,
                format!("invalid suffix '{suffix}' on integer constant"),
            ));
        }
        Ok((unsigned, !width.is_empty()))
    }

    fn character(&mut self, span: Span) -> Result<Token, TinyErr> {
        self.advance(1);
        let byte = match self.peek(0) {
            Some('\\') => self.escape()?,
            Some(c) if c != '\'' && c != '\n' => {
                self.advance(1);
                u8::try_from(c).ok().filter(u8::is_ascii).ok_or_else(|| {
                    error(
                        span,
                        format!("character constant '{c}' is not a single byte"),
                    )
                })?
            }
            _ => return Err(error(span, "empty or unterminated character constant")),
        };
        if self.take_if(|c| c == '\'').is_none() {
            return Err(error(
                span,
                "character constant holds more than one character, or is unterminated",
            ));
        }
        Ok(Token::IntLit(IntConst::char_constant(byte)))
    }

    fn string(&mut self, span: Span) -> Result<Token, TinyErr> {
        self.advance(1);
        let mut bytes = Vec::new();
        loop {
            match self.peek(0) {
                None => return Err(error(span, "unterminated string literal")),
                Some('"') => {
                    self.advance(1);
                    return Ok(Token::StringLit(bytes));
                }
                Some('\\') => bytes.push(self.escape()?),
                Some(c) => {
                    self.advance(1);
                    bytes.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
            }
        }
    }

    /// Decodes the escape sequence at the current backslash (C17 6.4.4.4): the
    /// simple escapes, up to three octal digits, or `x` and hex digits.
    fn escape(&mut self) -> Result<u8, TinyErr> {
        self.advance(1);
        let span = self.here;
        let Some(c) = self.take_if(|_| true) else {
            return Err(error(span, "unterminated escape sequence"));
        };
        let (radix, max_digits, mut digits) = match c {
            'n' => return Ok(b'\n'),
            't' => return Ok(b'\t'),
            'r' => return Ok(b'\r'),
            'a' => return Ok(0x07),
            'b' => return Ok(0x08),
            'f' => return Ok(0x0C),
            'v' => return Ok(0x0B),
            '\\' | '\'' | '"' | '?' => return Ok(c as u8),
            '0'..='7' => (8, 3, String::from(c)),
            'x' => (16, usize::MAX, String::new()),
            _ => {
                return Err(error(span, format!("unknown escape sequence '\\{c}'")));
            }
        };
        while digits.len() < max_digits
            && let Some(digit) = self.take_if(|c| c.is_digit(radix))
        {
            digits.push(digit);
        }
        if digits.is_empty() {
            return Err(error(span, "'\\x' with no hex digits"));
        }
        u8::from_str_radix(&digits, radix).map_err(|_| {
            error(
                span,
                format!("escape sequence '\\{c}' out of range for a byte"),
            )
        })
    }
}

fn error(at: Span, msg: impl Into<String>) -> TinyErr {
    TinyErr {
        line: at.line,
        col: at.col,
        msg: msg.into(),
    }
}

/// `value * 2^by`, in steps whose factors a double holds.
fn scaled(mut value: f64, mut by: i32) -> f64 {
    while by != 0 {
        let step = by.clamp(-1000, 1000);
        value *= 2f64.powi(step);
        by -= step;
    }
    value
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
            ("0xffffffffffffffff", u64::MAX.into(), CType::ULong),
            ("010", 8, CType::Int),
            ("0", 0, CType::Int),
            ("1u", 1, CType::UInt),
            ("1L", 1, CType::Long),
            ("1ll", 1, CType::Long),
            ("1uLL", 1, CType::ULong),
            ("1LLu", 1, CType::ULong),
            ("18446744073709551615u", u64::MAX.into(), CType::ULong),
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
    fn hexadecimal_floats() {
        let cases = [
            ("0x1p0", 1.0),
            ("0x1p1008", 2f64.powi(1008)),
            ("0x.8p1", 1.0),
            ("0xA.8p-1", 5.25),
            ("0x1.fffffffffffffp+1023", f64::MAX),
            ("0x1p-1074", f64::from_bits(1)),
        ];
        for (src, value) in cases {
            let Token::FloatLit(bits, false) = tokenize(src).expect(src)[0].token else {
                panic!("{src}: lexed as something else");
            };
            assert_eq!(f64::from_bits(bits), value, "{src}");
        }
        assert!(error("0x1.8").contains("hexadecimal"));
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
