//! A small language, from source text to machine code: `fn`, `while`, `if`, calls, integers.
//!
//! cargo run --example language
//!
//! The parser emits IR as it reads, with no syntax tree in between. Assignments go through
//! `declare_var`, `def_var` and `use_var`, which work out the SSA form. A frontend never
//! has to decide where a loop needs a block parameter.

use std::collections::HashMap;

use blitzgen::compile::{CompileOptions, compile_module};
use blitzgen::ir::builder::{FunctionBuilder, Value};
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::function::Function;
use blitzgen::ir::types::Type;
use blitzgen::ir::variable::Variable;

mod support;

const SOURCE: &str = "
    fn gcd(a, b) {
        while b != 0 { t = a % b; a = b; b = t; }
        return a;
    }

    fn collatz(n) {
        steps = 0;
        while n != 1 {
            if n % 2 == 0 { n = n / 2; } else { n = 3 * n + 1; }
            steps = steps + 1;
        }
        return steps;
    }

    fn coprime_pairs(limit) {
        count = 0;
        a = 1;
        while a <= limit {
            b = 1;
            while b <= limit {
                if gcd(a, b) == 1 { count = count + 1; }
                b = b + 1;
            }
            a = a + 1;
        }
        return count;
    }
";

const C: &str = r#"
#include <stdio.h>
long gcd(long, long), collatz(long), coprime_pairs(long);
int main(void) {
    printf("gcd(1071, 462) = %ld\n", gcd(1071, 462));
    printf("collatz(27) = %ld\n", collatz(27));
    printf("coprime_pairs(100) = %ld\n", coprime_pairs(100));
}
"#;

fn tokenize(source: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut chars = source.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_whitespace() {
            continue;
        }
        let mut token = String::from(c);
        while let Some(&next) = chars.peek() {
            let word = c.is_alphanumeric() && (next.is_alphanumeric() || next == '_');
            let two_char_operator = "=!<>".contains(c) && token.len() == 1 && next == '=';
            if !word && !two_char_operator {
                break;
            }
            token.push(next);
            chars.next();
        }
        tokens.push(token);
    }
    tokens
}

struct Tokens {
    list: Vec<String>,
    at: usize,
}

impl Tokens {
    fn peek(&self) -> &str {
        self.list.get(self.at).map_or("", String::as_str)
    }

    fn next(&mut self) -> String {
        let token = self.peek().to_string();
        self.at += 1;
        token
    }

    fn accept(&mut self, token: &str) -> bool {
        let found = self.peek() == token;
        self.at += usize::from(found);
        found
    }

    fn expect(&mut self, token: &str) {
        assert!(
            self.accept(token),
            "expected `{token}`, found `{}`",
            self.peek()
        );
    }

    /// `item, item, ...` up to and including the closing parenthesis.
    fn list<T>(&mut self, mut item: impl FnMut(&mut Self) -> T) -> Vec<T> {
        let mut items = Vec::new();
        while !self.accept(")") {
            if !items.is_empty() {
                self.expect(",");
            }
            items.push(item(self));
        }
        items
    }
}

struct Compiler<'t> {
    tokens: &'t mut Tokens,
    b: FunctionBuilder,
    vars: HashMap<String, Variable>,
}

fn function(tokens: &mut Tokens) -> Function {
    tokens.expect("fn");
    let name = tokens.next();
    tokens.expect("(");
    let params = tokens.list(Tokens::next);
    let types = vec![Type::I64; params.len()];
    let mut c = Compiler {
        tokens,
        b: FunctionBuilder::new(&name, &types, &[Type::I64]),
        vars: HashMap::new(),
    };
    for (name, value) in params.into_iter().zip(c.b.params().to_vec()) {
        c.assign(name, value);
    }
    c.block();
    if !c.b.is_current_block_terminated() {
        let zero = c.b.const_i64(0);
        c.b.ret(Some(zero));
    }
    c.b.finalize().expect("valid IR")
}

impl Compiler<'_> {
    fn assign(&mut self, name: String, value: Value) {
        let b = &mut self.b;
        let var = *self
            .vars
            .entry(name)
            .or_insert_with(|| b.declare_var(Type::I64));
        b.def_var(var, value);
    }

    fn block(&mut self) {
        self.tokens.expect("{");
        while !self.tokens.accept("}") {
            self.statement();
        }
    }

    fn statement(&mut self) {
        let word = self.tokens.next();
        match word.as_str() {
            "while" => self.while_loop(),
            "if" => self.if_else(),
            "return" => {
                let value = self.expression(0);
                self.b.ret(Some(value));
                self.tokens.expect(";");
            }
            _ => {
                self.tokens.expect("=");
                let value = self.expression(0);
                self.assign(word, value);
                self.tokens.expect(";");
            }
        }
    }

    fn while_loop(&mut self) {
        let (header, body, exit) = self.three_blocks();
        self.b.jump(header, &[]);

        self.b.set_block(header);
        self.branch_on_expression(body, exit);
        self.b.seal_block(body);

        self.b.set_block(body);
        self.block();
        self.jump_if_open(header);
        // Sealed only now: the back edge from the body is the header's last predecessor.
        self.b.seal_block(header);
        self.b.seal_block(exit);
        self.b.set_block(exit);
    }

    fn if_else(&mut self) {
        let (then, otherwise, join) = self.three_blocks();
        self.branch_on_expression(then, otherwise);
        self.b.seal_block(then);
        self.b.seal_block(otherwise);

        self.b.set_block(then);
        self.block();
        self.jump_if_open(join);

        self.b.set_block(otherwise);
        if self.tokens.accept("else") {
            self.block();
        }
        self.jump_if_open(join);
        self.b.seal_block(join);
        self.b.set_block(join);
    }

    fn three_blocks(&mut self) -> (u32, u32, u32) {
        (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        )
    }

    fn jump_if_open(&mut self, target: u32) {
        if !self.b.is_current_block_terminated() {
            self.b.jump(target, &[]);
        }
    }

    fn branch_on_expression(&mut self, yes: u32, no: u32) {
        let value = self.expression(0);
        let zero = self.b.const_i64(0);
        let flags = self.b.icmp(CondCode::Ne, value, zero);
        self.b.branch(flags, yes, no, &[], &[]);
    }

    /// Precedence climbing: comparisons bind loosest, then `+ -`, then `* / %`.
    fn expression(&mut self, min: u8) -> Value {
        let mut left = self.operand();
        loop {
            let op = self.tokens.peek().to_string();
            let precedence = match op.as_str() {
                "==" | "!=" | "<" | "<=" | ">" | ">=" => 1,
                "+" | "-" => 2,
                "*" | "/" | "%" => 3,
                _ => return left,
            };
            if precedence <= min {
                return left;
            }
            self.tokens.next();
            let right = self.expression(precedence);
            let b = &mut self.b;
            left = match op.as_str() {
                "+" => b.add(left, right),
                "-" => b.sub(left, right),
                "*" => b.mul(left, right),
                "/" => b.sdiv(left, right),
                "%" => b.srem(left, right),
                "==" => b.icmp_val(CondCode::Eq, left, right),
                "!=" => b.icmp_val(CondCode::Ne, left, right),
                "<" => b.icmp_val(CondCode::Slt, left, right),
                "<=" => b.icmp_val(CondCode::Sle, left, right),
                ">" => b.icmp_val(CondCode::Sgt, left, right),
                _ => b.icmp_val(CondCode::Sge, left, right),
            };
        }
    }

    fn operand(&mut self) -> Value {
        let token = self.tokens.next();
        if let Ok(number) = token.parse() {
            return self.b.const_i64(number);
        }
        if token == "(" {
            let value = self.expression(0);
            self.tokens.expect(")");
            return value;
        }
        if self.tokens.accept("(") {
            let mut args = Vec::new();
            while !self.tokens.accept(")") {
                if !args.is_empty() {
                    self.tokens.expect(",");
                }
                args.push(self.expression(0));
            }
            return self.b.call(&token, &args, &[Type::I64])[0];
        }
        let var = *self
            .vars
            .get(&token)
            .unwrap_or_else(|| panic!("`{token}` is not defined"));
        self.b.use_var(var)
    }
}

pub(crate) fn main() {
    let mut tokens = Tokens {
        list: tokenize(SOURCE),
        at: 0,
    };
    let mut functions = Vec::new();
    while !tokens.peek().is_empty() {
        functions.push(function(&mut tokens));
    }

    let obj = compile_module(functions, &CompileOptions::default()).expect("compiles");
    assert_eq!(
        support::run("language", &obj, Some(C)),
        "gcd(1071, 462) = 21\ncollatz(27) = 111\ncoprime_pairs(100) = 6087\n"
    );
}
