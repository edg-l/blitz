//! `asm` statements with operands, in gcc's syntax: what a constraint allows, which register
//! each operand gets, and the text with its `%` references filled in.

use blitzgen::x86::reg::{Reg, RegSet};

use crate::ast::SpannedExpr;

/// `asm("text" : outputs : inputs : clobbers)`.
#[derive(Clone)]
pub struct AsmStmt {
    pub text: String,
    /// Whether it has a colon. The text of one without is taken as it is, `%` and all.
    pub has_operands: bool,
    pub outputs: Vec<AsmOperand>,
    pub inputs: Vec<AsmOperand>,
    pub clobbers: Vec<String>,
}

impl AsmStmt {
    pub fn operands(&self) -> impl Iterator<Item = &AsmOperand> {
        self.outputs.iter().chain(&self.inputs)
    }
}

/// `[name] "constraint" (value)`.
#[derive(Clone)]
pub struct AsmOperand {
    pub name: Option<String>,
    pub constraint: Constraint,
    pub value: SpannedExpr,
}

/// Where a constraint lets its operand be.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Constraint {
    /// `+`: an output that is read as well.
    pub is_read: bool,
    /// A constant in the text, up to the given one if there is a limit.
    immediate: Option<u64>,
    fixed: Option<Reg>,
    any_register: bool,
    memory: bool,
    /// The register of the output with this number.
    matching: Option<usize>,
}

impl Constraint {
    pub fn output(text: &str) -> Result<Self, String> {
        let (is_read, letters) = match (text.strip_prefix('='), text.strip_prefix('+')) {
            (Some(letters), _) => (false, letters),
            (_, Some(letters)) => (true, letters),
            _ => {
                return Err(format!(
                    "output constraint \"{text}\" starts with neither = nor +"
                ));
            }
        };
        // An output never shares a register with an input that does not ask for it, which is
        // what `&` is there to say.
        let mut constraint = Self::input(letters.trim_start_matches('&'))?;
        if constraint.immediate.is_some() || constraint.matching.is_some() {
            return Err(format!("output constraint \"{text}\" is one of an input"));
        }
        constraint.is_read = is_read;
        Ok(constraint)
    }

    pub fn input(text: &str) -> Result<Self, String> {
        let mut constraint = Self::default();
        if let Ok(output) = text.parse() {
            constraint.matching = Some(output);
            return Ok(constraint);
        }
        for letter in text.chars() {
            let fixed = match letter {
                'a' => Some(Reg::RAX),
                'b' => Some(Reg::RBX),
                'c' => Some(Reg::RCX),
                'd' => Some(Reg::RDX),
                'S' => Some(Reg::RSI),
                'D' => Some(Reg::RDI),
                _ => None,
            };
            match letter {
                _ if fixed.is_some() => constraint.fixed = constraint.fixed.or(fixed),
                'r' | 'q' => constraint.any_register = true,
                'm' => constraint.memory = true,
                'g' => {
                    constraint.any_register = true;
                    constraint.immediate = Some(u64::MAX);
                }
                'i' | 'n' => constraint.immediate = Some(u64::MAX),
                'N' => constraint.immediate = constraint.immediate.max(Some(0xff)),
                _ => return Err(format!("constraint \"{text}\" is not supported")),
            }
        }
        if constraint == Self::default() {
            return Err("an empty constraint".into());
        }
        Ok(constraint)
    }

    /// Whether the operand has to be in memory.
    pub fn is_memory(&self) -> bool {
        self.memory && self.fixed.is_none() && !self.any_register
    }

    /// Whether the constant `value` can stand in the text.
    pub fn allows_immediate(&self, value: i64) -> bool {
        self.immediate
            .is_some_and(|limit| limit == u64::MAX || (value as u64) <= limit)
    }

    pub fn matching(&self) -> Option<usize> {
        self.matching
    }

    /// Whether only a constant will do.
    pub fn needs_immediate(&self) -> bool {
        self.immediate.is_some() && self.fixed.is_none() && !self.any_register && !self.memory
    }
}

/// What stands for an operand in the text.
#[derive(Debug, Clone, Copy)]
pub enum Place {
    /// A register, holding a value of so many bytes.
    Register(Reg, usize),
    /// The memory a register points to.
    Memory(Reg),
    Immediate(i64),
}

/// Hands out the registers of one statement.
#[derive(Clone)]
pub struct Registers {
    taken: RegSet,
}

impl Registers {
    /// `operands` are the constraints that take a register of their own.
    pub fn new<'a>(
        clobbers: &[Reg],
        operands: impl Iterator<Item = &'a Constraint>,
    ) -> Result<Self, String> {
        let clobbered: RegSet = clobbers.iter().copied().collect();
        let mut taken = clobbered;
        for reg in operands.filter_map(|constraint| constraint.fixed) {
            if clobbered.contains(reg) {
                return Err(format!("{} is an operand and a clobber", name(reg, 8)));
            }
            taken.extend([reg]);
        }
        Ok(Self { taken })
    }

    pub fn take(&mut self, constraint: &Constraint) -> Result<Reg, String> {
        match constraint.fixed {
            Some(reg) => Ok(reg),
            None => self.take_any(),
        }
    }

    pub fn take_any(&mut self) -> Result<Reg, String> {
        let free = OPERAND_REGISTERS
            .into_iter()
            .find(|&reg| !self.taken.contains(reg));
        let reg = free.ok_or("no register is left for an operand")?;
        self.taken.extend([reg]);
        Ok(reg)
    }
}

/// The registers an operand can be in, those a function need not save first.
const OPERAND_REGISTERS: [Reg; 13] = [
    Reg::RAX,
    Reg::RCX,
    Reg::RDX,
    Reg::RSI,
    Reg::RDI,
    Reg::R8,
    Reg::R9,
    Reg::R10,
    Reg::RBX,
    Reg::R12,
    Reg::R13,
    Reg::R14,
    Reg::R15,
];

/// The registers a list of clobbers names. The flags and memory count as overwritten
/// whether or not it does.
pub fn clobbered(names: &[String]) -> Result<Vec<Reg>, String> {
    let mut regs = Vec::new();
    for text in names {
        if matches!(text.as_str(), "memory" | "cc") {
            continue;
        }
        regs.push(clobber(text.trim_start_matches('%'))?);
    }
    Ok(regs)
}

fn clobber(text: &str) -> Result<Reg, String> {
    if let Some(number) = text.strip_prefix("xmm").and_then(|n| n.parse().ok())
        && let Some(reg) = Reg::xmm(number)
    {
        return Ok(reg);
    }
    let operand = OPERAND_REGISTERS.into_iter().chain([Reg::R11]);
    operand
        .into_iter()
        .find(|&reg| [1, 2, 4, 8].iter().any(|&size| name(reg, size) == text))
        .ok_or_else(|| format!("cannot clobber \"{text}\""))
}

/// The name of the low `size` bytes of a general register, without its `%`.
fn name(reg: Reg, size: usize) -> String {
    let number = reg as u8;
    if number >= 8 {
        let suffix = match size {
            1 => "b",
            2 => "w",
            4 => "d",
            _ => "",
        };
        return format!("r{number}{suffix}");
    }
    let base = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"][usize::from(number)];
    match size {
        1 if number < 4 => format!("{}l", &base[..1]),
        1 => format!("{base}l"),
        2 => base.to_string(),
        4 => format!("e{base}"),
        _ => format!("r{base}"),
    }
}

/// Whether the assembly may move the stack pointer. What it cannot tell counts: instructions
/// written as bytes, and a name that has a stack instruction in it.
pub fn uses_stack(text: &str) -> bool {
    const SIGNS: [&str; 12] = [
        "sp", "push", "pop", "call", "enter", "leave", ".byte", ".word", ".long", ".quad", ".insn",
        ".include",
    ];
    let text = text.to_ascii_lowercase();
    SIGNS.iter().any(|sign| text.contains(sign))
}

/// Stores a register `offset` bytes past where `base` points.
pub fn spell_store(reg: Reg, base: Reg, offset: u32) -> String {
    format!("movq %{}, {offset}(%{})", name(reg, 8), name(base, 8))
}

/// Fills in `text`: `%0` and `%[name]`, with a letter before the number or bracket for
/// another width of the register, and `%%` for a percent sign.
pub fn fill_in(text: &str, operands: &[(Option<&str>, Place)]) -> Result<String, String> {
    let mut filled = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('%') {
        filled.push_str(&rest[..at]);
        rest = &rest[at + 1..];
        if let Some(after) = rest.strip_prefix('%') {
            filled.push('%');
            rest = after;
            continue;
        }
        let modifier = rest.chars().next().filter(char::is_ascii_alphabetic);
        rest = &rest[modifier.map_or(0, char::len_utf8)..];
        let (place, after) = reference(rest, operands)?;
        filled.push_str(&spell(place, modifier)?);
        rest = after;
    }
    filled.push_str(rest);
    Ok(filled)
}

/// The operand that `text` begins by naming, and what follows.
fn reference<'t>(
    text: &'t str,
    operands: &[(Option<&str>, Place)],
) -> Result<(Place, &'t str), String> {
    if let Some((name, after)) = text.strip_prefix('[').and_then(|t| t.split_once(']')) {
        let named = operands.iter().find(|(n, _)| *n == Some(name));
        let (_, place) = named.ok_or_else(|| format!("no operand is named '{name}'"))?;
        return Ok((*place, after));
    }
    let digits = text.len() - text.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let (number, after) = text.split_at(digits);
    let index: usize = number
        .parse()
        .map_err(|_| "a '%' that names no operand; write '%%' before a register".to_string())?;
    let (_, place) = operands
        .get(index)
        .ok_or_else(|| format!("there is no operand {index}"))?;
    Ok((*place, after))
}

fn spell(place: Place, modifier: Option<char>) -> Result<String, String> {
    Ok(match (place, modifier) {
        (Place::Register(reg, size), None) => format!("%{}", name(reg, size)),
        (Place::Register(reg, _), Some('b')) => format!("%{}", name(reg, 1)),
        (Place::Register(reg, _), Some('w')) => format!("%{}", name(reg, 2)),
        (Place::Register(reg, _), Some('k')) => format!("%{}", name(reg, 4)),
        (Place::Register(reg, _), Some('q')) => format!("%{}", name(reg, 8)),
        // The second byte, which only the first four registers have.
        (Place::Register(reg, _), Some('h')) if (reg as u8) < 4 => {
            format!("%{}h", &name(reg, 2)[..1])
        }
        (Place::Memory(reg), None | Some('b' | 'w' | 'k' | 'q')) => format!("(%{})", name(reg, 8)),
        (Place::Immediate(value), None | Some('b' | 'w' | 'k' | 'q')) => format!("${value}"),
        (Place::Immediate(value), Some('c' | 'P')) => value.to_string(),
        (_, Some(letter)) => return Err(format!("'%{letter}' does not fit its operand")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_are_named_by_width() {
        let names = |reg| [1, 2, 4, 8].map(|size| name(reg, size)).join(" ");
        assert_eq!(names(Reg::RAX), "al ax eax rax");
        assert_eq!(names(Reg::RSI), "sil si esi rsi");
        assert_eq!(names(Reg::R10), "r10b r10w r10d r10");
    }

    #[test]
    fn text_is_filled_in() {
        let operands = [
            (Some("to"), Place::Register(Reg::RBX, 4)),
            (None, Place::Memory(Reg::RSI)),
            (None, Place::Immediate(-3)),
        ];
        let fill = |text| fill_in(text, &operands);
        assert_eq!(
            fill("add %1, %0; mov %b[to], %h0; int $%c2; push %2; mov %%cr3, %q0"),
            Ok("add (%rsi), %ebx; mov %bl, %bh; int $-3; push $-3; mov %cr3, %rbx".into())
        );
        assert!(fill("mov %eax, %0").is_err());
        assert!(fill("mov %3, %0").is_err());
        assert!(fill("mov %[from], %0").is_err());
    }

    #[test]
    fn a_free_register_is_no_other_operands() {
        let fixed = Constraint::input("a").unwrap();
        let any = Constraint::output("=&r").unwrap();
        let mut registers = Registers::new(&[Reg::RCX], [&any, &fixed].into_iter()).unwrap();
        assert_eq!(registers.take(&any), Ok(Reg::RDX));
        assert_eq!(registers.take(&fixed), Ok(Reg::RAX));
        assert!(Registers::new(&[Reg::RAX], [&fixed].into_iter()).is_err());
    }

    #[test]
    fn a_port_is_a_small_constant_or_rdx() {
        let port = Constraint::input("Nd").unwrap();
        assert!(port.allows_immediate(0x64));
        assert!(!port.allows_immediate(0x3f8));
        assert!(!port.allows_immediate(-1));
        assert_eq!(port.fixed, Some(Reg::RDX));
        assert!(!port.needs_immediate());
    }
}
