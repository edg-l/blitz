//! Turns assembly text into machine code with the system's `as`.

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use blitzgen::x86::encode::{Reloc, RelocKind};

/// The machine code of a piece of assembly, and where symbols go in it.
pub(crate) struct Assembled {
    pub(crate) code: Vec<u8>,
    pub(crate) relocations: Vec<Reloc>,
}

/// Assembles `text`, in AT&T syntax unless it says otherwise. `name` is the function it is,
/// or none when it is a part of one.
pub(crate) fn assemble(name: Option<&str>, text: &str) -> Result<Assembled, String> {
    static ASSEMBLED: AtomicUsize = AtomicUsize::new(0);
    let number = ASSEMBLED.fetch_add(1, Ordering::Relaxed);
    let object = std::env::temp_dir().join(format!("tinyc_{}_{number}.o", std::process::id()));
    let result = run_as(&object, &format!(".text\n{text}\n"))
        .and_then(|()| {
            std::fs::read(&object).map_err(|e| format!("cannot read what as wrote: {e}"))
        })
        .and_then(|bytes| read_object(&bytes, name));
    // It does not exist when `as` found an error.
    let _ = std::fs::remove_file(&object);
    result
}

fn run_as(object: &std::path::Path, text: &str) -> Result<(), String> {
    let mut child = Command::new("as")
        .args(["--64", "-o"])
        .arg(object)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run as: {e}"))?;
    let mut stdin = child.stdin.take().expect("stdin is piped");
    let written = stdin.write_all(text.as_bytes());
    drop(stdin);
    let output = child
        .wait_with_output()
        .map_err(|e| format!("cannot run as: {e}"))?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    written.map_err(|e| format!("cannot write to as: {e}"))
}

/// A section header (ELF-64, figure 8), as far as it is of use here.
struct Section {
    kind: u32,
    offset: usize,
    size: usize,
    link: usize,
    info: usize,
}

/// The numbers of an ELF file, which are little-endian here.
struct Elf<'a>(&'a [u8]);

impl Elf<'_> {
    fn number(&self, at: usize, size: usize) -> u64 {
        let bytes = &self.0[at..at + size];
        bytes
            .iter()
            .rev()
            .fold(0, |n, &byte| n << 8 | u64::from(byte))
    }

    fn string(&self, at: usize) -> String {
        let bytes = self.0[at..].iter().take_while(|&&byte| byte != 0);
        String::from_utf8_lossy(&bytes.copied().collect::<Vec<_>>()).into_owned()
    }

    fn sections(&self) -> Vec<Section> {
        let (table, count) = (self.number(0x28, 8) as usize, self.number(0x3c, 2) as usize);
        let section = |index| {
            let at = table + index * 64;
            Section {
                kind: self.number(at + 4, 4) as u32,
                offset: self.number(at + 0x18, 8) as usize,
                size: self.number(at + 0x20, 8) as usize,
                link: self.number(at + 0x28, 4) as usize,
                info: self.number(at + 0x2c, 4) as usize,
            }
        };
        (0..count).map(section).collect()
    }
}

/// Takes `.text` and its relocations out of an object file. `as` always makes `.text` the
/// first section.
fn read_object(bytes: &[u8], name: Option<&str>) -> Result<Assembled, String> {
    const TEXT: usize = 1;
    const SHT_PROGBITS: u32 = 1;
    const SHT_RELA: u32 = 4;
    let elf = Elf(bytes);
    let sections = elf.sections();
    let holds_data = |section: &Section| section.kind == SHT_PROGBITS && section.size > 0;
    if sections.iter().skip(TEXT + 1).any(holds_data) {
        return Err("only code is supported, and this has another section".into());
    }
    let mut relocations = Vec::new();
    for rela in sections
        .iter()
        .filter(|s| s.kind == SHT_RELA && s.info == TEXT)
    {
        let symbols = &sections[rela.link];
        let names = &sections[symbols.link];
        for at in (rela.offset..rela.offset + rela.size).step_by(24) {
            let kind = match elf.number(at + 8, 4) {
                1 => RelocKind::Abs64,
                2 => RelocKind::PC32,
                4 => RelocKind::PLT32,
                10 => RelocKind::Abs32,
                11 => RelocKind::Abs32S,
                other => return Err(format!("relocation type {other} is not supported")),
            };
            let symbol = symbols.offset + elf.number(at + 12, 4) as usize * 24;
            let (section, value) = (elf.number(symbol + 6, 2), elf.number(symbol + 8, 8));
            let addend = elf.number(at + 16, 8) as i64;
            // A label in the text is some way into the function.
            let (symbol, addend) = if section == TEXT as u64 {
                let name = name.ok_or("the absolute address of a label is not supported")?;
                (name.to_string(), addend + value as i64)
            } else {
                (
                    elf.string(names.offset + elf.number(symbol, 4) as usize),
                    addend,
                )
            };
            relocations.push(Reloc {
                offset: elf.number(at, 8) as usize,
                kind,
                symbol,
                addend,
            });
        }
    }
    let text = &sections[TEXT];
    Ok(Assembled {
        code: bytes[text.offset..text.offset + text.size].to_vec(),
        relocations,
    })
}
