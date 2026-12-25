//! Loads an object into this process, to call what it holds without a linker.
//!
//! ```
//! use blitzgen::compile::{CompileOptions, compile};
//! use blitzgen::emit::jit::{LoadedCode, in_process};
//! use blitzgen::ir::builder::FunctionBuilder;
//! use blitzgen::ir::types::Type;
//!
//! let mut b = FunctionBuilder::new("add", &[Type::I64, Type::I64], &[Type::I64]);
//! let p = b.params().to_vec();
//! let sum = b.add(p[0], p[1]);
//! b.ret(Some(sum));
//! let object = compile(b.finalize()?, &CompileOptions::default(), None)?;
//!
//! let code = LoadedCode::load(&object, in_process)?;
//! let add = code.address("add").expect("it was just compiled");
//! // SAFETY: `add` takes two 64-bit integers and returns one, and `code` outlives the call.
//! let add: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(add) };
//! assert_eq!(add(2, 40), 42);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The memory is one mapping in three parts: the code, which cannot be written, the
//! constants, which cannot be written or run, and the variables. No page is ever both
//! writable and executable.
//!
//! What the object names and does not define is looked up by name. A call can be of a function
//! at any distance, through a jump behind the code. The address of anything else outside has
//! to be asked for with [`SymbolModel::Got`](crate::ir::op::SymbolModel::Got), since the
//! instructions that compute an address directly reach 2 GiB.
//!
//! Nobody is told how to unwind the code. A panic may not pass through it, and a debugger
//! finds no caller from inside it. The symbols a linker makes up, such as `__start_` and the
//! name of a section, are defined nowhere.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::error::Error;
use std::ffi::{CString, c_char, c_int, c_long, c_void};
use std::fmt;
use std::io;
use std::ptr;

use crate::x86::encode::{Reloc, RelocKind};

use super::object::ObjectFile;
use super::placement::{Contents, Layout, PlacedSection};

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: c_long,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, length: usize, prot: c_int) -> c_int;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn atexit(run: extern "C" fn()) -> c_int;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const PROT_EXEC: c_int = 4;
const MAP_PRIVATE: c_int = 2;
const MAP_ANONYMOUS: c_int = 0x20;
/// Within the first 2 GiB.
const MAP_32BIT: c_int = 0x40;

const PAGE: usize = 4096;

/// `jmp [rip + rel32]`, and two bytes that keep the next one aligned.
const JUMP_SIZE: usize = 8;

/// Why an object could not be loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadError(String);

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for LoadError {}

/// Returns the address of what the libraries of this process call `name`.
pub fn in_process(name: &str) -> Option<*const c_void> {
    // glibc has it in the part of itself that is linked into each program.
    if name == "atexit" {
        return Some(atexit as *const c_void);
    }
    let name = CString::new(name).ok()?;
    // SAFETY: the name ends in a zero, and the null handle asks for the default search order.
    let found = unsafe { dlsym(ptr::null_mut(), name.as_ptr()) };
    (!found.is_null()).then_some(found.cast_const())
}

/// Anonymous memory, given back when it is dropped.
struct Mapping {
    start: *mut u8,
    size: usize,
}

impl Mapping {
    /// `size` bytes of zeros that can be written, a multiple of the page size. Where it is
    /// `low`, 32 bits hold each of their addresses.
    fn new(size: usize, low: bool) -> Result<Self, LoadError> {
        let prot = PROT_READ | PROT_WRITE;
        let place = if low { MAP_32BIT } else { 0 };
        // SAFETY: a new mapping at an address the kernel picks touches no memory in use.
        let start = unsafe {
            mmap(
                ptr::null_mut(),
                size,
                prot,
                MAP_PRIVATE | MAP_ANONYMOUS | place,
                -1,
                0,
            )
        };
        if start.addr() == usize::MAX {
            let why = io::Error::last_os_error();
            return Err(LoadError(format!("no memory for {size} bytes: {why}")));
        }
        Ok(Self {
            start: start.cast(),
            size,
        })
    }

    fn write(&mut self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= self.size, "a write past the mapping");
        // SAFETY: the range is inside the mapping, which nothing else refers to.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), self.start.add(at), bytes.len()) };
    }

    fn protect(&mut self, from: usize, to: usize, prot: c_int) -> Result<(), LoadError> {
        if from == to {
            return Ok(());
        }
        assert!(from < to && to <= self.size, "pages past the mapping");
        // SAFETY: the pages are this mapping's, and nothing refers to what is in them.
        let failed = unsafe { mprotect(self.start.add(from).cast(), to - from, prot) } != 0;
        if failed {
            let why = io::Error::last_os_error();
            return Err(LoadError(format!("the memory cannot be protected: {why}")));
        }
        Ok(())
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the mapping is this one's own, and is not used after.
        unsafe { munmap(self.start.cast(), self.size) };
    }
}

/// An object in memory. Dropping it unmaps its code and its variables.
pub struct LoadedCode {
    mapping: Mapping,
    /// How far from the start of the mapping each function, constant and variable is.
    symbols: HashMap<String, usize>,
}

// SAFETY: it hands out addresses and changes nothing after it is loaded. What is done with an
// address is for the unsafe code that does it.
unsafe impl Send for LoadedCode {}
// SAFETY: as for `Send`.
unsafe impl Sync for LoadedCode {}

impl LoadedCode {
    /// Loads `object`. `outside` gives the address of each symbol it names and does not
    /// define, [`in_process`] for what is in the libraries of this process.
    ///
    /// Fails where a symbol is found nowhere, unless it is one of
    /// [`ObjectFile::weak_references`], and for thread-local variables and what runs at the
    /// start or the end of a program, which there is nobody to set up.
    pub fn load(
        object: &ObjectFile,
        outside: impl Fn(&str) -> Option<*const c_void>,
    ) -> Result<Self, LoadError> {
        let layout = Layout::new(
            &object.code,
            &object.functions,
            &object.rodata,
            &object.globals,
        );
        layout.sections.iter().try_for_each(check_section)?;
        let mut symbols = HashMap::new();
        let map = MemoryMap::new(object, &layout, &mut symbols);
        // Only assembly has addresses of 32 bits.
        let is_short = |r: &Reloc| matches!(r.kind, RelocKind::Abs32 | RelocKind::Abs32S);
        let low = object.relocations.iter().any(is_short);
        let mut mapping = Mapping::new(map.end, low)?;
        for (section, &start) in layout.sections.iter().zip(&map.sections) {
            mapping.write(start, section.bytes.as_deref().unwrap_or_default());
        }
        let mut loader = Loader {
            object,
            map: &map,
            symbols: &symbols,
            outside,
            mapping: &mut mapping,
        };
        loader.fill_table()?;
        loader.relocate_code(&layout)?;
        loader.relocate_data(&layout)?;
        mapping.protect(0, map.constants, PROT_READ | PROT_EXEC)?;
        mapping.protect(map.constants, map.variables, PROT_READ)?;
        Ok(Self { mapping, symbols })
    }

    /// The address of a function, a constant or a variable of the object. It is good until this
    /// is dropped.
    pub fn address(&self, name: &str) -> Option<*const c_void> {
        let at = *self.symbols.get(name)?;
        Some(self.mapping.start.wrapping_add(at).cast_const().cast())
    }
}

/// Refuses what a program's start would have had to set up.
fn check_section(section: &PlacedSection<'_>) -> Result<(), LoadError> {
    let name = section.name;
    let is_run = name.starts_with(".init_array") || name.starts_with(".fini_array");
    if section.contents == Contents::ThreadLocal {
        return Err(LoadError("thread-local variables cannot be loaded".into()));
    }
    if is_run {
        return Err(LoadError(format!("nothing would run what is in {name}")));
    }
    if section.align > PAGE {
        let align = section.align;
        return Err(LoadError(format!("{name} is aligned to {align} bytes")));
    }
    Ok(())
}

/// Where everything goes, counted from the start of the mapping.
struct MemoryMap<'a> {
    /// Where each section of the layout starts.
    sections: Vec<usize>,
    /// The jump to each function outside.
    jumps: BTreeMap<&'a str, usize>,
    /// The eight bytes with the address of each symbol that is reached through them.
    table: BTreeMap<&'a str, usize>,
    /// The page the constants start at, behind the code.
    constants: usize,
    /// The page the variables start at.
    variables: usize,
    end: usize,
}

impl<'a> MemoryMap<'a> {
    /// Lays `layout` out, and puts where its symbols are into `symbols`.
    fn new(
        object: &'a ObjectFile,
        layout: &Layout<'a>,
        symbols: &mut HashMap<String, usize>,
    ) -> Self {
        let mut sections = vec![0; layout.sections.len()];
        let mut end = 0usize;
        let mut place = |contents, end: &mut usize| {
            for (section, start) in layout.sections.iter().zip(&mut sections) {
                if section.contents == contents {
                    *start = end.next_multiple_of(section.align);
                    *end = *start + section.size;
                }
            }
        };
        place(Contents::Code, &mut end);
        let defined: BTreeSet<&str> = layout
            .rodata
            .iter()
            .chain(&layout.globals)
            .map(|global| global.item.name.as_str())
            .chain(layout.functions.iter().map(|f| f.item.name.as_str()))
            .collect();
        let named = |kind: RelocKind| {
            let of_kind = object.relocations.iter().filter(move |r| r.kind == kind);
            of_kind.map(|r| r.symbol.as_str())
        };
        let called: BTreeSet<&str> = named(RelocKind::PLT32)
            .filter(|name| !defined.contains(name))
            .collect();
        let row = |names: BTreeSet<&'a str>, size: usize, end: &mut usize| {
            *end = end.next_multiple_of(size);
            let start = *end;
            *end += names.len() * size;
            let places = (start..).step_by(size);
            names.into_iter().zip(places).collect::<BTreeMap<_, _>>()
        };
        let jumps = row(called.clone(), JUMP_SIZE, &mut end);
        let constants = end.next_multiple_of(PAGE);
        end = constants;
        place(Contents::ReadOnly, &mut end);
        let looked_up = called.into_iter().chain(named(RelocKind::RexGotPcRelX));
        let table = row(looked_up.collect(), 8, &mut end);
        let variables = end.next_multiple_of(PAGE);
        end = variables;
        place(Contents::Writable, &mut end);

        for global in layout.rodata.iter().chain(&layout.globals) {
            let at = sections[global.section] + global.offset;
            symbols.insert(global.item.name.clone(), at);
        }
        for func in &layout.functions {
            let at = sections[func.section] + func.offset;
            symbols.insert(func.item.name.clone(), at);
        }
        Self {
            sections,
            jumps,
            table,
            constants,
            variables,
            // An empty object still is a mapping, and one of no bytes is an error.
            end: end.next_multiple_of(PAGE).max(PAGE),
        }
    }
}

/// Fills in the addresses.
struct Loader<'a, F> {
    object: &'a ObjectFile,
    map: &'a MemoryMap<'a>,
    symbols: &'a HashMap<String, usize>,
    outside: F,
    mapping: &'a mut Mapping,
}

impl<F: Fn(&str) -> Option<*const c_void>> Loader<'_, F> {
    /// The address of `at`, counted from the start of the mapping.
    fn address(&self, at: usize) -> i64 {
        (self.mapping.start.addr() + at) as i64
    }

    fn find(&self, name: &str) -> Result<i64, LoadError> {
        if let Some(&at) = self.symbols.get(name) {
            return Ok(self.address(at));
        }
        match (self.outside)(name) {
            Some(found) => Ok(found.addr() as i64),
            None if self.object.weak_references.contains(name) => Ok(0),
            None => Err(LoadError(format!("'{name}' is defined nowhere"))),
        }
    }

    /// Writes the table of addresses, and the jumps that go to them.
    fn fill_table(&mut self) -> Result<(), LoadError> {
        for (name, &at) in &self.map.table {
            let address = self.find(name)?;
            self.mapping.write(at, &address.to_le_bytes());
        }
        for (name, &at) in &self.map.jumps {
            // Counted from the end of the instruction, which is six bytes.
            let to = self.map.table[name] as i64 - (at as i64 + 6);
            let to = i32::try_from(to).map_err(|_| too_far(name))?;
            self.mapping.write(at, &[0xFF, 0x25]);
            self.mapping.write(at + 2, &to.to_le_bytes());
        }
        Ok(())
    }

    fn relocate_code(&mut self, layout: &Layout<'_>) -> Result<(), LoadError> {
        for reloc in &self.object.relocations {
            let behind = layout
                .functions
                .partition_point(|func| func.item.offset <= reloc.offset);
            let func = &layout.functions[behind - 1];
            let in_section = func.offset + reloc.offset - func.item.offset;
            self.relocate(reloc, self.map.sections[func.section] + in_section)?;
        }
        Ok(())
    }

    /// Fills in what `reloc` asks for at `at` (System V ABI, section 4.4.1).
    fn relocate(&mut self, reloc: &Reloc, at: usize) -> Result<(), LoadError> {
        let name = reloc.symbol.as_str();
        let here = self.address(at);
        let target = match reloc.kind {
            RelocKind::PLT32 => match self.map.jumps.get(name) {
                Some(&jump) => self.address(jump),
                None => self.find(name)?,
            },
            RelocKind::RexGotPcRelX => self.address(self.map.table[name]),
            _ => self.find(name)?,
        };
        let value = target + reloc.addend;
        let far = |_| too_far(name);
        match reloc.kind {
            RelocKind::PLT32 | RelocKind::PC32 | RelocKind::RexGotPcRelX => {
                let distance = i32::try_from(value - here).map_err(far)?;
                self.mapping.write(at, &distance.to_le_bytes());
            }
            RelocKind::Abs64 => self.mapping.write(at, &value.to_le_bytes()),
            RelocKind::Abs32S => {
                let value = i32::try_from(value).map_err(far)?;
                self.mapping.write(at, &value.to_le_bytes());
            }
            RelocKind::Abs32 => {
                let value = u32::try_from(value).map_err(far)?;
                self.mapping.write(at, &value.to_le_bytes());
            }
            RelocKind::TpOff32 | RelocKind::GotTpOff | RelocKind::TlsGd => {
                let why = format!("'{name}' is thread-local, which cannot be loaded");
                return Err(LoadError(why));
            }
        }
        Ok(())
    }

    /// Writes the addresses that constants and variables hold.
    fn relocate_data(&mut self, layout: &Layout<'_>) -> Result<(), LoadError> {
        for global in layout.rodata.iter().chain(&layout.globals) {
            let start = self.map.sections[global.section] + global.offset;
            for held in &global.item.addresses {
                let value = self.find(&held.symbol)? + held.addend;
                self.mapping
                    .write(start + held.offset, &value.to_le_bytes());
            }
        }
        Ok(())
    }
}

fn too_far(name: &str) -> LoadError {
    LoadError(format!(
        "'{name}' is out of an instruction's reach, and is to be addressed with SymbolModel::Got"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::{CompileOptions, compile_module, compile_module_with_globals};
    use crate::emit::object::{GlobalAddress, GlobalInfo};
    use crate::ir::builder::FunctionBuilder;
    use crate::ir::function::Function;
    use crate::ir::op::SymbolModel;
    use crate::ir::types::Type;

    type Unary = extern "C" fn(i64) -> i64;

    fn unary(code: &LoadedCode, name: &str) -> Unary {
        let address = code.address(name).expect("a function of the module");
        // SAFETY: every function these tests call takes a 64-bit integer and returns one.
        unsafe { std::mem::transmute(address) }
    }

    /// `name(x) = callee(x) + 1`.
    fn one_more_than(name: &str, callee: &str) -> Function {
        let mut b = FunctionBuilder::new(name, &[Type::I64], &[Type::I64]);
        let x = b.params()[0];
        let got = b.call(callee, &[x], &[Type::I64])[0];
        let one = b.const_i64(1);
        let sum = b.add(got, one);
        b.ret(Some(sum));
        b.finalize().expect("valid IR")
    }

    extern "C" fn thrice(x: i64) -> i64 {
        x * 3
    }

    fn here(name: &str) -> Option<*const c_void> {
        (name == "thrice").then_some(thrice as *const c_void)
    }

    #[test]
    fn calls_go_in_and_out_of_the_module() {
        let module = vec![one_more_than("f", "g"), one_more_than("g", "thrice")];
        let object = compile_module(module, &CompileOptions::o0()).unwrap();
        let code = LoadedCode::load(&object, here).unwrap();
        assert_eq!(unary(&code, "f")(5), 17);
        assert!(code.address("h").is_none());
    }

    /// `next(x)` adds `x` to a variable reached through a pointer in another, and returns it.
    #[test]
    fn variables_keep_their_values_and_hold_addresses() {
        let mut b = FunctionBuilder::new("next", &[Type::I64], &[Type::I64]);
        let x = b.params()[0];
        let holder = b.symbol_addr("holder", SymbolModel::Got);
        let total = b.load(holder, Type::I64);
        let old = b.load(total, Type::I64);
        let sum = b.add(old, x);
        b.store(total, sum);
        b.ret(Some(sum));
        let globals = vec![
            GlobalInfo {
                name: "holder".into(),
                size: 8,
                init: Some(vec![0; 8]),
                addresses: vec![GlobalAddress {
                    offset: 0,
                    symbol: "totals".into(),
                    addend: 8,
                }],
                ..Default::default()
            },
            GlobalInfo {
                name: "totals".into(),
                size: 16,
                init: Some([7i64, 100].map(i64::to_le_bytes).concat()),
                ..Default::default()
            },
        ];
        let module = vec![b.finalize().unwrap()];
        let opts = CompileOptions::o1();
        let object = compile_module_with_globals(module, &opts, globals, vec![]).unwrap();
        let code = LoadedCode::load(&object, in_process).unwrap();
        let next = unary(&code, "next");
        assert_eq!((next(1), next(20)), (101, 121));
    }

    #[test]
    fn what_cannot_be_loaded_is_refused() {
        let object = compile_module(vec![one_more_than("f", "absent")], &CompileOptions::o1());
        let mut object = object.unwrap();
        let why = LoadedCode::load(&object, here).err().unwrap();
        assert_eq!(why.to_string(), "'absent' is defined nowhere");
        object.weak_references.insert("absent".into());
        assert!(LoadedCode::load(&object, here).is_ok());
        object.globals.push(GlobalInfo {
            name: "own".into(),
            size: 4,
            thread_local: true,
            ..Default::default()
        });
        assert!(LoadedCode::load(&object, here).is_err());
    }

    #[test]
    fn an_empty_object_loads() {
        assert!(LoadedCode::load(&ObjectFile::default(), here).is_ok());
    }
}
