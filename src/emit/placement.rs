//! Which section of the object file each function and global goes to, and where in it.

use super::align::FETCH_LINE;
use super::object::{FunctionInfo, GlobalInfo};
use crate::ir::function::Placement;

/// The alignment `placement` asks for, or `least` when that is more.
///
/// # Panics
///
/// When it is not a power of two.
fn alignment(placement: &Placement, least: usize) -> usize {
    let align = placement.align.max(least);
    assert!(align.is_power_of_two(), "an alignment of {align}");
    align
}

/// What a section holds. Sections of the same name that hold different things stay apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Contents {
    Code,
    ReadOnly,
    Writable,
    /// What each thread's copy of the thread-local variables starts out as.
    ThreadLocal,
}

/// A section, filled.
pub(super) struct PlacedSection<'a> {
    pub(super) name: &'a str,
    pub(super) contents: Contents,
    pub(super) align: usize,
    pub(super) size: usize,
    /// None when nothing in it has initial bytes. The file then has only its size.
    pub(super) bytes: Option<Vec<u8>>,
}

impl PlacedSection<'_> {
    /// Makes room for `size` bytes and returns where they go.
    fn reserve(&mut self, align: usize, size: usize) -> usize {
        let offset = self.size.next_multiple_of(align);
        self.align = self.align.max(align);
        self.size = offset + size;
        offset
    }

    /// Writes `bytes` at `offset`, behind `padding` up to there.
    fn write(&mut self, offset: usize, bytes: &[u8], padding: u8) {
        let content = self.bytes.get_or_insert_default();
        content.resize(offset, padding);
        content.extend(bytes);
    }
}

/// A function or a global in its section, which it names by its index.
pub(super) struct Placed<'a, T> {
    pub(super) item: &'a T,
    pub(super) section: usize,
    pub(super) offset: usize,
}

/// Every section that holds code or data, and where everything is.
pub(super) struct Layout<'a> {
    pub(super) sections: Vec<PlacedSection<'a>>,
    pub(super) functions: Vec<Placed<'a, FunctionInfo>>,
    pub(super) rodata: Vec<Placed<'a, GlobalInfo>>,
    pub(super) globals: Vec<Placed<'a, GlobalInfo>>,
}

impl<'a> Layout<'a> {
    /// The section of all code that asks for no other. It is there even when empty.
    pub(super) const TEXT: usize = 0;

    pub(super) fn new(
        code: &[u8],
        functions: &'a [FunctionInfo],
        rodata: &'a [GlobalInfo],
        globals: &'a [GlobalInfo],
    ) -> Self {
        let mut layout = Layout {
            sections: Vec::new(),
            functions: Vec::new(),
            rodata: Vec::new(),
            globals: Vec::new(),
        };
        layout.section(".text", Contents::Code);
        layout.sections[Self::TEXT].align = FETCH_LINE;
        for func in functions {
            let body = &code[func.offset..func.offset + func.size];
            let placed = layout.function(func, body);
            layout.functions.push(placed);
        }
        for global in rodata {
            // Addresses are written when a program that can be loaded anywhere starts, and
            // the linker makes this section read-only after that.
            let placed = if global.addresses.is_empty() {
                layout.global(global, Contents::ReadOnly, ".rodata")
            } else {
                layout.global(global, Contents::Writable, ".data.rel.ro")
            };
            layout.rodata.push(placed);
        }
        // `.data` comes before `.bss`, which takes no room in a program's file when it is last.
        for (contents, usual, thread_local, initialized) in [
            (Contents::ThreadLocal, ".tdata", true, true),
            (Contents::ThreadLocal, ".tbss", true, false),
            (Contents::Writable, ".data", false, true),
            (Contents::Writable, ".bss", false, false),
        ] {
            for global in globals {
                if (global.thread_local, global.init.is_some()) == (thread_local, initialized) {
                    let placed = layout.global(global, contents, usual);
                    layout.globals.push(placed);
                }
            }
        }
        for section in &mut layout.sections {
            if let Some(bytes) = &mut section.bytes {
                bytes.resize(section.size, 0);
            }
        }
        layout
    }

    /// The section of that name and contents, which is added when there is none.
    fn section(&mut self, name: &'a str, contents: Contents) -> usize {
        let same = |s: &PlacedSection| s.name == name && s.contents == contents;
        if let Some(known) = self.sections.iter().position(same) {
            return known;
        }
        self.sections.push(PlacedSection {
            name,
            contents,
            align: 1,
            size: 0,
            bytes: None,
        });
        self.sections.len() - 1
    }

    /// Every function starts on a `FETCH_LINE` boundary, which loop placement counts from
    /// (`emit::align`). How far a loop is from one is then up to its function, and not to
    /// the length of everything in front of it. `docs/MEASURED.md` has what that is worth.
    fn function(&mut self, func: &'a FunctionInfo, body: &[u8]) -> Placed<'a, FunctionInfo> {
        const NOP: u8 = 0x90;
        let name = func.placement.section.as_deref().unwrap_or(".text");
        let index = self.section(name, Contents::Code);
        let section = &mut self.sections[index];
        let offset = section.reserve(alignment(&func.placement, FETCH_LINE), body.len());
        section.write(offset, body, NOP);
        Placed {
            item: func,
            section: index,
            offset,
        }
    }

    /// Zeros follow the initial bytes when there are fewer than the global's size.
    fn global(
        &mut self,
        global: &'a GlobalInfo,
        contents: Contents,
        usual: &'a str,
    ) -> Placed<'a, GlobalInfo> {
        let name = global.placement.section.as_deref().unwrap_or(usual);
        let index = self.section(name, contents);
        let section = &mut self.sections[index];
        let offset = section.reserve(alignment(&global.placement, 1), global.size);
        if let Some(init) = &global.init {
            section.write(offset, init, 0);
        }
        Placed {
            item: global,
            section: index,
            offset,
        }
    }

    /// The sections that hold code, by index.
    pub(super) fn code_sections(&self) -> impl Iterator<Item = (usize, &PlacedSection<'a>)> {
        let code = |(_, section): &(usize, &PlacedSection)| section.contents == Contents::Code;
        self.sections.iter().enumerate().filter(code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::lines::SourceMap;
    use crate::ir::function::Linkage;

    fn function(name: &str, offset: usize, size: usize, placement: Placement) -> FunctionInfo {
        FunctionInfo {
            name: name.into(),
            offset,
            size,
            linkage: Linkage::default(),
            placement,
            unwind: None,
            source: SourceMap::default(),
        }
    }

    fn global(name: &str, size: usize, align: usize, init: Option<&[u8]>) -> GlobalInfo {
        GlobalInfo {
            name: name.into(),
            size,
            placement: Placement::aligned(align),
            init: init.map(<[u8]>::to_vec),
            ..Default::default()
        }
    }

    /// With this, where code is within its function says where it is in a cache line, and
    /// a change to one function does not re-time the loops of another.
    #[test]
    fn a_function_starts_on_a_fetch_line_whatever_precedes_it() {
        for size in [1, 63, 64, 65] {
            let code = vec![0xC3; size + 2];
            let functions = [
                function("first", 0, size, Placement::default()),
                function("second", size, 1, Placement::default()),
                function("third", size + 1, 1, Placement::aligned(256)),
            ];
            let layout = Layout::new(&code, &functions, &[], &[]);
            let offsets: Vec<_> = layout.functions.iter().map(|f| f.offset).collect();
            assert_eq!(offsets, [0, size.next_multiple_of(FETCH_LINE), 256]);
            let text = &layout.sections[Layout::TEXT];
            assert_eq!((text.align, text.size), (256, 257));
            let bytes = text.bytes.as_ref().expect("code");
            assert_eq!(
                (bytes[size - 1], bytes[size + 1 + 64], bytes[256]),
                (0xC3, 0x90, 0xC3)
            );
        }
    }

    #[test]
    fn a_section_is_padded_between_and_behind_its_globals() {
        let globals = [
            global("a", 1, 1, Some(&[1])),
            global("b", 8, 4, Some(&[2, 3])),
            global("c", 16, 32, None),
        ];
        let layout = Layout::new(&[], &[], &[], &globals);
        let [_, data, bss] = &layout.sections[..] else {
            panic!("{} sections", layout.sections.len());
        };
        assert_eq!((data.name, data.align), (".data", 4));
        let bytes = [1, 0, 0, 0, 2, 3, 0, 0, 0, 0, 0, 0];
        assert_eq!(data.bytes.as_deref(), Some(&bytes[..]));
        assert_eq!((bss.name, bss.align, bss.size), (".bss", 32, 16));
        assert_eq!(bss.bytes, None);
    }

    #[test]
    fn a_name_is_shared_by_what_is_alike() {
        let named = |mut global: GlobalInfo| {
            global.placement.section = Some("own".into());
            global
        };
        let constants = [named(global("k", 4, 4, Some(&[9; 4])))];
        let globals = [
            named(global("zero", 4, 4, None)),
            named(global("set", 4, 4, Some(&[7; 4]))),
        ];
        let layout = Layout::new(&[], &[], &constants, &globals);
        let own: Vec<_> = layout.sections[1..]
            .iter()
            .map(|s| (s.name, s.size))
            .collect();
        assert_eq!(own, [("own", 4), ("own", 8)]);
        let offsets: Vec<_> = layout
            .globals
            .iter()
            .map(|g| (&*g.item.name, g.offset))
            .collect();
        assert_eq!(offsets, [("set", 0), ("zero", 4)]);
        assert_eq!(layout.sections[2].bytes.as_ref().map(Vec::len), Some(8));
    }

    #[test]
    #[should_panic(expected = "an alignment of 24")]
    fn an_alignment_is_a_power_of_two() {
        Layout::new(&[], &[], &[], &[global("a", 1, 24, None)]);
    }
}
