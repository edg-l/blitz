mod addr_analysis;
pub mod asm;
mod assembler;
pub mod ast;
pub mod codegen;
mod constant;
pub mod error;
pub mod initializer;
pub mod layout;
pub mod lexer;
pub mod link;
pub mod parser;
mod typing;

pub use error::TinyErr;

use blitzgen::compile::{CompileOptions, OptLevel};
use blitzgen::ir::function::Linkage;
use blitzgen::ir::source::{Line, ModuleSource};
use codegen::{Codegen, Target, Variables};

/// How to compile a file.
#[derive(Clone)]
pub struct Options {
    pub backend: CompileOptions,
    /// The code can be in a shared library.
    pub pic: bool,
}

impl From<CompileOptions> for Options {
    fn from(backend: CompileOptions) -> Self {
        Options {
            backend,
            pic: false,
        }
    }
}

fn default_opts() -> CompileOptions {
    CompileOptions::o1()
}

/// Run the tinyc frontend: tokenize, parse, and generate IR.
fn frontend(src: &str, variables: Variables, opts: &Options) -> Result<Codegen, TinyErr> {
    let tokens = lexer::tokenize(src)?;
    let program = parser::Parser::parse(tokens)?;
    let target = Target {
        sse: opts.backend.sse,
        pic: opts.pic,
    };
    Codegen::generate(program, variables, target)
}

/// Compile a TinyC source string to object file bytes.
pub fn compile_source(src: &str) -> Result<Vec<u8>, TinyErr> {
    compile_source_with_opts(src, &default_opts())
}

/// Compile a TinyC source string to object file bytes with custom options.
pub fn compile_source_with_opts(src: &str, opts: &CompileOptions) -> Result<Vec<u8>, TinyErr> {
    Ok(compile_to_object_with_opts(src, opts)?.finalize())
}

/// Compile a TinyC source string and return the raw ObjectFile (for disassembly).
pub fn compile_to_object(src: &str) -> Result<blitzgen::emit::object::ObjectFile, TinyErr> {
    compile_to_object_with_opts(src, &default_opts())
}

/// Compile a TinyC source string and return the raw ObjectFile with custom options.
pub fn compile_to_object_with_opts(
    src: &str,
    opts: &CompileOptions,
) -> Result<blitzgen::emit::object::ObjectFile, TinyErr> {
    compile_file(src, &opts.clone().into())
}

/// Compiles the text of a file to an object.
pub fn compile_file(
    src: &str,
    opts: &Options,
) -> Result<blitzgen::emit::object::ObjectFile, TinyErr> {
    backend(frontend(src, Variables::Undescribed, opts)?, &opts.backend)
}

/// Compiles the text `src` of the file `name`, relative to `directory`, to an object that
/// debuggers can use. They are told of its variables at `-O0`.
pub fn compile_for_debugger(
    src: &str,
    directory: &str,
    name: &str,
    opts: &Options,
) -> Result<blitzgen::emit::object::ObjectFile, TinyErr> {
    /// The code for C11 (DWARF 5, table 7.17).
    const DW_LANG_C11: u16 = 0x1d;
    let variables = match opts.backend.opt_level {
        OptLevel::O0 => Variables::Described,
        OptLevel::O1 => Variables::Undescribed,
    };
    let mut cg = frontend(src, variables, opts)?;
    let source = ModuleSource {
        directory: directory.to_string(),
        name: name.to_string(),
        language: DW_LANG_C11,
        types: std::mem::take(&mut cg.source_types),
        globals: std::mem::take(&mut cg.source_globals),
    };
    let mut object = backend(cg, &opts.backend)?;
    object.module_source = Some(source);
    Ok(object)
}

fn backend(
    cg: Codegen,
    opts: &CompileOptions,
) -> Result<blitzgen::emit::object::ObjectFile, TinyErr> {
    let weak = cg.weak;
    let mut functions = cg.functions;
    let mut assembled = Vec::new();
    for naked in cg.naked_functions {
        let code = assembler::assemble(Some(&naked.name), &naked.text).map_err(|msg| TinyErr {
            line: naked.span.line,
            col: naked.span.col,
            msg,
        })?;
        // The backend does not see what the assembly leads to, which this keeps.
        for func in &mut functions {
            if code
                .relocations
                .iter()
                .any(|reloc| reloc.symbol == func.name)
            {
                func.linkage = Linkage::Global;
            }
        }
        assembled.push((naked, code));
    }
    let opts = CompileOptions {
        whole_program: opts.whole_program && assembled.is_empty(),
        ..opts.clone()
    };
    let mut object =
        blitzgen::compile::compile_module_with_globals(functions, &opts, cg.globals, cg.rodata)?;
    for (naked, code) in assembled {
        object.append_code(
            &naked.name,
            naked.linkage,
            naked.placement,
            code.code,
            code.relocations,
            Line::new(naked.span.line),
        );
    }
    object.weak_references.extend(weak);
    Ok(object)
}

/// Compile a TinyC source string to IR text.
pub fn compile_to_ir(src: &str) -> Result<String, TinyErr> {
    compile_to_ir_with_opts(src, &default_opts().into())
}

/// Compile a TinyC source string to IR text with custom options.
pub fn compile_to_ir_with_opts(src: &str, opts: &Options) -> Result<String, TinyErr> {
    let cg = frontend(src, Variables::Undescribed, opts)?;
    let ir = blitzgen::compile::compile_module_to_ir(cg.functions, &opts.backend)?;
    Ok(ir)
}

#[cfg(test)]
mod tests;
