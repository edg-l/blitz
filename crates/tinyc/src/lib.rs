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

use blitzgen::compile::OptLevel;
use blitzgen::ir::source::{Line, ModuleSource};
use codegen::{Codegen, Variables};

fn default_opts() -> blitzgen::compile::CompileOptions {
    blitzgen::compile::CompileOptions::o1()
}

/// Run the tinyc frontend: tokenize, parse, and generate IR.
fn frontend(src: &str, variables: Variables) -> Result<Codegen, TinyErr> {
    let tokens = lexer::tokenize(src)?;
    let program = parser::Parser::parse(tokens)?;
    Codegen::generate(program, variables)
}

/// Compile a TinyC source string to object file bytes.
pub fn compile_source(src: &str) -> Result<Vec<u8>, TinyErr> {
    compile_source_with_opts(src, &default_opts())
}

/// Compile a TinyC source string to object file bytes with custom options.
pub fn compile_source_with_opts(
    src: &str,
    opts: &blitzgen::compile::CompileOptions,
) -> Result<Vec<u8>, TinyErr> {
    Ok(compile_to_object_with_opts(src, opts)?.finalize())
}

/// Compile a TinyC source string and return the raw ObjectFile (for disassembly).
pub fn compile_to_object(src: &str) -> Result<blitzgen::emit::object::ObjectFile, TinyErr> {
    compile_to_object_with_opts(src, &default_opts())
}

/// Compile a TinyC source string and return the raw ObjectFile with custom options.
pub fn compile_to_object_with_opts(
    src: &str,
    opts: &blitzgen::compile::CompileOptions,
) -> Result<blitzgen::emit::object::ObjectFile, TinyErr> {
    backend(frontend(src, Variables::Undescribed)?, opts)
}

/// Compiles the text `src` of the file `name`, relative to `directory`, to an object that
/// debuggers can use. They are told of its variables at `-O0`.
pub fn compile_for_debugger(
    src: &str,
    directory: &str,
    name: &str,
    opts: &blitzgen::compile::CompileOptions,
) -> Result<blitzgen::emit::object::ObjectFile, TinyErr> {
    /// The code for C11 (DWARF 5, table 7.17).
    const DW_LANG_C11: u16 = 0x1d;
    let variables = match opts.opt_level {
        OptLevel::O0 => Variables::Described,
        OptLevel::O1 => Variables::Undescribed,
    };
    let mut cg = frontend(src, variables)?;
    let source = ModuleSource {
        directory: directory.to_string(),
        name: name.to_string(),
        language: DW_LANG_C11,
        types: std::mem::take(&mut cg.source_types),
        globals: std::mem::take(&mut cg.source_globals),
    };
    let mut object = backend(cg, opts)?;
    object.module_source = Some(source);
    Ok(object)
}

fn backend(
    cg: Codegen,
    opts: &blitzgen::compile::CompileOptions,
) -> Result<blitzgen::emit::object::ObjectFile, TinyErr> {
    // Assembly can call a function that nothing else here does.
    let opts = blitzgen::compile::CompileOptions {
        whole_program: opts.whole_program && cg.naked_functions.is_empty(),
        ..opts.clone()
    };
    let mut object =
        blitzgen::compile::compile_module_with_globals(cg.functions, &opts, cg.globals, cg.rodata)?;
    for naked in cg.naked_functions {
        let assembled =
            assembler::assemble(Some(&naked.name), &naked.text).map_err(|msg| TinyErr {
                line: naked.span.line,
                col: naked.span.col,
                msg,
            })?;
        let line = Line::new(naked.span.line);
        object.append_code(
            &naked.name,
            naked.placement,
            assembled.code,
            assembled.relocations,
            line,
        );
    }
    Ok(object)
}

/// Compile a TinyC source string to IR text.
pub fn compile_to_ir(src: &str) -> Result<String, TinyErr> {
    compile_to_ir_with_opts(src, &default_opts())
}

/// Compile a TinyC source string to IR text with custom options.
pub fn compile_to_ir_with_opts(
    src: &str,
    opts: &blitzgen::compile::CompileOptions,
) -> Result<String, TinyErr> {
    let cg = frontend(src, Variables::Undescribed)?;
    let ir = blitzgen::compile::compile_module_to_ir(cg.functions, opts)?;
    Ok(ir)
}

#[cfg(test)]
mod tests;
