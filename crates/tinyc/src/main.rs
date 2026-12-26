// Usage: tinyc <input.c> [input2.c ...] [-o <output>] [-c] [-g] [--emit-ir] [--emit-asm]
//        [-O0] [-O1] [-fPIC] [-shared]
//        tinyc [options] -run <input.c> [arguments of the program]
// Compiles one or more .c files to a native executable via Blitz backend + ld/cc linker.
//
// The optimization level is the whole pipeline configuration. To deviate from one
// while debugging, set BLITZ_PASSES to signed deltas -- `BLITZ_PASSES=-licm`,
// `BLITZ_PASSES=+inlining` -- beside BLITZ_DEBUG and BLITZ_VERIFY.

use blitzgen::compile::CompileOptions;
use blitzgen::emit::jit::{LoadedCode, in_process};
use blitzgen::x86::features::CpuFeatures;
use std::error::Error;
use std::ffi::{CString, c_char, c_int};
use std::io::Write;
use std::mem;
use std::path::{Path, PathBuf};
use std::process::exit;
use std::ptr;
use tinyc::Options;
use tinyc::error::TinyErr;
use tinyc::link::Output;

#[link(name = "m")]
unsafe extern "C" {
    fn sincos(angle: f64, sin: *mut f64, cos: *mut f64);
}

/// Has the mathematics library loaded with this process, where a program run from memory finds
/// its functions.
#[used]
static MATHEMATICS: unsafe extern "C" fn(f64, *mut f64, *mut f64) = sincos;

enum Mode {
    Compile,
    CompileOnly,
    EmitIr,
    EmitAsm,
    /// Load it and call its `main`.
    Run,
}

fn usage() -> ! {
    eprintln!(
        "Usage: tinyc <input.c> [input2.c ...] [-o <output>] [-c] [-g] [--emit-ir] [--emit-asm]"
    );
    eprintln!("       [-O0] [-O1] [-fPIC] [-shared] [-mno-red-zone] [-mno-sse]");
    eprintln!(
        "       [-march=x86-64|x86-64-v2|x86-64-v3|native] [-m[no-]popcnt|lzcnt|bmi|bmi2|sse4.1|avx2]"
    );
    eprintln!("       [-run]: run it from memory, with the arguments behind the input");
    eprintln!();
    eprintln!("Pass set: -O0 and -O1 configure it. To deviate while debugging, set");
    eprintln!("  BLITZ_PASSES=-licm  |  BLITZ_PASSES=+inlining,-dse   (signed deltas)");
    eprintln!("  known: licm, dce, store-forwarding, dse, phi-removal, inlining, peephole");
    exit(1);
}

/// The command line. What it says of the target and the level is in `opts`.
struct Args {
    inputs: Vec<String>,
    output: String,
    mode: Mode,
    debug: bool,
    /// What the linker makes.
    makes: Output,
    opts: Options,
}

/// Takes `-march=`, `-m` and `-mno-` of what a processor has into `cpu`. Returns whether `arg`
/// is one of them.
fn cpu_flag(arg: &str, cpu: &mut CpuFeatures) -> bool {
    if let Some(level) = arg.strip_prefix("-march=") {
        *cpu = CpuFeatures::of_level(level).unwrap_or_else(|| {
            eprintln!("tinyc: unknown processor '{level}'");
            exit(1);
        });
        return true;
    }
    let Some(name) = arg.strip_prefix("-m") else {
        return false;
    };
    let (name, on) = match name.strip_prefix("no-") {
        Some(name) => (name, false),
        None => (name, true),
    };
    cpu.switch(name).map(|switch| *switch = on).is_some()
}

fn parse_args() -> Args {
    let mut inputs = Vec::new();
    let mut output = "a.out".to_string();
    let mut mode = Mode::Compile;
    let mut compile_only = false;
    let mut debug = false;
    let mut pic = false;
    let mut makes = Output::Program;
    let mut opts = CompileOptions::o1();
    let mut cpu = CpuFeatures::BASELINE;
    let mut without: Vec<fn(&mut CompileOptions)> = Vec::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--emit-ir" => mode = Mode::EmitIr,
            "--emit-asm" => mode = Mode::EmitAsm,
            "-O0" => opts = CompileOptions::o0(),
            "-O1" => opts = CompileOptions::o1(),
            "-g" => debug = true,
            "-fPIC" | "-fpic" => pic = true,
            "-shared" => makes = Output::Library,
            "-mno-red-zone" => without.push(|opts| opts.red_zone = false),
            "-mno-sse" => without.push(|opts| opts.sse = false),
            "-c" => compile_only = true,
            // What is outside can be anywhere.
            "-run" => (mode, pic) = (Mode::Run, true),
            "-o" => {
                output = args.next().unwrap_or_else(|| {
                    eprintln!("tinyc: -o requires an argument");
                    exit(1);
                });
            }
            _ if cpu_flag(&arg, &mut cpu) => {}
            _ => inputs.push(arg),
        }
        if matches!(mode, Mode::Run) && !inputs.is_empty() {
            inputs.extend(args.by_ref());
        }
    }
    // Behind the level, wherever that was on the command line.
    for change in without {
        change(&mut opts);
    }
    opts.cpu = cpu;
    if compile_only {
        mode = Mode::CompileOnly;
    }
    Args {
        inputs,
        output,
        mode,
        debug,
        makes,
        opts: Options { backend: opts, pic },
    }
}

fn main() {
    blitzgen::trace::init_tracing();
    let Args {
        inputs: input_paths,
        output: output_path,
        mode,
        debug,
        makes,
        mut opts,
    } = parse_args();
    let compile_only = matches!(mode, Mode::CompileOnly);
    let is_run = matches!(mode, Mode::Run);
    if let Err(e) = opts.backend.apply_pass_overrides() {
        eprintln!("tinyc: {e}");
        exit(1);
    }

    if input_paths.is_empty() {
        usage();
    }

    // Each input file is compiled on its own and the objects are linked
    // afterwards, so a module is the whole program only when it is the only
    // one and this run produces the executable. Under `-c`, or beside a second
    // input, an unreferenced definition here may be what another object needs.
    opts.backend.whole_program =
        !compile_only && (input_paths.len() == 1 || is_run) && makes == Output::Program;

    // Validate flag combinations
    if matches!(mode, Mode::EmitIr | Mode::EmitAsm) && input_paths.len() > 1 {
        eprintln!("tinyc: --emit-ir/--emit-asm only supported with a single input file");
        exit(1);
    }

    if compile_only && output_path != "a.out" && input_paths.len() > 1 {
        eprintln!("tinyc: -o with -c and multiple input files is ambiguous");
        exit(1);
    }

    match mode {
        Mode::EmitIr => {
            let input = &input_paths[0];
            let src = read_source(input);
            let ir = tinyc::compile_to_ir_with_opts(&src, &opts).unwrap_or_else(|e| {
                eprintln!("tinyc: {}: {}", input, e);
                exit(1);
            });
            print!("{}", ir);
        }
        Mode::EmitAsm => {
            let input = &input_paths[0];
            let src = read_source(input);
            let obj = tinyc::compile_file(&src, &opts).unwrap_or_else(|e| {
                eprintln!("tinyc: {}: {}", input, e);
                exit(1);
            });
            for fi in &obj.functions {
                println!("# {}", fi.name);
                let code = &obj.code[fi.offset..fi.offset + fi.size];
                match blitzgen::disasm::objdump_disasm(code) {
                    Some(disasm) => print!("{}", disasm),
                    None => {
                        eprintln!("tinyc: objdump not found, cannot disassemble");
                        exit(1);
                    }
                }
            }
        }
        Mode::CompileOnly => {
            for input in &input_paths {
                let src = read_source(input);
                let obj_bytes = compile_file(&src, input, &opts, debug).unwrap_or_else(|e| {
                    eprintln!("tinyc: {}: {}", input, e);
                    exit(1);
                });
                // Determine output path: use -o if given (single file), else derive from input
                let dest = if output_path != "a.out" {
                    PathBuf::from(&output_path)
                } else {
                    derive_obj_path(input)
                };
                write_file(&dest, &obj_bytes, input);
            }
        }
        Mode::Run => {
            let input = &input_paths[0];
            let src = read_source(input);
            let status = run(&src, &input_paths, &opts).unwrap_or_else(|e| {
                eprintln!("tinyc: {input}: {e}");
                exit(1);
            });
            exit(status);
        }
        Mode::Compile => {
            let pid = std::process::id();
            let tmp_dir = std::env::temp_dir();
            let mut tmp_objs: Vec<PathBuf> = Vec::new();

            // Compile each input to a temp object file
            for (idx, input) in input_paths.iter().enumerate() {
                let src = read_source(input);
                let obj_bytes = compile_file(&src, input, &opts, debug).unwrap_or_else(|e| {
                    cleanup(&tmp_objs);
                    eprintln!("tinyc: {}: {}", input, e);
                    exit(1);
                });
                let tmp_obj = tmp_dir.join(format!("tinyc_{pid}_{idx}.o"));
                write_file(&tmp_obj, &obj_bytes, input);
                tmp_objs.push(tmp_obj);
            }

            // Link all object files into the output executable
            let output = Path::new(&output_path);
            if let Err(e) = tinyc::link::link(&tmp_objs, output, makes) {
                cleanup(&tmp_objs);
                eprintln!("tinyc: {}", e);
                exit(1);
            }

            cleanup(&tmp_objs);
        }
    }
}

/// Compiles `src`, loads it and returns what its `main` does when it is given `args`.
fn run(src: &str, args: &[String], opts: &Options) -> Result<i32, Box<dyn Error>> {
    type Main = extern "C" fn(c_int, *const *const c_char) -> c_int;
    let code = LoadedCode::load(&tinyc::compile_file(src, opts)?, in_process)?;
    let main = code.address("main").ok_or("there is no 'main'")?;
    let args: Result<Vec<CString>, _> = args.iter().cloned().map(CString::new).collect();
    let args = args?;
    let mut pointers: Vec<*const c_char> = args.iter().map(|arg| arg.as_ptr()).collect();
    pointers.push(ptr::null());
    // SAFETY: C calls `main` this way whether or not it names its parameters, and the code stays
    // loaded until it returns.
    let main: Main = unsafe { mem::transmute(main) };
    let status = main(args.len() as c_int, pointers.as_ptr());
    // What it gave to `atexit` runs after this.
    mem::forget(code);
    Ok(status)
}

/// Compiles the text `src` of the file `input` to an object file, which names that file
/// when `debug` is set.
fn compile_file(src: &str, input: &str, opts: &Options, debug: bool) -> Result<Vec<u8>, TinyErr> {
    let object = if debug {
        let directory = std::env::current_dir().unwrap_or_default();
        tinyc::compile_for_debugger(src, &directory.to_string_lossy(), input, opts)?
    } else {
        tinyc::compile_file(src, opts)?
    };
    Ok(object.finalize())
}

fn read_source(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("tinyc: cannot read '{}': {}", path, e);
        exit(1);
    })
}

/// Derive a .o output path from a .c input path: `foo.c` -> `foo.o`.
fn derive_obj_path(input: &str) -> PathBuf {
    let p = Path::new(input);
    let stem = p.file_stem().unwrap_or_else(|| std::ffi::OsStr::new(input));
    let mut out = p.with_file_name(stem);
    out.set_extension("o");
    out
}

fn write_file(dest: &Path, bytes: &[u8], input: &str) {
    let mut f = std::fs::File::create(dest).unwrap_or_else(|e| {
        eprintln!(
            "tinyc: {}: cannot create output file '{}': {}",
            input,
            dest.display(),
            e
        );
        exit(1);
    });
    f.write_all(bytes).unwrap_or_else(|e| {
        eprintln!(
            "tinyc: {}: cannot write output file '{}': {}",
            input,
            dest.display(),
            e
        );
        exit(1);
    });
}

fn cleanup(paths: &[PathBuf]) {
    for p in paths {
        let _ = std::fs::remove_file(p);
    }
}
