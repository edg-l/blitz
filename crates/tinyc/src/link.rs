//! Linker abstraction: tries `ld` directly, falls back to `cc`.
//!
//! Direct `ld` invocation avoids requiring a full C compiler toolchain.
//! CRT object paths and dynamic linker are auto-detected from standard
//! locations on Linux x86-64.

use std::path::{Path, PathBuf};
use std::process::Command;

/// What to link objects into.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Output {
    Program,
    /// A shared library, which `cc` links.
    Library,
}

/// Link one or more object files into `output`.
///
/// Tries direct `ld` first (finding CRT objects automatically).
/// Falls back to `cc` if CRT objects are not found or `ld` fails.
pub fn link(obj_paths: &[PathBuf], output_path: &Path, output: Output) -> Result<(), String> {
    if output == Output::Program
        && let Some(crt) = find_crt_paths()
    {
        let mut cmd = Command::new("ld");
        // The index a running program finds its own unwind tables by.
        cmd.arg("--eh-frame-hdr")
            .arg("-dynamic-linker")
            .arg(&crt.dynamic_linker)
            .arg(&crt.crt1)
            .arg(&crt.crti);
        for obj in obj_paths {
            cmd.arg(obj);
        }
        // The mathematics library, where the program calls any of it.
        cmd.args(["--as-needed", "-lm", "--no-as-needed"]);
        cmd.arg("-lc").args(find_libgcc());
        cmd.arg(&crt.crtn).arg("-o").arg(output_path);

        match cmd.status() {
            Ok(s) if s.success() => return Ok(()),
            Ok(s) => {
                // ld found but failed; fall through to cc
                eprintln!(
                    "tinyc: ld returned {} -- falling back to cc",
                    s.code().unwrap_or(-1)
                );
            }
            Err(_) => {
                // ld not found; fall through to cc
            }
        }
    }

    link_with_cc(obj_paths, output_path, output)
}

fn link_with_cc(obj_paths: &[PathBuf], output_path: &Path, output: Output) -> Result<(), String> {
    let mut cmd = Command::new("cc");
    cmd.arg(match output {
        // The code reaches symbols by distances fixed at link time.
        Output::Program => "-no-pie",
        Output::Library => "-shared",
    });
    for obj in obj_paths {
        cmd.arg(obj);
    }
    cmd.args(["-Wl,--as-needed", "-lm"]);
    cmd.arg("-o").arg(output_path);

    let status = cmd.status().map_err(|e| format!("cannot run cc: {e}"))?;

    if status.success() {
        Ok(())
    } else {
        Err("linker failed".to_string())
    }
}

/// The library with the functions that 128-bit division and its conversions call. Without it only
/// the programs that use them fail to link here.
fn find_libgcc() -> Option<PathBuf> {
    let targets = [
        "x86_64-linux-gnu",
        "x86_64-pc-linux-gnu",
        "x86_64-redhat-linux",
    ];
    targets
        .iter()
        .filter_map(|target| Path::new("/usr/lib/gcc").join(target).read_dir().ok())
        .flatten()
        .filter_map(|version| Some(version.ok()?.path().join("libgcc.a")))
        .find(|library| library.exists())
}

struct CrtPaths {
    crt1: PathBuf,
    crti: PathBuf,
    crtn: PathBuf,
    dynamic_linker: PathBuf,
}

fn find_crt_paths() -> Option<CrtPaths> {
    let search_dirs = [
        Path::new("/usr/lib64"),
        Path::new("/usr/lib/x86_64-linux-gnu"), // Debian/Ubuntu
        Path::new("/usr/lib"),
    ];

    let dynamic_linker_candidates = [
        Path::new("/lib64/ld-linux-x86-64.so.2"),
        Path::new("/usr/lib64/ld-linux-x86-64.so.2"),
        Path::new("/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"), // Debian/Ubuntu
    ];

    let mut crt1 = None;
    let mut crti = None;
    let mut crtn = None;

    for dir in &search_dirs {
        let c1 = dir.join("crt1.o");
        let ci = dir.join("crti.o");
        let cn = dir.join("crtn.o");
        if c1.exists() && ci.exists() && cn.exists() {
            crt1 = Some(c1);
            crti = Some(ci);
            crtn = Some(cn);
            break;
        }
    }

    let dynamic_linker = dynamic_linker_candidates
        .iter()
        .find(|p| p.exists())
        .map(|p| p.to_path_buf());

    match (crt1, crti, crtn, dynamic_linker) {
        (Some(crt1), Some(crti), Some(crtn), Some(dl)) => Some(CrtPaths {
            crt1,
            crti,
            crtn,
            dynamic_linker: dl,
        }),
        _ => None,
    }
}
