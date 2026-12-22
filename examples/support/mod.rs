//! What the examples share: link an object with `cc`, run it, return what it printed.
#![allow(dead_code)]

use std::path::Path;
use std::process::Command;

use blitzgen::emit::object::{GlobalInfo, ObjectFile};

/// Link `obj`, with `c_source` if there is any, run the program and return its output.
///
/// Pass `-- --asm` to an example to see the machine code too.
pub(crate) fn run(name: &str, obj: &ObjectFile, c_source: Option<&str>) -> String {
    let dir = std::env::temp_dir().join(format!("blitz-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create a temporary directory");
    let (object, program) = (dir.join("blitz.o"), dir.join("demo"));
    obj.write_to(&object).expect("write the object file");

    if std::env::args().any(|a| a == "--asm") {
        let args = ["-d", "-Mintel", "--no-show-raw-insn"];
        println!(
            "{}",
            output(Command::new("objdump").args(args).arg(&object))
        );
    }

    let mut cc = Command::new("cc");
    cc.arg("-O2").arg(&object).arg("-o").arg(&program);
    if let Some(source) = c_source {
        let path: &Path = &dir.join("main.c");
        std::fs::write(path, source).expect("write main.c");
        cc.arg(path);
    }
    output(&mut cc);
    let printed = output(&mut Command::new(&program));
    std::fs::remove_dir_all(&dir).ok();
    print!("{printed}");
    printed
}

/// A NUL-terminated string for the object's read-only data.
pub(crate) fn c_string(name: &str, text: &str) -> GlobalInfo {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    GlobalInfo {
        name: name.into(),
        size: bytes.len(),
        align: 1,
        init: Some(bytes),
    }
}

fn output(command: &mut Command) -> String {
    let out = command
        .output()
        .unwrap_or_else(|e| panic!("could not start {command:?}: {e}"));
    assert!(
        out.status.success(),
        "{command:?} failed with {}:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("the output is UTF-8")
}
