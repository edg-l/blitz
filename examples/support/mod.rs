//! What the examples share: link an object with `cc`, run it, return what it printed.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use blitzgen::emit::object::{GlobalInfo, ObjectFile};
use blitzgen::ir::function::Placement;

/// Link `obj`, with `c_source` if there is any, run the program and return its output.
///
/// Pass `-- --asm` to an example to see the machine code too.
pub(crate) fn run(name: &str, obj: &ObjectFile, c_source: Option<&str>) -> String {
    let dir = write_object(name, obj);
    let (object, program) = (dir.join("blitz.o"), dir.join("demo"));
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

/// Link `obj` with the assembly in `boot`, which has a `start`, run the result in QEMU as
/// a kernel and return what it wrote to the serial port. It ends by writing 0 to port 0xF4.
pub(crate) fn boot(name: &str, obj: &ObjectFile, boot: &str) -> String {
    let dir = write_object(name, obj);
    let (source, image) = (dir.join("boot.s"), dir.join("kernel"));
    std::fs::write(&source, boot).expect("write boot.s");
    let mut cc = Command::new("cc");
    cc.args(["-static", "-nostdlib", "-no-pie", "-Wl,--build-id=none"])
        .args(["-Wl,-e,start", "-Wl,-Ttext-segment=0x200000"])
        .args([&source, &dir.join("blitz.o")])
        .arg("-o")
        .arg(&image);
    output(&mut cc);

    let mut qemu = Command::new("timeout");
    qemu.args([
        "-k",
        "2",
        "30",
        "qemu-system-x86_64",
        "-accel",
        "tcg",
        "-no-reboot",
    ])
    .args(["-display", "none", "-serial", "stdio"])
    .args(["-device", "isa-debug-exit,iobase=0xf4,iosize=4"])
    .arg("-kernel")
    .arg(&image);
    let out = qemu.output().expect("start QEMU");
    let printed = String::from_utf8_lossy(&out.stdout).into_owned();
    // The device ends QEMU with twice what was written, plus one.
    assert_eq!(out.status.code(), Some(1), "the kernel printed {printed:?}");
    std::fs::remove_dir_all(&dir).ok();
    print!("{printed}");
    printed
}

/// Write `obj` to `blitz.o` in a new directory, and show its code if asked to.
fn write_object(name: &str, obj: &ObjectFile) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("blitz-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create a temporary directory");
    let object = dir.join("blitz.o");
    obj.write_to(&object).expect("write the object file");
    if std::env::args().any(|a| a == "--asm") {
        let args = ["-d", "-Mintel", "--no-show-raw-insn"];
        println!(
            "{}",
            output(Command::new("objdump").args(args).arg(&object))
        );
    }
    dir
}

/// A NUL-terminated string for the object's read-only data.
pub(crate) fn c_string(name: &str, text: &str) -> GlobalInfo {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    GlobalInfo {
        name: name.into(),
        size: bytes.len(),
        placement: Placement::default(),
        thread_local: false,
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
