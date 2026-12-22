//! Disassembly through binutils' `objdump`, for the traces, `tinyc --emit-asm` and
//! the tests that read the emitted code.

use std::process::Command;

/// Disassembles x86-64 machine code. Returns `None` where `objdump` is missing or
/// fails.
pub fn objdump_disasm(bytes: &[u8]) -> Option<String> {
    // A temp file per thread AND per process. The thread id alone is unique only
    // within one process, and every `tinyc` run is single-threaded, so two
    // concurrent processes would share `ThreadId(1)` and disassemble whichever
    // one wrote the file last.
    let tid = std::thread::current().id();
    let pid = std::process::id();
    let tmp = std::env::temp_dir().join(format!("blitz_disasm_{pid}_{tid:?}.bin"));
    std::fs::write(&tmp, bytes).ok()?;
    let output = Command::new("objdump")
        .args(["-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel"])
        .arg(&tmp)
        .output();
    let _ = std::fs::remove_file(&tmp);
    let output = output.ok()?;
    if !output.status.success() {
        return None;
    }
    // objdump names its input file in a header line, so keeping it would make the
    // disassembly of one program depend on which process disassembled it. Two
    // runs of the same compiler over the same source must produce the same text:
    // that equality is what says a change to the compiler changed no output.
    // Every line keeps its terminator: a caller printing one function's
    // disassembly after another's must not run the two together.
    let text = String::from_utf8_lossy(&output.stdout);
    Some(
        text.lines()
            .filter(|line| !line.contains("file format binary"))
            .map(|line| format!("{line}\n"))
            .collect(),
    )
}
