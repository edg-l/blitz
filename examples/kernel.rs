//! A kernel: no libc and no operating system, only a serial port to print to.
//!
//! cargo run --example kernel
//!
//! It boots in QEMU (`qemu-system-x86_64`) and prints a triangle. The assembly takes the
//! processor to 64-bit mode and calls `kernel`, which blitz compiled.
//!
//! A kernel has two needs of its compiler. The options turn off SSE, which nothing has
//! turned on yet, and the red zone, which the first interrupt would overwrite.

use std::process::Command;

use blitzgen::compile::{CompileOptions, compile_module_with_globals};
use blitzgen::ir::builder::FunctionBuilder;
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::function::{Function, Placement};
use blitzgen::ir::source::Line;
use blitzgen::ir::types::Type;

mod support;

const BOOT: &str = r#"
    # Has QEMU start at `start`, in 32-bit mode without paging (the PVH protocol).
    .section .note, "a", @note
    .long 4, 4, 18
    .asciz "Xen"
    .long start

    .bss
    .balign 4096
top:    .skip 4096
middle: .skip 4096
bottom: .skip 4096
    .skip 16384
stack:

    .text
    .code32
    .globl start
start:
    mov $stack, %esp
    # 64-bit mode needs paging: the first GiB is mapped onto itself, 2 MiB a page.
    movl $middle + 3, top
    movl $bottom + 3, middle
    mov $bottom, %edi
    mov $0x83, %eax
1:  mov %eax, (%edi)
    add $8, %edi
    add $0x200000, %eax
    cmp $0x40000083, %eax
    jne 1b
    mov $top, %eax
    mov %eax, %cr3
    mov $0x20, %eax            # Physical address extension.
    mov %eax, %cr4
    mov $0xC0000080, %ecx      # Long mode enable, in the EFER register.
    rdmsr
    or $0x100, %eax
    wrmsr
    mov $0x80000011, %eax      # Paging and protected mode.
    mov %eax, %cr0
    lgdt descriptor
    ljmp $8, $long_mode
    .balign 8
segments:   .quad 0, 0x00209A0000000000, 0x0000920000000000
descriptor: .word 23
            .long segments

    .code64
long_mode:
    mov $16, %eax
    mov %eax, %ds
    mov %eax, %ss
    call kernel
1:  hlt
    jmp 1b

    .section .note.GNU-stack, "", @progbits
"#;

/// `void outb(int port, int value)`. The IR has no port writes, so this one is machine
/// code already.
const OUTB: [u8; 6] = [
    0x89, 0xFA, // mov edx, edi
    0x89, 0xF0, // mov eax, esi
    0xEE, // out dx, al
    0xC3, // ret
];

/// The first serial port. QEMU's is always ready for the next byte.
const SERIAL: i64 = 0x3F8;
/// QEMU turns itself off when something is written to this one, which the command line
/// below puts there.
const POWER: i64 = 0xF4;

/// `void print(char *text)`
fn print() -> Function {
    let mut b = FunctionBuilder::new("print", &[Type::I64], &[]);
    let text = b.params()[0];
    let (next, at_next) = b.create_block_with_params(&[Type::I64]);
    let (body, done) = (b.create_block(), b.create_block());
    b.jump(next, &[text]);

    b.set_block(next);
    let byte = b.load(at_next[0], Type::I8);
    let nul = b.iconst(0, Type::I8);
    let more = b.icmp(CondCode::Ne, byte, nul);
    b.branch(more, body, done, &[], &[]);

    b.set_block(body);
    let port = b.iconst(SERIAL, Type::I32);
    let byte = b.zext(byte, Type::I32);
    b.call("outb", &[port, byte], &[]);
    let behind = b.offset(at_next[0], 1);
    b.jump(next, &[behind]);

    b.set_block(done);
    b.ret(None);
    b.finalize().expect("valid IR")
}

/// Prints a greeting, then a row for each `y` with a star at every `x` that has no bit in
/// common with it, and turns the machine off.
fn kernel() -> Function {
    let mut b = FunctionBuilder::new("kernel", &[], &[]);
    let (row, at_row) = b.create_block_with_params(&[Type::I32]);
    let (column, at_column) = b.create_block_with_params(&[Type::I32]);
    let (end_row, power_off) = (b.create_block(), b.create_block());
    let zero = b.iconst(0, Type::I32);
    let one = b.iconst(1, Type::I32);
    let size = b.iconst(16, Type::I32);
    let port = b.iconst(SERIAL, Type::I32);
    let greeting = b.global_addr("greeting");
    b.call("print", &[greeting], &[]);
    b.jump(row, &[zero]);

    b.set_block(row);
    b.jump(column, &[zero]);

    b.set_block(column);
    let common = b.and(at_column[0], at_row[0]);
    let none = b.icmp(CondCode::Eq, common, zero);
    let (star, space) = (
        b.iconst('*' as i64, Type::I32),
        b.iconst(' ' as i64, Type::I32),
    );
    let mark = b.select(CondCode::Eq, none, star, space);
    b.call("outb", &[port, mark], &[]);
    let x = b.add(at_column[0], one);
    let more = b.icmp(CondCode::Slt, x, size);
    b.branch(more, column, end_row, &[x], &[]);

    b.set_block(end_row);
    let newline = b.iconst('\n' as i64, Type::I32);
    b.call("outb", &[port, newline], &[]);
    let y = b.add(at_row[0], one);
    let more = b.icmp(CondCode::Slt, y, size);
    b.branch(more, row, power_off, &[y], &[]);

    b.set_block(power_off);
    let power = b.iconst(POWER, Type::I32);
    b.call("outb", &[power, zero], &[]);
    b.ret(None);
    b.finalize().expect("valid IR")
}

pub(crate) fn main() {
    let options = CompileOptions {
        red_zone: false,
        sse: false,
        ..CompileOptions::default()
    };
    let rodata = vec![support::c_string("greeting", "Hello from a kernel!\n")];
    let functions = vec![kernel(), print()];
    let mut obj =
        compile_module_with_globals(functions, &options, vec![], rodata, vec![]).expect("compiles");
    obj.append_code(
        "outb",
        Placement::default(),
        OUTB.to_vec(),
        vec![],
        Line::NONE,
    );

    if Command::new("qemu-system-x86_64")
        .arg("--version")
        .output()
        .is_err()
    {
        println!("Install qemu-system-x86_64 to boot this kernel.");
        return;
    }
    let printed = support::boot("kernel", &obj, BOOT);
    let star = |x: i32, y: i32| if x & y == 0 { '*' } else { ' ' };
    let row = |y| (0..16).map(|x| star(x, y)).collect::<String>() + "\n";
    let triangle: String = (0..16).map(row).collect();
    assert_eq!(printed, format!("Hello from a kernel!\n{triangle}"));
}
