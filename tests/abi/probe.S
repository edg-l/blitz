// Stands between a caller and `callee`, and between anything and printf, linked in with
// `ld --wrap`. It fills every register the called function has to give back and checks
// them after the call. Then it puts the caller's values back and overwrites every
// register a call may lose, so a caller that counts on one of those goes wrong too.
//
// `callee` returns 900 and up when a register is lost: 900 to 906 for RSP, RBX, RBP and R12
// to R15, 910 and 911 for RSI and RDI, 926 to 935 for XMM6 to XMM15. With MS_ABI defined
// `callee` follows the Win64 convention.
//
// With STRUCTS defined, `callee` returns a struct: its result can be in RDX and XMM1 too,
// which are left alone, and a lost register is written to `probe_lost`.
//
// The arguments stay where they are: the return address is taken off the stack for the
// time of the call, and nothing here writes an argument register or RAX before it.
// Neither function is ever called from inside itself.

.intel_syntax noprefix

.macro lost code
#ifdef STRUCTS
    je 9f
    mov dword ptr [rip + probe_lost], \code
9:
#else
    mov r11d, \code
    cmovne eax, r11d
#endif
.endm

.macro keep name, reg, at
    mov [rip + old_\name + \at], \reg
    movabs \reg, 0x5a5a0000a5a50000 + \at
.endm

.macro check name, reg, at, code
    movabs r11, 0x5a5a0000a5a50000 + \at
    cmp \reg, r11
    lost \code
    mov \reg, [rip + old_\name + \at]
.endm

.macro keep_xmm name, n
    movdqu [rip + old_\name + 16 * \n], xmm\n
    movdqu xmm\n, [rip + pattern]
.endm

.macro check_xmm name, n
    movq r11, xmm\n
    cmp r11, [rip + pattern]
    lost 920+\n
    pextrq r11, xmm\n, 1
    cmp r11, [rip + pattern + 8]
    lost 920+\n
    movdqu xmm\n, [rip + old_\name + 16 * \n]
.endm

.macro probe name, ms
.local old_\name
.comm old_\name, 512, 16
.globl __wrap_\name
.type __wrap_\name, @function
__wrap_\name:
    pop [rip + old_\name + 256]
    mov [rip + old_\name + 264], rsp
    keep \name, rbx, 272
    keep \name, rbp, 280
    keep \name, r12, 288
    keep \name, r13, 296
    keep \name, r14, 304
    keep \name, r15, 312
.if \ms
    keep \name, rsi, 320
    keep \name, rdi, 328
    .irp n, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    keep_xmm \name, \n
    .endr
.endif
    call __real_\name@PLT
    cmp rsp, [rip + old_\name + 264]
    lost 900
    mov rsp, [rip + old_\name + 264]
    check \name, rbx, 272, 901
    check \name, rbp, 280, 902
    check \name, r12, 288, 903
    check \name, r13, 296, 904
    check \name, r14, 304, 905
    check \name, r15, 312, 906
.if \ms
    check \name, rsi, 320, 910
    check \name, rdi, 328, 911
    .irp n, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    check_xmm \name, \n
    .endr
.else
    mov rsi, -7
    mov rdi, -7
    .irp n, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    movdqu xmm\n, [rip + pattern]
    .endr
.endif
#ifndef STRUCTS
    movdqu xmm1, [rip + pattern]
    mov rdx, -7
#endif
    .irp n, 2, 3, 4, 5
    movdqu xmm\n, [rip + pattern]
    .endr
    .irp reg, rcx, r8, r9, r10, r11
    mov \reg, -7
    .endr
    push [rip + old_\name + 256]
    ret
.endm

.section .rodata
.balign 16
pattern: .quad 0x4059000000000001, 0x4069000000000002

.text
#ifdef MS_ABI
    probe callee, 1
#else
    probe callee, 0
#endif
    probe printf, 0

.section .note.GNU-stack, "", @progbits
