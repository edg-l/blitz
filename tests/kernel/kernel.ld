/* The kernel is loaded at 1 MiB and runs in the top 2 GiB, except for `start`, which runs
   where it is loaded. The note has QEMU enter it at `start` in 32-bit mode (the PVH boot
   protocol). */
ENTRY(start)
KERNEL = 0xFFFFFFFF80000000;
PHDRS
{
    boot PT_LOAD FLAGS(5);
    image PT_LOAD FLAGS(7);
    note PT_NOTE FLAGS(4);
}
SECTIONS
{
    . = 0x100000;
    .note : {
        LONG(4) LONG(4) LONG(18)       /* XEN_ELFNOTE_PHYS32_ENTRY */
        LONG(0x006e6558)               /* "Xen" */
        LONG(start)
    } :boot :note
    .boot : { *(.boot) } :boot
    . = ALIGN(4096) + KERNEL;
    .text : AT(ADDR(.text) - KERNEL) { *(.text) } :image
    .rodata : AT(ADDR(.rodata) - KERNEL) { *(.rodata) } :image
    .data : AT(ADDR(.data) - KERNEL) { *(.data) } :image
    .bss : AT(ADDR(.bss) - KERNEL) { *(.bss) } :image
    /DISCARD/ : { *(.eh_frame) *(.note.*) }
}
