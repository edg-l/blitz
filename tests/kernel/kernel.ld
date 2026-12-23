/* The kernel at 1 MiB, with the note that has QEMU enter it at `start` in 32-bit mode
   (the PVH boot protocol). */
ENTRY(start)
PHDRS
{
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
    } :image :note
    .text : { *(.boot) *(.text) } :image
    .rodata : { *(.rodata) } :image
    .data : { *(.data) } :image
    .bss : { *(.bss) } :image
    /DISCARD/ : { *(.eh_frame) *(.note.*) }
}
