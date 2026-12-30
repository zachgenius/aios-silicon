ENTRY(flat_entry)
SECTIONS {
    . = 0x200000;
    .text : { KEEP(*(.entry)) *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    ASSERT(. <= 0x280000, "payload code exceeds read-only range")
    . = 0x280000;
    .data : { *(.data .data.*) *(.got*) }
    ASSERT(. <= 0x300000, "flat payload exceeds one MiB")
    _bss = .;
    .bss (NOLOAD) : { *(.bss .bss.* COMMON) }
    _end = .;
    ASSERT(_end <= 0x800000, "flat image overlaps arena")
    /DISCARD/ : { *(.comment .eh_frame* .note*) }
}
