ENTRY(_start)
PHDRS {
    main PT_LOAD FILEHDR PHDRS FLAGS(5);
}
SECTIONS {
    . = 0x400000 + SIZEOF_HEADERS;
    .program : SUBALIGN(1) { *(.text*) *(.rodata.weights) *(.rodata*) } :main
    /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note*) }
}
