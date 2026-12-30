.section .rodata,"a",@progbits
.balign 8
.global guest_codec
.hidden guest_codec
guest_codec:
.incbin "codec.bin"
.section .note.GNU-stack,"",@progbits
