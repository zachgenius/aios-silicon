/* Copy the relocation-free block to one firmware-allocated page below 1 MiB.
 * The BSP patches the parameter block in that copy before sending a SIPI. */
.section .text
.global ap_start,ap_params,ap_long,ap_end
.hidden ap_start,ap_params,ap_long,ap_end
#ifdef AIOS_PRIVATE_MAP
.balign 4096
#endif
.code16
ap_start:
    cli
    cld
    mov %cs,%ax
    mov %ax,%ds
    lgdtl ap_params-ap_start
    mov $0x20,%eax
    mov %eax,%cr4
    movl ap_params+12-ap_start,%eax
    mov %eax,%cr3
    mov $0xc0000080,%ecx
    rdmsr
    orl ap_params+16-ap_start,%eax
    wrmsr
    mov %cr0,%eax
    and $0x9ffffff3,%eax
    or $0x80010023,%eax
    mov %eax,%cr0
    ljmpl *ap_params+6-ap_start
.code64
ap_long:
    mov $16,%ax
    mov %ax,%ds
    mov %ax,%es
    mov %ax,%ss
    mov ap_params+24(%rip),%rsp
    mov ap_params+20(%rip),%edi
    call *ap_params+32(%rip)
    ud2
#ifdef AIOS_PRIVATE_MAP
// Startup code and the BSP's mutable arguments must occupy separate pages.
.balign 4096
#else
.balign 8
#endif
ap_params:
    .zero 64
ap_end:
.section .note.GNU-stack,"",@progbits
