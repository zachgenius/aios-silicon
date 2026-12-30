/* AIOS q35 / SeaBIOS experiment. All disk operations are reads via the
 * firmware-provided boot drive. No partition discovery or device writes. */
#include "image.h"
#define ARENA 0x800000
#define PAYLOAD 0x200000
#define BOUNCE 0x20000
#define PML4 0x30000
.section .text
.code16
.global _start
_start:
    ljmp $0,$start
start:
    cli
    xor %ax,%ax
    mov %ax,%ss
    mov $0x7c00,%sp
    mov %ax,%ds
    mov %ax,%es
    cld
    mov %dl,drive
    mov $1,%eax
    cpuid
    bt $31,%ecx
    jnc halt
    mov $0x80000000,%eax
    cpuid
    cmp $0x80000001,%eax
    jb halt
    mov $0x80000001,%eax
    cpuid
    and $0x20100000,%edx
    cmp $0x20100000,%edx
    jne halt
    sti
    mov $0x4100,%ax
    mov $0x55aa,%bx
    mov drive,%dl
    int $0x13
    jc halt
    cmp $0xaa55,%bx
    jne halt
    test $1,%cx
    jz halt
    mov $packet,%si
    mov $0x42,%ah
    mov drive,%dl
    int $0x13
    jc halt
    cmpw $7,count
    jne halt
    jmp stage
halt:
    cli
    hlt
    jmp halt
.balign 16
packet:
    .byte 16,0
count: .short 7
buffer: .short 0x7e00,0
lba: .quad 1
drive: .byte 0
.org 510
    .short 0xaa55
stage:
    mov $0x3fb,%dx
    mov $0x80,%al
    out %al,%dx
    mov $0x3f8,%dx
    mov $1,%al
    out %al,%dx
    inc %dx
    xor %al,%al
    out %al,%dx
    mov $0x3fb,%dx
    mov $3,%al
    out %al,%dx
    mov $loader,%si
    call message
    int $0x12
    cmp $320,%ax
    jb bad
    xor %ebx,%ebx
    mov $256,%bp
map:
    dec %bp
    jz bad
    mov $0x5000,%di
    mov $0xe820,%eax
    mov $0x534d4150,%edx
    mov $20,%ecx
    int $0x15
    jc bad
    cmp $0x534d4150,%eax
    jne bad
    cmp $20,%ecx
    jb bad
    cmpl $1,0x5010
    jne again
    cmpl $0,0x5004
    jne again
    mov 0x5000,%eax
    cmp $PAYLOAD,%eax
    ja again
    add 0x5008,%eax
    jc memory_ok
    cmp $(ARENA+DATA_BYTES),%eax
    jae memory_ok
again:
    test %ebx,%ebx
    jnz map
bad:
    mov $error,%si
    call message
    jmp halt
memory_ok:
    in $0x92,%al
    and $0xfe,%al
    or $2,%al
    out %al,$0x92
    movl $8,lba
    movl $0x20000000,buffer
    movl $PAYLOAD,dest
    movl $2048,left
    call load
#ifndef AIOS_VIRTIO_READ
    mov $weights,%si
    call message
    movl $ARENA,dest
    movl $((WEIGHT_BYTES+511)/512),left
    call load
    mov $loaded,%si
    call message
#endif
    cli
    lgdtl gdtr
    mov %cr0,%eax
    or $1,%al
    mov %eax,%cr0
    ljmpl $24,$tables
load:
    mov left,%eax
    cmp $127,%eax
    jbe chunk
    mov $127,%eax
chunk:
    mov %ax,count
    mov %ax,expected
    mov drive,%dl
    mov $packet,%si
    mov $0x42,%ah
    int $0x13
    jc bad
    movzwl count,%ecx
    cmp expected,%cx
    jne bad
    sub %ecx,left
    add %ecx,lba
    shl $7,%ecx
    mov dest,%edi
    mov $BOUNCE,%esi
    cli
    lgdtl gdtr
    mov %cr0,%eax
    or $1,%al
    mov %eax,%cr0
    ljmp $8,$copy
copy:
    mov $16,%ax
    mov %ax,%ds
    mov %ax,%es
    cld
    addr32 rep movsl
    mov $40,%ax
    mov %ax,%ds
    mov %ax,%es
    mov %cr0,%eax
    and $0xfe,%al
    mov %eax,%cr0
    ljmp $0,$resume
resume:
    xor %ax,%ax
    mov %ax,%ds
    mov %ax,%es
    sti
    mov %edi,dest
    cmpl $0,left
    jne load
    ret
message:
    cld
    lodsb
    test %al,%al
    jz 2f
    mov %al,%ah
    mov $0x3fd,%dx
1:  in %dx,%al
    test $32,%al
    jz 1b
    mov $0x3f8,%dx
    mov %ah,%al
    out %al,%dx
    jmp message
2:  ret
.balign 8
gdt:
    .quad 0,0x00009a000000ffff,0x00cf92000000ffff,0x00cf9a000000ffff
    .quad 0x00af9a000000ffff,0x000092000000ffff
gdtr: .short 47
    .long gdt
dest: .long 0
left: .long 0
expected: .short 0
loader: .asciz "\r\nAIOS LOADER\r\n"
weights: .asciz "AIOS WEIGHTS\r\n"
loaded: .asciz "AIOS LOADED\r\n"
error: .asciz "AIOS ERROR map or read\r\n"
.code32
tables:
    mov $16,%ax
    mov %ax,%ds
    mov %ax,%es
    mov %ax,%ss
    cld
    xor %eax,%eax
    mov $PML4,%edi
    mov $(7168),%ecx
    rep stosl
    movl $(PML4+0x1003),PML4
    mov $(PML4+0x1000),%edi
    mov $(PML4+0x2003),%eax
    mov $4,%ecx
1:  mov %eax,(%edi)
    add $8,%edi
    add $4096,%eax
    loop 1b
    mov $(PML4+0x2000),%edi
    mov $0x83,%eax
    mov $2048,%ecx
2:  mov %eax,(%edi)
    add $8,%edi
    add $0x200000,%eax
    loop 2b
    /* The low bootstrap region remains executable for AP startup. Map
       2..4 MiB with 4 KiB pages, the first 512 KiB as RX, the rest RW/NX.
       The remaining large pages, including the entire arena, are RW/NX. */
    mov $(PML4+0x2014),%edi
    mov $2046,%ecx
3:  movl $0x80000000,(%edi)
    add $8,%edi
    loop 3b
    movl $(PML4+0x6003),PML4+0x2008
    mov $(PML4+0x6000),%edi
    mov $0x200001,%eax
    mov $512,%ecx
4:  cmp $0x280000,%eax
    jb 5f
    or $2,%eax
    movl $0x80000000,4(%edi)
5:  mov %eax,(%edi)
    add $8,%edi
    add $4096,%eax
    loop 4b
    mov $0x20,%eax
    mov %eax,%cr4
    mov $PML4,%eax
    mov %eax,%cr3
    mov $0xc0000080,%ecx
    rdmsr
    or $0x900,%eax
    wrmsr
    mov %cr0,%eax
    or $0x80010000,%eax
    mov %eax,%cr0
    ljmp $32,$PAYLOAD
.org 4096
