// q35 guest. Map image and decoder arena, plus startup pages and local APIC
// for CPU teams. Page-table pages are hardware-walked only.
#if !defined(QEMU_TEST) || defined(AIOS_FLAT)
#error "Private address space requires the UEFI QEMU test"
#endif

#include "page_tables.h"

static void prepare_tables(EFI_BOOT_SERVICES *bs,EFI_HANDLE handle,UINT8 *arena){
    EFI_GUID loaded=EFI_LOADED_IMAGE_PROTOCOL_GUID;
    EFI_LOADED_IMAGE *app;
    if(EFI_ERROR(bs->HandleProtocol(handle,&loaded,(void**)&app)))fail("image protocol");
    image_span=region((UINT64)app->ImageBase,app->ImageSize);
    struct region text=region((UINT64)_text,(UINT64)_etext-(UINT64)_text);
    struct region data=region((UINT64)_data,(UINT64)_edata-(UINT64)_data);
    if(text.begin<image_span.begin || text.end>data.begin || data.end>image_span.end)fail("image bounds");
#ifndef PROBE_ONLY
    arena_span=region((UINT64)arena,DATA_BYTES);
#endif
    unsigned a,b,c,d;
    if(!__get_cpuid(0x80000001,&a,&b,&c,&d) || !(d&(1u<<20)))fail("nx required");
    UINT64 cr4;
    __asm__ volatile("mov %%cr4,%0":"=r"(cr4));
    if(cr4&((1ULL<<12)|(1ULL<<17)))fail("paging mode");

    // Three ranges, each potentially crossing a boundary at every level.
    UINT64 total=image_span.end-image_span.begin+arena_span.end-arena_span.begin;
    UINTN pages=20+(total>>21)+(total>>30)+(total>>39);
    EFI_PHYSICAL_ADDRESS address=0;
    // AP startup loads CR3 before long mode, so the root must fit in 32 bits.
    address=0xffffffffULL;
    if(EFI_ERROR(bs->AllocatePages(AllocateMaxAddress,EfiLoaderData,pages,&address)))fail("page tables");
    pool=region(address,pages*PAGE);
    bs->SetMem((void*)address,pages*PAGE,0);
    cursor=pool.begin;
    new_table();
    identity(text,1);             // read and execute
    identity(data,3|NOEXEC);      // globals, stack, GDT, IDT
    UINT64 bottom=(UINT64)guarded.bottom,top=(UINT64)guarded.top;
    if(bottom%PAGE || bottom<data.begin || top>=data.end)fail("stack guards");
    *leaf(bottom,0)=*leaf(top,0)=0;
    mapped-=2;
#ifndef PROBE_ONLY
    // Only fully occupied weight pages can be protected. The last page may
    // contain both immutable bytes and the first mutable score buffer.
    if(WEIGHT_BYTES>DATA_BYTES)fail("weight extent");
    UINT64 boundary=arena_span.begin+(WEIGHT_BYTES/PAGE)*PAGE;
    identity((struct region){arena_span.begin,boundary},1|NOEXEC);
    identity((struct region){boundary,arena_span.end},3|NOEXEC);
#endif
#ifdef AIOS_TEAM
    identity(region(low,PAGE),1);
    identity(region(low+PAGE,PAGE),3|NOEXEC);
    UINT64 apic=msr(0x1b);
    if(!(apic&(1u<<11)))fail("APIC disabled");
    if(!(apic&(1u<<10))){
        if((apic&TABLE_MASK)!=0xfee00000ULL)fail("q35 APIC base");
        identity(region(0xfee00000ULL,PAGE),3|NOEXEC|0x18); // uncached MMIO
    }
#endif
    UINT64 *zero=leaf(0,0);
    if(zero && *zero)fail("zero mapped");
}

struct table_ptr { UINT16 limit; UINT64 base; } __attribute__((packed));
static UINT64 gdt[] __attribute__((aligned(16)))={0,0x00af9b000000ffffULL,0x00cf93000000ffffULL};

static void take_control(void){
    struct table_ptr gd={sizeof(gdt)-1,(UINT64)gdt};
    UINT64 cr0,cr4;
    unsigned lo,hi;
    __asm__ volatile("rdmsr":"=a"(lo),"=d"(hi):"c"(0xc0000080u));
    __asm__ volatile("wrmsr"::"a"(lo|(1u<<11)),"d"(hi),"c"(0xc0000080u):"memory");
    __asm__ volatile("mov %%cr0,%0; mov %%cr4,%1":"=r"(cr0),"=r"(cr4));
    cr0|=1ULL<<16;                // enforce write protection in supervisor mode
    __asm__ volatile(
        "lgdt %0; pushq $8; leaq 1f(%%rip),%%rax; pushq %%rax; lretq; 1: "
        "mov $16,%%ax; mov %%ax,%%ss; mov %%ax,%%ds; mov %%ax,%%es; "
        "xor %%eax,%%eax; mov %%ax,%%fs; mov %%ax,%%gs"
        ::"m"(gd):"rax","memory","cc");
    // Install the private IDT with the new code selector before switching CR3.
    install_gates(idt);
    __asm__ volatile("mov %0,%%cr0; mov %1,%%cr4; mov %2,%%cr3"
                     ::"r"(cr0),"r"(cr4&~(1ULL<<7)),"r"(pool.begin):"memory");
}

static void verify_control(void){
    UINT64 root,sp,cr0;
    unsigned lo,hi;
    __asm__ volatile("rdmsr":"=a"(lo),"=d"(hi):"c"(0xc0000080u));
    if(!(lo&(1u<<11)))fail("nx readback");
    UINT16 cs,ss;
    struct table_ptr gd,intr;
    __asm__ volatile("sgdt %0; sidt %1; mov %%cr3,%2; mov %%rsp,%3; mov %%cs,%4; mov %%ss,%5; mov %%cr0,%6"
                     :"=m"(gd),"=m"(intr),"=r"(root),"=r"(sp),"=r"(cs),"=r"(ss),"=r"(cr0));
    if(root!=pool.begin || !(cr0&(1ULL<<16)) || cs!=8 || ss!=16 ||
       sp<(UINT64)stack || sp>=(UINT64)(stack+sizeof stack) ||
       gd.base!=(UINT64)gdt || gd.limit!=sizeof(gdt)-1 ||
       intr.base!=(UINT64)idt || intr.limit!=sizeof(idt)-1)fail("handoff readback");
    say("AIOS PRIVATE "); number(mapped); put(' '); number((cursor-pool.begin)/PAGE); say("\r\n");
}
