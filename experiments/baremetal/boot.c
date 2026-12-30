// Target: OVMF x64 / q35 with a 16550 UART. The loader is always baseline x86-64.
#include <efi.h>
#include <cpuid.h>
#ifndef PROBE_ONLY
#include "image.h"

#ifndef PROMPT_WORDS
#define PROMPT_WORDS 512
#endif
#define OUTPUT_START (5+PROMPT_WORDS)
#define REQUEST_WORDS (OUTPUT_START+64)
static unsigned char request[REQUEST_WORDS*4] __attribute__((aligned(16)));
extern void infer(void *,unsigned char *);
#else
#include <efipciio.h>
#endif
#ifdef AIOS_PRIVATE_MAP
// Keep a whole page unmapped at both ends of the stack after handoff.
static struct {
    unsigned char bottom[4096],body[256*1024],top[4096];
} guarded __attribute__((aligned(4096),used));
#define stack guarded.body
#else
static unsigned char stack[256*1024] __attribute__((aligned(16),used));
#endif
#ifndef AIOS_FLAT
static unsigned char memory_map[256*1024] __attribute__((aligned(16)));
#endif
static void port(unsigned short p,unsigned char c){__asm__ volatile("outb %0,%1"::"a"(c),"Nd"(p));}
static unsigned char read_port(unsigned short p){
    unsigned char v; __asm__ volatile("inb %1,%0":"=a"(v):"Nd"(p)); return v;
}
static void uart(void){
    port(0x3f9,0); port(0x3fb,0x80); port(0x3f8,1); port(0x3f9,0);
    port(0x3fb,3); port(0x3fa,7); port(0x3fc,3);
}
static void put(unsigned char c){
    for(unsigned n=0;n<1000000;n++)if(read_port(0x3fd)&32){port(0x3f8,c);return;}
}
static void say(const char *s){while(*s)put(*s++);}
static void number(unsigned value){
    char s[10]; unsigned i=0;
    do{s[i++]='0'+value%10;value/=10;}while(value);
    while(i)put(s[--i]);
}
static void __attribute__((noreturn)) stop(unsigned rc){
    say("\r\n");
#ifdef QEMU_TEST
    port(0xf4,rc);
#endif
    for(;;)__asm__ volatile("cli; hlt");
}
static void __attribute__((noreturn)) fail(const char *where){
    say("AIOS ERROR ");say(where); stop(2);
}

#if (defined(PROBE_ONLY) && !defined(AIOS_FLAT)) || defined(AIOS_PRIVATE_MAP)
#include "probe_map.h"
#endif

struct gate {UINT16 low,cs; UINT8 ist,flags; UINT16 mid; UINT32 high,zero;} __attribute__((packed));
static struct gate idt[256] __attribute__((aligned(16)));
static void __attribute__((naked)) fault(void){
    __asm__ volatile("cli; mov $0x3f8,%dx; mov $'!',%al; out %al,%dx; 1: hlt; jmp 1b");
}
#ifdef AIOS_PRIVATE_MAP
// Only the explicit BSP self-test instruction can resume. No instruction
// length guessing and no attempt to continue an interrupted model kernel.
static volatile UINT32 recovered __attribute__((used));
static void __attribute__((naked)) invalid_opcode(void){
    __asm__ volatile("push %rax; lea test_trap(%rip),%rax; cmp %rax,8(%rsp); jne 1f;"
                     "lea test_resume(%rip),%rax; mov %rax,8(%rsp); incl recovered(%rip);"
                     "pop %rax; iretq; 1: jmp fault");
}
static void trap_test(void){
    __asm__ volatile("test_trap: ud2; test_resume:":::"memory","cc");
    if(recovered!=1)fail("trap recovery");
    say("AIOS RECOVERED UD 6\r\n");
}
#endif
static void install_gates(struct gate *table){
    UINT16 cs;
    __asm__ volatile("mov %%cs,%0":"=r"(cs));
    UINT64 h=(UINT64)fault;
    for(int i=0;i<256;i++)table[i]=(struct gate){h,cs,0,0x8e,h>>16,h>>32,0};
#ifdef AIOS_PRIVATE_MAP
    h=(UINT64)invalid_opcode;
    table[6]=(struct gate){h,cs,0,0x8e,h>>16,h>>32,0};
#endif
    struct {UINT16 limit;UINT64 base;} __attribute__((packed)) p={sizeof(idt)-1,(UINT64)table};
    __asm__ volatile("lidt %0"::"m"(p):"memory");
}
static void cpu_init(struct gate *table,int report){
    install_gates(table);
    UINT64 cr0,cr4;
    __asm__ volatile("mov %%cr0,%0;mov %%cr4,%1":"=r"(cr0),"=r"(cr4));
    cr0=(cr0&~12ULL)|2;
    cr4|=3ULL<<9;
    unsigned a,b,c,d;
    __cpuid(1,a,b,c,d);
    if(!(d&bit_SSE2))fail("sse2");
    if(c&bit_XSAVE)cr4|=1ULL<<18;
    __asm__ volatile("mov %0,%%cr0;mov %1,%%cr4;fninit"::"r"(cr0),"r"(cr4):"memory");
    unsigned mxcsr=0x1f80;
    __asm__ volatile("ldmxcsr %0"::"m"(mxcsr));
    __cpuid(1,a,b,c,d);
    unsigned mask=bit_XSAVE|bit_OSXSAVE|bit_AVX;
    int avx=0;
    if((c&mask)==mask){
        unsigned lo,hi;
        __asm__ volatile("xgetbv":"=a"(lo),"=d"(hi):"c"(0));
        __asm__ volatile("xsetbv"::"a"(lo|7),"d"(hi),"c"(0));
        __asm__ volatile("xgetbv":"=a"(lo),"=d"(hi):"c"(0));
        avx=(lo&7)==7;
    }
    unsigned ext=0;
    if(__get_cpuid_max(0,0)>=7){unsigned other;__cpuid_count(7,0,a,ext,other,d);}
#ifdef AIOS_ZMM
    // Check the state components before touching XCR0, on every CPU.
    if(!avx || !(ext&bit_AVX512F) || __get_cpuid_max(0,0)<13)
        fail("unsupported avx512f");
    unsigned supported,unused,lo,hi;
    __cpuid_count(13,0,supported,b,unused,d);
    const unsigned required=0xe7; // x87, SSE, YMM, opmask, upper ZMM and registers 16-31
    if((supported&required)!=required)fail("unsupported zmm state");
    __asm__ volatile("xgetbv":"=a"(lo),"=d"(hi):"c"(0));
    __asm__ volatile("xsetbv"::"a"(lo|required),"d"(hi),"c"(0));
    __asm__ volatile("xgetbv":"=a"(lo),"=d"(hi):"c"(0));
    if((lo&required)!=required)fail("inactive zmm state");
#endif
    if(report){
        say("AIOS CPU sse2");
        if(avx)say(" avx");
        if(avx&&(ext&bit_AVX2))say(" avx2");
        if(avx&&(c&bit_F16C))say(" f16c");
        if(avx&&(c&bit_FMA))say(" fma");
#ifdef AIOS_ZMM
        say(" avx512f");
#endif
        say("\r\n");
    }
#ifdef AIOS_AVX2
    if(!avx || !(ext&bit_AVX2) || !(c&bit_F16C) || !(c&bit_FMA)) fail("unsupported avx2 bundle");
#endif
}

#ifdef AIOS_TEAM
#include "smp.h"
#endif
#ifdef AIOS_PRIVATE_MAP
#include "private_map.h"
#endif
#ifdef AIOS_TEAM
#ifdef AIOS_VIRTIO_READ
#ifdef AIOS_DIRECT
#include "storage.h"
#else
#include "samples.h"
#endif
#include "virtio_read.h"
#endif
#ifdef AIOS_SERIAL
#include "serial.h"
#endif
#endif
static void __attribute__((used,noreturn)) run(unsigned char *arena){
    uart();
#ifdef AIOS_FLAT
    say("AIOS FLAT64\r\n");
#else
    say("AIOS EXIT_OK\r\n");
#endif
#ifdef AIOS_PRIVATE_MAP
    take_control();
#endif
    cpu_init(idt,1);
#ifdef AIOS_PRIVATE_MAP
    verify_control();
    trap_test();
#endif
#ifdef PROBE_ONLY
#ifndef AIOS_FLAT
    report_memory();
#endif
    say("AIOS PROBE DONE");
#else
#ifdef AIOS_TEAM
#ifdef AIOS_VIRTIO_READ
    read_weights(arena);
#endif
    start_team();
#endif
#ifdef AIOS_SERIAL
    session(arena);
    team_finish();
#else
    say("AIOS INFER\r\n");
    infer(request,arena);
#ifdef AIOS_TEAM
    unsigned jobs=team_jobs();
    team_finish();
#endif
    unsigned *r=(unsigned*)request;
    if(r[4] || !r[3] || r[3]>64)fail("inference");
    say("AIOS IDS");
    for(unsigned i=0;i<r[3];i++){put(' ');number(r[OUTPUT_START+i]);}
#ifdef QEMU_TEST
    // Send the complete row for byte comparison in the QEMU harness.
    say("\r\nAIOS ROW ");
    number(SCORE_BYTES);say("\r\n");
    for(unsigned i=0;i<SCORE_BYTES;i++)put(arena[SCORE_OFFSET+i]);
#endif
#ifdef AIOS_TEAM
#ifndef QEMU_TEST
    say("\r\nAIOS JOBS ");number(jobs);say("\r\n");
    report_row(arena+SCORE_OFFSET);
#else
    (void)jobs;
#endif
#endif
#endif
    say("\r\nAIOS DONE");
#endif
    stop(0);
}
#ifdef AIOS_FLAT
// VM-only disk entry. The loader reserved conventional RAM and a contiguous
// high region for this fixed link layout before leaving the BIOS.
extern unsigned char _bss[],_end[];
__attribute__((section(".entry"),naked,noreturn)) void flat_entry(void){
    __asm__ volatile("cld; lea _bss(%rip),%rdi; lea _end(%rip),%rcx; sub %rdi,%rcx;"
                     "xor %eax,%eax; rep stosb; lea stack+262144(%rip),%rsp;"
                     "mov $0x800000,%edi; call run; ud2");
}
#else
#ifdef PROBE_ONLY
// Read just the public PCI identification and class registers before handoff.
static void displays(EFI_BOOT_SERVICES *bs){
    EFI_GUID guid=EFI_PCI_IO_PROTOCOL_GUID;
    UINTN count=0;
    EFI_HANDLE *devices=NULL;
    EFI_STATUS status=bs->LocateHandleBuffer(ByProtocol,&guid,NULL,&count,&devices);
    if(status==EFI_NOT_FOUND)return;
    if(EFI_ERROR(status))fail("PCI enumeration");
    for(UINTN i=0;i<count;i++){
        EFI_PCI_IO_PROTOCOL *io;
        UINT32 hdr[3];
        if(EFI_ERROR(bs->HandleProtocol(devices[i],&guid,(void**)&io)) ||
           EFI_ERROR(io->Pci.Read(io,EfiPciIoWidthUint32,0,3,hdr)))fail("PCI identity");
        if((hdr[2]>>24)==3){
            say("AIOS DISPLAY ");number(hdr[0]&65535);put(' ');number(hdr[0]>>16);say("\r\n");
        }
    }
    bs->FreePool(devices);
}
#else
static void __attribute__((unused)) load(EFI_FILE_HANDLE fs,CHAR16 *name,UINT8 *dst,UINTN length){
    EFI_FILE_HANDLE file;
    if(EFI_ERROR(fs->Open(fs,&file,name,EFI_FILE_MODE_READ,0)))fail("open");
    while(length){
        UINTN n=length<(4<<20)?length:(4<<20);
        if(EFI_ERROR(file->Read(file,&n,dst)) || !n || n>length)fail("short file");
        length-=n;dst+=n;
    }
    UINTN n=1;
    UINT8 byte;
    if(EFI_ERROR(file->Read(file,&n,&byte)) || n)fail("long file");
    file->Close(file);
}
#endif
EFI_STATUS efi_main(EFI_HANDLE image,EFI_SYSTEM_TABLE *system){
    EFI_BOOT_SERVICES *bs=system->BootServices;
    uart(); say("AIOS LOADER\r\n");
#ifdef PROBE_ONLY
    displays(bs);
    UINT8 *arena=NULL;
#else
    EFI_GUID loaded=EFI_LOADED_IMAGE_PROTOCOL_GUID, simple=EFI_SIMPLE_FILE_SYSTEM_PROTOCOL_GUID;
    EFI_LOADED_IMAGE *app;
    EFI_FILE_IO_INTERFACE *volume;
    EFI_FILE_HANDLE root;
    if(EFI_ERROR(bs->HandleProtocol(image,&loaded,(void**)&app)) ||
       EFI_ERROR(bs->HandleProtocol(app->DeviceHandle,&simple,(void**)&volume)) ||
       EFI_ERROR(volume->OpenVolume(volume,&root)))fail("volume");
    EFI_PHYSICAL_ADDRESS address=0;
    if(EFI_ERROR(bs->AllocatePages(AllocateAnyPages,EfiLoaderData,(DATA_BYTES+4095)/4096,&address)))fail("arena");
    UINT8 *arena=(UINT8*)address;
#ifndef AIOS_DIRECT
    load(root,L"\\DATA.BIN",arena,WEIGHT_BYTES);
#endif
#ifndef AIOS_SERIAL
    load(root,L"\\REQ.BIN",request,sizeof request);
#endif
    root->Close(root);
    bs->SetMem(arena+WEIGHT_BYTES,DATA_BYTES-WEIGHT_BYTES,0);
#endif
#ifdef AIOS_TEAM
    reserve_startup(bs);
#endif
#ifdef AIOS_PRIVATE_MAP
    prepare_tables(bs,image,arena);
#endif
    if(EFI_ERROR(bs->SetWatchdogTimer(0,0,0,NULL)))fail("watchdog");
    for(int attempt=0;attempt<3;attempt++){
        UINTN n=sizeof memory_map,key,stride;
        UINT32 version;
        if(EFI_ERROR(bs->GetMemoryMap(&n,(EFI_MEMORY_DESCRIPTOR*)memory_map,&key,&stride,&version)))fail("map");
#if defined(PROBE_ONLY) || defined(AIOS_PRIVATE_MAP)
        summarize(n,stride,version);
#endif
#ifdef AIOS_PRIVATE_MAP
        check_regions(n,stride);
#ifdef AIOS_TEAM
        check_owned(region(low,2*PAGE),n,stride,1);
#endif
#endif
        EFI_STATUS status=bs->ExitBootServices(image,key);
        if(status==EFI_INVALID_PARAMETER)continue;
        if(EFI_ERROR(status))fail("exit");
        __asm__ volatile("cli; cld; mov %0,%%rsp; call run; ud2"::"r"(stack+sizeof stack),"D"(arena):"memory");
        __builtin_unreachable();
    }
    fail("stale memory key");
}
#endif
