// Single-socket q35 guests only. APIC IDs 0..n-1, 4-level identity map.
extern void team_init(unsigned),team_worker(unsigned),team_ready(unsigned),team_finish(void);
extern unsigned team_jobs(void);
void team_timeout(void){fail("worker timeout");}
extern unsigned char ap_start[],ap_end[],ap_params[],ap_long[];
static unsigned char ap_stacks[7][65536] __attribute__((aligned(16)));
static struct gate ap_idt[7][256] __attribute__((aligned(16)));
#ifdef AIOS_FLAT
#define low ((EFI_PHYSICAL_ADDRESS)0x40000)
#else
static EFI_PHYSICAL_ADDRESS low;
#endif
struct __attribute__((packed)) ap_args {
    UINT16 limit; UINT32 gdt;
    UINT32 jump; UINT16 cs;
    UINT32 page_table,efer,id;
    UINT64 sp,entry,descriptors[3];
};
_Static_assert(sizeof(struct ap_args)==64 && __builtin_offsetof(struct ap_args,sp)==24,"ap.S ABI");

static UINT64 msr(unsigned nr){
    unsigned lo,hi;
    __asm__ volatile("rdmsr":"=a"(lo),"=d"(hi):"c"(nr));
    return ((UINT64)hi<<32)|lo;
}
static UINT64 ticks(void){
    unsigned lo,hi;
    __asm__ volatile("lfence; rdtsc":"=a"(lo),"=d"(hi)::"memory");
    return ((UINT64)hi<<32)|lo;
}
static void delay_ticks(UINT64 delta){
    UINT64 start=ticks();
    while(ticks()-start<delta)__asm__ volatile("pause");
}
static void send_ipi(unsigned id,unsigned value){
    UINT64 base=msr(0x1b);
    if(!(base&(1<<11)))fail("APIC disabled");
    if(base&(1<<10)){
        __asm__ volatile("wrmsr"::"c"(0x830),"a"(value),"d"(id):"memory");
    }else{
        volatile UINT32 *lapic=(volatile UINT32*)(base&0xfffff000ULL);
        lapic[0x310/4]=id<<24;
        lapic[0x300/4]=value;
        UINT64 start=ticks();
        while(lapic[0x300/4]&(1<<12)){
            if(ticks()-start>1000000000ULL)fail("IPI delivery");
        }
    }
}
static void __attribute__((noreturn)) secondary(unsigned id){
    unsigned a,b,c,d;
    __cpuid(1,a,b,c,d);
    if(id<1 || id>=8 || (b>>24)!=id)fail("AP identity");
    cpu_init(ap_idt[id-1],0);
#ifdef AIOS_PRIVATE_MAP
    UINT64 root,sp;
    __asm__ volatile("mov %%cr3,%0;mov %%rsp,%1":"=r"(root),"=r"(sp));
    const struct ap_args *args=(const struct ap_args*)(low+((UINTN)ap_params-(UINTN)ap_start));
    if(root!=args->page_table || sp<args->sp-65536 || sp>=args->sp ||
       !(msr(0xc0000080)&0x800))fail("AP handoff");
#endif
    team_worker(id);
    for(;;)__asm__ volatile("cli; hlt");
}
#ifndef AIOS_FLAT
static void reserve_startup(EFI_BOOT_SERVICES *bs){
#ifdef AIOS_PRIVATE_MAP
    const unsigned pages=2;
    if((UINTN)ap_params-(UINTN)ap_start!=4096)fail("startup permissions");
#else
    const unsigned pages=1;
#endif
    low=0x9ffff;
    if(EFI_ERROR(bs->AllocatePages(AllocateMaxAddress,EfiLoaderCode,pages,&low)) ||
       low<4096 || low+pages*4096>0xa0000 || (UINTN)ap_end-(UINTN)ap_start>pages*4096)fail("startup page");
    bs->CopyMem((void*)low,ap_start,(UINTN)ap_end-(UINTN)ap_start);
}
#endif
static unsigned start_team(void){
#ifdef AIOS_FLAT
    if(ap_end-ap_start>4096)fail("startup page");
    for(UINTN i=0;i<(UINTN)(ap_end-ap_start);i++)((unsigned char*)low)[i]=ap_start[i];
#endif
    unsigned a,b,c,d;
    __cpuid(1,a,b,c,d);
    if(!(c&(1u<<31)) || !(d&(1u<<9)) || b>>24)fail("requires virtual BSP 0");
    unsigned n=(b>>16)&255;
    if(!(d&(1u<<28)))n=1;
    if(!n || n>8)fail("VM topology");
    UINT64 cr3,cr4;
    __asm__ volatile("mov %%cr3,%0; mov %%cr4,%1":"=r"(cr3),"=r"(cr4));
    if((cr3>>32) || (cr3&4095) || (cr4&(1<<12)))fail("unsupported page tables");
    struct ap_args *args=(struct ap_args*)(low+((UINTN)ap_params-(UINTN)ap_start));
    args->limit=23;
    args->gdt=(UINTN)args->descriptors;
    args->descriptors[0]=0;
    args->descriptors[1]=0x00af9a000000ffffULL;
    args->descriptors[2]=0x00cf92000000ffffULL;
    args->cs=8;
    args->jump=low+((UINTN)ap_long-(UINTN)ap_start);
    args->page_table=cr3;
    args->efer=0x100|(msr(0xc0000080)&0x800);
    args->entry=(UINTN)secondary;
    team_init(n);
    for(unsigned i=1;i<n;i++){
        args->id=i;
        args->sp=(UINTN)&ap_stacks[i-1][65536];
        __asm__ volatile("mfence":::"memory");
        send_ipi(i,0x4500);
        delay_ticks(50000000);
        send_ipi(i,0x4600|(unsigned)(low>>12));
        // The AP has consumed the argument block before acknowledging.
        team_ready(i);
    }
    say("AIOS TEAM ");number(n);say("\r\n");
    return n;
}
static void __attribute__((unused)) report_row(const unsigned char *row){
    // Diagnostic only. Full row comparisons are made separately.
    UINT32 sum=2166136261u;
    for(UINTN i=0;i<SCORE_BYTES;i++)sum=(sum^row[i])*16777619u;
    say("AIOS ROWCHECK ");number(sum);say("\r\n");
}
