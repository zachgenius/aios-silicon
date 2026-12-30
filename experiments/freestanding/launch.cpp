// Minimal macOS harness. Only the explicitly mapped regions exist in the guest.
#include <Hypervisor/Hypervisor.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include "request.h"
#include "layout.h"

static void check(bool ok,const char* msg){
    if(!ok){fprintf(stderr,"failed %s\n",msg);exit(1);}
}
#define HV(expr) do { auto rc=(expr); if(rc){fprintf(stderr,"%s %x\n",#expr,unsigned(rc));exit(1);} }while(0)
constexpr size_t page=16384,codeVA=0x10000000,mailVA=0x20000000,dataVA=0x40000000;
constexpr size_t tableOffset=(sizeof(Request)+page-1)/page*page;
constexpr size_t mailBytes=1<<20;
static_assert(tableOffset+page<=mailBytes/2); // Reserve upper half for the stack.
static unsigned char* region(size_t n){
    auto p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_ANON|MAP_PRIVATE,-1,0);
    check(p!=MAP_FAILED,"RAM");
    return static_cast<unsigned char*>(p);
}
static void load(const char* path,unsigned char* dest,size_t size){
    auto f=fopen(path,"rb");
    check(f && fread(dest,1,size,f)==size && fgetc(f)==EOF && !ferror(f),"image length");
    fclose(f);
}
int main(int argc,char** argv){
    check(argc==3 && getpagesize()==page,"arguments or page size");
    alarm(120);
    auto code=region(textBytes);
    auto mail=region(mailBytes);
    auto data=region(dataBytes);
    load(argv[1],code,textBytes);
    load(argv[2],data+pad,weightBytes);
    auto r=reinterpret_cast<Request*>(mail);
    check(fread(r,sizeof(Request),1,stdin)==1,"request");
    r->status=~0u;
    // 36-bit VA, 16 KiB granule, L2 identity map in 32 MiB blocks.
    // Stage 2 restricts access to exactly the regions below.
    auto table=reinterpret_cast<uint64_t*>(mail+tableOffset);
    for(unsigned i=0;i<128;i++)table[i]=(uint64_t(i)<<25)|0x701;
    HV(hv_vm_create(nullptr));
    HV(hv_vm_map(code,codeVA,textBytes,HV_MEMORY_READ|HV_MEMORY_EXEC));
    HV(hv_vm_map(mail,mailVA,mailBytes,HV_MEMORY_READ|HV_MEMORY_WRITE));
    // Shift the arena so the constant/mutable boundary is page-aligned.
    HV(hv_vm_map(data,dataVA,immutable,HV_MEMORY_READ));
    HV(hv_vm_map(data+immutable,dataVA+immutable,dataBytes-immutable,HV_MEMORY_READ|HV_MEMORY_WRITE));
    hv_vcpu_t cpu;
    hv_vcpu_exit_t* info;
    HV(hv_vcpu_create(&cpu,&info,nullptr));
    HV(hv_vcpu_set_sys_reg(cpu,HV_SYS_REG_CPACR_EL1,3ull<<20));
    HV(hv_vcpu_set_sys_reg(cpu,HV_SYS_REG_MAIR_EL1,0xff));
    HV(hv_vcpu_set_sys_reg(cpu,HV_SYS_REG_TTBR0_EL1,mailVA+tableOffset));
    HV(hv_vcpu_set_sys_reg(cpu,HV_SYS_REG_TCR_EL1,0x00800000ull|(1ull<<30)|(28ull<<16)|0xb51c));
    HV(hv_vcpu_set_sys_reg(cpu,HV_SYS_REG_SCTLR_EL1,0x30d01805));
    HV(hv_vcpu_set_sys_reg(cpu,HV_SYS_REG_SP_EL1,mailVA+mailBytes));
    HV(hv_vcpu_set_reg(cpu,HV_REG_X0,mailVA));
    HV(hv_vcpu_set_reg(cpu,HV_REG_X1,dataVA+pad));
    HV(hv_vcpu_set_reg(cpu,HV_REG_PC,codeVA+entryOffset));
    HV(hv_vcpu_set_reg(cpu,HV_REG_CPSR,0x3c5));
    HV(hv_vcpu_run(cpu));
    uint64_t pc;
    HV(hv_vcpu_get_reg(cpu,HV_REG_PC,&pc));
    auto syndrome=info->exception.syndrome;
    fprintf(stderr,"exit=%d syndrome=%llx pc=%llx status=%u count=%u\n",
            int(info->reason),syndrome,pc,r->status,r->count);
    check(info->reason==HV_EXIT_REASON_EXCEPTION && (syndrome>>26)==0x16 &&
          (syndrome&65535)==0 && pc>=codeVA && pc<=codeVA+textBytes,"guest exit");
    HV(hv_vcpu_destroy(cpu));
    HV(hv_vm_destroy());
    check(fwrite(r,sizeof(Request),1,stdout)==1,"response");
    if(!r->status)check(fwrite(data+pad+scoreOffset,1,scoreBytes,stdout)==scoreBytes,"logits");
}
