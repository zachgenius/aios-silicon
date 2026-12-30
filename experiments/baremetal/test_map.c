// Host-only tests of the loader's descriptor validation and mapping algorithms.
#include <assert.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint64_t UINT64;
typedef uint32_t UINT32;
typedef uintptr_t UINTN;
typedef struct {
    UINT32 Type,Padding;
    UINT64 PhysicalStart,VirtualStart,NumberOfPages,Attribute;
} EFI_MEMORY_DESCRIPTOR;
enum {EfiLoaderCode=1,EfiLoaderData=2,EfiConventionalMemory=7};
#define EFI_MEMORY_RUNTIME (1ULL<<63)
static unsigned char memory_map[4096] __attribute__((aligned(16)));
static jmp_buf reject;
static const char *reason;
static _Noreturn void fail(const char *message){
    reason=message;
    longjmp(reject,1);
}
#include "probe_map.h"
#include "page_tables.h"

#define REFUSE(message,call) do { \
    if(!setjmp(reject)){call; assert(0);} \
    assert(strcmp(reason,message)==0); \
} while(0)

static void descriptors_test(void){
    const UINTN stride=48, bytes=4*stride;
    EFI_MEMORY_DESCRIPTOR *d=(void*)memory_map,*second=(void*)(memory_map+stride);
    // Unsorted, padded descriptors. The image spans adjacent code and data.
    *d=(EFI_MEMORY_DESCRIPTOR){.Type=EfiLoaderData,.PhysicalStart=3*PAGE,.NumberOfPages=4};
    *second=(EFI_MEMORY_DESCRIPTOR){.Type=EfiLoaderCode,.PhysicalStart=PAGE,.NumberOfPages=2};
    *(EFI_MEMORY_DESCRIPTOR*)(memory_map+2*stride)=(EFI_MEMORY_DESCRIPTOR){
        .Type=EfiConventionalMemory,.PhysicalStart=8*PAGE,.NumberOfPages=512};
    *(EFI_MEMORY_DESCRIPTOR*)(memory_map+3*stride)=(EFI_MEMORY_DESCRIPTOR){
        .Type=EfiConventionalMemory,.PhysicalStart=520*PAGE,.NumberOfPages=3,.Attribute=EFI_MEMORY_RUNTIME};
    summarize(bytes,stride,1);
    assert(descriptors==4 && free_pages==512 && largest_pages==512);
    image_span=region(PAGE,3*PAGE);
    pool=region(4*PAGE,2*PAGE);
    arena_span=region(6*PAGE,1);
    check_regions(bytes,stride);
    REFUSE("map format",summarize(bytes,stride,2));
    REFUSE("map format",summarize(bytes-1,stride,1));
    REFUSE("map format",summarize(bytes,32,1));
    REFUSE("map format",summarize(bytes,0,1));
    REFUSE("map format",summarize(sizeof memory_map+stride,stride,1));
    REFUSE("unowned pages",check_owned(image_span,bytes,stride,0));
    REFUSE("missing pages",check_owned(region(7*PAGE,PAGE),bytes,stride,0));
    REFUSE("unowned pages",check_owned(region(8*PAGE,PAGE),bytes,stride,0));
    d->Attribute=EFI_MEMORY_RUNTIME;
    REFUSE("unowned pages",check_regions(bytes,stride));
    d->Attribute=0;
    d->PhysicalStart=2*PAGE;
    REFUSE("overlapping map",summarize(bytes,stride,1));
    d->PhysicalStart=3*PAGE+1;
    REFUSE("map span",summarize(bytes,stride,1));
    d->PhysicalStart=3*PAGE;
    d->NumberOfPages=UINT64_MAX;
    REFUSE("map span",summarize(bytes,stride,1));
    d->NumberOfPages=0;
    REFUSE("map span",summarize(bytes,stride,1));
}

static void tables_test(void){
    static UINT64 pages[8][512] __attribute__((aligned(4096)));
    pool=region((UINT64)pages,sizeof pages);
    cursor=pool.begin;
    new_table();
    REFUSE("region",region(0,1));
    REFUSE("region",region(PAGE+1,1));
    REFUSE("region",region((1ULL<<47)-PAGE,PAGE+1));
    // Cross a 1 GiB directory boundary with disjoint permissions.
    const UINT64 base=1ULL<<30;
    identity(region(base-PAGE,PAGE),1);
    identity(region(base,PAGE),1|NOEXEC);
    identity(region(base+PAGE,PAGE),3|NOEXEC);
    assert(mapped==3 && *leaf(base-PAGE,0)==((base-PAGE)|1));
    assert(*leaf(base,0)==(base|NOEXEC|1));
    assert(*leaf(base+PAGE,0)==((base+PAGE)|NOEXEC|3));
    assert(!*leaf(base+2*PAGE,0) && !leaf(0,0));
    REFUSE("duplicate mapping",identity(region(base,1),3));
    cursor=pool.end;
    REFUSE("table capacity",identity(region(2*base,1),1));
}

int main(void){
    descriptors_test();
    tables_test();
    puts("PASS EFI spans, ownership, sparse mappings, permissions and exhaustion");
}
