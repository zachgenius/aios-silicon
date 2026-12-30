// Page construction and ownership checks shared with the host fixture.
#define PAGE 4096ULL
#define NOEXEC (1ULL<<63)
#define TABLE_MASK 0x000ffffffffff000ULL
struct region { UINT64 begin,end; };
static struct region image_span, arena_span, pool;
static UINT64 cursor;
static unsigned mapped;
extern char _text[], _etext[], _data[], _edata[];

static struct region region(UINT64 start,UINT64 size){
    const UINT64 limit=1ULL<<47;
    if(!start || start%PAGE || start>=limit || !size || size>limit-start)fail("region");
    return (struct region){start,(start+size+PAGE-1)&~(PAGE-1)};
}

static void check_owned(struct region r,UINTN bytes,UINTN stride,int code){
    // summarize() has already rejected wrapping or overlapping descriptors.
    UINT64 covered=0;
    for(UINTN i=0;i<bytes;i+=stride){
        EFI_MEMORY_DESCRIPTOR *d=(EFI_MEMORY_DESCRIPTOR*)(memory_map+i);
        UINT64 begin=d->PhysicalStart,end=begin+d->NumberOfPages*PAGE;
        if(begin<r.begin)begin=r.begin;
        if(end>r.end)end=r.end;
        if(begin>=end)continue;
        if((d->Attribute&EFI_MEMORY_RUNTIME) ||
           (d->Type!=EfiLoaderData && !(code && d->Type==EfiLoaderCode)))fail("unowned pages");
        covered+=end-begin;
    }
    if(covered!=r.end-r.begin)fail("missing pages");
}

static void check_regions(UINTN bytes,UINTN stride){
    check_owned(image_span,bytes,stride,1);
    check_owned(pool,bytes,stride,0);
    if(arena_span.begin)check_owned(arena_span,bytes,stride,0);
}

static UINT64 new_table(void){
    if(cursor>=pool.end)fail("table capacity");
    cursor+=PAGE;
    return cursor-PAGE;
}

static UINT64 *leaf(UINT64 address,int create){
    UINT64 *table=(UINT64*)pool.begin;
    for(unsigned shift=39;shift>=21;shift-=9){
        UINT64 *entry=table+((address>>shift)&511);
        if(!*entry){
            if(!create)return NULL;
            *entry=new_table()|3;
        }
        table=(UINT64*)(*entry&TABLE_MASK);
    }
    return table+((address>>12)&511);
}

static void identity(struct region r,UINT64 flags){
    for(UINT64 p=r.begin;p<r.end;p+=PAGE){
        UINT64 *entry=leaf(p,1);
        if(*entry)fail("duplicate mapping");
        *entry=p|flags;
        mapped++;
    }
}
