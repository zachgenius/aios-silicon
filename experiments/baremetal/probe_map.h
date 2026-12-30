// Summarize a VM probe's final UEFI map. No allocations or firmware calls.
static UINT64 free_pages, largest_pages;
static UINTN descriptors;

static void summarize(UINTN bytes,UINTN stride,UINT32 version){
    if(version!=1 || stride<sizeof(EFI_MEMORY_DESCRIPTOR) || stride%8 ||
       !bytes || bytes>sizeof memory_map || bytes%stride)fail("map format");
    free_pages=largest_pages=0;
    descriptors=bytes/stride;
    for(UINTN i=0;i<bytes;i+=stride){
        EFI_MEMORY_DESCRIPTOR *d=(EFI_MEMORY_DESCRIPTOR*)(memory_map+i);
        UINT64 start=d->PhysicalStart, pages=d->NumberOfPages;
        if(start%4096 || !pages || pages>((~(UINT64)0-start)>>12))fail("map span");
        UINT64 end=start+(pages<<12);
        for(UINTN j=0;j<i;j+=stride){
            EFI_MEMORY_DESCRIPTOR *other=(EFI_MEMORY_DESCRIPTOR*)(memory_map+j);
            if(other->PhysicalStart<end && start<other->PhysicalStart+(other->NumberOfPages<<12))
                fail("overlapping map");
        }
        if(d->Type!=EfiConventionalMemory || (d->Attribute & EFI_MEMORY_RUNTIME))continue;
        free_pages+=pages;
        if(pages>largest_pages)largest_pages=pages;
    }
    if(!free_pages || free_pages>0xffffffffu)fail("probe page range");
}

#ifdef PROBE_ONLY
static void report_memory(void){
    say("AIOS MAP ");number(descriptors);
    say(" ");number(free_pages);
    say(" ");number(largest_pages);
    say("\r\n");
}
#endif
