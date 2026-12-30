// E392. An opt-in request, never a claim that pages were physically pinned.
// Keep the original resource declarations on each compute encoder.
#pragma once
#ifndef AIOS_SEQUENCE_SHORT
#error The residency probe requires the E390 short-prompt image
#endif

struct ResidencyProbe {
    id<MTLResidencySet> set=nil;
    id<MTLCommandQueue> attached=nil;
    bool renew=false;

    ResidencyProbe(id<MTLDevice> device,id<MTLCommandQueue> queue,Buffer data,Buffer state,
                   Buffer status,Buffer tape,
                   Buffer ranges,Buffer scratch,const tile::Program& grouped,
                   const sequence::Program& seq,
                   id<MTLIndirectCommandBuffer> __strong (&programs)[programCount][2]){
        const char* value=getenv("AIOS_HOLD");
        string mode=value?value:"";
        renew=mode=="renew";
        bool buffers=mode=="buffers" || mode=="both" || mode=="queue" || renew;
        bool indirect=mode=="commands" || mode=="both";
        check(mode=="off" || buffers || indirect,"residency mode");
        if(buffers || indirect){
            auto desc=[MTLResidencySetDescriptor new];
            set=[device newResidencySetWithDescriptor:desc error:nullptr];
            check(set,"create residency set");
            if(buffers){
                for(Buffer b:{data,state,status,tape,ranges,scratch})[set addAllocation:b];
            }
            if(indirect){
                for(auto& pair:programs)for(auto& icb:pair)[set addAllocation:icb];
                [set addAllocation:grouped.icb];
                [set addAllocation:seq.small];
                [set addAllocation:seq.large];
                for(auto& icb:seq.shortPrograms)[set addAllocation:icb];
            }
            [set commit];
            check(set.allocationCount==(buffers?6:0)+(indirect?2*programCount+7:0),
                  "residency coverage");
            [set requestResidency];
            if(mode=="queue"){
                attached=queue;
                [attached addResidencySet:set];
            }
        }
        fprintf(stderr,"residency %s allocations %zu bytes %llu\n",value,
                size_t(set.allocationCount),(unsigned long long)set.allocatedSize);
    }

    void completed(){
        // The GPU has finished. Charge both calls before returning the response.
        if(renew){
            [set endResidency];
            [set requestResidency];
        }
    }

    ~ResidencyProbe(){
        if(attached)[attached removeResidencySet:set];
        [set endResidency];
    }
};
