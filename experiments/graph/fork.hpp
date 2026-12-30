#pragma once
// Evaluate explicit alternatives from one fresh causal prefix. Only the
// read bank must survive a branch. The other bank is fully overwritten.
#ifdef AIOS_SIBLING
#include "sibling.hpp"
#elif defined(AIOS_DEPTH)
#ifdef AIOS_LEAN
#include "lean.hpp"
#else
#include "depth.hpp"
#endif
#endif
namespace forked {
constexpr unsigned maxBranches=8;
struct Input { Tape tape; unsigned pad; int64_t token; };
struct Result { Tape tape; float score; };
static_assert(sizeof(Tape)%4==0 && offsetof(Input,token)%8==0);
constexpr size_t frame=2*stride+scores.n;

template<class Programs>
void run(const filesystem::path& root,id<MTLDevice> device,id<MTLCommandQueue> queue,sequence::Program& seq,
         Programs& programs,unsigned length,Buffer data,Buffer state,Buffer tape,
         Buffer ranges,Buffer status,Buffer scratch,size_t input,auto shared){
    auto seeds=shared(maxBranches*sizeof(Input));
    auto results=shared(maxBranches*sizeof(Result));
    auto src=static_cast<Input*>(seeds.contents);
    auto out=static_cast<Result*>(results.contents);
    auto mem=static_cast<unsigned char*>(data.contents);
    Buffer savedBank=nil;
#ifdef AIOS_RANK
    struct Choice { int64_t id; float score; unsigned pad; };
    static_assert(sizeof(Choice)==16);
    constexpr unsigned parts=(vocab+1023)/1024;
    auto rank=strictPipe(device,root,"fork_rank",256);
    auto partial=shared(parts*maxBranches*sizeof(Choice));
    auto ranked=shared(maxBranches*sizeof(Choice));
    auto options=static_cast<Choice*>(ranked.contents);
#else
    auto options=out;
#endif
#ifdef AIOS_SEQUENCE_DUMP
    auto frames=shared(maxBranches*frame);
#endif
#ifdef AIOS_SIBLING
    siblings::Program batch(device,root,data,state,status,results,sizeof(Result));
#elif defined(AIOS_DEPTH)
#ifdef AIOS_LEAN
    lean::Program batch(device,root,data,state,status,results,sizeof(Result),shared);
#ifndef AIOS_SEQUENCE_DUMP
    Buffer frames=nil;
#endif
#else
    depth::Program batch(device,root,data,status,results,sizeof(Result),shared);
#endif
#endif
    unsigned jobs=0,branches=0;
    while(true)@autoreleasepool{
        unsigned header[4];
        size_t bytes=fread(header,1,sizeof(header),stdin);
        if(!bytes && feof(stdin))break;
        check(bytes==sizeof(header),"truncated header");
        auto [n,b,k,eos]=header;
        check(jobs<64,"submission limit");
        check(n && n<=63 && b && b<=maxBranches && k && k<=63 &&
              n+b*k<=64 && (eos<vocab || eos==UINT32_MAX),"fork bounds");
#ifdef AIOS_SIBLING
        check(b==siblings::width && k==1,"sibling shape");
#elif defined(AIOS_DEPTH)
        check(b==4 || b==8,"depth width");
#endif
        unsigned ids[64];
#ifdef AIOS_RANK
        unsigned tokens=n;
#else
        unsigned tokens=n+b;
#endif
        check(fread(ids,4,tokens,stdin)==tokens,"truncated IDs");
        for(unsigned j=0;j<tokens;j++)check(ids[j]<vocab,"token out of range");
        auto start=Clock::now();
#ifndef AIOS_DEPTH
        const bool backup=b>1 && k>1;
        if(backup && !savedBank){
            savedBank=[device newBufferWithLength:stride options:MTLResourceStorageModePrivate];
            check(savedBank,"fork storage");
        }
#endif
        auto t=static_cast<Tape*>(tape.contents);
        *t=Tape{n,1,UINT32_MAX,1,0,0,vocab,64,length,{},{}};
        copy_n(ids,n,t->prompt);
        *reinterpret_cast<int64_t*>(mem+input)=ids[0];
        *static_cast<unsigned*>(status.contents)=0;
        memset(ranges.contents,0,ranges.length);
        auto cmd=[queue commandBuffer];
        auto clear=[cmd blitCommandEncoder];
        check(clear,"reset");
        [clear fillBuffer:state range:NSMakeRange(0,state.length) value:0];
        [clear endEncoding];
        auto encoder=[&](MTLComputePassDescriptor* desc=nil){
            auto e=desc?[cmd computeCommandEncoderWithDescriptor:desc]:[cmd computeCommandEncoder];
            check(e,"encoder");
            id<MTLResource> rw[]={data,state,status,tape,ranges,scratch};
            [e useResources:rw count:6 usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            return e;
        };
        auto prefix=encoder();
        if(!seq.encode(prefix,n,programs[Full][(n-1)%2])){
            check(n==1,"prefix route");
            [prefix executeCommandsInBuffer:programs[variants][0] withRange:NSMakeRange(0,length)];
        }
        [prefix endEncoding];
#ifdef AIOS_RANK
        for(unsigned pass=0;pass<2;pass++){
            auto e=[cmd computeCommandEncoder];
            check(e,"rank encoder");
            unsigned query[]={pass?parts*b:vocab,b,eos,pass};
            [e setComputePipelineState:rank];
            [e setBuffer:data offset:scores.off atIndex:0];
            [e setBuffer:partial offset:0 atIndex:1];
            [e setBuffer:ranked offset:0 atIndex:2];
            [e setBytes:query length:sizeof(query) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(pass?1:parts,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e endEncoding];
        }
#endif
        const size_t offset=(n%2)*stride;
#ifdef AIOS_DEPTH
        for(unsigned j=0;j<b;j++){
            out[j].tape=Tape{1,k,eos,1,0,0,vocab,64,length,{},{}};
            fill_n(out[j].tape.output,64,UINT32_MAX);
        }
#ifdef AIOS_LEAN
        batch.encode(cmd,encoder,offset,ranked,sizeof(Choice),b,k,frames,frame);
#else
        batch.encode(cmd,encoder,results,state,offset,ranked,sizeof(Choice),b,k);
#ifdef AIOS_SEQUENCE_DUMP
        batch.dump(cmd,frames,frame,b,offset);
#endif
#endif
#elif defined(AIOS_SIBLING)
        auto stage=[cmd blitCommandEncoder];
        check(stage,"sibling staging");
        for(unsigned j=0;j<b;j++){
            out[j].tape=Tape{1,1,eos,1,0,0,vocab,64,length,{},{}};
            fill_n(out[j].tape.output,64,UINT32_MAX);
            [stage copyFromBuffer:ranked sourceOffset:j*sizeof(Choice) toBuffer:batch.rows
                destinationOffset:batch.row(j)*siblings::pitch+siblings::io size:8];
        }
        [stage endEncoding];
        auto execute=encoder();
        [execute useResource:batch.rows usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        [execute useResource:results usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        [execute executeCommandsInBuffer:batch.icb[n%2] withRange:NSMakeRange(0,siblings::length)];
        [execute endEncoding];
#ifdef AIOS_SEQUENCE_DUMP
        auto capture=[cmd blitCommandEncoder];
        check(capture,"sibling snapshots");
        for(unsigned j=0;j<b;j++){
            size_t base=batch.row(j)*siblings::pitch;
            [capture copyFromBuffer:state sourceOffset:offset toBuffer:frames
                destinationOffset:j*frame+offset size:stride];
            [capture copyFromBuffer:batch.rows sourceOffset:base toBuffer:frames
                destinationOffset:j*frame+stride-offset size:stride];
            [capture copyFromBuffer:batch.rows sourceOffset:base+siblings::io toBuffer:frames
                destinationOffset:j*frame+2*stride size:scores.n];
        }
        [capture endEncoding];
#endif
#else
        for(unsigned j=0;j<b;j++){
            auto& seed=src[j];
            seed.tape=Tape{1,k,eos,1,0,0,vocab,64,length,{},{}};
            fill_n(seed.tape.output,64,UINT32_MAX);
#ifndef AIOS_RANK
            seed.token=ids[n+j];
#endif
            auto blit=[cmd blitCommandEncoder];
            check(blit,"branch staging");
            if(!j){
#ifndef AIOS_RANK
                for(unsigned h=0;h<b;h++)
                    [blit copyFromBuffer:data sourceOffset:scores.off+4*ids[n+h]
                        toBuffer:results destinationOffset:h*sizeof(Result)+offsetof(Result,score) size:4];
#endif
                if(backup)[blit copyFromBuffer:state sourceOffset:offset toBuffer:savedBank destinationOffset:0 size:stride];
            }else if(backup){
                [blit copyFromBuffer:savedBank sourceOffset:0 toBuffer:state destinationOffset:offset size:stride];
            }
            [blit copyFromBuffer:seeds sourceOffset:j*sizeof(Input) toBuffer:tape destinationOffset:0 size:sizeof(Tape)];
#ifdef AIOS_RANK
            [blit copyFromBuffer:ranked sourceOffset:j*sizeof(Choice) toBuffer:data destinationOffset:input size:8];
#else
            [blit copyFromBuffer:seeds sourceOffset:j*sizeof(Input)+offsetof(Input,token)
                toBuffer:data destinationOffset:input size:8];
#endif
            [blit fillBuffer:ranges range:NSMakeRange(0,ranges.length) value:0];
            [blit endEncoding];
            auto e=encoder();
            [e executeCommandsInBuffer:programs[variants][n%2] withRange:NSMakeRange(0,length)];
            for(unsigned i=1;i<k;i++)
                [e executeCommandsInBuffer:programs[variants][(n+i)%2] indirectBuffer:ranges
                    indirectBufferOffset:(i-1)*sizeof(Range)];
            [e endEncoding];
            auto capture=[cmd blitCommandEncoder];
            check(capture,"branch result");
            [capture copyFromBuffer:tape sourceOffset:0 toBuffer:results destinationOffset:j*sizeof(Result) size:sizeof(Tape)];
#ifdef AIOS_SEQUENCE_DUMP
            [capture copyFromBuffer:state sourceOffset:0 toBuffer:frames destinationOffset:j*frame size:2*stride];
            [capture copyFromBuffer:data sourceOffset:scores.off toBuffer:frames destinationOffset:j*frame+2*stride size:scores.n];
#endif
            [capture endEncoding];
        }
#endif
        [cmd commit];
        [cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(status.contents),"dispatch");
#ifdef AIOS_BRANCH_METER
        batch.meter.resolve(device,b,1000*(cmd.GPUEndTime-cmd.GPUStartTime));
#endif
        for(unsigned j=0;j<b;j++){
            const Tape& a=out[j].tape;
#ifdef AIOS_RANK
            check(options[j].id>=0 && options[j].id<vocab && options[j].id!=eos &&
                  (!j || options[j-1].score>options[j].score ||
                   (options[j-1].score==options[j].score && options[j-1].id<options[j].id)),"top IDs");
#endif
            check(isfinite(options[j].score) && a.count && a.count<=k && a.seen==a.count &&
                  a.enabled+1==a.count && (a.count==k || a.output[a.count-1]==eos),"branch cursor");
            for(unsigned i=0;i<64;i++)
                check(i<a.count ? a.output[i]<vocab && (i+1==a.count || a.output[i]!=eos)
                                : a.output[i]==UINT32_MAX,"branch result");
        }
#ifdef AIOS_HALT
        unsigned steps=0,tokensOut=0;
        for(unsigned j=0;j<b;j++){
            steps=max(steps,out[j].tape.count);
            tokensOut+=out[j].tape.count;
        }
        batch.verify(steps,tokensOut);
#endif
        double ms=chrono::duration<double,milli>(Clock::now()-start).count();
#ifdef AIOS_SEQUENCE_DUMP
        check(fwrite(frames.contents,1,b*frame,stdout)==b*frame,"fork snapshots");
#endif
        printf("1 %u %.6f %.6f",b,ms,1000*(cmd.GPUEndTime-cmd.GPUStartTime));
        for(unsigned j=0;j<b;j++){
            const auto& a=out[j];
#ifdef AIOS_RANK
            printf(" %u",unsigned(options[j].id));
#endif
            printf(" %.9g %u",options[j].score,a.tape.count);
            for(unsigned i=0;i<a.tape.count;i++)printf(" %u",a.tape.output[i]);
        }
        printf("\n");
        check(!fflush(stdout),"flush");
        jobs++;
        branches+=b;
    }
    check(jobs && !ferror(stdin),"missing request");
#ifdef AIOS_HALT
    fprintf(stderr,"halt requested=%u executed=%u useful=%u commands=%u\n",
            batch.requested,batch.executed,batch.useful,batch.issued);
#endif
    fprintf(stderr,"fork jobs=%u submissions=%u waits=%u branches=%u backup=%zu\n",
            jobs,jobs,jobs,branches,size_t(savedBank.length));
}
}
