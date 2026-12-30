#pragma once
// E401. Each worker owns just one request shape at a time. All prior
// submissions have finished before a change of width or scratch size.
namespace lean {
struct Op {
    unsigned first,next,threads,roles,errorPort,copy,old,vectors;
    size_t offsets[8];
};
#include "lean.inc"
static_assert(io>=stride && io+scores.n<=pitch && size(code)+saves+8<=8192);

#ifdef AIOS_HALT
struct Span {unsigned start,length;};
struct Progress {
    unsigned width,limit,commands,levels;
    Span ranges[64];
};
static_assert(sizeof(Span)==sizeof(Range) && offsetof(Progress,ranges)==16);
#endif

struct Program {
#ifdef AIOS_HALT
    Buffer progress;
    Pipe gate;
    unsigned requested=0,executed=0,useful=0,issued=0;
    void verify(unsigned steps,unsigned tokens){
        auto p=static_cast<const Progress*>(progress.contents);
        check(p->levels==steps && p->levels<=p->limit && p->width==width &&
              p->commands==length(true),"executed depth");
        for(unsigned i=0;i<64;i++)
            check(!p->ranges[i].start && p->ranges[i].length==(i+1<steps?p->commands:0),
                  "indirect range");
        requested+=width*p->limit;
        executed+=width*steps;
        useful+=tokens;
        issued+=length(false)+(steps-1)*length(true);
    }
#endif
    id<MTLDevice> device;
    Buffer data,state,status,results,rows,temp,done;
    size_t resultSize;
    unsigned width=0;
    vector<Pipe> kernels;
    id<MTLIndirectCommandBuffer> icb[3];

    Program(id<MTLDevice> dev,const filesystem::path& root,Buffer d,Buffer s,Buffer err,
            Buffer output,size_t bytes,auto shared):device(dev),data(d),state(s),status(err),
            results(output),resultSize(bytes),done(shared(8*sizeof(unsigned))){
#ifdef AIOS_HALT
        progress=shared(sizeof(Progress));
        gate=strictPipe(device,root,"halt",1,true);
#endif
        for(unsigned j=0;j<count;j++)
            kernels.push_back(strictPipe(device,root,"lean"+to_string(j),j+1==count?256:128,true));
    }

    unsigned length(bool later) const {
        unsigned n=size(code)+width+(later?saves:0);
#ifdef AIOS_HALT
        static_assert(size(code)+saves+8+1<=8192);
        ++n;
#endif
        return n;
    }
    void bind(unsigned slot){
        bool later=slot==2;
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers=NO;
        desc.inheritPipelineState=NO;
        desc.maxKernelBufferBindCount=10;
        auto program=[device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:length(later) options:0];
        check(program,"lean program");
        icb[slot]=program;
        unsigned cursor=0;
        auto emit=[&](Pipe p){
            auto c=[program indirectComputeCommandAtIndex:cursor++];
            check(c && p.supportIndirectCommandBuffers,"lean command");
            [c setComputePipelineState:p];
            [c setBarrier];
            return c;
        };
        auto op=[&](unsigned j){return emit(kernels.at(j));};
        auto launch=[&](auto c,size_t n){
            [c setKernelBuffer:done offset:0 atIndex:9];
            [c concurrentDispatchThreads:MTLSizeMake(n*width,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        };
        for(auto& h:code){
            if(later && h.vectors){
                check(h.old+16*h.vectors<=stride && 16*h.vectors<=scratch,"field extent");
                auto c=op(h.copy);
                [c setKernelBuffer:rows offset:h.old atIndex:0];
                [c setKernelBuffer:temp offset:0 atIndex:1];
                launch(c,h.vectors);
            }
            auto c=op(later?h.next:h.first);
            for(unsigned j=0;j<8;j++){
                size_t off=h.offsets[j];
                if(off==SIZE_MAX)continue;
                unsigned role=(h.roles>>(2*j))&3;
                Buffer source=rows;
                if(role==0){
                    check(off<weights,"lean constant");
                    source=data;
                }else if(role==2){
                    check(off<pitch,"lean row");
                }else if(!later){
                    check(off<stride,"lean prefix");
                    source=state;
                    off+=slot*stride;
                }else if(role==3){
                    check(h.vectors && off==h.old,"staged field");
                    source=temp;
                    off=0;
                }
                [c setKernelBuffer:source offset:off atIndex:j];
            }
            [c setKernelBuffer:status offset:0 atIndex:h.errorPort];
            launch(c,h.threads);
        }
        for(unsigned j=0;j<width;j++){
            auto c=op(count-1);
            [c setKernelBuffer:rows offset:j*pitch+io atIndex:0];
            [c setKernelBuffer:results offset:j*resultSize atIndex:1];
            [c setKernelBuffer:status offset:0 atIndex:2];
            [c setKernelBuffer:done offset:j*sizeof(unsigned) atIndex:3];
            [c concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
#ifdef AIOS_HALT
        auto decide=emit(gate);
        [decide setKernelBuffer:done offset:0 atIndex:0];
        [decide setKernelBuffer:progress offset:0 atIndex:1];
        [decide concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
#endif
        check(cursor==length(later),"lean length");
    }

    void prepare(unsigned b,bool deep){
        if(width==b && deep==(temp!=nil))return;
        auto start=Clock::now();
        size_t bytes=b*(pitch+(deep?scratch:0));
        check(bytes+data.length+state.length<device.recommendedMaxWorkingSetSize,"lean working set");
        icb[2]=nil;
        temp=nil;
        if(width!=b){
            icb[0]=nil;
            icb[1]=nil;
            rows=nil;
            width=b;
            rows=[device newBufferWithLength:b*pitch options:MTLResourceStorageModePrivate];
            check(rows,"lean storage");
            bind(0);
            bind(1);
        }
        if(deep){
            temp=[device newBufferWithLength:b*scratch options:MTLResourceStorageModePrivate];
            check(temp,"lean temporary");
            bind(2);
        }
        check(rows.length+temp.length==bytes,"lean footprint");
        fprintf(stderr,"lean b=%u deep=%d bytes=%zu setup_ms=%.6f\n",b,deep,bytes,
                chrono::duration<double,milli>(Clock::now()-start).count());
    }

    void encode(id<MTLCommandBuffer> cmd,auto encoder,size_t offset,Buffer ranked,size_t choiceSize,
                unsigned b,unsigned k,Buffer frames,size_t frame){
        prepare(b,k>1);
        memset(done.contents,0,done.length);
#ifdef AIOS_HALT
        *static_cast<Progress*>(progress.contents)=Progress{b,k,length(true),0,{}};
#endif
        auto stage=[cmd blitCommandEncoder];
        check(stage,"lean staging");
        for(unsigned j=0;j<b;j++){
            [stage copyFromBuffer:ranked sourceOffset:j*choiceSize toBuffer:rows destinationOffset:j*pitch+io size:8];
#ifdef AIOS_SEQUENCE_DUMP
            [stage copyFromBuffer:state sourceOffset:offset toBuffer:frames destinationOffset:j*frame+offset size:stride];
#endif
        }
        [stage endEncoding];
        auto begin=[&](){
            auto e=encoder();
            for(Buffer buffer:{rows,done,results})
                [e useResource:buffer usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            if(temp)[e useResource:temp usage:MTLResourceUsageRead|MTLResourceUsageWrite];
#ifdef AIOS_HALT
            [e useResource:progress usage:MTLResourceUsageRead|MTLResourceUsageWrite];
#endif
            return e;
        };
        auto e=begin();
        for(unsigned i=0;i<k;i++){
            unsigned slot=i?2:offset/stride;
#ifdef AIOS_HALT
            if(i)[e executeCommandsInBuffer:icb[slot] indirectBuffer:progress
                indirectBufferOffset:offsetof(Progress,ranges)+(i-1)*sizeof(Span)];
            else
#endif
            [e executeCommandsInBuffer:icb[slot] withRange:NSMakeRange(0,length(i>0))];
#ifdef AIOS_SEQUENCE_DUMP
            [e endEncoding];
            auto audit=[cmd computeCommandEncoder];
            check(audit,"lean audit");
            unsigned q[]={i+1,unsigned(frame/16),unsigned((i%2?offset:stride-offset)/16),0};
            [audit setComputePipelineState:kernels.at(count-2)];
            [audit setBuffer:rows offset:0 atIndex:0];
            [audit setBuffer:frames offset:0 atIndex:1];
            [audit setBuffer:results offset:0 atIndex:2];
            [audit setBytes:q length:sizeof(q) atIndex:3];
            [audit dispatchThreads:MTLSizeMake(b*stride/16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [audit endEncoding];
            if(i+1<k)e=begin();
#endif
        }
#ifdef AIOS_SEQUENCE_DUMP
        auto exportScores=[cmd blitCommandEncoder];
        check(exportScores,"lean final scores");
        for(unsigned j=0;j<b;j++)
            [exportScores copyFromBuffer:rows sourceOffset:j*pitch+io toBuffer:frames
                destinationOffset:j*frame+2*stride size:scores.n];
        [exportScores endEncoding];
#else
        [e endEncoding];
#endif
    }
};
}
