// One precompiled program per supported prompt shape. Decode reuses the
// ordinary chooser, GPU continuation ranges and private bank parity.
namespace sequence {
struct Command {
    int shader;
    unsigned threads,mask;
    size_t offset[8];
};
#include "sequence.inc"
struct Program {
    using Indirect=id<MTLIndirectCommandBuffer>;
    vector<Pipe> pipes;
    Indirect small=nil,large=nil;
    unsigned hits[2]={};
#ifdef AIOS_SEQUENCE_SHORT
#ifndef AIOS_STEP_PROGRAM
#error Short prompts require compiled feedback
#endif
    Indirect shortPrograms[4]={};
    unsigned shortHits[5]={};
#endif
    Program(id<MTLDevice> d,MTLIndirectCommandBufferDescriptor* desc,const filesystem::path& root,
            const vector<Pipe>& scalar,Buffer data,Buffer state,Buffer tape,Buffer ranges,Buffer status){
        for(unsigned i=0;i<kernelCount;i++)
            pipes.push_back(strictPipe(d,root,"seq"+to_string(i),128,true));
#ifdef AIOS_SEQUENCE_VARIABLE
        desc.maxKernelBufferBindCount=10;
#else
        desc.maxKernelBufferBindCount=9;
#endif
        auto make=[&](const auto& ops){
            check(size(ops)+2<=8192,"sequence command limit");
            auto icb=[d newIndirectCommandBufferWithDescriptor:desc maxCommandCount:size(ops) options:0];
            check(icb,"sequence program");
            for(unsigned k=0;k<size(ops);k++){
                auto& op=ops[k];
                auto c=[icb indirectComputeCommandAtIndex:k];
                bool reuse=op.shader<0;
                unsigned j=reuse?unsigned(-1-op.shader):0;
                check(c && j<size(calls),"sequence command");
                auto p=reuse?scalar.at(calls[j].kernel):pipes.at(op.shader);
                [c setComputePipelineState:p];
                [c setBarrier];
#ifdef AIOS_SEQUENCE_VARIABLE
                if(!reuse && k)[c setKernelBuffer:tape offset:0 atIndex:9];
#endif
                if(!k){
                    [c setKernelBuffer:tape offset:0 atIndex:0];
                    [c setKernelBuffer:ranges offset:0 atIndex:1];
                }
                for(unsigned a=0;a<8;a++){
                    auto off=op.offset[a];
                    if(off==SIZE_MAX)continue;
                    Buffer b=(op.mask&(1u<<a))?state:data;
                    check(off<b.length,"sequence binding");
                    [c setKernelBuffer:b offset:off atIndex:a];
                }
                [c setKernelBuffer:status offset:0 atIndex:(reuse?5:8)];
                auto threads=reuse?calls[j].threads:op.threads;
                check(threads>0,"sequence extent");
                unsigned group=min(128u,threads);
#ifdef AIOS_SEQUENCE_SPREAD
                if(!reuse && matrixKernel[op.shader]){
                    check(threads%32==0 && p.threadExecutionWidth==32,"matrix group");
                    group=32;
                }
#endif
                [c concurrentDispatchThreads:MTLSizeMake(threads,1,1)
                    threadsPerThreadgroup:MTLSizeMake(group,1,1)];
            }
            fprintf(stderr,"sequence commands=%zu data_bytes=%zu\n",size(ops)+2,data.length);
            return icb;
        };
#ifdef AIOS_SEQUENCE_SHORT
        shortPrograms[0]=make(code2);
        shortPrograms[1]=make(code4);
        shortPrograms[2]=make(code8);
        shortPrograms[3]=make(code16);
#endif
        small=make(code32);
#ifdef AIOS_SEQUENCE_64
        large=make(code64);
#endif
    }
    bool encode(id<MTLComputeCommandEncoder> e,unsigned n,Indirect feedback){
#ifdef AIOS_SEQUENCE_SHORT
        if(n==1){
            // The host can use its real feedback program on a reset bank.
            shortHits[0]++;
            return false;
        }
        if(n<=16){
            unsigned j=n<=2?0:n<=4?1:n<=8?2:3;
            constexpr size_t lengths[]={size(code2),size(code4),size(code8),size(code16)};
            [e executeCommandsInBuffer:shortPrograms[j] withRange:NSMakeRange(0,lengths[j])];
            shortHits[j+1]++;
            [e executeCommandsInBuffer:feedback withRange:NSMakeRange(size(calls),2)];
            return true;
        }
#elif defined(AIOS_SEQUENCE_VARIABLE)
        if(n<7)return false;
#endif
#ifdef AIOS_SEQUENCE_VARIABLE
        n=n<=32?32:64;
#endif
        if(n==32){
            [e executeCommandsInBuffer:small withRange:NSMakeRange(0,size(code32))];
            hits[0]++;
        }
#ifdef AIOS_SEQUENCE_64
        else if(n==64){
            [e executeCommandsInBuffer:large withRange:NSMakeRange(0,size(code64))];
            hits[1]++;
        }
#endif
        else return false;
        [e executeCommandsInBuffer:feedback withRange:NSMakeRange(size(calls),2)];
        return true;
    }
};
}
