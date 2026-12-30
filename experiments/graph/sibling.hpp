#pragma once
// One step from the immutable incoming bank, with one private row per root.
namespace siblings {
struct Op {
    unsigned shared,threads,independent,allThreads,roles,errorPort;
    size_t offsets[8];
};
#include "sibling.inc"
constexpr unsigned length=size(code)+width;
static_assert(width==8 && length<=8192 && io>=stride && io+scores.n<=pitch);

struct Program {
    Buffer rows;
    id<MTLIndirectCommandBuffer> icb[2];
    vector<Pipe> kernels;
    bool reverse=false;
    unsigned row(unsigned j) const {return reverse?width-1-j:j;}

    Program(id<MTLDevice> device,const filesystem::path& root,Buffer data,Buffer state,Buffer status,
            Buffer results,size_t resultSize){
#ifdef AIOS_SEQUENCE_DUMP
        reverse=getenv("AIOS_REVERSE_ROWS")!=nullptr;
#endif
        check(width*pitch+data.length+state.length<device.recommendedMaxWorkingSetSize,"sibling working set");
        rows=[device newBufferWithLength:width*pitch options:MTLResourceStorageModePrivate];
        check(rows,"sibling storage");
        for(unsigned j=0;j<count;j++)
            kernels.push_back(strictPipe(device,root,"sibling"+to_string(j),128,true));
        auto choose=strictPipe(device,root,"choose",256,true);
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers=NO;
        desc.inheritPipelineState=NO;
        desc.maxKernelBufferBindCount=9;
        for(unsigned bank=0;bank<2;bank++){
            auto program=[device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:length options:0];
            check(program,"sibling program");
            icb[bank]=program;
            unsigned cursor=0;
            auto op=[&](Pipe p){
                auto c=[program indirectComputeCommandAtIndex:cursor++];
                check(c && p.supportIndirectCommandBuffers,"sibling command");
                [c setComputePipelineState:p];
                [c setBarrier];
                return c;
            };
            for(auto& h:code){
#ifdef AIOS_SEPARATE
                auto c=op(kernels.at(h.independent));
                auto threads=h.allThreads;
#else
                auto c=op(kernels.at(h.shared));
                auto threads=h.threads;
#endif
                for(unsigned j=0;j<8;j++){
                    size_t off=h.offsets[j];
                    if(off==SIZE_MAX)continue;
                    auto role=(h.roles>>(2*j))&3;
                    check(role<3 && off<(role==0?weights:role==1?stride:pitch),"sibling offset");
                    Buffer source=role==0?data:role==1?state:rows;
                    [c setKernelBuffer:source offset:off+(role==1?bank*stride:0) atIndex:j];
                }
                [c setKernelBuffer:status offset:0 atIndex:h.errorPort];
                [c concurrentDispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            }
            for(unsigned j=0;j<width;j++){
                auto c=op(choose);
                [c setKernelBuffer:rows offset:row(j)*pitch+io atIndex:0];
                [c setKernelBuffer:results offset:j*resultSize atIndex:1];
                [c setKernelBuffer:status offset:0 atIndex:2];
                [c concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            }
            check(cursor==length,"sibling length");
        }
        fprintf(stderr,"sibling width=%zu private=%zu commands=%u reverse=%d\n",width,width*pitch,length,reverse);
    }
};
}
