#pragma once
// The prefix bank is copied just once per branch. Physical bank zero
// holds that state initially. Each feedback level exchanges bank roles.
namespace depth {
struct Op { unsigned kernel,threads,roles,errorPort; size_t offsets[8]; };
#include "depth.inc"
static_assert(width==8 && io>=2*stride && io+scores.n<=pitch && size(code)+width<=8192);

#ifdef AIOS_BRANCH_PATCH
struct Patch { unsigned index,k4,n4,k8,n8; };
#include AIOS_BRANCH_PATCH
#ifndef AIOS_WIDTH_POLICY
inline string projectionName(unsigned j){return string(family)+to_string(j);}
#endif
#endif

#ifdef AIOS_BRANCH_METER
#include "branch_meter.hpp"
#endif
struct Program {
#ifdef AIOS_BRANCH_METER
    BranchMeter meter;
#endif
    Buffer rows,done;
#ifdef AIOS_BRANCH_PANEL
    Buffer packed;
#endif
#ifdef AIOS_BRANCH_PICK
    Buffer partial;
    Pipe picks[2];
    static constexpr unsigned selectors(unsigned){return 2;}
#else
    static constexpr unsigned selectors(unsigned b){return b;}
#endif
    id<MTLIndirectCommandBuffer> icb[2][2];
    vector<Pipe> kernels;

    Program(id<MTLDevice> device,const filesystem::path& root,Buffer data,Buffer status,
            Buffer results,size_t resultSize,auto shared){
        check(width*pitch+data.length+privateBytes<device.recommendedMaxWorkingSetSize,"depth working set");
#ifdef AIOS_BRANCH_METER
        meter.setup(device);
#endif
        rows=[device newBufferWithLength:width*pitch options:MTLResourceStorageModePrivate];
        check(rows,"depth storage");
#ifdef AIOS_BRANCH_PANEL
        static_assert(size(panelOffsets)+1==size(patches));
        check(width*pitch+data.length+privateBytes+panelBytes<device.recommendedMaxWorkingSetSize,
              "panel working set");
        packed=shared(panelBytes);
        load(root/"panel.bin",static_cast<unsigned char*>(packed.contents),panelBytes,panelDigest);
#endif
        done=shared(width*sizeof(unsigned));
#ifdef AIOS_BRANCH_PICK
        check(resultSize==sizeof(Tape)+4,"selector ABI");
        partial=shared(width*128*8);
        for(unsigned i=0;i<2;i++)picks[i]=strictPipe(device,root,"branch_pick"+to_string(i),128,true);
#endif
        for(unsigned j=0;j<count;j++)
            kernels.push_back(strictPipe(device,root,"depth"+to_string(j),j+1==count?256:128,true));
#ifdef AIOS_BRANCH_PATCH
        vector<Pipe> replacements;
        for(unsigned j=0;j<alternatives;j++)
            replacements.push_back(strictPipe(device,root,projectionName(j),128,true));
        fprintf(stderr,"%s projection patches=%zu ",family,size(patches));
#endif
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers=NO;
        desc.inheritPipelineState=NO;
        desc.maxKernelBufferBindCount=10;
        for(unsigned b:{4u,8u})for(unsigned bank=0;bank<2;bank++){
            auto program=[device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:size(code)+b options:0];
            check(program,"depth program");
            icb[b/4-1][bank]=program;
            unsigned cursor=0;
            auto op=[&](Pipe p){
                auto c=[program indirectComputeCommandAtIndex:cursor++];
                check(c && p.supportIndirectCommandBuffers,"depth command");
                [c setComputePipelineState:p];
                [c setBarrier];
                return c;
            };
#ifdef AIOS_BRANCH_PATCH
            unsigned next=0;
#endif
            for(auto& h:code){
                check(h.kernel<count-1 && h.threads>0,"depth shader");
                auto pipe=kernels.at(h.kernel);
#ifdef AIOS_BRANCH_PANEL
                size_t panelOffset=SIZE_MAX;
#endif
                size_t threads=size_t(h.threads)*b;
#ifdef AIOS_BRANCH_PATCH
                if(next<size(patches) && patches[next].index==cursor){
                    const auto& p=patches[next++];
#ifdef AIOS_BRANCH_PANEL
                    if(b==8 && next<=size(panelOffsets)){
                        panelOffset=panelOffsets[next-1];
                        check(h.offsets[1]==panelSources[next-1] && p.k8-narrow::alternatives<panelUnits,
                              "panel binding");
                    }
#endif
                    pipe=replacements.at(b==4?p.k4:p.k8);
                    threads=b==4?p.n4:p.n8;
                    check(threads && threads%32==0 && h.errorPort==5,"projection grid");
                }
#endif
                auto c=op(pipe);
                for(unsigned j=0;j<8;j++){
                    size_t off=h.offsets[j];
                    if(off==SIZE_MAX)continue;
                    auto role=(h.roles>>(2*j))&3;
                    if(!role){
                        check(off<weights,"depth weight");
#ifdef AIOS_BRANCH_PANEL
                        if(j==1 && panelOffset!=SIZE_MAX){
                            [c setKernelBuffer:packed offset:panelOffset atIndex:j];
                            continue;
                        }
#endif
                        [c setKernelBuffer:data offset:off atIndex:j];
                    }else{
                        if(role<3){
                            check(off<stride,"depth bank offset");
                            off+=(role==1?bank:1-bank)*stride;
                        }else check(off>=2*stride && off<pitch,"depth scratch");
                        [c setKernelBuffer:rows offset:off atIndex:j];
                    }
                }
                [c setKernelBuffer:status offset:0 atIndex:h.errorPort];
                [c setKernelBuffer:done offset:0 atIndex:9];
                [c concurrentDispatchThreads:MTLSizeMake(threads,1,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            }
#ifdef AIOS_BRANCH_PATCH
            check(next==size(patches),"projection coverage");
#endif
#ifdef AIOS_BRANCH_PICK
            for(unsigned i=0;i<2;i++){
                auto c=op(picks[i]);
                [c setKernelBuffer:rows offset:io atIndex:0];
                [c setKernelBuffer:results offset:0 atIndex:1];
                [c setKernelBuffer:status offset:0 atIndex:2];
                [c setKernelBuffer:done offset:0 atIndex:3];
                [c setKernelBuffer:partial offset:0 atIndex:4];
                [c concurrentDispatchThreadgroups:MTLSizeMake(i?b:b*128,1,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            }
#else
            for(unsigned j=0;j<b;j++){
                auto c=op(kernels.back());
                [c setKernelBuffer:rows offset:j*pitch+io atIndex:0];
                [c setKernelBuffer:results offset:j*resultSize atIndex:1];
                [c setKernelBuffer:status offset:0 atIndex:2];
                [c setKernelBuffer:done offset:j*sizeof(unsigned) atIndex:3];
                [c concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            }
#endif
            check(cursor==size(code)+selectors(b),"depth length");
        }
        fprintf(stderr,"depth private=%zu commands=%zu+branches\n",width*pitch,size(code));
    }

    void encode(id<MTLCommandBuffer> cmd,auto encoder,Buffer results,Buffer state,size_t offset,
                Buffer ranked,size_t choiceSize,unsigned b,unsigned k){
        memset(done.contents,0,done.length);
#ifdef AIOS_BRANCH_PATCH
        // Unused matrix lanes perform zero MACs and cannot commit output.
        auto flags=static_cast<unsigned*>(done.contents);
        fill(flags+b,flags+width,1u);
#endif
        auto stage=[cmd blitCommandEncoder];
        check(stage,"depth staging");
        for(unsigned j=0;j<b;j++){
            [stage copyFromBuffer:state sourceOffset:offset toBuffer:rows destinationOffset:j*pitch size:stride];
            [stage copyFromBuffer:ranked sourceOffset:j*choiceSize toBuffer:rows destinationOffset:j*pitch+io size:8];
        }
        [stage endEncoding];
#ifdef AIOS_BRANCH_METER
        auto resources=[&](id<MTLComputeCommandEncoder> e){
#ifdef AIOS_BRANCH_PICK
            [e useResource:partial usage:MTLResourceUsageRead|MTLResourceUsageWrite];
#endif
            for(Buffer buf:{rows,done,results})
                [e useResource:buf usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        };
        check(k>=2,"meter depth");
        auto run=[&](unsigned start,unsigned stop){
            if(start>=stop)return;
            auto e=encoder();
            resources(e);
            for(unsigned i=start;i<stop;i++)
                [e executeCommandsInBuffer:icb[b/4-1][i%2] withRange:NSMakeRange(0,size(code)+selectors(b))];
            [e endEncoding];
        };
        run(0,1);
        meter.encode(cmd,icb[b/4-1][1],selectors(b),encoder,resources);
        run(2,k);
#else
        auto e=encoder();
#ifdef AIOS_BRANCH_PANEL
        if(b==8)[e useResource:packed usage:MTLResourceUsageRead];
#endif
#ifdef AIOS_BRANCH_PICK
        [e useResource:partial usage:MTLResourceUsageRead|MTLResourceUsageWrite];
#endif
        for(Buffer buffer:{rows,done,results})
            [e useResource:buffer usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        for(unsigned i=0;i<k;i++)
            [e executeCommandsInBuffer:icb[b/4-1][i%2] withRange:NSMakeRange(0,size(code)+selectors(b))];
        [e endEncoding];
#endif
    }

#ifdef AIOS_SEQUENCE_DUMP
    void dump(id<MTLCommandBuffer> cmd,Buffer frames,size_t frame,unsigned b,size_t offset){
        auto blit=[cmd blitCommandEncoder];
        check(blit,"depth snapshots");
        for(unsigned j=0;j<b;j++){
            [blit copyFromBuffer:rows sourceOffset:j*pitch toBuffer:frames
                destinationOffset:j*frame+offset size:stride];
            [blit copyFromBuffer:rows sourceOffset:j*pitch+stride toBuffer:frames
                destinationOffset:j*frame+stride-offset size:stride];
            [blit copyFromBuffer:rows sourceOffset:j*pitch+io toBuffer:frames
                destinationOffset:j*frame+2*stride size:scores.n];
        }
        [blit endEncoding];
    }
#endif
};
}
