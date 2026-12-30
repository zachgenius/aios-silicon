// Exercise the two archived selectors on adversarial scores outside the model.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <cstring>
#include <string>
using namespace std;
using Pipe=id<MTLComputePipelineState>;
static void check(bool ok,const char* message){
    if(!ok){fprintf(stderr,"%s\n",message);exit(1);}
}
#include "../isa/strict_pipe.hpp"
#define AIOS_TAPE_ONLY
#include "replay.hpp"
struct Result {Tape tape; float score;};

int main(int argc,char** argv){@autoreleasepool{
    check(argc==3,"root and pitch");
    auto d=MTLCreateSystemDefaultDevice();
    auto q=[d newCommandQueue];
    check(q,"queue");
    const unsigned pitch=unsigned(stoul(argv[2]))/4,n=248320;
    check(pitch>=n && pitch<=(1u<<24),"pitch");
    auto make=[&](size_t size){
        auto buf=[d newBufferWithLength:size options:MTLResourceStorageModeShared];
        check(buf,"allocation");
        return buf;
    };
    auto scores=make(8*pitch*4),results=make(8*sizeof(Result)),done=make(32),err=make(4);
    auto partial=make(8*128*8);
    auto data=(float*)scores.contents;
    auto out=(Result*)results.contents;
    auto stop=(unsigned*)done.contents;
    Pipe p[2];
    for(unsigned i=0;i<2;i++)p[i]=strictPipe(d,argv[1],"branch_pick"+to_string(i),128,true);
    for(unsigned b:{4u,8u})for(unsigned test=0;test<4;test++){
        unsigned gold[8]={};
        *(unsigned*)err.contents=0;
        for(unsigned j=0;j<8;j++){
            auto x=data+j*pitch;
            fill_n(x,n,-100.f);
            // Ties within one lane, across lanes, across partitions and at the tail.
            switch((j+test)%5){
            case 0:x[127]=x[128]=x[n-1]=3;break;
            case 1:x[47]=x[47+128*128]=x[50000]=-2;break;
            case 2:x[n-1]=-4;break;
            case 3:x[0]=x[129]=x[30000]=0;break;
            default:break;
            }
            gold[j]=unsigned(max_element(x,x+n)-x);
            stop[j]=j==2;
            if(stop[j])x[100]=NAN;
            out[j]={};
            out[j].score=float(j+10);
            auto& t=out[j].tape;
            t.vocabSize=n;
            t.eos=test==1?gold[j]:UINT32_MAX;
            t.limit=test==2?1:4;
            t.seen=1;
        }
        if(test==3)data[n-1]=INFINITY;
        auto cmd=[q commandBuffer];
        auto e=[cmd computeCommandEncoder];
        for(unsigned i=0;i<2;i++){
            [e setComputePipelineState:p[i]];
            [e setBuffer:scores offset:0 atIndex:0];
            [e setBuffer:results offset:0 atIndex:1];
            [e setBuffer:err offset:0 atIndex:2];
            [e setBuffer:done offset:0 atIndex:3];
            [e setBuffer:partial offset:0 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(i?b:128*b,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted,"dispatch");
        check(*(unsigned*)err.contents==unsigned(test==3),"nonfinite handling");
        for(unsigned j=0;j<8;j++){
            auto t=out[j].tape;
            check(out[j].score==float(j+10),"root changed");
            if(j==2 || j>=b){
                check(!t.count && stop[j]==unsigned(j==2),"row isolation");
                continue;
            }
            if(test==3)continue;
            check(t.count==1 && t.output[0]==gold[j],"argmax");
            check(stop[j]==unsigned(test!=0) && t.enabled==unsigned(!test) &&
                  t.seen==1+unsigned(!test),"cursor");
            if(!test){
                int64_t next;
                memcpy(&next,data+j*pitch,sizeof(next));
                check(next==gold[j],"next input");
            }
        }
    }
    printf("PASS %s strict GPU selector tie, tail, EOS, limit, masked rows and nonfinite checks\n",
           d.name.UTF8String);
    return 0;
}}
