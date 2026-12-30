#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
using namespace std;
using Pipe=id<MTLComputePipelineState>;
using Buffer=id<MTLBuffer>;
using Encoder=id<MTLComputeCommandEncoder>;
static void check(bool ok,const char* why){if(!ok)throw runtime_error(why);}
#include "strict_pipe.hpp"

static id<MTLDevice> device;
static id<MTLCommandQueue> gpuQueue;
static Buffer alloc(size_t n){
    auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
    check(b,"allocation");return b;
}
static void launch(Encoder e,Pipe p,unsigned n){
    [e setComputePipelineState:p];
    [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
template<class F> static double timed(unsigned repeats,F body){
    @autoreleasepool{
        auto cmd=[gpuQueue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        for(unsigned i=0;i<repeats;i++)body(e);
        [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted && cmd.GPUEndTime>cmd.GPUStartTime,"command");
        return 1000*(cmd.GPUEndTime-cmd.GPUStartTime)/repeats;
    }
}
static float widen(uint16_t w){return bit_cast<float>(uint32_t(w)<<16);}
