#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <sys/sysctl.h>

using Clock = std::chrono::steady_clock;
constexpr unsigned warmups = 5, iterations = 51;

static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static double percentile(std::vector<double> samples, double p) {
    std::sort(samples.begin(), samples.end());
    return samples.at(size_t(std::ceil(samples.size()*p))-1);
}

static void run(id<MTLDevice> gpu, id<MTLCommandQueue> queue,
                id<MTLComputePipelineState> pipeline, unsigned n, bool measure) {
    auto input = [gpu newBufferWithLength:n*sizeof(uint32_t)*4 options:MTLResourceStorageModeShared];
    auto output = [gpu newBufferWithLength:n*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    require(input && output, "Metal buffer allocation failed");
    auto src = static_cast<uint32_t*>(input.contents);
    auto dst = static_cast<uint32_t*>(output.contents);
    for (unsigned i=0; i<4*n; ++i) src[i] = i*2654435761u + 3u;
    std::fill_n(dst,n,0u);
    const unsigned count = measure ? warmups+iterations : 1;
    const NSUInteger width = std::min<NSUInteger>(256,pipeline.maxTotalThreadsPerThreadgroup);
    std::vector<double> device, wall;
    for (unsigned tag=1; tag<=count; ++tag) @autoreleasepool {
        auto start = Clock::now();
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        require(cmd && enc, "command allocation failed");
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:output offset:0 atIndex:1];
        [enc setBytes:&tag length:sizeof(tag) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        double elapsed = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"%@",cmd.error);
            throw std::runtime_error("command failed");
        }
        if (tag > warmups) {
            double us = (cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
            require(std::isfinite(us) && us>0, "missing GPU timestamps");
            device.push_back(us);
            wall.push_back(elapsed);
        }
    }
    for (unsigned i=0; i<n; ++i) {
        uint32_t expected = count;
        for (unsigned k=0; k<4; ++k) expected += src[4*i+k];
        if (dst[i]!=expected) throw std::runtime_error("mismatch at "+std::to_string(i));
    }
    if (!measure) {
        printf("E00 PASS checked=%u group_width=%lu\n",n,(unsigned long)width);
        return;
    }
    double median = percentile(device,.50);
    printf("E01 PASS checked=%u warmup=%u samples=%u gpu_us_p50=%.3f gpu_us_p95=%.3f "
           "host_us_p50=%.3f host_us_p95=%.3f logical_bytes=%u logical_GB_s=%.3f\n",
           n,warmups,iterations,median,percentile(device,.95),percentile(wall,.50),
           percentile(wall,.95),n*20,n*20/(median*1000.0));
}

int main() { @autoreleasepool {
    try {
        auto gpu = MTLCreateSystemDefaultDevice();
        require(gpu != nil, "no visible Metal GPU");
        auto queue = [gpu newCommandQueue];
        require(queue != nil, "no Metal command queue");
        NSError *error = nil;
        auto source = [NSString stringWithContentsOfFile:@"experiments/metal/probe.metal"
                              encoding:NSUTF8StringEncoding error:&error];
        if (!source) { NSLog(@"%@",error); return 1; }
        auto lib = [gpu newLibraryWithSource:source options:nil error:&error];
        if (!lib) { NSLog(@"%@",error); return 1; }
        auto fn = [lib newFunctionWithName:@"reduce4"];
        require(fn != nil, "missing reduce4");
        auto pipeline = [gpu newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) { NSLog(@"%@",error); return 1; }
        char cpu[256] = "unknown";
        size_t len = sizeof(cpu);
        sysctlbyname("machdep.cpu.brand_string",cpu,&len,nullptr,0);
        printf("CPU=%s GPU=%s unified=%d memory_bytes=%llu simd_width=%lu\n",
               cpu,gpu.name.UTF8String,gpu.hasUnifiedMemory,
               (unsigned long long)NSProcessInfo.processInfo.physicalMemory,
               (unsigned long)pipeline.threadExecutionWidth);
        run(gpu,queue,pipeline,1027,false);
        run(gpu,queue,pipeline,1,true);
        run(gpu,queue,pipeline,1u<<23,true);
        return 0;
    } catch (const std::exception& e) { fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
} }
