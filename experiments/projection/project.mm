#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

struct Q8 { __fp16 d; int8_t q[32]; };
static_assert(sizeof(Q8) == 34);
constexpr int rows = 12288, blocks = 64;
constexpr size_t bytes = rows * blocks * sizeof(Q8);

static inline int dot(const Q8& a, const Q8& b) {
    int32x4_t sum = vdupq_n_s32(0);
    asm("sdot %0.4s, %1.16b, %2.16b\n"
        "sdot %0.4s, %3.16b, %4.16b"
        : "+&w"(sum) : "w"(vld1q_s8(a.q)), "w"(vld1q_s8(b.q)),
          "w"(vld1q_s8(a.q+16)), "w"(vld1q_s8(b.q+16)));
    return vaddvq_s32(sum);
}

static bool compare(const char* name, const float* y, const std::vector<double>& ref) {
    double err = 0, norm = 0, peak = 0;
    for (int i=0; i<rows; ++i) {
        double delta = y[i]-ref[i];
        err += delta*delta;
        norm += ref[i]*ref[i];
        peak = std::max(peak,std::abs(delta));
    }
    double rel = std::sqrt(err/norm);
    printf("%s | max abs %.4g | relative L2 %.4g | %s\n",name,peak,rel,rel < 1e-5 ? "PASS" : "FAIL");
    return rel < 1e-5;
}

int main(int argc, char** argv) { @autoreleasepool {
    if (argc != 5) return 2;
    Q8 x[blocks];
    std::vector<Q8> w(rows*blocks);
    int fd = open(argv[1],O_RDONLY);
    if (fd < 0 || pread(fd,x,sizeof(x),atoll(argv[2])) != sizeof(x) ||
        pread(fd,w.data(),bytes,atoll(argv[3])) != bytes) { perror("GGUF read"); return 2; }
    close(fd);
    std::vector<double> ref(rows);
    std::vector<float> y(rows);
    for (int i=0; i<rows; ++i) {
        for (int b=0; b<blocks; ++b) {
            const Q8& a = w[i*blocks+b];
            const Q8& v = x[b];
            for (int k=0; k<32; ++k)
                ref[i] += (double(a.d)*a.q[k]) * (double(v.d)*v.q[k]);
            y[i] += dot(a,v) * (float(a.d)*float(v.d));
        }
    }
    bool cpuOK = compare("ARM64 SDOT",y.data(),ref);
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    if (!gpu) { fprintf(stderr,"No Metal device available\n"); return 3; }
    NSError* error = nil;
    NSString* src = [NSString stringWithContentsOfFile:@(argv[4]) encoding:NSUTF8StringEncoding error:&error];
    if(!src) { NSLog(@"%@",error); return 4; }
    id<MTLLibrary> lib = [gpu newLibraryWithSource:src options:nil error:&error];
    if(!lib) { NSLog(@"%@",error); return 4; }
    id<MTLComputePipelineState> pipe = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"project"] error:&error];
    if(!pipe || pipe.threadExecutionWidth != 32) { NSLog(@"Pipeline failed or SIMD width != 32. %@",error); return 4; }
    id<MTLBuffer> W = [gpu newBufferWithBytes:w.data() length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> X = [gpu newBufferWithBytes:x length:sizeof(x) options:MTLResourceStorageModeShared];
    id<MTLBuffer> Y = [gpu newBufferWithLength:rows*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [gpu newCommandQueue];
    if (!W || !X || !Y || !queue) return 5;
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
    [encoder setComputePipelineState:pipe];
    [encoder setBuffer:W offset:0 atIndex:0];
    [encoder setBuffer:X offset:0 atIndex:1];
    [encoder setBuffer:Y offset:0 atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [encoder endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cmd.error); return 5; }
    printf("%s | %d x 2048 | Q8_0 x Q8_0\n",gpu.name.UTF8String,rows);
    bool gpuOK = compare("Metal",static_cast<float*>(Y.contents),ref);
    return cpuOK && gpuOK ? 0 : 1;
} }
