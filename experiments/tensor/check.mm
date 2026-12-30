#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>

static int failure(const char *step, NSError *error = nil) {
    fprintf(stderr, "E09 FAIL %s%s%s\n", step, error ? ": " : "",
            error ? error.localizedDescription.UTF8String : "");
    return 1;
}

int main(int argc, char **argv) { @autoreleasepool {
    const bool portable = argc == 2 && strcmp(argv[1], "--portable") == 0;
    if (argc != 1 && !portable) {
        fprintf(stderr, "usage: experiments/tensor/run.sh [--portable]\n");
        return 2;
    }
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    if (!gpu) return failure("no visible Metal device");
    int generation = 0;
    const bool apple10 = [gpu supportsFamily:MTLGPUFamilyApple10];
    const bool m5plus = sscanf(gpu.name.UTF8String, "Apple M%d", &generation) == 1
                        && generation >= 5 && apple10;
    printf("E09 gpu=%s apple10=%d mode=%s\n", gpu.name.UTF8String, apple10,
           portable ? "portable" : "m5plus");
    if (!portable && !m5plus) {
        puts("E09 SKIP M5+ GPU required. Use --portable for a TensorOps correctness check.");
        return 77;
    }

    NSError *error = nil;
    NSString *source = [NSString stringWithContentsOfFile:@"experiments/tensor/product.metal"
                                                encoding:NSUTF8StringEncoding error:&error];
    if (!source) return failure("read shader", error);
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib = [gpu newLibraryWithSource:source options:options error:&error];
    if (!lib) return failure("compile shader", error);
    id<MTLFunction> fn = [lib newFunctionWithName:@"product"];
    if (!fn) return failure("resolve product");
    id<MTLComputePipelineState> pipe = [gpu newComputePipelineStateWithFunction:fn error:&error];
    if (!pipe) return failure("create pipeline", error);

    constexpr int m = 32, n = 32, k = 64;
    id<MTLBuffer> A = [gpu newBufferWithLength:m*k*sizeof(__fp16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> B = [gpu newBufferWithLength:k*n*sizeof(__fp16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> C = [gpu newBufferWithLength:m*n*sizeof(float) options:MTLResourceStorageModeShared];
    if (!A || !B || !C) return failure("allocate buffers");
    auto a = static_cast<__fp16 *>(A.contents);
    auto b = static_cast<__fp16 *>(B.contents);
    auto c = static_cast<float *>(C.contents);
    // Small integers keep every sum exact, independent of reduction order.
    uint32_t seed = 837;
    auto sample = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return int((seed >> 16) % 9) - 4;
    };
    for (int i = 0; i < m*k; ++i) a[i] = sample();
    for (int i = 0; i < k*n; ++i) b[i] = sample();
    for (int i = 0; i < m*n; ++i) c[i] = NAN;

    id<MTLCommandQueue> queue = [gpu newCommandQueue];
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return failure("create encoder");
    cmd.label = @"E09 TensorOps";
    enc.label = @"E09 product";
    [enc setComputePipelineState:pipe];
    [enc setBuffer:A offset:0 atIndex:0];
    [enc setBuffer:B offset:0 atIndex:1];
    [enc setBuffer:C offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pipe.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return failure("dispatch", cmd.error);

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            int expected = 0;
            for (int p = 0; p < k; ++p) expected += int(a[i*k+p]) * int(b[p*n+j]);
            if (c[i*n+j] != expected) {
                fprintf(stderr, "E09 FAIL (%d,%d) GPU=%g CPU=%d\n", i, j, c[i*n+j], expected);
                return 1;
            }
        }
    }
    printf("E09 PASS TensorOps 32x64 @ 64x32 exact=%d/%d simd=%lu accelerator_usage=unverified\n",
           m*n, m*n, (unsigned long)pipe.threadExecutionWidth);
    return 0;
} }
