#include "runtime.hpp"

constexpr int channels = 128, width = 64, warmup = 5, reps = 50;
using Matrix = std::array<__fp16, channels * channels>;
using Batch = std::array<__fp16, channels * width>;
using Clock = std::chrono::steady_clock;

static int run() {
    std::mt19937 rng(7);
    Matrix weights;
    for (auto &v : weights) v = (int(rng() % 5) - 2) / 16.0f;
    id model = prepare(weights,@"experiments/ane/projection.mil");
    Surface<Batch> src, dst;
    id req = [NSClassFromString(@"_ANERequest") requestWithInputs:@[src.wrapper] inputIndices:@[@0]
        outputs:@[dst.wrapper] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
    require(req, @"building request");
    printf("ANE API = %s, FP16 128x128, 64 columns, %d warmups + %d samples\n",
           NSStringFromClass([model class]).UTF8String, warmup, reps);
    std::vector<double> upload, eval, download;
    Batch x, y;
    NSError *err = nil;
    for (int n = -warmup; n < reps; ++n) {
        for (auto &v : x) v = (int(rng() % 5) - 2) / 8.0f;
        auto t0 = Clock::now();
        src.transfer(x, false);
        auto t1 = Clock::now();
        BOOL ok = [model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:req error:&err];
        auto t2 = Clock::now();
        require(ok, @"evaluate", err);
        dst.transfer(y, true);
        auto t3 = Clock::now();
        if (n >= 0) {
            using us = std::chrono::duration<double, std::micro>;
            upload.push_back(us(t1-t0).count());
            eval.push_back(us(t2-t1).count());
            download.push_back(us(t3-t2).count());
        }
        // Dot products are multiples of 1/128 with integer numerators bounded by 512.
        for (int c = 0; c < channels; ++c) for (int i = 0; i < width; ++i) {
            double expected = 0;
            for (int k = 0; k < channels; ++k)
                expected += double(weights[c*channels+k]) * double(x[k*width+i]);
            if (expected != y[c*width+i]) {
                fprintf(stderr, "Mismatch at run %d channel %d position %d. Expected %g got %g\n",
                        n, c, i, expected, double(y[c*width+i]));
                return 1;
            }
        }
    }
    BOOL ok = [model unloadWithQoS:QOS_CLASS_DEFAULT error:&err];
    require(ok, @"unload", err);
    auto report = [](const char *label, std::vector<double> &a) {
        std::sort(a.begin(), a.end());
        printf("%s us p50=%.3f p95=%.3f\n", label, a[(reps-1)/2], a[(95*reps+99)/100-1]);
    };
    report("Input copy + locks", upload);
    report("Synchronous evaluate", eval);
    report("Output copy + locks", download);
    printf("PASS %zu outputs equal FP64 reference. No independent hardware trace.\n", (warmup+reps)*y.size());
    return 0;
}

int main() { @autoreleasepool {
    @try { return run(); }
    @catch (NSException *e) { NSLog(@"ANE API unavailable or changed. %@", e); return 2; }
} }
