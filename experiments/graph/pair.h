// Benchmark only. One resident request, one synchronized graph at a time.
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
void pair_begin(void);
void pair_phase(int decode, unsigned offset);
void pair_end(void);
#ifdef __OBJC__
#import <Metal/Metal.h>
typedef struct {
    unsigned command;
    char kind;
    bool concurrent;
    bool measured;
} PairPass;
void pair_register(PairPass *, id<MTLCommandBuffer>, bool);
id<MTLComputeCommandEncoder> pair_enter(PairPass *, id<MTLComputeCommandEncoder>, char);
#endif
#ifdef __cplusplus
}
#endif
