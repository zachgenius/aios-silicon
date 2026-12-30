#include <metal_stdlib>
using namespace metal;

struct Choices {
    uint ids[4], shared[8];
    float score[8];
    uint order[4][12];
};

// Each role has its own prompt. Retain only the four legal next-token scores.
kernel void rank_tools(device Choices& c [[buffer(0)]],device const float* logits [[buffer(1)]],
                       constant uint2& cfg [[buffer(2)]]) {
    uint role=cfg.x;
    if (cfg.y & (1u<<role))
        for (uint i=0;i<4;++i) c.score[role*4+i]=logits[c.ids[i]];
    if (role==0) return;
    // Stable descending insertion. Enumerating pairs in order supplies the
    // last tie break. The same object cannot fill both roles.
    for (uint p=0;p<4;++p) {
        uint n=0;
        for (uint a=0;a<4;++a) for (uint b=0;b<4;++b) {
            if (a==b) continue;
            uint words=c.shared[a]+c.shared[4+b];
            float model=c.score[a]+c.score[4+b];
            uint k=n++;
            while (k) {
                uint prev=c.order[p][k-1];
                uint other=c.shared[prev/4]+c.shared[4+prev%4];
                float rival=c.score[prev/4]+c.score[4+prev%4];
                bool wins=((p&1) && words!=other) ? words>other : ((p&2) && model>rival);
                if (!wins) break;
                c.order[p][k]=prev;
                --k;
            }
            c.order[p][k]=4*a+b;
        }
    }
}
