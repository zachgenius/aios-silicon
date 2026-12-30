#include <metal_stdlib>
using namespace metal;

struct Progress {
    uint width,limit,commands,levels;
    uint2 ranges[64];
};

// Last command of each executed level. The CPU clears the ranges once
// before submission. A stopped group cannot enable any further work.
kernel void probe(device const uint* done [[buffer(0)]],
                  device Progress* p [[buffer(1)]]) {
    uint level=p->levels+1;
    p->levels=level;
    if(level>=p->limit || level>=64)return;
    for(uint j=0;j<p->width;j++){
        if(!done[j]){
            p->ranges[level-1]=uint2(0,p->commands);
            return;
        }
    }
}
