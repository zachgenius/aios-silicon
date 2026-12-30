#include <metal_stdlib>
using namespace metal;

// The chooser increments count after the last projection. At the first
// feedback step it is one. No diagnostic commands run on the input prefix.
struct Header { uint n,limit,eos,seen,count; };

kernel void probe(device uint* raw [[buffer(0)]],
                  device uint* cache [[buffer(1)]],
                  device const Header* t [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    device uint4* tensor=reinterpret_cast<device uint4*>(raw);
    uint offset=(t->count-1)*STEP;
#if defined(scanW)
    // A SIMD group consumes 4096 bytes in eight coalesced loads per lane.
    uint lane=i%32, block=i/32;
    uint4 x=0;
    for(uint j=0;j<8;j++)x^=tensor[block*256+j*32+lane];
    uint y=x.x^x.y^x.z^x.w;
    for(uint d=16;d;d>>=1)y^=simd_shuffle_xor(y,ushort(d));
    if(!lane)cache[offset+block]=y;
#elif defined(recordY)
    reinterpret_cast<device uint4*>(cache+offset)[i]=tensor[i];
#elif defined(restoreY)
    tensor[i]=reinterpret_cast<device uint4*>(cache+offset)[i];
#elif defined(recordX)
    reinterpret_cast<device uint2*>(cache+offset)[i]=reinterpret_cast<device uint2*>(raw)[i];
#elif defined(restoreX)
    reinterpret_cast<device uint2*>(raw)[i]=reinterpret_cast<device uint2*>(cache+offset)[i];
#endif
}
