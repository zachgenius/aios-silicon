// One sum per SIMD group over the same 16-position K/V ranges as single.metal.
// This diagnostic pipeline is separate from the archived attention programs.
Pipe readControl(){
    const char* source=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};
kernel void readKV(device const uint4* k [[buffer(1)]],device const uint4* v [[buffer(2)]],
                   constant Params& z [[buffer(3)]],device uint* sums [[buffer(4)]],
                   uint i [[thread_position_in_grid]]){
    uint g=i/32,lane=i%32,start=g/z.kv*16;
    uint base=((g%z.kv)*z.cap+start)*32+lane;
    uint4 s=0;
    #pragma clang loop unroll(full)
    for(uint j=0;j<16;j++)if(start+j<z.n)s+=k[base+j*32]+v[base+j*32];
    uint sum=simd_sum(s.x+s.y+s.z+s.w);
    if(!lane)sums[g]=sum;
}
)MSL";
    NSError* err=nil;
    auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&err];
    if(!lib)NSLog(@"%@",err);
    check(lib,"read control library");
    auto fn=[lib newFunctionWithName:@"readKV"];
    auto p=[device newComputePipelineStateWithFunction:fn error:&err];
    check(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128,"read pipeline");
    return p;
}

vector<unsigned> expectedReads(unsigned parts){
    vector<unsigned> sums;
    for(auto a:captured){
        auto keys=static_cast<const unsigned*>(cache[a.k].contents);
        auto values=static_cast<const unsigned*>(cache[a.v].contents);
        for(unsigned p=0;p<parts;p++)for(unsigned h=0;h<kv;h++){
            size_t begin=size_t(h)*span+p*16;
            unsigned sum=0;
            for(size_t i=begin*dim;i<(begin+min(16u,span-p*16))*dim;i++)
                sum+=keys[i]+values[i];
            sums.push_back(sum);
        }
    }
    return sums;
}
