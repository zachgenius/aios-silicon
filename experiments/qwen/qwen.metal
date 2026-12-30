#include <metal_stdlib>
using namespace metal;
#ifndef Q_WIDTH
#define Q_WIDTH 1024
#define Q_HEADS 16
#define Q_FF 3072
#define Q_HEAD_DIM 128
#define Q_KV_HEADS 8
#define Q_POSITIONS 128
#define Q_VOCAB 151936
#define Q_TILE 1024
#endif
// The rotary and attention kernels use one SIMD group per 128-wide head.
static_assert(Q_HEAD_DIM==128 && Q_HEADS%Q_KV_HEADS==0,"unsupported attention geometry");
constant uint KVWidth=Q_KV_HEADS*Q_HEAD_DIM;

// BF16 is expanded exactly by restoring the high bits of an FP32 value.
inline float4 expand(ushort4 x) { return as_type<float4>(uint4(x)<<16); }

// E29. Distinct symbols prevent a Q4 library from satisfying a Q8 binding.
// Index a group by its eight float4 chunks. Norms always use expand().
#if Q_BITS == 8 || Q_MIXED
struct Block8 { float scale; char4 codes[8]; };
static_assert(sizeof(Block8)==36,"Q8 layout");
inline float4 matrix4(device const Block8* w,uint i) {
    device const Block8& b=w[i/8];
    return float4(b.codes[i%8])*b.scale;
}
#endif
#if Q_BITS == 4 || Q_MIXED
struct Block4 { float scale; uchar2 codes[8]; };
static_assert(sizeof(Block4)==20,"Q4 layout");
inline float4 matrix4(device const Block4* w,uint i) {
    device const Block4& b=w[i/8];
    uchar2 p=b.codes[i%8];
    uint4 n=uint4(p.x&15,p.x>>4,p.y&15,p.y>>4);
    return float4(int4(n^8u)-8)*b.scale;
}
#endif

// Embedding and head share one width. A mixed archive also provides
// the other projection kernel for the host's statically bound offsets.
#if Q_BITS == 16
#define EMBED embed
#define REPLAY_EMBED replay_embed
using MatrixBlock=ushort4;
inline float4 matrix4(device const MatrixBlock* w,uint i) { return expand(w[i]); }
#elif Q_BITS == 8
#define EMBED embed_q8
#define REPLAY_EMBED replay_embed_q8
using MatrixBlock=Block8;
#elif Q_BITS == 4
#define EMBED embed_q4
#define REPLAY_EMBED replay_embed_q4
using MatrixBlock=Block4;
#else
#error Unsupported Qwen weight format
#endif

kernel void EMBED(device const MatrixBlock *table [[buffer(0)]], device float4 *x [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    x[i]=matrix4(table,i);
}

// One SIMD group per residual vector.
kernel void rms(device const float4 *x [[buffer(0)]], device const ushort4 *gain [[buffer(1)]],
                device float4 *y [[buffer(2)]], uint i [[thread_index_in_simdgroup]]) {
    float sum=0;
    for (uint j=i;j<Q_WIDTH/4;j+=32) sum+=dot(x[j],x[j]);
    float inv=rsqrt(simd_sum(sum)/float(Q_WIDTH)+1e-6f);
    for (uint j=i;j<Q_WIDTH/4;j+=32) y[j]=x[j]*inv*expand(gain[j]);
}

// One SIMD group per row. cfg.x is the input width in float4s.
// The two residual projections add directly into x.
template<class Block>
inline void project_row(device const Block* w,device const float4* x,device float* y,
                        uint2 cfg,uint i,uint tid) {
    uint row=tid/32;
    float sum=0;
    for (uint j=i;j<cfg.x;j+=32) sum+=dot(matrix4(w,row*cfg.x+j),x[j]);
    sum=simd_sum(sum);
    if (!i) y[row]=cfg.y ? y[row]+sum : sum;
}

#define DEFINE_PROJECT(name,block) \
kernel void name(device const block *w [[buffer(0)]], device const float4 *x [[buffer(1)]], \
                 device float *y [[buffer(2)]], constant uint2& cfg [[buffer(5)]], \
                 uint i [[thread_index_in_simdgroup]],uint tid [[thread_position_in_grid]]) { \
    project_row(w,x,y,cfg,i,tid); \
}

#if Q_BITS == 16
DEFINE_PROJECT(project,MatrixBlock)
#endif
#if Q_BITS == 8 || Q_MIXED
DEFINE_PROJECT(project_q8,Block8)
#endif
#if Q_BITS == 4 || Q_MIXED
DEFINE_PROJECT(project_q4,Block4)
#endif
#undef DEFINE_PROJECT

#if Q_BITS == 16
// E27/E28. Exactly eight float4s per lane for gate/up, QKV or the tied head.
// Preserve project()'s dot order and FP32 SIMD reduction.
kernel void replay_gate_fixed(device const ushort4* w [[buffer(0)]],device const float4* x [[buffer(1)]],
                              device float* y [[buffer(2)]],uint lane [[thread_index_in_simdgroup]],
                              uint tid [[thread_position_in_grid]]) {
    uint row=tid/32;
    float sum=0;
    #pragma unroll
    for (uint j=lane;j<Q_WIDTH/4;j+=32) sum+=dot(expand(w[row*(Q_WIDTH/4)+j]),x[j]);
    sum=simd_sum(sum);
    if (!lane) y[row]=sum;
}

// E28. Two adjacent independent rows, with one FP32 input load per
// lane per iteration. QKV and vocabulary sizes are multiples of eight.
kernel void replay_project_pair(device const ushort4* w [[buffer(0)]],device const float4* x [[buffer(1)]],
                                device float* y [[buffer(2)]],uint lane [[thread_index_in_simdgroup]],
                                uint tid [[thread_position_in_grid]]) {
    uint row=2*(tid/32);
    float a=0,b=0;
    #pragma unroll
    for (uint k=0;k<Q_WIDTH/128;++k) {
        uint j=k*32+lane;
        float4 v=x[j];
        a+=dot(expand(w[row*(Q_WIDTH/4)+j]),v);
        b+=dot(expand(w[(row+1)*(Q_WIDTH/4)+j]),v);
    }
    a=simd_sum(a);
    b=simd_sum(b);
    if (!lane) { y[row]=a; y[row+1]=b; }
}

// Each SIMD group consumes one row from each half of the packed matrix.
// Keep both sums in registers and write only the 3072 down-projection inputs.
kernel void replay_gate_fused(device const ushort4* w [[buffer(0)]],device const float4* x [[buffer(1)]],
                              device float* y [[buffer(2)]],uint lane [[thread_index_in_simdgroup]],
                              uint tid [[thread_position_in_grid]]) {
    uint row=tid/32;
    float gate=0,up=0;
    #pragma unroll
    for (uint j=lane;j<Q_WIDTH/4;j+=32) {
        float4 v=x[j];
        gate+=dot(expand(w[row*(Q_WIDTH/4)+j]),v);
        up+=dot(expand(w[(row+Q_FF)*(Q_WIDTH/4)+j]),v);
    }
    gate=simd_sum(gate);
    up=simd_sum(up);
    if (!lane) y[row]=gate/(1.f+exp(-gate))*up;
}

#endif

// Qwen3 uses head-wise Q/K RMSNorm, split-half RoPE and grouped query attention.
inline void apply_rope(device float* qkv,device const ushort* qgain,device const ushort* kgain,
                       device float* cache,uint2 cfg,uint head,uint lane) {
    uint base=head*Q_HEAD_DIM;
    device const ushort* gain=head<Q_HEADS ? qgain : kgain;
    uint j=lane*2;
    float a=qkv[base+j],b=qkv[base+j+1],c=qkv[base+j+64],d=qkv[base+j+65];
    float inv=rsqrt(simd_sum(a*a+b*b+c*c+d*d)/128.f+1e-6f);
    for (uint t=j;t<j+2;++t) {
        float u=(t==j?a:b)*inv*as_type<float>(uint(gain[t])<<16);
        float v=(t==j?c:d)*inv*as_type<float>(uint(gain[t+64])<<16);
        float angle=float(cfg.x)*pow(1000000.f,-float(t)/64.f);
        float co=cos(angle),si=sin(angle);
        float left=u*co-v*si, right=v*co+u*si;
        if (head<Q_HEADS) {
            qkv[base+t]=left;
            qkv[base+t+64]=right;
        } else {
            uint row=(cfg.y*Q_POSITIONS+cfg.x)*(2*KVWidth)+(head-Q_HEADS)*Q_HEAD_DIM+t;
            cache[row]=left;
            cache[row+64]=right;
            cache[row+KVWidth]=qkv[base+KVWidth+t];
            cache[row+KVWidth+64]=qkv[base+KVWidth+t+64];
        }
    }
}

kernel void rotate_store(device float* qkv [[buffer(0)]],device const ushort *qgain [[buffer(1)]],
                         device const ushort *kgain [[buffer(2)]],device float *cache [[buffer(3)]],
                         constant uint2& cfg [[buffer(5)]], uint head [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    apply_rope(qkv,qgain,kgain,cache,cfg,head,lane);
}

inline void attention(device const float4* q,device const float4* cache,device float4* y,
                      uint2 cfg,uint head,uint lane) {
    uint j=head*32+lane;
    float4 query=q[j], value=0;
    float peak=-INFINITY, mass=0;
    for (uint pos=0;pos<=cfg.x;++pos) {
        uint row=(cfg.y*Q_POSITIONS+pos)*(2*KVWidth/4)+(head/(Q_HEADS/Q_KV_HEADS))*32+lane;
        float s=simd_sum(dot(query,cache[row]))*rsqrt(128.f);
        float m=max(peak,s),old=exp(peak-m),cur=exp(s-m);
        value=old*value+cur*cache[row+KVWidth/4];
        mass=old*mass+cur;
        peak=m;
    }
    y[j]=value/mass;
}

kernel void attend(device const float4 *q [[buffer(0)]], device const float4 *cache [[buffer(1)]],
                   device float4 *y [[buffer(2)]],constant uint2& cfg [[buffer(5)]],
                   uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    attention(q,cache,y,cfg,head,lane);
}

kernel void swiglu(device float* gate [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    float g=gate[i];
    gate[i]=g/(1.f+exp(-g))*gate[i+Q_FF];
}

kernel void save_layer(device const float *x [[buffer(0)]],device float *trace [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) { trace[i]=x[i]; }

// Vocabulary tiles followed by a single final reduction.
kernel void select_id(device const float* logits [[buffer(0)]],device const uint* input [[buffer(1)]],
                      device uint* output [[buffer(2)]], constant uint2& cfg [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint best=0xffffffffu;
    float score=-INFINITY;
    for (uint i=group*Q_TILE+lane;i<min((group+1)*Q_TILE,cfg.x);i+=32) {
        uint v=cfg.y ? input[i] : i;
        if (v>=Q_VOCAB) continue;
        float s=logits[v];
        if (s>score || (s==score && v<best)) { best=v; score=s; }
    }
    float top=simd_max(score);
    uint chosen=simd_min(score==top ? best : 0xffffffffu);
    if (!lane) output[group]=chosen;
}

// E22. Prefix and generated IDs share a bounded tape. Only the first replay
// is armed by the host. A successful nonterminal selection enables the next.
struct Tape {
    uint pos, prefix, limit, count, reason, capture, ids[Q_POSITIONS];
};
static_assert(sizeof(Tape)==134*4,"request ABI");

kernel void REPLAY_EMBED(device const MatrixBlock* table [[buffer(0)]],device float4* x [[buffer(1)]],
                         device const Tape& t [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    x[i]=matrix4(table,t.ids[t.pos]*(Q_WIDTH/4)+i);
}

kernel void replay_rotate(device float* qkv [[buffer(0)]],device const ushort* qgain [[buffer(1)]],
                          device const ushort* kgain [[buffer(2)]],device float* cache [[buffer(3)]],
                          device const Tape& t [[buffer(4)]],constant uint2& cfg [[buffer(5)]],
                          uint h [[threadgroup_position_in_grid]],uint i [[thread_index_in_simdgroup]]) {
    apply_rope(qkv,qgain,kgain,cache,uint2(t.pos,cfg.y),h,i);
}

kernel void replay_attend(device const float4* q [[buffer(0)]],device const float4* cache [[buffer(1)]],
                          device float4* y [[buffer(2)]],device const Tape& t [[buffer(4)]],
                          constant uint2& cfg [[buffer(5)]],uint h [[threadgroup_position_in_grid]],
                          uint i [[thread_index_in_simdgroup]]) {
    attention(q,cache,y,uint2(t.pos,cfg.y),h,i);
}

kernel void advance(device Tape& t [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    if (!i) ++t.pos;
}

kernel void record_id(device Tape& t [[buffer(0)]],device const uint& chosen [[buffer(1)]],
                      device uint2* ranges [[buffer(2)]],device const float* logits [[buffer(3)]],
                      device float* trace [[buffer(4)]],constant uint2& cfg [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
    if (t.capture) {
        for (uint j=i;j<Q_VOCAB;j+=128) trace[t.count*Q_VOCAB+j]=logits[j];
        threadgroup_barrier(mem_flags::mem_device);
    }
    if (i) return;
    if (chosen>=151669 || t.pos>=Q_POSITIONS || t.count>=t.limit || t.pos!=t.prefix+t.count) {
        t.reason=3;
        return;
    }
    t.ids[t.pos]=chosen;
    ++t.count;
    if (chosen==151645 || chosen==151643) t.reason=1;
    else if (t.count==t.limit) t.reason=2;
    else ranges[t.count]=uint2(0,cfg.x);
}
