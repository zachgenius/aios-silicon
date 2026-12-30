// E168. FP32 online causal attention for dense 128-wide heads.
// R and B count 8x8 matrix fragments. The host checks lane ownership.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};
#define UNROLL _Pragma("clang loop unroll(full)")
using Mat=simdgroup_float8x8;

kernel void probe(device const float* q [[buffer(0)]],
                  device const float* k [[buffer(1)]],
                  device const float* v [[buffer(2)]],
                  constant Params& z [[buffer(3)]],
                  device float* out [[buffer(4)]],
                  device const float* scale [[buffer(6)]],
                  uint i [[thread_position_in_grid]]){
    static_assert(B%R==0);
    uint lane=i%32,group=i/32;
    uint count=z.rows*z.heads;
    uint row=(group*(8*R))%count,head=row/z.rows,base=row%z.rows;
    uint start=0,endKey=z.start+base;
#ifdef SPLIT
    uint part=group*(8*R)/count;
    start=part*z.m;
#ifdef BRANCH_STRIDE
    start=(base/z.k)*z.k;
#endif
#ifdef ISOLATED_ROWS
    // One split only. A key fragment never straddles independent sequences.
    static_assert(ISOLATED_ROWS%(B*8)==0);
    start=(base/ISOLATED_ROWS)*ISOLATED_ROWS;
#endif
    endKey=min(endKey,start+z.m-1);
#endif
#ifdef COMPACT
    uint offsetBase=(head/(z.heads/z.kv))*z.n*64+lane;
    device const float2* kk=(device const float2*)k+offsetBase;
    device const float2* vv=(device const float2*)v+offsetBase;
#else
    uint cache=(head/(z.heads/z.kv))*z.cap*128;
#endif
    uint localRow=(lane/16)*4+(lane/2)%4;
    uint localCol=((lane/8)%2)*4+(lane%2)*2;
#ifdef EXP2
    float alpha=scale[0]*1.4426950408889634f;
    #define EXP_FN fast::exp2
#else
    float alpha=scale[0];
    #define EXP_FN exp
#endif
    Mat query[R][16],output[R][16];
    float peak[R],mass[R];
    UNROLL for(uint a=0;a<R;a++){
        peak[a]=-INFINITY;
        mass[a]=0;
        UNROLL for(uint d=0;d<16;d++){
            simdgroup_load(query[a][d],q+(row+a*8)*128+d*8,128);
            output[a][d]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        }
    }
    // All queries here have at least one valid key in the final visited block.
    // z.rows and z.start are multiples of B*8, including padded prompt tiles.
    for(uint j=start;j<=endKey;j+=B*8){
        Mat w[R][B];
        UNROLL for(uint a=0;a<R;a++)UNROLL for(uint b=0;b<B;b++)
            w[a][b]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        UNROLL for(uint d=0;d<16;d++){
            UNROLL for(uint b=0;b<B;b++){
                Mat key;
#ifdef COMPACT
                float2 pair=kk[(j+b*8)*64+d*32];
                key.thread_elements()[0]=pair.x;
                key.thread_elements()[1]=pair.y;
#else
                simdgroup_load(key,k+cache+(j+b*8)*128+d*8,128,ulong2(0),true);
#endif
                UNROLL for(uint a=0;a<R;a++)
                    simdgroup_multiply_accumulate(w[a][b],query[a][d],key,w[a][b]);
            }
        }
        UNROLL for(uint a=0;a<R;a++){
            uint end=z.start+base+a*8+localRow;
            float high=peak[a];
            UNROLL for(uint b=0;b<B;b++){
                UNROLL for(uint x=0;x<2;x++){
                    float s=j+b*8+localCol+x<=end?w[a][b].thread_elements()[x]*alpha:-INFINITY;
                    w[a][b].thread_elements()[x]=s;
                    high=max(high,s);
                }
            }
            high=max(high,simd_shuffle_xor(high,1));
            high=max(high,simd_shuffle_xor(high,8));
            float keep=EXP_FN(peak[a]-high);
            float sum=0;
            UNROLL for(uint b=0;b<B;b++){
                UNROLL for(uint x=0;x<2;x++){
                    float p=EXP_FN(w[a][b].thread_elements()[x]-high);
                    w[a][b].thread_elements()[x]=p;
                    sum+=p;
                }
            }
            sum+=simd_shuffle_xor(sum,1);
            sum+=simd_shuffle_xor(sum,8);
            peak[a]=high;
            mass[a]=mass[a]*keep+sum;
            UNROLL for(uint d=0;d<16;d++)UNROLL for(uint x=0;x<2;x++)
                output[a][d].thread_elements()[x]*=keep;
        }
        UNROLL for(uint b=0;b<B;b++){
            UNROLL for(uint d=0;d<16;d++){
                Mat value;
#ifdef COMPACT
                float2 pair=vv[(j+b*8)*64+d*32];
                value.thread_elements()[0]=pair.x;
                value.thread_elements()[1]=pair.y;
#else
                simdgroup_load(value,v+cache+(j+b*8)*128+d*8,128);
#endif
                UNROLL for(uint a=0;a<R;a++)
                    simdgroup_multiply_accumulate(output[a][d],w[a][b],value,output[a][d]);
            }
        }
    }
    UNROLL for(uint a=0;a<R;a++){
#ifdef SPLIT
        uint offset=part*count+row+a*8;
        if(localCol==0){
            device float2* stats=(device float2*)(out+count*128*z.parts);
#ifdef EXP2
            stats[offset+localRow]=float2(peak[a]*0.6931471805599453f,mass[a]);
#else
            stats[offset+localRow]=float2(peak[a],mass[a]);
#endif
        }
#else
        uint offset=row+a*8;
        float inv=1.f/mass[a];
#endif
        UNROLL for(uint d=0;d<16;d++){
#ifndef SPLIT
            UNROLL for(uint x=0;x<2;x++)output[a][d].thread_elements()[x]*=inv;
#endif
            simdgroup_store(output[a][d],out+offset*128+d*8,128);
        }
    }
}
