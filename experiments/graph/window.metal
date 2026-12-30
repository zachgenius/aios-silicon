#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};
#define PARAM constant Params& z [[buffer(3)]],uint i [[thread_position_in_grid]]
#define F0 device const float* a [[buffer(0)]]
#define F1 device const float* b [[buffer(1)]]
#define OUT device float* o [[buffer(4)]]

kernel void appendRows(F0, OUT, PARAM) {
    uint head=i/(z.rows*z.d);
    o[(head*z.cap+z.start)*z.d+i%(z.rows*z.d)]=a[i];
}

// 16x16 block per SIMD group, four FP32 accumulators.
template<typename T, bool transpose>
inline void tile(device const float* x,device const T* w,device float* out,
                 uint inner,uint sx,uint sw,uint so) {
    simdgroup_float8x8 r=make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_float8x8 s=r,t=r,u=r;
    for(uint j=0;j<inner;j+=8){
        simdgroup_float8x8 x0,x1;
        simdgroup_matrix<T,8,8> w0,w1;
        simdgroup_load(x0,x+j,sx);
        simdgroup_load(x1,x+j+8*sx,sx);
        device const T* p=w+(transpose?j:j*sw);
        simdgroup_load(w0,p,sw,ulong2(0),transpose);
        simdgroup_load(w1,p+(transpose?8*sw:8),sw,ulong2(0),transpose);
        simdgroup_multiply_accumulate(r,x0,w0,r);
        simdgroup_multiply_accumulate(s,x0,w1,s);
        simdgroup_multiply_accumulate(t,x1,w0,t);
        simdgroup_multiply_accumulate(u,x1,w1,u);
    }
    simdgroup_store(r,out,so);
    simdgroup_store(s,out+8,so);
    simdgroup_store(t,out+8*so,so);
    simdgroup_store(u,out+8*so+8,so);
}

kernel void project(F0, device const bfloat* b [[buffer(1)]], OUT, PARAM) {
    uint g=i/32,row=g/(z.m/16)*16,col=g%(z.m/16)*16;
    tile<bfloat,true>(a+row*z.k,b+col*z.k,o+row*z.m+col,z.k,z.k,z.k,z.m);
}

kernel void scores(F0,F1,OUT,PARAM) {
    uint g=i/32,row=g/(z.n/16)*16,col=g%(z.n/16)*16,head=row/z.rows;
    uint key=head/(z.heads/z.kv);
    tile<float,true>(a+row*z.d,b+(key*z.cap+col)*z.d,o+row*z.n+col,z.d,z.d,z.d,z.n);
}

kernel void dotRow(F0,F1,OUT,PARAM) {
    uint g=i/32,head=g/z.n,key=head/(z.heads/z.kv);
    uint base=(key*z.cap+g%z.n)*z.d;
    float sum=0;
    for(uint j=i%32;j<z.d;j+=32) sum+=a[head*z.d+j]*b[base+j];
    sum=simd_sum(sum);
    if(i%32==0)o[g]=sum;
}

// One 256-thread group per active query. Future rows get zero probability.
kernel void normalizeRow(F1,OUT,PARAM) {
    uint r=i/256,l=i%256,end=z.start+r%z.rows+1,base=r*z.n;
    threadgroup float stash[8];
    float v=-INFINITY;
    for(uint j=l;j<end;j+=256)v=max(v,o[base+j]*b[0]);
    v=simd_max(v);
    if(l%32==0)stash[l/32]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak=simd_max(l%32<8?stash[l%32]:-INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0;
    for(uint j=l;j<z.n;j+=256){
        float w=j<end?exp(o[base+j]*b[0]-peak):0;
        o[base+j]=w;
        sum+=w;
    }
    sum=simd_sum(sum);
    if(l%32==0)stash[l/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=simd_sum(l%32<8?stash[l%32]:0.0f);
    for(uint j=l;j<z.n;j+=256)o[base+j]/=sum;
}

kernel void values(F0,F1,OUT,PARAM) {
    uint g=i/32,col=g%(z.d/16)*16;
    uint row=g/(z.d/16)*16,part=row/(z.rows*z.heads);
    uint r=row%(z.rows*z.heads),key=(r/z.rows)/(z.heads/z.kv);
    uint start=part*512;
    tile<float,false>(a+r*z.n+start,b+(key*z.cap+start)*z.d+col,o+row*z.d+col,
                      min(512u,z.n-start),z.n,z.d,z.d);
}

kernel void valueRow(F0,F1,OUT,PARAM) {
    uint col=i%z.d,head=i/z.d%z.heads,part=i/(z.d*z.heads);
    uint key=head/(z.heads/z.kv);
    float sum=0;
    for(uint j=part*512;j<min(z.n,(part+1)*512);j++)
        sum+=a[head*z.n+j]*b[(key*z.cap+j)*z.d+col];
    o[i]=sum;
}

kernel void combine(F0,OUT,PARAM) {
    float v=0;
    for(uint j=0;j<z.parts;j++)v+=a[i+j*z.heads*z.rows*z.d];
    o[i]=v;
}

kernel void feedback(device const uint* ids [[buffer(0)]],device long* token [[buffer(1)]],
                     device long* pos [[buffer(2)]],constant uint2& next [[buffer(3)]]) {
    token[0]=ids[next.x];
    pos[0]=next.y;
}

// One lane per output channel. Short independent chunks increase the
// number of resident groups for a single generated query.
kernel void valueShort(F0,F1,OUT,PARAM){
    uint col=i%z.d,head=i/z.d%z.heads,part=i/(z.d*z.heads);
    uint key=head/(z.heads/z.kv),start=part*32;
    device const float* v=b+(key*z.cap+start)*z.d+col;
    device const float* p=a+head*z.n+start;
    float sum=0;
    if(start+32<=z.n){
        #pragma clang loop unroll(full)
        for(uint j=0;j<32;j++)sum+=p[j]*v[j*z.d];
    } else {
        for(uint j=0;j<z.n-start;j++)sum+=p[j]*v[j*z.d];
    }
    o[i]=sum;
}

kernel void mergeShort(F0,OUT,PARAM){
    uint r=i/32,l=i%32;
    float v=0;
    for(uint j=l;j<z.parts;j+=32)v+=a[r+j*z.heads*z.d];
    v=simd_sum(v);
    if(!l)o[r]=v;
}

// Stage BF16 weights as successive K x 16 panels, unchanged bits.
kernel void panels(device const ushort* w [[buffer(0)]],device ushort* out [[buffer(4)]],PARAM){
    uint row=i/z.k;
    out[(row/16*z.k+i%z.k)*16+row%16]=w[i];
}
inline void stripe(device const float* x,device const bfloat* w,device float* out,
                   uint k,uint m) {
    simdgroup_float8x8 r=make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_float8x8 s=r,t=r,u=r;
    for(uint j=0;j<k;j+=32){
        #pragma clang loop unroll(full)
        for(uint h=0;h<32;h+=8) {
            simdgroup_float8x8 x0,x1;
            simdgroup_matrix<bfloat,8,8> w0,w1;
            simdgroup_load(x0,x+j+h,k);
            simdgroup_load(x1,x+j+h+8*k,k);
            simdgroup_load(w0,w+(j+h)*16,16);
            simdgroup_load(w1,w+(j+h)*16+8,16);
            simdgroup_multiply_accumulate(r,x0,w0,r);
            simdgroup_multiply_accumulate(s,x0,w1,s);
            simdgroup_multiply_accumulate(t,x1,w0,t);
            simdgroup_multiply_accumulate(u,x1,w1,u);
        }
    }
    simdgroup_store(r,out,m);
    simdgroup_store(s,out+8,m);
    simdgroup_store(t,out+8*m,m);
    simdgroup_store(u,out+8*m+8,m);
}
kernel void projected(F0,device const bfloat* b [[buffer(1)]],OUT,PARAM){
    uint g=i/32,row=g/(z.m/16)*16,col=g%(z.m/16)*16;
    stripe(a+row*z.k,b+col*z.k,o+row*z.m+col,z.k,z.m);
}
// Input is a complete prefill tile with at most 4096 keys.
kernel void localNorm(F1,OUT,PARAM){
    uint r=i/256,l=i%256,end=z.start+r%z.rows+1,base=r*z.n;
    threadgroup float stash[8];
    float4 x[4];
    float4 top=-INFINITY;
    for(uint j=0;j<4;j++){
        uint p=l*4+1024*j;
        float4 val=p<z.n?*(device float4*)(o+base+p)*b[0]:float4(-INFINITY);
        x[j]=select(float4(-INFINITY),val,p+uint4(0,1,2,3)<end);
        top=max(top,x[j]);
    }
    float v=simd_max(max(max(top.x,top.y),max(top.z,top.w)));
    if(l%32==0)stash[l/32]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak=simd_max(l%32<8?stash[l%32]:-INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 totals=0;
    for(uint j=0;j<4;j++){
        x[j]=exp(x[j]-peak);
        totals+=x[j];
    }
    float sum=simd_sum((totals.x+totals.y)+(totals.z+totals.w));
    if(l%32==0)stash[l/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=simd_sum(l%32<8?stash[l%32]:0.f);
    for(uint j=0;j<4;j++){
        uint p=l*4+1024*j;
        if(p<z.n)*(device float4*)(o+base+p)=x[j]/sum;
    }
}

// For paired queries sharing a 128-wide KV head, fetch each key and
// value once for both heads. Preserve FP32 storage and accumulation.
kernel void pairedScores(F0,F1,OUT,PARAM) {
    uint g=i/32,key=g/z.n,pos=g%z.n,lane=i%32;
    float4 k=((device const float4*)b)[(key*z.cap+pos)*32+lane];
    device const float4* q=(device const float4*)a+key*64+lane;
    float r=simd_sum(dot(q[0],k)),s=simd_sum(dot(q[32],k));
    if(!lane){
        o[2*key*z.n+pos]=r;
        o[(2*key+1)*z.n+pos]=s;
    }
}
kernel void pairedValues(F0,F1,OUT,PARAM) {
    uint g=i/32,key=g%z.kv,part=g/z.kv,lane=i%32,start=part*32;
    device const float4* v=(device const float4*)b+(key*z.cap+start)*32+lane;
    device const float* p=a+2*key*z.n+start;
    float4 r=0,s=0;
    if(start+32<=z.n){
        #pragma clang loop unroll_count(8)
        for(uint j=0;j<32;j++){
            float4 x=v[j*32];
            r+=p[j]*x;
            s+=p[j+z.n]*x;
        }
    }else{
        for(uint j=0;j<z.n-start;j++){
            float4 x=v[j*32];
            r+=p[j]*x;
            s+=p[j+z.n]*x;
        }
    }
    ((device float4*)o)[g*64+lane]=r;
    ((device float4*)o)[g*64+lane+32]=s;
}

// Save exactly the per-lane fragments returned by Metal, using the same
// type and SIMD width at staging and consumption.
kernel void activationFragments(F0,device float4* out [[buffer(4)]],PARAM){
    uint g=i/32,row=g/(z.k/8)*16,k=g%(z.k/8)*8;
    simdgroup_float8x8 x,y;
    simdgroup_load(x,a+row*z.k+k,z.k);
    simdgroup_load(y,a+(row+8)*z.k+k,z.k);
    out[i]=float4(x.thread_elements()[0],x.thread_elements()[1],
                  y.thread_elements()[0],y.thread_elements()[1]);
}
kernel void weightFragments(device const bfloat* a [[buffer(0)]],device bfloat4* out [[buffer(4)]],PARAM){
    uint g=i/32,row=g/(z.k/8)*16,k=g%(z.k/8)*8;
    simdgroup_matrix<bfloat,8,8> x,y;
    simdgroup_load(x,a+row*z.k+k,z.k,ulong2(0),true);
    simdgroup_load(y,a+(row+8)*z.k+k,z.k,ulong2(0),true);
    out[i]=bfloat4(x.thread_elements()[0],x.thread_elements()[1],
                   y.thread_elements()[0],y.thread_elements()[1]);
}
kernel void fragmentProduct(device const float4* a [[buffer(0)]],
                            device const bfloat4* b [[buffer(1)]],OUT,PARAM) {
    uint g=i/32,row=g/(z.m/16)*16,col=g%(z.m/16)*16;
    simdgroup_float8x8 r=make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_float8x8 s=r,t=r,u=r;
    a+=row*(z.k/4)+i%32;
    b+=col*(z.k/4)+i%32;
    #pragma clang loop unroll_count(4)
    for(uint j=0;j<z.k;j+=8){
        simdgroup_float8x8 x0,x1;
        simdgroup_matrix<bfloat,8,8> w0,w1;
        float4 x=a[j*4];
        bfloat4 w=b[j*4];
        x0.thread_elements()[0]=x.x;x0.thread_elements()[1]=x.y;
        x1.thread_elements()[0]=x.z;x1.thread_elements()[1]=x.w;
        w0.thread_elements()[0]=w.x;w0.thread_elements()[1]=w.y;
        w1.thread_elements()[0]=w.z;w1.thread_elements()[1]=w.w;
        simdgroup_multiply_accumulate(r,x0,w0,r);
        simdgroup_multiply_accumulate(s,x0,w1,s);
        simdgroup_multiply_accumulate(t,x1,w0,t);
        simdgroup_multiply_accumulate(u,x1,w1,u);
    }
    device float* dst=o+row*z.m+col;
    simdgroup_store(r,dst,z.m);
    simdgroup_store(s,dst+8,z.m);
    simdgroup_store(t,dst+8*z.m,z.m);
    simdgroup_store(u,dst+8*z.m+8,z.m);
}

kernel void pickRow(F0,OUT,PARAM){o[i]=a[i];}

// Reuse two adjacent registers of staged input or weights.
template<uint R,uint C>
inline void blocked(device const float4* a,device const bfloat4* b,
                    device float* o,constant Params& z,uint i){
    uint g=i/32,row=g/(z.m/(C*16))*R*16,col=g%(z.m/(C*16))*C*16;
    simdgroup_float8x8 acc[2*R][2*C];
    #pragma clang loop unroll(full)
    for(uint r=0;r<2*R;r++)
        for(uint c=0;c<2*C;c++)acc[r][c]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    a+=row*(z.k/4)+i%32;
    b+=col*(z.k/4)+i%32;
    #pragma clang loop unroll_count(2)
    for(uint j=0;j<z.k;j+=8){
        simdgroup_float8x8 x[R*2];
        simdgroup_matrix<bfloat,8,8> w[C*2];
        for(uint r=0;r<R;r++){
            float4 p=a[(j+r*z.k)*4];
            x[r*2].thread_elements()[0]=p.x;x[r*2].thread_elements()[1]=p.y;
            x[r*2+1].thread_elements()[0]=p.z;x[r*2+1].thread_elements()[1]=p.w;
        }
        for(uint c=0;c<C;c++){
            bfloat4 p=b[(j+c*z.k)*4];
            w[c*2].thread_elements()[0]=p.x;w[c*2].thread_elements()[1]=p.y;
            w[c*2+1].thread_elements()[0]=p.z;w[c*2+1].thread_elements()[1]=p.w;
        }
        for(uint r=0;r<2*R;r++)
            for(uint c=0;c<2*C;c++)simdgroup_multiply_accumulate(acc[r][c],x[r],w[c],acc[r][c]);
    }
    for(uint r=0;r<2*R;r++)
        for(uint c=0;c<2*C;c++)simdgroup_store(acc[r][c],o+(row+r*8)*z.m+col+c*8,z.m);
}
#define BLOCK(name,R,C) kernel void name(device const float4* a [[buffer(0)]],device const bfloat4* b [[buffer(1)]],OUT,PARAM){blocked<R,C>(a,b,o,z,i);}
BLOCK(wideFragments,1,2)
BLOCK(tallFragments,2,1)
BLOCK(squareFragments,2,2)
