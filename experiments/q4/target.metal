#include <metal_stdlib>
using namespace metal;
#define CFG constant uint4& p [[buffer(12)]]
// X covers the original operator. Each Y slot is one prompt position.
// Stateful scans instead own a channel and traverse positions in order.
#define IDX uint2 tid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]
#define i tid.x
#define slot tid.y
#define IN(n,b) device const float* n [[buffer(b)]]
#define OUT(n,b) device float* n [[buffer(b)]]
inline float sig(float x) { return 1.f/(1.f+exp(-x)); }
inline float sw(float x) { return x*sig(x); }
inline float bf(device const ushort* w,uint j) { return as_type<float>(uint(w[j])<<16); }
inline float fp(device const uchar* w) { return float(*reinterpret_cast<device const half*>(w)); }

// A SIMD group owns one row of a dense or selected expert projection.
kernel void project(device const uchar* w [[buffer(0)]],IN(x,1),OUT(y,2),
                    device const uint* selected [[buffer(3)]],CFG,IDX) {
    uint r=i/32,l=i%32, cols=p.x, rows=p.y, type=p.z;
    // The HC down projection emits 256 gate inputs plus four injection logits.
    x+=slot*(p.w==2?8*cols:(cols==256?260:cols));
    y+=slot*(grid.x/32);
    selected+=slot*8;
    uint expert=r/rows, row=r;
    if (p.w) {
        row=selected[expert]*rows+r%rows;
        if (p.w==2) x+=expert*cols;
    }
    float sum=0;
    if (type==8) {
        w+=row*(cols/32)*34;
        for (uint j=l;j<cols;j+=32,w+=34)
            sum+=x[j]*float(as_type<char>(w[2+l]))*fp(w);
    } else if (type==14) {
        w+=row*(cols/256)*210;
        for (uint j=l;j<cols;j+=256,w+=210) {
            float z=0;
            for (uint s=0;s<8;++s) {
                uint lo=w[(s/4)*64+(s%2)*32+l];
                uint hi=w[128+(s/4)*32+l];
                int q=int(((lo>>((s%4)/2*4))&15)|(((hi>>(s%4*2))&3)<<4))-32;
                z+=float(q*int(as_type<char>(w[192+2*s+l/16])))*x[j+s*32];
            }
            sum+=z*fp(w+208);
        }
    } else if (type==12) {
        w+=row*(cols/256)*144;
        for (uint j=l;j<cols;j+=256,w+=144) {
            for (uint s=0;s<8;++s) {
                uint sc=s<4?(w[4+s]&63):((w[8+s]&15)|((w[s]>>6)<<4));
                uint mn=s<4?(w[8+s]&63):((w[8+s]>>4)|((w[4+s]>>6)<<4));
                uint q=(w[16+(s/2)*32+l]>>(4*(s%2)))&15;
                sum+=(fp(w)*float(sc*q)-fp(w+2)*float(mn))*x[j+32*s];
            }
        }
    } else if (type==30) {
        auto a=reinterpret_cast<device const ushort*>(w)+row*cols;
        for (uint j=l;j<cols;j+=32) sum+=x[j]*bf(a,j);
    } else {
        auto a=reinterpret_cast<device const float*>(w)+row*cols;
        for (uint j=l;j<cols;j+=32) sum+=x[j]*a[j];
    }
    sum=simd_sum(sum);
    if (!l) y[r]=sum;
}
kernel void rms(IN(x,0),IN(w,1),OUT(y,2),CFG,IDX) {
    x+=slot*(grid.x/32)*p.x; y+=slot*(grid.x/32)*p.x;
    uint k=i/32,l=i%32;
    x+=k*p.x; y+=k*p.x; w+=p.y?k*p.x:0;
    float z=0;
    for (uint j=l;j<p.x;j+=32) z+=x[j]*x[j];
    z=rsqrt(simd_sum(z)/float(p.x)+1e-6f);
    for (uint j=l;j<p.x;j+=32) y[j]=x[j]*z*w[j];
}
kernel void low(OUT(x,0),IDX) {
    x+=slot*260; x[i]=sw(x[i]*0.25f); }
kernel void mix4(IN(x,0),IN(g,1),OUT(y,2),IDX) {
    x+=slot*8192; g+=slot*8192; y+=slot*2048;
    float z=0;
    for (uint j=i;j<8192;j+=2048) z+=x[j]*sig(g[j]);
    y[i]=0.25f*z;
}
kernel void inject4(OUT(x,0),IN(g,1),IN(y,2),IDX) {
    x+=slot*8192; g+=slot*260; y+=slot*2048;
    x[i]+=2.f*sig(g[256+i/2048]*0.25f)*y[i%2048];
}
kernel void ple_gate(IN(k,0),IN(q,1),IN(v,2),OUT(y,3),IDX) {
    k+=slot*8192; q+=slot*8192; v+=slot*2048; y+=slot*8192;
    uint b=(i/32)*2048,l=i%32;
    float s=0;
    for (uint j=l;j<2048;j+=32) s+=k[b+j]*q[b+j];
    s=simd_sum(s)*rsqrt(2048.f);
    float g=sig(sign(s)*sqrt(max(abs(s),1e-6f)));
    for (uint j=l;j<2048;j+=32) y[b+j]=g*v[j];
}
kernel void ple_add(OUT(x,0),IN(g,1),IN(a,2),OUT(hist,3),
                    device const ushort* w [[buffer(4)]],CFG,IDX) {
    for(uint step=0;step<p.y;++step) {
        uint k=((p.x+step)%3)*8192+i;
        float s=a[i]*bf(w,4*i+3);
        for(uint t=0;t<3;++t) s+=hist[k+24576*t]*bf(w,4*i+t);
        hist[k]=hist[k+24576]; hist[k+24576]=hist[k+49152]; hist[k+49152]=a[i];
        x[i]+=g[i]+sw(s);
        x+=8192; g+=8192; a+=8192;
    }
}
kernel void conv(IN(x,0),IN(w,1),OUT(history,2),OUT(y,3),CFG,IDX) {
    device float* h=history+3*i;
    w+=4*i;
    for(uint step=0;step<p.x;++step) {
        y[i]=sw(h[0]*w[0]+h[1]*w[1]+h[2]*w[2]+x[i]*w[3]);
        h[0]=h[1]; h[1]=h[2]; h[2]=x[i];
        x+=12288; y+=8192;
    }
}
kernel void unit_norm(OUT(x,0),IDX) {
    x+=slot*8192;
    x+=(i/32)*128;
    float z=0;
    for(uint j=i%32;j<128;j+=32) z+=x[j]*x[j];
    z=rsqrt(simd_sum(z)+1e-6f);
    for(uint j=i%32;j<128;j+=32) x[j]*=z;
}
kernel void delta(IN(x,0),IN(ba,1),IN(a,2),IN(dt,3),OUT(state,4),OUT(y,5),CFG,IDX) {
    uint r=i/32,l=i%32,h=r/128;
    for(uint step=0;step<p.x;++step) {
#ifdef SOURCE_HEAD_ORDER
        // Original BF16 value heads share each query/key in consecutive pairs.
        device const float* q=x+128*(h/2);
#else
        device const float* q=x+128*(h%16);
#endif
        device const float* k=q+2048;
        device float* m=state+128*r;
        float alpha=ba[32+h]+dt[h];
        float decay=exp(a[h]*(max(alpha,0.f)+log(1.f+exp(-abs(alpha)))));
        float d=0,old[4];
        for (uint t=0;t<4;++t) {
            uint j=l+32*t;
            old[t]=decay*m[j];
            d+=old[t]*k[j];
        }
        d=(x[4096+r]-simd_sum(d))*sig(ba[h]);
        float v=0;
        for(uint t=0;t<4;++t) {
            uint j=l+32*t;
            float u=old[t]+k[j]*d;
            m[j]=u;
            v+=u*q[j];
        }
        v=simd_sum(v);
        if(!l) y[r]=v*rsqrt(128.f);
        x+=8192; ba+=64; y+=4096;
    }
}
kernel void gate_out(OUT(y,0),IN(z,1),IDX) {
    y+=slot*4096; z+=slot*12288; y[i]*=sig(z[8192+i]); }
kernel void rotate_qk(OUT(x,0),IN(w,1),CFG,IDX) {
    x+=slot*(grid.x/32)*p.x;
    uint l=i%32;
    x+=(i/32)*p.x;
    float z=0;
    for(uint j=l;j<256;j+=32) z+=x[j]*x[j];
    float scale=rsqrt(simd_sum(z)/256.f+1e-6f);
    for(uint j=l;j<256;j+=32) x[j]*=scale*w[j];
    float angle=float(p.y+slot)*pow(1e7f,-float(l)/32.f);
    float a=x[l],b=x[l+32];
    x[l]=a*cos(angle)-b*sin(angle);
    x[l+32]=b*cos(angle)+a*sin(angle);
}
// All positions fit the QSA selection budget for C=128.
kernel void attend(IN(q,0),IN(k,1),IN(v,2),OUT(y,3),CFG,IDX) {
    q+=slot*8192; y+=slot*4096;
    uint h=i/32,l=i%32;
    q+=h*512;
    float peak=-INFINITY,total=0,acc[8]={};
    for(uint t=0;t<=p.x+slot;++t) {
        uint base=t*512+(h/8)*256+l;
        float dot=0;
        for(uint d=0;d<8;++d) dot+=q[l+32*d]*k[base+d*32];
        dot=simd_sum(dot)/16.f;
        float m=max(dot,peak),a=exp(peak-m),b=exp(dot-m);
        total=total*a+b; peak=m;
        for(uint d=0;d<8;++d) acc[d]=acc[d]*a+b*v[base+32*d];
    }
    for(uint d=0;d<8;++d) y[h*256+l+32*d]=acc[d]/total*sig(q[256+l+32*d]);
}
kernel void route(IN(x,0),device uint* ids [[buffer(1)]],OUT(weights,2),IDX) {
    x+=slot*256; ids+=slot*8; weights+=slot*8;
    float a[8];
    for(uint j=0;j<8;++j) a[j]=x[i+32*j];
    float top=0,z=0;
    for(uint t=0;t<8;++t) {
        float best=-INFINITY;
        uint pos=256;
        for(uint j=0;j<8;++j) if(a[j]>best) { best=a[j]; pos=i+32*j; }
        float peak=simd_max(best);
        uint chosen=simd_min(best==peak?pos:256u);
        if(i==chosen%32 && chosen<256) a[chosen/32]=-INFINITY;
        if(!t) top=peak;
        float mass=exp(peak-top);
        z+=mass;
        if(i==t) { ids[t]=min(chosen,255u); weights[t]=mass; }
    }
    if(i<8) weights[i]/=z;
}
kernel void activate(OUT(x,0),IN(up,1),IDX) {
    x+=slot*grid.x; up+=slot*grid.x; x[i]=sw(x[i])*up[i]; }
kernel void combine(IN(routed,0),IN(sharedOut,1),IN(mass,2),IN(g,3),OUT(y,4),IDX) {
    routed+=slot*16384; sharedOut+=slot*2048; mass+=slot*8; g+=slot; y+=slot*2048;
    float sum=sharedOut[i]*sig(g[0]);
    for(uint k=0;k<8;++k) sum+=mass[k]*routed[2048*k+i];
    y[i]=sum;
}

// Q8_0 down/inject. Preserve the lane's accumulation order while exposing
// independent block loads to the compiler for this long, narrow projection.
kernel void hc_down(device const uchar* w [[buffer(0)]],IN(x,1),OUT(y,2),IDX) {
    uint r=i/32,l=i%32;
    w+=r*256*34;
    x+=slot*8192;
    float s=0;
    #pragma clang loop unroll_count(16)
    for(uint k=0;k<256;++k) {
        auto b=w+34*k;
        s+=x[k*32+l]*float(as_type<char>(b[2+l]))*fp(b);
    }
    s=simd_sum(s);
    if(!l) y[slot*260+r]=s;
}

// Reuse each Q8_0 weight for up to four consecutive prompt positions.
kernel void qkv4(device const uchar* w [[buffer(0)]],IN(x,1),OUT(y,2),CFG,IDX) {
    uint r=i/32,l=i%32,base=slot*4;
    w+=r*64*34;
    float4 s=0;
    for(uint k=0;k<64;++k) {
        auto b=w+34*k;
        float q=float(as_type<char>(b[2+l]));
        float d=fp(b);
        for(uint j=0;j<4;++j)
            if(base+j<p.w) s[j]+=x[(base+j)*2048+k*32+l]*q*d;
    }
    s=simd_sum(s);
    if(!l) for(uint j=0;j<4;++j)
        if(base+j<p.w) y[(base+j)*12288+r]=s[j];
}

kernel void rms2048(IN(x,0),IN(w,1),OUT(y,2),IDX) {
    uint lane=i%32,start=(slot*4+i/32)*2048+lane;
    float v[64],s=0;
    #pragma unroll
    for(uint k=0;k<64;++k) {
        v[k]=x[start+32*k];
        s+=v[k]*v[k];
    }
    float inv=rsqrt(simd_sum(s)/2048.f+1e-6f);
    #pragma unroll
    for(uint k=0;k<64;++k) y[start+32*k]=v[k]*inv*w[(i/32)*2048+lane+32*k];
}

#undef i
#undef slot

// Greedy reduction. A NaN or infinity anywhere fails the request.
struct Choice { float score; uint index; uint bad; };
struct History { uint count,stop,prev,older; uint ids[64]; uint prefix; };
inline Choice best(Choice v) {
    float peak=simd_max(v.score);
    uint index=simd_min(v.score==peak?v.index:0xffffffffu);
    return {peak,index,simd_max(v.bad)};
}
kernel void shortlist(IN(scores,0),device Choice* out [[buffer(1)]],uint u [[thread_position_in_grid]]) {
    Choice v={-INFINITY,0xffffffffu,0};
    for(uint j=u;j<248320;j+=32768) {
        float s=scores[j];
        if(!isfinite(s)) v.bad=1;
        else if(s>v.score) {v.score=s; v.index=j;}
    }
    v=best(v);
    if(u%32==0) out[u/32]=v;
}
kernel void choose(device const Choice* src [[buffer(0)]],device History& h [[buffer(1)]],
                   uint lane [[thread_position_in_grid]]) {
    if(h.stop) return;
    Choice v={-INFINITY,0xffffffffu,0};
    for(uint j=lane;j<1024;j+=32) {
        Choice c=src[j];
        v.bad|=c.bad;
        if(c.score>v.score || (c.score==v.score && c.index<v.index)) {
            v.score=c.score; v.index=c.index;
        }
    }
    v=best(v);
    if(!lane) {
        if(v.bad || v.index>=248320 || h.count>=64) { h.stop=2; return; }
        h.ids[h.count++]=v.index;
        h.stop=uint(v.index==248044 || v.index==248046);
    }
}
inline float read8(device const uchar* w,uint j) {
    w+=(j/32)*34;
    return float(as_type<char>(w[2+j%32]))*fp(w);
}
// Segments start on multiples of 2^24 rows. No table data is repacked.
kernel void lookup(
    device const uchar* table0 [[buffer(0)]],
    device const uchar* table1 [[buffer(1)]],
    device const uchar* table2 [[buffer(2)]],
    device const uchar* table3 [[buffer(3)]],
    device const uchar* table4 [[buffer(4)]],
    device const uchar* table5 [[buffer(5)]],
    device const uchar* table6 [[buffer(6)]],
    device const uchar* table7 [[buffer(7)]],
    device const uchar* table8 [[buffer(8)]],
    device const uchar* table9 [[buffer(9)]],
    device const uchar* words [[buffer(10)]], constant ulong* meta [[buffer(11)]],
    device const History& h [[buffer(12)]],OUT(res,13),OUT(ple,14),
    uint u [[thread_position_in_grid]]) {
    if(h.stop) return;
    uint token=h.ids[h.count-1];
    float e=read8(words,token*2048+u);
    for(uint k=0;k<4;++k) res[u+2048*k]=e;
    uint head=u/128;
    ulong key=(meta[0]*token)^(meta[1]*h.prev);
    if(head>=8) key^=meta[2]*h.older;
    uint row=uint(meta[3+head]+key%meta[19+head]);
    uint j=(row&0xffffffu)*128+u%128;
    switch(row>>24) {
        case 0: ple[u]=read8(table0,j); break;
        case 1: ple[u]=read8(table1,j); break;
        case 2: ple[u]=read8(table2,j); break;
        case 3: ple[u]=read8(table3,j); break;
        case 4: ple[u]=read8(table4,j); break;
        case 5: ple[u]=read8(table5,j); break;
        case 6: ple[u]=read8(table6,j); break;
        case 7: ple[u]=read8(table7,j); break;
        case 8: ple[u]=read8(table8,j); break;
        case 9: ple[u]=read8(table9,j); break;
    }
}
kernel void advance(device History& h [[buffer(0)]]) {
    if(!h.stop) {
        uint token=h.ids[h.count-1];
        h.older=token==248044?248044:h.prev;
        h.prev=token;
    }
}

// Draft block input [normalized next embedding, normalized trunk stream].
kernel void mtp_join(IN(h,0),IN(e,1),OUT(out,2),uint2 p [[thread_position_in_grid]]) {
    uint u=p.x, j=p.y*16384+(u/2048)*4096+u%2048;
    out[j]=e[p.y*2048+u%2048];
    out[j+2048]=h[p.y*8192+u];
}

// Replay binds fixed addresses. Advance publishes the absolute position
// separately for the PLE ring, causal attention and both rotary kernels.
kernel void advance_replay(device History& h [[buffer(0)]],device uint4* params [[buffer(1)]]) {
    if(h.stop) return;
    uint pos=h.prefix+h.count-1, token=h.ids[h.count-1];
    params[0]=uint4(pos,1,0,0);
    params[16]=uint4(512,pos,0,0);
    params[32]=uint4(256,pos,0,0);
    h.older=token==248044?248044:h.prev;
    h.prev=token;
}
kernel void cache_one(IN(k,0),IN(v,1),OUT(keys,2),OUT(values,3),CFG,IDX) {
    keys[p.x*512+tid.x]=k[tid.x];
    values[p.x*512+tid.x]=v[tid.x];
}
kernel void copy_scores(IN(src,0),OUT(dst,1),IDX) {
    dst[tid.x]=src[tid.x];
}

// Fuse two routed dots and SwiGLU. Keep each lane's original reduction order.
kernel void routed_pair(device const uchar* gate [[buffer(0)]],
                        device const uchar* up [[buffer(1)]],IN(x,2),OUT(out,3),
                        device const uint* selected [[buffer(4)]],CFG,IDX) {
    uint r=tid.x/32,l=tid.x%32;
    uint row=selected[tid.y*8+r/512]*512+r%512;
    x+=tid.y*2048;
    float2 sum=0;
    if(p.x==8) {
        uint off=row*64*34;
        for(uint j=l;j<2048;j+=32,off+=34) {
            float2 q=float2(as_type<char>(gate[off+2+l]),as_type<char>(up[off+2+l]));
            sum+=x[j]*q*float2(fp(gate+off),fp(up+off));
        }
    } else {
        uint off=row*8*210;
        for(uint j=l;j<2048;j+=256,off+=210) {
            float2 z=0;
            for(uint s=0;s<8;++s) {
                uint a=off+s/4*64+s%2*32+l,b=off+128+s/4*32+l,c=off+192+2*s+l/16;
                uint2 lo=uint2(gate[a],up[a]),hi=uint2(gate[b],up[b]);
                int2 q=int2(((lo>>((s%4)/2*4))&15u)|(((hi>>(s%4*2))&3u)<<4))-32;
                z+=float2(q*int2(as_type<char>(gate[c]),as_type<char>(up[c])))*x[j+s*32];
            }
            sum+=z*float2(fp(gate+off+208),fp(up+off+208));
        }
    }
    sum=simd_sum(sum);
    if(!l) out[tid.y*4096+r]=sw(sum.x)*sum.y;
}

// Reuse one Q4_K vocabulary row across up to four verification positions.
kernel void vocab4(device const uchar* w [[buffer(0)]],IN(x,1),OUT(y,2),CFG,IDX) {
    uint r=tid.x/32,l=tid.x%32,base=tid.y*4;
    w+=r*8*144;
    float4 sums=0;
    for(uint j=l;j<2048;j+=256,w+=144) {
        for(uint s=0;s<8;++s) {
            uint sc=s<4?(w[4+s]&63):((w[8+s]&15)|((w[s]>>6)<<4));
            uint mn=s<4?(w[8+s]&63):((w[8+s]>>4)|((w[4+s]>>6)<<4));
            uint q=(w[16+(s/2)*32+l]>>(4*(s%2)))&15;
            float value=fp(w)*float(sc*q)-fp(w+2)*float(mn);
            for(uint k=0;k<4;++k) if(base+k<p.x)
                sums[k]+=value*x[(base+k)*2048+j+32*s];
        }
    }
    sums=simd_sum(sums);
    if(!l) for(uint k=0;k<4;++k) if(base+k<p.x) y[(base+k)*248320+r]=sums[k];
}

// Verification records inputs and rank-one updates. The live recurrent
// matrices remain unchanged until the selected prefix is known.
constant uint strideJ=18432; // 8192 conv, 2048 keys, 4096 decay, 4096 error
kernel void trial_conv(IN(x,0),IN(w,1),IN(mem,2),OUT(y,3),OUT(log,4),CFG,IDX) {
    uint u=tid.x;
    w+=4*u;
    float a=mem[3*u],b=mem[3*u+1],c=mem[3*u+2];
    for(uint t=0;t<p.x;++t) {
        float v=x[t*12288+u];
        y[t*8192+u]=sw(a*w[0]+b*w[1]+c*w[2]+v*w[3]);
        log[t*strideJ+u]=v;
        a=b;b=c;c=v;
    }
}
kernel void trial_ple(OUT(x,0),IN(g,1),IN(a,2),IN(hist,3),
                      device const ushort* w [[buffer(4)]],OUT(log,5),CFG,IDX) {
    uint u=tid.x;
    for(uint t=0;t<p.y;++t) {
        uint k=((p.x+t)%3)*8192+u;
        float s=a[u]*bf(w,4*u+3);
        for(uint h=0;h<3;++h) {
            int j=int(t)-9+3*int(h);
            s+=(j>=0?log[uint(j)*8192+u]:hist[k+(h+t/3)*24576])*bf(w,4*u+h);
        }
        log[t*8192+u]=a[u];
        x[u]+=g[u]+sw(s);
        x+=8192; g+=8192; a+=8192;
    }
}
kernel void trial_delta(IN(x,0),IN(ba,1),IN(a,2),IN(dt,3),IN(state,4),OUT(y,5),OUT(log,6),CFG,IDX) {
    uint r=tid.x/32,l=tid.x%32,h=r/128;
    float old[4];
    for(uint j=0;j<4;++j) old[j]=state[128*r+l+32*j];
    for(uint t=0;t<p.x;++t) {
        device const float* q=x+128*(h%16);
        device const float* k=q+2048;
        float alpha=ba[32+h]+dt[h];
        float decay=exp(a[h]*(max(alpha,0.f)+metal::log(1.f+exp(-abs(alpha)))));
        float d=0;
        for(uint j=0;j<4;++j) {
            old[j]=decay*old[j];
            d+=old[j]*k[l+32*j];
        }
        d=(x[4096+r]-simd_sum(d))*sig(ba[h]);
        float v=0;
        for(uint j=0;j<4;++j) {
            uint z=l+32*j;
            old[j]=old[j]+k[z]*d;
            v+=old[j]*q[z];
            if(h<16 && r%128==0) log[8192+128*h+z]=k[z];
        }
        if(!l) { log[10240+r]=decay; log[14336+r]=d; }
        v=simd_sum(v);
        if(!l) y[r]=v*rsqrt(128.f);
        x+=8192;ba+=64;y+=4096;log+=strideJ;
    }
}
kernel void commit_prefix(OUT(state,0),IN(records,1),IN(ple,2),CFG,IDX) {
    uint u=tid.x,layer=u/131072,z=u%131072,r=z/32,l=z%32;
    device float* m=state+layer*548864;
    device const float* log=records+layer*8*strideJ;
    if(z<8192) {
        device float* hist=m+3*z;
        for(uint t=0;t<p.x;++t) {
            hist[0]=hist[1];hist[1]=hist[2];hist[2]=log[t*strideJ+z];
        }
    }
    if(u<8192) {
        device float* hist=state+30*548864+10*128*1024;
        for(uint t=0;t<p.x;++t) {
            uint k=((p.y+t)%3)*8192+u;
            hist[k]=hist[k+24576];hist[k+24576]=hist[k+49152];hist[k+49152]=ple[t*8192+u];
        }
    }
    m+=24576+128*r;
    for(uint j=0;j<4;++j) {
        uint col=l+32*j;
        float a=m[col];
        for(uint t=0;t<p.x;++t) {
            uint base=t*strideJ;
            float old=log[base+10240+r]*a;
            a=old+log[base+8192+128*((r/128)%16)+col]*log[base+14336+r];
        }
        m[col]=a;
    }
}

// DFlash2. All learned tensors are BF16, activation and KV storage FP32.
kernel void df_tap(IN(src,0),OUT(taps,1),CFG,IDX) {
    taps[tid.y*10240+2048*p.x+tid.x]=src[tid.y*2048+tid.x];
}
kernel void df_dense(device const ushort* w [[buffer(0)]],IN(x,1),OUT(y,2),CFG,IDX) {
    uint row=tid.x/32,l=tid.x%32,start=tid.y*4;
    float4 v=0;
    w+=row*p.x;
    for(uint j=l;j<p.x;j+=32) {
        float a=bf(w,j);
        for(uint k=0;k<4;++k) if(start+k<p.z) v[k]+=x[(start+k)*p.x+j]*a;
    }
    v=simd_sum(v);
    if(!l) for(uint k=0;k<4;++k) if(start+k<p.z) y[(start+k)*p.y+row]=v[k];
}
// Per position, one pair of two-tap kernels for each group of 16 channels.
// The second convolution uses the deltas computed from the normalized input.
kernel void df_conv(IN(x,0),IN(deltas,1),device const ushort* base [[buffer(2)]],
                    OUT(y,3),CFG,IDX) {
    uint c=tid.x,t=tid.y,i=t*2048+c;
    float v=0;
    for(uint tap=0;tap<2 && tap<=t;++tap) {
        uint k=2*p.x+tap;
        v+=(bf(base,k*2048+c)+deltas[t*512+k*128+c/16])*x[i-2048*tap];
    }
    if(p.x) y[i]+=v;
    else y[i]=v;
}
kernel void df_rms(IN(x,0),device const ushort* w [[buffer(1)]],OUT(y,2),CFG,IDX) {
    uint base=tid.y*p.x;
    float sum=0;
    for(uint j=tid.x;j<p.x;j+=32) sum+=x[base+j]*x[base+j];
    float inv=rsqrt(simd_sum(sum)/float(p.x)+1e-6f);
    for(uint j=tid.x;j<p.x;j+=32) y[base+j]=x[base+j]*inv*bf(w,j);
}
kernel void df_rope(OUT(x,0),device const ushort* w [[buffer(1)]],CFG,IDX) {
    uint l=tid.x%32;
    x+=128*((tid.y*grid.x+tid.x)/32);
    float z=0;
    for(uint c=l;c<128;c+=32) z+=x[c]*x[c];
    float inv=rsqrt(simd_sum(z)/128.f+1e-6f);
    for(uint c=l;c<64;c+=32) {
        float a=x[c]*inv*bf(w,c),b=x[c+64]*inv*bf(w,c+64);
        float angle=float(p.x+tid.y)*pow(1e7f,-float(c)/64.f);
        x[c]=a*cos(angle)-b*sin(angle);
        x[c+64]=b*cos(angle)+a*sin(angle);
    }
}
kernel void df_attention(IN(q,0),IN(k,1),IN(v,2),OUT(out,3),CFG,IDX) {
    uint h=tid.x/32,l=tid.x%32;
    q+=2048*tid.y+128*h;
    out+=2048*tid.y+128*h;
    float4 a=0;
    float maxval=-INFINITY,den=0;
    for(uint t=0;t<=p.x+tid.y;++t) {
        uint off=t*256+(h/8)*128+l;
        float score=0;
        for(uint j=0;j<4;++j) score+=q[l+32*j]*k[off+32*j];
        score=simd_sum(score)*rsqrt(128.f);
        float m=max(maxval,score);
        float keep=exp(maxval-m),next=exp(score-m);
        for(uint j=0;j<4;++j) a[j]=keep*a[j]+next*v[off+32*j];
        den=den*keep+next;
        maxval=m;
    }
    for(uint j=0;j<4;++j) out[l+32*j]=a[j]/den;
}
// 32 lanes x 8 entries, 970 complete shards. Each keeps its own top 16.
kernel void df_candidates(IN(scores,0),device uint* ids [[buffer(1)]],IDX) {
    uint l=tid.x%32,shard=tid.x/32;
    uint start=256*shard+l;
    float v[8];
    for(uint j=0;j<8;++j) v[j]=scores[tid.y*248320+start+32*j];
    for(uint n=0;n<16;++n) {
        float best=-INFINITY;
        uint chosen=0;
        for(uint j=0;j<8;++j) if(v[j]>best) { best=v[j]; chosen=j; }
        float top=simd_max(best);
        uint id=simd_min(best==top?start+32*chosen:0xffffffffu);
        if(!l) ids[(tid.y*970+shard)*16+n]=id;
        if(start+32*chosen==id) v[chosen]=-INFINITY;
    }
}

// Pair the first and second occurrence of each expert, then the third
// and fourth, etc. A singleton points to itself. At most 8*8 assignments.
kernel void pair_routes(device const uint* ids [[buffer(0)]],
                        device uint* peer [[buffer(1)]],CFG,IDX) {
    uint u=tid.x,rank=0,prev=u,next=u;
    for(uint j=0;j<p.x;++j) {
        if(ids[j]!=ids[u]) continue;
        if(j<u) { ++rank; prev=j; }
        if(j>u) { next=j; break; }
    }
    peer[u]=(rank&1)?prev:next;
}

// One SIMD group owns a row. The owner of a repeated expert reads its
// weights once and writes both destination slots, preserving route order.
inline float routed_input(float,device const float* a,device const float*,uint j) { return a[j]; }
inline float2 routed_input(float2,device const float* a,device const float* b,uint j) { return float2(a[j],b[j]); }
template <typename T>
inline T expert_dot(device const uchar* w, device const float* a, device const float* b,
                    uint lane,uint cols,uint kind) {
    T sum=0;
    if(kind==8) {
        for(uint j=lane;j<cols;j+=32,w+=34) {
            T x=routed_input(sum,a,b,j);
            sum+=x*float(as_type<char>(w[2+lane]))*fp(w);
        }
    } else {
        for(uint j=lane;j<cols;j+=256,w+=210) {
            T z=0;
            #pragma unroll
            for(uint s=0;s<8;++s) {
                uint lo=w[(s/4)*64+(s%2)*32+lane];
                uint hi=w[128+(s/4)*32+lane];
                int q=int(((lo>>((s%4)/2*4))&15)|(((hi>>(s%4*2))&3)<<4))-32;
                T x=routed_input(sum,a,b,j+32*s);
                z+=float(q*int(as_type<char>(w[192+2*s+lane/16])))*x;
            }
            sum+=z*fp(w+208);
        }
    }
    return simd_sum(sum);
}

kernel void expert_rows(device const uchar* w [[buffer(0)]],IN(x,1),OUT(y,2),
                        device const uint* ids [[buffer(3)]],
                        device const uint* mates [[buffer(4)]],CFG,IDX) {
    uint row=tid.x/32,l=tid.x%32,r=row%p.y;
    uint i=tid.y*8+row/p.y,j=(p.w&4)?mates[i]:i;
    if(j<i) return;
    uint stride=p.z==8?p.x/32*34:p.x/256*210;
    w+=(ids[i]*p.y+r)*stride;
    bool down=(p.w&3)==2;
    device const float* a=x+(down?i:i/8)*p.x;
    if(i==j) {
        float s=expert_dot<float>(w,a,a,l,p.x,p.z);
        if(!l) y[i*p.y+r]=s;
    } else {
        device const float* b=x+(down?j:j/8)*p.x;
        float2 s=expert_dot<float2>(w,a,b,l,p.x,p.z);
        if(!l) { y[i*p.y+r]=s.x; y[j*p.y+r]=s.y; }
    }
}

// One unrolled weight stream feeds 2 or 4 positions in a verification
// window. Only the up projection of the mixer has a padded input stride.
kernel void shared_q8(device const uchar* w [[buffer(0)]],IN(x,1),OUT(y,2),CFG,IDX) {
    uint r=tid.x/32,l=tid.x%32,n=p.z,step=p.x==256?260:p.x;
    w+=r*(p.x/32)*34;
    if(n==2) {
        float2 sum=0;
        #pragma clang loop unroll_count(8)
        for(uint j=l;j<p.x;j+=32,w+=34)
            sum+=float2(x[j],x[j+step])*float(as_type<char>(w[2+l]))*fp(w);
        sum=simd_sum(sum);
        if(!l) { y[r]=sum.x; y[r+p.y]=sum.y; }
        return;
    }
    uint base=tid.y*4;
    x+=base*step;
    uint b=min(n-base-1,1u)*step,c=min(n-base-1,2u)*step,d=min(n-base-1,3u)*step;
    float4 sum=0;
    #pragma clang loop unroll_count(8)
    for(uint j=l;j<p.x;j+=32,w+=34)
        sum+=float4(x[j],x[j+b],x[j+c],x[j+d])*float(as_type<char>(w[2+l]))*fp(w);
    sum=simd_sum(sum);
    if(!l) for(uint k=0;k<4;++k) if(base+k<n) y[(base+k)*p.y+r]=sum[k];
}

// Decode a complete Q4_K superblock with compile-time subblock indices.
// A single SIMD group evaluates one vocabulary row for the entire window.
template <uint N>
inline void packed_scores(device const uchar* w,device const float* x,device float* y,
                          uint r,uint l,uint n) {
    float sums[N]={};
    w+=r*8*144;
    for(uint j=l;j<2048;j+=256,w+=144) {
        float scale=fp(w),bias=fp(w+2);
        #pragma unroll
        for(uint s=0;s<8;++s) {
            uint sc=s<4?(w[4+s]&63):((w[8+s]&15)|((w[s]>>6)<<4));
            uint mn=s<4?(w[8+s]&63):((w[8+s]>>4)|((w[4+s]>>6)<<4));
            uint q=(w[16+(s/2)*32+l]>>(4*(s%2)))&15;
            float value=scale*float(sc*q)-bias*float(mn);
            #pragma unroll
            for(uint k=0;k<N;++k) sums[k]+=value*x[min(k,n-1)*2048+j+32*s];
        }
    }
    #pragma unroll
    for(uint k=0;k<N;++k) {
        float score=simd_sum(sums[k]);
        if(!l && k<n) y[k*248320+r]=score;
    }
}
kernel void packed_head(device const uchar* w [[buffer(0)]],IN(x,1),OUT(y,2),CFG,IDX) {
    uint r=tid.x/32,l=tid.x%32;
    if(p.x==2) packed_scores<2>(w,x,y,r,l,p.x);
    else if(p.x<=4) packed_scores<4>(w,x,y,r,l,p.x);
    else packed_scores<8>(w,x,y,r,l,p.x);
}
