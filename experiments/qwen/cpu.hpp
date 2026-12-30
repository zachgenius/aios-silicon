#pragma once
#import <Foundation/Foundation.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "packed.hpp"

// Qwen3-0.6B CPU oracle. Read original named tensors separately from the
// compiler's packed image and retain independent FP32 keys and values.
#ifdef AIOS_ARM_IMAGE
extern "C" float aios_dot_4096(const uint16_t*,const float*);
extern "C" float aios_dot_12288(const uint16_t*,const float*);
#endif
namespace qref {
class CPU {
#ifdef AIOS_QWEN_8B
    static constexpr unsigned D=4096, H=128, Q=32, K=8, F=12288, V=151936, L=36, C=128;
    NSData* shards[5];
#ifdef AIOS_ARM_IMAGE
    bool assembly=false;
    NSData* parts[L+2];
#endif
#else
    static constexpr unsigned D=1024, H=128, Q=16, K=8, F=3072, V=151936, L=28, C=128;
#endif
    using Weight=const uint16_t*;
    struct Layer {
        Weight in, query, key, value, qnorm, knorm, out, post, gate, up, down;
    };
    NSData* data;
    bool quantized=false;
    NSData* highData;
    unsigned highMask=0;
    unsigned layerMasks[L]={};
    Weight embedding, finalNorm, head;
    Layer layers[L];
    std::vector<float> keys, values, states;
    unsigned pos=0;

    static void check(bool ok) {
        if (!ok) throw std::runtime_error("invalid Qwen3 CPU safetensors checkpoint");
    }
    static uint64_t integer(id number) {
        check([number isKindOfClass:NSNumber.class] &&
              std::strchr("iqIQ",[number objCType][0]) && [number longLongValue]>=0);
        return [number unsignedLongLongValue];
    }
    static float expand(uint16_t w) { return std::bit_cast<float>(uint32_t(w)<<16); }

    // Four independent accumulation chains. All matrix widths are multiples of 16.
    static float dot(Weight w,const float* x,unsigned n) {
        float32x4_t a={},b={},c={},d={};
        for (unsigned j=0;j<n;j+=16) {
            auto u=vld1q_u16(w+j),v=vld1q_u16(w+j+8);
            a=vfmaq_f32(a,vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u),16)),vld1q_f32(x+j));
            b=vfmaq_f32(b,vreinterpretq_f32_u32(vshll_high_n_u16(u,16)),vld1q_f32(x+j+4));
            c=vfmaq_f32(c,vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v),16)),vld1q_f32(x+j+8));
            d=vfmaq_f32(d,vreinterpretq_f32_u32(vshll_high_n_u16(v,16)),vld1q_f32(x+j+12));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)));
    }
    template<unsigned Bits>
    static void packedMat(Weight w,const float* x,float* y,unsigned rows,unsigned cols) {
        for (unsigned i=0;i<rows;++i)
            y[i]=blocks::decode<true,Bits>(blocks::row<Bits>(w,i,cols),cols,x,nullptr);
    }
    void mat(Weight w,const float* x,float* y,unsigned rows,unsigned cols,bool useHigh) const {
        if constexpr (compiled::bits!=16) {
            // Stay single-threaded for fidelity studies, including the original BF16 comparison.
            if (!quantized)
                for (unsigned i=0;i<rows;++i) y[i]=dot(w+i*cols,x,cols);
            else if (useHigh) packedMat<8>(w,x,y,rows,cols);
            else packedMat<4>(w,x,y,rows,cols);
            return;
        }
#ifdef AIOS_ARM_IMAGE
        if (assembly) {
            check(cols==D || cols==F);
            auto fn=cols==D ? aios_dot_4096 : aios_dot_12288;
            dispatch_apply((rows+127)/128,DISPATCH_APPLY_AUTO,^(size_t block) {
                unsigned first=unsigned(block)*128;
                for (unsigned i=first;i<std::min(first+128,rows);++i)
                    y[i]=fn(w+size_t(i)*cols,x);
            });
            return;
        }
#endif
        dispatch_apply((rows+127)/128,DISPATCH_APPLY_AUTO,^(size_t block) {
            unsigned first=unsigned(block)*128;
            for (unsigned i=first;i<std::min(first+128,rows);++i)
                y[i]=dot(w+i*cols,x,cols);
        });
    }
    static void norm(const float* x,Weight gain,float* y,unsigned n) {
        double sum=0;
        for (unsigned i=0;i<n;++i) sum+=double(x[i])*x[i];
        float scale=float(1/std::sqrt(sum/n+1e-6));
        for (unsigned i=0;i<n;++i) y[i]=x[i]*scale*expand(gain[i]);
    }
    static void rotate(float* vec,Weight gain,const float* co,const float* si) {
        norm(vec,gain,vec,H);
        for (unsigned i=0;i<H/2;++i) {
            float x=vec[i],y=vec[i+H/2];
            vec[i]=x*co[i]-y*si[i];
            vec[i+H/2]=y*co[i]+x*si[i];
        }
    }
    void attend(unsigned l,const float* query,float* result) const {
        for (unsigned h=0;h<Q;++h) {
            unsigned offset=l*C*K*H+(h/(Q/K))*H;
            const float* q=query+h*H;
            float scores[C];
            for (unsigned t=0;t<=pos;++t) {
                const float* k=keys.data()+offset+t*K*H;
                float sum=0;
                for (unsigned j=0;j<H;++j) sum+=q[j]*k[j];
                scores[t]=sum/std::sqrt(float(H));
            }
            float peak=*std::max_element(scores,scores+pos+1),z=0;
            for (unsigned t=0;t<=pos;++t) {
                scores[t]=std::exp(scores[t]-peak);
                z+=scores[t];
            }
            float* dst=result+h*H;
            std::fill_n(dst,H,0.f);
            for (unsigned t=0;t<=pos;++t) {
                const float* v=values.data()+offset+t*K*H;
                float p=scores[t]/z;
                for (unsigned j=0;j<H;++j) dst[j]+=p*v[j];
            }
        }
    }

public:
    using Policy=std::array<unsigned,L>;
    // The CPU walks tensor spans independently from the generated GPU offsets.
    // With two verified images, bind each family to Q4 or Q8 without repacking.
    CPU(NSData* image,unsigned mask,NSData* high,bool usePolicy=false,const Policy* plan=nullptr)
        :data(image),quantized(true),highData(high),highMask(mask),keys(L*C*K*H),values(L*C*K*H),states(L*D) {
        check(compiled::bits!=16 && mask<=31 && !(usePolicy && plan));
        if (plan) check(!(mask&blocks::Tied));
        size_t start=0,upper=0;
        unsigned current=mask;
        auto take=[&](size_t n,unsigned family=0)->Weight {
            bool promote=current&family;
            bool alternate=high && promote;
            NSData* src=alternate ? highData : data;
            size_t off=alternate ? upper : start;
            size_t span=family ? blocks::length(n,promote) : 2*n;
            check(off%256==0 && off+span<=src.length);
            start+=high && family ? blocks::length(n,false) : span;
            upper+=family ? blocks::length(n,true) : 2*n;
            return reinterpret_cast<Weight>(static_cast<const uint8_t*>(src.bytes)+off);
        };
        embedding=head=take(V*D,blocks::Tied);
        for (unsigned l=0;l<L;++l) {
            if (usePolicy) current=blocks::binding(l).mask;
            if (plan) {
                current=(*plan)[l];
                check(current<=30 && !(current&blocks::Tied));
            }
            layerMasks[l]=current;
            layers[l]={take(D),take(Q*H*D,blocks::QKV),take(K*H*D,blocks::QKV),
                   take(K*H*D,blocks::QKV),take(H),take(H),take(D*Q*H,blocks::Out),
                   take(D),take(F*D,blocks::GateUp),take(F*D,blocks::GateUp),take(D*F,blocks::Down)};
        }
        finalNorm=take(D);
        check(start==image.length && (!high || upper==high.length));
    }
    explicit CPU(NSData* image):CPU(image,blocks::mask,nil,blocks::layered) { check(image.length==compiled::bytes); }

#ifdef AIOS_ARM_IMAGE
    explicit CPU(NSArray<NSData*>* images):keys(L*C*K*H),values(L*C*K*H),states(L*D) {
        static_assert(D==4096 && F==12288 && L==36);
        check(images.count==L+2);
        assembly=true;
        for (unsigned i=0;i<L+2;++i) {
            parts[i]=images[i];
            check(parts[i].length==compiled::segments[i].length);
        }
        embedding=static_cast<Weight>(parts[0].bytes);
        for (unsigned l=0;l<L;++l) {
            auto base=static_cast<Weight>(parts[1+l].bytes);
            auto q=base+compiled::qkv/2;
            auto gate=base+compiled::gate_up/2;
            layers[l]={base+compiled::input/2,q,q+D*Q*H,q+D*(Q+K)*H,
                       base+compiled::qnorm/2,base+compiled::knorm/2,base+compiled::out/2,
                       base+compiled::post/2,gate,gate+F*D,base+compiled::down/2};
        }
        finalNorm=static_cast<Weight>(parts[L+1].bytes);
        head=finalNorm+D;
    }
#endif
    explicit CPU(const std::string& path):keys(L*C*K*H),values(L*C*K*H),states(L*D) {
        @autoreleasepool {
#ifdef AIOS_QWEN_8B
            // Resolve names from original shard headers, never from the generated schedule.
            NSMutableDictionary* tensors=[NSMutableDictionary dictionary];
            NSMutableDictionary* shardOf=[NSMutableDictionary dictionary];
            size_t base[5];
            for (int i=0;i<5;++i) {
                auto file=[NSString stringWithFormat:@"%s/model-%05d-of-00005.safetensors",path.c_str(),i+1];
                auto f=[NSData dataWithContentsOfFile:file options:NSDataReadingMappedAlways error:nil];
                check(f.length>=8);
                shards[i]=f;
                uint64_t n;
                std::memcpy(&n,f.bytes,8);
                check(n && n<=1048576 && n+8<=f.length);
                base[i]=n+8;
                auto json=[NSData dataWithBytes:static_cast<const uint8_t*>(f.bytes)+8 length:n];
                NSDictionary* rows=[NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
                check([rows isKindOfClass:NSDictionary.class]);
                for (NSString* k in rows) if (![k isEqual:@"__metadata__"]) {
                    check(!tensors[k]);
                    tensors[k]=rows[k]; shardOf[k]=@(i);
                }
            }
            check(tensors.count==11*L+3);
#else
            data=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]
                                        options:NSDataReadingMappedIfSafe error:nil];
            check(data.length==1503300328);
            auto bytes=static_cast<const uint8_t*>(data.bytes);
            uint64_t n;
            std::memcpy(&n,bytes,8);
            check(n>0 && n<=1048576 && n%8==0);
            auto json=[NSData dataWithBytes:bytes+8 length:n];
            NSDictionary* tensors=[NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
            check([tensors isKindOfClass:NSDictionary.class] && tensors.count==312 && tensors[@"__metadata__"]);
            size_t payload=data.length-8-n;
            std::vector<std::pair<size_t,size_t>> spans;
#endif
            auto tensor=[&](std::string name,unsigned rows,unsigned cols=0)->Weight {
                auto key=[NSString stringWithUTF8String:(name+".weight").c_str()];
#ifdef AIOS_QWEN_8B
                auto i=[shardOf[key] intValue];
                auto bytes=static_cast<const uint8_t*>(shards[i].bytes);
                size_t n=base[i]-8,payload=shards[i].length-base[i];
#endif
                NSDictionary* t=tensors[key];
                check([t isKindOfClass:NSDictionary.class] && [@"BF16" isEqual:t[@"dtype"]]);
                NSArray* shape=t[@"shape"];
                NSArray* offsets=t[@"data_offsets"];
                check([shape isKindOfClass:NSArray.class] && shape.count==(cols?2:1) &&
                      integer(shape[0])==rows && (!cols || integer(shape[1])==cols));
                check([offsets isKindOfClass:NSArray.class] && offsets.count==2);
                size_t begin=integer(offsets[0]),end=integer(offsets[1]);
                check(begin%2==0 && end<=payload && end>=begin && end-begin==2ull*rows*(cols?cols:1));
#ifndef AIOS_QWEN_8B
                spans.emplace_back(begin,end);
#endif
                return reinterpret_cast<Weight>(bytes+8+n+begin);
            };
            embedding=tensor("model.embed_tokens",V,D);
            head=tensor("lm_head",V,D);
            finalNorm=tensor("model.norm",D);
            for (unsigned l=0;l<L;++l) {
                auto prefix="model.layers."+std::to_string(l)+".";
                auto a=prefix+"self_attn.",m=prefix+"mlp.";
                layers[l]={tensor(prefix+"input_layernorm",D),tensor(a+"q_proj",Q*H,D),
                    tensor(a+"k_proj",K*H,D),tensor(a+"v_proj",K*H,D),tensor(a+"q_norm",H),
                    tensor(a+"k_norm",H),tensor(a+"o_proj",D,Q*H),tensor(prefix+"post_attention_layernorm",D),
                    tensor(m+"gate_proj",F,D),tensor(m+"up_proj",F,D),tensor(m+"down_proj",D,F)};
            }
#ifndef AIOS_QWEN_8B
            std::sort(spans.begin(),spans.end());
            size_t cursor=0;
            for (auto [lo,hi]:spans) { check(lo==cursor); cursor=hi; }
            check(cursor==payload && std::memcmp(embedding,head,2ull*V*D)==0);
#endif
        }
    }

    void reset() { pos=0; }
    const float* layer(unsigned i) const {
        if (i>=L || !pos) throw std::out_of_range("no such active CPU layer");
        return states.data()+i*D;
    }
    struct GateCapture {
        std::array<float,L*D> input;
        std::array<float,L*F> output;
    };
    struct ProjectionCapture {
        std::array<float,L*D> input;
        std::array<float,L*(Q+2*K)*H> qkv;
        std::array<float,D> headInput;
    };
    // E31 calibration only. Capture all block boundaries for one BF16 token.
    // Replaying the inputs leaves each candidate's causal KV cache independent.
    struct Residuals { float x[L+1][D]; };
    std::vector<float> step(unsigned token,GateCapture* capture=nullptr,ProjectionCapture* proj=nullptr,
                            bool needHead=true,const Residuals* fixed=nullptr,Residuals* save=nullptr,
                            unsigned first=0,const float* prefix=nullptr) {
        if (token>=V || pos>=C) throw std::out_of_range("Qwen3 CPU token or context overflow");
        float co[H/2],si[H/2],x[D],r[D],q[Q*H],att[Q*H],gate[F],up[F];
        for (unsigned j=0;j<H/2;++j) {
            float angle=pos*std::pow(1000000.f,-2.f*j/H);
            co[j]=std::cos(angle);
            si[j]=std::sin(angle);
        }
        // E32 can reuse the residual entering the first changed block. Unlike
        // the E31 local probe, all subsequent blocks propagate their own output.
        check(first<L && bool(first)==bool(prefix));
        if (prefix) {
            check(quantized && !fixed && !save && !capture && !proj);
            std::copy_n(prefix,D,x);
        } else if (fixed) {
            check(quantized && !save && !needHead);
        } else if (!quantized) {
            for (unsigned j=0;j<D;++j) x[j]=expand(embedding[token*D+j]);
        } else if (highMask&blocks::Tied) {
            blocks::decode<false,8>(blocks::row<8>(embedding,token,D),D,nullptr,x);
        } else blocks::decode<false,4>(blocks::row<4>(embedding,token,D),D,nullptr,x);
        for (unsigned l=first;l<L;++l) {
            if (fixed) std::copy_n(fixed->x[l],D,x);
            if (save) std::copy_n(x,D,save->x[l]);
            const auto& w=layers[l];
            unsigned row=(l*C+pos)*K*H;
            norm(x,w.in,r,D);
            mat(w.query,r,q,Q*H,D,layerMasks[l]&blocks::QKV);
            mat(w.key,r,keys.data()+row,K*H,D,layerMasks[l]&blocks::QKV);
            mat(w.value,r,values.data()+row,K*H,D,layerMasks[l]&blocks::QKV);
            if (proj) {
                // Capture before Q/K normalization and rotary mutation.
                auto dst=proj->qkv.data()+l*(Q+2*K)*H;
                std::copy_n(r,D,proj->input.data()+l*D);
                std::copy_n(q,Q*H,dst);
                std::copy_n(keys.data()+row,K*H,dst+Q*H);
                std::copy_n(values.data()+row,K*H,dst+(Q+K)*H);
            }
            for (unsigned j=0;j<Q;++j) rotate(q+j*H,w.qnorm,co,si);
            for (unsigned j=0;j<K;++j) rotate(keys.data()+row+j*H,w.knorm,co,si);
            attend(l,q,att);
            mat(w.out,att,r,D,Q*H,layerMasks[l]&blocks::Out);
            for (unsigned j=0;j<D;++j) x[j]+=r[j];
            norm(x,w.post,r,D);
            mat(w.gate,r,gate,F,D,layerMasks[l]&blocks::GateUp);
            mat(w.up,r,up,F,D,layerMasks[l]&blocks::GateUp);
            for (unsigned j=0;j<F;++j) gate[j]=gate[j]/(1.f+std::exp(-gate[j]))*up[j];
            if (capture) {
                std::copy_n(r,D,capture->input.data()+l*D);
                std::copy_n(gate,F,capture->output.data()+l*F);
            }
            mat(w.down,gate,r,D,F,layerMasks[l]&blocks::Down);
            for (unsigned j=0;j<D;++j) x[j]+=r[j];
            std::copy_n(x,D,states.data()+l*D);
        }
        if (save) std::copy_n(x,D,save->x[L]);
        if (!needHead) { ++pos; return {}; }
        norm(x,finalNorm,r,D);
        std::vector<float> logits(V);
        if (proj) std::copy_n(r,D,proj->headInput.data());
        mat(head,r,logits.data(),V,D,highMask&blocks::Tied);
        ++pos;
        return logits;
    }
};
}
