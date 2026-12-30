"""FP32 arithmetic for short, contiguous, affine rows on the checked path."""


def gelu_table(g,polynomial):
    """Compile the scalar host expf rounding corrections for all relevant |z|."""
    from pathlib import Path
    import subprocess
    from tempfile import TemporaryDirectory
    import numpy as np
    from ir import check

    # Index by bits of |x/sqrt(2)|, independent of the checkpoint and samples.
    # Below 2^-13 exp(-z*z) rounds to one. At 8 and above erf saturates.
    # Share one zero block. Each other block stores 128 signed corrections.
    code="""
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace std;
int main(){
    constexpr unsigned blocks=1u<<20;
    vector<uint32_t> offsets(blocks),words(8);
    unsigned count=0;
    for(unsigned block=0;block<blocks;++block){
        uint32_t delta[8]={};
        bool changed=false;
        for(unsigned j=0;j<128;++j){
            float z=bit_cast<float>((114u<<23)+(block<<7)+j);
            float x=z*z;
            """+polynomial+"""
            float predicted=ldexp(1.0f+fma(r*r,p,r),int(k));
            int diff=bit_cast<int>(exp(-x))-bit_cast<int>(predicted);
            if(diff < -1 || diff > 1)return 1;
            if(diff){
                changed=true;
                count++;
                delta[j/16]|=(diff<0 ? 2u : 1u)<<(2*(j%16));
            }
        }
        if(changed){
            offsets[block]=words.size();
            words.insert(words.end(),delta,delta+8);
        }
    }
    fprintf(stderr,"expf corrections %u of %u\\n",count,blocks*128);
    for(auto& v: {&offsets,&words})
        if(fwrite(v->data(),4,v->size(),stdout)!=v->size())return 2;
}
"""
    with TemporaryDirectory(dir="build/capture") as tmp:
        binary=Path(tmp)/"rounding"
        subprocess.run(["xcrun","clang++","-std=c++20","-O3","-ffp-contract=off","-x","c++","-","-o",binary],
                       input=code.encode(),check=True,timeout=60)
        raw=subprocess.check_output([binary],timeout=90)
    check((4<<20)<len(raw)<=(36<<20)+32,"GELU table size")
    print("shared GELU correction bytes",len(raw))
    return g.constant(np.frombuffer(raw,dtype="<i4"))


def gelu_metal(polynomial):
    block="""
float e=1.0f;
if(fabs(z)>=8.0f)e=0.0f;
else if(fabs(z)>=0x1p-13f){
    float x=z*z;
    """+polynomial+"""
    float approx=ldexp(1.0f+fma(r*r,p,r),int(k));
    uint key=as_type<uint>(fabs(z))-(114u<<23);
    uint index=(1u<<20)+uint(b[key>>7])+((key>>4)&7u);
    uint code=(uint(b[index])>>(2u*(key&15u)))&3u;
    e=as_type<float>(as_type<uint>(approx)+(code&1u)-(code>>1));
}
float h=fma(-t*e,p,1.0f);"""
    return GELU.replace("float h=fma(-t*exp(-z*z),p,1.0f);",block)


def layer_norm(n,epsilon):
    # Four Welford streams, 16 observations per chunk. Merge adjacent
    # equal-size chunks, then fold the four lanes with unequal counts.
    # The installed ATen CPU moments utility uses this reduction structure.
    blocks=n//64
    constants=",".join(f"{1/j:.10e}f" for j in range(1,17))
    return f"""{{
#pragma clang fp contract(off)
    float recip[16]={{{constants}}};
    float mean=0,ss=0;
    for(uint lane=0;lane<4;lane++){{
        float means[{blocks}],sums[{blocks}];
        for(uint block=0;block<{blocks};block++){{
            float u=0,v=0;
            for(uint j=0;j<16;j++){{
                float x=a[i/{n}*{n}+64*block+4*j+lane];
                float delta=x-u;
                u+=delta*recip[j];
                v+=delta*(x-u);
            }}
            means[block]=u;sums[block]=v;
        }}
        for(uint stride=1;stride<{blocks};stride*=2){{
            for(uint j=0;j<{blocks};j+=stride*2){{
                float d=means[j+stride]-means[j];
                means[j]+=0.5f*d;
                sums[j]+=sums[j+stride]+(d*d)*float(8*stride);
            }}
        }}
        float delta=means[0]-mean;
        mean=fma(delta,recip[lane],mean);
        ss+=fma((delta*delta)*recip[lane],float(lane*{n//4}),sums[0]);
    }}
    float variance=ss/{n}.0f+{epsilon:.10e}f;
    float root=sqrt(variance);
    if(variance>=1e-20f && variance<=1e20f)
        root=fma(fma(-root,root,variance),0.5f/root,root);
    float inv=1.0f/root;
    inv=fma(fma(-root,inv,1.0f),inv,inv);
    o[i]=((a[i]-mean)*inv)*b[i%{n}]+c[i%{n}];}}"""


# Evaluate the same erf approximation as the existing gauss helper, with
# explicit fused polynomial evaluation and a corrected FP32 reciprocal.
GELU="""{
#pragma clang fp contract(off)
float x=a[i],z=x*0.7071067811865475f;
float d=fma(0.3275911f,fabs(z),1.0f);
float t=1.0f/d;
t=fma(fma(-d,t,1.0f),t,t);
float p=fma(1.061405429f,t,-1.453152027f);
p=fma(p,t,1.421413741f);
p=fma(p,t,-0.284496736f);
p=fma(p,t,0.254829592f);
float h=fma(-t*exp(-z*z),p,1.0f);
o[i]=(0.5f*x)*(1.0f+(z<0?-h:h));}"""
