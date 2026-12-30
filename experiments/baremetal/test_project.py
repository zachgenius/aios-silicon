"""Exercise AVX2 and optional AVX-512F matrix groups without model downloads."""
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest


SOURCE=r"""
#include <cstdlib>
#include <initializer_list>
#include <cstring>
#include <cstdint>
using uint=unsigned;
constexpr size_t promptStride=768;
#include "x86.hpp"
template<uint K,bool half>
float dot(const float* x,const unsigned short* w){return dot_body<K,half>(x,w);}
template<uint N,class F> void parallel_rows(F f){for(uint i=0;i<N;i++)f(i);}
#include "tile.hpp"
// GUEST_EXP
#include "attention.hpp"

template<uint depth,bool liveOnly> void check_keys(){
    constexpr uint capacity=144;
    float q[depth],keys[depth*capacity],scores[capacity+1];
    for(uint d=0;d<depth;d++)q[d]=float(int(d*13%31)-15)/19;
    for(uint live=1;live<=capacity;live++){
        for(uint t=0;t<capacity;t++)for(uint d=0;d<depth;d++){
            auto ix=(t/16*depth+d)*16+t%16;
            keys[ix]=t<live?float(int((t*103+d*17)%97)-48)/37:__builtin_nanf("");
        }
        for(auto& s:scores)s=-123456.f;
        key_scores<depth,capacity,liveOnly>(q,keys,scores,live);
        for(uint t=0;t<=capacity;t++){
            float ref=t==capacity || (liveOnly && t>=live)?-123456.f:0;
            if(t<live)for(uint d=0;d<depth;d++)
                ref+=q[d]*(float(int((t*103+d*17)%97)-48)/37);
            if(std::memcmp(&ref,scores+t,4))std::abort();
        }
    }
}

template<uint depth> void check_values(){
    constexpr uint capacity=144;
    float v[capacity*depth],x[capacity],s[capacity],dst[depth+1],gold[depth];
    for(uint live=1;live<=capacity;live++)for(uint mode=0;mode<4;mode++){
        float peak=-__builtin_inff(),sum=0,scale=mode==0?.125f:1.f;
        for(uint t=0;t<capacity;t++){
            float a=float(int((t*79+live*29)%503)-251)/7.f;
            if(mode==1)a=-__FLT_MAX__;
            if(mode==2)a=t==0?0.f:-87.f+(int(t%5)-2)*.00001f;
            if(mode==3)a=t==0?0.f:-float(t)*.34657359f;
            x[t]=t<live?a:__builtin_nanf("");
            s[t]=t<live?a*scale+0.f:-__FLT_MAX__;
            peak=peak>s[t]?peak:s[t];
            for(uint d=0;d<depth;d++)
                v[t*depth+d]=t<live?float(int((t*11+d*131)%43)-21)/13:__builtin_nanf("");
        }
        for(float& a:s){a=exp(a-peak);sum+=a;}
        for(float& a:s)a/=sum;
        for(auto& a:gold)a=0;
        for(uint t=0;t<live;t++)for(uint d=0;d<depth;d++)gold[d]+=s[t]*v[t*depth+d];
        dst[depth]=42;
        normalized_values<depth,capacity>(x,v,dst,live,scale);
        if(std::memcmp(dst,gold,sizeof gold) || dst[depth]!=42)std::abort();
        for(uint t=live;t<capacity;t++)if(!__builtin_isnan(x[t]))std::abort();
    }
}

template<bool half,uint rows,uint panel=4,uint n=29> void check(){
    constexpr uint k=48,stride=promptStride/4;
    float x[32*stride],y[32*stride],bias[n];
    unsigned short w[n*k];
    for(uint i=0;i<32*stride;i++)x[i]=float(int(i*11%51)-25)/17;
    for(uint i=0;i<n;i++)bias[i]=float(i)/19;
    for(uint i=0;i<n*k;i++)
        w[i]=((i%7<3)?0x8000:0) | ((half?0x3400:0x3d00)+(i*13%768));
    for(uint active=1;active<=32;active++){
        for(auto& v:y)v=-123456.f;
        project<n,k,half,rows,panel>(active,(unsigned char*)x,(unsigned char*)w,(unsigned char*)y,bias);
        for(uint i=0;i<32*stride;i++){
            uint r=i%stride,l=i/stride;
            float ref=(l<active && r<n)?dot<k,half>(x+l*stride,w+r*k)+bias[r]:-123456.f;
            if(std::memcmp(&ref,&y[i],4))std::abort();
        }
    }
}
#ifdef AIOS_ZMM
#include "shared_attention.hpp"
#include "prefill.hpp"
template<bool Striped,uint Distance> void check_panels(){
    constexpr uint N=132,K=64,S=promptStride/4;
    unsigned short w[N*K],layout[N*K];
    float x[32*S],y[32*S];
    for(uint i=0;i<32*S;i++)x[i]=float(int(i*131%173)-86)/19;
    for(uint row=0;row<N;row++)for(uint j=0;j<K;j++){
        uint i=row*K+j;
        w[i]=(i%7<3?0x8000:0) | (0x3d00+i*13%768);
        uint packed=row/4*4*K+j/16*64+row%4*16+j%16;
        layout[Striped?packed:i]=w[i];
    }
    for(uint active=1;active<=32;active++){
        for(auto& v:y)v=-123456.f;
        panel_project<N,K,Striped,Distance>(active,(unsigned char*)x,(unsigned char*)layout,(unsigned char*)y);
        for(uint i=0;i<32*S;i++){
            uint row=i%S,t=i/S;
            float ref=t<active && row<N?dot<K,false>(x+t*S,w+row*K):-123456.f;
            if(std::memcmp(&ref,y+i,4))std::abort();
        }
    }
}
void check_gate(){
    constexpr uint N=1031;
    float x[N],y[N],dst[N+1];
    const float edge[]={0.f,-0.f,87.f,87.00001f,-88.72f,-88.7201f,__builtin_inff(),-__builtin_inff(),__builtin_nanf("")};
    for(uint r=0;r<1024;r++){
        for(uint i=0;i<N;i++){
            x[i]=r==0?edge[i%9]:float(int((r*N+i)%1048576)-524288)/5900.f;
            y[i]=float(int(i%37)-18)/11.f;
        }
        uint n=r%2?N:r%(N+1);
        dst[n]=42;
        gate_product((unsigned char*)x,(unsigned char*)y,(unsigned char*)dst,n);
        for(uint i=0;i<n;i++){
            float v=(x[i]/(1.f+exp(-x[i])))*y[i];
            if(std::memcmp(&v,dst+i,4) && !(__builtin_isnan(v)&&__builtin_isnan(dst[i])))std::abort();
        }
        if(dst[n]!=42)std::abort();
    }
}
template<uint D> void check_rotate(){
    constexpr uint H=3,C=48;
    float x[H*D],c[D],s[D],q[H*D],k[H*C*D];
    for(uint i=0;i<H*D;i++)x[i]=float(int(i%37)-18)/9.f;
    for(uint i=0;i<D;i++){c[i]=float(i+3)/7.f;s[i]=float(i+1)/11.f;}
    auto a=(unsigned char*)x,b=(unsigned char*)c,e=(unsigned char*)s;
    rotate_heads<H,D>(a,b,e,(unsigned char*)q);
    for(long j=-1;j<=C;j++){
        for(auto& v:k)v=42.f;
        uint error=0;
        rotate_heads<H,D,C>(a,b,e,(unsigned char*)k,(unsigned char*)&j,&error);
        if(error!=(j<0||j>=C))std::abort();
        for(uint h=0;h<H;h++)for(uint i=0;i<D;i++){
            uint p=h*D+i;
            float v=x[p]*c[i]+(i<D/2?-x[p+D/2]:x[p-D/2])*s[i];
            if(std::memcmp(&v,q+p,4))std::abort();
            for(uint t=0;t<C;t++){
                auto want=t==j?v:42.f;
                if(std::memcmp(&want,k+h*C*D+(t/16*D+i)*16+t%16,4))std::abort();
            }
        }
    }
}
#ifdef AIOS_PEAK
static void check_peak(){
    constexpr uint C=2048;
    float x[C+1],ref[C+1];
    for(uint live=1;live<=C;live++)for(uint mode=0;mode<8;mode++){
        float peak=-__builtin_inff(),scale=mode==1?-.125f:.08838835f;
        for(uint t=0;t<=C;t++){
            float v=float(int((t*17+live*79)%251)-125);
            if(mode==2)v=-__FLT_MAX__;
            if(mode==3)v=t%2?0.f:-0.f;
            if(mode==4 && t==live/2)v=__builtin_nanf("");
            if(mode==5 && t==live-1)v=__builtin_nanf("");
            if(mode==6 && t==0)v=__builtin_inff();
            if(mode==7)v=-__builtin_inff();
            x[t]=ref[t]=t<live?v:123456.f;
            if(t<live){
                ref[t]=v*scale+0.f;
                peak=peak>ref[t]?peak:ref[t];
            }
        }
        float got=scale_peak(x,live,scale);
        if(std::memcmp(&peak,&got,4)||std::memcmp(x,ref,sizeof x))std::abort();
    }
}
#endif
#ifdef AIOS_ROW_NORM
template<uint Span,uint D=128> void check_long_tile(){
    constexpr uint C=8192,S=C+64,V=256/D;
    // Avoid consuming the main thread stack. Sentinel rows include masked
    // future tokens and the padding between adjacent queries.
    static float q[S*32],keys[D*C],values[D*C],s[S*32],ref[S*32],out[S*32],gold[S*32];
    static long pos[32*S/2];
    for(uint i=0;i<S*32;i++)q[i]=float(int(i*11%157)-78)/97;
    for(uint end:{1055u,1056u,1057u,1087u,1088u,1089u,2049u,8192u}){
        for(uint t=0;t<C;t++)for(uint d=0;d<D;d++){
            float x=t<end?float(int((t*311+d*71)%303)-151)/79:__builtin_nanf("");
            keys[t/16*D*16+d*16+t%16]=x;
            values[t*D+d]=x;
        }
        for(uint active:{31u,32u}){
            for(uint j=0;j<S*32;j++)s[j]=ref[j]=out[j]=gold[j]=-123456.f;
            for(uint i=0;i<active;i++)pos[i*S/2]=end-active+i;
            shared_scores<D,C,S,4>(q,keys,ref,pos,active);
            shared_scores<D,C,S,4,64>(q,keys,s,pos,active);
            if(std::memcmp(ref,s,sizeof s))std::abort();
            shared_values<D,C,S,V>(ref,values,gold,pos,active,.08838835f);
            shared_values<D,C,S,V,Span>(s,values,out,pos,active,.08838835f);
            if(std::memcmp(out,gold,sizeof out)||std::memcmp(ref,s,sizeof s))std::abort();
        }
    }
}
#endif
template<uint D,uint K,uint V> void check_shared(){
    constexpr uint C=144,S=192;
    float q[S*32],keys[D*C],values[D*C],s[S*32],ref[S*32],out[S*32],gold[S*32];
    long pos[32*S/2]={};
    for(uint j=0;j<S*32;j++)q[j]=float(int(j*157%167)-80)/19;
    for(uint active=1;active<=32;active++)for(uint end:{active,63u,64u,65u,129u,144u}){
        for(uint t=0;t<C;t++)for(uint d=0;d<D;d++){
            float x=t<end?float(int((t*317+d*123)%313)-156)/47:__builtin_nanf("");
            keys[t/16*D*16+d*16+t%16]=x;
            values[t*D+d]=x;
        }
        for(uint j=0;j<S*32;j++)s[j]=ref[j]=out[j]=gold[j]=-123456.f;
        for(uint a=0;a<active;a++){
            uint live=end-active+a+1;
            pos[a*S/2]=live-1;
            key_scores<D,C,true>(q+a*S,keys,ref+a*S,live);
        }
        shared_scores<D,C,S,K>(q,keys,s,pos,active);
        if(std::memcmp(ref,s,sizeof s))std::abort();
        for(uint a=0;a<active;a++)
            normalized_values<D,C>(ref+a*S,values,gold+a*S,pos[a*S/2]+1,.125f);
        shared_values<D,C,S,V>(s,values,out,pos,active,.125f);
        if(std::memcmp(gold,out,sizeof out)||std::memcmp(ref,s,sizeof s))std::abort();
    }
}
#endif
int main(){
#ifdef AIOS_ZMM
#ifdef AIOS_PEAK
    check_peak();
#endif
    check_panels<false,1>();check_panels<true,1>();check_panels<true,2>();
    check_gate();check_rotate<64>();check_rotate<128>();
#ifdef AIOS_ROW_NORM
    check_long_tile<64>();check_long_tile<256>();check_long_tile<64,64>();
#endif
    check_shared<128,4,2>();check_shared<64,4,4>();
    check_shared<64,8,2>();check_shared<128,2,1>();
#endif
    check<true,3>();check<false,3>();check<true,4>();check<false,4>();
    check<false,4,2,131>();
    check<true,4,2>();check<false,4,2>();
    check_values<19>();check_values<64>();check_values<128>();
    check_keys<64,true>();check_keys<64,false>();
    check_keys<128,true>();check_keys<128,false>();
}
"""


class ProjectTest(unittest.TestCase):
    @unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64","Linux x86")
    def test_partial_groups(self):
        if not {"avx2","fma","f16c"} <= set(Path("/proc/cpuinfo").read_text().split()):
            self.skipTest("requires AVX2, FMA and F16C")
        guest = (Path(__file__).resolve().parents[1]/"freestanding"/"guest.cpp").read_text()
        start = guest.index("inline float exp(float v)")
        definition = guest[start:guest.index("\n}",start)+2].replace("INFINITY","__builtin_inff()")
        source = SOURCE.replace("// GUEST_EXP",definition)
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/"project"
            for zmm,unroll,peak in ((False,False,0),(True,False,0),(True,True,0),
                                    (True,True,1),(True,True,2),(True,True,3)):
                if zmm and "avx512f" not in Path("/proc/cpuinfo").read_text().split():
                    continue
                flags=["-DAIOS_ZMM"] if zmm else []
                if peak:
                    if peak==3:
                        flags.extend(["-DAIOS_PEAK=1","-DAIOS_ROW_NORM"])
                    else:
                        flags.append(f"-DAIOS_PEAK={peak}")
                    flags.append("-DAIOS_PANELS")
                    if peak==2:
                        flags.append("-DAIOS_PROJECT_ASM")
                if unroll:
                    flags.append("-DAIOS_REGISTER_FOLD")
                subprocess.run(["g++","-std=c++20","-O3","-mavx2","-mfma","-mf16c",
                                "-ffp-contract=off","-DAIOS_AVX2",*flags,"-I",Path(__file__).resolve().parent,
                                "-x","c++","-","-o",exe],input=source,text=True,check=True)
                subprocess.run([exe],check=True)


if __name__=="__main__":
    unittest.main()
