// E168. Run the exact deployed archives with generated input, no model runtime.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>
using namespace std;
using Pipe=id<MTLComputePipelineState>;
using Buffer=id<MTLBuffer>;
static void check(bool ok,const char* why){if(!ok)throw runtime_error(why);}
#include "strict_pipe.hpp"

struct Program {string name; unsigned rows; Pipe p; unsigned chunk=0;};
struct Params {unsigned heads,kv,d,cap,start,rows,n,parts,m,k;};

static void run(id<MTLDevice> device,id<MTLCommandQueue> queue,const vector<Program>& programs,
                unsigned heads,unsigned kv,unsigned n,float scale,bool timed){
    constexpr unsigned rows=256,d=128;
    unsigned cap=n+63;
    Params z={heads,kv,d,cap,n-rows,rows,n,(n+511)/512,0,0};
    auto alloc=[&](size_t count){
        auto b=[device newBufferWithLength:4*count options:MTLResourceStorageModeShared];
        check(b,"allocation");
        return b;
    };
    size_t len=heads*rows*d;
    auto q=alloc(len),k=alloc(kv*cap*d),v=alloc(k.length/4),out=alloc(len+128);
    auto score=alloc(heads*rows*n),partial=alloc(size_t(heads)*rows*130*(n/256));
    auto packedK=alloc(kv*n*d),packedV=alloc(kv*n*d);
    auto addr=[](Buffer b){return static_cast<float*>(b.contents);};
    uint32_t seed=98731+n;
    for(Buffer b:{q,k,v})for(unsigned i=0;i<b.length/4;i++){
        seed=1664525u*seed+1013904223u;
        addr(b)[i]=(int(seed>>16)-32768)*(1.f/16384);
    }
    // Guard against attending beyond the current cache extent or using
    // contiguous storage instead of the actual head stride.
    for(unsigned h=0;h<kv;h++)
        for(unsigned i=n*d;i<cap*d;i++)addr(k)[h*cap*d+i]=addr(v)[h*cap*d+i]=NAN;
    vector<unsigned> offsets;
    vector<double> ref;
    for(unsigned h=0;h<heads;h++)for(unsigned r:{0,1,7,8,15,31,32,63,64,127,128,239,255}){
        auto index=(h*rows+r)*d;
        offsets.push_back(index);
        auto x=addr(q)+index;
        unsigned base=h/(heads/kv)*cap*d;
        vector<double> w(z.start+r+1);
        for(unsigned j=0;j<w.size();j++){
            double dot=0;
            for(unsigned i=0;i<d;i++)dot+=double(x[i])*addr(k)[base+j*d+i];
            w[j]=dot*scale;
        }
        double peak=*max_element(w.begin(),w.end()),sum=0;
        for(auto& a:w){a=exp(a-peak);sum+=a;}
        double y[d]={};
        for(unsigned j=0;j<w.size();j++)for(unsigned i=0;i<d;i++)
            y[i]+=w[j]*addr(v)[base+j*d+i];
        for(double a:y)ref.push_back(a/sum);
    }
    vector<float> control(len);
    constexpr unsigned variants=23;
    for(int trial=-1;trial<(timed?3:0);trial++)for(unsigned t=0;t<variants;t++)@autoreleasepool{
        unsigned which=(t+trial+1)%variants;
        auto& p=programs[which];
        z.m=p.chunk;
        z.parts=p.chunk?(n+p.chunk-1)/p.chunk:(n+511)/512;
        int repeats=trial<0?1:3;
        if(trial<0)memset(out.contents,0xa5,out.length);
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        auto bind=[&](unsigned index,Buffer b,unsigned offset=0){
            [enc setBuffer:b offset:offset atIndex:index];
        };
        auto dispatch=[&](Pipe pipe,unsigned grid,unsigned width=128){
            [enc setComputePipelineState:pipe];
            [enc dispatchThreads:MTLSizeMake(grid,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        };
        [enc setBytes:&z length:sizeof(z) atIndex:3];
        for(int repeat=0;repeat<repeats;repeat++){
            bind(0,q);bind(1,k);
            if(!which){
                bind(4,score);
                dispatch(p.p,heads*(rows/16)*(n/16)*32);
                [enc setBytes:&scale length:4 atIndex:1];
                dispatch(programs[n<=4096?variants:variants+1].p,heads*rows*256,256);
                bind(0,score);bind(1,v);bind(4,partial);
                dispatch(programs[variants+2].p,heads*(rows/16)*(d/16)*z.parts*32);
                bind(0,partial);bind(4,out,256);
                dispatch(programs[variants+3].p,len);
            }else{
                if(p.name.starts_with("compact")){
                    bind(0,k);bind(1,v);bind(2,packedV);bind(4,packedK);
                    dispatch(programs[variants+5].p,kv*n*d/2);
                    bind(0,q);bind(1,packedK);bind(2,packedV);
                }else bind(2,v);
                if(p.chunk)bind(4,partial);else bind(4,out,256);
                [enc setBytes:&scale length:4 atIndex:6];
                dispatch(p.p,heads*(rows/p.rows)*32*(p.chunk?z.parts:1),32);
                if(p.chunk){
                    bind(0,partial);bind(4,out,256);
                    dispatch(programs[variants+4].p,len/4);
                }
            }
        }
        [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted,"execution");
        auto got=addr(out)+64;
        auto raw=(unsigned char*)out.contents;
        for(unsigned i=0;i<256;i++)check(raw[i]==0xa5 && raw[out.length-256+i]==0xa5,"guard");
        if(trial>=0){
            printf("micro %u %d %s %.6f\n",n,trial,p.name.c_str(),1000*(cmd.GPUEndTime-cmd.GPUStartTime)/repeats);
            continue;
        }
        double worst=0,maxAbs=0,norm=0,delta=0;
        unsigned j=0;
        for(auto off:offsets){
            double a=0,b=0;
            for(unsigned i=0;i<d;i++){
                double target=ref[j++],err=got[off+i]-target;
                a+=err*err;b+=target*target;maxAbs=max(maxAbs,abs(err));
            }
            worst=max(worst,sqrt(a/b));
        }
        for(unsigned i=0;i<len;i++){
            check(isfinite(got[i]),"nonfinite");
            if(!which)control[i]=got[i];
            double err=double(got[i])-control[i];
            norm+=double(control[i])*control[i];delta+=err*err;
        }
        printf("verify %u %u/%u scale=%.4g %s FP64 rows=%zu worst=%.5g abs=%.5g vs full FP32=%.5g\n",
               n,heads,kv,scale,p.name.c_str(),offsets.size(),worst,maxAbs,sqrt(delta/norm));
        check(worst<1e-4 && sqrt(delta/norm)<1e-4,"attention drift");
    }
}

int main(int argc,char** argv){
    @autoreleasepool{try{
        check(argc==2,"image");
        auto device=MTLCreateSystemDefaultDevice();
        check([device.name isEqualToString:@"Apple M3 Max"],"device");
        auto queue=[device newCommandQueue];
        vector<Program> programs;
        for(string key:{"scores","online8x32","online16x32","online8x64","online16x64",
                        "split8x32","split8x64","compact8x32","compact16x32","compact8x64","compact16x64",
                        "scaled8x16","scaled8x32","scaled8x64","scaled16x32",
                        "compactSplit8x16","compactSplit8x32","compactSplit16x32",
                        "directSplit8x16","directSplit8x32","directSplit16x32",
                        "localNorm","normalizeRow","values","combine","onlineMerge","packKV"}){
            auto p=strictPipe(device,argv[1],key,256);
            if(key.find("Split")!=string::npos){
                programs.push_back({key,key.ends_with("16x32")?16u:8u,p,512});
                continue;
            }
            if(key.starts_with("split")){
                for(unsigned c:{256,512})programs.push_back({key+"_"+to_string(c),8,p,c});
                continue;
            }
            programs.push_back({key,(key.starts_with("online16") || key.starts_with("scaled16") || key.starts_with("compact16"))?16u:8u,p});
        }
        float scale=1.f/sqrtf(128.f);
        run(device,queue,programs,6,2,256,scale,false);
        run(device,queue,programs,4,4,512,1.5f,false);
        run(device,queue,programs,2,1,32768,scale,false);
        run(device,queue,programs,16,8,2048,scale,true);
        run(device,queue,programs,16,8,4096,scale,true);
        puts("PASS scalar rows, full output, cache stride, guards and three rotated orders");
        return 0;
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
}
