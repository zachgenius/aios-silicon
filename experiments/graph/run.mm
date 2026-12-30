#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace std;
struct IO {size_t off,n;};
struct Call {
    unsigned kernel,n,count;
#ifndef AIOS_PROFILE
    unsigned threads;
#endif
    size_t off[5];
};
inline void bad(unsigned* e){*e=1;}
#include "graph.inc"
#ifdef AIOS_GROUP_PROBE
#include "groups.inc"
static_assert(size(groupTag)==size(calls));
#endif
#ifdef AIOS_PROFILE
constexpr bool needsSimd[pipelines]={};
#endif
#ifdef AIOS_STEP_REPLAY
// Prime replay with the first single-token call. No second prompt graph.
#define AIOS_PREFILL 1
namespace pp {
using ::stateBase; using ::stateStride; using ::contextLimit; using ::weights;
using ::inputs; using ::outputs; using ::calls;
}
#elif defined(AIOS_PREFILL)
namespace pp {
#include "prefill.inc"
}
#endif

static void check(bool ok,const char* what) {
    if (!ok) throw runtime_error(what);
}

#ifdef AIOS_STEP
// State lives at the end of the arena. Only persistent addresses are rebased.
#ifdef AIOS_BENCHMARK
using Timer=std::chrono::steady_clock;
#ifdef AIOS_PROFILE
static uint64_t repeatMask;
#endif
static Timer::time_point started;
static double gpuMs=0,encodeMs=0;
static double sinceStart() {
    return std::chrono::duration<double,std::milli>(Timer::now()-started).count();
}
#endif
struct Stream {
    size_t length=0;
    int64_t next=-1;
};

struct Record {
    uint32_t stream,reset;
    int64_t token;
};
static_assert(sizeof(Record)==16 && stateBase+2*stateStride==arena);

static size_t beginStep(unsigned char* m,Stream (&streams)[2]) {
    Record r;
    check(fread(&r,1,sizeof(r),stdin)==sizeof(r),"incomplete step");
#ifdef AIOS_BENCHMARK
#ifdef AIOS_PROFILE
    check(fread(&repeatMask,8,1,stdin)==1,"profile mask");
#endif
    started=Timer::now();
#endif
    check(r.stream<2 && r.reset<=1,"invalid stream or reset flag");
    Stream &s=streams[r.stream];
    size_t shift=r.stream*stateStride;
    if(r.reset) {
        s=Stream{};
        memset(m+stateBase+shift,0,stateStride);
    }
    check(r.reset || s.length,"reset required");
    check(s.length<contextLimit,"context limit");
    int64_t token=r.token==-1?s.next:r.token;
    check(token>=0,"invalid token or feedback");
    int64_t position=s.length;
    memcpy(m+inputs[0].off,&token,sizeof(token));
    memcpy(m+inputs[1].off,&position,sizeof(position));
    float* mask=reinterpret_cast<float*>(m+inputs[2].off);
    for(size_t i=0;i<contextLimit;i++) mask[i]=i<=s.length?0.0f:-FLT_MAX;
    return r.stream;
}

static void finishStep(unsigned char* m,Stream& s) {
    auto scores=reinterpret_cast<const float*>(m+outputs[0].off);
    size_t best=0;
    for(size_t i=0;i<outputs[0].n/sizeof(float);i++) {
        check(isfinite(scores[i]),"non-finite score");
        if(scores[i]>scores[best]) best=i;
    }
    s.next=best;
    s.length++;
#ifdef AIOS_BENCHMARK
    const double total=sinceStart();
    printf("%lld %.9f %.9f %.9f\n",(long long)s.next,total,gpuMs,encodeMs);
#else
    check(fwrite(scores,1,outputs[0].n,stdout)==outputs[0].n,"output");
#endif
}
#endif

static void load(const filesystem::path& file,unsigned char* m,size_t length=weights,const char* expected=digest) {
    ifstream f(file,ios::binary);
    check(bool(f),"missing data.bin");
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    for (size_t i=0;i<length;) {
        auto n=min<size_t>(length-i,1<<20);
        check(bool(f.read(reinterpret_cast<char*>(m+i),n)),"truncated weights");
        CC_SHA256_Update(&hash,m+i,CC_LONG(n));
        i+=n;
    }
    unsigned char bytes[32];
    CC_SHA256_Final(bytes,&hash);
    char hex[65];
    for(unsigned j=0;j<32;j++) snprintf(hex+j*2,3,"%02x",bytes[j]);
    check(f.peek()==EOF && !strcmp(hex,expected),"weight digest mismatch");
}

#ifdef AIOS_GRAPH_ARCHIVE
using Pipe=id<MTLComputePipelineState>;
#include "../isa/strict_pipe.hpp"
#else
static vector<id<MTLComputePipelineState>> library(id<MTLDevice> device,const char* source,
                                                  unsigned count,const bool* simd,bool indirect=false) {
    vector<id<MTLComputePipelineState>> pipes;
    NSError* error=nil;
    auto opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
    auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                  options:opts error:&error];
    if (!lib) NSLog(@"%@",error);
    check(lib!=nil,"shader compile");
    for(unsigned j=0;j<count;++j) {
        auto fn=[lib newFunctionWithName:[NSString stringWithFormat:@"k%u",j]];
        auto desc=[MTLComputePipelineDescriptor new];
        desc.computeFunction=fn;
        desc.supportIndirectCommandBuffers=indirect;
        auto p=[device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                                 reflection:nil error:&error];
        check(p!=nil,"pipeline");
#ifndef AIOS_PROFILE
        check(!simd[j] || (p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128),
              "unsupported SIMD width");
#endif
        pipes.push_back(p);
    }
    return pipes;
}
#endif

#ifdef AIOS_PREFILL
#include "request.hpp"
#endif
#ifndef AIOS_WINDOW
int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            check(argc==2,"expected execution mode");
            string mode=argv[1];
            bool requests=false;
            size_t allocation=arena;
#ifdef AIOS_PREFILL
            requests=mode=="batch" || mode=="scores" || mode=="replay";
#ifdef AIOS_STEP_REPLAY
            requests=requests || mode=="paired";
#ifdef AIOS_PROMPT_CALLS
            requests=requests || mode=="pruned" || mode=="pruned_pair";
#endif
#endif
            if(requests) allocation=batch::bytes;
#endif
            check(requests || mode=="cpu" || mode=="gpu","unsupported execution mode");
            const bool gpu=mode!="cpu";
            id<MTLDevice> device=nil;
            id<MTLBuffer> data=nil,status=nil;
            id<MTLCommandQueue> queue=nil;
            vector<id<MTLComputePipelineState>> pipes;
            unique_ptr<unsigned char[]> local;
            if (gpu) {
                device=MTLCreateSystemDefaultDevice();
                check(device && allocation<=device.maxBufferLength,"device or arena limit");
                data=[device newBufferWithLength:allocation options:MTLResourceStorageModeShared];
                status=[device newBufferWithLength:4 options:MTLResourceStorageModeShared];
                queue=[device newCommandQueue];
                check(data && status && queue,"Metal allocation");
#ifdef AIOS_GRAPH_ARCHIVE
                auto root=filesystem::canonical(argv[0]).parent_path();
#if defined(AIOS_PREFILL) || defined(AIOS_RESIDENT_REPLAY)
                constexpr bool indirect=true;
#else
                constexpr bool indirect=false;
#endif
                for(unsigned j=0;j<pipelines;j++)
                    pipes.push_back(strictPipe(device,root,"op"+to_string(j),128,indirect));
#else
                pipes=library(device,metalSource,pipelines,needsSimd,mode=="replay");
#endif
                fprintf(stderr,"GPU %s\n",device.name.UTF8String);
            } else local.reset(new unsigned char[arena]);
            auto m=gpu?static_cast<unsigned char*>(data.contents):local.get();
            load(filesystem::canonical(argv[0]).parent_path()/"data.bin",m);
#ifdef AIOS_PREFILL
            if(requests) return batch::serve(mode,device,queue,data,status,pipes,filesystem::canonical(argv[0]).parent_path());
#endif
            unsigned jobs=0;
#ifdef AIOS_STEP
            Stream streams[2];
#endif
            while (true) @autoreleasepool {
                int c=getchar();
                if (c==EOF) break;
                check(jobs<64 && ungetc(c,stdin)!=EOF,"request limit");
#ifdef AIOS_STEP
                const size_t stream=beginStep(m,streams);
#ifdef AIOS_GROUP_PROBE
                int group=getchar();
                check(group>=0 && group<=6,"invalid probe group");
#endif
                auto bind=[stream](Call h) {
                    for(auto& off:h.off) if(off>=stateBase) off+=stream*stateStride;
                    return h;
                };
#else
                for(auto x:inputs) check(fread(m+x.off,1,x.n,stdin)==x.n,"incomplete request");
                auto bind=[](Call h) {return h;};
#endif
                unsigned err=0;
                if (gpu) {
#ifdef AIOS_FORWARD_METER
                    auto meterStart=chrono::steady_clock::now();
#endif
                    *static_cast<unsigned*>(status.contents)=0;
                    auto cmd=[queue commandBuffer];
                    auto e=[cmd computeCommandEncoder];
                    check(e!=nil,"encoder");
                    [e setBuffer:status offset:0 atIndex:5];
                    for(auto& spec:calls) {
                        auto h=bind(spec);
                        auto p=pipes[h.kernel];
                        [e setComputePipelineState:p];
                        for(unsigned j=0;j<h.count;++j) [e setBuffer:data offset:h.off[j] atIndex:j];
                        [e setBuffer:data offset:h.off[4] atIndex:4];
#ifdef AIOS_PROFILE
                        unsigned threads=h.n;
                        unsigned copies=h.kernel<64 && (repeatMask>>h.kernel&1)?4:1;
                        for(unsigned rep=0;rep<copies;++rep)
#elif defined(AIOS_GROUP_PROBE)
                        unsigned threads=h.threads;
                        unsigned copies=groupTag[&spec-calls]==group?4:1;
                        for(unsigned rep=0;rep<copies;++rep)
#else
                        unsigned threads=h.threads;
#endif
                        [e dispatchThreads:MTLSizeMake(threads,1,1)
                           threadsPerThreadgroup:MTLSizeMake(min<NSUInteger>(128,p.maxTotalThreadsPerThreadgroup),1,1)];
                    }
                    [e endEncoding];
#ifdef AIOS_BENCHMARK
                    encodeMs=sinceStart();
#endif
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    check(cmd.status==MTLCommandBufferStatusCompleted,"GPU dispatch");
#ifdef AIOS_BENCHMARK
                    gpuMs=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
#endif
                    err=*static_cast<unsigned*>(status.contents);
#ifdef AIOS_FORWARD_METER
                    double intervals[]={
                        chrono::duration<double,milli>(chrono::steady_clock::now()-meterStart).count(),
                        1000*(cmd.GPUEndTime-cmd.GPUStartTime)
                    };
                    check(!err && fwrite(intervals,sizeof(double),2,stdout)==2,"forward meter");
#endif
                } else {
                    for(auto& spec:calls) {
                        auto h=bind(spec);
                        for(unsigned i=0;i<h.n;++i) ::apply(h,m,i,&err);
                    }
                }
                check(!err,"index outside tensor");
#ifdef AIOS_STEP
                finishStep(m,streams[stream]);
#ifdef AIOS_AUDIT_CACHE
                check(fwrite(m+stateBase+stream*stateStride,1,stateStride,stdout)==stateStride,"audit cache");
#endif
#else
                for(auto x:outputs) check(fwrite(m+x.off,1,x.n,stdout)==x.n,"output");
#endif
                fflush(stdout);
                ++jobs;
            }
            check(jobs && !ferror(stdin),"missing input");
            fprintf(stderr,"jobs=%u submissions=%u waits=%u\n",jobs,gpu?jobs:0,gpu?jobs:0);
            return 0;
        } catch(const exception& e) {
            fprintf(stderr,"%s\n",e.what());
            return 1;
        }
    }
}
#endif
