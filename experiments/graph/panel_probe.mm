// E408 diagnostic. Same BF16 bits, one dispatch per internal matrix.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
using namespace std;
using Pipe=id<MTLComputePipelineState>;
static void check(bool ok,const char* message){
    if(!ok){fprintf(stderr,"%s\n",message);exit(1);}
}
#include "../isa/strict_pipe.hpp"
struct Op { unsigned rows,k,off,unit; };
#include "panel_ops.inc"

int main(int argc,char** argv){@autoreleasepool{
#ifdef AIOS_BLOCK_PROBE
    check(argc==3 || (argc==4 && !strcmp(argv[3],"verify")),"root and width");
#else
    check(argc==3,"root order");
#endif
    const filesystem::path root(argv[1]);
#ifdef AIOS_BLOCK_PROBE
    const unsigned width=stoul(argv[2]);
    check(width==4 || width==8,"width");
    constexpr int count=4,rev=0;
#else
    constexpr unsigned width=8;
    constexpr int count=3;
    int rev=stoi(argv[2]);
    check(rev==0 || rev==1,"order");
#endif
    auto d=MTLCreateSystemDefaultDevice();
    auto q=[d newCommandQueue];
    check(q,"queue");
    size_t bytes=0,outputs=0;
    for(auto h:ops){
        check(h.k%128==0 && h.k<=pitch/4 && h.rows%16==0 && h.unit<3,"extent");
        bytes+=2ull*h.rows*h.k;
        outputs+=4ull*h.rows;
    }
    check(outputs<=pitch && (count+1)*bytes+32*pitch<d.recommendedMaxWorkingSetSize,"working set");
    auto make=[&](size_t n){
        auto b=[d newBufferWithLength:n options:MTLResourceStorageModeShared];
        check(b,"buffer");
        return b;
    };
    auto raw=make(bytes),panel=make(bytes),input=make(8*pitch);
    auto gold=make(8*pitch),result=make(8*pitch),done=make(32),err=make(4);
    memset(done.contents,0,32);
    memset(err.contents,0,4);
    for(unsigned r=0;r<8;r++){
        auto x=(float*)input.contents+r*pitch/4;
        for(unsigned j=0;j<3584;j++)x[j]=(int((j*113+93*r)%257)-128)/128.f;
    }
    id<MTLBuffer> weights[count];
#ifdef AIOS_BLOCK_PROBE
    const unsigned blocks[]={8,32,128};
    weights[0]=width==4?raw:panel;
    for(unsigned i=1;i<count;i++)weights[i]=make(bytes);
#else
    weights[0]=raw;
    weights[1]=weights[2]=panel;
#endif
    ifstream src(root/"data.bin",ios::binary);
    size_t cursor=0;
    for(auto h:ops){
        auto a=(uint16_t*)raw.contents+cursor;
        auto w=(uint16_t*)panel.contents+cursor;
        src.seekg(h.off);
        check(bool(src.read((char*)a,2ull*h.k*h.rows)),"weight read");
        for(unsigned c=0;c<h.rows;c+=8)for(unsigned j=0;j<h.k;j++)
            for(unsigned i=0;i<8;i++)w[c*h.k+j*8+i]=a[(c+i)*h.k+j];
#ifdef AIOS_BLOCK_PROBE
        for(int m=1;m<count;m++){
            auto out=(uint16_t*)weights[m].contents+cursor;
            auto b=blocks[m-1];
            for(unsigned c=0;c<h.rows;c+=8)for(unsigned j=0;j<h.k;j+=b)
                for(unsigned i=0;i<8;i++)
                    memcpy(out+c*h.k+j*8+i*b,a+(c+i)*h.k+j,b*2);
        }
#endif
        cursor+=h.rows*h.k;
    }
    Pipe pipes[count][3];
#ifdef AIOS_BLOCK_PROBE
    for(int m=0;m<count;m++)for(int j=0;j<3;j++){
        auto name=m ? "run"+to_string(width)+"_"+to_string(blocks[m-1])+"_"+to_string(j)
                    : width==4?"branch_reg"+to_string(2*j):"panel"+to_string(j);
        pipes[m][j]=strictPipe(d,root,name,128,true);
    }
    const unsigned lanes[]={width==4?32u:16u,width==4?32u:16u,width==4?32u:16u,width==4?32u:16u};
    printf("width %u\n",width);
#else
    const unsigned lanes[]={16,16,8};
    const string modes[]={"branch_mm","panel","duo"};
    for(int m=0;m<3;m++)for(int j=0;j<3;j++)
        pipes[m][j]=strictPipe(d,root,modes[m]+to_string(j),128,true);
#endif
    auto run=[&](int m){
        @autoreleasepool{
            auto cmd=[q commandBuffer];
            auto e=[cmd computeCommandEncoder];
            size_t off=0,out=0;
            for(auto h:ops){
                [e setComputePipelineState:pipes[m][h.unit]];
                [e setBuffer:input offset:0 atIndex:0];
                [e setBuffer:weights[m] offset:off atIndex:1];
                [e setBuffer:(m?result:gold) offset:out atIndex:4];
                [e setBuffer:err offset:0 atIndex:5];
                [e setBuffer:done offset:0 atIndex:9];
                [e dispatchThreads:MTLSizeMake(h.rows*lanes[m],1,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                off+=2ull*h.rows*h.k;
                out+=4ull*h.rows;
            }
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted && !*(unsigned*)err.contents,"execution");
            return (cmd.GPUEndTime-cmd.GPUStartTime)*1000.;
        }
    };
    printf("GPU %s matrices=%zu bytes=%zu reverse=%d\n",d.name.UTF8String,size(ops),bytes,rev);
    // Poison all writable values before each independent correctness check.
    for(int m=0;m<count;m++){
        for(unsigned r=0;r<width;r++)
            memset((char*)(m?result:gold).contents+r*pitch,255,outputs);
        run(m);
        for(unsigned r=0;r<width;r++){
            auto ref=(float*)((char*)gold.contents+r*pitch);
            for(size_t i=0;i<outputs/4;i++)check(isfinite(ref[i]),"incomplete control");
            if(m)check(!memcmp(ref,(char*)result.contents+r*pitch,outputs),"layout mismatch");
        }
    }
    printf("verified %zu floats per variant\n",width*outputs/4);
#ifdef AIOS_BLOCK_PROBE
    if(argc==4){
        printf("PASS output check only\n");
        return 0;
    }
#endif
    for(int r=0;r<6*count;r++)for(int s=0;s<count;s++){
        int m=(r+((r/count+rev)%2?count-1-s:s))%count;
        double t=run(m);
        printf("sample %d %d %.7f\n",r,m,t);
    }
    printf("PASS matched internal projections\n");
}}
