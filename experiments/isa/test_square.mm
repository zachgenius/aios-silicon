// E155. Test the actual packed projection in a fresh process for each archive.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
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

static void test(id<MTLDevice> device,id<MTLCommandQueue> queue,Pipe stageA,Pipe stageB,Pipe product,
                 unsigned rows,unsigned cols,unsigned inner,unsigned flip){
    unsigned params[]={0,0,0,0,0,rows,0,0,cols,inner};
    auto alloc=[&](size_t n){
        auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
        check(b,"allocation");
        return b;
    };
    auto a=alloc(rows*inner*4),b=alloc(cols*inner*2),x=alloc(a.length),w=alloc(b.length);
    auto y=alloc(rows*cols*4+512);
    memset(y.contents,0xa5,y.length);
    auto data=(float*)a.contents;
    auto weight=(uint16_t*)b.contents;
    uint32_t seed=inner+rows;
    auto sample=[&](){
        seed=1664525u*seed+1013904223u;
        return (int(seed>>27)-16)*0.03125f;
    };
    for(unsigned i=0;i<rows*inner;i++)data[i]=sample();
    for(unsigned i=0;i<cols*inner;i++)weight[i]=bit_cast<uint32_t>(sample())>>16;
    auto cb=[queue commandBuffer];
    auto e=[cb computeCommandEncoder];
    auto launch=[&](Pipe p,Buffer src,Buffer rhs,Buffer dst,unsigned offset,unsigned n){
        [e setComputePipelineState:p];
        [e setBytes:params length:sizeof(params) atIndex:3];
        [e setBuffer:src offset:0 atIndex:0];
        [e setBuffer:rhs offset:0 atIndex:1];
        [e setBuffer:dst offset:offset atIndex:4];
        [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    };
    launch(stageA,a,nil,x,0,rows*inner/4);
    launch(stageB,b,nil,w,0,cols*inner/4);
    launch(product,x,w,y,256,(rows/32)*(cols/32)*32);
    [e endEncoding];[cb commit];[cb waitUntilCompleted];
    check(cb.status==MTLCommandBufferStatusCompleted,"command");
    auto raw=(unsigned char*)y.contents;
    for(unsigned i=0;i<256;i++)check(raw[i]==0xa5 && raw[y.length-256+i]==0xa5,"guard");
    auto out=(float*)(raw+256);
    unsigned changed=0;
    for(unsigned r=0;r<rows;r++)for(unsigned c=0;c<cols;c++){
        // Both operands are dyadic. Even the longest scalar sum is exact.
        float sum=0;
        for(unsigned j=0;j<inner;j++)
            sum+=data[(r^flip)*inner+j]*bit_cast<float>(uint32_t(weight[(c^flip)*inner+j])<<16);
        check(out[r*cols+c]==sum,"scalar mismatch");
        changed+=out[r*cols+c]!=out[(r^8)*cols+(c^8)];
    }
    check(changed>rows*cols/2,"weak diagnostic");
    printf("PASS %ux%ux%u exact=%u distinct=%u guards=512\n",rows,cols,inner,rows*cols,changed);
}

int main(int argc,char** argv){
    @autoreleasepool {try{
        check(argc==4,"image, product directory, control");
        string mode=argv[3];
        check(mode=="flip" || mode=="normal","mode");
        auto d=MTLCreateSystemDefaultDevice();
        check([d.name isEqualToString:@"Apple M3 Max"],"device");
        auto q=[d newCommandQueue];
        auto a=strictPipe(d,argv[1],"activationFragments",128);
        auto b=strictPipe(d,argv[1],"weightFragments",128);
        auto p=strictPipe(d,argv[2],"squareFragments",128);
        for(unsigned k:{8,16,32,128,1024,3072})
            test(d,q,a,b,p,k==8?32:64,k==16?96:64,k,mode=="flip"?8:0);
        return 0;
    }catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}}
}
