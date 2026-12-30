// Isolated vocabulary projection, with no token selection by the host.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
using namespace std;
using Pipe=id<MTLComputePipelineState>;
static void check(bool ok,const char* what){if(!ok)throw runtime_error(what);}
#include "../isa/strict_pipe.hpp"
#include "draft.inc"

struct alignas(256) History { unsigned n,ids[64]; };
int main(int argc,char** argv){
    @autoreleasepool { try {
        check(argc==1,"binary requests only");
        const auto root=filesystem::canonical(argv[0]).parent_path();
        auto device=MTLCreateSystemDefaultDevice();
        check(device && [device.name isEqualToString:@"Apple M3 Max"],"M3 Max required");
        auto queue=[device newCommandQueue];
        auto shared=[&](size_t bytes){
            auto b=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            check(b,"allocation");
            return b;
        };
        constexpr unsigned modes=size(rows);
        constexpr size_t bytes=size_t(width)*vocab*2;
        check(queue && bytes+(1<<24)<=device.recommendedMaxWorkingSetSize,"working set");
        auto w=shared(bytes),x=shared(32*width*4),history=shared(32*sizeof(History));
        auto scores=shared((vocab+64)*4),out=shared(32*modes*4),error=shared(4);
        ifstream f(root/"data.bin",ios::binary);
        f.seekg(weightOffset);
        check(bool(f.read(static_cast<char*>(w.contents),bytes)),"weight read");
        vector<Pipe> project,select;
        for(unsigned m=0;m<modes;m++){
            project.push_back(strictPipe(device,root,"project"+to_string(m),128));
            select.push_back(strictPipe(device,root,"select"+to_string(m),256));
        }
        fprintf(stderr,"GPU %s shape=%ux%u bytes=%zu\n",device.name.UTF8String,vocab,width,bytes);
        unsigned jobs=0;
        while(true)@autoreleasepool{
            unsigned header[2];
            size_t got=fread(header,1,sizeof header,stdin);
            if(!got && feof(stdin))break;
            check(got==sizeof header && ++jobs<=64,"request count or header");
            auto [n,mode]=header;
            check(n && n<=32 && mode<=modes,"request bounds");
            auto hist=static_cast<History*>(history.contents);
            for(unsigned j=0;j<n;j++){
                auto& h=hist[j];
                check(fread(&h.n,4,1,stdin)==1 && h.n && h.n<=64,"history length");
                check(fread(h.ids,4,h.n,stdin)==h.n,"history");
                for(unsigned k=0;k<h.n;k++)check(h.ids[k]<vocab,"token range");
                check(fread(static_cast<float*>(x.contents)+width*j,4,width,stdin)==width,"draft vector");
            }
            *static_cast<unsigned*>(error.contents)=0;
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            unsigned count=0;
            for(unsigned m=0;m<modes;m++){
                if(mode!=modes && m!=mode)continue;
                for(unsigned j=0;j<n;j++){
                    [e setComputePipelineState:project[m]];
                    [e setBuffer:x offset:j*width*4 atIndex:0];
                    [e setBuffer:w offset:0 atIndex:1];
                    [e setBuffer:history offset:j*sizeof(History) atIndex:2];
                    [e setBuffer:scores offset:0 atIndex:3];
                    [e dispatchThreads:MTLSizeMake(rows[m]*32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    [e setComputePipelineState:select[m]];
                    [e setBuffer:scores offset:0 atIndex:0];
                    [e setBuffer:out offset:4*count atIndex:1];
                    [e setBuffer:error offset:0 atIndex:3];
                    [e dispatchThreads:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    count++;
                }
            }
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(error.contents),
                  "dispatch or nonfinite");
            printf("%.8f",1000*(cmd.GPUEndTime-cmd.GPUStartTime));
            for(unsigned j=0;j<count;j++)printf(" %u",static_cast<unsigned*>(out.contents)[j]);
            printf("\n");
        }
        fprintf(stderr,"jobs=%u submissions=%u waits=%u\n",jobs,jobs,jobs);
        return 0;
    }catch(const exception& err){fprintf(stderr,"%s\n",err.what());return 1;} }
}
