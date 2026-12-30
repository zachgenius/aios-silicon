// Generic fixed-state runner. The ordinary program remains the CPU/GPU control.
#define AIOS_WINDOW
#include "run.mm"
#include "resident.inc"

int main(int argc,char** argv){
    @autoreleasepool { try {
        check(argc==2 && (string(argv[1])=="run" || string(argv[1])=="observe"),"run or observe");
        bool observe=string(argv[1])=="observe";
        auto root=filesystem::canonical(argv[0]).parent_path();
        auto device=MTLCreateSystemDefaultDevice();
        check(device && [device.name isEqualToString:@"Apple M3 Max"],"M3 Max required");
        auto queue=[device newCommandQueue];
        // One old and one new bank in production. Observation retains each
        // step separately until the optional blit after the complete command.
        const unsigned banks=observe?steps+1:2;
        const size_t perStream=banks*stride;
        check(arena+2*perStream+(observe?steps*stride:0)+4<=device.recommendedMaxWorkingSetSize,
              "working set");
        auto shared=[&](size_t n){
            auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
            check(b,"shared buffer");
            return b;
        };
        auto data=shared(arena);
        auto err=shared(4);
        id<MTLBuffer> snapshot=observe?shared(steps*stride):nil;
        auto state=[device newBufferWithLength:2*perStream options:MTLResourceStorageModePrivate];
        check(queue && state && state.storageMode==MTLStorageModePrivate,"private state");
        auto mem=static_cast<unsigned char*>(data.contents);
        load(root/"data.bin",mem);
#ifdef AIOS_RESIDENT_REPLAY
        constexpr bool indirect=true;
#else
        constexpr bool indirect=false;
#endif
        vector<Pipe> pipes;
        for(unsigned j=0;j<pipelines;j++)pipes.push_back(strictPipe(device,root,"op"+to_string(j),128,indirect));
        fprintf(stderr,"GPU %s steps=%u banks=%u private_bytes=%zu observe=%d\n",
                device.name.UTF8String,steps,banks,state.length,int(observe));
        unsigned length[2]={},jobs=0;
        size_t copied=0;
        while(true)@autoreleasepool{
            unsigned record[2];
            size_t got=fread(record,1,sizeof(record),stdin);
            if(!got && feof(stdin))break;
            check(got==sizeof(record) && jobs<64,"record or command limit");
            auto [stream,reset]=record;
            check(stream<2 && reset<=1 && (reset || length[stream]),"stream or reset");
            unsigned start=reset?0:length[stream];
            check(start+steps<=64,"position limit");
            for(unsigned j=0;j<size(inputs);j++){
                auto x=inputs[j];
                if(!privateInput[j])check(fread(mem+x.off,1,x.n,stdin)==x.n,"truncated input");
            }
            auto offset=[&](size_t id){
                return stream*perStream+((start+id/stride)%banks)*stride+id%stride;
            };
            *static_cast<unsigned*>(err.contents)=0;
            auto cmd=[queue commandBuffer];
            if(reset){
                auto blit=[cmd blitCommandEncoder];
                check(blit,"reset encoder");
                [blit fillBuffer:state range:NSMakeRange(stream*perStream,perStream) value:0];
                [blit endEncoding];
            }
            auto e=[cmd computeCommandEncoder];
            check(e,"encoder");
            [e setBuffer:err offset:0 atIndex:5];
            for(unsigned j=0;j<size(calls);j++){
                auto& h=calls[j];
                auto p=pipes.at(h.kernel);
                [e setComputePipelineState:p];
                for(unsigned k=0;k<5;k++){
                    if(k>=h.count && k!=4)continue;
                    auto id=locations[j][k];
                    if(id<0)[e setBuffer:data offset:h.off[k] atIndex:k];
                    else [e setBuffer:state offset:offset(id) atIndex:k];
                }
                [e dispatchThreads:MTLSizeMake(h.threads,1,1)
                     threadsPerThreadgroup:MTLSizeMake(min<NSUInteger>(128,p.maxTotalThreadsPerThreadgroup),1,1)];
            }
            [e endEncoding];
            if(observe){
                auto blit=[cmd blitCommandEncoder];
                check(blit,"observation encoder");
                for(unsigned j=0;j<size(outputs);j++)if(saved[j]>=0){
                    [blit copyFromBuffer:state sourceOffset:offset(saved[j]) toBuffer:snapshot
                       destinationOffset:saved[j]-stride size:outputs[j].n];
                    copied+=outputs[j].n;
                }
                [blit endEncoding];
            }
            [cmd commit];[cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(err.contents),"dispatch");
            length[stream]=start+steps;
            for(unsigned j=0;j<size(outputs);j++){
                auto x=outputs[j];
                if(saved[j]>=0 && !observe)continue;
                auto ptr=saved[j]<0?mem+x.off:static_cast<unsigned char*>(snapshot.contents)+saved[j]-stride;
                check(fwrite(ptr,1,x.n,stdout)==x.n,"output");
            }
            check(!fflush(stdout),"flush");
            jobs++;
        }
        check(jobs && !ferror(stdin),"empty input");
        fprintf(stderr,"commands=%u waits=%u state_readback=%zu\n",jobs,jobs,copied);
    } catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;} }
}
