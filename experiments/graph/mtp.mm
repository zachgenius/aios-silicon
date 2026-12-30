// E367. A bounded predictor request on pre-recorded target rows. The target
// never shares this predictor's private state or sees unverified future IDs.
#define AIOS_WINDOW
#include "run.mm"
#include "resident.inc"
#include "mtp.inc"
#include "tie.inc"
namespace head {
#include "draft.inc"
}
using Buffer=id<MTLBuffer>;
struct alignas(256) History { unsigned n,ids[64]; };
constexpr size_t rowBytes=head::width*4;
static_assert(steps==1 && size(external)==size(calls) && size(inputs)==size(privateInput));
static_assert(inputs[0].n==rowBytes && inputs[1].n==8 && !privateInput[0] && !privateInput[1]);
static_assert(saved[size(outputs)-1]<0 && outputs[size(outputs)-1].n==rowBytes &&
              calls[size(calls)-1].off[4]==outputs[size(outputs)-1].off);
static_assert(embeddingOffset+2ull*head::width*head::vocab<=weights);

int main(int argc,char** argv){
    @autoreleasepool { try {
        check(argc==2 && (string(argv[1])=="run" || string(argv[1])=="audit"),"mode");
        bool audit=string(argv[1])=="audit";
        auto root=filesystem::canonical(argv[0]).parent_path();
        auto device=MTLCreateSystemDefaultDevice();
        check(device && [device.name isEqualToString:@"Apple M3 Max"],"M3 Max required");
        auto queue=[device newCommandQueue];
        check(queue && arena+2*stride+(1<<24)<=device.recommendedMaxWorkingSetSize,"working set");
        auto shared=[&](size_t bytes){
            auto b=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            check(b,"shared allocation");
            return b;
        };
        auto data=shared(arena),err=shared(4),x=shared(64*rowBytes),y=shared(64*rowBytes);
        auto ids=shared(64*8),hist=shared(64*sizeof(History)),picks=shared(64*4);
        auto scores=shared((head::vocab+64)*4);
        auto state=[device newBufferWithLength:2*stride options:MTLResourceStorageModePrivate];
        check(state && state.storageMode==MTLStorageModePrivate,"private cache");
        load(root/"data.bin",static_cast<unsigned char*>(data.contents));
        vector<Pipe> pipes,project,select;
        for(unsigned j=0;j<pipelines;j++)pipes.push_back(strictPipe(device,root,"op"+to_string(j),128,true));
        for(unsigned j=0;j<size(head::rows);j++){
            project.push_back(strictPipe(device,root,"project"+to_string(j),128));
            select.push_back(strictPipe(device,root,"select"+to_string(j),256));
        }
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers=NO;
        desc.inheritPipelineState=NO;
        desc.maxKernelBufferBindCount=6;
        id<MTLIndirectCommandBuffer> program[64];
        for(unsigned r=0;r<64;r++){
            auto icb=[device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:size(calls) options:0];
            check(icb,"indirect buffer");
            program[r]=icb;
            for(unsigned j=0;j<size(calls);j++){
                auto& h=calls[j];
                auto c=[icb indirectComputeCommandAtIndex:j];
                auto p=pipes.at(h.kernel);
                check(c && p.supportIndirectCommandBuffers,"indirect pipeline");
                [c setComputePipelineState:p];
                [c setBarrier];
                [c setKernelBuffer:err offset:0 atIndex:5];
                for(unsigned k=0;k<5;k++){
                    if(k>=h.count && k!=4)continue;
                    auto loc=locations[j][k];
                    unsigned role=k<4?external[j][k]:0;
                    if(role==1)[c setKernelBuffer:x offset:r*rowBytes atIndex:k];
                    else if(role==2)[c setKernelBuffer:ids offset:r*8 atIndex:k];
                    else if(k==4 && j+1==size(calls))[c setKernelBuffer:y offset:r*rowBytes atIndex:k];
                    else if(loc<0)[c setKernelBuffer:data offset:h.off[k] atIndex:k];
                    else [c setKernelBuffer:state offset:(loc+(r%2)*stride)%(2*stride) atIndex:k];
                }
                [c concurrentDispatchThreads:MTLSizeMake(h.threads,1,1)
                    threadsPerThreadgroup:MTLSizeMake(min(128u,h.threads),1,1)];
            }
        }
        fprintf(stderr,"GPU %s commands/row=%zu private=%zu shared_head_offset=%zu audit=%d\n",
                device.name.UTF8String,size(calls),state.length,embeddingOffset,audit);
        unsigned jobs=0;
        while(true)@autoreleasepool{
            unsigned header[2];
            size_t got=fread(header,1,sizeof header,stdin);
            if(!got && feof(stdin))break;
            check(got==sizeof header && ++jobs<=64,"request limit");
            auto [n,m]=header;
            uint64_t mask;
            check(fread(&mask,8,1,stdin)==1 && n && n<64 && m<size(head::rows) &&
                  !(mask>>n) && n*size(calls)+2*popcount(mask)<=8192,"position or command bounds");
            unsigned words[64];
            check(fread(words,4,n+1,stdin)==n+1,"truncated tokens");
            for(unsigned i=0;i<=n;i++)check(words[i]<head::vocab,"token range");
            for(unsigned r=0;r<n;r++){
                static_cast<int64_t*>(ids.contents)[r]=words[r+1];
                auto& history=static_cast<History*>(hist.contents)[r];
                history.n=r+2;
                copy_n(words,r+2,history.ids);
            }
            check(fread(x.contents,rowBytes,n,stdin)==n,"truncated target state");
            *static_cast<unsigned*>(err.contents)=0;
            memset(picks.contents,0xff,picks.length);
            auto cmd=[queue commandBuffer];
            auto b=[cmd blitCommandEncoder];
            check(b,"reset");
            [b fillBuffer:state range:NSMakeRange(0,state.length) value:0];
            [b endEncoding];
            auto e=[cmd computeCommandEncoder];
            check(e,"encoder");
            id<MTLResource> resources[]={data,x,y,ids,state,err};
            [e useResources:resources count:6 usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            for(unsigned r=0;r<n;r++){
                [e executeCommandsInBuffer:program[r] withRange:NSMakeRange(0,size(calls))];
                if(!(mask&(1ull<<r)))continue;
                [e setComputePipelineState:project[m]];
                [e setBuffer:y offset:r*rowBytes atIndex:0];
                [e setBuffer:data offset:embeddingOffset atIndex:1];
                [e setBuffer:hist offset:r*sizeof(History) atIndex:2];
                [e setBuffer:scores offset:0 atIndex:3];
                [e dispatchThreads:MTLSizeMake(head::rows[m]*32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [e setComputePipelineState:select[m]];
                [e setBuffer:scores offset:0 atIndex:0];
                [e setBuffer:picks offset:r*4 atIndex:1];
                [e setBuffer:hist offset:r*sizeof(History) atIndex:2];
                [e setBuffer:err offset:0 atIndex:3];
                [e dispatchThreads:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            }
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(err.contents),"dispatch");
            double ms=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
            check(fwrite(&ms,8,1,stdout)==1 && fwrite(picks.contents,4,n,stdout)==n,"result");
            if(audit)check(fwrite(y.contents,rowBytes,n,stdout)==n,"observation");
        }
        fprintf(stderr,"jobs=%u submissions=%u waits=%u cache_readback=0\n",jobs,jobs,jobs);
        return 0;
    } catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;} }
}
