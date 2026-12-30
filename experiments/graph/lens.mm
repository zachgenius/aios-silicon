// E356. Use only the captured graph and the existing offline Metal archives.
#define AIOS_WINDOW
#include "run.mm"
#include "resident.inc"
#define AIOS_TAPE_ONLY
#include "replay.hpp"
#include "lens.inc"

using Buffer=id<MTLBuffer>;
using Clock=chrono::steady_clock;
enum Mode:unsigned { All, Forced, Free };
constexpr unsigned full=size(cuts)-1, tail=cuts[full], vocab=outputs[logitIndex].n/4;
constexpr size_t pitch=(sizeof(Tape)+255)&~size_t(255);
static_assert(steps==1 && size(cuts)==size(rows) && size(masks)+tail==size(calls));
static_assert(size(starts)==size(cuts)+1 && vocab>0);

struct Program {
    id<MTLIndirectCommandBuffer> icb;
    unsigned length;
};

int main(int argc,char** argv){
    @autoreleasepool {try{
        check(argc==1,"expected binary records");
        auto root=filesystem::canonical(argv[0]).parent_path();
        auto device=MTLCreateSystemDefaultDevice();
        check(device && [device.name isEqualToString:@"Apple M3 Max"],"M3 Max required");
        auto queue=[device newCommandQueue];
        check(queue && arena+2*stride+pitch*(full+2)+2048<=device.recommendedMaxWorkingSetSize,"working set");
        auto shared=[&](size_t n){
            auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
            check(b,"allocation");
            return b;
        };
        auto data=shared(arena),err=shared(4),tickets=shared(pitch*(full+2)),ranges=shared(512),scratch=shared(512);
        auto state=[device newBufferWithLength:2*stride options:MTLResourceStorageModePrivate];
        check(state && state.storageMode==MTLStorageModePrivate,"private banks");
        auto mem=static_cast<unsigned char*>(data.contents);
        load(root/"data.bin",mem);
        size_t input=0,found=0;
        for(unsigned j=0;j<size(inputs);j++)if(!privateInput[j]){
            check(inputs[j].n==8,"token layout");
            input=inputs[j].off;
            found++;
        }
        check(found==1,"input count");
        vector<Pipe> pipes;
        for(unsigned j=0;j<pipelines;j++)pipes.push_back(strictPipe(device,root,"op"+to_string(j),128,true));
        auto chooser=strictPipe(device,root,"choose",256,true);
        auto advance=strictPipe(device,root,"advance",256,true);
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers=NO;
        desc.inheritPipelineState=NO;
        desc.maxKernelBufferBindCount=6;
        // Separate the recurrent prefix, readout and cursor update. Each
        // request reuses the same immutable commands in a single submission.
        Program prefix[full+1][2],readout[full+1][2],next;
        auto make=[&](Program& p,unsigned count){
            check(count && count<=8192,"command count");
            p.length=count;
            p.icb=[device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:count options:0];
            check(p.icb,"command buffer");
        };
        auto command=[](Program& p,unsigned i,Pipe pipe){
            check(i<p.length,"command index");
            auto c=[p.icb indirectComputeCommandAtIndex:i];
            check(c && pipe.supportIndirectCommandBuffers,"pipeline");
            [c setComputePipelineState:pipe];
            [c setBarrier];
            return c;
        };
        auto operation=[&](Program& p,unsigned i,unsigned j,unsigned bank,unsigned d){
            auto& h=calls[j];
            auto pipe=pipes.at(h.kernel);
            auto c=command(p,i,pipe);
            for(unsigned k=0;k<5;k++){
                if(k>=h.count && k!=4)continue;
                long id=locations[j][k];
                size_t off=h.off[k];
                if(j>=tail && d<full && (masks[j-tail]&(1u<<k))){
                    check(id<0 && outputs[rows[d]].n==width*4,"readout binding");
                    off=outputs[rows[d]].off;
                }
                if(id<0)[c setKernelBuffer:data offset:off atIndex:k];
                else [c setKernelBuffer:state offset:(id+bank*stride)%(2*stride) atIndex:k];
            }
            [c setKernelBuffer:err offset:0 atIndex:5];
            [c concurrentDispatchThreads:MTLSizeMake(h.threads,1,1)
                   threadsPerThreadgroup:MTLSizeMake(min<NSUInteger>(128,pipe.maxTotalThreadsPerThreadgroup),1,1)];
        };
        for(unsigned d=0;d<=full;d++)for(unsigned b=0;b<2;b++){
            auto& p=prefix[d][b];
            make(p,cuts[d]+starts[d+1]-starts[d]);
            for(unsigned i=0;i<cuts[d];i++)operation(p,i,i,b,d);
            for(unsigned i=starts[d];i<starts[d+1];i++)operation(p,cuts[d]+i-starts[d],extra[i],b,d);
            // Readouts have no private operands. b selects the result
            // tape for teacher-forced (0) or autonomous (1) execution.
            auto& r=readout[d][b];
            make(r,size(masks)+1);
            for(unsigned i=0;i<size(masks);i++){
                for(auto id:locations[tail+i])check(id<0,"private readout operand");
                operation(r,i,tail+i,0,d);
            }
            auto c=command(r,size(masks),chooser);
            [c setKernelBuffer:data offset:outputs[logitIndex].off atIndex:0];
            [c setKernelBuffer:tickets offset:(b?0:(d+1)*pitch) atIndex:1];
            [c setKernelBuffer:err offset:0 atIndex:2];
            [c concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        make(next,1);
        auto c=command(next,0,advance);
        [c setKernelBuffer:tickets offset:0 atIndex:0];
        [c setKernelBuffer:ranges offset:0 atIndex:1];
        [c setKernelBuffer:data offset:input atIndex:2];
        [c setKernelBuffer:scratch offset:0 atIndex:3];
        [c setKernelBuffer:scratch offset:256 atIndex:4];
        [c concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        auto ticket=[&](unsigned i){
            return reinterpret_cast<Tape*>(static_cast<unsigned char*>(tickets.contents)+pitch*i);
        };
        unsigned jobs=0;
        while(true)@autoreleasepool{
            unsigned record[4];
            size_t got=fread(record,1,sizeof(record),stdin);
            if(!got && feof(stdin))break;
            check(got==sizeof(record) && jobs<64,"request limit or truncation");
            auto [mode,d,n,k]=record;
            check(mode<=Free && d<=full && (mode!=All || d==full) &&
                  n && n<=64 && k && k<=65-n,"bounds");
            unsigned end=n+k-1;
            auto t=ticket(0);
            *t=Tape{mode==Free?n:end,k,UINT32_MAX,1,0,0,vocab,64,1,{},{}};
            check(fread(t->prompt,4,t->n,stdin)==t->n,"truncated tokens");
            for(unsigned j=0;j<t->n;j++)check(t->prompt[j]<vocab,"token");
            for(unsigned j=0;j<=full;j++)*ticket(j+1)=Tape{1,k,UINT32_MAX,1,0,0,vocab,64,1,{},{}};
            *static_cast<unsigned*>(err.contents)=0;
            *reinterpret_cast<int64_t*>(mem+input)=t->prompt[0];
            auto start=Clock::now();
            auto cmd=[queue commandBuffer];
            auto blit=[cmd blitCommandEncoder];
            check(blit,"reset");
            [blit fillBuffer:state range:NSMakeRange(0,state.length) value:0];
            [blit endEncoding];
            auto e=[cmd computeCommandEncoder];
            check(e,"encoder");
            id<MTLResource> rw[]={state,data,err,ranges,tickets,scratch};
            [e useResources:rw count:6 usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            auto execute=[&](Program& p){[e executeCommandsInBuffer:p.icb withRange:NSMakeRange(0,p.length)];};
            for(unsigned j=0;j<end;j++){
                execute(prefix[d][j%2]);
                if(j+1>=n){
                    execute(readout[d][mode==Free]);
                    if(mode==All)for(unsigned h=0;h<full;h++)execute(readout[h][0]);
                }
                if(j+1<end)execute(next);
            }
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(err.contents),"dispatch");
            double ms=chrono::duration<double,milli>(Clock::now()-start).count();
            check(t->seen==end && t->enabled==end-1 && t->count==(mode==Free?k:0),"cursor");
            printf("%.6f %.6f",ms,1000*(cmd.GPUEndTime-cmd.GPUStartTime));
            for(unsigned h=mode==All?0:d;h<=d;h++){
                auto o=mode==Free?t:ticket(h+1);
                check(o->count==k,"score count");
                for(unsigned i=0;i<k;i++){
                    check(o->output[i]<vocab,"selected ID");
                    printf(" %u",o->output[i]);
                }
            }
            printf("\n");
            check(!fflush(stdout),"flush");
            jobs++;
        }
        check(jobs && !ferror(stdin),"empty stream");
        fprintf(stderr,"Apple M3 Max jobs=%u submissions=%u waits=%u depths=%u private=%zu\n",jobs,jobs,jobs,full+1,state.length);
    }catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}}
}
