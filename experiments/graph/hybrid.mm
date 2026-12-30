// One full causal LM step, alternating between private state banks.
// Use the existing GPU chooser and bounded conditional ranges for both controls.
#define AIOS_WINDOW
#include <array>
#include "run.mm"
#include "resident.inc"
#define AIOS_TAPE_ONLY
#include "replay.hpp"

using Buffer=id<MTLBuffer>;
using Range=MTLIndirectCommandBufferExecutionRange;
using Clock=chrono::steady_clock;
constexpr unsigned commands=size(calls)+2;
static_assert(steps==1 && sizeof(Range)==8 && commands<=8192);

constexpr size_t publicIndex(auto mask) {
    for(unsigned j=0;j<size(outputs);j++)if(mask[j]<0)return j;
    return size(outputs);
}
constexpr auto scores=outputs[publicIndex(saved)];
constexpr unsigned vocab=scores.n/4;

// The original image has only the full program. A planned image adds
// one cache-only program. Repetition modes are exclusive to the audit build.
#ifdef AIOS_HYBRID_SCHEDULE
#include "schedule.inc"
#else
constexpr unsigned keepPrompt[size(calls)]={},profileGroup[size(calls)]={},promptCalls=0;
#endif
enum Variant : unsigned { Full, Prompt, Head, Projections, State, Other, Minimal };
#ifdef AIOS_FEEDBACK_COST
#include "feedback_cost.hpp"
constexpr unsigned variants=cost::Count;
#elif defined(AIOS_HYBRID_AUDIT) && !defined(AIOS_VERIFY)
constexpr unsigned variants=7;
#elif defined(AIOS_HYBRID_SCHEDULE)
constexpr unsigned variants=2;
#else
constexpr unsigned variants=1;
#endif

static bool repeatOp(unsigned mode,unsigned j){
    return mode>=Head && mode<=Other && profileGroup[j]==mode-Head+1;
}
static unsigned lengthOf(unsigned mode){
    if(mode==Prompt)return promptCalls+1;
#ifdef AIOS_FEEDBACK_COST
    unsigned n=2;
    for(unsigned j=0;j<size(calls);j++)n+=cost::count(mode,j);
#else
    unsigned n=commands;
    for(unsigned j=0;j<size(calls);j++)n+=repeatOp(mode,j) || mode==Minimal;
#endif
    return n;
}

#if defined(AIOS_HYBRID_TILE) || defined(AIOS_VERIFY)
#include "tile_program.hpp"
#ifdef AIOS_SEQUENCE
#include "sequence.hpp"
constexpr size_t dataBytes=max(sequence::allocation,tile::allocation);
#else
constexpr size_t dataBytes=tile::allocation;
#endif
constexpr size_t privateBytes=tile::banks*stride;
#else
constexpr size_t dataBytes=arena,privateBytes=2*stride;
#endif
#ifdef AIOS_STEP_PROGRAM
#include "step_program.hpp"
constexpr unsigned programCount=variants+1;
#else
constexpr unsigned programCount=variants;
#endif
#if defined(AIOS_PHASE_METER) || defined(AIOS_BRANCH_METER)
#include "phase_meter.hpp"
#endif
#ifdef AIOS_RESIDENCY_TEST
#include "residency_probe.hpp"
#endif
#ifdef AIOS_FORK
#include "fork.hpp"
#endif
int main(int argc,char** argv){
    @autoreleasepool { try {
        check(argc==1,"expected binary requests on stdin");
        auto root=filesystem::canonical(argv[0]).parent_path();
        auto device=MTLCreateSystemDefaultDevice();
        check(device && [device.name isEqualToString:@"Apple M3 Max"],"M3 Max required");
        auto queue=[device newCommandQueue];
        check(queue && dataBytes+privateBytes+4096<=device.recommendedMaxWorkingSetSize,"working set");
        auto shared=[&](size_t n){
            auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
            check(b,"shared buffer");
            return b;
        };
        auto data=shared(dataBytes),status=shared(4),tape=shared(sizeof(Tape)),ranges=shared(64*sizeof(Range));
        // The dense control shader also writes an external position and mask.
        // The captured graph computes its own, so these two ports are scratch.
        auto scratch=shared(512);
        auto state=[device newBufferWithLength:privateBytes options:MTLResourceStorageModePrivate];
        check(state && state.storageMode==MTLStorageModePrivate,"private state");
        auto mem=static_cast<unsigned char*>(data.contents);
        load(root/"data.bin",mem);
        size_t input=0,found=0;
        for(unsigned j=0;j<size(inputs);j++)if(!privateInput[j]){
            check(inputs[j].n==8,"token input");
            input=inputs[j].off;
            found++;
        }
        check(found==1 && vocab,"expected one token input");
        vector<Pipe> pipes;
        for(unsigned j=0;j<pipelines;j++)pipes.push_back(strictPipe(device,root,"op"+to_string(j),128,true));
        auto choose=strictPipe(device,root,"choose",256,true);
        auto advance=strictPipe(device,root,"advance",256,true);
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers=NO;
        desc.inheritPipelineState=NO;
        desc.maxKernelBufferBindCount=6;
        id<MTLIndirectCommandBuffer> programs[programCount][2];
        unsigned lengths[programCount];
        // The diagnostic dispatch takes the early exit in choose. It reads
        // the dummy header and never inspects a score or changes the tape.
        Buffer dummy=nil;
#ifdef AIOS_HYBRID_AUDIT
        dummy=shared(sizeof(Tape));
        *static_cast<Tape*>(dummy.contents)=Tape{1};
        auto snapshot=shared(2*stride);
#ifdef AIOS_FEEDBACK_COST
        cost::Probe probe(device,root,data,shared);
#endif
#endif
#ifdef AIOS_STEP_PROGRAM
        feedback::Program step(device,root);
        unsigned completedSteps=0;
        fprintf(stderr,"feedback_commands=%zu\n",size(feedback::code)+2);
#endif
        for(unsigned mode=0;mode<programCount;mode++)for(unsigned bank=0;bank<2;bank++){
            unsigned cursor=0;
#ifdef AIOS_STEP_PROGRAM
            if(mode==variants)desc.maxKernelBufferBindCount=9;
            unsigned length=lengths[mode]=mode==variants?size(feedback::code)+2:lengthOf(mode);
#else
            auto length=lengths[mode]=lengthOf(mode);
#endif
            check(length && length<=8192,"program size");
            auto program=[device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:length options:0];
            check(program,"indirect program");
            programs[mode][bank]=program;
            auto op=[&](unsigned j,Pipe p){
                auto c=[program indirectComputeCommandAtIndex:j];
                check(c && p.supportIndirectCommandBuffers,"command");
                [c setComputePipelineState:p];
                [c setBarrier];
                return c;
            };
            auto selectToken=[&](Buffer target){
                auto pick=op(cursor++,choose);
                [pick setKernelBuffer:data offset:scores.off atIndex:0];
                [pick setKernelBuffer:target offset:0 atIndex:1];
                [pick setKernelBuffer:status offset:0 atIndex:2];
                [pick concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            };
            auto encodeCall=[&](unsigned j){
                auto& h=calls[j];
                auto p=pipes.at(h.kernel);
                auto c=op(cursor++,p);
                for(unsigned k=0;k<5;k++){
                    if(k>=h.count && k!=4)continue;
                    auto id=locations[j][k];
                    if(id<0)[c setKernelBuffer:data offset:h.off[k] atIndex:k];
                    else [c setKernelBuffer:state offset:(id+bank*stride)%(2*stride) atIndex:k];
                }
                [c setKernelBuffer:status offset:0 atIndex:5];
                [c concurrentDispatchThreads:MTLSizeMake(h.threads,1,1)
                     threadsPerThreadgroup:MTLSizeMake(min<NSUInteger>(128,p.maxTotalThreadsPerThreadgroup),1,1)];
            };
#ifdef AIOS_STEP_PROGRAM
            if(mode==variants)
                step.encode(pipes,data,state,status,bank,[&](Pipe p){return op(cursor++,p);});
            else
#endif
            for(unsigned j=0;j<size(calls);j++){
                if(mode==Prompt && !keepPrompt[j])continue;
#ifdef AIOS_FEEDBACK_COST
                probe.encode(mode,j,bank,data,state,tape,[&](Pipe p){return op(cursor++,p);},
                             [&]{encodeCall(j);},[&]{selectToken(dummy);});
#else
                encodeCall(j);
                if(repeatOp(mode,j))encodeCall(j);
                if(mode==Minimal)selectToken(dummy);
#endif
            }
            if(mode!=Prompt)selectToken(tape);
            auto next=op(cursor++,advance);
            check(cursor==length,"program length");
            [next setKernelBuffer:tape offset:0 atIndex:0];
            [next setKernelBuffer:ranges offset:0 atIndex:1];
            [next setKernelBuffer:data offset:input atIndex:2];
            [next setKernelBuffer:scratch offset:0 atIndex:3];
            [next setKernelBuffer:scratch offset:256 atIndex:4];
            [next concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        }
        fprintf(stderr,"GPU %s private_bytes=%zu commands_per_step=%u vocab=%u\n",
                device.name.UTF8String,state.length,commands,vocab);
#ifdef AIOS_HYBRID_TILE
        tile::Program grouped(device,desc,root,pipes,data,state,tape,ranges,status,input);
        unsigned tiles=0;
#ifdef AIOS_SEQUENCE
        sequence::Program seq(device,desc,root,pipes,data,state,tape,ranges,status);
#endif
#endif
#ifdef AIOS_VERIFY
        auto offer=shared(sizeof(tile::Offer));
        auto proposal=static_cast<tile::Offer*>(offer.contents);
#ifdef AIOS_PAIR_COST
        tile::probe::Recorder recorder(device,root,shared);
        unique_ptr<tile::Program> diagnostics[tile::probe::Count][2];
        for(unsigned m=1;m<tile::probe::Count;m++)for(unsigned bank=0;bank<2;bank++){
            auto& first=diagnostics[1][0];
            diagnostics[m][bank]=make_unique<tile::Program>(device,desc,root,pipes,data,state,tape,ranges,
                status,input,offer,bank,&recorder,m,first?&first->pipes:nullptr);
        }
#else
        unique_ptr<tile::Program> verifier[2];
        for(unsigned bank=0;bank<2;bank++)
            verifier[bank]=make_unique<tile::Program>(device,desc,root,pipes,data,state,tape,ranges,status,input,offer,bank);
#endif
#endif
#ifdef AIOS_RESIDENCY_TEST
        ResidencyProbe residency(device,queue,data,state,status,tape,ranges,scratch,grouped,seq,programs);
#endif
#ifdef AIOS_PHASE_METER
        PhaseMeter meter(device);
#endif
#ifdef AIOS_FORK
        forked::run(root,device,queue,seq,programs,lengths[variants],data,state,tape,ranges,status,scratch,input,shared);
        return 0;
#endif
        unsigned jobs=0,submissions=0;
        while(true)@autoreleasepool{
            unsigned record[4];
            size_t got=fread(record,1,sizeof(record),stdin);
            if(!got && feof(stdin))break;
            check(got==sizeof(record),"truncated request");
            auto [interval,n,limit,eos]=record;
            check(interval>=1 && interval<=64 && n && n<=64 && limit && limit<=64 &&
                  n+limit-1<=64 && (eos<vocab || eos==UINT32_MAX),"request bounds");
            unsigned mode=Full;
            bool prune=variants>1;
#ifdef AIOS_HYBRID_AUDIT
            unsigned variant;
#ifdef AIOS_VERIFY
#ifdef AIOS_PAIR_COST
            check(fread(&variant,4,1,stdin)==1 && variant<tile::probe::Count,"profile variant");
            auto& verifier=diagnostics[variant];
            const unsigned groupLength=tile::probe::sizeOf(variant);
#else
            check(fread(&variant,4,1,stdin)==1 && variant<=2,"profile variant");
            constexpr unsigned groupLength=tile::length;
#endif
            mode=Full;
#else
            check(fread(&variant,4,1,stdin)==1 && variant<variants,"profile variant");
            prune=variant==Prompt;
            mode=prune?unsigned(Full):variant;
#endif
#endif
#ifdef AIOS_VERIFY
            check(interval==64,"verification interval");
            const bool verify=variant!=0;
            prune=true;
            const unsigned length=verify && limit>tile::width?groupLength:commands;
#else
#ifdef AIOS_STEP_PROGRAM
            if(prune)mode=variants;
#endif
            const unsigned length=lengths[mode];
#endif
#ifdef AIOS_PHASE_METER
            check(interval==64 && prune,"phase requires a single scheduled submission");
#endif
            unsigned bound=n+limit-1;
            check(submissions+(bound+interval-1)/interval<=64,"submission limit");
            unsigned ids[64];
            check(fread(ids,4,n,stdin)==n,"truncated prompt");
            for(unsigned i=0;i<n;i++)check(ids[i]<vocab,"token out of range");
#ifdef AIOS_FEEDBACK_COST
            probe.begin(variant,ids,n,limit,interval,eos);
            prune=true;
#endif
#ifdef AIOS_VERIFY
            *proposal={};
#ifdef AIOS_PAIR_COST
            if(verify){
#else
            proposal->causal=variant==2;
            if(variant==1){
#endif
                check(fread(proposal->guess+1,4,limit-1,stdin)==limit-1,"truncated offers");
                for(unsigned i=1;i<limit;i++)check(proposal->guess[i]<vocab,"offer out of range");
            }
#ifdef AIOS_PAIR_COST
            recorder.begin(variant,ids,n,limit,eos,*proposal);
#endif
#endif
            auto start=Clock::now();
#ifdef AIOS_PHASE_METER
            if(meter.timeline)meter.times[jobs].begin=meter.hostMs();
#endif
            auto t=static_cast<Tape*>(tape.contents);
            *t=Tape{n,limit,eos,1,0,0,vocab,64,length,{},{}};
            copy_n(ids,n,t->prompt);
            fill_n(t->output,64,UINT32_MAX);
            auto list=static_cast<Range*>(ranges.contents);
            fill_n(list,64,MTLIndirectCommandBufferExecutionRangeMake(0,0));
            auto err=static_cast<unsigned*>(status.contents);
            *err=0;
            *reinterpret_cast<int64_t*>(mem+input)=ids[0];
            unsigned count=0;
            double gpu=0;
            for(unsigned pos=0;pos<bound;pos+=interval){
                auto cmd=[queue commandBuffer];
                if(!pos){
#ifdef AIOS_PHASE_METER
                    auto blit=meter.reset(cmd);
#else
                    auto blit=[cmd blitCommandEncoder];
#endif
                    check(blit,"reset");
#ifdef AIOS_VERIFY
                    [blit fillBuffer:state range:NSMakeRange(0,verify?state.length:2*stride) value:0];
#else
                    [blit fillBuffer:state range:NSMakeRange(0,state.length) value:0];
#endif
                    [blit endEncoding];
                }
#ifdef AIOS_PHASE_METER
                auto e=meter.open(cmd,false);
#else
                auto e=[cmd computeCommandEncoder];
#endif
                check(e,"encoder");
                id<MTLResource> rw[]={data,state,status,tape,ranges,scratch};
                [e useResources:rw count:6 usage:MTLResourceUsageRead|MTLResourceUsageWrite];
                if(dummy)[e useResource:dummy usage:MTLResourceUsageRead|MTLResourceUsageWrite];
#ifdef AIOS_FEEDBACK_COST
                [e useResource:probe.boundary usage:MTLResourceUsageRead|MTLResourceUsageWrite];
                [e useResource:probe.values usage:MTLResourceUsageRead|MTLResourceUsageWrite];
                [e useResource:probe.sums usage:MTLResourceUsageRead|MTLResourceUsageWrite];
#endif
#ifdef AIOS_VERIFY
#ifdef AIOS_PAIR_COST
                [e useResource:recorder.x usage:MTLResourceUsageRead|MTLResourceUsageWrite];
                [e useResource:recorder.y usage:MTLResourceUsageRead|MTLResourceUsageWrite];
#endif
                [e useResource:offer usage:MTLResourceUsageRead|MTLResourceUsageWrite];
#endif
                for(unsigned i=pos;i<min(pos+interval,bound);i++){
#ifdef AIOS_PHASE_METER
                    if(i==n){
                        [e endEncoding];
                        e=meter.open(cmd,true);
                        check(e,"feedback encoder");
                        [e useResources:rw count:6 usage:MTLResourceUsageRead|MTLResourceUsageWrite];
                        if(dummy)[e useResource:dummy usage:MTLResourceUsageRead|MTLResourceUsageWrite];
                    }
#endif
#ifdef AIOS_VERIFY
                    // Prompt ranges can already carry the first group's length.
                    if(i<n){
                        unsigned kind=i+1<n?Prompt:Full;
                        [e executeCommandsInBuffer:programs[kind][i%2] withRange:NSMakeRange(0,lengths[kind])];
                        continue;
                    }
                    if(verify && i+tile::width<=bound){
                        [e executeCommandsInBuffer:verifier[i%2]->icb indirectBuffer:ranges
                               indirectBufferOffset:(i-1)*sizeof(Range)];
                        continue;
                    }
#endif
#ifdef AIOS_HYBRID_TILE
#ifdef AIOS_SEQUENCE
                    if(!i && prune && n<=interval && seq.encode(e,n,programs[Full][(n-1)%2])){
                        i=n-1;
                        continue;
                    }
#endif
                    // Bank zero holds the previous state at every even
                    // boundary. Leave the last prompt token to the full path.
                    if(prune && !(i%2) && i+tile::width<n && i+tile::width<=pos+interval){
                        [e executeCommandsInBuffer:grouped.icb withRange:NSMakeRange(0,size(tile::code)+2)];
                        i+=tile::width-1;
                        tiles++;
                        continue;
                    }
#endif
                    // Prompt length is known. EOS can disable feedback only.
                    unsigned which=(prune && i+1<n)?unsigned(Prompt):mode;
#ifdef AIOS_FEEDBACK_COST
                    // No substitutions before the first greedy selection. Its
                    // advance writes the selected variant length for feedback.
                    if(i+1==n){
                        [e executeCommandsInBuffer:programs[Full][i%2] withRange:NSMakeRange(0,commands)];
                        continue;
                    }
#endif
#ifdef AIOS_STEP_PROGRAM
                    // The previous prompt command wrote a feedback-sized range.
                    // Run the final known input with the original program in full.
#ifdef AIOS_SEQUENCE_SHORT
                    if(prune && n>1 && i+1==n){
#else
                    if(prune && i+1==n){
#endif
                        [e executeCommandsInBuffer:programs[Full][i%2] withRange:NSMakeRange(0,commands)];
                        continue;
                    }
#endif
                    if(!i || which==Prompt)
                        [e executeCommandsInBuffer:programs[which][i%2] withRange:NSMakeRange(0,lengths[which])];
                    else [e executeCommandsInBuffer:programs[mode][i%2] indirectBuffer:ranges
                               indirectBufferOffset:(i-1)*sizeof(Range)];
                }
                [e endEncoding];
#ifdef AIOS_HYBRID_AUDIT
                auto copy=[cmd blitCommandEncoder];
                check(copy,"snapshot encoder");
                [copy copyFromBuffer:state sourceOffset:0 toBuffer:snapshot destinationOffset:0 size:snapshot.length];
                [copy endEncoding];
#endif
#ifdef AIOS_PHASE_METER
                if(meter.timeline)meter.times[jobs].submit=meter.hostMs();
#endif
                [cmd commit];
#ifdef AIOS_PHASE_METER
                if(meter.timeline)meter.times[jobs].returned=meter.hostMs();
#endif
                [cmd waitUntilCompleted];
#ifdef AIOS_PHASE_METER
                if(meter.timeline){
                    auto& h=meter.times[jobs];
                    h.done=meter.hostMs();
                    h.gpuStart=1000*cmd.GPUStartTime;
                    h.gpuEnd=1000*cmd.GPUEndTime;
                }
#endif
                check(cmd.status==MTLCommandBufferStatusCompleted && !*err,"dispatch");
                count++;
                gpu+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
                if(t->count && (t->count==limit || t->output[t->count-1]==eos))break;
            }
            check(t->count && t->count<=limit && t->seen==n+t->count-1 && t->enabled==t->seen-1,"cursor");
            check(t->count==limit || t->output[t->count-1]==eos,"stop");
#ifdef AIOS_VERIFY
            unsigned next=n;
            string path;
#endif
            for(unsigned i=0;i<64;i++){
#ifdef AIOS_VERIFY
                unsigned expected=0;
                if(i+1<n)expected=length;
                if(i+1==next && next<t->seen){
                    bool group=verify && next+tile::width<=bound;
                    expected=group?groupLength:commands;
                    unsigned take=group?proposal->path[next]:1;
                    check(take>=1 && take<=tile::width && next+take<=t->seen,"verification progress");
                    path+=group?char('0'+take):'s';
                    next+=take;
                }
                check(!list[i].location && list[i].length==expected,"verification range");
#else
                check(!list[i].location && list[i].length==(i<t->enabled?length:0),"range");
#endif
                check(i<t->count ? t->output[i]<vocab && (i+1==t->count || t->output[i]!=eos)
                                  : t->output[i]==UINT32_MAX,"extra output");
            }
#ifdef AIOS_RESIDENCY_TEST
            residency.completed();
#endif
            double ms=chrono::duration<double,milli>(Clock::now()-start).count();
#ifdef AIOS_VERIFY
            check(next==t->seen,"verification end");
#ifdef AIOS_PAIR_COST
            recorder.finish(variant,path);
#endif
            printf("%s ",path.empty()?"-":path.c_str());
            if(proposal->causal){
                printf("offers");
                for(unsigned i=n;i<t->seen;i++)if(proposal->path[i])
                    for(unsigned j=0;j<tile::width-1;j++)printf(",%u",proposal->issued[3*i+j]);
                printf(" ");
            }
#endif
#ifdef AIOS_HYBRID_AUDIT
#ifdef AIOS_FEEDBACK_COST
            probe.verify(mode,limit);
#endif
#ifdef AIOS_SEQUENCE_DUMP
            check(fwrite(snapshot.contents,1,snapshot.length,stdout)==snapshot.length &&
                  fwrite(mem+scores.off,1,scores.n,stdout)==scores.n,"audit dump");
#endif
            // The last advance exits before reusing the logits for token input.
            unsigned char digestBytes[CC_SHA256_DIGEST_LENGTH];
            CC_SHA256_CTX ctx;
            CC_SHA256_Init(&ctx);
            CC_SHA256_Update(&ctx,snapshot.contents,CC_LONG(snapshot.length));
            CC_SHA256_Update(&ctx,mem+scores.off,CC_LONG(scores.n));
            CC_SHA256_Final(digestBytes,&ctx);
            for(auto b:digestBytes)printf("%02x",unsigned(b));
            printf(" ");
#endif
            printf("%u %u %.6f %.6f",count,t->seen,ms,gpu);
            for(unsigned i=0;i<t->count;i++)printf(" %u",t->output[i]);
            printf("\n");
            check(!fflush(stdout),"flush");
            jobs++;
#ifdef AIOS_STEP_PROGRAM
            if(prune)completedSteps+=t->count-1;
#endif
#ifdef AIOS_PHASE_METER
            meter.finish(n,limit,t->count,count,gpu);
#endif
            submissions+=count;
        }
#ifdef AIOS_HYBRID_TILE
#ifdef AIOS_SEQUENCE
#ifdef AIOS_STEP_PROGRAM
        fprintf(stderr,"feedback_steps=%u\n",completedSteps);
#endif
#ifdef AIOS_SEQUENCE_SHORT
        fprintf(stderr,"short_hits=%u,%u,%u,%u,%u\n",seq.shortHits[0],seq.shortHits[1],
                seq.shortHits[2],seq.shortHits[3],seq.shortHits[4]);
#endif
        fprintf(stderr,"sequence_hits=%u,%u\n",seq.hits[0],seq.hits[1]);
#endif
        fprintf(stderr,"executed_tiles=%u\n",tiles);
#endif
        check(jobs && !ferror(stdin),"missing request");
#ifdef AIOS_PHASE_METER
        meter.report(device,jobs);
#endif
        fprintf(stderr,"jobs=%u submissions=%u waits=%u\n",jobs,submissions,submissions);
    } catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;} }
}
