// Source-independent host. Only the generated tables know graph call or KV indices.
#define AIOS_WINDOW
#include "run.mm"
enum Op {CallGraph,Attention,Last};
struct Instruction { Op op; unsigned at,k,v,group; };
#include "binding.inc"
#ifdef AIOS_SHORT_PROMPT
namespace sp {
#include "short.inc"
}
static_assert(sp::contextLimit==shortRows && sp::weights==weights && sp::outputs[0].n==outputs[0].n);
static_assert(shortRows<tile && tile%shortRows==0);
#else
namespace sp=pp;
constexpr unsigned shortRows=0;
constexpr auto& shortPlan=promptPlan;
#endif
static_assert(tile==AIOS_PREFILL && states+3==size(inputs) && capacity>=tile);
static_assert(!paired || (heads==2*kv && dim==128));
using Buffer=id<MTLBuffer>;
using Encoder=id<MTLComputeCommandEncoder>;
struct Params {unsigned heads,kv,d,span,start,rows,n,parts,slice,unused;};

// Keep the matrix/vector decision independent of the physical tile width.
// A short remainder after the largest supported prompt block uses steps.
// A partial matrix that would exceed the model's own context also uses steps.
constexpr unsigned scheduleRows=capacity>=256?256:tile;
static_assert(scheduleRows%tile==0 || (tile==512 && shortRows==scheduleRows));
static unsigned matrixEnd(unsigned n){
    unsigned end=n%scheduleRows<32?n-n%scheduleRows:n;
    // The 512-row program also has a 256-row final block. Respect
    // that smaller footprint when the context limit is not tile aligned.
    constexpr unsigned unit=tile>scheduleRows?scheduleRows:tile;
    return ((end+unit-1)/unit)*unit<=capacity?end:end/unit*unit;
}

// Replace only the final padded tile. Every preceding tile retains the
// same start, valid rows, cache addresses and command boundaries.
static unsigned rowsAt(unsigned pos,unsigned end){
    if(pos>=end)return 1;
    return end-pos<=shortRows?shortRows:tile;
}
static unsigned paddedEnd(unsigned n){
    unsigned end=matrixEnd(n);
    if(!end)return 0;
    unsigned last=(end-1)/tile*tile;
    return last+rowsAt(last,end);
}

#ifdef AIOS_LAYER_CAPTURE
static void observeCall(Encoder, Pipe, Buffer, unsigned, Instruction, bool);
#endif
#ifdef AIOS_STREAM
#include "stream.inc"
static_assert(size(shortGrid)==size(sp::calls) && size(prefillGrid)==size(pp::calls));
#endif
struct Bound {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    vector<Pipe> step,pre,small;
    Pipe append,copyRow,pick,feed,one,mergeOne,many,mergeMany,general;
    Buffer data,error,tape,scratch,cache[states],staged=nil;
#ifdef AIOS_STREAM_ACT
    Buffer streamAct;
    Pipe arrangeAct;
#endif
#ifdef AIOS_STREAM_PICK
    Pipe tiles,reducePick;
    Buffer partial;
    bool parallelPick=true;
    void selectToken(Encoder e){
        if(parallelPick){
            [e setBuffer:partial offset:0 atIndex:3];
            [e setComputePipelineState:tiles];
            [e dispatchThreads:MTLSizeMake(8192,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e setComputePipelineState:reducePick];
            [e dispatchThreads:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }else{
            [e setComputePipelineState:pick];
            [e dispatchThreads:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
    }
#endif
#ifdef AIOS_STREAM
    unsigned vectorGroup=vectorThreads;
#endif
    unsigned span;
    size_t bytes=0;
    Buffer alloc(size_t n){
        bytes+=n;
        check(n && n<=device.maxBufferLength && bytes<=device.recommendedMaxWorkingSetSize,"buffer budget");
        auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
        check(b,"allocation");
        return b;
    }
    Bound(const filesystem::path& root,unsigned n):span(n){
        device=MTLCreateSystemDefaultDevice();
        queue=[device newCommandQueue];
        check(queue && [device.name isEqualToString:@"Apple M3 Max"],"M3 Max required");
        // External KV replaces both bounded state banks in the original image.
        data=alloc(max(batch::base,sp::stateBase));
#ifdef AIOS_TRIE
#include "weight_stamp.inc"
        load(root/"data.bin",static_cast<unsigned char*>(data.contents),weights,branchDigest);
#elif defined(AIOS_STREAM)
        load(root/"data.bin",static_cast<unsigned char*>(data.contents),weights,streamHash);
#else
        load(root/"data.bin",static_cast<unsigned char*>(data.contents));
#endif
        error=alloc(4);
        tape=alloc(sizeof(batch::Tape));
        for(auto& b:cache)b=alloc(size_t(span)*kv*dim*4);
        auto pipe=[&](string key,unsigned group=128){return strictPipe(device,root,key,group);};
#ifdef AIOS_STREAM_ACT
        streamAct=alloc(tile*3072*4);
        arrangeAct=pipe("streamAct");
#endif
#ifdef AIOS_STREAM_PICK
        tiles=pipe("pickTiles");
        reducePick=pipe("reducePick",32);
        partial=alloc(256*8);
#endif
        for(unsigned j=0;j<pipelines;j++)step.push_back(pipe("op"+to_string(j)));
        for(unsigned j=0;j<pp::pipelines;j++)pre.push_back(pipe("prefill"+to_string(j)));
        if constexpr(shortRows>0)
            for(unsigned j=0;j<sp::pipelines;j++)small.push_back(pipe("short"+to_string(j)));
        append=pipe("append");copyRow=pipe("copyRow");pick=pipe("pick",256);feed=pipe("feed");
        if constexpr(paired){
            one=pipe("one");mergeOne=pipe("mergeOne");many=pipe("many",256);mergeMany=pipe("mergeMany");
            size_t rows=max((span+15)/16,tile*((span+511)/512));
            scratch=alloc(rows*heads*(dim+2)*4);
        }else{
            general=pipe("general");
            scratch=alloc(size_t(tile)*heads*dim*4);
        }
        fprintf(stderr,"GPU %s positions=%u allocated=%zu cache=%zu bound heads=%u kv=%u dim=%u paired=%u\n",
                device.name.UTF8String,span,bytes,states*size_t(span)*kv*dim*4,heads,kv,dim,unsigned(paired));
    }

#ifdef AIOS_PANEL
    virtual void project(Encoder)=0;
#ifdef AIOS_TRIE
    virtual unsigned grid(unsigned,unsigned)=0;
#ifdef AIOS_ACTIVATION
    virtual void stageRows(Encoder,unsigned)=0;
#endif
    virtual unsigned attentionRows()=0;
    virtual Buffer expand(Encoder, size_t)=0;
#endif
#ifdef AIOS_RESIDUAL_EXIT
    unsigned stopAt = 28;
#endif
#endif
#ifdef AIOS_DECODE_METER
    virtual void observe(Encoder,Instruction,unsigned)=0;
    virtual bool replaceProjection(Encoder,Instruction)=0;
    virtual bool attentionProbe(Encoder,size_t,bool)=0;
#endif
    void encode(Encoder e,unsigned start,unsigned rows,unsigned valid,bool select){
        bool block=rows!=1,narrow=rows==shortRows;
        const auto& pipes=narrow?small:block?pre:step;
        auto program=narrow?sp::calls:block?pp::calls:calls;
        auto ops=narrow?shortPlan:block?promptPlan:stepPlan;
        unsigned n=start+rows;
        check(n<=span && valid && valid<=rows && (!block || start%tile==0),"tile bounds");
        auto set=[&](unsigned i,Buffer b,size_t off=0){[e setBuffer:b offset:off atIndex:i];};
        auto launch=[&](Pipe p,unsigned grid,unsigned group=128){
            [e setComputePipelineState:p];
            [e dispatchThreads:MTLSizeMake(grid,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
        };
        set(5,error);
#ifdef AIOS_STREAM_ACT
        size_t resident=0;
        unsigned depth=0;
#endif
        unsigned end=narrow?size(shortPlan):block?size(promptPlan):size(stepPlan);
        if(!select)while(end && ops[end-1].op!=Attention)--end;
        for(unsigned i=0;i<end;i++){
            auto a=ops[i];
#ifdef AIOS_RESIDUAL_EXIT
            // The Phase 5 build pins the emitted call tables and verifies the
            // residual producer before redirecting to the terminal RMS scale.
            if (a.at == 9+25*stopAt && stopAt < 28){
                check(narrow && select && a.op==CallGraph && i>=1, "residual exit");
                auto tail=ops[end-3];
                const auto& rms=program[tail.at];
                const auto& src=program[a.at];
                const auto& prior=program[ops[i-1].at];
                check(tail.at==709 && tail.op==CallGraph && src.kernel==rms.kernel &&
                      rms.count==3 && src.n==rms.n && prior.off[4]==src.off[0] &&
                      prior.n==shortRows*1024 && prior.kernel==21 &&
                      (src.off[0]+prior.n*4<=rms.off[4] || rms.off[4]+prior.n*4<=src.off[0]),
                      "residual boundary");
                set(0,data,src.off[0]);
                set(1,data,rms.off[1]);
                set(2,data,rms.off[2]);
                set(4,data,rms.off[4]);
                launch(pipes[rms.kernel],rms.threads,tail.group);
                return project(e);
            }
#endif
            const auto& op=program[a.at];
#ifdef AIOS_LAYER_CAPTURE
            if(block)observeCall(e,copyRow,data,start,a,true);
#endif
            if(a.op==CallGraph){
                for(unsigned j=0;j<op.count;j++)set(j,data,op.off[j]);
#ifdef AIOS_ACTIVATION
                stageRows(e,a.at);
#endif
                set(4,data,op.off[4]);
#ifdef AIOS_TRIE
#ifdef AIOS_LIVE_HEADS
                if(op.kernel==14){
                    unsigned width=op.n/(256*128);
                    check(op.count==3 && (width==8 || width==16),"rotary width");
                    [e setBytes:&width length:sizeof(width) atIndex:3];
                }
#endif
                launch(pipes[op.kernel],grid(a.at,op.threads),a.group);
#elif defined(AIOS_STREAM)
                unsigned work=op.threads;
                if(block){
                    unsigned dense=(narrow?shortGrid:prefillGrid)[a.at];
                    if(dense){
                        check(dense==work,"matrix grid");
                        unsigned active=(valid+matrixTile-1)/matrixTile*matrixTile;
#ifdef AIOS_STREAM_ACT
                        unsigned inner=(narrow?shortDepth:prefillDepth)[a.at];
                        check(inner && inner<=3072,"staged shape");
                        if(resident!=op.off[0] || depth!=inner){
                            [e setBytes:&inner length:sizeof(inner) atIndex:3];
                            set(4,streamAct);
                            launch(arrangeAct,active*inner/4);
                            set(4,data,op.off[4]);
                            resident=op.off[0];
                            depth=inner;
                        }
                        set(0,streamAct);
#endif
                        work=(dense/rows)*active*(32/matrixTile)*(32/matrixTile);
                    }else if(op.kernel==0 || op.kernel==8 || op.kernel==10 ||
                             op.kernel==19 || op.kernel==21 || op.kernel==23){
                        // Token-major maps with no dependencies between rows.
                        check(work%rows==0,"token grid");
                        work=work/rows*valid;
                    }
                }
                if(i+1==end && select){
                    check(op.n==batch::vocab && work%headGroup==0,"head grid");
                    work/=headGroup;
                }else if(!block && isVector[op.kernel]){
                    check(work%outputGroup==0,"output grid");
                    work/=outputGroup;
                }
#ifdef AIOS_DECODE_METER
                bool measured=!block && (isVector[op.kernel] || (select && i+1==end));
                if(measured && replaceProjection(e,a))continue;
#endif
                unsigned group=!block && vectorGroup && isVector[op.kernel]?vectorGroup:a.group;
                launch(pipes[op.kernel],work,group);
#ifdef AIOS_DECODE_METER
                if(measured)observe(e,a,work);
#endif
#ifdef AIOS_STREAM_ACT
                if(resident && op.off[4]<resident+rows*depth*4 && resident<op.off[4]+op.n*4)
                    resident=0;
#endif
#else
                launch(pipes[op.kernel],op.threads,a.group);
#endif
            }else if(a.op==Last){
#ifdef AIOS_PANEL
                check(narrow && start==0 && select && i+2==end,"panel tail");
                return project(e);
#endif
                set(0,data,op.off[0]+size_t(valid-1)*op.n*4);
                set(4,data,op.off[4]);
                launch(copyRow,op.n);
            }else{
#ifdef AIOS_STREAM_ACT
                resident=0;
#endif
                auto seq=program+a.at;
                Params z={heads,kv,dim,span,start,rows,n,block?(n+511)/512:(n+15)/16,512,0};
#ifdef AIOS_TRIE
                z.span=z.rows=z.n=attentionRows();
                z.unused=z.rows/4;
#endif
                [e setBytes:&z length:sizeof(z) atIndex:3];
                set(0,data,seq[0].off[1]);set(1,data,seq[1].off[1]);
                set(2,cache[a.k]);set(4,cache[a.v]);
#ifdef AIOS_TRIE
                auto queries=expand(e,seq[2].off[0]);
                launch(append,kv*z.rows*dim/4);
                set(0,queries);set(1,cache[a.k]);set(2,cache[a.v]);
#else
                launch(append,kv*rows*dim);
                if(!select && i+1==end)break;
                set(0,data,seq[2].off[0]);set(1,cache[a.k]);set(2,cache[a.v]);
#endif
#ifdef AIOS_DECODE_METER
                if(!block && attentionProbe(e,seq[4].off[4],true))continue;
#endif
                set(4,scratch);set(6,data,seq[3].off[1]);
                if constexpr(paired){
                    if(block)launch(many,heads*(z.rows/8)*32*z.parts,a.group);
                    else launch(one,kv*z.parts*32);
                    set(0,scratch);set(4,data,seq[4].off[4]);
                    if(block)launch(mergeMany,heads*rows*dim/4);
                    else launch(mergeOne,heads*32*32);
                }else{
                    launch(general,heads*rows*32);
                    set(0,scratch);set(4,data,seq[4].off[4]);
                    launch(copyRow,heads*rows*dim);
                }
#ifdef AIOS_DECODE_METER
                if(!block)attentionProbe(e,seq[4].off[4],false);
#endif
            }
#ifdef AIOS_LAYER_CAPTURE
            if(block)observeCall(e,copyRow,data,start,a,false);
#endif
        }
        if(select){
            set(0,data,(narrow?sp::outputs:block?pp::outputs:outputs)[0].off);set(1,tape);set(2,error);
#ifdef AIOS_STREAM_PICK
            selectToken(e);
#else
            launch(pick,256,256);
#endif
        }
    }

    void run(const vector<unsigned>& ids,unsigned limit,unsigned eos,const string& mode){
        auto t=static_cast<batch::Tape*>(tape.contents);
        auto arena=static_cast<unsigned char*>(data.contents);
        auto err=static_cast<unsigned*>(error.contents);
        *err=0; *t={}; t->limit=limit; t->vocabSize=batch::vocab; t->eos=eos;
        unsigned n=ids.size(),submits=0;
        bool scores=mode=="scores",single=mode.starts_with("single");
        // Keep prompt inputs alive until the GPU has consumed all tiles.
        // The graph reuses its arena, so a CPU overwrite between encoders is unsafe.
        if(single && !staged)staged=alloc(size_t(span)*2*sizeof(int64_t));
        double gpu=0;
        auto finish=[&](id<MTLCommandBuffer> cmd,Encoder e){
            [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted && !*err,"GPU execution");
            gpu+=(cmd.GPUEndTime-cmd.GPUStartTime)*1000;
            submits++;
        };
        auto emit=[&](IO row){
            if(scores)check(fwrite(arena+row.off,1,row.n,stdout)==row.n,"scores");
        };
        unsigned countFull=0,countSmall=0,countSteps=0;
        unsigned end=matrixEnd(n);
        auto start=batch::Clock::now();
        id<MTLCommandBuffer> chain=single?[queue commandBuffer]:nil;
        if(single)check(chain!=nil,"request command buffer");
        IO finalRow{};
        for(unsigned pos=0;pos<n;) @autoreleasepool {
            unsigned rows=rowsAt(pos,end),valid=min(rows,n-pos);
            bool block=rows!=1,narrow=rows==shortRows;
            countFull+=rows==tile;countSmall+=narrow;countSteps+=!block;
            auto io=narrow?sp::inputs:block?pp::inputs:inputs;
            auto base=single?static_cast<int64_t*>(staged.contents)+pos:nullptr;
            auto x=single?base:reinterpret_cast<int64_t*>(arena+io[0].off);
            auto p=single?base+span:reinterpret_cast<int64_t*>(arena+io[1].off);
            for(unsigned j=0;j<rows;j++){x[j]=j<valid?ids[pos+j]:0;p[j]=pos+j;}
            auto cmd=single?chain:[queue commandBuffer];
            if(single){
                auto blit=[cmd blitCommandEncoder];
                check(blit!=nil,"prompt staging");
                for(unsigned j=0;j<2;j++)
                    [blit copyFromBuffer:staged sourceOffset:(pos+j*span)*sizeof(int64_t)
                         toBuffer:data destinationOffset:io[j].off size:rows*sizeof(int64_t)];
                [blit endEncoding];
            }
            auto e=[cmd computeCommandEncoder];
            check(e,"prefill encoder");
            encode(e,pos,rows,valid,pos+valid==n);
            if(single && (pos+valid<n || limit>1))[e endEncoding];
            else finish(cmd,e);
            pos+=valid;
            if(pos==n){
                finalRow=(narrow?sp::outputs:block?pp::outputs:outputs)[0];
                emit(finalRow);
            }
        }
        auto first=batch::Clock::now();
        double fg=gpu;
        if(!single)check(t->count==1,"first selection");
        // Feedback and selection share a GPU tape. After EOS the selector
        // freezes the logical length. Already encoded dispatches still run.
        for(unsigned j=1;j<limit && (single || t->output[t->count-1]!=eos);) @autoreleasepool {
            auto cmd=single?chain:[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            check(e,"feedback encoder");
            do{
                unsigned pos=n+j-1;
                [e setComputePipelineState:feed];
                [e setBuffer:tape offset:0 atIndex:0];
                [e setBuffer:data offset:inputs[0].off atIndex:1];
                [e setBuffer:data offset:inputs[1].off atIndex:2];
                [e setBytes:&pos length:4 atIndex:3];
                [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
                encode(e,pos,1,1,true);
                j++;
            }while(!scores && j<limit);
            finish(cmd,e);
            finalRow=outputs[0];
            emit(finalRow);
        }
        double total=batch::ms(start,batch::Clock::now());
        if(getenv("AIOS_REPORT_TILES"))
            fprintf(stderr,"tiles %u %u %u %u\n",n,countFull,countSmall,countSteps);
        unsigned k=t->count;
        check(k && k<=limit && (k==limit || t->output[k-1]==eos),"generation length");
        if(single)check(submits==1,"single submission");
        if(mode=="single-audit")
            check(fwrite(arena+finalRow.off,1,finalRow.n,stdout)==finalRow.n,"last scores");
        if(mode=="state" || mode=="single-audit"){
            size_t used=size_t(n+k-1)*dim;
            for(auto b:cache)for(unsigned h=0;h<kv;h++){
                auto v=static_cast<const float*>(b.contents)+size_t(h)*span*dim;
                check(fwrite(v,4,used,stdout)==used,"state output");
            }
        }else if(!scores){
            printf("%u %u %u %.6f %.6f %.6f %.6f",n,k,submits,single?total:batch::ms(start,first),total,single?gpu:fg,gpu);
            for(unsigned j=0;j<k;j++)printf(" %u",t->output[j]);
            puts("");
        }
        fflush(stdout);
    }
};

#if !defined(AIOS_LAYER_CAPTURE) && !defined(AIOS_PANEL) && !defined(AIOS_DECODE_METER)
int main(int argc,char** argv){
    @autoreleasepool {try{
        check(argc==2,"expected mode");
        string mode=argv[1];
        bool stop=mode=="eos" || mode=="single-eos";
        check(mode=="scores" || mode=="state" || mode=="generate" || mode=="single" ||
              mode=="single-audit" || stop,"mode");
        unique_ptr<Bound> worker;
        unsigned jobs=0;
        while(true) @autoreleasepool {
            unsigned hdr[3]={0,0,UINT32_MAX};
            unsigned fields=stop?3:2;
            auto got=fread(hdr,1,4*fields,stdin);
            if(!got && feof(stdin))break;
            check(got==4*fields && ++jobs<=64,"header");
            auto [n,k,eos]=hdr;
            check(n && n<=32768 && k && k<=64 && n+k-1<=capacity &&
                  (!stop || eos<batch::vocab),"request bounds");
            vector<unsigned> ids(n);
            check(fread(ids.data(),4,n,stdin)==n,"short prompt");
            for(auto x:ids)check(x<batch::vocab,"token range");
            unsigned need=max(n+k-1,paddedEnd(n));
            if(mode.starts_with("single"))check(n<=4096,"single prompt limit");
            if(worker && worker->span<need)worker.reset();
            if(!worker)worker=make_unique<Bound>(filesystem::canonical(argv[0]).parent_path(),need);
            worker->run(ids,k,eos,mode);
        }
        check(jobs && !ferror(stdin),"missing input");
        return 0;
    }catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}}
}
#endif
