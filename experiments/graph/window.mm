// A separate, bounded single-request backend. Reuse generated ordinary kernels.
#define AIOS_WINDOW
#include "run.mm"
#ifdef AIOS_TEXT
#include "../qwen/tokenizer.hpp"
#endif
#include <cstddef>
#ifndef AIOS_STRICT_WINDOW
#include "window_msl.inc"
#endif
struct Action { unsigned op,x,y; };
#include "window.inc"
#ifdef AIOS_SCHEDULED
#include "schedule.inc"
#endif
#ifdef AIOS_SHARE_PACK
#include "packing.inc"
static_assert(size(packSource)==size(tileOps));
static_assert([]{
    int live=-1;
    for(int j=0;j<int(size(tileOps));j++){
        auto a=tileOps[j];
        if(a.op!=5 || a.y%32){
            if(packSource[j]!=-1)return false;
            continue;
        }
        if(packSource[j]==j)live=j;
        // Graph identity comes from the compiler. Also check the linked
        // scratch lifetime, width and physical address before skipping a pack.
        if(live<0 || packSource[j]!=live || tileOps[live].y!=a.y ||
           pp::calls[live].off[0]!=pp::calls[j].off[0])return false;
    }
    return true;
}(),"incompatible packing plan");
#endif
static_assert(size(decodeOps)==size(calls) && size(tileOps)==size(pp::calls));
constexpr unsigned tileRows=AIOS_PREFILL;
static_assert((tileRows==64 || tileRows==128 || tileRows==256) && contextLimit==tileRows && capacity>=32768 && capacity<=32831);
constexpr bool hasTail=tileRows>64 && tileOps[size(tileOps)-2].op==6;
static_assert(states+3==size(inputs));
using Buffer=id<MTLBuffer>;
using Pipe=id<MTLComputePipelineState>;
using Encoder=id<MTLComputeCommandEncoder>;
#ifdef AIOS_AHEAD
#include "../ane/ahead.hpp"
#endif
struct Params {unsigned h,k,d,cap,start,rows,n,parts,m,w;};

#ifdef AIOS_STRICT_WINDOW
#include "../isa/strict.hpp"
#endif
#ifdef AIOS_ONLINE
// window_plan has already proved dense causal attention without extra
// readers. Fusing extends the query lifetime through the value product.
static_assert(dim==128 && tileRows==256 && kv>0 && heads%kv==0);
static_assert([]{
    unsigned found=0;
    for(unsigned j=0;j<size(tileOps);j++){
        if(tileOps[j].op!=2)continue;
        if(j+2>=size(tileOps) || tileOps[j+1].op!=3 || tileOps[j+2].op!=4 ||
           tileOps[j].x>=states || tileOps[j+2].x>=states)return false;
        size_t q=pp::calls[j].off[0],y=pp::calls[j+2].off[4],s=pp::calls[j+1].off[1];
        size_t bytes=size_t(heads)*tileRows*dim*4;
        if((q<y+bytes && y<q+bytes) || (s<y+bytes && y<s+4))return false;
        found++;
    }
    return 2*found==states;
}(),"unsafe attention fusion");
#endif
#if defined(AIOS_HALF_CACHE) && !defined(AIOS_SINGLE)
#error Half cache requires matching single-row readers
#endif
#if defined(AIOS_SINGLE) && (!defined(AIOS_ONLINE) || !defined(AIOS_STRICT_WINDOW))
#error Single-row fusion requires the strict online host
#endif
#ifdef AIOS_SINGLE
static_assert(heads==2*kv && dim==128);
static_assert([]{
    unsigned count=0;
    for(unsigned j=0;j<size(decodeOps);j++){
        if(decodeOps[j].op!=2)continue;
        if(j+2>=size(decodeOps) || decodeOps[j+1].op!=3 || decodeOps[j+2].op!=4 ||
           decodeOps[j].x>=states || decodeOps[j+2].x>=states)return false;
        count++;
    }
    return 2*count==states;
}(),"unsupported decode attention");
#endif
#ifdef AIOS_DRAFT
#include "../ane/draft.hpp"
#endif
#ifdef AIOS_COMPANION
#include "../ane/companion.hpp"
#endif
#ifdef AIOS_TILE_METER
#include "../isa/in_request.hpp"
#endif
struct Worker {
#ifdef AIOS_TILE_METER
    TileMeter meter;
#endif
#ifdef AIOS_GATE_FUSION
    Pipe fused;
    bool fuse=false;
#endif
#ifdef AIOS_TEXT
    const qtext::Tokenizer* render=nullptr;
#endif
#ifdef AIOS_SINGLE
    Pipe single,reduceSingle;
    unsigned width=0,singleCalls=0;
#endif
#ifdef AIOS_HALF_CACHE
    static constexpr unsigned cacheBytes=2;
#else
    static constexpr unsigned cacheBytes=4;
#endif
#ifdef AIOS_ONLINE
    Pipe online,onlineMerge;
    unsigned slice=0,onlineCalls=0;
#endif
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
#ifdef AIOS_AHEAD
    unique_ptr<Ahead> ahead;
#endif
    Pipe pickRow;
    Buffer data,error,tape,score,partial,cache[states];
    vector<Pipe> step,pre;
    Pipe append,project,scoreTile,scoreRow,softmax,valueTile,valueRow,combine,pick,feed;
    Pipe shortPV,merge,projectPanel,localNorm,pairedScores,pairedValues;
    Buffer packed,activation;
#ifdef AIOS_OPERANDS
#if !defined(AIOS_STRAIGHT) || !defined(AIOS_SCHEDULED)
#error Direct operands require scheduled straight-line lowering
#endif
#include "operands.inc"
#else
    static constexpr bool directA=false,directW=false;
#endif
    bool projectionsReady() const {
        return (directA || activation) && (directW || packed);
    }
    Pipe arrange,pairProject,blockProject;
#ifdef AIOS_SCHEDULED
#ifdef AIOS_FIXED_SHAPES
    Pipe planned[size(fixedLayout)];
#else
    Pipe planned[3];
#endif
    unsigned layoutCalls[3]={};
#endif
    unsigned factor=2;
#ifdef AIOS_SHARE_PACK
    unsigned packs=0,reused=0;
#endif
#ifdef AIOS_ATTRIBUTION
    string repeat=getenv("AIOS_DUPLICATE")?getenv("AIOS_DUPLICATE"):"none";
    size_t duplicates=0;
#endif
    size_t offsets[size(pp::calls)]={};
#ifdef AIOS_DRAFT
    Draft draft;
    Buffer candidate;
#endif
    unsigned span;
#ifdef AIOS_CHAIN
    bool chain=false;
#else
    static constexpr bool chain=false;
#endif
#ifdef AIOS_STRICT_WINDOW
    unsigned interval=1;
#ifdef AIOS_TAIL_TEST
    bool padShort=false;
#endif
    Buffer staging;
#endif
    size_t bytes=0;

    size_t cacheFootprint(){
        size_t reserved=0;
        for(auto b:cache)reserved+=b.length;
        return reserved;
    }
    Buffer allocate(size_t n) {
        bytes+=n;
        check(n && n<=device.maxBufferLength && bytes<=size_t(10)<<30 &&
              bytes<=device.recommendedMaxWorkingSetSize,"long buffer budget");
        auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
        check(b!=nil,"allocation");
        return b;
    }

#ifdef AIOS_ONLINE
    Worker(unsigned length,const filesystem::path& file,bool tiled):span(length) {
#else
    Worker(unsigned length,const filesystem::path& file):span(length) {
#endif
        device=MTLCreateSystemDefaultDevice();
        queue=[device newCommandQueue];
        check(queue && length<=capacity,"unsupported device or length");
        data=allocate(batch::bytes);
        load(file,static_cast<unsigned char*>(data.contents));
        error=allocate(4);
#ifdef AIOS_DRAFT
        candidate=allocate(4*sizeof(unsigned));
#ifdef AIOS_WIDE
        loadMulti(file.parent_path());
#endif
#endif
        tape=allocate(sizeof(batch::Tape));
#ifdef AIOS_ONLINE
        if(tiled){
            string setting=getenv("AIOS_KV_SLICE")?getenv("AIOS_KV_SLICE"):"512";
            check(setting=="256" || setting=="512" || setting=="1024","KV slice");
            slice=unsigned(stoul(setting));
#ifdef AIOS_SINGLE
            string segment=getenv("AIOS_SEGMENT")?getenv("AIOS_SEGMENT"):"16";
            check(segment=="8" || segment=="16" || segment=="32","segment");
            width=unsigned(stoul(segment));
            size_t step=size_t(heads)*(dim+2)*((span+width-1)/width);
#else
            score=allocate(size_t(heads)*span*4);
#endif
            size_t splits=size_t(heads)*tileRows*(dim+2)*((span+slice-1)/slice);
#ifndef AIOS_SINGLE
            size_t step=size_t(heads)*dim*((span+31)/32);
#endif
            partial=allocate(max(step,splits)*4);
        }else
#endif
        {
            score=allocate(size_t(heads)*tileRows*span*4);
            partial=allocate(size_t(heads)*tileRows*dim*((span+511)/512)*4);
        }
#ifdef AIOS_SINGLE
        check(tiled && width,"single requires tiled execution");
#endif
        for(unsigned j=0;j<states;j++){
#ifdef AIOS_LAYER_CACHE
            unsigned slots=retained[j/2]+spare;
            check(slots<=span,"physical cache extent");
#else
            unsigned slots=span;
#endif
            cache[j]=allocate(size_t(kv)*dim*slots*cacheBytes);
        }
#ifdef AIOS_STRICT_WINDOW
        auto root=file.parent_path();
        string setting=getenv("AIOS_PREFILL_GROUP")?getenv("AIOS_PREFILL_GROUP"):"1";
        check(setting=="1" || setting=="4" || setting=="16","prefill interval");
        interval=unsigned(stoul(setting));
#ifdef AIOS_AHEAD
        check(interval==1 && tiled,"lookahead requires one tile per submit");
        ahead=make_unique<Ahead>(data,root,allocate(4*Ahead::N*Ahead::H),allocate(4*Ahead::N*Ahead::H));
#ifdef AIOS_PAIR_REQUEST
        for(auto& slot:ahead->branch)slot=allocate(4*Ahead::N*Ahead::H);
#endif
#endif
        if(interval>1)staging=allocate(16*span);
        step=archivedGraph(device,root,"step",stepNative,pipelines);
#ifdef AIOS_GATE_FUSION
        fused=strictPipe(device,root,"gateAct",128);
#endif
        pre=archivedGraph(device,root,"pre",preNative,pp::pipelines);
        auto pipe=[&](NSString* name){return strictPipe(device,root,name.UTF8String,256);};
#else
        step=library(device,metalSource,pipelines,needsSimd);
        pre=library(device,pp::metalSource,pp::pipelines,pp::needsSimd);
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        NSError* err=nil;
        auto src=[NSString stringWithUTF8String:windowSource];
        auto lib=[device newLibraryWithSource:[src stringByAppendingString:
                   [NSString stringWithUTF8String:batch::controlSource]] options:options error:&err];
        if(!lib)NSLog(@"%@",err);
        check(lib!=nil,"long Metal library");
        auto pipe=[&](NSString* name)->Pipe {
            auto f=[lib newFunctionWithName:name];
            NSError* e=nil;
            auto p=[device newComputePipelineStateWithFunction:f error:&e];
            if(!p)NSLog(@"%@",e);
            check(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=256,"long pipeline");
            return p;
        };
#endif
#ifdef AIOS_ONLINE
        if(slice){
#ifdef AIOS_SINGLE
            single=strictPipe(device,root,"single"+to_string(width),128);
            reduceSingle=pipe(@"reduceSingle");
#endif
            online=pipe(@"directSplit8x16");
            onlineMerge=pipe(@"onlineMerge");
            fprintf(stderr,"online slice=%u scores=%zu partial=%zu\n",slice,size_t(score.length),size_t(partial.length));
        }
#endif
        pickRow=pipe(@"pickRow");
        localNorm=pipe(@"localNorm");
        // Reserve optional panels only if the whole image fits the budget.
        if(tileRows>64 && span>=tileRows){
            projectPanel=pipe(@"projected");
            size_t space=0;
            for(unsigned j=0;j<size(pp::calls);j++){
                auto a=tileOps[j];
                offsets[j]=space;
                if(a.op==5)space+=size_t(a.x)*a.y*2;
            }
            const size_t extra=directW?0:space;
            if(space && extra<=device.maxBufferLength && extra+bytes<=size_t(10)<<30 &&
               extra+bytes<=device.recommendedMaxWorkingSetSize){
                if constexpr(!directW)packed=allocate(space);
                size_t scratch=0;
                if constexpr(!directA)for(auto a:tileOps)if(a.op==5)scratch=max(scratch,size_t(tileRows)*a.y*4);
                if(scratch+bytes<=size_t(10)<<30 && scratch<=device.maxBufferLength &&
                   scratch+bytes<=device.recommendedMaxWorkingSetSize){
                    if constexpr(!directA)activation=allocate(scratch);
                    string which=getenv("AIOS_TILE")?getenv("AIOS_TILE"):"";
#ifdef AIOS_GROUPED
                    if(which.empty())which="square";
#endif
#ifdef AIOS_FIXED_SHAPES
                    check(which=="square","fixed schedule");
                    for(unsigned i=0;i<size(planned);++i)
                        planned[i]=strictPipe(device,root,"shape"+to_string(i),productThreads);
#else
                    if(which=="tall")blockProject=pipe(@"tallFragments");
                    if(which=="wide")blockProject=pipe(@"wideFragments");
                    if(which=="square"){blockProject=pipe(@"squareFragments");factor=4;}
#ifdef AIOS_SCHEDULED
                    check(which=="square","schedule needs square fallback");
                    planned[0]=blockProject;
                    planned[1]=pipe(@"wideFragments");
                    planned[2]=pipe(@"tallFragments");
#endif
                    if constexpr(!directA && !directW)pairProject=pipe(@"fragmentProduct");
#endif
                    if constexpr(!directA)arrange=pipe(@"activationFragments");
                }
                if constexpr(!directW){
                    auto pack=pipe(projectionsReady()?@"weightFragments":@"panels");
                    auto cmd=[queue commandBuffer];
                    auto e=[cmd computeCommandEncoder];
                    [e setComputePipelineState:pack];
                    for(unsigned j=0;j<size(pp::calls);j++){
                        auto a=tileOps[j];
                        if(a.op!=5)continue;
                        Params z={0,0,0,0,0,0,0,0,a.x,a.y};
                        [e setBuffer:data offset:pp::calls[j].off[1] atIndex:0];
                        [e setBuffer:packed offset:offsets[j] atIndex:4];
                        [e setBytes:&z length:sizeof(z) atIndex:3];
                        [e dispatchThreads:MTLSizeMake(projectionsReady()?a.x*a.y/4:a.x*a.y,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    }
                    [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
                    check(cmd.status==MTLCommandBufferStatusCompleted,"weight staging");
                }
            }
        }
#ifndef AIOS_SINGLE
        if(dim==128 && heads==2*kv){
            pairedScores=pipe(@"pairedScores");pairedValues=pipe(@"pairedValues");
        }
        shortPV=pipe(@"valueShort"); merge=pipe(@"mergeShort");
        append=pipe(@"appendRows"); project=pipe(@"project");
        scoreTile=pipe(@"scores"); scoreRow=pipe(@"dotRow");
        softmax=pipe(@"normalizeRow"); valueTile=pipe(@"values"); valueRow=pipe(@"valueRow");
        combine=pipe(@"combine");
#else
        append=pipe(@"appendRows"); project=pipe(@"project");
#endif
        pick=pipe(@"choose"); feed=pipe(@"feedback");
#ifdef AIOS_REUSE
        recordSpans();
#endif
#ifdef AIOS_JOIN_KV
        joined=pipe(@"joined");
#endif
#ifdef AIOS_GROUPED
        loadGroups(root);
#ifdef AIOS_STATIC_PREFIX
        prefixFile=root/"prefix.bin";
#endif
#if defined(AIOS_LOOKUP) && !defined(AIOS_BAKE)
        lut.loadTables(*this,root);
#endif
#ifdef AIOS_LOSSLESS
        loadDecode(root);
#endif
#endif
        fprintf(stderr,"GPU %s positions=%u allocated=%zu cache=%zu\n",device.name.UTF8String,
                span,bytes,cacheFootprint());
    }

#ifdef AIOS_STRAIGHT
#include "../isa/straight.hpp"
#ifdef AIOS_GROUPED
#include "../isa/grouped.hpp"
#ifdef AIOS_LOSSLESS
#include "../isa/lossless.hpp"
#endif
#endif
#else
    void encode(Encoder e,unsigned start,unsigned rows,bool select,bool tiled,unsigned valid=tileRows,bool cut=false) {
        const bool block=rows==tileRows;
        const unsigned n=start+rows;
#ifdef AIOS_GAP_EARLY_PAIR
        constexpr unsigned pairStart=32; // Diagnostic build only.
#else
        constexpr unsigned pairStart=512;
#endif
        const bool shortPVMode=tileRows>64 && tiled && !block && n>=pairStart;
        const unsigned parts=shortPVMode?(n+31)/32:(n+511)/512;
        check(n<=span && (block?start%tileRows==0:rows==1),"cursor");
        auto program=block?pp::calls:calls;
        auto actions=block?tileOps:decodeOps;
        const auto& pipes=block?pre:step;
        Params z={heads,kv,dim,span,start,rows,n,parts,0,0};
        auto set=[&](unsigned index,Buffer b,size_t off=0){[e setBuffer:b offset:off atIndex:index];};
#ifdef AIOS_ATTRIBUTION
        bool duplicate=false;
#endif
        auto launch=[&](Pipe p,unsigned grid,unsigned group=128){
            [e setComputePipelineState:p];
            [e dispatchThreads:MTLSizeMake(grid,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
#ifdef AIOS_ATTRIBUTION
            // Replay only disjoint input/output programs. No append, softmax or feedback.
            unsigned extra=duplicate;
            if(p==arrange && (repeat=="packing" || repeat=="both"))extra=4;
            if((p==blockProject || p==pairProject) && (repeat=="product" || repeat=="both"))extra=1;
            for(unsigned r=0;r<extra;r++){
                [e dispatchThreads:MTLSizeMake(grid,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
                duplicates++;
            }
#endif
        };
        set(5,error);
        // The only persistent effects are the validated cache appends.
        // No logits or later pure results escape an intermediate tile.
        unsigned end=block?size(pp::calls):size(calls);
        if(!select && tiled && tileRows>64)while(end && actions[end-1].op!=1)--end;
#ifdef AIOS_STRICT_WINDOW
        if(cut){check(!block && !select,"invalid cut");end=blockEnd;}
#endif
        for(unsigned j=0;j<end;j++) {
            auto h=program[j];
            auto a=actions[j];
#ifdef AIOS_ATTRIBUTION
            bool linear=a.op==5 || (!a.op && (block?preNative:stepNative)[h.kernel]);
            duplicate=(repeat=="linear" && linear) || (repeat=="score" && a.op==2)
                       || (repeat=="value" && a.op==4);
#ifdef AIOS_DECODE_PROFILE
            if(block)duplicate=false;
#endif
#endif
            if(!a.op || (a.op==5 && !tiled)){
                auto p=pipes[h.kernel];
                for(unsigned k=0;k<h.count;k++)set(k,data,h.off[k]);
                set(4,data,h.off[4]);
                launch(p,h.threads,min<NSUInteger>(128,p.maxTotalThreadsPerThreadgroup));
                continue;
            }
#ifdef AIOS_ONLINE
#ifdef AIOS_SINGLE
            if(!block && a.op==2){
                Params u=z;
                u.parts=(n+width-1)/width;
                // Only the second dispatch writes to the graph arena. Query
                // and scale have both been consumed before that write.
                set(0,data,h.off[0]);set(1,cache[a.x]);set(2,cache[actions[j+2].x]);
                set(4,partial);set(6,data,program[j+1].off[1]);
                [e setBytes:&u length:sizeof(u) atIndex:3];
                launch(single,kv*u.parts*32);
                set(0,partial);set(4,data,program[j+2].off[4]);
                launch(reduceSingle,heads*32*32);
                singleCalls++;
                j+=2;
                continue;
            }
#endif
            if(block && online && a.op==2){
                check(j+2<end,"attention split by cut");
                const auto& norm=program[j+1];
                const auto& value=program[j+2];
                Params u=z;
                u.m=slice;
                u.parts=(n+slice-1)/slice;
                [e setBytes:&u length:sizeof(u) atIndex:3];
                set(0,data,h.off[0]);set(1,cache[a.x]);set(2,cache[actions[j+2].x]);
                set(4,partial);set(6,data,norm.off[1]);
                launch(online,heads*(rows/8)*32*u.parts,32);
                set(0,partial);set(4,data,value.off[4]);
                launch(onlineMerge,heads*rows*dim/4);
                onlineCalls++;
                j+=2;
                continue;
            }
#endif
            z.m=a.x;z.w=a.y;
            [e setBytes:&z length:sizeof(z) atIndex:3];
            switch(a.op){
                case 1:
                    set(0,data,h.off[1]);set(4,cache[a.x]);
                    launch(append,kv*rows*dim);
                    break;
                case 2:
                    set(0,data,h.off[0]);set(1,cache[a.x]);set(4,score);
                    if(block) launch(scoreTile,heads*(rows/16)*(n/16)*32);
                    else if(shortPVMode && pairedScores)launch(pairedScores,kv*n*32);
                    else launch(scoreRow,heads*n*32);
                    break;
                case 3:
                    set(1,data,h.off[1]);set(4,score);
                    launch(tiled && tileRows>64 && block && n<=4096?localNorm:softmax,heads*rows*256,256);
                    break;
                case 4:
                    set(0,score);set(1,cache[a.x]);set(4,partial);
                    if(block) launch(valueTile,heads*(rows/16)*(dim/16)*parts*32);
                    else if(shortPVMode && pairedValues)launch(pairedValues,kv*parts*32);
                    else launch(shortPVMode?shortPV:valueRow,heads*dim*parts);
                    set(0,partial);set(4,data,h.off[4]);
                    if(shortPVMode)launch(merge,heads*dim*32);
                    else launch(combine,heads*rows*dim);
                    break;
                case 5:
                    set(0,data,h.off[0]);set(1,data,h.off[1]);set(4,data,h.off[4]);
                    if(packed && a.y%32==0){
                        set(1,packed,offsets[j]);
                        if(activation){
#ifdef AIOS_SHARE_PACK
                            // Every encode starts at call zero, even for a partial tile.
                            if(packSource[j]!=int(j)){
                                reused++;
                            }else{
                                packs++;
                                set(4,activation);
                                launch(arrange,rows*a.y/4);
                            }
#else
                            set(4,activation);
                            launch(arrange,rows*a.y/4);
#endif
                            set(0,activation);set(4,data,h.off[4]);
                            if(blockProject && a.x%32==0)
#ifdef AIOS_SCHEDULED
                            {
                                unsigned layout=projectionLayout[j];
                                launch(planned[layout],(rows/16)*(a.x/16)*32/(layout?2:4));
                                layoutCalls[layout]++;
                            }
#else
                                launch(blockProject,(rows/16)*(a.x/16)*32/factor);
#endif
                            else launch(pairProject,(rows/16)*(a.x/16)*32);
                        }else launch(projectPanel,(rows/16)*(a.x/16)*32);
                    }else launch(project,(rows/16)*(a.x/16)*32);
                    break;
                case 6:
                    check(block && valid && valid<=tileRows && h.n==a.x,"tail selection");
                    set(0,data,h.off[0]+size_t(valid-1)*h.n*4);set(4,data,h.off[4]);
                    launch(pickRow,h.n);
                    break;
                default: throw runtime_error("unknown action");
            }
        }
#ifdef AIOS_ATTRIBUTION
        duplicate=false;
#endif
        if(select) {
            set(0,data,(block?pp::outputs:outputs)[0].off);set(1,tape);set(2,error);
            launch(pick,256,256);
        }
    }

#endif
#ifdef AIOS_STRICT_WINDOW
    // Expose only the first residual block. One submission for all positions.
    void blockRows(const vector<unsigned>& prompt){
        size_t n=prompt.size();
        check(n && n<=64 && n<=span,"block limit");
        auto last=calls[blockEnd-1];
        size_t bytes=size_t(last.n)*4;
        check(bytes && bytes<=1<<20 && last.off[4]+bytes<=data.length,"block extent");
        auto rows=[device newBufferWithLength:n*bytes options:MTLResourceStorageModeShared];
        check(rows,"diagnostic buffer");
        *static_cast<unsigned*>(error.contents)=0;
        auto cmd=[queue commandBuffer];
        for(unsigned pos=0;pos<n;++pos){
            auto e=[cmd computeCommandEncoder];
            unsigned next[2]={pos,pos};
            [e setComputePipelineState:feed];
            [e setBytes:prompt.data() length:4*n atIndex:0];
            [e setBuffer:data offset:inputs[0].off atIndex:1];
            [e setBuffer:data offset:inputs[1].off atIndex:2];
            [e setBytes:next length:sizeof(next) atIndex:3];
            [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            encode(e,pos,1,false,false,1,true);
            [e endEncoding];
            auto copy=[cmd blitCommandEncoder];
            [copy copyFromBuffer:data sourceOffset:last.off[4] toBuffer:rows destinationOffset:pos*bytes size:bytes];
            [copy endEncoding];
        }
        [cmd commit];[cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(error.contents),"block");
        check(fwrite(rows.contents,bytes,n,stdout)==n,"block output");
        fprintf(stderr,"block positions=%zu calls=%u submissions=1\n",n,blockEnd);
    }
#endif
#ifdef AIOS_WIDE
#include "../ane/four.inc"
#endif
#ifdef AIOS_CHECK_CACHE
    // Diagnostic only. The completed encoder has released these shared buffers.
    // Exclude stale capacity and speculative padding beyond the causal cursor.
    void checkCache(unsigned valid) {
        if(!getenv("AIOS_CHECK_CACHE"))return;
        static_assert(cacheBytes==4);
        check(valid && valid<=span,"audit cursor");
        CC_SHA256_CTX hash;
        CC_SHA256_Init(&hash);
        for(auto b:cache){
            check(b.length==size_t(kv)*span*dim*4,"audit extent");
            auto x=static_cast<const float*>(b.contents);
            for(unsigned h=0;h<kv;h++)
                CC_SHA256_Update(&hash,x+size_t(h)*span*dim,CC_LONG(valid*dim*4));
        }
        unsigned char digest[32];
        CC_SHA256_Final(digest,&hash);
        fprintf(stderr,"active_kv %u %zu ",valid,size_t(states)*kv*valid*dim*4);
        for(auto v:digest)fprintf(stderr,"%02x",unsigned(v));
        fprintf(stderr,"\n");
    }
#endif
    void run(const vector<unsigned>& prompt,unsigned count,bool scores,bool tiled) {
        unsigned n=prompt.size(),submits=0;
#ifdef AIOS_SCHEDULED
        for(auto& n:layoutCalls)n=0;
#endif
#ifdef AIOS_ONLINE
        onlineCalls=0;
#ifdef AIOS_SINGLE
        singleCalls=0;
#endif
#endif
#ifdef AIOS_SHARE_PACK
        packs=reused=0;
#endif
#ifdef AIOS_ATTRIBUTION
        duplicates=0;
#endif
        auto m=static_cast<unsigned char*>(data.contents);
        auto t=static_cast<batch::Tape*>(tape.contents);
        *t={}; t->limit=count; t->vocabSize=batch::vocab;
        *static_cast<unsigned*>(error.contents)=0;
#ifdef AIOS_TILE_METER
        meter.start(device,n,interval);
#endif
        double gpu=0;
#ifdef AIOS_ENCODE_CLOCK
        batch::Clock::time_point encoding;
        double encoded=0;
        auto beginEncoder=[&](id<MTLCommandBuffer> cmd){
            encoding=batch::Clock::now();
#ifdef AIOS_TILE_METER
            return meter.open(cmd);
#else
            return [cmd computeCommandEncoder];
#endif
        };
        auto endEncoder=[&](Encoder e){
            [e endEncoding];
            encoded+=batch::ms(encoding,batch::Clock::now());
        };
#endif
        auto finish=[&](id<MTLCommandBuffer> cmd,Encoder e) {
#ifdef AIOS_ENCODE_CLOCK
#ifdef AIOS_TILE_METER
            endEncoder(meter.current ?: e);
#else
            endEncoder(e);
#endif
#else
            [e endEncoding];
#endif
#ifdef AIOS_AHEAD
            [cmd commit];ahead->finish(cmd,prompt);submits++;
#else
#ifdef AIOS_COMPANION
            [cmd commit];
            if(companion->armed){
                companion->run(cmd);
                [cmd waitUntilCompleted];
                double overlap=max(0.,min(companion->end,cmd.GPUEndTime)-max(companion->begin,cmd.GPUStartTime));
                fprintf(stderr,"companion %u %u %.7f %.7f %.7f\n",companion->ticket,companion->route,
                        1000*(companion->end-companion->begin),1000*overlap,1000*(cmd.GPUEndTime-cmd.GPUStartTime));
            }else [cmd waitUntilCompleted];
            submits++;
#else
            [cmd commit];[cmd waitUntilCompleted];submits++;
#endif
#endif
            if(cmd.status!=MTLCommandBufferStatusCompleted)NSLog(@"%@",cmd.error);
            check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(error.contents),
                  "Metal execution");
            gpu+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
#ifdef AIOS_TILE_METER
            meter.complete(1000*(cmd.GPUEndTime-cmd.GPUStartTime));
#endif
        };
#ifdef AIOS_LEARNED
        const float* draftState=nullptr;
        unsigned testStop=batch::vocab;
        if(const char* v=getenv("AIOS_TEST_STOP")){
            auto stop=stoul(v);
            check(stop<batch::vocab,"stop token");
            testStop=unsigned(stop);
        }
        auto truncateEOS=[&](){
            // Only committed target tokens count. Never inspect rejected guesses.
            for(unsigned q=0;q<t->count;q++){
                unsigned id=t->output[q];
                if(id==151645 || id==151643 || id==testStop){
                    count=t->limit=t->count=q+1;
                    break;
                }
            }
        };
#endif
        auto dump=[&](IO row) {
#ifdef AIOS_LEARNED
            const auto& head=row.off==pp::outputs[0].off?pp::calls[size(pp::calls)-1]:calls[size(calls)-1];
            check(head.off[4]==row.off && head.n==batch::vocab,"head layout");
            draftState=reinterpret_cast<const float*>(m+head.off[0]);
#endif
#ifdef AIOS_TEACHER
            check(scores && t->count>0,"teacher state");
            const auto& head=row.off==pp::outputs[0].off?pp::calls[size(pp::calls)-1]:calls[size(calls)-1];
            check(head.off[4]==row.off && head.n==batch::vocab,"head layout");
            check(fwrite(t->output+t->count-1,4,1,stdout)==1 &&
                  fwrite(m+head.off[0],4,1024,stdout)==1024,"teacher output");
#else
            if(scores)check(fwrite(m+row.off,1,row.n,stdout)==row.n,"score output");
#endif
        };
        auto feedback=[&](Encoder e,unsigned j){
            unsigned next[2]={j-1,n+j-1};
            [e setComputePipelineState:feed];
            [e setBuffer:tape offset:offsetof(batch::Tape,output) atIndex:0];
            [e setBuffer:data offset:inputs[0].off atIndex:1];
            [e setBuffer:data offset:inputs[1].off atIndex:2];
            [e setBytes:next length:sizeof(next) atIndex:3];
            [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            encode(e,n+j-1,1,true,tiled);
        };
        auto start=batch::Clock::now();
#ifdef AIOS_STATIC_PREFIX
        unsigned promptStart=resumePrefix(prompt,tiled);
#else
        constexpr unsigned promptStart=0;
#endif
#ifdef AIOS_STRICT_WINDOW
        if(interval>1){
            // Stage each input position once. Blit only when its preceding
            // use of the graph arena has completed in command order.
            auto x=static_cast<int64_t*>(staging.contents);
            unsigned padded=n;
            if(tiled && hasTail && n%tileRows>=32)padded=(n/tileRows+1)*tileRows;
            check(padded<=span,"staged extent");
            for(unsigned i=0;i<padded;i++){
                x[i]=i<n?prompt[i]:0;
                x[span+i]=i;
            }
            for(unsigned pos=0;pos<n;) @autoreleasepool {
                auto cmd=[queue commandBuffer];
                for(unsigned j=0;j<interval && pos<n;++j){
                    bool pad=tiled && hasTail && n-pos>=32;
                    unsigned rows=(n-pos>=tileRows || pad)?tileRows:1;
                    unsigned valid=min(n-pos,rows);
                    auto io=rows==tileRows?pp::inputs:inputs;
                    auto copy=[cmd blitCommandEncoder];
                    check(copy && pos+rows<=padded,"staged input");
                    for(unsigned k=0;k<2;k++){
                        check(io[k].n==8*rows,"prompt input ABI");
                        [copy copyFromBuffer:staging sourceOffset:8*(k*span+pos)
                                    toBuffer:data destinationOffset:io[k].off size:8*rows];
                    }
                    [copy endEncoding];
#ifdef AIOS_ENCODE_CLOCK
                    auto e=beginEncoder(cmd);
#else
                    auto e=[cmd computeCommandEncoder];
#endif
                    check(e,"prefill encoder");
                    encode(e,pos,rows,pos+valid==n,tiled,valid);
                    pos+=valid;
                    // No CPU observation of the first token on this path.
                    // The final tile and every feedback step share its encoder.
                    if(chain && pos==n)
                        for(unsigned step=1;step<count;step++)feedback(e,step);
                    if(pos==n || j+1==interval)finish(cmd,e);
#ifdef AIOS_ENCODE_CLOCK
                    else endEncoder(e);
#else
                    else [e endEncoding];
#endif
                    if(pos==n)dump((rows==tileRows?pp::outputs:outputs)[0]);
                }
            }
        }else
#endif
        for(unsigned pos=promptStart;pos<n;) @autoreleasepool {
            // For a sufficiently long tail, pad the last causal tile and
            // select the last real row. Every padded slot is overwritten
            // before it can be read as a valid position by later steps.
#ifdef AIOS_GROUPED
            if(tiled && n-pos<tileRows && tailMode){
                unsigned left=n-pos;
                if(left<32 && submitTail && left>1){
                    auto cmd=[queue commandBuffer];
                    auto e=beginEncoder(cmd);
                    encodeTail(e,prompt,pos);
                    finish(cmd,e);
                    pos=n;
                    dump(outputs[0]);
                    continue;
                }
                if(left<32 && tailMode!=32){
                    unsigned take=min(groupWidth,left);
                    // Avoid a singleton tail when an extra row fits.
                    if(groupWidth==4 && left==5)take=5;
                    if(take>1){
                        for(unsigned r=0;r<take;r++){
                            auto row=m+r*stride;
                            *reinterpret_cast<int64_t*>(row+inputs[0].off)=prompt[pos+r];
                            *reinterpret_cast<int64_t*>(row+inputs[1].off)=pos+r;
                        }
                        auto cmd=[queue commandBuffer];
                        auto e=beginEncoder(cmd);
                        group(e,pos,take,true,true,left==take);
                        finish(cmd,e);
                        pos+=take;
                        if(pos==n)dump(outputs[0]);
                        continue;
                    }
                }else if(tailMode>=16 && left<=128){
                    unsigned rows=left<=32?32:left<=64?64:128;
                    for(unsigned r=0;r<rows;r++){
                        reinterpret_cast<int64_t*>(m+pp::inputs[0].off)[r]=r<left?prompt[pos+r]:0;
                        reinterpret_cast<int64_t*>(m+pp::inputs[1].off)[r]=pos+r;
                    }
                    auto cmd=[queue commandBuffer];
                    auto e=beginEncoder(cmd);
                    miniTile(e,pos,rows,left);
                    finish(cmd,e);
                    pos+=left;
                    dump(pp::outputs[0]);
                    continue;
                }
            }
#endif
            bool pad=tiled && hasTail && n-pos>=32;
#ifdef AIOS_TAIL_TEST
            pad|=padShort && tiled && hasTail && n<32 && span>=tileRows;
#endif
            unsigned rows=n-pos>=tileRows || pad?tileRows:1;
            unsigned valid=min(rows,n-pos);
            auto io=rows==tileRows?pp::inputs:inputs;
            for(unsigned k=0;k<rows;k++){
                reinterpret_cast<int64_t*>(m+io[0].off)[k]=k<valid?prompt[pos+k]:0;
                reinterpret_cast<int64_t*>(m+io[1].off)[k]=pos+k;
            }
            auto cmd=[queue commandBuffer];
#ifdef AIOS_ENCODE_CLOCK
            auto e=beginEncoder(cmd);
#else
            auto e=[cmd computeCommandEncoder];
#endif
            encode(e,pos,rows,pos+valid==n,tiled,valid);
#ifdef AIOS_AHEAD
            ahead->next=pos+tileRows;
#endif
            finish(cmd,e);
            pos+=valid;
            if(pos==n)dump((rows==tileRows?pp::outputs:outputs)[0]);
            if(pos%4096==0)fprintf(stderr,"prefilled %u wall_ms=%.3f gpu_ms=%.3f\n",
                                    pos,batch::ms(start,batch::Clock::now()),gpu);
        }
        auto first=batch::Clock::now();
        auto firstGpu=gpu;
#ifdef AIOS_ENCODE_CLOCK
        auto firstEncoded=encoded;
#endif
        check(t->count==(chain?count:1u),"first selection");
#ifdef AIOS_CHECK_CACHE
        if(!chain)checkCache(n);
#endif
#ifdef AIOS_LEARNED
        check(draftState,"no prefill state");
        truncateEOS();
#endif
#ifdef AIOS_COMPANION
        companion->armed=true;
#endif
#ifdef AIOS_DRAFT
#include "../ane/verify.inc"
#endif
        // The score diagnostic synchronizes per row. Ordinary generation
        // feeds back every remaining token in one command buffer.
#ifdef AIOS_DRAFT
        for(unsigned j=t->count;j<count;) @autoreleasepool {
#else
        for(unsigned j=chain?count:1u;j<count;) @autoreleasepool {
#endif
            auto cmd=[queue commandBuffer];
#ifdef AIOS_ENCODE_CLOCK
            auto e=beginEncoder(cmd);
#else
            auto e=[cmd computeCommandEncoder];
#endif
            do {
                feedback(e,j);
                j++;
            } while(!scores && j<count);
            finish(cmd,e);
            dump(outputs[0]);
        }
#ifdef AIOS_LEARNED
        truncateEOS();
#endif
        double total=batch::ms(start,batch::Clock::now());
        check(t->count==count,"output count");
#ifdef AIOS_CHECK_CACHE
        checkCache(n+count-1);
#endif
#ifdef AIOS_AHEAD
        ahead->report();
#endif
#ifdef AIOS_ENCODE_CLOCK
#ifdef AIOS_TILE_METER
        meter.report();
#endif
        fprintf(stderr,"encoding %.6f %.6f\n",firstEncoded,encoded-firstEncoded);
#endif
#ifdef AIOS_SCHEDULED
        fprintf(stderr,"schedule %u %u %u\n",layoutCalls[0],layoutCalls[1],layoutCalls[2]);
#endif
#ifdef AIOS_ONLINE
        fprintf(stderr,"online calls=%u\n",onlineCalls);
#ifdef AIOS_SINGLE
        fprintf(stderr,"single width=%u bytes=%u calls=%u\n",width,cacheBytes,singleCalls);
#endif
#endif
#ifdef AIOS_SHARE_PACK
        fprintf(stderr,"packing issued=%u reused=%u\n",packs,reused);
#endif
#ifdef AIOS_ATTRIBUTION
        fprintf(stderr,"profile %s duplicates=%zu\n",repeat.c_str(),duplicates);
#endif
#ifdef AIOS_TEXT
        if(render){
            const auto text=render->decode(vector<unsigned>(t->output,t->output+count));
            check(fwrite(text.data(),1,text.size(),stdout)==text.size(),"text output");
            puts("");
            return;
        }
#endif
#ifdef AIOS_DUAL
        // This worker hands the first token to a separate two-stream loop.
        if(count==1)return;
#endif
        if(!scores){
            printf("%u %u %u %.6f %.6f %.6f %.6f",n,count,submits,chain?0.:batch::ms(start,first),total,
                   chain?0.:firstGpu,gpu);
            for(unsigned i=0;i<count;i++)printf(" %u",t->output[i]);
            puts("");
        }
        fflush(stdout);
    }
};

#ifdef AIOS_TEXT
#include "../isa/text_main.hpp"
#endif

int main(int argc,char** argv) {
    @autoreleasepool {try {
#ifdef AIOS_TEXT
        if(!getenv("AIOS_TILE"))setenv("AIOS_TILE","square",1);
        if(filesystem::path(argv[0]).filename()!="window")return textMain(argc,argv);
#endif
        check(argc==2,"expected mode");
        string mode=argv[1];
#ifdef AIOS_DRAFT
        bool placement=mode=="place";
        if(placement){
            check(freopen((filesystem::canonical(argv[0]).parent_path()/"sample.bin").c_str(),"rb",stdin),"fixture");
            mode="generate";
        }
#endif
        bool scores=mode=="scores"||mode=="baseline-scores";
        bool cut=false;
#ifdef AIOS_STRICT_WINDOW
        cut=mode=="block";
#endif
#ifdef AIOS_CHAIN
        if(mode=="chain"){
            check(!setenv("AIOS_PREFILL_GROUP","16",1) && !setenv("AIOS_TAIL","legacy",1),"chain setup");
        }else
#endif
        check(cut || scores || mode=="generate" || mode=="baseline","unknown mode");
        unique_ptr<Worker> w;
        unsigned jobs=0;
        while(true) @autoreleasepool {
            unsigned header[2];
            size_t got=fread(header,1,sizeof(header),stdin);
            if(!got && feof(stdin))break;
            check(got==sizeof(header) && jobs<64,"header or request count");
            auto n=header[0],count=header[1];
            check(n && n<=32768 && count && count<=64 && n+count-1<=capacity,"request bounds");
            if(cut)check(n<=64 && count==1,"block input");
#ifdef AIOS_GATE_FUSION
            unsigned fuse;
            check(fread(&fuse,4,1,stdin)==1 && fuse<=1,"fusion header");
#endif
#ifdef AIOS_AHEAD
            // Only this diagnostic binary takes a signed tile count after the header.
            int32_t route;
            check(getenv("WITH_ANE") && string(getenv("WITH_ANE"))=="1","WITH_ANE=1 required");
#ifdef AIOS_PAIR_REQUEST
            check(fread(&route,4,1,stdin)==1 && (route==0 || route==15 || route==16) &&
                  n==4*Ahead::N && count>=2 && jobs+2<=64,"pair extent");
#else
            check(fread(&route,4,1,stdin)==1 && (route==0 || route==4 || route==8 || route==15 ||
                  route==-4 || route==-8 || route==-15),"invalid ANE route");
#endif
            check(mode=="scores" || mode=="generate","lookahead mode");
#endif
#ifdef AIOS_DRAFT
            unsigned route;
            check(mode=="generate" && fread(&route,4,1,stdin)==1 && route<=Draft::limit,"draft header");
#endif
            vector<unsigned> prompt(n);
            check(fread(prompt.data(),4,n,stdin)==n,"short prompt");
            for(auto id:prompt)check(id<batch::vocab,"token range");
#ifdef AIOS_PAIR_REQUEST
            vector<unsigned> second(n);
            check(fread(second.data(),4,n,stdin)==n,"short second prompt");
            for(auto id:second)check(id<batch::vocab,"second token range");
#endif
            // Only the active prefix can be read, and each request overwrites it.
            unsigned need=n+count-1;
            if(hasTail && !mode.starts_with("baseline") && n%tileRows>=32)
                need=max(need,(n/tileRows+1)*tileRows);
#ifdef AIOS_GROUPED
            if(n%tileRows && n%tileRows<32 && getenv("AIOS_TAIL") && string(getenv("AIOS_TAIL"))=="tile")
                need=max(need,(n/tileRows+1)*tileRows);
#endif
            if(w && w->span<need)w.reset();
            if(!w)
#ifdef AIOS_ONLINE
                w=make_unique<Worker>(need,filesystem::canonical(argv[0]).parent_path()/"data.bin",!mode.starts_with("baseline"));
#else
                w=make_unique<Worker>(need,filesystem::canonical(argv[0]).parent_path()/"data.bin");
#endif
#ifdef AIOS_GATE_FUSION
            w->fuse=fuse;
#endif
#ifdef AIOS_DRAFT
            w->draft.setup(filesystem::canonical(argv[0]).parent_path(),route);
#endif
#ifdef AIOS_STRICT_WINDOW
#ifdef AIOS_AHEAD
#ifdef AIOS_PAIR_REQUEST
            auto& plan=*w->ahead;
            check(!plan.prepared && !plan.pending && !plan.consumed,"stale branch");
            plan.reset(0);
            if(route==16)plan.pending=&second;
            w->run(prompt,count,scores,true);
            check(!plan.pending,"missing branch preparation");
            plan.reset(route==15?15:0);
            plan.prepared=route==16;
            plan.read=0;
            w->run(second,count,scores,true);
            check(!plan.consumed && plan.read==(route==16?3:0),"branch coverage");
            plan.prepared=false;
            jobs+=2;
            continue;
#else
            w->ahead->reset(route);
#endif
#endif
#ifdef AIOS_CHAIN
            w->chain=mode=="chain";
#endif
            if(cut)w->blockRows(prompt);
            else
#endif
            w->run(prompt,count,scores,!mode.starts_with("baseline"));
            jobs++;
#ifdef AIOS_DRAFT
            if(placement){puts("draft PASS");break;}
#endif
#if defined(AIOS_AHEAD) && defined(AIOS_AHEAD_ONCE)
            break; // Instruments can keep the routed input pipe open after the last request.
#endif
        }
        check(jobs && !ferror(stdin),"missing input");
        return 0;
    } catch(const exception& e) {
        fprintf(stderr,"%s\n",e.what());return 1;
    }}
}
