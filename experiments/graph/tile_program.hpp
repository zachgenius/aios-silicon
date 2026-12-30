// Width and bindings are generated for this exact graph at compile time.
namespace tile {
struct TileCall {
    unsigned index;
    int kernel;
    unsigned threads,privateMask;
    size_t off[5];
};
#include "tile.inc"
#ifdef AIOS_TILE_FULL_BANKS
constexpr unsigned banks=width+1,finishThreads=stride/16;
#endif
static_assert(size(code)+2<=8192 && (width==2 || width==4));
constexpr size_t allocation=max(arena,weights+workspace);
#ifdef AIOS_VERIFY
static_assert((width==2 || width==4) && banks==width+2);
constexpr unsigned length=size(code)+4;
struct Offer { unsigned guess[64],path[64],pick[4],latest,take,causal,issued[192]; };
static_assert(sizeof(Offer)==offerWords*4);
#else
static_assert(banks==2 || banks==width+1);
constexpr unsigned length=size(code)+2;
#endif
static_assert(length<=8192);

#ifdef AIOS_PAIR_COST
#include "pair_probe.hpp"
#endif

struct Program {
    vector<Pipe> pipes;
    id<MTLIndirectCommandBuffer> icb;
    Program(id<MTLDevice> device,MTLIndirectCommandBufferDescriptor* desc,
            const filesystem::path& root,const vector<Pipe>& scalar,Buffer data,Buffer state,
            Buffer tape,Buffer ranges,Buffer status,size_t input,Buffer offer=nil,unsigned bank=0
#ifdef AIOS_PAIR_COST
            ,probe::Recorder* recorder=nullptr,unsigned mode=probe::Stock,const vector<Pipe>* reuse=nullptr
#endif
            ){
#ifdef AIOS_PAIR_COST
        const unsigned length=probe::sizeOf(mode);
        if(reuse)pipes=*reuse;
        else
#endif
        for(unsigned j=0;j<nPipes;j++)
            pipes.push_back(strictPipe(device,root,"tile"+to_string(j),128,true));
        icb=[device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:length options:0];
        check(icb,"grouped indirect program");
        unsigned cursor=0;
        auto command=[&](Pipe pipe){
            auto c=[icb indirectComputeCommandAtIndex:cursor++];
            check(c && pipe.supportIndirectCommandBuffers,"grouped pipeline");
            [c setComputePipelineState:pipe];
            [c setBarrier];
            [c setKernelBuffer:status offset:0 atIndex:5];
            return c;
        };
        auto dispatch=[](id<MTLIndirectComputeCommand> c,unsigned n){
            [c concurrentDispatchThreads:MTLSizeMake(n,1,1)
                threadsPerThreadgroup:MTLSizeMake(min(128u,n),1,1)];
        };
        auto first=command(pipes.at(setup));
        [first setKernelBuffer:tape offset:0 atIndex:0];
        [first setKernelBuffer:data offset:tokenOffset atIndex:1];
#ifdef AIOS_VERIFY
        check(offer && bank<2,"verification bank");
        [first setKernelBuffer:offer offset:0 atIndex:2];
#endif
        dispatch(first,width);
        auto tensor=[&](const TileCall& row){
            check(row.index<size(calls),"operator index");
#ifndef AIOS_VERIFY
            check(keepPrompt[row.index],"prompt operator");
#endif
            auto& h=calls[row.index];
            auto c=command(row.kernel<0?scalar.at(h.kernel):pipes.at(row.kernel));
            for(unsigned j=0;j<5;j++){
                if(j>=h.count && j!=4)continue;
                Buffer b=(row.privateMask&(1u<<j))?state:data;
                size_t off=row.off[j]+((row.privateMask&(1u<<j))?bank*stride:0);
                check(off<b.length,"binding offset");
                [c setKernelBuffer:b offset:off atIndex:j];
            }
            dispatch(c,row.kernel<0?h.threads:row.threads);
        };
        for(auto& row:code){
#ifdef AIOS_PAIR_COST
            if(mode>=probe::Capture){
                recorder->encode(mode,row,data,tape,command,dispatch,[&]{tensor(row);});
                continue;
            }
#endif
            tensor(row);
        }
#ifdef AIOS_PAIR_COST
        if(mode>=probe::Capture)
            recorder->transfer(mode==probe::Capture,false,state,(bank+1)*stride,
                               2*probe::inputBytes,2*stride,tape,command,dispatch);
#endif
#ifdef AIOS_VERIFY
        check(pipes.at(chooseRows).maxTotalThreadsPerThreadgroup>=256,"greedy group size");
        auto choose=command(pipes.at(chooseRows));
        [choose setKernelBuffer:data offset:scoreOffset atIndex:0];
        [choose setKernelBuffer:tape offset:0 atIndex:1];
        [choose setKernelBuffer:offer offset:0 atIndex:2];
        [choose concurrentDispatchThreadgroups:MTLSizeMake(width,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
#ifdef AIOS_PAIR_COST
        auto commit=command(mode>=probe::Capture?recorder->commit:pipes.at(commitRows));
#else
        auto commit=command(pipes.at(commitRows));
#endif
        [commit setKernelBuffer:tape offset:0 atIndex:0];
        [commit setKernelBuffer:offer offset:0 atIndex:1];
        [commit setKernelBuffer:ranges offset:0 atIndex:2];
        [commit setKernelBuffer:data offset:input atIndex:3];
        dispatch(commit,1);
        auto last=command(pipes.at(recover));
        [last setKernelBuffer:state offset:0 atIndex:0];
        [last setKernelBuffer:offer offset:0 atIndex:1];
        [last setKernelBuffer:tape offset:0 atIndex:2];
        [last setKernelBuffer:data offset:scoreOffset atIndex:3];
        [last setKernelBuffer:data offset:scores.off atIndex:4];
        dispatch(last,max(stride,scores.n)/16);
#else
        auto last=command(pipes.at(finish));
        [last setKernelBuffer:tape offset:0 atIndex:0];
        [last setKernelBuffer:ranges offset:0 atIndex:1];
        [last setKernelBuffer:data offset:input atIndex:2];
        [last setKernelBuffer:state offset:0 atIndex:3];
        dispatch(last,finishThreads);
#endif
        check(cursor==length,"grouped command length");
        fprintf(stderr,"width=%u commands_per_tile=%u data_bytes=%zu state_bytes=%zu\n",
                width,cursor,data.length,state.length);
    }
};
}
