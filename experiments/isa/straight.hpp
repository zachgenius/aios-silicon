// Inside Worker. The generated include contains only direct calls and request boundaries.
#ifdef AIOS_JOIN_KV
Pipe joined;
#endif
#ifdef AIOS_REUSE
id<MTLIndirectCommandBuffer> recorded;
void recordSpans(){
    auto desc=[MTLIndirectCommandBufferDescriptor new];
    desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
    desc.inheritBuffers=NO;
    desc.inheritPipelineState=NO;
    desc.maxKernelBufferBindCount=6;
    recorded=[device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:size(calls) options:0];
    check(recorded,"indirect buffer");
    unsigned count=0;
    for(unsigned j=0;j<size(calls);j++){
        if(decodeOps[j].op)continue;
        auto h=calls[j];
        auto c=[recorded indirectComputeCommandAtIndex:j];
        Pipe p=step[h.kernel];
        check(c && p.supportIndirectCommandBuffers,"replay pipeline");
        [c setComputePipelineState:p];
        [c setBarrier];
        for(unsigned i=0;i<h.count;i++)[c setKernelBuffer:data offset:h.off[i] atIndex:i];
        [c setKernelBuffer:data offset:h.off[4] atIndex:4];
        [c setKernelBuffer:error offset:0 atIndex:5];
        [c concurrentDispatchThreads:MTLSizeMake(h.threads,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        count++;
    }
    fprintf(stderr,"reusable commands=%u\n",count);
}
#endif
#ifdef AIOS_LONG_SCHEDULE
Pipe fullSegments;
static constexpr unsigned queryRows=8,queryThreads=256,rowThreads=128,productThreads=64;
#elif defined(AIOS_QUERY_ROWS)
unsigned queryRows=8,queryThreads=32,rowThreads=128,productThreads=128;
#else
static constexpr unsigned queryRows=8,queryThreads=32,rowThreads=128,productThreads=128;
#endif
#ifdef AIOS_LOOKUP
#include "lookup.hpp"
#endif
#ifdef AIOS_CONTEXT_PROBE
unsigned testWindow=0,testDepth=28;
#endif
#ifdef AIOS_STATIC_PREFIX
#include "prefix.hpp"
#endif
struct Direct {
    Worker& w;
    Encoder e;
    Params z;
    unsigned valid;
#ifdef AIOS_DUAL
    Buffer __strong *bank=w.cache;
    Buffer state(unsigned i){return bank[i];}
#else
    Buffer state(unsigned i){return w.cache[i];}
#endif

    void bind(unsigned i,Buffer b,size_t offset=0){[e setBuffer:b offset:offset atIndex:i];}
    void dispatch(Pipe p,unsigned n,unsigned group=128){
        [e setComputePipelineState:p];
        [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
    }
    void params(){[e setBytes:&z length:sizeof(z) atIndex:3];}
    template<unsigned N> __attribute__((noinline))
    void ordinary(Pipe p,unsigned threads,size_t a,size_t b,size_t c,size_t y){
        bind(0,w.data,a);
        if constexpr(N>=2)bind(1,w.data,b);
        if constexpr(N>=3)bind(2,w.data,c);
        bind(4,w.data,y);
        dispatch(p,threads);
    }
#ifdef AIOS_REUSE
    void replay(unsigned first,unsigned count){
        [e executeCommandsInBuffer:w.recorded withRange:NSMakeRange(first,count)];
    }
#endif
    __attribute__((noinline)) void put(unsigned dest,size_t src){
        params();bind(0,w.data,src);bind(4,w.cache[dest]);
        dispatch(w.append,kv*z.rows*dim);
    }
#ifdef AIOS_JOIN_KV
    __attribute__((noinline)) void pair(unsigned a,size_t x,unsigned b,size_t y){
        params();bind(0,w.data,x);bind(1,w.data,y);
        bind(2,state(a));bind(4,state(b));
        dispatch(w.joined,kv*z.rows*dim);
    }
#endif
    template<bool Tile> __attribute__((noinline))
    void attend(size_t query,unsigned k,unsigned v,size_t scale,size_t out){
        size_t offset=0;
#ifdef AIOS_CONTEXT_PROBE
        // Diagnostic binary only. Retain absolute rotary positions and head stride.
        unsigned original=z.n;
        if(!Tile && k/2<w.testDepth && w.testWindow && w.testWindow<original){
            check(z.rows==1 && z.start+1==original,"ablation extent");
            offset=size_t(original-w.testWindow)*dim*cacheBytes;
            z.n=w.testWindow;
        }
#endif
        unsigned chunk=Tile?w.slice:w.width;
        z.parts=(z.n+chunk-1)/chunk;
        z.m=chunk;
        params();bind(0,w.data,query);bind(1,state(k),offset);bind(2,state(v),offset);
        bind(4,w.partial);bind(6,w.data,scale);
        if constexpr(Tile){
            dispatch(w.online,heads*(z.rows/w.queryRows)*32*z.parts,w.queryThreads);
            w.onlineCalls++;
        }else{
#ifdef AIOS_LONG_SCHEDULE
            dispatch(z.n<=1024?w.fullSegments:w.single,kv*z.parts*32,w.rowThreads);
#else
            dispatch(w.single,kv*z.parts*32,w.rowThreads);
#endif
            w.singleCalls++;
        }
#ifdef AIOS_TILE_METER
        if(w.meter.split(e,w.error,'M'))params();
#endif
        bind(0,w.partial);bind(4,w.data,out);
        if constexpr(Tile)dispatch(w.onlineMerge,heads*z.rows*dim/4);
        else dispatch(w.reduceSingle,heads*32*32);
#ifdef AIOS_CONTEXT_PROBE
        z.n=original;
#endif
    }
    template<unsigned Layout,unsigned Slot=Layout> __attribute__((noinline))
    void product(unsigned m,unsigned k,size_t x,size_t offset,size_t y){
        static_assert(Layout<3 && Slot<std::extent_v<decltype(planned)>);
#ifdef AIOS_FIXED_SHAPES
        static_assert(fixedLayout[Slot]==Layout);
#endif
        z.m=m;z.w=k;
        params();bind(0,w.data,x);
        if constexpr(!directA){
            bind(4,w.activation);
            dispatch(w.arrange,z.rows*k/4);
#ifdef AIOS_TILE_METER
            if(w.meter.split(e,w.error,'D'))params();
#endif
            bind(0,w.activation);
        }
        bind(1,directW?w.data:w.packed,offset);bind(4,w.data,y);
        dispatch(w.planned[Slot],(z.rows/16)*(m/16)*32/(Layout?2:4),w.productThreads);
        w.layoutCalls[Layout]++;
    }
    void tail(unsigned width,size_t x,size_t y){
        bind(0,w.data,x+size_t(valid-1)*width*4);
        bind(4,w.data,y);dispatch(w.pickRow,width);
    }
    void choose(size_t off){
        bind(0,w.data,off);bind(1,w.tape);bind(2,w.error);dispatch(w.pick,256,256);
    }
#ifdef AIOS_LOSSLESS
    __attribute__((noinline))
    void projection(unsigned i,unsigned threads,size_t x,size_t raw,size_t packed,size_t y){
        if(!w.compressed[i])return ordinary<2>(w.step[i],threads,x,raw,0,y);
        bind(0,w.data,x);bind(1,w.decodeWeights,packed);bind(4,w.data,y);
        dispatch(w.compressed[i],threads);
    }
#endif
#ifdef AIOS_LOOKUP
    template<bool Tile,bool Tokens>
    void fetch(size_t q,size_t k,size_t v,size_t co,size_t si){
        const unsigned range[]={z.start,z.rows};
        check(z.rows==(Tile?tileRows:1) && z.start<=capacity-z.rows,"position table range");
        auto& l=w.lut;
        if constexpr(Tokens){
            bind(0,w.data,(Tile?pp::inputs:inputs)[0].off);
            if constexpr(Tile){
                // The tile query destination aliases the original token IDs.
                bind(1,l.ids);
                dispatch(l.stash,z.rows);
                bind(0,l.ids);
            }
            bind(1,Tile?l.tile:l.row);
            bind(4,w.data,q);bind(6,w.data,k);bind(7,w.data,v);
        }
        bind(2,l.rope);bind(8,w.data,co);bind(9,w.data,si);
        [e setBytes:range length:sizeof(range) atIndex:3];
        dispatch(Tokens?l.gather:l.trig,z.rows*(Tokens?1024:32));
    }
#endif
#ifdef AIOS_COMPACT
#include "compact.hpp"
#endif
#include "straight.inc"
};
void encode(Encoder e,unsigned start,unsigned rows,bool select,bool tiled,unsigned valid=tileRows,bool cut=false){
    check((tiled || (cut && rows==1)) && (rows==1 || rows==tileRows) && start+rows<=span,"straight cursor");
    Direct d{*this,e,{heads,kv,dim,span,start,rows,start+rows,0,0,0},valid};
    d.bind(5,error);
    if(rows==tileRows){
        check(!cut && !(start%tileRows) && valid && valid<=rows && projectionsReady() && planned[0],
              "straight tile");
        d.tile(select);
    }else{
        check(!cut || !select,"straight cut");
#ifdef AIOS_REUSE
        [e useResource:data usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        [e useResource:error usage:MTLResourceUsageRead|MTLResourceUsageWrite];
#endif
        d.row(select,cut);
    }
}
