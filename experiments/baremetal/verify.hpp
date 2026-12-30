#pragma once
// One live request, one shared cache, four distinct score rows. Only committed
// IDs may serve as history. Equal length suffix matches prefer the latest.
namespace verify4 {
static_assert(promptWidth==4);
struct Stats { uint blocks[4]; uint matches; };
static Stats stats;
extern "C" void verify_report(uint* out){
    for(uint i=0;i<4;i++)out[i]=stats.blocks[i];
    out[4]=stats.matches;
}
static inline uint token(const Request& r,uint i){
    return i<r.n?r.ids[i]:r.output[i-r.n];
}
static bool propose(const Request& r,uint* draft){
    uint n=r.n+r.count;
    uint best=2,period=0;
    for(uint gap=1;gap+best<n;gap++){
        uint length=0;
        while(length<12 && gap+length<n &&
              token(r,n-1-length)==token(r,n-1-length-gap))length++;
        if(length>best){
            best=length;
            period=gap;
            if(best==12)break;
        }
    }
    if(!period)return false;
    // An overlapping occurrence describes a period, even for a single ID.
    for(uint i=0;i<3;i++)draft[i]=token(r,n-period+i%period);
    return true;
}

// For a rotated head-only tile, first identifies the earliest score row.
static uint commit(Request& r,unsigned char* m,const uint* draft,uint first=0){
    constexpr uint vocab=outputs[0].n/4;
    auto base=reinterpret_cast<float*>(m+outputs[0].off);
    for(uint t=0;t<4;t++){
        uint lane=(first+t)%4;
        auto scores=base+lane*(promptStride/sizeof(float));
        uint best=0;
        for(uint j=0;j<vocab;j++){
            if(!__builtin_isfinite(scores[j]))return 4;
            if(scores[j]>scores[best])best=j;
        }
        r.output[r.count++]=best;
        bool match=t<3 && best==draft[t];
        stats.matches+=match;
        if(!match || best==r.eos){
            stats.blocks[t]++;
            // The host exposes only the final committed vocabulary row.
            if(lane && (best==r.eos || r.count==r.limit))
                for(uint j=0;j<vocab;j++)base[j]=scores[j];
            break;
        }
    }
    return 0;
}

// pos names the committed input for lane zero. A mismatch still supplies
// one correct greedy token. Future cache entries remain invisible because
// every read is prefix-bounded and the next append replaces the stale row.
static uint step(Request& r,unsigned char* m,uint pos,const uint* draft){
    for(uint t=0;t<4;t++){
        auto lane=m+t*promptStride;
        *reinterpret_cast<long*>(lane+inputs[0].off)=t?draft[t-1]:r.output[r.count-1];
        *reinterpret_cast<long*>(lane+inputs[1].off)=pos+t;
        auto mask=reinterpret_cast<float*>(lane+inputs[2].off);
        for(uint j=0;j<contextLimit;j++)mask[j]=j<=pos+t?0.f:-__FLT_MAX__;
    }
    uint error=0;
    prefill(m,&error,4,true,true);
    if(error)return 3;
    return commit(r,m,draft);
}
}
