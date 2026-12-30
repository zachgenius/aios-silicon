#pragma once
// Only the native screen can skip blocks. The fixed guest computes every
// activation once. Both commit tokens using the complete vocabulary.
namespace self_draft {
using Tick=unsigned long long;
#ifdef AIOS_DEFER_HEAD
static constexpr Tick stamp(){return 0;}
#else
static inline Tick stamp(){
    unsigned a,d;
    asm volatile("lfence; rdtsc; lfence":"=a"(a),"=d"(d)::"memory");
    return (Tick(d)<<32)|a;
}
#endif
struct Metrics {
    Tick start,total,proposal,verification;
    uint lane,covered;
};
static Metrics stats;
#ifdef AIOS_DEFER_HEAD
static constexpr uint front=0,back=0;
static constexpr bool full=false,reuse=true;
#else
static uint front,back;
static bool full,reuse;
extern "C" int draft_init(uint a,uint b,uint mode){
    if(a>draftDepth || b>draftDepth-a || mode>2 || (mode==2 && a+b!=draftDepth))return 1;
    front=a;back=b;full=mode==1;reuse=mode==2;
    return 0;
}
extern "C" void draft_report(Tick* values){
    values[0]=stats.total;
    values[1]=stats.proposal;
    values[2]=stats.verification;
    values[3]=stats.covered;
}
#endif
static void begin(){
    stats={};
    stats.start=stamp();
}
static void end(){stats.total=stamp()-stats.start;}

#ifndef AIOS_DRAFT_BUCKETS
#define AIOS_DRAFT_BUCKETS 1024
#endif
constexpr uint buckets=AIOS_DRAFT_BUCKETS,capacity=buckets+contextLimit;
static_assert(draftVocab==outputs[0].n/4 && draftVocab>=buckets);
struct Shortlist {
    uint ids[capacity],count;
    float values[capacity];
    void select(const Request& r,const unsigned char* m){
        // Take one maximum per strided bucket of the previous, committed
        // model distribution. The other lanes may describe rejected futures.
        const float* scores=reinterpret_cast<const float*>(m+outputs[0].off+stats.lane*promptStride);
        for(uint i=0;i<buckets;i++)ids[i]=i;
        for(uint i=buckets;i<draftVocab;i++){
            uint& best=ids[i%buckets];
            if(scores[i]>scores[best])best=i;
        }
        count=buckets;
        for(uint i=0;i<r.n+r.count;i++)ids[count++]=verify4::token(r,i);
    }
    uint argmax(unsigned char* m){
        auto x=reinterpret_cast<const float*>(m+draftHidden);
        auto w=reinterpret_cast<const unsigned short*>(m+draftHead);
        if(full){
            auto scores=reinterpret_cast<float*>(m+outputs[0].off);
            parallel_rows<draftVocab>([&](uint i){
                scores[i]=dot<draftWidth,draftHalf>(x,w+size_t(i)*draftWidth);
            });
            uint best=0;
            for(uint i=1;i<draftVocab;i++)if(scores[i]>scores[best])best=i;
            return best;
        }
        parallel_rows<capacity>([&](uint i){
            if(i<count)values[i]=dot<draftWidth,draftHalf>(x,w+size_t(ids[i])*draftWidth);
        });
        uint best=0;
        for(uint i=1;i<count;i++)
            if(values[i]>values[best] || (values[i]==values[best] && ids[i]<ids[best]))best=i;
        return ids[best];
    }
};

static uint step(Request& r,unsigned char* m,uint pos){
    Tick a=stamp();
    Shortlist shortlist;
    if(!full)shortlist.select(r,m);
    uint draft[3],error=0,before=r.count;
    for(uint t=0;t<(reuse?4u:3u);t++){
        *reinterpret_cast<long*>(m+inputs[0].off)=t?draft[t-1]:r.output[before-1];
        *reinterpret_cast<long*>(m+inputs[1].off)=pos+t;
        auto mask=reinterpret_cast<float*>(m+inputs[2].off);
        for(uint j=0;j<contextLimit;j++)mask[j]=j<=pos+t?0.f:-__FLT_MAX__;
        draft_body(m,&error,front,back);
        if(error)return 3;
        if(t<3){
            draft[t]=shortlist.argmax(m);
            if(reuse){
                // Keep the first three exact activations in spare prefill
                // lanes. The fourth stays in lane zero, so read scores 1,2,3,0.
                auto x=reinterpret_cast<const float*>(m+draftHidden);
                auto saved=reinterpret_cast<float*>(m+draftHidden+(t+1)*promptStride);
                for(uint i=0;i<draftWidth;i++)saved[i]=x[i];
            }
        }
    }
    Tick b=stamp();
    uint status;
    if(reuse){
        // Only legal when every block ran, including every cache write.
        project<draftVocab,draftWidth,draftHalf>(4,m+draftHidden,m+draftHead,
                                                m+outputs[0].off,NoBias{});
        status=verify4::commit(r,m,draft,1);
    }else{
        // Reduced body drafts must replace every speculative cache write.
        status=verify4::step(r,m,pos,draft);
    }
    Tick c=stamp();
    if(status)return status;
    stats.proposal+=b-a;
    stats.verification+=c-b;
    stats.lane=(r.count-before-1+uint(reuse))%4;
#ifdef AIOS_DRAFT_SCREEN
    bool hit=full;
    if(!full)for(uint i=0;i<shortlist.count;i++)hit|=shortlist.ids[i]==r.output[before];
    stats.covered+=hit;
#endif
    return 0;
}
}
