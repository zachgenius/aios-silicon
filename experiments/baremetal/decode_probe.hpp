#pragma once
// Opt-in diagnostics for one-input decode. Synthetic work runs after the
// score checksum. No result from replay can become a token or a score.
#define AIOS_DECODE_PROBE 1
namespace decode_probe {
using Tick=unsigned long long;
static inline Tick stamp(){
    unsigned a,d;
    asm volatile("lfence; rdtsc; lfence":"=a"(a),"=d"(d)::"memory");
    return (Tick(d)<<32)|a;
}
enum Mode { Empty, Stream, Hot, Full, Modes };
struct Job {
    const unsigned short* weights;
    void (*run)(Mode,const unsigned short*);
};
static Job jobs[1024];
static unsigned count,steps;
static Tick start,total,linear,tail,bytes;
alignas(64) static float input[16384];
// The replay does not feed inference. Keep the stores observable so the
// compiler cannot discard the dot products as dead code.
alignas(64) static volatile float output[262144];

static void begin(){
    steps=count=0;
    linear=tail=bytes=0;
    start=stamp();
}
static void end(){total=stamp()-start;}

template<uint N,uint K,bool HalfWeights>
static void replay(Mode mode,const unsigned short* matrix){
    static_assert(N>=128 && N<=262144 && K<=16384 && K%16==0);
    if(mode==Empty){
        team::dispatch([](const void*,unsigned,unsigned){asm volatile("":::"memory");},nullptr);
    }else if(mode==Stream){
        parallel_rows<N>([&](uint i){
            const auto w=matrix+size_t(i)*K;
            for(uint j=0;j<K;j+=16){
                // Force every vector load without reductions or output traffic.
                asm volatile("vmovdqu %0, %%ymm0"::"m"(*(const __m256i_u*)(w+j)):"ymm0");
            }
        });
    }else{
        // Same dot and output traffic. Hot reuses two rows across the team.
        size_t mask=mode==Hot?1:~size_t(0);
        parallel_rows<N>([&](uint i){
            output[i]=dot<K,HalfWeights>(input,matrix+(i&mask)*K);
        });
    }
}

template<uint N,uint K,bool HalfWeights,class Body>
static inline void rows(const unsigned short* matrix,const Body& body){
    if(steps==0){
        if(count>=1024)team::team_timeout();
        jobs[count++]={matrix,replay<N,K,HalfWeights>};
        bytes+=Tick(N)*K*2;
    }
    // Same static row partitions as parallel_rows. All timestamps come from
    // the publisher, so no inter-vCPU clock alignment is needed.
    Tick localEnd=0;
    struct Context {const Body* body; Tick* done;};
    Context ctx{&body,&localEnd};
    Tick before=stamp();
    team::dispatch([](const void* raw,unsigned id,unsigned n){
        const Context& c=*static_cast<const Context*>(raw);
        unsigned first=Tick(N)*id/n,last=Tick(N)*(id+1)/n;
        for(unsigned i=first;i<last;i++)(*c.body)(i);
        if(!id)*c.done=stamp();
    },&ctx);
    Tick after=stamp();
    linear+=after-before;
    tail+=after-localEnd;
}

// Use every mode once in each rotation position. All counters are TSC ticks.
// The caller emits the report only after returning the genuine result.
extern "C" void decode_report(Tick* values){
    for(unsigned i=0;i<16384;i++)input[i]=float(int(i%17)-8)/32;
    Tick sums[Modes]={};
    for(unsigned round=0;round<Modes;round++){
        for(unsigned k=0;k<Modes;k++){
            Mode mode=Mode((k+round)%Modes);
            Tick a=stamp();
            for(unsigned j=0;j<count;j++)jobs[j].run(mode,jobs[j].weights);
            sums[mode]+=stamp()-a;
        }
    }
    values[0]=steps;
    values[1]=count;
    values[2]=bytes;
    values[3]=total;
    values[4]=linear;
    values[5]=tail;
    for(unsigned i=0;i<Modes;i++)values[6+i]=sums[i]/Modes;
}
}
