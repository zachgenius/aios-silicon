#pragma once
// A single publisher hands independent output rows to persistent workers.
// Only the publisher advances the model graph. No runtime allocator or TLS.
namespace team {
using Task = void (*)(const void*,unsigned,unsigned);
struct alignas(64) Signal { unsigned value; };
static Signal done[8],epoch;
static unsigned participants=1;
static Task task;
static const void* context;
static inline unsigned read(const Signal& s){
    return __atomic_load_n(&s.value,__ATOMIC_ACQUIRE);
}
static inline void publish(Signal& s,unsigned v){
    __atomic_store_n(&s.value,v,__ATOMIC_RELEASE);
}
static inline unsigned long long ticks(){
    unsigned a,d;
    asm volatile("rdtsc":"=a"(a),"=d"(d));
    return ((unsigned long long)d<<32)|a;
}
extern "C" void team_timeout() __attribute__((noreturn));
static void wait_for(const Signal& s,unsigned value){
    unsigned long long start=ticks();
    while(read(s)!=value){
        if(ticks()-start>20000000000ull)team_timeout();
        __builtin_ia32_pause();
    }
}
extern "C" void team_init(unsigned count){
    if(!count || count>8)team_timeout();
    participants=count;
}
extern "C" void team_worker(unsigned id){
    unsigned prior=0;
    publish(done[id],~0u);
    for(;;){
        unsigned now;
        while((now=read(epoch))==prior)__builtin_ia32_pause();
        auto run=task;
        if(run)run(context,id,participants);
        publish(done[id],now);
        if(!run)return;
        prior=now;
    }
}
extern "C" void team_ready(unsigned id){wait_for(done[id],~0u);}
extern "C" unsigned team_jobs(){return read(epoch);}
static void dispatch(Task run,const void* ctx){
    unsigned generation=read(epoch)+1;
    task=run;
    context=ctx;
    publish(epoch,generation);
    if(run)run(ctx,0,participants);
    for(unsigned i=1;i<participants;i++)wait_for(done[i],generation);
}
extern "C" void team_finish(){dispatch(nullptr,nullptr);}
}

template<unsigned N,class Body>
static inline void parallel_rows(const Body& body){
    if(team::participants==1 || N<128){
        for(unsigned i=0;i<N;i++)body(i);
        return;
    }
    team::dispatch([](const void* context,unsigned id,unsigned n){
        const auto& compute=*static_cast<const Body*>(context);
        unsigned first=static_cast<unsigned>(static_cast<unsigned long long>(N)*id/n);
        unsigned end=static_cast<unsigned>(static_cast<unsigned long long>(N)*(id+1)/n);
        for(unsigned i=first;i<end;i++)compute(i);
    },&body);
}

// Keep neighboring query heads on one worker when they use the same KV bank.
// The dispatch joins all readers before scratch can be reused by the next op.
template<unsigned Heads,class Body>
static inline void attention_heads(const Body& body){
    team::dispatch([](const void* context,unsigned id,unsigned n){
        const auto& compute=*static_cast<const Body*>(context);
        for(unsigned h=Heads*id/n;h<Heads*(id+1)/n;h++)compute(h);
    },&body);
}

// A phase has no cross-lane reads. A synchronous join publishes all writes
// to the following phase, including newly appended key/value cache rows.
using LaneFn=void (*)(unsigned char*,unsigned,unsigned*);
static void prompt_lanes(unsigned char* m,unsigned active,unsigned* err,LaneFn fn){
    if(active<4 || team::participants==1){
        for(unsigned t=0;t<active && !*err;t++)fn(m,t,err);
        return;
    }
    struct Phase{unsigned char* memory; unsigned count; LaneFn run; mutable unsigned errors[8];};
    Phase phase{m,active,fn,{}};
    team::dispatch([](const void* raw,unsigned id,unsigned n){
        auto& p=*static_cast<const Phase*>(raw);
        unsigned error=0;
        for(unsigned t=id;t<p.count && !error;t+=n)p.run(p.memory,t,&error);
        if(error)p.errors[id]=error;
    },&phase);
    for(unsigned error:phase.errors)if(error)*err=error;
}
