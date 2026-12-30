// E323. Diagnostic only. Save the real prefill inputs and expected results
// once, replay the existing compiled pipelines without changing the worker.
#define AIOS_LAYER_CAPTURE
#include "bound.mm"
#include <array>
#include <map>

namespace {
constexpr unsigned chunks=8, length=chunks*tile;
static_assert(tile==512 && paired);
struct Entry {
    unsigned in=0,out=0,reads=0,writes=0;
    size_t x=0,y=0;
};
struct Bank {
    Buffer input=nil,result=nil;
    size_t bytesIn=0,bytesOut=0;
    map<unsigned,Entry> entries;
};
array<Bank,chunks> banks;

struct Hash {
    CC_SHA256_CTX ctx;
    Hash(){CC_SHA256_Init(&ctx);}
    void add(const void* p,size_t n){
        check(n<=UINT32_MAX,"hash size");
        CC_SHA256_Update(&ctx,p,CC_LONG(n));
    }
    string finish(){
        unsigned char bytes[32];
        CC_SHA256_Final(bytes,&ctx);
        char s[65];
        for(unsigned j=0;j<32;j++)snprintf(s+2*j,3,"%02x",bytes[j]);
        return s;
    }
};
string results(bool clear){
    Hash h;
    for(auto& b:banks){
        h.add(b.result.contents,b.bytesOut);
        if(clear)memset(b.result.contents,0xff,b.bytesOut);
    }
    return h.finish();
}
string state(Bound& w){
    Hash h;
    for(auto x:w.cache)h.add(x.contents,x.length);
    return h.finish();
}
unsigned word(){
    unsigned v=0;
    check(fread(&v,4,1,stdin)==1,"short record");
    return v;
}
struct Job {unsigned part;Instruction op;};
using List=vector<Job>;
}

static void observeCall(Encoder e,Pipe copy,Buffer data,unsigned start,Instruction a,bool before){
    check(start%tile==0 && start<length,"capture start");
    auto& b=banks[start/tile];
    auto it=b.entries.find(a.at);
    if(it==b.entries.end())return;
    auto& v=it->second;
    check(++(before?v.reads:v.writes)==1,"duplicate snapshot");
    const Call* c=pp::calls+a.at;
    // Query is the third call in the fused attention group. The final
    // output may alias a consumed input, hence the two distinct hooks.
    if(a.op==Attention)c+=before?2:4;
    unsigned n=before?v.in:v.out;
    size_t off=c->off[before?0:4];
    check(off>=weights && off+4ul*n<=data.length,"activation range");
    [e setComputePipelineState:copy];
    [e setBuffer:data offset:off atIndex:0];
    [e setBuffer:(before?b.input:b.result) offset:(before?v.x:v.y) atIndex:4];
    [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static array<List,3> loadJobs(Bound& w){
    map<unsigned,Instruction> byCall;
    for(auto op:promptPlan)byCall.emplace(op.at,op);
    array<List,3> lists;
    unsigned count=word();
    check(count==1757,"job count");
    for(unsigned m=0;m<3;m++){
        map<pair<unsigned,unsigned>,bool> seen;
        for(unsigned j=0;j<count;j++){
            unsigned t=word(),i=word(),in=word(),out=word();
            check(t<chunks && byCall.contains(i) && seen.emplace(make_pair(t,i),true).second,"job key");
            auto a=byCall.at(i);
            auto& b=banks[t];
            auto& c=pp::calls[i];
            if(a.op==Attention){
                check(in==heads*tile*dim && out==in && a.k<states && a.v<states,"attention shape");
            }else{
                check(a.op==CallGraph && c.count==2 && c.n==out && in && in%tile==0 && in<=tile*3072
                      && out<=tile*3072 && c.off[1]+2ul*(in/tile)*(out/tile)<=weights,"product shape");
            }
            if(!m){
                b.entries.emplace(i,Entry{in,out,0,0,b.bytesIn,b.bytesOut});
                b.bytesIn+=in*4ul;b.bytesOut+=out*4ul;
            }
            auto& v=b.entries.at(i);
            check(v.in==in && v.out==out,"schedule shape");
            lists[m].push_back({t,a});
        }
    }
    size_t x=0,y=0;
    for(auto& b:banks){
        x+=b.bytesIn;y+=b.bytesOut;
    }
    check(x+y+w.bytes<=(size_t(16)<<30) && x+y+w.bytes<=w.device.recommendedMaxWorkingSetSize,"replay budget");
    for(auto& b:banks){
        b.input=w.alloc(b.bytesIn);
        b.result=w.alloc(b.bytesOut);
    }
    fprintf(stderr,"snapshot bytes %zu %zu total buffers %zu\n",x,y,w.bytes);
    return lists;
}

// One command per sample. Only correctness runs retain all of the outputs.
// Timed runs reuse the original destination offsets and tile scratch.
static double measure(Bound& w,const List& jobs,unsigned phase,bool verify){
    auto cmd=[w.queue commandBuffer];
    auto e=[cmd computeCommandEncoder];
    check(e && phase<=2,"encoder");
    auto set=[&](unsigned i,Buffer b,size_t off=0){[e setBuffer:b offset:off atIndex:i];};
    auto launch=[&](Pipe p,unsigned grid,unsigned group=128){
        [e setComputePipelineState:p];
        [e dispatchThreads:MTLSizeMake(grid,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
    };
    unsigned dense=0,att=0;
    set(5,w.error);
    for(auto [t,a]:jobs){
        bool query=a.op==Attention;
        if((phase==1 && query)||(phase==2 && !query))continue;
        auto& b=banks[t];
        auto& v=b.entries.at(a.at);
        auto c=pp::calls+a.at;
        Buffer dest=verify?b.result:w.data;
        size_t where=verify?v.y:c[query?4:0].off[4];
        set(0,b.input,v.x);
        if(!query){
            set(1,w.data,c->off[1]);set(4,dest,where);
            launch(w.pre.at(c->kernel),c->threads,a.group);
            dense++;
        }else{
            Params z={heads,kv,dim,w.span,t*tile,tile,(t+1)*tile,t+1,512,0};
            [e setBytes:&z length:sizeof(z) atIndex:3];
            set(1,w.cache[a.k]);set(2,w.cache[a.v]);set(4,w.scratch);set(6,w.data,c[3].off[1]);
            launch(w.many,heads*(tile/8)*32*z.parts,a.group);
            set(0,w.scratch);set(4,dest,where);
            launch(w.mergeMany,heads*tile*dim/4);
            att++;
        }
    }
    check(dense==(phase==2?0:1540) && att==(phase==1?0:217),"phase coverage");
    [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
    check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(w.error.contents),"GPU failed");
    return (cmd.GPUEndTime-cmd.GPUStartTime)*1000;
}

int main(int argc,char** argv){
    @autoreleasepool {try{
        check(argc==2 && word()==length && word()==32,"4K+32");
        vector<unsigned> ids(length);
        for(auto& v:ids){v=word();check(v<batch::vocab,"id");}
        Bound w(argv[1],length+31);
        auto lists=loadJobs(w);
        w.run(ids,32,UINT32_MAX,"scores");
        for(auto& b:banks)for(auto& [i,v]:b.entries)check(v.reads==1 && v.writes==1,"incomplete snapshot");
        auto reference=results(true),initial=state(w);
        fprintf(stderr,"reference %s %s\n",reference.c_str(),initial.c_str());
        for(unsigned m=0;m<3;m++)@autoreleasepool{
            measure(w,lists[m],0,true);
            check(reference==results(true),"replayed output mismatch");
            fprintf(stderr,"exact %u %zu %s\n",m,lists[m].size(),reference.c_str());
        }
        for(auto& b:banks)b.result=nil;
        for(int r=-1;r<6;r++)for(int j=0;j<5;j++)@autoreleasepool{
            unsigned mode=word(),phase=word();
            check(mode<3 && (phase==0 || (mode==2 && phase<=2)),"sample");
            [NSThread sleepForTimeInterval:.18];
            auto start=batch::Clock::now();
            double gpu=measure(w,lists[mode],phase,false);
            double wall=batch::ms(start,batch::Clock::now());
            fprintf(stderr,"sample %d %u %u %.6f %.6f\n",r,mode,phase,gpu,wall);
        }
        check(fgetc(stdin)==EOF && state(w)==initial,"trailing input or KV mutation");
        fprintf(stderr,"unchanged %s\n",initial.c_str());
    }catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}}
}
