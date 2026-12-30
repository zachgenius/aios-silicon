#include "metal.hpp"
#include "cpu.hpp"
#include "tokenizer.hpp"
#include <array>
#include <memory>
#include <fstream>
#include <set>
#include <sstream>

namespace qgpu {
using Words=std::set<std::string>;
Words words(std::string s) {
    for (auto& c:s) {
        if (c>='A' && c<='Z') c+=32;
        if (c<'a' || c>'z') c=' ';
    }
    std::istringstream in(s);
    Words result;
    while (in>>s) result.insert(s);
    return result;
}
struct Tool {
    std::string name,description,plain,phrase;
};
using Kit=std::array<Tool,4>;
using Pair=std::array<std::string,2>;
struct Choices {
    unsigned ids[4],shared[8];
    float score[8];
    unsigned order[4][12];
};
static_assert(sizeof(Choices)==68*4);
// A role fixed across all maximum-overlap assignments adds a constant to
// their joint score. Only ranks among maxima matter for the first answer.
unsigned activeRoles(const Choices& c) {
    unsigned best=0,used[2]={};
    for (unsigned a=0;a<4;++a) for (unsigned b=0;b<4;++b) if (a!=b) {
        unsigned weight=c.shared[a]+c.shared[b+4];
        if (weight>best) {
            best=weight;
            used[0]=used[1]=0;
        }
        if (weight==best) {
            used[0]|=1u<<a;
            used[1]|=1u<<b;
        }
    }
    return unsigned(std::popcount(used[0])>1) | (unsigned(std::popcount(used[1])>1)<<1);
}
struct PairRanker {
    Metal m;
    Replay second;
    id<MTLComputePipelineState> rank;
    id<MTLBuffer> data;
    const qtext::Tokenizer& tokenizer;

    PairRanker(const qtext::Tokenizer& tok):m("build/qwen"),tokenizer(tok) {
        static_assert(!packed);
        m.recordStep(second,false,false);
        NSError* err=nil;
        auto src=[NSString stringWithContentsOfFile:@"experiments/qwen/tools.metal"
                                           encoding:NSUTF8StringEncoding error:&err];
        require(src!=nil,"missing rank shader");
        auto opts=[MTLCompileOptions new];
        opts.mathMode=MTLMathModeSafe;
        auto lib=[m.gpu newLibraryWithSource:src options:opts error:&err];
        if (!lib) NSLog(@"%@",err);
        auto fn=[lib newFunctionWithName:@"rank_tools"];
        require(fn!=nil,"rank shader failed");
        rank=[m.gpu newComputePipelineStateWithFunction:fn error:&err];
        data=[m.gpu newBufferWithLength:sizeof(Choices) options:MTLResourceStorageModeShared];
        require(rank && data,"rank setup failed");
    }

    Choices run(const Kit& tools,const Pair& clues,unsigned counts[2],qref::CPU* cpu,double& worst,
                bool routed,unsigned& active) {
        Choices c{};
        Tokens prompt[2];
        for (unsigned j=0;j<4;++j) {
            auto ids=tokenizer.encode(" "+tools[j].name,false);
            require(ids.size()==1 && (!j || tools[j-1].name<tools[j].name),"invalid tool set");
            c.ids[j]=ids[0];
        }
        for (unsigned i=0;i<2;++i) {
            require(clues[i].size()<=4096 && !words(clues[i]).empty(),"invalid clue");
            auto terms=words(clues[i]);
            for (unsigned j=0;j<4;++j) for (auto& w:words(tools[j].description))
                c.shared[4*i+j]+=terms.count(w);
            prompt[i]=tokenizer.encode("To "+clues[i]+", I would use a",false);
            admit(prompt[i],1);
            counts[i]=unsigned(prompt[i].size());
        }
        require(counts[0]+counts[1]+2<=C && clues[0].size()+clues[1].size()+40<=4096,
                "combined prompt exceeds bound");
        active=routed?activeRoles(c):3u;
        std::memcpy(data.contents,&c,sizeof(c));
        @autoreleasepool {
            auto cmd=[m.queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            for (unsigned i=0;i<2;++i) {
                // Reset positions independently. Causal KV rows are overwritten
                // before use. The second tape cannot change the first prompt.
                auto& r=i?second:m.replay;
                r.reset(prompt[i],1,false);
                m.bindReplay(e,r);
                if (active & (1u<<i)) {
                    for (unsigned k=1;k<counts[i];++k)
                        [e executeCommandsInBuffer:r.program withRange:NSMakeRange(0,r.prefixCommands)];
                    [e executeCommandsInBuffer:r.program withRange:NSMakeRange(0,r.prefixCommands+2)];
                } else counts[i]=0;
                [e setComputePipelineState:rank];
                [e setBuffer:data offset:0 atIndex:0];
                [e setBuffer:m.logits offset:0 atIndex:1];
                unsigned cfg[]={i,active};
                [e setBytes:cfg length:sizeof(cfg) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            }
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(cmd.status==MTLCommandBufferStatusCompleted,"ranking failed");
        }
        auto out=*static_cast<const Choices*>(data.contents);
        require(!std::memcmp(&out,&c,offsetof(Choices,score)) &&
                m.replay.state().pos==counts[0] && second.state().pos==counts[1],"invalid ranking state");
        for (auto score:out.score) require(std::isfinite(score),"invalid logit");
        for (auto& row:out.order) {
            unsigned seen=0;
            for (auto code:row) {
                require(code<16 && code/4!=code%4 && !(seen&(1u<<code)),"invalid candidate");
                seen|=1u<<code;
            }
        }
        if (cpu) for (unsigned i=0;i<2;++i) {
            cpu->reset();
            for (unsigned k=1;k<counts[i];++k) cpu->step(prompt[i][k-1],nullptr,nullptr,false);
            auto v=cpu->step(prompt[i].back());
            for (unsigned j=0;j<4;++j) {
                double error=std::abs(double(out.score[4*i+j])-v[c.ids[j]]);
                require(error<1e-3,"CPU score mismatch");
                worst=std::max(worst,error);
            }
        }
        return out;
    }
};

int run(int argc,char** argv) {
    bool routed=argc>=2 && std::string(argv[1])=="--select";
    if (routed) { --argc; ++argv; }
    bool study=argc==2 && std::string(argv[1])=="--study";
    require(study || (argc==4 && std::string(argv[1]).size()==1 && argv[1][0]>='0' && argv[1][0]<='3'),
            "expected KIT_NUMBER FIRST_CLUE SECOND_CLUE");
    const char* tok="build/qwen/tokenizer.json";
    verified(tok,11422654,compiled::tokens);
    qtext::Tokenizer tokenizer(tok);
    PairRanker ranker(tokenizer);
    std::unique_ptr<qref::CPU> cpu;
    if (study && !routed) {
        std::string src="models/qwen3/model.safetensors";
        verified(src,1503300328,compiled::original);
        cpu=std::make_unique<qref::CPU>(src);
    }
    std::ifstream input("experiments/qwen/kits.tsv");
    double worst=0;
    for (unsigned group=0;group<4;++group) {
        Kit rows;
        for (auto& tool:rows) {
            std::string line;
            require(bool(std::getline(input,line)),"missing fixture");
            std::istringstream fields(line);
            for (auto field:{&tool.name,&tool.description,&tool.plain,&tool.phrase})
                require(bool(std::getline(fields,*field,'\t')) && !field->empty(),"invalid fixture");
        }
        if (!study && group!=unsigned(argv[1][0]-'0')) continue;
        Kit tools=rows;
        for (auto& t:tools) { t.plain.clear(); t.phrase.clear(); }
        std::sort(tools.begin(),tools.end(),[](auto& a,auto& b){return a.name<b.name;});
        for (unsigned style=0;style<3;++style) for (unsigned i=0;i<4;++i) {
            Pair clues{style==1?rows[i].phrase:rows[i].plain,
                       style?rows[(i+1)%4].phrase:rows[(i+1)%4].plain};
            if (!study) clues={argv[2],argv[3]};
            unsigned counts[2],active;
            auto out=ranker.run(tools,clues,counts,style==1 && !i?cpu.get():nullptr,worst,routed,active);
            if (routed) {
                unsigned winner=out.order[3][0];
                if (!study) {
                    printf("hybrid %s %s forwards=%u\n",tools[winner/4].name.c_str(),
                           tools[winner%4].name.c_str(),counts[0]+counts[1]);
                    return 0;
                }
                printf("route,%u,%u,%u,%u,%u,%x",group,style,i,active,counts[0]+counts[1],winner);
                for (auto v:out.score) printf(",%.9g",v);
                puts("");
                fflush(stdout);
                continue;
            }
            if (!study) {
                for (unsigned p=1;p<4;++p) {
                    auto v=out.order[p][0];
                    printf("%s %s %s\n",p==1?"lexical":p==2?"neural":"hybrid",
                           tools[v/4].name.c_str(),tools[v%4].name.c_str());
                }
                return 0;
            }
            printf("pair,%u,%u,%u,%u,%u",group,style,i,counts[0],counts[1]);
            for (auto id:out.ids) printf(",%u",id);
            for (auto v:out.shared) printf(",%u",v);
            for (auto v:out.score) printf(",%.9g",v);
            for (auto& policy:out.order) {
                putchar(',');
                for (auto v:policy) printf("%x",v);
            }
            puts("");
            fflush(stdout);
        }
    }
    if (routed) puts("E40 routed PASS pairs=48");
    else printf("E40 PASS pairs=48 cpu=32 worst=%.9g\n",worst);
    return 0;
}
}

int main(int argc,char** argv) {
    @autoreleasepool {
        try { return qgpu::run(argc,argv); }
        catch (const std::exception& e) { fprintf(stderr,"tools failed: %s\n",e.what()); return 1; }
    }
}
