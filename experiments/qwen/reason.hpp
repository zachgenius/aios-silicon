#pragma once
// Included in qgpu after Task. The controller has no answer key.
struct Visit { unsigned child,scored; float zero,one; };
struct SearchState {
    Task task;
    unsigned cap,levels,commands;
    unsigned node,depth,second,visits,scores,leaves,restores,stop;
    unsigned first[5],base;
    Visit events[62];
    unsigned work(unsigned prefix) const { return scores ? prefix-1+scores : 0; }
};
static_assert(sizeof(SearchState)==(23+4*62)*4);

struct Search {
    Metal& m;
    id<MTLComputePipelineState> controller;
    id<MTLBuffer> state;

    Replay binary;
    bool narrow;
    explicit Search(Metal& gpu,bool bitsOnly=false):m(gpu),narrow(bitsOnly) {
        if (narrow) m.recordStep(binary,false,true);
        NSError* err=nil;
        auto src=[NSString stringWithContentsOfFile:@"experiments/qwen/visit.metal"
                                          encoding:NSUTF8StringEncoding error:&err];
        require(src!=nil,"missing visit shader");
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        auto lib=[m.gpu newLibraryWithSource:src options:options error:&err];
        if (!lib) NSLog(@"%@",err);
        auto fn=[lib newFunctionWithName:@"visit"];
        require(fn!=nil,"visit compilation failed");
        controller=[m.gpu newComputePipelineStateWithFunction:fn error:&err];
        state=[m.gpu newBufferWithLength:sizeof(SearchState) options:MTLResourceStorageModeShared];
        require(controller && state,"controller setup");
    }

    SearchState run(const Task& task,const Tokens& p,unsigned cap,unsigned levels) {
        admit(p,5);
        require(cap && cap<=62 && levels<=5 && task.target<=495,"invalid search");
        for (auto x:task.a) require(x && x<=99,"invalid search operand");
        auto& r=narrow?binary:m.replay;
        // One step ends at the vocabulary projection, before greedy selection.
        SearchState initial{};
        initial.task=task;
        initial.base=narrow?0:15;
        initial.node=1;
        initial.cap=cap;
        initial.levels=levels;
        initial.commands=r.prefixCommands+2;
        std::memcpy(state.contents,&initial,sizeof(initial));
        r.reset(p,5,false);
        auto list=static_cast<MTLIndirectCommandBufferExecutionRange*>(r.ranges.contents);
        list[0]=MTLIndirectCommandBufferExecutionRangeMake(0,levels ? initial.commands : 0);
        @autoreleasepool {
            auto cmd=[m.queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            m.bindReplay(e,r);
            if (levels) for (unsigned i=1;i<p.size();++i)
                [e executeCommandsInBuffer:r.program withRange:NSMakeRange(0,r.prefixCommands)];
            for (unsigned i=0;i<cap;++i) {
                if (levels) [e executeCommandsInBuffer:r.program indirectBuffer:r.ranges indirectBufferOffset:i*8];
                [e setComputePipelineState:controller];
                [e setBuffer:state offset:0 atIndex:0];
                [e setBuffer:r.tape offset:0 atIndex:1];
                [e setBuffer:m.logits offset:0 atIndex:2];
                [e setBuffer:r.ranges offset:0 atIndex:3];
                [e setBytes:&i length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            }
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted) NSLog(@"%@",cmd.error);
            require(cmd.status==MTLCommandBufferStatusCompleted,"search execution failed");
        }
        auto s=*static_cast<const SearchState*>(state.contents);
        require(s.stop>=1 && s.stop<=3 && s.visits && s.visits<=cap &&
                s.scores<=31 && s.leaves<=32 && s.levels==levels && s.cap==cap,"invalid controller state");
        auto& t=r.state();
        require(t.prefix==p.size() && std::equal(p.begin(),p.end(),t.ids),"prompt mutation");
        for (unsigned i=p.size()+5;i<C;++i) require(t.ids[i]==UINT32_MAX,"tape overrun");
        unsigned n=0;
        for (unsigned i=0;i<64;++i) {
            bool active=i<s.visits && s.events[i].scored;
            n+=active;
            require(!list[i].location && list[i].length==(active ? initial.commands : 0),"wrong executed step");
            if (i>=s.visits && i<62) require(!s.events[i].child,"event overrun");
        }
        require(n==s.scores,"score count");
        if (s.stop==1) {
            unsigned node=1,total=0;
            for (unsigned i=0;i<5;++i) {
                unsigned bit=t.ids[p.size()+i]-15;
                require(bit<=1,"invalid bit");
                node=node*2+bit;
                total+=task.a[i]*bit;
            }
            require(node==s.node && total==task.target,"invalid verified output");
        }
        return s;
    }
};

inline void report(unsigned i,unsigned prefix,const SearchState& s) {
    printf("tree,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u",i,prefix,s.levels,s.cap,s.stop,
           s.visits,s.scores,s.work(prefix),s.leaves,s.restores,s.node);
    for (unsigned j=0;j<s.visits;++j) {
        auto v=s.events[j];
        printf(",%u",v.child);
        if (v.scored) printf(":%.9g:%.9g",v.zero,v.one);
    }
    puts("");
    fflush(stdout);
}

// Exercise both root branches and every internal prefix with no satisfying leaf.
// Each CPU suffix starts from an independent deep copy of the prompt checkpoint.
inline void auditTree(Search& search,const qtext::Tokenizer& tok,const std::string& image) {
    Task impossible{{1,2,3,4,5},16};
    auto p=tok.encode(impossible.prompt(),true);
    auto a=search.run(impossible,p,62,5);
    report(0,p.size(),a);
    require(a.stop==3 && a.scores==31 && a.visits==62 && a.leaves==32 && a.restores==31,
            "incomplete tree");
    std::string path="models/qwen3/model.safetensors";
    verified(path,1503300328,compiled::original);
    qref::CPU checkpoint=packed ?
        qref::CPU(verified(image+"/"+compiled::weightFile,compiled::bytes,compiled::sha)) :
        qref::CPU(path);
    for (size_t i=1;i<p.size();++i) checkpoint.step(p[i-1],nullptr,nullptr,false);
    double worst=0;
    bool seen[32]={};
    for (auto v:a.events) if (v.scored) {
        unsigned parent=v.child/2;
        require(parent && parent<32 && !seen[parent],"duplicate parent");
        seen[parent]=true;
        auto cpu=checkpoint;
        auto logits=cpu.step(p.back());
        for (int k=int(std::bit_width(parent))-2;k>=0;--k)
            logits=cpu.step(15+((parent>>k)&1));
        require((logits[16]>logits[15])==(v.one>v.zero),"bit ranking drift");
        for (unsigned b=0;b<2;++b) {
            double error=std::abs(double(logits[15+b])-(b?v.one:v.zero));
            require(error<0.001,"branch score drift");
            worst=std::max(worst,error);
        }
    }
    unsigned rejected=0;
    auto invalid=[&](const Tokens& ids,unsigned cap,unsigned levels) {
        try { search.run(impossible,ids,cap,levels); }
        catch (const std::runtime_error&) { ++rejected; }
    };
    invalid({},5,1); invalid(p,0,5); invalid(p,63,5); invalid(p,5,6);
    invalid(Tokens(124,15),5,1); invalid({151669},5,1);
    require(rejected==6,"invalid admission");
    Task all{{1,2,3,4,5},15};
    auto b=search.run(all,Tokens(123,15),4,0);
    require(b.stop==2 && !b.scores && !b.leaves,"premature answer");
    b=search.run(all,Tokens(123,15),5,0);
    require(b.stop==1 && b.node==63 && b.visits==5,"exact cap");
    auto again=search.run(impossible,p,12,5);
    require(again.stop==2 && again.visits==12 &&
            !std::memcmp(a.events,again.events,12*sizeof(Visit)),"isolation or replay");
    printf("audit,31,62,6,%.9g\n",worst);
}
