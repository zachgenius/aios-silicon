#include "verification_tests.hpp"
#include "hybrid.hpp"
#include <cstdio>
#include <memory>
#include <iostream>
#include <charconv>
#include <cstring>
#include <random>

using namespace engine;
struct Reference {
    Tokens ids;
    std::vector<Vec<vocab>> logits;
    Stop reason=Stop::length;
    Reference(const Weights& w,const Request& r) {
        r.validate();
        auto cpu=std::make_unique<Decoder>(w);
        for (size_t i=0;i+1<r.prompt.size();++i) cpu->step(r.prompt[i]);
        unsigned token=r.prompt.back();
        for (unsigned i=0;i<r.limit;++i) {
            auto& v=logits.emplace_back(cpu->step(token));
            token=std::max_element(v.begin(),v.end())-v.begin();
            ids.push_back(token);
            if (r.stopEnabled && (token==1 || token==2)) { reason=Stop::eos; break; }
        }
    }

    double check(const Engine& e,const Result& got) const {
        require(got.reason==reason && got.ids==ids,"GPU IDs or reason differ from reference");
        e.checkTail(ids.size());
        double worst=0;
        for (size_t t=0;t<ids.size();++t) {
            double error=0,norm=0;
            for (int j=0;j<vocab;++j) {
                double ref=logits[t][j], d=e.debugLogits()[t*vocab+j]-ref;
                error+=d*d;
                norm+=ref*ref;
            }
            double rel=std::sqrt(error/norm);
            require(rel<1e-4,"relative logit error >= 1e-4 or nonfinite");
            worst=std::max(worst,rel);
        }
        return worst;
    }
};

static const char* story="Once upon a time, there was a little girl named Lily.";
static void tests(Engine& e,const Weights& w,const Tokenizer& tok,
                  id<MTLDevice> gpu,id<MTLComputePipelineState> pipe) {
    Request a{tok.encode("")}, b{tok.encode("Lily")};
    require(a.prompt==Tokens{1} && b.prompt==Tokens{1,317},"fixture tokenization");
    require(tok.encode("Café 🌙")==Tokens{1,410,457,412,431,485,410,243,162,143,156},"byte fallback");
    require(tok.encode(story)==Tokens{1,403,407,261,378,432,383,286,261,376,298,315,421,395,317,426},"story encoding");
    std::ifstream fixture("experiments/tiny/expected.txt");
    Reference ra(w,a), rb(w,b);
    for (auto ref:{&ra,&rb}) {
        require(ref->ids.size()==64,"early reference end");
        for (auto id:ref->ids) { unsigned expected; require(bool(fixture>>expected) && expected==id,"fixture mismatch"); }
    }
    auto test=[](Engine& engine,const char* name,const Request& req,const Reference& ref) {
        auto got=engine.generate(req);
        double rel=ref.check(engine,got);
        printf("PASS %s prompt=%zu generated=%zu last=%u stop=%s submissions=%u max_rel_L2=%.3g\n",
               name,req.prompt.size(),got.ids.size(),got.ids.back(),
               got.reason==Stop::eos?"eos":"length",got.submissions,rel);
        return got;
    };
    test(e,"A",a,ra);
    test(e,"B",b,rb);
    test(e,"A_again",a,ra);
    Request text{tok.encode(story),17,4,true};
    test(e,"prefill",text,Reference(w,text));
    Request natural{b.prompt,240,240};
    Reference end(w,natural);
    require(end.ids.size()==224 && end.ids.back()==1,"unexpected natural end");
    test(e,"natural",natural,end);
    natural.interval=31;
    test(e,"partial_last_chunk",natural,end);
    natural.limit=224;
    natural.interval=32;
    test(e,"eos_at_limit",natural,end);
    // Make the ordinary tied output head select ID 2 on the first step.
    auto synthetic=std::make_unique<Weights>();
    synthetic->embed[1][0]=1;
    synthetic->embed[2][0]=2;
    synthetic->final_norm.fill(1);
    Engine fixtureEngine(*synthetic,gpu,pipe);
    auto stop=test(fixtureEngine,"synthetic_eos2",a,Reference(*synthetic,a));
    require(stop.ids==Tokens{2},"EOS2 test failed");
    auto ignore=a;
    ignore.stopEnabled=false;
    ignore.limit=3;
    test(fixtureEngine,"fixed_horizon",ignore,Reference(*synthetic,ignore));
    Request boundary{a.prompt,context,16,false,false};
    test(fixtureEngine,"full_context",boundary,Reference(*synthetic,boundary));
    test(fixtureEngine,"after_full_context",a,Reference(*synthetic,a));
    unsigned rejected=0;
    for (Request bad:std::vector<Request>{{{}},{{1,512}},{{1},0},{{1},64,0},{{1,317},512},{{317}}}) {
        try { e.generate(bad); }
        catch (const std::invalid_argument&) { ++rejected; }
    }
    require(rejected==6,"invalid request accepted");
    test(e,"A_after_eos_and_rejection",a,ra);
    puts("E10 PASS sequential isolation, 6 admission failures and recovery");
}

static void benchmark(Engine& e,const Weights& w,const Tokenizer& tok) {
    // Rotate a shuffled schedule so every policy occupies each slot once per prompt.
    struct Policy { unsigned interval; bool firstOnly; };
    std::array<Policy,12> policies{{
        {1,false},{2,false},{4,false},{8,false},{16,false},{32,false},{64,false},
        {4,true},{8,true},{16,true},{32,true},{64,true}
    }};
    std::mt19937 rng(42);
    std::shuffle(policies.begin(),policies.end(),rng);
    Request prompts[]={{tok.encode("")},{tok.encode(story)}};
    Reference refs[]={Reference(w,prompts[0]),Reference(w,prompts[1])};
    puts("sample,round,slot,prompt,interval,first_only,submits,ids,first_ms,total_ms,gpu_ms,max_gap_ms,max_rel_L2");
    for (int trial=-1;trial<int(policies.size());++trial) {
        for (unsigned slot=0;slot<policies.size();++slot) {
            auto policy=policies[(slot+std::max(0,trial))%policies.size()];
            for (unsigned pass=0;pass<2;++pass) {
                unsigned i=(pass+slot+trial+1)%2;
                Request req=prompts[i];
                req.interval=policy.interval;
                req.firstOnly=policy.firstOnly;
                auto r=e.generate(req);
                auto rel=refs[i].check(e,r);
                unsigned calls=policy.firstOnly+(64-policy.firstOnly+req.interval-1)/req.interval;
                require(r.ids.size()==64 && r.submissions==calls,"unexpected number of submissions");
                if (trial>=0)
                    printf("sample,%d,%u,%zu,%u,%u,%u,%zu,%.6f,%.6f,%.6f,%.6f,%.6g\n",
                           trial,slot,req.prompt.size(),req.interval,unsigned(req.firstOnly),r.submissions,
                           r.ids.size(),r.firstMs,r.totalMs,r.gpuMs,r.maxGapMs,rel);
            }
        }
        fflush(stdout);
    }
    puts("E11 PASS all samples checked against the CPU");
}

static void prefixBenchmark(reasoning::Runner& runner,const Weights& w,const Tokenizer& tok) {
    using namespace reasoning;
    std::string text=story;
    for (int i=1;i<9;++i) text+=" "+std::string(story);
    auto source=tok.encode(text);
    const unsigned lengths[]={1,16,64,128};
    Plan plans[4];
    Output expected[4];
    for (unsigned i=0;i<4;++i) {
        require(source.size()>=lengths[i],"short benchmark input");
        Tokens prompt(source.begin(),source.begin()+lengths[i]);
        plans[i]=Plan::compile(prompt,seed(tok,"Lily"),seed(tok,"Tim"),8,8,278);
        expected[i]=verify(runner,w,plans[i]).out;
    }
    puts("prefill,round,slot,prefix,repeat,steps,tail,wall_ms,gpu_ms");
    for (unsigned round=0;round<=12;++round) {
        for (unsigned pos=0;pos<4;++pos) {
            unsigned i=(pos+round)%4;
            for (unsigned slot=0;slot<2;++slot) {
                bool repeat=(round+i+slot)%2;
                ForkTiming t{repeat};
                auto got=runner.run(plans[i],false,{},&t);
                auto ref=expected[i];
                if (repeat) ref.evaluations+=plans[i].prefix;
                require(!std::memcmp(&got,&ref,sizeof(ref)),"prefix control changed output");
                require(t.wallMs>0 && t.gpuMs>0,"missing timestamps");
                if (round)
                    printf("prefill,%u,%u,%u,%u,%u,%u,%.6f,%.6f\n",round,slot,plans[i].prefix,
                           unsigned(repeat),got.evaluations,got.continued,t.wallMs,t.gpuMs);
            }
        }
        fflush(stdout);
    }
    puts("E17 PASS both paths matched replay, capture off, one dispatch");
}

static unsigned number(const char *s) {
    unsigned n=0;
    auto end=s+std::strlen(s);
    auto r=std::from_chars(s,end,n);
    if (r.ec!=std::errc{} || r.ptr!=end) throw std::invalid_argument("expected unsigned integer");
    return n;
}

static reasoning::Plan compileArgs(const Tokenizer& tok,int count,char** args) {
    using namespace reasoning;
    require(count==3 || count==6,"expected TEXT LEFT RIGHT [HORIZON TAIL BUDGET]");
    return Plan::compile(tok.encode(args[0]),seed(tok,args[1]),seed(tok,args[2]),
                         count==6?number(args[3]):8,count==6?number(args[4]):8,
                         count==6?number(args[5]):128);
}

static int run(int argc,char** argv) {
    NSString *image=nil;
    std::string tokenizer="models/tiny/tok512.bin";
    if (argc>=3 && std::string(argv[1])=="--image") {
        image=[NSString stringWithUTF8String:argv[2]];
        require(image.length>0,"missing image path");
        std::string dir=argv[2];
        tokenizer=dir+"/tok512.bin";
        argc-=2;
        argv+=2;
    }
    // Offline compilation needs the tokenizer only, without a device or weights.
    if (argc>=2 && std::string(argv[1])=="--compile-fork") {
        require(argc==6 || argc==9,"usage: --compile-fork FILE TEXT LEFT RIGHT [HORIZON TAIL BUDGET]");
        Tokenizer tok(tokenizer);
        auto p=compileArgs(tok,argc-3,argv+3);
        std::ofstream file(argv[2],std::ios::binary);
        file.write(reinterpret_cast<const char*>(&p),sizeof(p));
        file.close();
        require(bool(file),"cannot save plan");
        printf("v%u prefix=%u horizon=%u tail=%u max_evaluations=%u kv_rows=%u\n",
               p.version,p.prefix,p.horizon,p.extra,p.evaluations,p.rows);
        return 0;
    }
    auto gpu=MTLCreateSystemDefaultDevice();
    require(gpu!=nil,"no visible Metal GPU");
    if (argc==2 && std::string(argv[1])=="--export") {
        exportPipeline(gpu,[NSURL fileURLWithPath:@"build/pack/decode.archive"]);
        return 0;
    }
    auto w=std::make_unique<Weights>();
    if (image) {
        std::ifstream input(std::string(image.UTF8String)+"/weights.f32",std::ios::binary);
        read(input,*w);
        require(input.peek()==EOF,"wrong packed image length");
    } else load(*w,"models/tiny/stories260K.bin");
    Tokenizer tok(tokenizer);
    if (argc==2 && std::string(argv[1])=="--hybrid-tests") {
        printf("E19 %s stories260K goal-aware DFS\n",gpu.name.UTF8String);
        search::hybridTests(gpu,pipeline(gpu,image,@"search_route"),*w,tok);
        return 0;
    }
    if (argc>=2 && std::string(argv[1])=="--hybrid") {
        require(argc==5 || argc==6,"usage: --hybrid CASE --nodes N | --time-us US [shuffled]");
        require(argc==5 || std::string(argv[5])=="shuffled","expected shuffled");
        bool timed=std::string(argv[3])=="--time-us";
        unsigned limit=number(argv[4]);
        require(limit && (timed || std::string(argv[3])=="--nodes"),"expected positive --nodes or --time-us");
        auto r=search::fixture(tok,number(argv[2]),argc==6,timed?search::fullTree:limit,true);
        search::Runner runner(gpu,pipeline(gpu,image,@"search_route"),*w);
        search::hybridDemo(runner,tok,r,timed?limit:0);
        return 0;
    }
    if (argc==2 && std::string(argv[1])=="--search-tests") {
        printf("E18 %s stories260K one dispatch per DFS\n",gpu.name.UTF8String);
        search::tests(gpu,pipeline(gpu,image,@"search_route"),*w,tok);
        return 0;
    }
    if (argc>=2 && std::string(argv[1])=="--route") {
        require(argc==12,"usage: --route FINISH VISITS WORD=NEIGHBORS ... (eight vertices)");
        auto r=search::parse(tok,number(argv[2]),number(argv[3]),argv+4);
        search::Runner runner(gpu,pipeline(gpu,image,@"search_route"),*w);
        search::demo(runner,tok,r);
        return 0;
    }
    if (argc>=2 && std::string(argv[1])=="--search") {
        require(argc>=3 && argc<=5,"usage: --search CASE [VISITS [shuffled]]");
        require(argc<5 || std::string(argv[4])=="shuffled","expected shuffled");
        auto r=search::fixture(tok,number(argv[2]),argc==5,argc>=4?number(argv[3]):16);
        search::Runner runner(gpu,pipeline(gpu,image,@"search_route"),*w);
        search::demo(runner,tok,r);
        return 0;
    }
    if (argc==2 && std::string(argv[1])=="--prefix-benchmark") {
        reasoning::Runner runner(gpu,pipeline(gpu,image,@"fork_two"),*w);
        prefixBenchmark(runner,*w,tok);
        return 0;
    }
    if (argc==2 && std::string(argv[1])=="--verification-tests") {
        reasoning::Runner runner(gpu,pipeline(gpu,image,@"fork_two"),*w);
        reasoning::verificationTests(runner,*w,tok);
        return 0;
    }
    if (argc>=2 && std::string(argv[1])=="--verify") {
        using namespace reasoning;
        require(argc==5,"usage: --verify STORY LEFT RIGHT");
        auto p=Plan::compile(tok.encode(argv[2]),person(tok,argv[3]),person(tok,argv[4]));
        auto facts=compileFacts(tok,argv[2]);
        Runner runner(gpu,pipeline(gpu,image,@"fork_two"),*w);
        auto out=runner.run(p,false,facts);
        const char* status=out.mask==0 ? "rejected" : out.mask==3 ? "unknown" : "verified";
        printf("owner=%s answer=%s likelihood=%s facts=%u\n",status,
               out.mask==0 ? "none" : argv[3+out.winner],
               argv[3+(out.scores[1]>out.scores[0])],facts.count);
        puts("Only the owner is checked. Generated prose is unchecked.");
        printResult(tok,p,out);
        return out.mask ? 0 : 2;
    }
    if (argc==2 && std::string(argv[1])=="--branches") {
        auto pipe=pipeline(gpu,image,@"fork_two");
        printf("E13/E15 %s FP32 stories260K one dispatch per program\n",gpu.name.UTF8String);
        reasoning::forkTests(gpu,pipe,*w,tok);
        reasoning::Runner runner(gpu,pipe,*w);
        reasoning::ownership(runner,*w,tok);
        return 0;
    }
    if (argc>=2 && (std::string(argv[1])=="--fork" || std::string(argv[1])=="--run-fork")) {
        using namespace reasoning;
        bool replay=std::string(argv[1])=="--run-fork";
        if (replay) require(argc==3,"usage: --run-fork FILE");
        Plan p=replay ? loadPlan(argv[2]) : compileArgs(tok,argc-2,argv+2);
        Runner runner(gpu,pipeline(gpu,image,@"fork_two"),*w);
        printResult(tok,p,runner.run(p));
        return 0;
    }
    auto pipe=pipeline(gpu,image);
    Engine engine(*w,gpu,pipe);
    if (argc==1) {
        printf("E10 %s FP32 stories260K\n",gpu.name.UTF8String);
        tests(engine,*w,tok,gpu,pipe);
        return 0;
    }
    if (argc==2 && std::string(argv[1])=="--benchmark") {
        printf("E11 %s FP32 stories260K validated greedy requests\n",gpu.name.UTF8String);
        benchmark(engine,*w,tok);
        return 0;
    }
    if (argc>=3 && argc<=5 && std::string(argv[1])=="--prompt") {
        const char* interval=argc==5 ? argv[4] : nullptr;
        bool firstOnly=interval && std::strncmp(interval,"1+",2)==0;
        Request req{tok.encode(argv[2]),argc>=4 ? number(argv[3]) : 64u,
                    interval ? number(interval+(firstOnly ? 2 : 0)) : context,firstOnly};
        struct Stream { const Tokenizer& tok; unsigned prev; } stream{tok,req.prompt.back()};
        auto got=engine.generate(req,[](std::span<const unsigned> ids,void *ptr) {
            auto& s=*static_cast<Stream*>(ptr);
            for (auto id:ids) { std::cout<<s.tok.piece(s.prev,id); s.prev=id; }
            std::cout.flush();
        },&stream);
        std::cout<<'\n'<<std::flush;
        fprintf(stderr,"prompt=%zu generated=%zu stop=%s submissions=%u\n",req.prompt.size(),
                got.ids.size(),got.reason==Stop::eos?"eos":"length",got.submissions);
        return 0;
    }
    throw std::invalid_argument("usage: build/decode [--image DIR] [--hybrid CASE (--nodes N | --time-us US) [shuffled] | --hybrid-tests | --search CASE [VISITS [shuffled]] | --search-tests | --route FINISH VISITS WORD=NEIGHBORS ... | --benchmark | --prefix-benchmark | --prompt TEXT [LIMIT [INTERVAL]] | --branches | --verify STORY LEFT RIGHT | --verification-tests | --fork TEXT LEFT RIGHT | --compile-fork FILE TEXT LEFT RIGHT | --run-fork FILE]");
}
int main(int argc,char** argv) { @autoreleasepool {
    try { return run(argc,argv); }
    catch (const std::exception& e) { fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
} }
