#include "metal.hpp"
#include "cpu.hpp"
#include "tokenizer.hpp"
#include <charconv>
#include <filesystem>
#include <iostream>
#include <memory>

using namespace qgpu;
using qtext::Tokenizer;
constexpr const char* original="models/qwen3/model.safetensors";
constexpr const char* raw="The capital of France is";
constexpr const char* chat="What is 2 + 2? Answer with one digit.";

constexpr const char* pens="A shop has 3 boxes with 8 pens each. It sells 7 pens. "
                           "How many pens remain? Give only the number.";

static unsigned number(std::string_view text) {
    unsigned n;
    auto end=text.data()+text.size();
    auto parsed=std::from_chars(text.data(),end,n);
    require(parsed.ec==std::errc{} && parsed.ptr==end,"expected unsigned length");
    return n;
}

static double relative(const float* truth,const float* result,unsigned n) {
    double energy=0,error=0;
    for (unsigned i=0;i<n;++i) {
        double x=truth[i],d=x-result[i];
        energy+=x*x;
        error+=d*d;
    }
    double rel=std::sqrt(error/energy);
    if (!(rel<1e-3)) {
        fprintf(stderr,"relative L2=%.9g\n",rel);
        throw std::runtime_error("numeric validation failed");
    }
    return rel;
}

static unsigned argmax(const std::vector<float>& logits) {
    return std::max_element(logits.begin(),logits.end())-logits.begin();
}

static Tokens audit(const char* tag,Metal& gpu,qref::CPU& cpu,const Tokens& prompt,unsigned limit,
                    bool benchmarkCase=false) {
    admit(prompt,limit);
    auto device=gpu.autonomous(prompt,limit,false,true);
    double autoErr=0,directErr=0;
    cpu.reset();
    Stats stats;
    Tokens result;
    double layers=0,head=0;
    for (unsigned pos=0;pos<prompt.size()+limit-1;++pos) {
        unsigned id=pos<prompt.size()?prompt[pos]:result.back();
        unsigned next=gpu.batch(&id,1,pos,true,true,stats);
        auto ref=cpu.step(id);
        for (unsigned l=0;l<L;++l)
            layers=std::max(layers,relative(cpu.layer(l),gpu.layer(l),D));
        head=std::max(head,relative(ref.data(),gpu.output(),V));
        if (argmax(ref)!=next) {
            fprintf(stderr,"position=%u cpu=%u gpu=%u\n",pos,argmax(ref),next);
            throw std::runtime_error("greedy divergence");
        }
        if (pos+1>=prompt.size()) {
            auto captured=gpu.captured(unsigned(result.size()));
            autoErr=std::max(autoErr,relative(ref.data(),captured,V));
            directErr=std::max(directErr,relative(gpu.output(),captured,V));
            result.push_back(next);
            if (eos(next)) break;
        }
    }
    require(device.output==result && device.steps==stats.steps && device.submissions==1 &&
            device.waits==1,"autonomous replay drift");
    for (unsigned i=result.size();i<64;++i) {
        auto v=gpu.captured(i);
        require(std::all_of(v,v+V,[](float x){return std::isnan(x);}),"logits beyond stop");
    }
    printf("E22 numeric=%s selected=%zu logits=%zu cpu_rel=%.9g direct_rel=%.9g\n",
           tag,result.size(),result.size()*V,autoErr,directErr);
    auto serving=gpu.generate(prompt,limit);
    require(serving.output==result,"batched prefill or capture drift");
    printf("%s%s prompt=%zu generated=%zu positions=%u layers=%u logits=%u max_layer=%.8g max_logits=%.8g stop=%s ids=",
           benchmarkCase?"E22 parity=":"E20 parity=",tag,prompt.size(),result.size(),stats.submissions,
           stats.submissions*L,stats.submissions*V,
           layers,head,eos(result.back())?"eos":"length");
    for (unsigned v:result) printf("%u,",v);
    puts("");
    return result;
}

template<class F> static void reject(F action) {
    try { action(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid input accepted");
}

static void capProbe(Metal& gpu,const Tokenizer& tok) {
    const char* questions[]={chat,pens};
    constexpr unsigned limits[]={8,32,64};
    puts("qcap,case,round,slot,limit,prompt,generated,stop,first_ms,total_ms,ids,hex");
    for (unsigned i=0;i<2;++i) {
        auto prompt=tok.encode(questions[i],true);
        auto full=gpu.generate(prompt,64).output;
        for (unsigned round=0;round<3;++round) for (unsigned slot=0;slot<3;++slot) {
            unsigned cap=limits[(round+slot)%3];
            auto r=gpu.generate(prompt,cap);
            require(r.output.size()==std::min(size_t(cap),full.size()) &&
                    std::equal(r.output.begin(),r.output.end(),full.begin()),"cap changed prefix");
            printf("qcap,%u,%u,%u,%u,%zu,%zu,%s,%.6f,%.6f,",i,round,slot,cap,prompt.size(),
                   r.output.size(),eos(r.output.back())?"eos":"length",r.firstMs,r.totalMs);
            for (auto id:r.output) printf("%u ",id);
            printf(",");
            for (unsigned char ch:tok.decode(r.output)) printf("%02x",unsigned(ch));
            puts("");
        }
    }
    puts("E21 PASS 18 fixed-cap requests match the warm 64-ID prefixes");
}

#include "comparison.hpp"
#include "gate.hpp"
#include "projections.hpp"

static void tests(Metal& gpu,const Tokenizer& tok) {
    const Tokens a=tok.encode(raw,false),b=tok.encode(chat,true);
    // Independent fixtures from tokenizer.json via tokenizers 0.23.3 plus the supplied chat template.
    require(a==Tokens{785,6722,315,9625,374} &&
            b==Tokens{151644,872,198,3838,374,220,17,488,220,17,30,21806,448,825,15723,13,
                      151645,198,151644,77091,198,151667,271,151668,271} &&
            tok.encode("Cafe\u0301, 世界! 😃",false)==Tokens{34,2577,963,11,220,99489,0,26525,225} &&
            tok.decode({108386,3837,99489,6313,151643,17})=="你好，世界！","tokenizer fixture mismatch");
    reject([&]{tok.encode("<|im_end|>",true);});
    reject([&]{tok.encode(std::string(4097,'A'),false);});
    reject([&]{tok.decode({151669});});
    puts("E20 PASS tokenizer raw, chat, NFC, Unicode, EOS and malformed input");
    verified(original,1503300328,compiled::original);
    qref::CPU cpu(original);
    auto first=audit("raw",gpu,cpu,a,12);
    auto second=audit("chat",gpu,cpu,b,32);
    auto escaped=tok.decode(second);
    for (size_t i=0;(i=escaped.find('\n',i))!=std::string::npos;i+=2) escaped.replace(i,1,"\\n");
    std::cout<<"E20 raw text="<<tok.decode(first)<<"\nE20 chat text="<<escaped<<"\n";
    require(eos(second.back()),"chat did not exercise EOS");
    require(first.size()==12 && !eos(first.back()),"raw length control failed");
    reject([&]{gpu.generate({},1);});
    reject([&]{gpu.generate(a,0);});
    reject([&]{gpu.generate(a,65);});
    reject([&]{gpu.generate({151669},1);});
    reject([&]{gpu.generate(Tokens(128,17),1);});
    reject([&]{gpu.generate(Tokens(65,17),64);});
    auto edge=gpu.generate(Tokens(127,17),1);
    require(edge.output.size()==1 && edge.submissions==16,"capacity control failed");
    require(gpu.generate(a,12).output==first,"request isolation failed");
    puts("E20 PASS length, EOS, six request rejections, exact capacity, A/B/A reuse");
    // Warm 12-ID requests with no per-step logit capture. Decode excludes the prefill-selected first ID.
    puts("qtime,trial,prompt,generated,commands,first_ms,total_ms,gpu_ms,decode_tps");
    gpu.generate(a,12);
    for (unsigned j=0;j<9;++j) {
        Stats r=gpu.generate(a,12);
        require(r.output==first && r.totalMs>r.firstMs && r.gpuMs>0,"timing drift");
        printf("qtime,%u,%zu,%zu,%u,%.6f,%.6f,%.6f,%.6f\n",j,a.size(),r.output.size(),r.submissions,
               r.firstMs,r.totalMs,r.gpuMs,(r.output.size()-1)*1000/(r.totalMs-r.firstMs));
    }
    puts("E20 PASS nine native generation trials");
}

static int run(int argc,char** argv) {
    const auto image=std::filesystem::canonical(argv[0]).parent_path().string();
    std::string mode=argc>=2?argv[1]:"";
    if (mode=="--export" && argc==2) { exportArchive(image); return 0; }
    bool cpuOnly=mode=="--cpu";
    bool direct=mode=="--sync";
    bool specific=mode=="--gate-fixed" || mode=="--gate-fused" || mode=="--gate-generic";
    Gate gate=Gate::Preferred;
    if (direct || mode=="--gate-generic") gate=Gate::Generic;
    if (mode=="--gate-fixed") gate=Gate::Fixed;
    if (mode=="--gate-fused") gate=Gate::Fused;
    Projections projections;
    bool project=mode=="--e27" || mode=="--qkv-pair" || mode=="--vocab-pair";
    if (project) {
        gate=Gate::Fixed;
        if (mode=="--qkv-pair") projections.qkv=Dot::Pair;
        if (mode=="--vocab-pair") projections.vocab=Dot::Pair;
    }
    int offset=(cpuOnly || direct || specific || project) ? 2 : 1;
    if (offset==2 && argc>2) mode=argv[2];
    bool calibrate=mode=="--projection-calibrate" && offset==1 && argc==2;
    bool evaluate=mode=="--projection-test" && offset==1 && argc==2;
    bool probe=mode=="--gate-test" && offset==1 && argc==2;
    bool benchmark=mode=="--benchmark" && offset==1 && argc==2;
    bool test=mode=="--test" && offset==1 && argc==2;
    require(calibrate || evaluate || probe || benchmark || test || ((mode=="--raw" || mode=="--chat") && (argc==offset+2 || argc==offset+3)),
            "usage: qwen [--cpu|--sync|--gate-generic|--gate-fixed|--gate-fused|--e27|--qkv-pair|--vocab-pair]"
            " (--raw|--chat) TEXT [LIMIT] or qwen --test | --benchmark | --gate-test"
            " | --projection-calibrate | --projection-test");
    auto tokenizer=image+"/tokenizer.json";
    verified(tokenizer,11422654,compiled::tokens);
    Tokenizer tok(tokenizer);
    if (calibrate || evaluate) {
        projectionTest(image,tok,calibrate);
        return 0;
    }
    if (probe) {
        gateTest(image,tok);
        return 0;
    }
    if (benchmark) {
        Metal gpu(image);
        comparison(gpu,tok);
        return 0;
    }
    if (test) {
        Metal gpu(image);
        tests(gpu,tok);
        capProbe(gpu,tok);
        comparison(gpu,tok);
        return 0;
    }
    auto prompt=tok.encode(argv[offset+1],mode=="--chat");
    unsigned limit=argc==offset+3 ? number(argv[offset+2]) : 32;
    admit(prompt,limit);
    Tokens result;
    if (cpuOnly) {
        verified(original,1503300328,compiled::original);
        qref::CPU cpu(original);
        unsigned id=0;
        for (unsigned v:prompt) id=argmax(cpu.step(v));
        result.push_back(id);
        while (!eos(id) && result.size()<limit) {
            id=argmax(cpu.step(id));
            result.push_back(id);
        }
    } else {
        Metal gpu(image,gate,projections);
        auto s=direct?gpu.generate(prompt,limit):gpu.autonomous(prompt,limit);
        result=s.output;
        fprintf(stderr,"mode=%s commands=%u waits=%u steps=%u first_visible_ms=%.3f total_ms=%.3f\n",
                direct?"sync":"autonomous",s.submissions,s.waits,s.steps,s.firstMs,s.totalMs);
    }
    fprintf(stderr,"backend=%s prompt=%zu generated=%zu stop=%s\n",cpuOnly?"arm64":"metal",
            prompt.size(),result.size(),eos(result.back())?"eos":"length");
    std::cout<<tok.decode(result)<<"\n";
    return 0;
}

int main(int argc,char** argv) { @autoreleasepool {
    try { return run(argc,argv); }
    catch (const std::exception& e) { fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
} }
