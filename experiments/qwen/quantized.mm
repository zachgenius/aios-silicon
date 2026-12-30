// E29–E32 standalone inference and correctness only. Build separately for each format.
#include "metal.hpp"
#include "cpu.hpp"
#include "tokenizer.hpp"
#include <charconv>
#include <filesystem>
#include <iostream>

using namespace qgpu;
static_assert(packed && compiled::embedStride==D/32*qref::blocks::bytes);
static constexpr unsigned formatID=blocks::layered ? L : blocks::mixed ? blocks::mask : compiled::bits;
static constexpr auto original="models/qwen3/model.safetensors";

static unsigned best(const std::vector<float>& v) {
    return unsigned(std::max_element(v.begin(),v.end())-v.begin());
}

static double distance(const float* a,const float* b,unsigned n) {
    double sq=0,err=0;
    for (unsigned i=0;i<n;++i) {
        double x=a[i],delta=x-b[i];
        sq+=x*x;
        err+=delta*delta;
    }
    require(sq>0 && std::isfinite(sq) && std::isfinite(err),"invalid vector");
    return std::sqrt(err/sq);
}

template<class F> static void reject(F action) {
    try { action(); } catch (const std::exception&) { return; }
    throw std::runtime_error("expected admission rejection");
}

static Tokens audit(const char* name,Metal& gpu,qref::CPU& cpu,qref::CPU& bf,
                    const qtext::Tokenizer& tok,const Tokens& prompt,unsigned cap) {
    admit(prompt,cap);
    auto s=gpu.autonomous(prompt,cap,false,true);
    require(s.submissions==1 && s.waits==1 && s.steps==prompt.size()+s.output.size()-1,
            "wrong replay work");
    cpu.reset();
    bf.reset();
    Stats direct;
    double layers=0,logits=0,drift=0;
    unsigned matches=0;
    Tokens output;
    for (unsigned pos=0;pos<s.steps;++pos) {
        // Both CPU paths receive the same history, including quantized selections.
        unsigned id=pos<prompt.size()?prompt[pos]:output.back();
        unsigned next=gpu.batch(&id,1,pos,true,true,direct);
        auto truth=cpu.step(id);
        auto reference=bf.step(id);
        for (unsigned l=0;l<L;++l)
            layers=std::max(layers,distance(cpu.layer(l),gpu.layer(l),D));
        logits=std::max(logits,distance(truth.data(),gpu.output(),V));
        require(layers<1e-3 && logits<1e-3 && best(truth)==next,"packed ARM64/Metal divergence");
        if (pos+1<prompt.size()) continue;
        unsigned index=unsigned(output.size());
        require(next==s.output[index] && std::equal(gpu.output(),gpu.output()+V,gpu.captured(index)),
                "direct and autonomous decode differ");
        unsigned bfNext=best(reference);
        double loss=distance(reference.data(),truth.data(),V);
        matches+=next==bfNext;
        drift=std::max(drift,loss);
        printf("%s,%s,%u,%u,%u,%u,%.9g\n",blocks::layered ? "layer_decision" : blocks::mixed ? "mixed_decision" : "decision",
               name,formatID,index,next,bfNext,loss);
        output.push_back(next);
    }
    require(output==s.output && direct.steps==s.steps,"wrong direct count");
    for (unsigned i=unsigned(output.size());i<64;++i)
        require(std::all_of(gpu.captured(i),gpu.captured(i)+V,[](float v){return std::isnan(v);}),
                "capture beyond stop");
    auto text=tok.decode(output);
    printf("%s,%s,%u,%zu,%u,%zu,%u,%u,%u,%s,%.9g,%.9g,%u,%.9g,",
           blocks::layered ? "layer_request" : blocks::mixed ? "mixed" : "quant",name,formatID,
           prompt.size(),cap,output.size(),s.steps,s.submissions,s.waits,eos(output.back())?"eos":"length",
           layers,logits,matches,drift);
    for (unsigned char c:text) printf("%02x",unsigned(c));
    puts("");
    fflush(stdout);
    return output;
}

static void check(const std::string& root,const qtext::Tokenizer& tok,NSData* image) {
    verified(original,1503300328,compiled::original);
    qref::CPU cpu(image),bf(original);
    Metal gpu(root);
    reject([&]{gpu.autonomous({},1);});
    reject([&]{gpu.autonomous({17},0);});
    reject([&]{gpu.autonomous({17},65);});
    reject([&]{gpu.autonomous({151669},1);});
    reject([&]{gpu.autonomous(Tokens(128,17),1);});
    reject([&]{gpu.autonomous(Tokens(65,17),64);});
    reject([&]{tok.encode(std::string(4097,'x'),false);});
    reject([&]{tok.encode("<|im_end|>",true);});
    admit(Tokens(127,17),1);
    admit(Tokens(64,17),64);
    gpu.testImmediateEOS(151643);
    gpu.testImmediateEOS(151645);
    const auto raw=tok.encode("The capital of France is",false);
    const auto chat=tok.encode("What is 2 + 2? Answer with one digit.",true);
    auto a=audit("raw",gpu,cpu,bf,tok,raw,4);
    audit("chat",gpu,cpu,bf,tok,chat,16);
    require(gpu.autonomous(raw,4).output==a,"A/B/A drift");
    printf("%s=%u admission=8 boundaries=2 immediate_eos=2 isolation=1\n",
           blocks::sensitivity ? "E32 PASS layers" : blocks::layered ? "E31 PASS layers" : blocks::mixed ? "E30 PASS mask" : "E29 PASS bits",formatID);
}

static int run(int argc,char** argv) {
    auto root=std::filesystem::canonical(argv[0]).parent_path().string();
    std::string mode=argc>1 ? argv[1] : "";
    if (argc==2 && mode=="--export") { exportArchive(root); return 0; }
    bool cpuOnly=mode=="--cpu",direct=mode=="--sync";
    int off=(cpuOnly || direct)?2:1;
    bool tests=argc==2 && mode=="--check";
    if (off==2 && argc>2) mode=argv[2];
    require(tests || ((mode=="--raw" || mode=="--chat") && (argc==off+2 || argc==off+3)),
            "usage: qwen [--cpu|--sync] (--raw|--chat) TEXT [LIMIT] or qwen --check");
    auto path=root+"/tokenizer.json";
    verified(path,11422654,compiled::tokens);
    qtext::Tokenizer tok(path);
    auto weights=[&] {return verified(root+"/"+compiled::weightFile,compiled::bytes,compiled::sha);};
    if (tests) { check(root,tok,weights()); return 0; }
    unsigned cap=32;
    if (argc==off+3) {
        auto text=argv[off+2],end=text+std::strlen(text);
        auto parsed=std::from_chars(text,end,cap);
        require(parsed.ec==std::errc{} && parsed.ptr==end,"expected unsigned length");
    }
    auto prompt=tok.encode(argv[off+1],mode=="--chat");
    admit(prompt,cap);
    Tokens output;
    if (cpuOnly) {
        qref::CPU cpu(weights());
        unsigned next=0;
        for (unsigned id:prompt) next=best(cpu.step(id));
        output.push_back(next);
        while (!eos(next) && output.size()<cap) output.push_back(next=best(cpu.step(next)));
    } else {
        Metal engine(root);
        auto stats=direct?engine.generate(prompt,cap):engine.autonomous(prompt,cap);
        output=stats.output;
        fprintf(stderr,"commands=%u waits=%u steps=%u\n",stats.submissions,stats.waits,stats.steps);
    }
    fprintf(stderr,"%s=%u backend=%s prompt=%zu generated=%zu stop=%s\n",
            blocks::layered ? "layers" : blocks::mixed ? "mixed_mask" : "bits",formatID,
            cpuOnly?"arm64":direct?"direct":"autonomous",prompt.size(),output.size(),
            eos(output.back())?"eos":"length");
    std::cout<<tok.decode(output)<<"\n";
    return 0;
}

int main(int argc,char** argv) { @autoreleasepool {
    try { return run(argc,argv); }
    catch (const std::exception& e) { fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
} }
