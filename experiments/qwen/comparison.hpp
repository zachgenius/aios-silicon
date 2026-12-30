#pragma once
// E22 validation and paired timing. Included by main.mm after the E20 oracle.
struct Workload {
    const char* name;
    Tokens prompt;
    unsigned cap;
    Tokens expected;
};

static void limits(Metal& gpu,const Tokenizer& tok,const Tokens& a,const Tokens& b) {
    gpu.testImmediateEOS(151643);
    gpu.testImmediateEOS(151645);
    reject([&]{gpu.autonomous({},1);});
    reject([&]{gpu.autonomous(a,0);});
    reject([&]{gpu.autonomous(a,65);});
    reject([&]{gpu.autonomous({151669},1);});
    reject([&]{gpu.autonomous(Tokens(128,17),1);});
    reject([&]{gpu.autonomous(Tokens(65,17),64);});
    reject([&]{tok.encode(std::string(4097,'x'),true);});
    auto originalAnswer=gpu.autonomous(a,12).output;
    auto exact=gpu.autonomous(b,13);
    require(exact.output.size()==13 && eos(exact.output.back()),"EOS at cap");
    for (unsigned length:{64u,127u}) {
        Tokens prompt(length,17);
        auto x=gpu.autonomous(prompt,128-length);
        require(x.output==gpu.generate(prompt,128-length).output && x.submissions==1 &&
                x.steps==length+x.output.size()-1,"capacity check failed");
    }
    require(gpu.autonomous(a,12).output==originalAnswer,"cache isolation after full request");
    puts("E22 PASS both immediate EOS, EOS at cap, seven admission failures, exact capacity, A/B/A");
}

static void comparison(Metal& gpu,const Tokenizer& tok) {
    const auto a=tok.encode(raw,false), b=tok.encode(chat,true);
    Workload jobs[]={{"short",a,12,{}},{"long",a,64,{}},{"early",b,32,{}},
                     {"pens",tok.encode(pens,true),64,{}}};
    limits(gpu,tok,a,b);
    verified(original,1503300328,compiled::original);
    {
        qref::CPU cpu(original);
        for (auto& job:jobs) {
            job.expected=audit(job.name,gpu,cpu,job.prompt,job.cap,true);
            fflush(stdout);
        }
    }
    require(jobs[0].expected==gpu.autonomous(a,12).output && jobs[1].expected.size()==64 &&
            jobs[2].expected==gpu.autonomous(b,13).output && jobs[3].expected.size()==52,"fixed workload drift");

    constexpr const char* policies[]={"direct","replay","auto"};
    constexpr unsigned order[][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
    auto trial=[&](const Workload& job,unsigned mode) {
        Stats s=mode==0 ? gpu.generate(job.prompt,job.cap) :
                            gpu.autonomous(job.prompt,job.cap,mode==1);
        unsigned count=unsigned(job.expected.size());
        unsigned commands=mode==0 ? (unsigned(job.prompt.size())+7)/8+count-1 : mode==1?count:1;
        require(s.output==job.expected && s.steps==job.prompt.size()+count-1 &&
                s.submissions==commands && s.waits==commands,"trial changed output or work");
        require(s.firstMs>0 && s.firstMs<=s.totalMs && s.gpuMs>0,"invalid timing sample");
        return s;
    };
    for (const auto& job:jobs) for (unsigned p=0;p<3;++p) trial(job,p);
    puts("qpair,round,index,slot,task,policy,prompt,cap,count,stop,steps,commits,waits,visible_ms,total_ms,gpu_ms");
    for (unsigned r=0;r<6;++r) {
        for (unsigned index=0;index<4;++index) {
            unsigned j=(index+r)%4;
            auto& job=jobs[j];
            for (unsigned slot=0;slot<3;++slot) {
                unsigned p=order[(r+j)%6][slot];
                auto s=trial(job,p);
                printf("qpair,%u,%u,%u,%s,%s,%zu,%u,%zu,%s,%u,%u,%u,%.6f,%.6f,%.6f\n",r,index,slot,
                       job.name,policies[p],job.prompt.size(),job.cap,s.output.size(),
                       eos(s.output.back())?"eos":"length",s.steps,s.submissions,s.waits,
                       s.firstMs,s.totalMs,s.gpuMs);
            }
            fflush(stdout);
        }
    }
    puts("E22 PASS 72 matched native trials");
}
