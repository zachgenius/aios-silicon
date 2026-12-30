#include "../qwen/metal.hpp"
#include "../qwen/cpu.hpp"
#include "../qwen/tokenizer.hpp"
#include "cpu.hpp"
#include <iostream>
#include <iomanip>
#include <cstdlib>
#include "native.hpp"
#ifdef AOT_VM
#include "../aot/image.hpp"
#include <filesystem>
#endif

namespace qgpu {
using namespace rvm;
#ifdef AOT_VM
using VMModel=qaot::Image;
static std::string modelDir;
#else
using VMModel=Metal;
static const std::string modelDir="build/qwen";
#endif

struct VMDevice {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> vm;
    id<MTLBuffer> program;
    std::unique_ptr<VMModel> model;
    Replay second;

    id<MTLComputePipelineState> score=nil;
    VMDevice(const Image& p,bool needsModel,bool full=false) {
        if (needsModel) {
            model=std::make_unique<VMModel>(modelDir);
            gpu=model->gpu;
            queue=model->queue;
#ifndef AOT_VM
            if (p.prompts==2) model->recordStep(second,false,false);
#endif
        } else {
            gpu=MTLCreateSystemDefaultDevice();
            queue=[gpu newCommandQueue];
        }
        require(queue!=nil,"missing Metal queue");
#ifdef AOT_VM
        vm=interpreterPipeline(gpu,true,modelDir);
        if (needsModel && !full) score=interpreterPipeline(gpu,true,modelDir,true);
#else
        (void)full;
        const char* setting=std::getenv("AIOS_VM_ARCHIVE");
        std::string path=setting?setting:"0";
        require(path=="0" || path=="1","expected AIOS_VM_ARCHIVE=0 or 1");
        vm=interpreterPipeline(gpu,path=="1");
#endif
        program=[gpu newBufferWithBytes:&p length:sizeof(p) options:MTLResourceStorageModeShared];
        require(program && vm,"cannot create VM pipeline");
        fprintf(stderr,"vm device=%s state_bytes=%zu\n",gpu.name.UTF8String,sizeof(State));
    }

    void execute(const Image& p,const std::vector<Request>& jobs,std::vector<State>& results) {
        unsigned stride=p.prompts?1:unsigned(jobs.size());
        unsigned slots=model?p.prompts:0;
        auto states=[gpu newBufferWithLength:stride*sizeof(State) options:MTLResourceStorageModeShared];
        auto dummy=[gpu newBufferWithLength:4 options:MTLResourceStorageModeShared];
        require(states && dummy,"cannot allocate VM buffers");
#ifdef AOT_VM
        if (model) {
            model->recordStep(model->replay,false,score,program,states);
            if (slots==2) model->recordStep(second,false,score,program,states);
            fprintf(stderr,"VM score_commands=%u rows=%u slots=%u\n",
                    model->replay.cursor,score?4:V,slots);
        }
#endif
        ReplayLimits cfg{};
        if (model) {
            cfg.prefix=model->replay.prefixCommands;
            cfg.score=model->replay.scoreCommands;
            for (unsigned i=0;i<slots;++i) {
                auto& r=i?second:model->replay;
                require(cfg.prefix>0 && cfg.prefix<cfg.score && cfg.score<=r.cursor &&
                        r.prefixCommands==cfg.prefix && r.scoreCommands==cfg.score,"invalid score range");
            }
            fprintf(stderr,"VM replay prefix=%u score=%u\n",cfg.prefix,cfg.score);
        }
        auto buf=static_cast<State*>(states.contents);
        for (unsigned base=0;base<jobs.size();base+=stride) @autoreleasepool {
            for (unsigned j=0;j<stride;++j) buf[j]=jobs[base+j].state;
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            require(e!=nil,"no encoder");
            if (score) {
                [e useResource:program usage:MTLResourceUsageRead];
                [e useResource:states usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            }
            for (unsigned phase=0;phase<=slots;++phase) {
                if (phase) {
                    unsigned slot=phase-1;
                    auto& tape=slot?second:model->replay;
                    auto& ids=jobs[base].ids[slot];
                    tape.reset(ids,1,false);
                    model->bindReplay(e,tape);
                    for (unsigned k=0;k<ids.size();++k) {
                        NSUInteger offset=(2*slot+(k+1==ids.size()))*
                                          sizeof(MTLIndirectCommandBufferExecutionRange);
                        [e executeCommandsInBuffer:tape.program indirectBuffer:states indirectBufferOffset:offset];
                    }
                }
                cfg.phase=phase;
                [e setComputePipelineState:vm];
                [e setBuffer:program offset:0 atIndex:0];
                [e setBuffer:states offset:0 atIndex:1];
                [e setBuffer:(model?model->logits:dummy) offset:0 atIndex:2];
                [e setBytes:&cfg length:sizeof(cfg) atIndex:3];
                [e dispatchThreads:MTLSizeMake(stride,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            }
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted) NSLog(@"%@",cmd.error);
            require(cmd.status==MTLCommandBufferStatusCompleted,"VM command failed");
            for (unsigned i=0;i<slots;++i) {
                auto& tape=i?second:model->replay;
                bool active=buf[0].mask&(1u<<i);
                const auto* ranges=buf[0].ranges+4*i;
                require(!ranges[0] && !ranges[2] && ranges[1]==(active?cfg.prefix:0) &&
                        ranges[3]==(active?cfg.score:0),"model range drift");
                require(tape.state().pos==(active?jobs[base].state.lens[i]:0),"model work drift");
            }
            results.insert(results.end(),buf,buf+stride);
        }
        fprintf(stderr,"vm submissions=%zu waits=%zu\n",jobs.size()/stride,jobs.size()/stride);
    }
};
}

namespace rvm {
std::vector<Request> readRequests(const Image& p) {
    std::unique_ptr<qtext::Tokenizer> tok;
    if (p.prompts) {
        std::string path=qgpu::modelDir+"/tokenizer.json";
        qgpu::verified(path,11422654,compiled::tokens);
        tok=std::make_unique<qtext::Tokenizer>(path);
    }
    std::vector<Request> jobs;
    std::string line;
    while (std::getline(std::cin,line)) {
        check(jobs.size()<(p.prompts?64u:2048u) && line.size()<=4608,"batch or line too large");
        Request job;
        auto& s=job.state;
        check(std::count(line.begin(),line.end(),'\t')==p.prompts,"wrong prompt count");
        std::istringstream fields(line);
        std::string part;
        std::getline(fields,part,'\t');
        std::istringstream args(part);
        for (unsigned i=0;i<=p.inputs;++i) {
            std::string word;
            check(bool(args>>word),"missing input");
            unsigned v;
            auto result=std::from_chars(word.data(),word.data()+word.size(),v);
            check(result.ec==std::errc{} && result.ptr==word.data()+word.size(),"expected uint32");
            if (!i) { check(v<=128,"forward allowance exceeds 128"); s.budget=v; }
            else s.args[i-1]=v;
        }
        check(!(args>>part),"extra input");
        unsigned total=p.prompts,bytes=0;
        for (unsigned i=0;i<p.prompts;++i) {
            check(bool(std::getline(fields,part,'\t')) && !part.empty(),"empty prompt");
            bytes+=part.size();
            job.ids[i]=tok->encode(part,false);
            qgpu::admit(job.ids[i],1);
            s.lens[i]=unsigned(job.ids[i].size());
            total+=s.lens[i];
        }
        check(bytes<=4096 && total<=128,"combined prompt capacity");
        for (unsigned i=0;i<p.length;++i) if (p.code[i].op==op_score)
            for (unsigned j=0;j<4;++j) check(s.args[p.code[i].c+j]<151669,"invalid vocabulary ID");
        jobs.push_back(std::move(job));
    }
    check(!jobs.empty(),"empty batch");
    return jobs;
}

bool same(const State& a,const State& b) {
    if (a.status!=b.status || a.steps!=b.steps || a.peak!=b.peak || a.backs!=b.backs ||
        a.mask!=b.mask || a.forwards!=b.forwards || a.count!=b.count ||
        !std::equal(a.out,a.out+a.count,b.out)) return false;
    for (unsigned j=0;j<8;++j)
        if (!(std::abs(std::bit_cast<float>(a.scores[j])-std::bit_cast<float>(b.scores[j]))<.001f))
            return false;
    return true;
}
int run(int argc,char** argv) {
    bool full=false;
#ifdef AOT_VM
    qgpu::modelDir=std::filesystem::canonical(argv[0]).parent_path().string();
    if (argc==2 && std::string(argv[1])=="--export") { qgpu::exportVM(qgpu::modelDir,true); return 0; }
#else
    if (argc==2 && std::string(argv[1])=="--export") { qgpu::exportVM(); return 0; }
#endif
    check(argc==3,"usage: vm cpu|gpu|check image.rvm < requests.tsv");
    std::string mode=argv[1];
#ifdef AOT_VM
    if (mode=="gpu-full") { mode="gpu"; full=true; }
#endif
    check(mode=="cpu" || mode=="gpu" || mode=="check","invalid mode");
    auto image=load(argv[2]);
    auto jobs=readRequests(image);
    // Admitted prompts are nonempty. No score can succeed at zero allowance.
    const bool needsModel=image.prompts && std::any_of(jobs.begin(),jobs.end(),
        [](const Request& job){ return job.state.budget!=0; });
    std::vector<State> arm,metal;
    if (mode!="gpu") @autoreleasepool {
        std::unique_ptr<qref::CPU> cpu;
        if (needsModel) {
#ifdef AOT_VM
            auto parts=[NSMutableArray array];
            for(auto seg:compiled::segments)
                [parts addObject:qgpu::verified(qgpu::modelDir+"/"+seg.name,seg.length,seg.sha)];
            cpu=std::make_unique<qref::CPU>(parts);
#else
            std::string path="models/qwen3/model.safetensors";
            qgpu::verified(path,1503300328,compiled::original);
            cpu=std::make_unique<qref::CPU>(path);
#endif
        }
        for (auto& job:jobs) arm.push_back(runCPU(image,job,[&](const IDs& ids) {
            check(bool(cpu),"unexpected model call");
            cpu->reset();
            for (size_t i=1;i<ids.size();++i) cpu->step(ids[i-1],nullptr,nullptr,false);
            return cpu->step(ids.back());
        }));
    }
    if (mode!="cpu") qgpu::VMDevice(image,needsModel,full).execute(image,jobs,metal);
    bool failed=false;
    for (size_t i=0;i<jobs.size();++i) {
        const auto& s=mode=="cpu"?arm.at(i):metal.at(i);
        check(s.status>=Done && s.status<=Numeric && !s.waiting && s.steps<=image.steps &&
              s.count<=image.outputs && s.peak<=image.depth && s.forwards<=jobs[i].state.budget &&
              (s.status==Done || !s.count),"bad terminal state");
        if (mode=="check") check(same(arm.at(i),s),"CPU and GPU disagree");
        failed|=s.status!=Done;
        std::cout<<"result,"<<i<<','<<s.status<<','<<s.steps<<','<<s.peak<<','<<s.backs
                 <<','<<s.mask<<','<<s.forwards<<','<<s.count;
        for (unsigned k=0;k<s.count;++k) std::cout<<','<<s.out[k];
        if (image.prompts) for (auto x:s.scores) std::cout<<','<<std::setprecision(9)<<std::bit_cast<float>(x);
        std::cout<<'\n';
    }
    return failed?2:0;
}
}
int main(int argc,char** argv) {
    @autoreleasepool {
        try { return rvm::run(argc,argv); }
        catch (const std::exception& e) { std::cerr<<"vm: "<<e.what()<<'\n'; return 1; }
    }
}
