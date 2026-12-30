// Stage counters measure groups inside the original command buffers. No CPU
// reads until both first selection and feedback have already been timed.
#import <Metal/Metal.h>
#include "pair.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <mutex>
#include <vector>
#include <cmath>
using namespace std;
namespace {
void need(bool ok,const char *what) {
    if(!ok){fprintf(stderr,"pair failure %s\n",what);abort();}
}
struct Cmd {
    id<MTLCommandBuffer> buffer;
    bool decode;
};
struct Stage {unsigned cmd; char kind;};
constexpr unsigned slots=2048, pages=12;
id<MTLCounterSampleBuffer> samples[pages];
vector<Cmd> commands;
vector<Stage> stages;
mutex gate;
double tick;
bool active,feedback,selected;
unsigned request,trial;
string mode;

void setup(){
    mode=getenv("PAIR_MODE")?getenv("PAIR_MODE"):"whole";
    need(mode=="whole" || mode=="full" || mode=="sample" || mode=="attention" || mode=="feedback","mode");
    auto d=MTLCreateSystemDefaultDevice();
    need([d supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary],"stage");
    auto desc=[MTLCounterSampleBufferDescriptor new];
    for(id<MTLCounterSet> set in d.counterSets){
        fprintf(stderr,"counter %s\n",set.name.UTF8String);
        if([set.name isEqual:MTLCommonCounterSetTimestamp])desc.counterSet=set;
    }
    desc.storageMode=MTLStorageModeShared;
    desc.sampleCount=2*slots;
    for(auto& buffer:samples){
        buffer=[d newCounterSampleBufferWithDescriptor:desc error:nullptr];
        need(buffer,"timestamp buffer");
    }
    MTLTimestamp cpu,a,b;
    auto t=chrono::steady_clock::now();
    [d sampleTimestamps:&cpu gpuTimestamp:&a];
    [NSThread sleepForTimeInterval:.1];
    [d sampleTimestamps:&cpu gpuTimestamp:&b];
    tick=chrono::duration<double,milli>(chrono::steady_clock::now()-t).count()/(b-a);
    need(b>a && isfinite(tick) && tick>0,"clock");
    fprintf(stderr,"meter %s ns/tick %.8f dispatch=%d\n",mode.c_str(),tick*1e6,
        [d supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]);
    stages.reserve(pages*slots);
    commands.reserve(512);
}
}
void pair_begin(){
    if(!tick)setup();
    need(!active && commands.empty() && stages.empty(),"start");
    trial=request?request-1:0;
    if(const char* plan=getenv("PAIR_PLAN")){
        need(strlen(plan)==25 && request<25,"plan length");
        trial=request?(request-1)/3:0;
        char tag=plan[request];
        need(tag=='w' || tag=='f' || tag=='s',"plan");
        mode=tag=='s'?"sample":tag=='f'?"full":"whole";
        fprintf(stderr,"plan %u %u %s\n",request,trial,mode.c_str());
    }
    active=true;
    pair_phase(0,0);
}
void pair_phase(int decode,unsigned offset){
    feedback=decode;
    // One eighth of prompt blocks and one of 31 feedback steps in sample mode.
    // The base worker encodes all feedback steps in a single command buffer.

    selected=mode!="whole" && (decode ? offset==(trial*7+3)%31 :
        mode!="sample" || offset/512==trial%8);
}
void pair_register(PairPass* p,id<MTLCommandBuffer> cmd,bool concurrent){
    lock_guard<mutex> lock(gate);
    p->concurrent=concurrent;
    // Feedback-only mode leaves the entire prompt unsplit.
    p->measured=active && mode!="whole" && (mode!="feedback" || feedback);
    if(active){
        p->command=unsigned(commands.size());
        commands.push_back({cmd,feedback});
    }
}
id<MTLComputeCommandEncoder> pair_enter(PairPass* p,id<MTLComputeCommandEncoder> prev,char kind){
    if(!p->measured)return prev;
    // Keep all non-attention work together, even across token boundaries.
    if(mode=="feedback")kind=selected && kind=='A'?'A':'R';
    else if(!selected)kind='U';
    else if(mode=="attention" && kind!='A')kind='R';
    if(p->kind==kind)return prev;
    [prev endEncoding];
    lock_guard<mutex> lock(gate);
    unsigned i=unsigned(stages.size());
    need(i<pages*slots && p->command<commands.size(),"capacity");
    auto desc=[MTLComputePassDescriptor computePassDescriptor];
    desc.dispatchType=p->concurrent?MTLDispatchTypeConcurrent:MTLDispatchTypeSerial;
    auto a=desc.sampleBufferAttachments[0];
    a.sampleBuffer=samples[i/slots];
    a.startOfEncoderSampleIndex=2*(i%slots);
    a.endOfEncoderSampleIndex=2*(i%slots)+1;
    auto e=[commands[p->command].buffer computeCommandEncoderWithDescriptor:desc];
    need(e,"encoder");
    p->kind=kind;
    stages.push_back({p->command,kind});
    return e;
}
void pair_end(){
    active=false;
    using Interval=pair<double,double>;
    vector<Interval> gpu[2], measured[2];
    double sums[2][128]={};
    unsigned counts[2][128]={};
    for(auto& cmd:commands){
        auto c=cmd.buffer;
        need(c.status==MTLCommandBufferStatusCompleted && c.GPUEndTime>c.GPUStartTime,"incomplete command");
        gpu[cmd.decode].emplace_back(c.GPUStartTime*1000,c.GPUEndTime*1000);
    }
    for(unsigned i=0;i<stages.size();i+=slots){
        unsigned n=min(slots,unsigned(stages.size())-i);
        auto data=[samples[i/slots] resolveCounterRange:NSMakeRange(0,2*n)];
        need(data.length==2*n*sizeof(MTLCounterResultTimestamp),"resolve");
        auto s=static_cast<const MTLCounterResultTimestamp*>(data.bytes);
        for(unsigned j=0;j<n;j++){
            auto a=s[2*j].timestamp,b=s[2*j+1].timestamp;
            need(a && b>=a && b!=MTLCounterErrorValue,"timestamp");
            auto [idx,k]=stages[i+j];
            int f=commands[idx].decode;
            measured[f].emplace_back(a*tick,b*tick);
            sums[f][int(k)]+=(b-a)*tick;
            counts[f][int(k)]++;
        }
    }
    for(int f:{0,1}){
        auto coverage=[](auto& intervals){
            sort(intervals.begin(),intervals.end());
            double end=0,sum=0;
            for(auto [a,b]:intervals){
                sum+=max(0.,b-max(a,end));
                end=max(end,b);
            }
            return sum;
        };
        double total=coverage(gpu[f]),span=coverage(measured[f]),sum=0;
        for(double t:sums[f])sum+=t;
        need(total>0 && span<=1.02*total && abs(sum-span)<.01,"stage overlap or bounds");
        fprintf(stderr,"pair %u %d %zu %.6f",request,f,gpu[f].size(),total);
        for(int k:string("PACRU"))fprintf(stderr," %u %.6f",counts[f][k],sums[f][k]);
        fputc('\n',stderr);
    }
    stages.clear();commands.clear();request++;
}
