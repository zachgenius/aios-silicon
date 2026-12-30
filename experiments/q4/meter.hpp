#include <set>
#pragma once
// A probe instance exists only in the standalone profiling binary.
struct OperatorMeter {
    id<MTLCounterSampleBuffer> samples;
    id<MTLCommandBuffer> cmd;
    double ns;
    std::vector<std::string> labels;
    std::string section, projection;
    unsigned mode=0;
    int round=-1;
    explicit OperatorMeter(id<MTLDevice> gpu) {
        need([gpu supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary],"encoder counters");
        auto d=[MTLCounterSampleBufferDescriptor new];
        for(id<MTLCounterSet> set in gpu.counterSets)
            if([set.name isEqual:MTLCommonCounterSetTimestamp]) d.counterSet=set;
        need(d.counterSet!=nil,"timestamp counter");
        d.storageMode=MTLStorageModeShared;
        d.sampleCount=3072;
        NSError* err=nil;
        samples=[gpu newCounterSampleBufferWithDescriptor:d error:&err];
        if(err) NSLog(@"%@",err);
        need(samples!=nil,"sampling buffer");
        MTLTimestamp cpu,a,b;
        [gpu sampleTimestamps:&cpu gpuTimestamp:&a];
        auto start=Clock::now();
        [NSThread sleepForTimeInterval:0.1];
        [gpu sampleTimestamps:&cpu gpuTimestamp:&b];
        ns=ms(start,Clock::now())*1e6/(b-a);
        need(b>a && std::isfinite(ns) && ns>0,"GPU clock");
        printf("timestamp ns/tick %.8f\n",ns);
    }
    id<MTLComputeCommandEncoder> begin(id<MTLCommandBuffer> c) {
        cmd=c; labels.clear(); section="start";
        return mode ? nil : [c computeCommandEncoder];
    }
    id<MTLComputeCommandEncoder> bracket(id<MTLComputeCommandEncoder> old,const char* op) {
        auto name=mode==1?section:(projection.empty()?std::string(op):projection);
        if(mode==1 && !labels.empty() && labels.back()==name) return old;
        [old endEncoding];
        size_t offset=labels.size()*2;
        need(offset+2<=3072,"samples");
        auto pass=[MTLComputePassDescriptor computePassDescriptor];
        auto a=pass.sampleBufferAttachments[0];
        a.sampleBuffer=samples;
        a.startOfEncoderSampleIndex=offset;
        a.endOfEncoderSampleIndex=offset+1;
        labels.push_back(name);
        auto e=[cmd computeCommandEncoderWithDescriptor:pass];
        need(e!=nil,"operator encoder");
        return e;
    }
    void report(unsigned pos,unsigned n) {
        double gpu=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
        std::map<std::string,double> times;
        double total=0,span=0,covered=0;
        std::map<std::string,double> share;
        if(mode) {
            auto data=[samples resolveCounterRange:NSMakeRange(0,labels.size()*2)];
            need(data.length==labels.size()*2*sizeof(MTLCounterResultTimestamp),"short counter");
            auto stamp=static_cast<const MTLCounterResultTimestamp*>(data.bytes);
            std::map<uint64_t,std::vector<int>> events;
            for(size_t i=0;i<labels.size();++i) {
                auto a=stamp[2*i].timestamp,b=stamp[2*i+1].timestamp;
                need(a && b>=a && b!=MTLCounterErrorValue,"invalid interval");
                events[a].push_back(int(i)+1);
                events[b].push_back(-int(i)-1);
                auto us=(b-a)*ns/1000;
                times[labels[i]]+=us; total+=us;
            }
            // Concurrent independent projections can overlap. Validate elapsed span,
            // report both raw intervals and an equal split of concurrent intervals.
            std::set<int> active;
            uint64_t last=events.begin()->first;
            span=(events.rbegin()->first-last)*ns/1000;
            for(auto& [tick,changes]:events) {
                if(!active.empty()) {
                    auto us=(tick-last)*ns/1000;
                    covered+=us;
                    for(int k:active) share[labels[k-1]]+=us/active.size();
                }
                for(int v:changes) {
                    if(v>0) active.insert(v);
                    else active.erase(-v);
                }
                last=tick;
            }
            need(active.empty() && covered>0 && covered<=span+0.01 && span<=gpu*1.05,"counter span");
        }
        if(round>=0) {
            printf("meter %d %u %u %u %zu %.3f %.3f",round,mode,pos,n,labels.size(),gpu,total);
            printf(" %.3f %.3f",span,covered);
            for(auto& [name,time]:times) printf(" %s=%.3f/%.3f",name.c_str(),time,share[name]);
            puts("");
        }
        cmd=nil;
    }
};
