#pragma once
// Probe only. Stage boundaries on the second feedback level, with a one-pass
// and three-pass control. All encoders belong to the same command buffer.
struct BranchMeter {
    enum Part {Whole,Body,Project,Bank,Other,Head,Choose,Parts};
    struct Segment { unsigned first,length,part; };
    vector<Segment> ranges;
    unsigned kinds[size(code)+width]{};
    PhaseMeter::Anchor anchor{};
    id<MTLCounterSampleBuffer> samples=nil;
    unsigned job=0;
    void setup(id<MTLDevice> device){
        check([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary],"stage counters");
        auto d=[MTLCounterSampleBufferDescriptor new];
        for(id<MTLCounterSet> s in device.counterSets)
            if([s.name isEqual:MTLCommonCounterSetTimestamp])d.counterSet=s;
        check(d.counterSet,"timestamps");
        d.storageMode=MTLStorageModeShared;
        d.sampleCount=2*size(kinds);
        samples=[device newCounterSampleBufferWithDescriptor:d error:nullptr];
        check(samples,"branch samples");
        for(unsigned i=0;i<size(code);i++){
            kinds[i]=Other;
            for(unsigned j=0;j<8;j++){
                auto role=(code[i].roles>>(2*j))&3;
                if(code[i].offsets[j]!=SIZE_MAX && (role==1 || role==2))kinds[i]=Bank;
            }
        }
        for(auto p:patches)kinds[p.index]=Project;
        check(patches.back().index+1==size(code),"final projection");
        kinds[size(code)-1]=Head;
        for(unsigned i=size(code);i<size(kinds);i++)kinds[i]=Choose;
        unsigned counts[Parts]{};
        for(unsigned i=0;i<size(code);i++)counts[kinds[i]]++;
        fprintf(stderr,"categories %u %u %u %u\n",counts[Project],counts[Bank],counts[Other],counts[Head]);
        anchor=PhaseMeter::anchor(device);
    }
    void encode(id<MTLCommandBuffer> cmd,id<MTLIndirectCommandBuffer> program,
                unsigned selectors,auto encoder,auto resources){
        ranges.clear();
        for(unsigned i=0;i<size(code)+selectors;i++){
            unsigned kind=kinds[i];
            if(job%3==0)kind=Whole;
            else if(job%3==1 && kind<Head)kind=Body;
            if(ranges.empty() || ranges.back().part!=kind)ranges.push_back({i,1,kind});
            else ranges.back().length++;
        }
        unsigned slot=0;
        for(auto r:ranges){
            auto desc=[MTLComputePassDescriptor computePassDescriptor];
            auto a=desc.sampleBufferAttachments[0];
            a.sampleBuffer=samples;
            a.startOfEncoderSampleIndex=slot++;
            a.endOfEncoderSampleIndex=slot++;
            auto e=encoder(desc);
            resources(e);
            [e executeCommandsInBuffer:program withRange:NSMakeRange(r.first,r.length)];
            [e endEncoding];
        }
    }
    void resolve(id<MTLDevice> device,unsigned b,double gpu){
        auto end=PhaseMeter::anchor(device);
        check(end.gpu>anchor.gpu && end.host>anchor.host,"meter clock");
        double scale=(end.host-anchor.host)/(end.gpu-anchor.gpu);
        auto data=[samples resolveCounterRange:NSMakeRange(0,2*ranges.size())];
        check(data.length==2*ranges.size()*sizeof(MTLCounterResultTimestamp),"meter data");
        auto t=static_cast<const MTLCounterResultTimestamp*>(data.bytes);
        double times[Parts]{},gap=0;
        uint64_t last=0;
        for(unsigned i=0;i<ranges.size();i++){
            auto a=t[2*i].timestamp,z=t[2*i+1].timestamp;
            check(a>=anchor.gpu && a>=last && z>a && z<=end.gpu && z!=MTLCounterErrorValue,"counter order");
            if(i)gap+=(a-last)*scale;
            times[ranges[i].part]+=(z-a)*scale;
            last=z;
        }
        double span=(last-t[0].timestamp)*scale;
        check(span>0 && span<gpu,"counter span");
        fprintf(stderr,"level %u %u %zu %.7f %.7f",job++,b,ranges.size(),span,gap);
        for(double x:times)fprintf(stderr," %.7f",x);
        fprintf(stderr,"\n");
    }
};
