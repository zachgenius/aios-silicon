// Probe-only worker. Resolve the timestamp pairs after all requests have
// finished, so the host never reads a counter at the handoff.
#pragma once
#include <mach/mach_time.h>
#ifndef AIOS_STEP_PROGRAM
#error Phase timing requires the compiled feedback program
#endif

struct PhaseMeter {
    static constexpr unsigned capacity=64;
    struct Record {
        unsigned inputs,limit,outputs,passes;
        double gpu;
    } records[capacity]{};
    struct Timeline {
        double begin=0,submit=0,returned=0,done=0,gpuStart=0,gpuEnd=0;
    } times[capacity]{};
    bool timeline=false;
    unsigned used=0,passes=0;
    id<MTLCounterSampleBuffer> samples=nil;
    static double hostMs(){
        static const double scale=[](){
            mach_timebase_info_data_t info{};
            check(mach_timebase_info(&info)==KERN_SUCCESS && info.denom,"host timebase");
            return double(info.numer)/info.denom/1e6;
        }();
        return mach_absolute_time()*scale;
    }
    struct Anchor { double host; MTLTimestamp gpu; } start{};

    static Anchor anchor(id<MTLDevice> device){
        // Use the narrowest host bracket to bound clock pairing error.
        double best=DBL_MAX;
        Anchor result{};
        for(int i=0;i<8;i++){
            MTLTimestamp cpu,gpu;
            auto a=hostMs();
            [device sampleTimestamps:&cpu gpuTimestamp:&gpu];
            auto b=hostMs();
            if(b-a<best){
                best=b-a;
                result={a+best/2,gpu};
            }
        }
        check(best<0.1,"timestamp calibration bracket");
        return result;
    }

    PhaseMeter(id<MTLDevice> device){
        auto mode=getenv("AIOS_PHASE");
        timeline=mode && !strcmp(mode,"timeline");
        check(mode && (timeline || !strcmp(mode,"split") || !strcmp(mode,"sample")),"phase mode");
        if(!strcmp(mode,"split"))return;
        check([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary],"stage sampling");
        auto d=[MTLCounterSampleBufferDescriptor new];
        for(id<MTLCounterSet> s in device.counterSets)
            if([s.name isEqual:MTLCommonCounterSetTimestamp])d.counterSet=s;
        check(d.counterSet,"timestamp counter");
        d.storageMode=MTLStorageModeShared;
        d.sampleCount=(timeline?6:4)*capacity;
        samples=[device newCounterSampleBufferWithDescriptor:d error:nullptr];
        check(samples,"timestamp allocation");
        start=anchor(device);
    }

    id<MTLBlitCommandEncoder> reset(id<MTLCommandBuffer> cmd){
        if(!timeline)return [cmd blitCommandEncoder];
        check(used<capacity && !passes,"phase reset");
        auto desc=[MTLBlitPassDescriptor blitPassDescriptor];
        auto a=desc.sampleBufferAttachments[0];
        a.sampleBuffer=samples;
        a.startOfEncoderSampleIndex=4*capacity+2*used;
        a.endOfEncoderSampleIndex=a.startOfEncoderSampleIndex+1;
        return [cmd blitCommandEncoderWithDescriptor:desc];
    }

    id<MTLComputeCommandEncoder> open(id<MTLCommandBuffer> cmd,bool feedback){
        check(used<capacity && passes==unsigned(feedback),"phase pass order");
        unsigned slot=4*used+2*passes++;
        if(!samples)return [cmd computeCommandEncoder];
        auto desc=[MTLComputePassDescriptor computePassDescriptor];
        auto a=desc.sampleBufferAttachments[0];
        a.sampleBuffer=samples;
        a.startOfEncoderSampleIndex=slot;
        a.endOfEncoderSampleIndex=slot+1;
        return [cmd computeCommandEncoderWithDescriptor:desc];
    }

    void finish(unsigned n,unsigned limit,unsigned count,unsigned submissions,double gpu){
        check(submissions==1 && used<capacity && passes==1+(limit>1) && gpu>0,"phase coverage");
        records[used++]={n,limit,count,passes,gpu};
        passes=0;
    }

    void breakdown(unsigned j,uint64_t first,uint64_t last,double scale,double outside){
        auto data=[samples resolveCounterRange:NSMakeRange(4*capacity+2*j,2)];
        check(data.length==2*sizeof(MTLCounterResultTimestamp),"resolve reset");
        auto t=static_cast<const MTLCounterResultTimestamp*>(data.bytes);
        auto a=t[0].timestamp,b=t[1].timestamp;
        check(a>=start.gpu && b>=a && b<=first && last>=first,"reset timestamp order");
        auto h=times[j];
        double pre=start.host+(a-start.gpu)*scale-h.gpuStart;
        double reset=(b-a)*scale,between=(first-b)*scale;
        double post=h.gpuEnd-(start.host+(last-start.gpu)*scale);
        check(abs(pre+reset+between+post-outside)<.001,"reset accounting");
        // Submission may overlap device work. Its duration is a separate diagnostic.
        fprintf(stderr,"timeline %u %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
                j,h.submit-h.begin,h.gpuStart-h.submit,pre,reset,between,post,
                h.done-h.gpuEnd,h.returned-h.submit);
        check(pre>=-.1 && post>=-.1 && h.gpuStart>=h.submit-.1 && h.done>=h.gpuEnd-.1 &&
              h.submit>=h.begin && h.returned>=h.submit && h.done>=h.returned,"timeline clocks");
    }

    void report(id<MTLDevice> device,unsigned jobs){
        check(jobs==used && !passes,"phase job count");
        fprintf(stderr,"meter %s %u\n",timeline?"timeline":samples?"sample":"split",used);
        if(!samples)return;
        auto end=anchor(device);
        check(end.gpu>start.gpu && end.host-start.host>1,"phase clock");
        double scale=(end.host-start.host)/(end.gpu-start.gpu);
        check(isfinite(scale) && scale>0,"phase timebase");
        fprintf(stderr,"ns_per_tick %.9f\n",scale*1e6);
        uint64_t previous=0;
        for(unsigned j=0;j<used;j++){
            auto r=records[j];
            auto data=[samples resolveCounterRange:NSMakeRange(4*j,2*r.passes)];
            check(data.length==2*r.passes*sizeof(MTLCounterResultTimestamp),"resolve phase");
            auto t=static_cast<const MTLCounterResultTimestamp*>(data.bytes);
            for(unsigned i=0;i<2*r.passes;i++){
                auto now=t[i].timestamp;
                check(now && now!=MTLCounterErrorValue && now>=previous,"phase timestamp order");
                previous=now;
            }
            auto diff=[&](unsigned i){return (t[i+1].timestamp-t[i].timestamp)*scale;};
            double first=diff(0),gap=r.passes==2?diff(1):0,tail=r.passes==2?diff(2):0;
            double outside=r.gpu-first-gap-tail;
            check(first>0 && (r.outputs==1 || tail>0) && outside>=-0.002*r.gpu,"phase span");
            if(timeline)breakdown(j,t[0].timestamp,previous,scale,outside);
            fprintf(stderr,"phase %u %u %u %u %u %.6f %.6f %.6f %.6f %.6f\n",
                    j,r.inputs,r.limit,r.outputs,r.passes,r.gpu,first,gap,tail,outside);
        }
    }
};
