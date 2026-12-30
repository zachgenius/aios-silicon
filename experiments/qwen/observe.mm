// Optional E23/E24 executable only. Private read-only counters never enter the engine.
#include "metal.hpp"
#include "tokenizer.hpp"
#import <IOKit/IOKitLib.h>
using namespace qgpu;

extern "C" {
NSDictionary* IOReportCopyChannelsInGroup(NSString*,NSString*,uint64_t,uint64_t,uint64_t) NS_RETURNS_RETAINED;
void IOReportMergeChannels(NSMutableDictionary*,NSDictionary*,void*);
CFTypeRef IOReportCreateSubscription(void*,NSMutableDictionary*,CFMutableDictionaryRef*,uint64_t,void*);
NSDictionary* IOReportCreateSamples(CFTypeRef,NSDictionary*,void*) NS_RETURNS_RETAINED;
NSDictionary* IOReportCreateSamplesDelta(NSDictionary*,NSDictionary*,void*) NS_RETURNS_RETAINED;
NSString* IOReportChannelGetChannelName(NSDictionary*);
NSString* IOReportChannelGetUnitLabel(NSDictionary*);
int IOReportStateGetCount(NSDictionary*);
NSString* IOReportStateGetNameForIndex(NSDictionary*,int);
int64_t IOReportStateGetResidency(NSDictionary*,int);
int64_t IOReportSimpleGetIntegerValue(NSDictionary*,int);
}

static double seconds(Clock::time_point a) {
    return std::chrono::duration<double>(Clock::now()-a).count();
}

static NSDictionary* properties(io_service_t dev) {
    if (!dev) return nil;
    return CFBridgingRelease(IORegistryEntryCreateCFProperty(dev,CFSTR("PerformanceStatistics"),nullptr,0));
}

struct Observer {
    io_service_t dev=IOServiceGetMatchingService(kIOMainPortDefault,IOServiceMatching("IOAccelerator"));
    NSMutableDictionary *channels;
    CFMutableDictionaryRef subscribed=nullptr;
    CFTypeRef subscription=nullptr;
    NSDictionary *previous;
    Clock::time_point last;

    Observer() {
        channels=[IOReportCopyChannelsInGroup(@"GPU Stats",@"GPU Performance States",0,0,0) mutableCopy];
        auto energy=IOReportCopyChannelsInGroup(@"Energy Model",nil,0,0,0);
        if (channels && energy) IOReportMergeChannels(channels,energy,nullptr);
        else if (!channels) channels=[energy mutableCopy];
        if (channels) subscription=IOReportCreateSubscription(nullptr,channels,&subscribed,0,nullptr);
        // The table can be shorter than the list of states. Preserve raw ticks for review.
        auto pm=IORegistryEntryFromPath(kIOMainPortDefault,"IODeviceTree:/arm-io/pmgr");
        if (pm) {
            NSData *data=CFBridgingRelease(IORegistryEntryCreateCFProperty(pm,CFSTR("voltage-states9-sram"),nullptr,0));
            if ([data isKindOfClass:NSData.class] && data.length%8==0) {
                printf("hz_by_index");
                for (size_t i=0;i<data.length/8;++i) {
                    uint32_t hz;
                    [data getBytes:&hz range:NSMakeRange(i*8,4)];
                    printf(",%u",hz);
                }
                puts("");
            }
            IOObjectRelease(pm);
        }
        puts("sensor,phase,end_s,span_s,thermal,low_power,device_pct,gpu_nJ,GPUPH_24Mticks_OFF_P1_to_P15");
    }
    ~Observer() {
        if (dev) IOObjectRelease(dev);
        if (subscribed) CFRelease(subscribed);
        if (subscription) CFRelease(subscription);
    }
    void sample(const char* phase,Clock::time_point start) {
        @autoreleasepool {
            auto now=subscription ? IOReportCreateSamples(subscription,channels,nullptr) : nil;
            auto end=Clock::now();
            auto delta=(previous && now) ? IOReportCreateSamplesDelta(previous,now,nullptr) : nil;
            previous=now;
            double span=std::chrono::duration<double>(end-last).count();
            last=end;
            auto os=NSProcessInfo.processInfo;
            require(os.thermalState!=NSProcessInfoThermalStateCritical,"critical thermal state");
            if (!phase) return;
            NSNumber* util=properties(dev)[@"Device Utilization %"];
            long long energy=-1;
            std::string ticks;
            for (NSDictionary* d in delta[@"IOReportChannels"]) {
                auto name=IOReportChannelGetChannelName(d);
                auto unit=IOReportChannelGetUnitLabel(d);
                if ([name isEqual:@"GPU Energy"] && [unit isEqual:@"nJ"])
                    energy=IOReportSimpleGetIntegerValue(d,0);
                if (![name isEqual:@"GPUPH"] || ![unit isEqual:@"24Mticks"] ||
                    IOReportStateGetCount(d)!=16) continue;
                for (int i=0;i<16;++i) {
                    auto expected=i ? [NSString stringWithFormat:@"P%d",i] : @"OFF";
                    auto value=IOReportStateGetResidency(d,i);
                    if (![IOReportStateGetNameForIndex(d,i) isEqual:expected] || value<0) {
                        ticks.clear();
                        break;
                    }
                    if (i) ticks+=" ";
                    ticks+=std::to_string(value);
                }
            }
            printf("sensor,%s,%.6f,%.6f,%ld,%d,%s,%s,%s\n",phase,
                   std::chrono::duration<double>(end-start).count(),span,(long)os.thermalState,
                   os.lowPowerModeEnabled,util ? [util description].UTF8String : "NA",
                   energy>=0 ? std::to_string(energy).c_str() : "NA",ticks.empty()?"NA":ticks.c_str());
            fflush(stdout);
        }
    }
    void baseline(const char* phase) {
        auto start=Clock::now();
        sample(nullptr,start);
        for (int i=0;i<5;++i) {
            [NSThread sleepForTimeInterval:1];
            sample(phase,start);
        }
    }
};

static void run() {
    auto gpu=MTLCreateSystemDefaultDevice();
    require(gpu!=nil,"no GPU");
    printf("E23 device=%s sha=%s\n",gpu.name.UTF8String,compiled::sha);
    const std::string path="build/qwen/tokenizer.json";
    verified(path,11422654,compiled::tokens);
    qtext::Tokenizer tok(path);
    Metal engine("build/qwen");
    Observer observe;
    observe.baseline("before");
    struct Job { const char* name; Tokens prompt; unsigned cap; Tokens expected; };
    Job jobs[]={{"long",tok.encode("The capital of France is",false),64,{}},
                {"early",tok.encode("What is 2 + 2? Answer with one digit.",true),32,{}}};
    for (auto& j:jobs) {
        j.expected=engine.generate(j.prompt,j.cap).output;
        require(engine.autonomous(j.prompt,j.cap).output==j.expected,"warmup drift");
        printf("reference,%s,%zu,%u,%zu,%s",j.name,j.prompt.size(),j.cap,j.expected.size(),
               eos(j.expected.back())?"eos":"length");
        for (unsigned id:j.expected) printf(",%u",id);
        puts("");
    }
    puts("request,case,start_s,wall_ms,command_ms,steps,ids,commits,waits");
    auto start=Clock::now();
    observe.sample(nullptr,start);
    unsigned n=0;
    while (seconds(start)<300) {
        auto& j=jobs[n++%2];
        double t=seconds(start);
        auto r=engine.autonomous(j.prompt,j.cap);
        require(r.output==j.expected && r.steps==j.prompt.size()+r.output.size()-1 &&
                r.submissions==1 && r.waits==1 && r.gpuMs>0,"sustained replay drift");
        printf("request,%s,%.6f,%.6f,%.6f,%u,%zu,%u,%u\n",j.name,t,r.totalMs,r.gpuMs,
               r.steps,r.output.size(),r.submissions,r.waits);
        if (seconds(observe.last)>=1 || seconds(start)>=300) observe.sample("run",start);
    }
    printf("E24 verified=%u elapsed_s=%.6f\n",n,seconds(start));
    observe.baseline("after");
}
int main() {
    @autoreleasepool {
        try { run(); }
        catch (const std::exception& e) { fprintf(stderr,"%s\n",e.what()); return 1; }
    }
}
