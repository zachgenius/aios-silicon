// E208. Separate read-only sampler. Counter scope is the device, not a process.
#import <Foundation/Foundation.h>
#include <chrono>
extern "C" {
NSDictionary* IOReportCopyChannelsInGroup(NSString*,NSString*,uint64_t,uint64_t,uint64_t) NS_RETURNS_RETAINED;
CFTypeRef IOReportCreateSubscription(void*,NSMutableDictionary*,CFMutableDictionaryRef*,uint64_t,void*);
NSDictionary* IOReportCreateSamples(CFTypeRef,NSDictionary*,void*) NS_RETURNS_RETAINED;
NSDictionary* IOReportCreateSamplesDelta(NSDictionary*,NSDictionary*,void*) NS_RETURNS_RETAINED;
NSString* IOReportChannelGetChannelName(NSDictionary*);
NSString* IOReportChannelGetUnitLabel(NSDictionary*);
int64_t IOReportSimpleGetIntegerValue(NSDictionary*,int);
}
int main(){
    @autoreleasepool{
        NSMutableDictionary* channels=[IOReportCopyChannelsInGroup(@"Energy Model",nil,0,0,0) mutableCopy];
        CFMutableDictionaryRef subscribed=nullptr;
        auto sub=channels?IOReportCreateSubscription(nullptr,channels,&subscribed,0,nullptr):nullptr;
        if(!sub)return 2;
        auto prev=IOReportCreateSamples(sub,channels,nullptr);
        using Clock=std::chrono::steady_clock;
        auto last=Clock::now();
        while(getchar()!=EOF)@autoreleasepool{
            auto now=IOReportCreateSamples(sub,channels,nullptr);
            auto end=Clock::now();
            auto delta=IOReportCreateSamplesDelta(prev,now,nullptr);
            NSMutableDictionary* row=[NSMutableDictionary dictionary];
            row[@"seconds"]=@(std::chrono::duration<double>(end-last).count());
            row[@"thermal"]=@(NSProcessInfo.processInfo.thermalState);
            for(NSDictionary* d in delta[@"IOReportChannels"]){
                NSString* name=IOReportChannelGetChannelName(d);
                if(![name isEqual:@"CPU Energy"] && ![name isEqual:@"GPU Energy"] && ![name isEqual:@"ANE0"])continue;
                auto unit=IOReportChannelGetUnitLabel(d);
                if(unit)row[name]=@[unit,@(IOReportSimpleGetIntegerValue(d,0))];
            }
            auto data=[NSJSONSerialization dataWithJSONObject:row options:0 error:nil];
            if(!data)return 3;
            fwrite(data.bytes,data.length,1,stdout);puts("");fflush(stdout);
            prev=now;last=end;
        }
        if(subscribed)CFRelease(subscribed);
        CFRelease(sub);
    }
}
