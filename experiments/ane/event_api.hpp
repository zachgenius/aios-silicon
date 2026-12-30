#pragma once
// Optional private macOS interface. See THIRD_PARTY.md for references.
#include <atomic>
#ifndef AIOS_CHANNELS
#define AIOS_CHANNELS 1024
#endif
constexpr unsigned G=3072-AIOS_CHANNELS;
static_assert(G>=32 && G%32==0 && G<3072);
@interface NSObject (AIOSAsyncANE)
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)index eventType:(int64_t)type sharedEvent:(id)event;
+ (id)sharedEventsWithSignalEvents:(NSArray*)signals waitEvents:(NSArray*)waits;
+ (id)requestWithInputs:(NSArray*)inputs inputIndices:(NSArray*)ii outputs:(NSArray*)outputs
    outputIndices:(NSArray*)oi weightsBuffer:(id)weights perfStats:(id)stats procedureIndex:(NSNumber*)index
    sharedEvents:(id)events transactionHandle:(id)handle;
- (void)setCompletionHandler:(void (^)(BOOL,NSError*))block;
@end

struct EventJob {
    id<MTLSharedEvent> fence;
    id request;
    shared_ptr<atomic<int>> result=make_shared<atomic<int>>(0);
    EventJob(id<MTLDevice> device,id in,id out){
        fence=[device newSharedEvent];
        check(fence && [fence respondsToSelector:NSSelectorFromString(@"eventPort")],"event port unavailable");
        id start=[NSClassFromString(@"_ANESharedWaitEvent") waitEventWithValue:1 sharedEvent:fence eventType:0];
        id end=[NSClassFromString(@"_ANESharedSignalEvent") signalEventWithValue:2 symbolIndex:0 eventType:0 sharedEvent:fence];
        check(start && end,"events");
        id link=[NSClassFromString(@"_ANESharedEvents") sharedEventsWithSignalEvents:@[end] waitEvents:@[start]];
        check(link,"event graph");
        request=[NSClassFromString(@"_ANERequest") requestWithInputs:@[in] inputIndices:@[@0]
            outputs:@[out] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0
            sharedEvents:link transactionHandle:nil];
        check(request && [request respondsToSelector:@selector(setCompletionHandler:)],"async request");
        auto state=result;
        [request setCompletionHandler:^(BOOL ok,NSError*){
            state->store(ok?1:-1);
        }];
    }
    void launch(id model){
        NSError* err=nil;
        BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:request error:&err];
        require(ok,@"event submission",err);
    }
};
