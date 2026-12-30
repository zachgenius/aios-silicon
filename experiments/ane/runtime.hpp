#pragma once
// Optional private macOS interface. See THIRD_PARTY.md for references.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <random>
#include <vector>

@interface NSObject (InMemoryANE)
+ (id)modelWithMILText:(NSData *)text weights:(NSDictionary *)weights optionsPlist:(id)plist;
+ (id)inMemoryModelWithDescriptor:(id)descriptor;
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)ii outputs:(NSArray *)outputs
          outputIndices:(NSArray *)oi weightsBuffer:(id)weights perfStats:(id)stats procedureIndex:(NSNumber *)index;
- (NSString *)hexStringIdentifier;
- (BOOL)compileWithQoS:(unsigned)qos options:(NSDictionary *)opts error:(NSError **)err;
- (BOOL)loadWithQoS:(unsigned)qos options:(NSDictionary *)opts error:(NSError **)err;
- (BOOL)evaluateWithQoS:(unsigned)qos options:(NSDictionary *)opts request:(id)req error:(NSError **)err;
- (BOOL)unloadWithQoS:(unsigned)qos error:(NSError **)err;
@end

static void require(bool ok, NSString *stage, NSError *error = nil) {
    if (!ok) {
        NSLog(@"Projection failed at %@ (%@)", stage, error ?: @"no diagnostic");
        exit(1);
    }
}

template<class Matrix>
static NSData *pack(const Matrix &weights) {
    // MIL blob v2, one FP16 payload. Both headers are 64 bytes.
    NSMutableData *blob = [NSMutableData dataWithLength:128 + sizeof weights];
    auto *p = static_cast<uint32_t *>(blob.mutableBytes);
    p[0] = 1;
    p[1] = 2;
    p[16] = 0xdeadbeef;
    p[17] = 1;
    p[18] = sizeof weights;
    p[20] = 128;
    memcpy(p + 32, weights.data(), sizeof weights);
    return blob;
}

template<class Matrix>
static id prepare(const Matrix &weights,NSString *path,NSString *tag=nil) {
    require(dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW),
            @"loading ANE framework");
    NSData *mil = [NSData dataWithContentsOfFile:path];
    require(mil.length, @"reading MIL");
    if (tag) {
        NSString *text=[[NSString alloc] initWithData:mil encoding:NSUTF8StringEncoding];
        require([text componentsSeparatedByString:@"aios-silicon"].count==2,@"unique MIL generator field");
        mil=[[text stringByReplacingOccurrencesOfString:@"aios-silicon" withString:tag]
                dataUsingEncoding:NSUTF8StringEncoding];
        require(mil.length,@"placement tag");
    }
    NSData *blob = pack(weights);
    NSDictionary *files = @{@"@model_path/weights/weight.bin": @{@"data":blob, @"offset":@0}};
    id desc = [NSClassFromString(@"_ANEInMemoryModelDescriptor") modelWithMILText:mil weights:files optionsPlist:nil];
    require(desc, @"descriptor");
    id model = [NSClassFromString(@"_ANEInMemoryModel") inMemoryModelWithDescriptor:desc];
    require(model, @"model");
    // The ANE compiler verifies a matching source bundle in the per-user temp
    // directory. Give it only this program's generated inputs and avoid collisions.
    NSString *key = [model hexStringIdentifier];
    require(key.length && [key rangeOfCharacterFromSet:
        [[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdefABCDEF_"] invertedSet]].location == NSNotFound,
        @"model identifier");
    NSString *dir = [NSTemporaryDirectory() stringByAppendingPathComponent:key];
    NSString *sub = [dir stringByAppendingPathComponent:@"weights"];
    NSError *err = nil;
    NSFileManager *fm = [NSFileManager defaultManager];
    BOOL ok = [fm createDirectoryAtPath:dir withIntermediateDirectories:NO attributes:nil error:&err];
    require(ok, @"fresh temporary directory (avoid concurrent runs)", err);
    ok = [fm createDirectoryAtPath:sub withIntermediateDirectories:NO attributes:nil error:&err];
    require(ok, @"weights directory", err);
    require([mil writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES], @"MIL file");
    require([blob writeToFile:[sub stringByAppendingPathComponent:@"weight.bin"] atomically:YES], @"weights file");
    ok = [model compileWithQoS:QOS_CLASS_DEFAULT options:@{} error:&err];
    require(ok, @"compile", err);
    ok = [model loadWithQoS:QOS_CLASS_DEFAULT options:@{} error:&err];
    require(ok, @"load", err);
    return model;
}

template<class Batch>
struct Surface {
    IOSurfaceRef ref;
    id wrapper;
    Surface() {
        NSNumber *bytes = @(sizeof(Batch));
        ref = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (__bridge NSString *)kIOSurfaceWidth:bytes, (__bridge NSString *)kIOSurfaceHeight:@1,
            (__bridge NSString *)kIOSurfaceBytesPerElement:@1, (__bridge NSString *)kIOSurfaceBytesPerRow:bytes,
            (__bridge NSString *)kIOSurfaceAllocSize:bytes
        });
        require(ref, @"creating IOSurface");
        wrapper = [NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:ref];
        require(wrapper, @"wrapping IOSurface");
    }
    ~Surface() { CFRelease(ref); }
    void transfer(Batch &host, bool read) {
        uint32_t flags = read ? kIOSurfaceLockReadOnly : 0;
        require(!IOSurfaceLock(ref, flags, nullptr), @"surface lock");
        void *mapping = IOSurfaceGetBaseAddress(ref);
        if (read) memcpy(host.data(), mapping, sizeof host);
        else memcpy(mapping, host.data(), sizeof host);
        require(!IOSurfaceUnlock(ref, flags, nullptr), @"surface unlock");
    }
};
