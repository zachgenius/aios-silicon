// E201. One FFN in isolation. Synchronize before each change of surface ownership.
#include <QuartzCore/CABase.h>
#include <unistd.h>
#ifdef AIOS_EVENTS
#include "event_api.hpp"
#else
constexpr unsigned G=2048;
#endif
static void shared(const filesystem::path& root,bool profile){
    Worker w(N,root/"data.bin",true);
    *static_cast<unsigned*>(w.error.contents)=0;
    Blob weights{[NSData dataWithContentsOfFile:@"weights.bin"]};
    require(weights.data.length>0,@"weight blob");
    id model=prepare(weights,@"ffn.mil");
    Surface<Matrix> a,b;
    id req=[NSClassFromString(@"_ANERequest") requestWithInputs:@[a.wrapper] inputIndices:@[@0]
            outputs:@[b.wrapper] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
    require(req,@"binding");
    auto buffer=[&](IOSurfaceRef s){
        auto ptr=IOSurfaceGetBaseAddress(s);
        auto len=IOSurfaceGetAllocSize(s);
        check(ptr && len==sizeof(Matrix) && !(uintptr_t(ptr)%getpagesize()) && !(len%getpagesize()),"surface pages");
        auto buf=[w.device newBufferWithBytesNoCopy:ptr length:len options:MTLResourceStorageModeShared deallocator:nil];
        check(buf && buf.contents==ptr,"shared mapping");
        return buf;
    };
    auto input=buffer(a.ref),output=buffer(b.ref);
    auto read=[&](const char* file,size_t n){
        auto buf=w.allocate(n);
        ifstream f(file,ios::binary);
        check(bool(f.read((char*)buf.contents,n)) && f.peek()==EOF,"fixture");
        return buf;
    };
    Buffer x=read("x.bin",bytes),raw=read("remainder.bin",6*G*D);
    Buffer joined=w.allocate(bytes),packed=w.allocate(6*G*D);
    NSError *err=nil;
    auto lib=[w.device newLibraryWithSource:@R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void send(device const float* x [[buffer(0)]],device half* out [[buffer(4)]],
                 uint i [[thread_position_in_grid]]){out[(i%1024)*256+i/1024]=half(x[i]*0.125f);}
kernel void merge(device const half* x [[buffer(0)]],device const float* y [[buffer(1)]],
                  device float* out [[buffer(4)]],uint i [[thread_position_in_grid]]){
    out[i]=y[i]+float(x[(i%1024)*256+i/1024])*(1.f/128.f);
}
)MSL" options:nil error:&err];
    require(lib,@"layout kernels",err);
    auto make=[&](NSString* name){
        NSError *e=nil;
        auto p=[w.device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
        require(p,name,e);
        return p;
    };
    Pipe send=make(@"send"),merge=make(@"merge"),packW=strictPipe(w.device,root,"weightFragments",256);
    auto wait=[](id<MTLCommandBuffer> cmd){
        [cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted,"command");
        return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
    };
    auto submit=[&](auto encode){
        auto cmd=[w.queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        Worker::Direct d{w,e,{heads,kv,dim,N,0,N,N,0,0,0},N};
        d.bind(5,w.error);encode(d);
        [e endEncoding];[cmd commit];return cmd;
    };
    wait(submit([&](auto& d){
        for(unsigned i=0;i<3;i++){
            d.z.m=i==2?D:G;d.z.w=i==2?G:D;d.params();
            d.bind(0,raw,2*D*G*i);d.bind(4,packed,2*D*G*i);d.dispatch(packW,G*D/4);
        }
    }));
#ifdef AIOS_EVENTS
    Buffer partialTarget=nil;
#endif
    auto partial=[&](auto& d){
        for(unsigned i=0;i<3;i++){
            if(i==2)d.template ordinary<2>(w.pre[23],N*G,pp::calls[29].off[4],pp::calls[30].off[4],0,pp::calls[32].off[0]);
            unsigned m=i==2?D:G,k=i==2?G:D;
            d.z.m=m;d.z.w=k;d.params();
            if(i==2)d.bind(0,w.data,pp::calls[32].off[0]);else d.bind(0,x);
            d.bind(4,w.activation);d.dispatch(w.arrange,N*k/4);
            d.bind(0,w.activation);d.bind(1,packed,i*2*D*G);
#ifdef AIOS_EVENTS
            if(i==2)d.bind(4,partialTarget);
            else d.bind(4,w.data,pp::calls[29+i].off[4]);
#else
            d.bind(4,w.data,pp::calls[i==2?32:29+i].off[4]);
#endif
            d.dispatch(w.planned[0],(N/16)*(m/16)*8);
        }
    };
#ifdef AIOS_EVENTS
#include "event_run.inc"
    return;
#endif
    vector<unsigned char> ref;
    auto result=static_cast<unsigned char*>(w.data.contents)+pp::calls[32].off[4];
    auto expected=read("metal.bin",bytes);
    int rounds=profile?2:12;
    for(int j=-1;j<rounds;j++)for(int k=0;k<2;k++)@autoreleasepool{
        bool split=(j+k+2)%2;
        double prep=0,eval=0,covered=0,part=0,join=0;
        auto t=Clock::now();
        if(!split){
            part=wait(submit([&](auto& d){d.ffn(x);}));
        }else{
            prep=wait(submit([&](auto& d){d.bind(0,x);d.bind(4,input);d.dispatch(send,N*D);}));
            auto cmd=submit(partial);
            NSError* e=nil;
            double s=CACurrentMediaTime();
            BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:req error:&e];
            double u=CACurrentMediaTime();
            require(ok,@"evaluation",e);
            part=wait(cmd);
            eval=1000*(u-s);
            covered=1000*max(0.,min(u,cmd.GPUEndTime)-max(s,cmd.GPUStartTime));
            join=wait(submit([&](auto& d){
                d.bind(0,output);d.bind(1,w.data,pp::calls[32].off[4]);d.bind(4,joined);d.dispatch(merge,N*D);
            }));
        }
        double total=ms(t);
        check(!*static_cast<unsigned*>(w.error.contents),"device flag");
        if(!split)check(!memcmp(expected.contents,result,bytes),"GPU mismatch");
        else if(ref.empty()){
            auto p=static_cast<unsigned char*>(joined.contents);
            ref.assign(p,p+bytes);save("combined.bin",p);
        }else check(!memcmp(ref.data(),joined.contents,bytes),"merge mismatch");
        if(j>=0)printf("row %d %d %.7f %.7f %.7f %.7f %.7f %.7f\n",j,int(split),total,prep,part,eval,covered,join);
    }
    BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&err];
    require(ok,@"unload",err);
    printf("shared PASS pairs=%d\n",rounds);
}
int main(int argc,char** argv){@autoreleasepool{try{
    check(argc==2 && getenv("WITH_ANE") && string(getenv("WITH_ANE"))=="1","opt in");
    auto root=filesystem::canonical(argv[0]).parent_path();
    filesystem::current_path(root);
    string mode=argv[1];
    if(mode=="metal")metal(root);
    else if(mode=="scores"){
        unsigned n,k;
        check(fread(&n,4,1,stdin)==1 && fread(&k,4,1,stdin)==1 && (n==256 || n==4096) && k==8,"bounds");
        vector<unsigned> ids(n);
        check(fread(ids.data(),4,n,stdin)==n,"prompt");
        for(auto token:ids)check(token<batch::vocab,"id");
        Worker w(n+k-1,root/"data.bin",true);
        check(w.interval==1,"staging");
        w.run(ids,k,true,true);
        w.staging=w.allocate(bytes);
        ifstream in("combined.bin",ios::binary);
        check(bool(in.read((char*)w.staging.contents,bytes)),"merged value");
        w.run(ids,k,true,true);
    }else{
        check(mode=="shared" || mode=="place","mode");
        shared(root,mode=="place");
    }
    return 0;
}catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}}
