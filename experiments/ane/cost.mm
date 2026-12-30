#import <Metal/Metal.h>
#include "heads.hpp"
using namespace std;
using Clock=chrono::steady_clock;
static double us(Clock::time_point a,Clock::time_point b){
    return chrono::duration<double,micro>(b-a).count();
}
constexpr unsigned D=Heads::features,C=Heads::channels,N=WIDTH;
using Input=array<__fp16,N*D>;
using Result=array<__fp16,N*C>;
struct Trial {
    Heads::Matrix weights;
    Input input;
    Result out;
    vector<float> cpu;
    id model,req;
    unique_ptr<Surface<Input>> x;
    unique_ptr<Surface<Result>> y;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> tiled,single;
    id<MTLBuffer> a,b,w;
    Trial(const filesystem::path& root){
        require(getenv("WITH_ANE") && string(getenv("WITH_ANE"))=="1",@"opt in");
        loadArray(root/"heads.bin",weights);
        loadArray(root/"input.bin",input);
        model=prepare(weights,[NSString stringWithUTF8String:(root/"ffn.mil").c_str()]);
        x=make_unique<Surface<Input>>();y=make_unique<Surface<Result>>();
        req=[NSClassFromString(@"_ANERequest") requestWithInputs:@[x->wrapper] inputIndices:@[@0]
             outputs:@[y->wrapper] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
        auto device=MTLCreateSystemDefaultDevice();
        queue=[device newCommandQueue];
        NSError* err=nil;
        auto src=@R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
kernel void score(device half* w [[buffer(0)]],device half* x [[buffer(1)]],
                   device half* y [[buffer(2)]],constant uint& n [[buffer(3)]],
                   uint i [[thread_position_in_grid]]){
    uint tile=i/32,row=tile/(n/8)*8,col=tile%(n/8)*8;
    simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint j=0;j<1024;j+=8){
        simdgroup_half8x8 a,b;
        simdgroup_load(a,w+row*1024+j,1024);
        simdgroup_load(b,x+j*n+col,n);
        simdgroup_multiply_accumulate(acc,a,b,acc);
    }
    simdgroup_half8x8 result;
    result.thread_elements()[0]=half(acc.thread_elements()[0]);
    result.thread_elements()[1]=half(acc.thread_elements()[1]);
    simdgroup_store(result,y+row*n+col,n);
}
kernel void one(device const half4* w [[buffer(0)]],device const half* x [[buffer(1)]],
                device half* y [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint row=i/32,lane=i%32;
    float4 acc=0;
    for(uint j=lane;j<256;j+=32)acc=fma(float4(w[row*256+j]),float4(*reinterpret_cast<device const half4*>(x+4*j)),acc);
    float v=simd_sum(acc.x+acc.y+acc.z+acc.w);
    if(!lane)y[row]=half(v);
}
)MSL";
        auto lib=[device newLibraryWithSource:src options:nil error:&err];
        require(lib,@"cost shaders",err);
        auto pipe=[&](NSString* name){
            NSError* e=nil;
            auto p=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
            require(p && p.threadExecutionWidth==32,name,e);return p;
        };
        tiled=pipe(@"score");single=pipe(@"one");
        a=[device newBufferWithLength:sizeof input options:MTLResourceStorageModeShared];
        b=[device newBufferWithLength:sizeof out options:MTLResourceStorageModeShared];
        w=[device newBufferWithBytes:weights.data() length:sizeof weights options:MTLResourceStorageModeShared];
        require(a && b && w && queue && req,@"resources");
        cpu.assign(weights.begin(),weights.end());
        printf("device %s width %u\n",device.name.UTF8String,N);
    }
    void arm(unsigned rows){
        float q[D];
        for(unsigned r=0;r<rows;r++){
            for(unsigned j=0;j<D;j++)q[j]=input[j*N+r];
            for(unsigned i=0;i<C;i++){
                auto s=vdupq_n_f32(0),t=s,u=s,v=s;
                auto p=cpu.data()+i*D;
                for(unsigned j=0;j<D;j+=16){
                    s=vfmaq_f32(s,vld1q_f32(p+j),vld1q_f32(q+j));
                    t=vfmaq_f32(t,vld1q_f32(p+j+4),vld1q_f32(q+j+4));
                    u=vfmaq_f32(u,vld1q_f32(p+j+8),vld1q_f32(q+j+8));
                    v=vfmaq_f32(v,vld1q_f32(p+j+12),vld1q_f32(q+j+12));
                }
                out[i*N+r]=vaddvq_f32((s+t)+(u+v));
            }
        }
    }
    void run(unsigned rows,unsigned route,int trial){
        auto t=Clock::now(),p=t,f=t;
        double gpu=0;
        if(route==0){arm(rows);f=Clock::now();}
        if(route==1){
            if(rows==1){
                auto ptr=static_cast<__fp16*>(a.contents);
                for(unsigned j=0;j<D;j++)ptr[j]=input[N*j];
            }else memcpy(a.contents,input.data(),sizeof input);
            p=Clock::now();
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            [e setComputePipelineState:rows==1?single:tiled];
            [e setBuffer:w offset:0 atIndex:0];[e setBuffer:a offset:0 atIndex:1];
            [e setBuffer:b offset:0 atIndex:2];[e setBytes:&rows length:4 atIndex:3];
            [e dispatchThreads:MTLSizeMake(rows==1?C*32:C*N/2,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
            f=Clock::now();
            require(cmd.status==MTLCommandBufferStatusCompleted,@"rank",cmd.error);
            gpu=1e6*(cmd.GPUEndTime-cmd.GPUStartTime);
            if(rows==1){
                auto ptr=static_cast<__fp16*>(b.contents);
                for(unsigned j=0;j<C;j++)out[j*N]=ptr[j];
            }else memcpy(out.data(),b.contents,sizeof out);
        }
        if(route==2){
            x->transfer(input,false);p=Clock::now();
            NSError* error=nil;
            BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:req error:&error];
            f=Clock::now();
            require(ok,@"ANE",error);
            y->transfer(out,true);
        }
        auto end=Clock::now();
        if(trial>=0)printf("time %u %d %u %.4f %.4f %.4f %.4f %.4f\n",rows,trial,route,
                           us(t,end),us(t,p),us(p,f),us(f,end),gpu);
    }
    void panel(unsigned rows,const filesystem::path& root){
        // Only column zero carries information in the single-query case.
        if(rows==1)for(unsigned i=0;i<D;i++)fill_n(input.data()+i*N+1,N-1,0);
        for(unsigned r=0;r<3;r++){
            run(rows,r,-1);
            ofstream file(root/(to_string(rows)+"-"+to_string(r)+".bin"),ios::binary);
            require(bool(file.write((char*)out.data(),sizeof out)),@"save");
        }
        for(int j=0;j<18;j++)for(int k=0;k<3;k++)@autoreleasepool{
            run(rows,(j+(j/3%2?2-k:k))%3,j);
        }
        for(int j=0;j<24;j++)for(int k=0;k<2;k++)@autoreleasepool{
            run(rows,1+(j+k)%2,j+18);
        }
    }
    ~Trial(){
        NSError* err=nil;
        BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&err];
        require(ok,@"unload",err);
    }
};
int main(int argc,char** argv){
    @autoreleasepool{
        auto root=filesystem::canonical(argv[0]).parent_path();
        auto op=make_unique<Trial>(root);
        op->panel(N,root);
        op->panel(1,root);
    }
}
