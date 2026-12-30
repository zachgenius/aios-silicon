// E226. Standalone experiment on the linked original checkpoint.
#include <thread>
#define main originalMain
#include "../graph/window.mm"
#undef main

struct Curve : Worker {
    static constexpr size_t stride=stateBase-weights;
    static_assert(weights+8*stride<=batch::base && stride%256==0);
    static constexpr unsigned limit=4160;
    Pipe linear[9][pipelines]={},ordinary[pipelines][8]={},put,attention,groupMerge;
    Buffer scratch;
    unsigned partialStride;

    Curve(filesystem::path base,filesystem::path root):Worker(limit,base/"data.bin",true){
        check(width==16 && cacheBytes==4,"segment layout");
        partialStride=heads*(dim+2)*((limit+15)/16)/4;
        scratch=allocate(8*partialStride*16);
        NSError* err=nil;
        auto code=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:(root/"curve.metal").c_str()]
                                           encoding:NSUTF8StringEncoding error:&err];
        check(code,"curve source");
        auto opts=[MTLCompileOptions new];
        opts.mathMode=MTLMathModeSafe;
        auto lib=[device newLibraryWithSource:code options:opts error:&err];
        if(!lib)NSLog(@"%@",err);
        check(lib,"curve library");
        auto compile=[&](NSString* name)->Pipe{
            auto f=[lib newFunctionWithName:name];
            check(f,"missing row function");
            auto p=[device newComputePipelineStateWithFunction:f error:&err];
            check(p && p.threadExecutionWidth==32,"curve pipeline");
            return p;
        };
        bindGroups(compile);
    }
#include "../isa/group_dispatch.inc"

    // E229. The only input to inference is the prompt. The oracle is used
    // after completion to audit first emission and the subsequent greedy steps.
    void first(unsigned n,unsigned count){
        check(n && n<32 && count && count<=64,"short bounds");
        vector<unsigned> ids(n);
        vector<float> gold(count*batch::vocab);
        check(fread(ids.data(),4,n,stdin)==n && fread(gold.data(),4,gold.size(),stdin)==gold.size(),"payload");
        for(unsigned x:ids)check(x<batch::vocab,"prompt ID");
        auto m=static_cast<unsigned char*>(data.contents);
        auto t=static_cast<batch::Tape*>(tape.contents);
        for(unsigned sample=0;sample<64;sample++){
            unsigned k;
            check(fread(&k,4,1,stdin)==1 && k<=n,"plan length");
            if(!k)return;
            vector<unsigned> plan(k);
            check(fread(plan.data(),4,k,stdin)==k,"plan");
            unsigned total=0;
            for(unsigned code:plan){
                check(code==1 || (code>=12 && code<=18),"prompt group");
                total+=code%10;
            }
            check(total==n,"prompt coverage");
            this_thread::sleep_for(chrono::milliseconds(50));
            auto begin=batch::Clock::now();
            *t={};t->limit=count;t->vocabSize=batch::vocab;
            *static_cast<unsigned*>(error.contents)=0;
            double gpu=0;
            auto finish=[&](id<MTLCommandBuffer> cmd,Encoder e){
                [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
                check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(error.contents),"GPU");
                gpu+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
            };
            unsigned pos=0;
            for(unsigned code:plan) @autoreleasepool{
                unsigned rows=code%10;
                for(unsigned r=0;r<rows;r++){
                    auto p=m+r*stride;
                    *reinterpret_cast<int64_t*>(p+inputs[0].off)=ids[pos+r];
                    *reinterpret_cast<int64_t*>(p+inputs[1].off)=pos+r;
                }
                auto cmd=[queue commandBuffer];
                auto e=[cmd computeCommandEncoder];
                bool last=pos+rows==n;
                if(rows==1)encode(e,pos,1,last,true);
                else group(e,pos,rows,true,true,last);
                finish(cmd,e);
                pos+=rows;
            }
            double wall=batch::ms(begin,batch::Clock::now()),firstGpu=gpu;
            for(unsigned j=0;j<count;j++) @autoreleasepool{
                if(j){
                    auto cmd=[queue commandBuffer];
                    auto e=[cmd computeCommandEncoder];
                    unsigned args[2]={j-1,n+j-1};
                    [e setComputePipelineState:feed];
                    [e setBuffer:tape offset:offsetof(batch::Tape,output) atIndex:0];
                    [e setBuffer:data offset:inputs[0].off atIndex:1];
                    [e setBuffer:data offset:inputs[1].off atIndex:2];
                    [e setBytes:args length:sizeof(args) atIndex:3];
                    [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
                    encode(e,n+j-1,1,true,true);
                    finish(cmd,e);
                }
                auto g=gold.data()+j*batch::vocab;
                check(t->count==j+1 && t->output[j]==max_element(g,g+batch::vocab)-g &&
                      !memcmp(m+outputs[0].off,g,batch::vocab*4),"first or continuation");
            }
            printf("first %u %.6f %.6f\n",n,wall,firstGpu);
        }
        check(false,"test limit");
    }

    void test(unsigned pos,unsigned count){
        check(pos && pos<=4096 && count && count<=63,"bounds");
        vector<unsigned> prefix(pos),ids(count+1);
        vector<float> gold(count*batch::vocab);
        auto read=[](auto& v){check(fread(v.data(),4,v.size(),stdin)==v.size(),"payload");};
        read(prefix);read(ids);read(gold);
        for(auto v:prefix)check(v<batch::vocab,"prefix ID");
        for(auto v:ids)check(v<batch::vocab,"known ID");
        run(prefix,1,false,true);
        auto t=static_cast<batch::Tape*>(tape.contents);
        check(t->output[0]==ids[0],"anchor");
        auto m=static_cast<unsigned char*>(data.contents);
        for(unsigned sample=0;sample<256;sample++){
            unsigned k;
            check(fread(&k,4,1,stdin)==1 && k<=count,"schedule");
            if(!k)return;
            vector<unsigned> plan(k);read(plan);
            this_thread::sleep_for(chrono::milliseconds(30));
            unsigned offset=0;
            double wall=0,gpu=0;
            for(unsigned code:plan) @autoreleasepool{
                unsigned n=code%10;
                check(n && n<=8 && (code==1 || (n>=2 && code<20)) && offset+n<=count,"width");
                auto begin=batch::Clock::now();
                t->count=0;t->limit=n;
                for(unsigned r=0;r<n;r++){
                    auto p=m+r*stride;
                    *reinterpret_cast<int64_t*>(p+inputs[0].off)=ids[offset+r];
                    *reinterpret_cast<int64_t*>(p+inputs[1].off)=pos+offset+r;
                }
                auto cmd=[queue commandBuffer];
                auto e=[cmd computeCommandEncoder];
                if(n==1)encode(e,pos+offset,1,true,true);
                else group(e,pos+offset,n,code>=10);
                [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
                wall+=batch::ms(begin,batch::Clock::now());
                gpu+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
                check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(error.contents)
                      && t->count==n,"GPU error");
                for(unsigned r=0;r<n;r++){
                    if(t->output[r]!=ids[offset+r+1] ||
                       memcmp(m+outputs[0].off+r*stride,&gold[(offset+r)*batch::vocab],batch::vocab*4)){
                        fprintf(stderr,"mismatch pos=%u code=%u row=%u\n",pos+offset,code,r);
                        check(false,"serial logits");
                    }
                }
                offset+=n;
            }
            printf("sample %u %.6f %.6f\n",offset,wall,gpu);
        }
        check(false,"schedule limit");
    }
};

int main(int argc,char** argv){
    try {@autoreleasepool{
        check(argc==2 || (argc==3 && string(argv[2])=="first"),"base");
        Curve w(argv[1],filesystem::canonical(argv[0]).parent_path());
        unsigned pos,n,jobs=0;
        while(fread(&pos,4,1,stdin)) @autoreleasepool{
            check(++jobs<=8 && fread(&n,4,1,stdin)==1,"header");
            if(argc==3)w.first(pos,n);else w.test(pos,n);
        }
    }}catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
