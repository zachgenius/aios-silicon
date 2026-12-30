// Opt-in graph host. Reuse the generated scalar code, input ABI and weight validation.
#define AIOS_WINDOW
#include "../graph/run.mm"

struct Matrix {
    unsigned m,k,n,ba,bb,width;
    bool linear;
    unsigned reader;
};
#include "matrices.inc"
static_assert(size(calls)==size(shapes));
using Pipeline=id<MTLComputePipelineState>;

static Pipeline pipeline(id<MTLDevice> device,filesystem::path root,const char* name) {
    auto url=[&](string ext) {
        return [NSURL fileURLWithPath:[NSString stringWithUTF8String:(root/(name+ext)).c_str()]];
    };
    NSError *err=nil;
    auto lib=[device newLibraryWithURL:url(".metallib") error:&err];
    check(lib,"library");
    auto cfg=[MTLBinaryArchiveDescriptor new];
    cfg.url=url(".archive");
    auto archive=[device newBinaryArchiveWithDescriptor:cfg error:&err];
    check(archive,"archive");
    auto d=[MTLComputePipelineDescriptor new];
    d.computeFunction=[lib newFunctionWithName:@"probe"];
    check(d.computeFunction,"entry");
    d.binaryArchives=@[archive];
    auto p=[device newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                             reflection:nil error:&err];
    check(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=64,"strict pipeline");
    return p;
}

using Clock=chrono::steady_clock;
static double ms(Clock::time_point start) {
    return chrono::duration<double,milli>(Clock::now()-start).count();
}
struct Metrics {
    double pack=0,gpu=0;
    double encode=0,commit=0,wait=0,finish=0,scalar=0;
    size_t packed=0,peak=0;
};

struct Engine {
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[device newCommandQueue];
    Pipeline dot,sum;
    vector<Pipeline> readers;
    id<MTLBuffer> data;
    vector<id<MTLBuffer>> scratch;
    size_t reserved=0;
    // All matrix commands complete before the next operation. Reuse one
    // maximum-sized buffer per reduction level across matrices and requests.
    void reserveScratch(){
        vector<size_t> levels;
        for(size_t j=0;j<size(calls);j++){
            size_t level=0;
            for(size_t width=shapes[j].width/2;width;width/=4,level++){
                if(level==levels.size()) levels.push_back(0);
                levels[level]=max(levels[level],width*calls[j].n);
            }
        }
        for(size_t n:levels){
            auto y=[device newBufferWithLength:4*(n+32) options:MTLResourceStorageModeShared];
            check(y,"scratch allocation");
            scratch.push_back(y);
            reserved+=y.length;
        }
        fprintf(stderr,"reserved=%zu bytes\n",reserved);
    }
    Metrics stats;
    bool profile=false;
    size_t matrices=0,dispatches=0,products=0;
    Engine(filesystem::path root,bool packed,bool separate) {
        check(queue && [device.name isEqualToString:@"Apple M3 Max"],"M3 Max required");
        check(arena<=device.maxBufferLength,"arena length");
        data=[device newBufferWithLength:arena options:MTLResourceStorageModeShared];
        check(data,"arena allocation");
        if(separate) for(unsigned i=1;i<=readerCount;i++)
            readers.push_back(pipeline(device,root,("direct"+to_string(i)).c_str()));
        if(packed) dot=pipeline(device,root,"mma");
        sum=pipeline(device,root,"aaa");
        fprintf(stderr,"%s strict dot and sum\n",device.name.UTF8String);
    }
    void run(Matrix s,const Call& h,unsigned char* mem,bool direct,bool reuse) {
        @autoreleasepool {
            auto ptr=[&](unsigned i){return reinterpret_cast<float*>(mem+h.off[i]);};
            auto a=ptr(0),b=ptr(1),out=ptr(4);
            size_t count=size_t(s.width)*h.n;
            check(count<=4194304 && s.width>=s.k && s.width>=2,"packed extent");
            size_t temporary=0;
            id<MTLBuffer> input=nil;
            if(direct){
                check(s.reader && s.reader<=readers.size(),"direct reader missing");
                check(h.off[0]<=arena && size_t(s.ba)*s.m*s.k<=(arena-h.off[0])/4 &&
                      h.off[1]<=arena && size_t(s.bb)*s.k*s.n<=(arena-h.off[1])/4,"operand bounds");
            }else{
                auto start=Clock::now();
                // Each adjacent pair of products becomes (a0,b0,a1,b1).
                input=[device newBufferWithLength:8*count options:MTLResourceStorageModeShared];
                check(input,"input allocation");
                auto dest=static_cast<float*>(input.contents);
                for(unsigned i=0;i<h.n;i++){
                    size_t group=i/s.n/s.m;
                    size_t left=((s.ba==1?0:group)*s.m+(i/s.n)%s.m)*s.k;
                    size_t right=(s.bb==1?0:group)*s.k*s.n;
                    for(unsigned j=0;j<s.k;j++){
                        *dest++=a[left+j];
                        *dest++=b[right+(s.linear?(i%s.n)*s.k+j:j*s.n+i%s.n)];
                    }
                    dest=fill_n(dest,2*(s.width-s.k),0.0f);
                }
                stats.pack+=ms(start);
                stats.packed+=8*count;
                temporary=8*count;
            }
            Clock::time_point t;
            if(profile)t=Clock::now();
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            check(enc,"command encoder");
            vector<id<MTLBuffer>> stages;
            for(size_t n=count/2;;n/=4){
                auto y=reuse?scratch.at(stages.size()):
                    [device newBufferWithLength:4*(n+32) options:MTLResourceStorageModeShared];
                check(y && y.length>=4*(n+32),"partial allocation");
                auto guard=static_cast<uint32_t*>(y.contents);
                fill_n(guard,16,0xa5a5a5a5u);
                fill_n(guard+n+16,16,0xa5a5a5a5u);
                temporary+=y.length;
                if(direct && stages.empty()){
                    [enc setComputePipelineState:readers[s.reader-1]];
                    [enc setBuffer:this->data offset:h.off[0] atIndex:0];
                    [enc setBuffer:this->data offset:h.off[1] atIndex:2];
                }else{
                    [enc setComputePipelineState:(stages.empty()?dot:sum)];
                    [enc setBuffer:input offset:(stages.empty()?0:64) atIndex:0];
                }
                [enc setBuffer:y offset:64 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
                stages.push_back(y);
                input=y;
                if(n==h.n)break;
                check(n>h.n && n%4==0,"reduction width");
            }
            [enc endEncoding];
            if(profile){stats.encode+=ms(t);t=Clock::now();}
            [cmd commit];
            if(profile){stats.commit+=ms(t);t=Clock::now();}
            [cmd waitUntilCompleted];
            if(profile){stats.wait+=ms(t);t=Clock::now();}
            check(cmd.status==MTLCommandBufferStatusCompleted,"matrix execution");
            stats.peak=max(stats.peak,reuse?reserved:temporary);
            stats.gpu+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
            size_t used=count/2;
            for(auto y:stages){
                auto guard=static_cast<uint32_t*>(y.contents);
                for(size_t j=0;j<16;j++)
                    check(guard[j]==0xa5a5a5a5u && guard[used+16+j]==0xa5a5a5a5u,"guard");
                used/=4;
            }
            auto result=static_cast<float*>(input.contents)+16;
            for(unsigned i=0;i<h.n;i++)
                out[i]=h.count==3?result[i]+ptr(2)[i%s.n]:result[i];
            if(profile)stats.finish+=ms(t);
            matrices++;
            products+=size_t(h.n)*s.k;
            dispatches+=stages.size();
        }
    }
};

#ifndef ISA_CUSTOM_HOST
int main(int argc,char** argv) { @autoreleasepool {
    try {
        string mode=argc==2?argv[1]:"";
        bool pool=mode=="--compare-reuse" || mode=="--compare-final";
        bool compare=pool || mode=="--compare";
        bool reuse=mode=="--reuse" || mode=="--profile";
        bool direct=reuse || mode=="--direct";
        check(argc==1 || ((direct || compare) && readerCount),"unsupported mode");
        auto root=filesystem::canonical(argv[0]).parent_path();
        Engine engine(root,!direct && mode!="--compare-reuse",direct || compare);
        engine.profile=mode=="--profile";
        if(pool || reuse) engine.reserveScratch();
        auto mem=static_cast<unsigned char*>(engine.data.contents);
        load(root/"data.bin",mem);
        unsigned jobs=0;
        for(int c;(c=getchar())!=EOF;){
            check(jobs<64,"request limit");
            if(compare){
                check(c==(mode=="--compare-reuse"?'D':'P') || c==(pool?'R':'D'),"invalid path");
                reuse=c=='R';
                direct=c!='P';
            }else check(ungetc(c,stdin)!=EOF,"input");
            for(auto x:inputs) check(fread(mem+x.off,1,x.n,stdin)==x.n,"incomplete request");
            engine.stats={};
            auto before=engine.matrices;
            auto launches=engine.dispatches;
            auto start=Clock::now();
            unsigned err=0;
            for(size_t j=0;j<size(calls);j++){
                auto& h=calls[j];
                if(shapes[j].k) engine.run(shapes[j],h,mem,direct,reuse);
                else {
                    Clock::time_point t;
                    if(engine.profile)t=Clock::now();
                    for(unsigned i=0;i<h.n;i++) ::apply(h,mem,i,&err);
                    if(engine.profile)engine.stats.scalar+=ms(t);
                }
                check(!err,"index outside tensor");
            }
            if(engine.profile){
                double elapsed=ms(start);
                auto s=engine.stats;
                fprintf(stderr,"profile %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",elapsed,
                        s.scalar,s.encode,s.commit,s.wait,s.finish,s.gpu);
            }
            if(compare){
                double total=ms(start);
                auto s=engine.stats;
                fprintf(stderr,"sample %c %.6f %.6f %.6f %zu %zu %zu %zu\n",
                        c,total,s.pack,s.gpu,s.packed,s.peak,engine.matrices-before,engine.dispatches-launches);
            }
            for(auto x:outputs)check(fwrite(mem+x.off,1,x.n,stdout)==x.n,"output");
            ++jobs;
        }
        check(jobs && !ferror(stdin),"no input");
        fprintf(stderr,"jobs=%u matrices=%zu dispatches=%zu products=%zu submissions=%zu waits=%zu\n",
                jobs,engine.matrices,engine.dispatches,engine.products,engine.matrices,engine.matrices);
        return 0;
    }catch(const exception& e){
        fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}}
#endif
