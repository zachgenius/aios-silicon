// E200. An isolated laboratory image. Never part of the request runner.
#define main windowMain
#include "../graph/window.mm"
#undef main
struct Blob { NSData* data; };
static NSData* pack(const Blob& b){return b.data;}
#include "runtime.hpp"
using Clock=chrono::steady_clock;
static double ms(Clock::time_point t){return chrono::duration<double,milli>(Clock::now()-t).count();}
constexpr unsigned N=256,D=1024;
using Matrix=array<__fp16,N*D>;
constexpr size_t bytes=N*D*sizeof(float);

static void save(const char* path,const void* data){
    ofstream f(path,ios::binary);
    check(bool(f.write(static_cast<const char*>(data),bytes)),"save");
}
static void metal(const filesystem::path& root){
    Worker w(N,root/"data.bin",true);
    auto arena=static_cast<unsigned char*>(w.data.contents);
    auto ids=reinterpret_cast<int64_t*>(arena+pp::inputs[0].off);
    auto pos=reinterpret_cast<int64_t*>(arena+pp::inputs[1].off);
    check(fread(ids,8,N,stdin)==N,"tokens");
    for(unsigned i=0;i<N;i++){check(ids[i]>=0 && ids[i]<batch::vocab,"id");pos[i]=i;}
    *static_cast<unsigned*>(w.error.contents)=0;
    auto x=w.allocate(bytes);
    auto cmdRun=[&](unsigned count){
        auto cmd=[w.queue commandBuffer];
        Encoder e=[cmd computeCommandEncoder];
        Worker::Direct d{w,e,{heads,kv,dim,N,0,N,N,0,0,0},N};
        d.bind(5,w.error);
        if(!count)d.prefix();
        for(unsigned i=0;i<count;i++)d.ffn(x);
        [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(w.error.contents),"Metal");
        return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
    };
    cmdRun(0);
    memcpy(x.contents,arena+pp::calls[29].off[0],bytes);
    save("x.bin",x.contents);
    cmdRun(1);
    auto y=arena+pp::calls[32].off[4];
    vector<unsigned char> ref(y,y+bytes);
    save("metal.bin",y);
    for(int i=-1;i<9;i++)@autoreleasepool{
        auto elapsed=cmdRun(12);
        check(elapsed>0 && !memcmp(y,ref.data(),bytes),"GPU repeat");
        if(i>=0)printf("gpu_ms %.8f\n",elapsed/12);
    }
}
static void ane(){
    vector<float> x(D*N),y(D*N),ref;
    ifstream input("x.bin",ios::binary);
    check(bool(input.read(reinterpret_cast<char*>(x.data()),bytes)),"input");
    auto start=Clock::now();
    Blob weights{[NSData dataWithContentsOfFile:@"weights.bin"]};
    check(weights.data.length>0,"weights");
    id model=prepare(weights,@"ffn.mil");
    Surface<Matrix> a,b;
    auto in=make_unique<Matrix>(),out=make_unique<Matrix>();
    id req=[NSClassFromString(@"_ANERequest") requestWithInputs:@[a.wrapper] inputIndices:@[@0]
        outputs:@[b.wrapper] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
    require(req,@"ANE request");
    printf("setup_ms %.4f\n",ms(start));
    for(int i=-2;i<9;i++)@autoreleasepool{
        auto t=Clock::now();
        for(unsigned j=0;j<D;j++)for(unsigned r=0;r<N;r++)(*in)[j*N+r]=__fp16(x[r*D+j]/8);
        a.transfer(*in,false);
        NSError* err=nil;
        auto u=Clock::now();
        BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:req error:&err];
        double eval=ms(u);
        require(ok,@"evaluation",err);
        b.transfer(*out,true);
        for(unsigned j=0;j<D;j++)for(unsigned r=0;r<N;r++)y[r*D+j]=float((*out)[j*N+r])/128;
        auto total=ms(t);
        if(i==-2){ref=y;save("ane.bin",y.data());}
        check(eval>0 && total>=eval && !memcmp(ref.data(),y.data(),bytes),"ANE repeat");
        if(i>=0)printf("ane_ms %.8f %.8f\n",eval,total);
    }
    NSError* err=nil;
    BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&err];
    require(ok,@"unload",err);
}
#ifdef AIOS_SHARED_FFN
#include "ffn_shared.hpp"
#else
int main(int argc,char**argv){@autoreleasepool{try{
    check(argc==2 && getenv("WITH_ANE") && string(getenv("WITH_ANE"))=="1","opt in");
    if(string(argv[1])=="metal")metal(filesystem::canonical(argv[0]).parent_path());
    else {check(string(argv[1])=="ane","mode");ane();}
    return 0;
}catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}}
#endif
