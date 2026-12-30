// Ordered GPU segments for the G15S experiments. Use the E141 host as control.
#define ISA_CUSTOM_HOST
#include "host.mm"
struct Step {unsigned level,aux;};
#include "resident.inc"
static_assert(size(steps)==size(calls));

struct Resident: Engine {
    vector<Pipeline> aux;
    id<MTLBuffer> error;
    size_t submits=0;
    Resident(filesystem::path root):Engine(root,false,true) {
        reserveScratch();
        error=[device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        check(error,"status buffer");
        aux.push_back(nil);
        for(unsigned i=1;i<=auxCount;i++)
            aux.push_back(pipeline(device,root,("aux"+to_string(i)).c_str()));
    }
    void guards(bool reset){
        // Across a segment the same buffer may hold different active lengths.
        // Check the outer bounds of each maximum-sized allocation.
        for(auto y:scratch){
            auto p=static_cast<uint32_t*>(y.contents);
            for(unsigned i=0;i<16;++i){
                size_t j=y.length/4-16+i;
                if(reset) p[i]=p[j]=0xa5a5a5a5u;
                else check(p[i]==0xa5a5a5a5u && p[j]==0xa5a5a5a5u,"scratch guard");
            }
        }
    }
    void launch(id<MTLComputeCommandEncoder> enc,size_t n){
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        dispatches++;
    }
    void product(id<MTLComputeCommandEncoder> enc,Matrix s,const Call& h){
        check(s.reader && s.reader<=readers.size() && s.width>=s.k &&
              size_t(s.width)*h.n<=4194304,"matrix format");
        check(h.off[0]<=arena && size_t(s.ba)*s.m*s.k<=(arena-h.off[0])/4 &&
              h.off[1]<=arena && size_t(s.bb)*s.k*s.n<=(arena-h.off[1])/4 &&
              h.off[4]<=arena && h.n<=(arena-h.off[4])/4,"matrix bounds");
        size_t level=0;
        for(size_t width=s.width/2;width;width/=4,level++){
            const size_t n=width*h.n;
            if(!level){
                [enc setComputePipelineState:readers.at(s.reader-1)];
                [enc setBuffer:data offset:h.off[0] atIndex:0];
                [enc setBuffer:data offset:h.off[1] atIndex:2];
            }else{
                [enc setComputePipelineState:sum];
                [enc setBuffer:scratch.at(level-1) offset:64 atIndex:0];
            }
            if(width==1){
                [enc setBuffer:data offset:h.off[4] atIndex:1];
            }else{
                auto y=scratch.at(level);
                check(4*(n+32)<=y.length && width%4==0,"partial bounds");
                [enc setBuffer:y offset:64 atIndex:1];
            }
            launch(enc,n);
        }
        matrices++;
        products+=size_t(h.n)*s.k;
    }
    void segment(size_t begin,size_t end){
        @autoreleasepool {
            auto t=Clock::now();
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            check(enc,"encoder");
            // Keep the compiler's sequential order, including arena slot reuse.
            for(size_t j=begin;j<end;j++){
                auto h=calls[j];
                if(shapes[j].k)product(enc,shapes[j],h);
                if(steps[j].aux){
                    [enc setComputePipelineState:aux.at(steps[j].aux)];
                    for(unsigned k=0;k<h.count;k++)[enc setBuffer:data offset:h.off[k] atIndex:k];
                    [enc setBuffer:data offset:h.off[4] atIndex:4];
                    [enc setBuffer:error offset:0 atIndex:5];
                    launch(enc,h.n);
                }
            }
            [enc endEncoding];
            stats.encode+=ms(t);
            t=Clock::now();
            [cmd commit];
            stats.commit+=ms(t);
            t=Clock::now();
            [cmd waitUntilCompleted];
            stats.wait+=ms(t);
            submits++;
            check(cmd.status==MTLCommandBufferStatusCompleted,"segment failed");
            stats.gpu+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
            check(!*static_cast<uint32_t*>(error.contents),"index outside tensor");
        }
    }
    void execute(unsigned level,unsigned char* mem){
        unsigned err=0;
        if(level){
            guards(true);
            *static_cast<uint32_t*>(error.contents)=0;
        }
        for(size_t j=0;j<size(calls);){
            if(steps[j].level<=level){
                auto start=j++;
                while(j<size(calls) && steps[j].level<=level)j++;
                segment(start,j);
            }else{
                const auto& h=calls[j];
                if(shapes[j].k){
                    run(shapes[j],h,mem,true,true);
                    submits++;
                }else{
                    for(unsigned i=0;i<h.n;i++)::apply(h,mem,i,&err);
                    check(!err,"index outside tensor");
                }
                j++;
            }
        }
        if(level)guards(false);
    }
};

int main(int argc,char** argv){ @autoreleasepool {
    try{
        check(argc==2,"expected R, M, E, F or stream");
        auto root=filesystem::canonical(argv[0]).parent_path();
        string mode=argv[1],keys="RMEF";
        bool stream=mode=="stream";
        check(stream || (mode.size()==1 && keys.find(mode)!=string::npos),"mode");
        Resident engine(root);
        auto mem=static_cast<unsigned char*>(engine.data.contents);
        load(root/"data.bin",mem);
        unsigned jobs=0;
        for(int c;(c=getchar())!=EOF;){
            check(jobs<64,"request limit");
            if(!stream)check(ungetc(c,stdin)!=EOF,"input");
            char key=stream?char(c):mode[0];
            auto level=keys.find(key);
            check(level!=string::npos,"invalid schedule");
            for(auto x:inputs)check(fread(mem+x.off,1,x.n,stdin)==x.n,"incomplete request");
            auto cm=engine.matrices,cd=engine.dispatches,cs=engine.submits;
            engine.stats={};
            auto t=Clock::now();
            engine.execute(unsigned(level),mem);
            double total=ms(t);
            auto s=engine.stats;
            fprintf(stderr,"job %c %.6f %.6f %zu %zu %zu\n",key,total,s.gpu,
                    engine.matrices-cm,engine.dispatches-cd,engine.submits-cs);
            for(auto x:outputs)check(fwrite(mem+x.off,1,x.n,stdout)==x.n,"output");
            ++jobs;
        }
        check(jobs && !ferror(stdin),"missing input");
        return 0;
    }catch(const exception& e){
        fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}}
