// E253-257. Experimental worker, compiled against a checked schedule.
#define main WindowMain
#include "../graph/window.mm"
#undef main
#include <sys/resource.h>
#include <mach/mach.h>
#include <random>
#include "fan.inc"

struct Branches:Worker {
    using Worker::Worker;
    Pipe push,one,two,finish;
    Buffer audit;
    unsigned prefix=0;
    void prepare(const filesystem::path& root){
        push=strictPipe(device,root,"branchPut",128);
        one=strictPipe(device,root,"branchOne",128);
        two=strictPipe(device,root,"branchTwo",128);
        finish=strictPipe(device,root,"branchMerge",128);
    }
    void memory(){
        rusage usage{};
        task_vm_info_data_t info{};
        mach_msg_type_number_t n=TASK_VM_INFO_COUNT;
        check(!getrusage(RUSAGE_SELF,&usage) &&
              task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&info,&n)==KERN_SUCCESS,"memory");
        fprintf(stderr,"bytes buffers=%zu cache=%zu metal=%llu rss_peak=%llu footprint=%llu peak_footprint=%llu\n",
                bytes,cacheFootprint(),(unsigned long long)device.currentAllocatedSize,
                (unsigned long long)usage.ru_maxrss,(unsigned long long)info.phys_footprint,(unsigned long long)info.ledger_phys_footprint_peak);
    }
    double submit(id<MTLCommandBuffer> cmd){
        [cmd commit];[cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted &&
              !*static_cast<unsigned*>(error.contents),"branch execution");
        return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
    }
    void prime(const vector<unsigned>& ids){
        prefix=unsigned(ids.size());
        check(prefix && prefix%tileRows==0 && prefix<span,"prefix");
        auto m=static_cast<unsigned char*>(data.contents);
        *static_cast<unsigned*>(error.contents)=0;
        double gpu=0;
        auto before=batch::Clock::now();
        for(unsigned pos=0;pos<prefix;pos+=tileRows)@autoreleasepool{
            for(unsigned j=0;j<tileRows;j++){
                reinterpret_cast<int64_t*>(m+pp::inputs[0].off)[j]=ids[pos+j];
                reinterpret_cast<int64_t*>(m+pp::inputs[1].off)[j]=pos+j;
            }
            auto cmd=[queue commandBuffer];auto e=[cmd computeCommandEncoder];
            encode(e,pos,tileRows,false,true);
            [e endEncoding];gpu+=submit(cmd);
        }
        fprintf(stderr,"prime %u wall_ms=%.4f gpu_ms=%.4f\n",prefix,batch::ms(before,batch::Clock::now()),gpu);
    }
    void forkRow(Encoder e,unsigned pos,unsigned branches,unsigned depth,unsigned fan){
        Direct d{*this,e,{heads,kv,dim,span,pos,depth,pos+1,(pos+16)/16,prefix,partialStride},1};
        d.bind(5,error);
        auto grid=[&](Pipe p,unsigned threads,unsigned count){
            [e setComputePipelineState:p];
            [e dispatchThreads:MTLSizeMake(threads,count,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        };
        for(auto a:program){
            const auto& c=calls[a.call];
            switch(a.kind){
                case 0:
                    for(unsigned j=0;j<c.count;j++)d.bind(j,data,c.off[j]);
                    d.bind(4,data,c.off[4]);
                    grid(ordinary[c.kernel][a.mask],c.threads,branches);
                    break;
                case 1:
                    d.bind(0,data,c.off[0]);d.bind(1,data,c.off[1]);d.bind(4,data,c.off[4]);
                    d.dispatch(linear[branches][c.kernel],c.threads);
                    break;
                case 2:
                    d.params();d.bind(0,data,c.off[1]);d.bind(1,data,calls[a.call+1].off[1]);
                    d.bind(2,cache[a.slot]);d.bind(4,cache[a.slot+1]);grid(push,kv*32,branches);
                    break;
                case 3:
                    d.params();d.bind(0,data,c.off[0]);d.bind(1,cache[a.slot]);d.bind(2,cache[a.slot+1]);
                    d.bind(4,scratch);d.bind(6,data,calls[a.call+1].off[1]);
                    grid(fan==2?two:one,kv*d.z.parts*32,branches/fan);
                    d.bind(0,scratch);d.bind(4,data,calls[a.call+2].off[4]);
                    grid(finish,heads*32*32,branches);
                    break;
            }
        }
        for(unsigned r=0;r<branches;r++)d.choose(outputs[0].off+r*stride);
    }
    vector<unsigned> expand(const vector<unsigned>& seeds,unsigned steps,unsigned mode,int round,bool scores){
        unsigned b=unsigned(seeds.size());
        check(b && b<=8 && steps && steps<=64/b && prefix+b*steps<=span &&
              mode<=2 && (!mode || (b>=2 && b%mode==0)),"fan bounds");
        for(auto v:seeds)check(v<batch::vocab,"seed");
        auto t=static_cast<batch::Tape*>(tape.contents);
        size_t rowBytes=outputs[0].n;
        if(scores && !audit)audit=allocate(64*rowBytes);
        auto start=batch::Clock::now();
        *t={};t->limit=b*steps;t->vocabSize=batch::vocab;
        copy(seeds.begin(),seeds.end(),t->prompt);
        auto cmd=[queue commandBuffer];auto e=[cmd computeCommandEncoder];
        for(unsigned j=0;j<b*steps;){
            unsigned rows=mode?b:1, tick=mode?j/b:j%steps, pos=prefix+tick;
            for(unsigned r=0;r<rows;r++){
                unsigned next[]={tick?j-rows+r:(mode?r:j/steps),pos};
                [e setComputePipelineState:feed];
                [e setBuffer:tape offset:(tick?offsetof(batch::Tape,output):offsetof(batch::Tape,prompt)) atIndex:0];
                [e setBuffer:data offset:inputs[0].off+stride*r atIndex:1];
                [e setBuffer:data offset:inputs[1].off+stride*r atIndex:2];
                [e setBytes:next length:sizeof(next) atIndex:3];
                [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            }
            if(mode)forkRow(e,pos,b,steps,mode);else encode(e,pos,1,true,true);
            if(scores){
                [e endEncoding];
                auto blit=[cmd blitCommandEncoder];
                for(unsigned r=0;r<rows;r++){
                    unsigned index=mode?r*steps+tick:j;
                    [blit copyFromBuffer:data sourceOffset:outputs[0].off+r*stride
                           toBuffer:audit destinationOffset:rowBytes*index size:rowBytes];
                }
                [blit endEncoding];e=[cmd computeCommandEncoder];
            }
            j+=rows;
        }
        [e endEncoding];
        auto sent=batch::Clock::now();
        double gpu=submit(cmd),wall=batch::ms(start,batch::Clock::now());
        check(t->count==b*steps && gpu>0,"coverage");
        vector<unsigned> hist;
        for(unsigned r=0;r<b;r++)for(unsigned i=0;i<steps;i++)
            hist.push_back(t->output[mode?i*b+r:r*steps+i]);
        if(scores)check(fwrite(audit.contents,rowBytes,hist.size(),stdout)==hist.size(),"output");
        else{
            printf("trial %d %u %u %.6f %.6f %.6f",round,b,mode,wall,gpu,batch::ms(start,sent));
            for(auto x:hist)printf(" %u",x);
            puts("");fflush(stdout);
        }
        return hist;
    }
    string ancestor(){
        CC_SHA256_CTX ctx;CC_SHA256_Init(&ctx);
        for(auto b:cache)for(unsigned h=0;h<kv;h++)
            CC_SHA256_Update(&ctx,static_cast<float*>(b.contents)+size_t(h)*span*dim,prefix*dim*4);
        unsigned char hash[32];CC_SHA256_Final(hash,&ctx);
        return string((char*)hash,32);
    }
};

#ifndef AIOS_BRANCH_LIBRARY
int main(int argc,char** argv){
    try{@autoreleasepool{
        check(argc==3,"archive and mode");
        string action=argv[2];
        bool scores=action=="scores",time=action=="time",solo=action=="solo";
        check(scores || time || solo || action=="memory","action");
        unsigned header[3];
        check(fread(header,4,3,stdin)==3,"header");
        unsigned n=header[0],b=header[1],steps=header[2];
        check(n && n%tileRows==0 && n<32768 && b && b<=8 && !(b&(b-1)) &&
              steps && steps<=64/b && n+b*steps<=capacity,"request bounds");
        vector<unsigned> ids(n),seeds(b);
        check(fread(ids.data(),4,n,stdin)==n && fread(seeds.data(),4,b,stdin)==b && fgetc(stdin)==EOF,"payload");
        for(auto v:ids)check(v<batch::vocab,"prefix token");
        for(auto v:seeds)check(v<batch::vocab,"seed");
        auto root=filesystem::path(argv[1]);
        Branches w(n+(solo?1:b)*steps,root/"data.bin",true);
        if(!solo)w.prepare(root);
        w.prime(ids);
        string first=scores?w.ancestor():"";
        vector<unsigned> order=b==1?vector<unsigned>{0}:vector<unsigned>{0,1,2};
        mt19937 gen(257);
        vector<unsigned> gold;
        for(int r=time?-1:0;r<(time?6:(scores?3:1));r++){
            if(scores && r)reverse(seeds.begin(),seeds.end());
            if(time && r>=0){
                if(r%2)reverse(order.begin(),order.end());else shuffle(order.begin(),order.end(),gen);
            }
            if(scores)gold.clear();
            if(solo)order={0};
            else if(!time && !scores && b>1)order={2};
            for(unsigned mode:order)@autoreleasepool{
                if(time)[NSThread sleepForTimeInterval:.08];
                auto row=w.expand(seeds,steps,mode,r,scores);
                if(gold.empty())gold=row;
                check(row==gold,"branch history");
            }
        }
        if(scores)check(first==w.ancestor(),"ancestor changed");
        w.memory();
    }}catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
#endif
