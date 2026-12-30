// Two already available requests, independent histories, fixed-length benchmark mode.
#define main ordinaryMain
#include "../graph/window.mm"
#undef main

struct Dual:Worker {
    Buffer second[states],other;
#include "multi.inc"
    Dual(const filesystem::path& root):Worker(4160,root/"data.bin",true){
        for(auto& b:second)b=allocate(size_t(kv)*dim*span*cacheBytes);
        other=allocate(sizeof(batch::Tape));
        loadMulti(root);
#ifdef AIOS_TAIL_TEST
        check(hasTail && interval==1,"tail diagnostic");
        staging=allocate(16*span);
#endif
    }
    void exchangeState(){
        for(unsigned i=0;i<states;i++)swap(cache[i],second[i]);
        swap(tape,other);
    }
    void generate(vector<unsigned> (&ids)[2],unsigned count,bool scores,unsigned route){
#ifdef AIOS_TAIL_TEST
        interval=route==1?16:1;
        padShort=route==2;
        route=0;
#endif
        auto start=batch::Clock::now();
        for(auto& p:ids){
#ifdef AIOS_AHEAD
            ahead->reset(p.size()>=512?route:0);
#else
            check(!route,"route");
#endif
            run(p,1,scores,true);
            static_cast<batch::Tape*>(tape.contents)->limit=count;
            exchangeState();
        }
        auto first=batch::Clock::now();
        unsigned submissions=0;
        double gpu=0;
        Buffer tapes[]={tape,other};
        for(unsigned j=1;j<count;) @autoreleasepool{
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            Direct d{*this,e,{},1};
            d.bind(5,error);
            do {
                unsigned positions[2];
                for(unsigned r=0;r<2;r++){
                    positions[r]=unsigned(ids[r].size())+j-1;
                    check(positions[r]<span,"position");
                    unsigned next[2]={j-1,positions[r]};
                    d.bind(0,tapes[r],offsetof(batch::Tape,output));
                    d.bind(1,data,inputs[0].off+rowBytes*r);
                    d.bind(2,data,inputs[1].off+rowBytes*r);
                    [e setBytes:next length:sizeof(next) atIndex:3];
                    d.dispatch(feed,1,1);
                }
                projectRows(e,positions);
                for(unsigned r=0;r<2;r++){
                    d.bind(0,data,outputs[0].off+r*rowBytes);
                    d.bind(1,tapes[r]);d.bind(2,error);
                    d.dispatch(pick,256,256);
                }
                j++;
            }while(!scores && j<count);
            [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(error.contents),
                  "dual execution");
            submissions++;
            gpu+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
            if(scores)for(unsigned r=0;r<2;r++){
                auto ptr=static_cast<unsigned char*>(data.contents)+outputs[0].off+r*rowBytes;
                check(fwrite(ptr,1,outputs[0].n,stdout)==outputs[0].n,"score row");
            }
        }
        auto end=batch::Clock::now();
        if(!scores)printf("%u %.7f %.7f %.7f",submissions,batch::ms(start,first),batch::ms(first,end),gpu);
        for(auto b:tapes){
            auto t=static_cast<batch::Tape*>(b.contents);
            check(t->count==count,"dual count");
            if(!scores)for(unsigned i=0;i<count;i++)printf(" %u",t->output[i]);
        }
        if(!scores)puts("");
        fflush(stdout);
    }
};
int main(int argc,char** argv){
    @autoreleasepool{try{
        check(argc==2 && (string(argv[1])=="scores" || string(argv[1])=="generate"),"mode");
        unique_ptr<Dual> worker;
        unsigned h[4],jobs=0;
        while(true) @autoreleasepool{
            size_t n=fread(h,1,sizeof h,stdin);
            if(!n && feof(stdin))break;
            check(n==sizeof h && jobs++<32 && h[2] && h[2]<=64,"pair header");
#ifdef AIOS_AHEAD
            check(getenv("WITH_ANE") && string(getenv("WITH_ANE"))=="1" && (h[3]==0 || h[3]==15),"opt in");
#elif defined(AIOS_TAIL_TEST)
            check(h[0]<32 && h[1]<32 && h[3]<=2,"short pair only");
#else
            check(h[3]==0,"GPU only");
#endif
            vector<unsigned> ids[2];
            for(unsigned i=0;i<2;i++){
                check(h[i] && h[i]<=4096,"prompt bounds");
                ids[i].resize(h[i]);
                check(fread(ids[i].data(),4,h[i],stdin)==h[i],"prompt");
                for(auto x:ids[i])check(x<batch::vocab,"token range");
            }
            if(!worker)worker=make_unique<Dual>(filesystem::canonical(argv[0]).parent_path());
            worker->generate(ids,h[2],string(argv[1])=="scores",h[3]);
        }
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
}
