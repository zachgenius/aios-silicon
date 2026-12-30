#define main originalMain
#include "../graph/window.mm"
#undef main
int main(int argc,char** argv){
    @autoreleasepool{try{
        check(argc==1,"arguments");
        auto root=filesystem::canonical(argv[0]).parent_path();
        auto init=CACurrentMediaTime();
#ifdef AIOS_POLICY
        Worker w(4160,root/"data.bin",true);
        auto artifacts=root;
        root/="side";
#else
        Worker w(128,root/"data.bin",true);
#endif
        auto net=make_unique<Companion>(w.device,root);
        companion=net.get();
        fprintf(stderr,"setup_ms %.6f\n",1000*(CACurrentMediaTime()-init));
        unsigned route;
        while(fread(&route,4,1,stdin)) @autoreleasepool{
            auto& s=*companion;
#ifdef AIOS_POLICY
            unsigned header[2];
            check((route==0 || route==2 || route==6) && s.ticket<64,"schedule route");
            check(fread(header,4,2,stdin)==2 && header[0] && header[0]<=4096 &&
                  header[1]>=2 && header[1]<=64,"paired bounds");
            s.route=route==6?Draft::sideRoute:route;
            s.ticket++;
            vector<unsigned> ids(header[0]);
            check(fread(ids.data(),4,ids.size(),stdin)==ids.size(),"prompt");
            for(auto v:ids)check(v<batch::vocab,"token");
            w.draft.setup(artifacts,route);
            w.run(ids,header[1],false,true);
#else
            check(route<3 && s.ticket<64,"route or job count");
            s.route=route;
            s.ticket++;
            vector<unsigned> ids(8);
            check(fread(ids.data(),4,8,stdin)==8,"prompt");
            for(auto v:ids)check(v<batch::vocab,"token");
            w.run(ids,9,false,true);
#endif
            check(s.ticket==s.completed && !s.armed,"stale response");
            Rankings result;
            unsigned shift=s.ticket%2;
            for(unsigned j=0;j<128;j++){
                auto src=s.net.y.data()+j*64,dst=result.data()+j*64;
                memcpy(dst+shift,src,(64-shift)*2);
                if(shift)memcpy(dst,src+63,2);
            }
            check(fwrite(result.data(),sizeof result,1,stdout)==1,"write");
            fflush(stdout);
        }
        check(companion->ticket && feof(stdin),"empty input");
        companion=nullptr;
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
}
