// Offline prefix writer and a separate, diagnostic-only final-query intervention.
#define main WindowMain
#include "../graph/window.mm"
#undef main

int main(int argc,char** argv){
    try{@autoreleasepool{
        check(argc==3,"archive and mode");
        if(string(argv[2])=="whole"){
            Worker w(64,filesystem::path(argv[1])/"data.bin",true);
            check(!w.tailMode && w.interval==1,"legacy rows required");
            unsigned jobs=0;
            for(;;)@autoreleasepool{
                unsigned h[2];
                size_t got=fread(h,1,8,stdin);
                if(!got && feof(stdin))break;
                check(got==8 && ++jobs<=64 && h[0] && h[0]<32 && h[1]<=28,"header");
                vector<unsigned> ids(h[0]);
                check(fread(ids.data(),4,h[0],stdin)==h[0],"prompt");
                for(unsigned id:ids)check(id<batch::vocab,"token");
                w.testWindow=1; w.testDepth=h[1];
                w.run(ids,8,true,true);
            }
            check(jobs && !ferror(stdin) && !fflush(stdout),"wire");
            return 0;
        }
        bool bake=string(argv[2])=="bake";
        check(bake || string(argv[2])=="probe","mode");
        unsigned n=bake?768:257;
        Worker w(n,filesystem::path(argv[1])/"data.bin",true);
        unsigned jobs=0;
        vector<unsigned> ids(n);
        for(;;)@autoreleasepool{
            unsigned window,depth;
            size_t got=fread(&window,1,4,stdin);
            if(!got && feof(stdin))break;
            check(got==4 && ++jobs<=64 && window<=n && fread(&depth,4,1,stdin)==1 &&
                  depth && depth<=28 && fread(ids.data(),4,n,stdin)==n,"input");
            for(unsigned id:ids)check(id<batch::vocab,"token");
            check(!bake || (!window && jobs==1),"bake extent");
            w.testWindow=window; w.testDepth=depth;
            // run emits the full next-token scores first.
            w.run(ids,1,true,true);
            for(auto b:w.cache)for(unsigned h=0;h<kv;h++){
                auto data=static_cast<float*>(b.contents)+(size_t(h)*n+(bake?0:n-1))*dim;
                size_t count=(bake?n:1)*dim;
                check(fwrite(data,4,count,stdout)==count,"state");
            }
        }
        check(jobs && !ferror(stdin) && !fflush(stdout),"wire");
    }}catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}
}
