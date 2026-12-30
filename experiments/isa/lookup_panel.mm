// E245. Hold the loaded tables, graph, cache capacity and queue fixed.
// Change which tables are actually bound between complete requests.
#define main WindowMain
#include "../graph/window.mm"
#undef main
#include <random>

int main(int argc,char** argv){
    try{@autoreleasepool{
        check(argc==2,"image");
        Worker w(4096+31,filesystem::path(argv[1])/"data.bin",true);
        auto all=w.lut;
        check(all.row && all.tile && all.rope,"resident tables");
        vector<unsigned> order={0,1,2,3,4};
        mt19937 rng(245);
        for(unsigned n:{256u}){
            vector<unsigned> ids(n);
            check(fread(ids.data(),4,n,stdin)==n,"input");
            for(auto id:ids)check(id<batch::vocab,"token");
            for(int r=-1;r<6;r++){
                if(r>=0 && r%2==0)shuffle(order.begin(),order.end(),rng);
                if(r>0 && r%2)reverse(order.begin(),order.end());
                for(unsigned mode:order)@autoreleasepool{
                    w.lut=all;
                    if(mode==0)w.lut.rope=nil;
                    if(mode!=2 && mode!=4)w.lut.row=nil;
                    if(mode!=3 && mode!=4)w.lut.tile=nil;
                    [NSThread sleepForTimeInterval:.35];
                    printf("sample %u %d %u ",n,r,mode);
                    w.run(ids,32,false,true);
                }
            }
        }
    }}catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}
}
