// E236. Isolate compiled operations with populated caches. No decoding
// throughput is inferred from these synthetic repeated commands.
#define main WindowMain
#include "../graph/window.mm"
#undef main
#include <random>
struct Cost : Worker {
    using Worker::Worker;
    static constexpr size_t in=weights,out=in+tileRows*3072*4;
    static_assert(out+tileRows*3072*4<=batch::base);
    double measure(unsigned n,unsigned mode,int iterations){
        auto cmd=[queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        unsigned rows=mode==3 || mode==4?tileRows:1;
        Direct d{*this,e,{heads,kv,dim,span,n-rows,rows,n,0,0,0},rows};
        d.bind(5,error);
        for(int r=0;r<iterations;r++){
            unsigned hits=0;
            for(unsigned j=0;j<size(tileOps);j++){
                auto a=tileOps[j];
                if(mode==4 && a.op==5){
                    check(a.x<=3072 && a.y<=3072,"projection bounds");
                    switch(projectionLayout[j]){
                    case 0:d.product<0>(a.x,a.y,in,offsets[j],out);break;
                    case 1:d.product<1>(a.x,a.y,in,offsets[j],out);break;
                    case 2:d.product<2>(a.x,a.y,in,offsets[j],out);break;
                    default:check(false,"layout");
                    }
                    hits++;
                }else if(mode!=4 && a.op==2){
                    unsigned k=a.x,v=tileOps[j+2].x;
                    if(mode==1){k=0;v=1;}
                    auto scale=pp::calls[j+1].off[1];
                    if(mode==2){
                        d.z.parts=(n+width-1)/width;
                        d.z.m=width;
                        d.params();d.bind(0,partial);d.bind(4,data,out);
                        d.dispatch(reduceSingle,heads*32*32);
                    }else if(mode==3)d.attend<true>(in,k,v,scale,out);
                    else d.attend<false>(in,k,v,scale,out);
                    hits++;
                }
            }
            check(hits==(mode==4?196:28),"coverage");
        }
        [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted,"GPU");
        auto x=reinterpret_cast<float*>(static_cast<unsigned char*>(data.contents)+out);
        for(unsigned i=0;i<(mode==4?1024:heads*dim)*rows;i++)check(isfinite(x[i]),"non-finite");
        double t=1000*(cmd.GPUEndTime-cmd.GPUStartTime)/iterations;
        check(t>0,"timer");
        return t;
    }
    // All paths use the exact same caches and arena. Only the chosen pipeline changes.
    void sweep(const vector<unsigned>& ids,const filesystem::path& root,int argc,char** argv){
        run(ids,1,false,true);
        unsigned n=ids.size();
        auto dataStart=static_cast<unsigned char*>(data.contents);
        auto x=reinterpret_cast<float*>(dataStart+in);
        mt19937 gen(237);
        for(unsigned i=0;i<tileRows*3072;i++)x[i]=(int(gen()%1024)-512)/1024.f;
        for(unsigned mode:{0u,3u}){
            string prefix=mode?"tile_":"row_";
            vector<Pipe> paths{mode?online:single};
            vector<string> names{"reference"};
            for(int j=2;j<argc;j++)if(string(argv[j]).starts_with(prefix)){
                paths.push_back(strictPipe(device,root,argv[j],mode?32:128));
                names.push_back(argv[j]);
            }
            if(paths.size()==1)continue;
            size_t bytes=heads*dim*(mode?tileRows:1)*4;
            vector<unsigned char> gold(bytes);
            vector<unsigned> order;
            for(unsigned j=0;j<paths.size();j++){
                if(mode){online=paths[j];queryThreads=names[j].starts_with("tile_g")?stoul(names[j].substr(6)):32;
                    check(online.maxTotalThreadsPerThreadgroup>=queryThreads,"group");
                    queryRows=names[j].starts_with("tile_pair")?16:8;}else single=paths[j];
                measure(n,mode,1);
                if(!j)memcpy(gold.data(),dataStart+out,bytes);
                bool exact=!memcmp(gold.data(),dataStart+out,bytes);
                printf("probe %u %u %s exact=%u\n",n,mode,names[j].c_str(),unsigned(exact));
                if(exact)order.push_back(j);
            }
            for(unsigned t=0;t<8;t++){
                if(t%2==0)shuffle(order.begin(),order.end(),gen);
                else reverse(order.begin(),order.end());
                for(unsigned j:order) @autoreleasepool{
                    if(mode){online=paths[j];queryThreads=names[j].starts_with("tile_g")?stoul(names[j].substr(6)):32;
                    check(online.maxTotalThreadsPerThreadgroup>=queryThreads,"group");
                    queryRows=names[j].starts_with("tile_pair")?16:8;}else single=paths[j];
                    auto ms=measure(n,mode,mode?1:6);
                    check(!memcmp(gold.data(),dataStart+out,bytes),"unstable result");
                    printf("sweep %u %u %u %s %.6f\n",n,mode,t,names[j].c_str(),ms);
                }
            }
            if(mode){online=paths[0];queryRows=8;queryThreads=32;}else single=paths[0];
        }
    }
    void tune(const vector<unsigned>& ids){
        run(ids,1,false,true);
        auto m=static_cast<unsigned char*>(data.contents);
        auto x=reinterpret_cast<float*>(m+in);
        mt19937 gen(239);
        for(unsigned i=0;i<tileRows*3072;i++)x[i]=(int(gen()%1024)-512)/1024.f;
        unsigned n=ids.size();
        for(unsigned mode:{0u,3u,4u}){
            if(mode==4 && n!=4096)continue;
            auto& threads=mode==0?rowThreads:mode==3?queryThreads:productThreads;
            unsigned old=threads;
            auto maxThreads=mode==0?single.maxTotalThreadsPerThreadgroup:
                            mode==3?online.maxTotalThreadsPerThreadgroup:
                            min(planned[0].maxTotalThreadsPerThreadgroup,planned[1].maxTotalThreadsPerThreadgroup);
            vector<unsigned> order;
            size_t bytes=(mode==4?1024:heads*dim)*(mode?tileRows:1)*4;
            measure(n,mode,1);
            vector<unsigned char> gold(m+out,m+out+bytes);
            printf("limit %u %u %u %lu\n",n,mode,old,(unsigned long)maxThreads);
            for(unsigned g:{32u,64u,128u,256u,512u,1024u})if(g<=maxThreads)order.push_back(g);
            for(int t=-1;t<8;t++){
                if(t>=0 && !(t%2))shuffle(order.begin(),order.end(),gen);
                if(t>=0 && t%2)reverse(order.begin(),order.end());
                for(auto g:order) @autoreleasepool{
                    threads=g;
                    double dt=measure(n,mode,mode?1:6);
                    check(!memcmp(gold.data(),m+out,bytes),"dispatch difference");
                    printf("tune %u %u %d %u %.6f\n",n,mode,t,g,dt);
                }
            }
            threads=old;
        }
    }
    void profile(const vector<unsigned>& ids){
        run(ids,1,false,true);
        unsigned n=ids.size();
        auto x=reinterpret_cast<float*>(static_cast<unsigned char*>(data.contents)+in);
        mt19937 gen(236);
        for(unsigned i=0;i<tileRows*3072;i++)x[i]=(int(gen()%1024)-512)/1024.f;
        vector<unsigned> order={0,1,2,3,4};
        for(int t=-1;t<6;t++){
            if(t>=0 && !(t%2))shuffle(order.begin(),order.end(),gen);
            if(t>=0 && t%2)reverse(order.begin(),order.end());
            for(auto m:order) @autoreleasepool{
                if(m==2)measure(n,0,1); // leave a valid decode partial before isolated merge
                auto ms=measure(n,m,m==2?32:m<3?6:1);
                printf("cost %u %d %u %.6f\n",n,t,m,ms);
                fflush(stdout);
            }
        }
    }
};
int main(int argc,char** argv){
    try{@autoreleasepool{
        check(argc>=2 && argc<=10,"image");
        Cost w(4096,filesystem::path(argv[1])/"data.bin",true);
        for(unsigned n:{512u,4096u}){
            vector<unsigned> ids(n);
            check(fread(ids.data(),4,n,stdin)==n,"input");
            for(auto v:ids)check(v<batch::vocab,"token");
            if(argc==2)w.profile(ids);else if(string(argv[2])=="tune")w.tune(ids);else w.sweep(ids,argv[1],argc,argv);
        }
    }}catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}
}
