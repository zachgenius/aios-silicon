// E258-262. Only this diagnostic can override the KV capacity per layer.
#define AIOS_LAYER_CACHE
#define AIOS_BRANCH_LIBRARY
static unsigned retained[28];
static bool packedHistory=false;
static constexpr unsigned ancestorRows=4096,spare=64;
#include "branch.mm"

struct Sketch:Branches {
    using Branches::Branches;
    void writeState(const filesystem::path& path){
        ofstream f(path,ios::binary);
        for(auto b:cache)for(unsigned h=0;h<kv;h++)
            f.write(static_cast<const char*>(b.contents)+size_t(h)*span*dim*4,ancestorRows*dim*4);
        f.close();check(bool(f),"snapshot output");
    }
    void restore(const filesystem::path& path){
        auto start=batch::Clock::now();
        ifstream f(path,ios::binary);
        size_t payload=0;
        for(unsigned j=0;j<states;j++){
            unsigned n=retained[j/2];
            check(cache[j].length==size_t(n+spare)*kv*dim*4,"cache layout");
            for(unsigned h=0;h<kv;h++){
                auto d=static_cast<char*>(cache[j].contents)+size_t(h)*(n+spare)*dim*4;
                check(bool(f.read(d,n*dim*4)),"snapshot length");
                payload+=n*dim*4;
            }
        }
        check(f.peek()==EOF && !f.bad(),"snapshot bytes");
        prefix=ancestorRows;
        fprintf(stderr,"restore %zu ms %.5f\n",payload,batch::ms(start,batch::Clock::now()));
    }
    void compare(const filesystem::path& root,const vector<unsigned>& seed){
        // Allocate all three formats once. These allocations are timing controls.
        // Single-format memory is measured by separate processes.
        constexpr unsigned lengths[]={4096,2048,1152};
        Pipe paths[3]={single,nil,nil};
        Buffer banks[3][states];
        for(unsigned i=0;i<3;i++){
            fill_n(retained,28,lengths[i]);
            if(i)paths[i]=strictPipe(device,root,"prefix"+to_string(lengths[i]),128);
            for(unsigned j=0;j<states;j++){
                if(i)cache[j]=allocate(size_t(lengths[i]+spare)*kv*dim*4);
                banks[i][j]=cache[j];
            }
            restore(root/("state"+to_string(lengths[i])));
        }
        vector<unsigned> order={0,1,2},gold;
        mt19937 rng(266);
        for(int r=-1;r<10;r++){
            if(r>=0 && r%2==0)shuffle(order.begin(),order.end(),rng);
            else if(r>=0)reverse(order.begin(),order.end());
            for(unsigned i:order)@autoreleasepool{
                packedHistory=i!=0;
                fill_n(retained,28,lengths[i]);
                for(unsigned j=0;j<states;j++)cache[j]=banks[i][j];
                single=paths[i];
                [NSThread sleepForTimeInterval:.15];
                printf("format %u ",i);
                auto result=expand(seed,32,0,r,false);
                if(gold.empty())gold=result;
                check(result==gold,"paired history");
            }
        }
    }
    void question(const vector<unsigned>& ids){
        // Measure scores on a common history and compare free-running continuations separately.
        check(!ids.empty() && ids.size()+3<=spare,"question extent");
        auto t=static_cast<batch::Tape*>(tape.contents);
        *t={};t->limit=4;t->vocabSize=batch::vocab;
        copy(ids.begin(),ids.end(),t->prompt);
        if(!audit)audit=allocate(outputs[0].n);
        auto cmd=[queue commandBuffer];auto e=[cmd computeCommandEncoder];
        for(unsigned j=0;j<ids.size()+3;j++){
            bool gen=j>=ids.size();
            unsigned next[]={gen?j-unsigned(ids.size()):j,prefix+j};
            [e setComputePipelineState:feed];
            [e setBuffer:tape offset:gen?offsetof(batch::Tape,output):offsetof(batch::Tape,prompt) atIndex:0];
            [e setBuffer:data offset:inputs[0].off atIndex:1];
            [e setBuffer:data offset:inputs[1].off atIndex:2];
            [e setBytes:next length:sizeof(next) atIndex:3];
            [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            encode(e,prefix+j,1,j+1>=ids.size(),true);
            if(j+1==ids.size()){
                [e endEncoding];
                auto blit=[cmd blitCommandEncoder];
                [blit copyFromBuffer:data sourceOffset:outputs[0].off toBuffer:audit
                     destinationOffset:0 size:outputs[0].n];
                [blit endEncoding];e=[cmd computeCommandEncoder];
            }
        }
        [e endEncoding];submit(cmd);
        check(t->count==4 && fwrite(audit.contents,1,outputs[0].n,stdout)==outputs[0].n &&
              fwrite(t->output,4,4,stdout)==4,"trajectory");
    }
};

int main(int argc,char** argv){
    try{@autoreleasepool{
        check(argc==4,"archive mode snapshot");
        string mode=argv[2];
        check(mode=="bake" || mode=="test" || mode=="time" || mode=="compare","operation");
        check(fread(retained,4,28,stdin)==28,"layer header");
        packedHistory=retained[0]==640 || retained[0]==1152 || retained[0]==2048;
        for(auto n:retained)check(packedHistory?(mode!="bake" && n==retained[0]):
                            (n==ancestorRows || (n==512 && mode!="bake")),"layer extent");
        Sketch w(ancestorRows+spare,filesystem::path(argv[1])/"data.bin",true);
        if(packedHistory){
            w.single=strictPipe(w.device,filesystem::path(argv[0]).parent_path(),
                                "prefix"+to_string(retained[0]),128);
        }
        *static_cast<unsigned*>(w.error.contents)=0;
        auto input=[](unsigned n){
            vector<unsigned> ids(n);
            check(fread(ids.data(),4,n,stdin)==n,"input");
            for(auto x:ids)check(x<batch::vocab,"token");
            return ids;
        };
        if(mode=="compare"){
            check(all_of(begin(retained),end(retained),[](unsigned n){return n==ancestorRows;}),"control");
            w.compare(argv[3],input(1));
        }else if(mode=="bake"){
            w.prime(input(ancestorRows));
            w.writeState(argv[3]);
        }else{
            w.restore(argv[3]);
            if(mode=="time"){
                auto seed=input(1);
                vector<unsigned> first;
                for(int j=-1;j<6;j++)@autoreleasepool{
                    auto hist=w.expand(seed,32,0,j,false);
                    if(first.empty())first=hist;
                    check(hist==first,"unstable history");
                }
            }else{
                unsigned count;
                check(fread(&count,4,1,stdin)==1 && count && count<=64,"request count");
                while(count--)@autoreleasepool{
                    unsigned n;
                    check(fread(&n,4,1,stdin)==1 && n && n<=spare-3,"suffix");
                    w.question(input(n));
                }
            }
        }
        check(fgetc(stdin)==EOF && !ferror(stdin),"trailing input");
        w.memory();
    }}catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
