// Diagnostic binary only. Capture the two operands and result identity of
// every decoder projection without changing the production command stream.
#include "bound.mm"
#include "measure.inc"

constexpr unsigned steps=16;
struct ProjectionRecord {
    unsigned kernel,group,threads,k,m;
    size_t weight,x,y;
};
struct Meter : Bound {
    vector<ProjectionRecord> records;
    Buffer activations,expected,actual,scanOut;
    size_t usedX=0,usedY=0;
    bool capture=true;
    Pipe readOnly;
    unsigned cursor=0,layer=0,mask=0;
    Buffer attention;
    void copy(Encoder e,Buffer src,size_t x,Buffer dst,size_t y,unsigned count){
        [e setComputePipelineState:copyRow];
        [e setBuffer:src offset:x atIndex:0];
        [e setBuffer:dst offset:y atIndex:4];
        [e dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    bool replaceProjection(Encoder e,Instruction a) override {
        if(capture)return false;
        auto r=records.at(cursor++);
        auto& op=calls[a.at];
        check(op.kernel==r.kernel && op.off[1]==r.weight && op.n==r.m,"replay order");
        if(!(mask&(r.m==batch::vocab?2:1)))return false;
        copy(e,expected,r.y,data,op.off[4],r.m);
        return true;
    }
    bool attentionProbe(Encoder e,size_t dst,bool before) override {
        if(before==capture)return false;
        constexpr unsigned width=heads*dim;
        size_t offset=size_t(layer++)*width*4;
        check(offset+width*4<=attention.length,"attention range");
        if(capture)copy(e,data,dst,attention,offset,width);
        else if(mask&4){
            copy(e,attention,offset,data,dst,width);
            return true;
        }
        return false;
    }
    Meter(const filesystem::path& root,unsigned n):Bound(root,max(paddedEnd(n),n+steps)){
        attention=alloc(steps*28*heads*dim*4);
        activations=alloc(steps*2u*1024*1024);
        expected=alloc(steps*3u*1024*1024);
        actual=alloc(expected.length);
        scanOut=alloc(12*1024*1024);
        readOnly=strictPipe(device,root,"scan",128);
    }
    void observe(Encoder e,Instruction a,unsigned work) override {
        if(!capture)return;
        const auto& op=calls[a.at];
        unsigned k=depths[a.at],m=op.n;
        check(k && op.count==2 && op.off[1]+size_t(m)*k*2<=weights,"capture shape");
        check(op.off[0]+k*4<=op.off[4] || op.off[4]+m*4<=op.off[0],"aliased input");
        check(usedX+k*4<=activations.length && usedY+m*4<=actual.length,"capture limit");
        records.push_back({op.kernel,a.group,work,k,m,op.off[1],usedX,usedY});
        [e setComputePipelineState:copyRow];
        auto save=[&](unsigned i,Buffer target,size_t offset,unsigned n){
            [e setBuffer:data offset:op.off[i] atIndex:0];
            [e setBuffer:target offset:offset atIndex:4];
            [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        };
        save(0,activations,usedX,k);
        save(4,expected,usedY,m);
        usedX+=k*4;
        usedY+=m*4;
    }

    void feedback(Encoder e,unsigned n){
        for(unsigned j=0;j<steps;j++){
            unsigned pos=n+j;
            [e setComputePipelineState:feed];
            [e setBuffer:tape offset:0 atIndex:0];
            [e setBuffer:data offset:inputs[0].off atIndex:1];
            [e setBuffer:data offset:inputs[1].off atIndex:2];
            [e setBytes:&pos length:4 atIndex:3];
            [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            encode(e,pos,1,1,true);
        }
    }

    void testPick(){
        auto t=static_cast<batch::Tape*>(tape.contents);
        auto err=static_cast<unsigned*>(error.contents);
        auto x=static_cast<float*>(scanOut.contents);
        for(bool fast:{false,true})for(unsigned test=0;test<11;test++) @autoreleasepool {
            parallelPick=fast;
            *err=0; *t={}; t->vocabSize=batch::vocab; t->limit=2; t->eos=41;
            fill_n(x,batch::vocab,-9.f);
            unsigned want=0;
            switch(test){
                case 1: x[batch::vocab-1]=1; want=batch::vocab-1; break;
                case 2: x[8192]=x[777]=x[8969]=1; want=777; break;
                case 3: x[8193]=-0.f; x[61]=0.f; want=61; break;
                case 4: t->count=1; t->output[0]=want=41; break;
                case 5: t->count=t->limit=1; t->output[0]=want=73; break;
                case 6: x[8191]=NAN; break;
                case 7: x[8192]=INFINITY; break;
                case 8: x[batch::vocab-1]=-INFINITY; break;
                case 9: fill_n(x,batch::vocab,-INFINITY); break;
                case 10: fill_n(x,batch::vocab,NAN); break;
            }
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            [e setBuffer:scanOut offset:0 atIndex:0];
            [e setBuffer:tape offset:0 atIndex:1];
            [e setBuffer:error offset:0 atIndex:2];
            selectToken(e);
            [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted,"selector command");
            check(*err==unsigned(test>=6),"nonfinite score guard");
            check(t->count==1 && t->output[0]<batch::vocab,"safe feedback ID");
            if(test<6)check(t->count==1 && t->output[0]==want,"selector result");
        }
        fprintf(stderr,"PASS both selectors, ties, final ID, EOS, limit, NaN, infinities and all-invalid rows\n");
    }

    void measure(const vector<unsigned>& ids,string experiment){
        bool balance=experiment=="balance";
        if(balance)testPick();
        parallelPick=false;
        run(ids,steps+1,UINT32_MAX,"generate");
        capture=false;
        check(records.size()==197*steps,"projection count");
        size_t inner=0,head=0;
        for(auto a:records)
            (a.m==batch::vocab?head:inner)+=size_t(a.k)*a.m*2;
        check(inner==880803840ull*steps && head==311164928ull*steps,"weight coverage");
        auto t=static_cast<batch::Tape*>(tape.contents);
        auto golden=*t;
        auto err=static_cast<unsigned*>(error.contents);
        vector<string> modes={"full","inner","head","scan_inner","scan_head"};
        check(layer==28*steps,"attention count");
        bool ablate=experiment=="ablate";
        bool tune=experiment=="tune";
        if(tune)modes={"full","g32","g64","fast","fast32","fast64","pick","pick_fast"};
        if(ablate)modes={"full","skip_inner","skip_head","skip_matrices","skip_attention","skip_all","pick"};
        if(balance)modes={"full","g32","fast","fast32"};
        for(int rep=-1;rep<(balance?16:8);rep++){
            for(unsigned j=0;j<modes.size();j++) @autoreleasepool {
                auto mode=modes[(unsigned(max(rep,0))/2+(rep%2?modes.size()-1-j:j))%modes.size()];
                parallelPick=mode.find("fast")!=string::npos;
                vectorGroup=mode.ends_with("32")?32:mode.ends_with("64")?64:0;
                bool full=mode=="full" || ablate || tune || balance, scan=mode.starts_with("scan"), vocab=mode.ends_with("head");
                auto cmd=[queue commandBuffer];
                auto e=[cmd computeCommandEncoder];
                check(e,"meter encoder");
                *err=0;
                if(full){
                    *t=golden;
                    t->count=1;
                    fill(t->output+1,t->output+steps+1,UINT32_MAX);
                    cursor=layer=0;
                    mask=mode=="skip_inner"?1:mode=="skip_head"?2:mode=="skip_matrices"?3:
                         mode=="skip_attention"?4:mode=="skip_all"?7:0;
                    if(mode.starts_with("pick")){
                        [e setComputePipelineState:pick];
                        [e setBuffer:tape offset:0 atIndex:1];
                        [e setBuffer:error offset:0 atIndex:2];
                        for(auto r:records)if(r.m==batch::vocab){
                            [e setBuffer:expected offset:r.y atIndex:0];
                            selectToken(e);
                        }
                    }else{
                        feedback(e,ids.size());
                        check(cursor==records.size() && layer==28*steps,"incomplete replay");
                    }
                }else{
                    size_t offset=0;
                    for(auto a:records){
                        if((a.m==batch::vocab)!=vocab)continue;
                        [e setComputePipelineState:scan?readOnly:step[a.kernel]];
                        [e setBuffer:activations offset:a.x atIndex:0];
                        [e setBuffer:data offset:a.weight atIndex:1];
                        if(scan){
                            if(offset>=(vocab?head:inner)/steps/128)offset=0;
                            check(offset+a.m*a.k/64<=scanOut.length,"scan range");
                            [e setBuffer:scanOut offset:offset atIndex:4];
                            offset+=a.m*a.k/64;
                        }else [e setBuffer:actual offset:a.y atIndex:4];
                        unsigned work=scan?a.m*a.k/8:a.threads;
                        [e dispatchThreads:MTLSizeMake(work,1,1)
                             threadsPerThreadgroup:MTLSizeMake(scan?128:a.group,1,1)];
                    }
                }
                [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
                check(cmd.status==MTLCommandBufferStatusCompleted && !*err,"execution");
                double ms=(cmd.GPUEndTime-cmd.GPUStartTime)*1000/steps;
                check(ms>0,"GPU timestamp");
                if(full){
                    check(t->count==steps+1 && !memcmp(t->output,golden.output,(steps+1)*4),"feedback drift");
                    if(!mode.starts_with("pick"))check(!memcmp(static_cast<char*>(data.contents)+outputs[0].off,
                                  static_cast<char*>(expected.contents)+records.back().y,
                                  batch::vocab*4),"last score drift");
                }else if(!scan){
                    for(auto a:records)if((a.m==batch::vocab)==vocab)
                        check(!memcmp(static_cast<char*>(actual.contents)+a.y,
                                     static_cast<char*>(expected.contents)+a.y,a.m*4),"projection drift");
                }
                printf("meter %zu %d %s %.7f\n",ids.size(),rep,mode.c_str(),ms);
            }
        }
    }
};

int main(int argc,char** argv){
    @autoreleasepool {try{
        unsigned n;
        check(argc==2 && fread(&n,4,1,stdin)==1 && (n==128 || n==4096),"probe length");
        vector<unsigned> ids(n);
        check(fread(ids.data(),4,n,stdin)==n && *max_element(ids.begin(),ids.end())<batch::vocab,"ids");
        Meter m(filesystem::canonical(argv[0]).parent_path(),n);
        if(string(argv[1])=="guard")m.testPick();
        else m.measure(ids,argv[1]);
        return 0;
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
}
