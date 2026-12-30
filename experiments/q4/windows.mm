// Standalone verifier. Only the provisional suffix is recomputed.
// The live recurrent state and confirmed K/V prefix are read-only here.
#define Q4_WINDOWS
#include "target.mm"

static void report(Model& m,unsigned n) {
    auto id=reinterpret_cast<const unsigned*>(m.routes.ptr());
    auto peer=reinterpret_cast<const unsigned*>(m.partners.ptr());
    for(unsigned layer=0;layer<40;++layer,id+=64,peer+=64) {
        unsigned hist[9]={},hits[256]={},pairs=0;
        for(unsigned i=0;i<n*8;++i) {
            need(id[i]<256,"expert range");
            for(unsigned j=i/8*8;j<i;++j) need(id[j]!=id[i],"duplicate within row");
            ++hits[id[i]];
            unsigned j=peer[i];
            need(j<n*8 && peer[j]==i && id[j]==id[i],"invalid pair");
            pairs+=j>i;
        }
        unsigned expect=0;
        for(auto h:hits) { ++hist[h]; expect+=h/2; }
        need(expect==pairs,"nonmaximal pairing");
        unsigned type=tensors.at("blk."+to_string(layer)+".ffn_gate_exps.weight").kind;
        cout<<"hist "<<n<<" "<<layer<<" "<<type;
        for(int k=1;k<=8;++k) cout<<" "<<hist[k];
        cout<<"\n";
    }
}

int main(int argc,char** argv) {
    try {
        need(argc==2,"windows GGUF");
        Mapping file(argv[1]);
        @autoreleasepool {
            Model m(file);
            m.routes=m.alloc(40*64); m.partners=m.alloc(40*64);
            string line;
            while(getline(cin,line)) @autoreleasepool {
                istringstream in(line);
                unsigned width,rounds;
                string variants;
                need(bool(in>>width>>rounds>>variants) && width>=2 && width<=8 && rounds<=16,"case");
                IDs prompt;
                int token;
                while(in>>token) { need(token>=0 && token<V,"prompt ID");prompt.push_back(token); }
                need(!prompt.empty() && prompt.size()+width<=C,"prompt bounds");
                m.reset();
                int anchor=greedy(m.eval(prompt));
                IDs input=m.df->predict(m,anchor,width-1);
                input.insert(input.begin(),anchor);
                cout<<"input";
                for(int x:input) cout<<" "<<x;
                cout<<"\n";
                auto start=m.pos,prev=m.prev,older=m.older;
                vector<float> ref;
                vector<unsigned> routed;
                m.trial=true;
                auto run=[&](unsigned variant,int round) {
                    m.pos=start; m.prev=prev; m.older=older;
                    m.variant=variant;
                    auto t=Clock::now();
                    auto p=m.eval(input,true);
                    double elapsed=ms(t,Clock::now());
                    auto r=reinterpret_cast<unsigned*>(m.routes.ptr());
                    if(ref.empty()) {
                        ref.assign(p,p+width*V);
                        routed.assign(r,r+40*64);
                        for(unsigned j=0;j<width;++j) greedy(p+V*j);
                    } else {
                        need(!memcmp(ref.data(),p,ref.size()*4),"verification scores changed");
                        for(unsigned j=0;j<40;++j)
                            need(!memcmp(routed.data()+64*j,r+64*j,width*8*4),"routing changed");
                    }
                    if(round>=0) cout<<"trial "<<round<<" "<<variant<<" "<<elapsed<<" "<<m.gpuMs<<"\n";
                };
                run(0,-1);
                run(1,-1);
                report(m,width);
                vector<unsigned> modes;
                istringstream parts(variants);
                string field;
                while(getline(parts,field,',')) {
                    unsigned v=stoul(field);
                    modes.push_back(v);
                    run(v,-1);
                }
                need(!modes.empty(),"modes");
                for(unsigned i=0;i<rounds;++i) {
                    for(auto v:modes) run(v,int(i));
                    rotate(modes.begin(),modes.begin()+1,modes.end());
                }
                m.trial=false;
                cout<<"done "<<width<<endl;
            }
        }
        return 0;
    } catch(const exception& e) { cerr<<e.what()<<"\n"; return 1; }
}
