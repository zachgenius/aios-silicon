// Compare nested prefixes of one actual draft. No selection or commit in timed checks.
#define Q4_WINDOWS
#define Q4_CURVE
#include "target.mm"
#include <random>

static void measure(Model& m,const IDs& prompt,unsigned rounds) {
    need(!prompt.empty() && prompt.size()+8<=C && rounds>=1 && rounds<=8,"bounds");
    m.reset();
    int anchor=greedy(m.eval(prompt));
    auto begin=Clock::now();
    IDs input=m.df->predict(m,anchor,7);
    double draft=ms(begin,Clock::now());
    need(input.size()==7,"draft size");
    input.insert(input.begin(),anchor);
    vector<float> ref;
    unsigned keep=0;
    for(unsigned i=0;i<8;i++){
        auto out=m.eval({input[i]});
        ref.insert(ref.end(),out,out+V);
        int next=greedy(out);
        if(i==keep && i<7 && next==input[i+1])keep++;
    }
    cout<<"draft7_ms "<<draft<<" matching_prefix "<<keep<<" input";
    for(int x:input)cout<<" "<<x;
    cout<<endl;
    m.reset();
    need(greedy(m.eval(prompt))==anchor,"prefix reset");
    auto start=m.pos,prev=m.prev,older=m.older;
    vector<unsigned> routes;
    m.trial=true;
    auto run=[&](unsigned n,unsigned mode,int round) {
        m.pos=start;m.prev=prev;m.older=older;
        m.variant=mode;
        IDs prefix(input.begin(),input.begin()+n);
        auto t=Clock::now();
        auto out=m.eval(prefix,true);
        double wall=ms(t,Clock::now());
        need(!memcmp(out,ref.data(),size_t(n)*V*sizeof(float)),"logits vs serial");
        auto r=reinterpret_cast<unsigned*>(m.routes.ptr());
        if(routes.empty()){
            need(n==8,"initial coverage");
            routes.assign(r,r+40*64);
        }
        for(unsigned l=0;l<40;l++)
            need(!memcmp(routes.data()+l*64,r+l*64,n*8*sizeof(unsigned)),"expert routes");
        if(round>=0)cout<<"sample "<<round<<" "<<n<<" "<<mode<<" "<<wall<<" "<<m.gpuMs<<"\n";
    };
    run(8,63,-1);
    vector<pair<unsigned,unsigned>> order;
    for(unsigned n=1;n<=8;n++){
        order.emplace_back(n,63);
        if(n>4)order.emplace_back(n,127);
    }
    mt19937 rng(225);
    for(auto [n,v]:order)run(n,v,-1);
    for(unsigned round=0;round<rounds;round++){
        if(round%2==0)shuffle(order.begin(),order.end(),rng);
        else reverse(order.begin(),order.end());
        for(auto [n,v]:order)run(n,v,round);
        cout.flush();
    }
    m.trial=false;m.variant=63;
    cout<<"done"<<endl;
}
int main(int argc,char** argv){
    try{
        need(argc==2,"target");
        Mapping file(argv[1]);
        @autoreleasepool{
            Model m(file);
            m.routes=m.alloc(40*64);m.partners=m.alloc(40*64);
            string line;
            unsigned jobs=0;
            while(getline(cin,line)) @autoreleasepool{
                istringstream in(line);
                unsigned rounds;
                need(++jobs<=8 && bool(in>>rounds),"request");
                IDs ids;
                int x;
                while(in>>x){need(x>=0 && x<V && ids.size()<C-8,"id or length");ids.push_back(x);}
                need(in.eof(),"parse");
                measure(m,ids,rounds);
            }
        }
    }catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
