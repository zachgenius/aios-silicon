// E320. Feed the same first selection to each resident E256 feedback path.
// Only the three cost controls receive future tokens as proposals.
#define AIOS_VERIFY_LIBRARY
#include "speculate.mm"

int main(int argc,char** argv){
    try{@autoreleasepool{
        check(argc==3,"archive and mode");
        bool scores=string(argv[2])=="scores";
        check(scores || string(argv[2])=="time","mode");
        unsigned dims[2];
        check(fread(dims,4,2,stdin)==2,"header");
        auto [n,k]=dims;
        check((n==256 || n==4096) && (k==32 || k==64) && n+k-1<=capacity,"fixture");
        vector<unsigned> input(n+1),gold(k-1);
        for(auto seq:{&input,&gold}){
            check(fread(seq->data(),4,seq->size(),stdin)==seq->size(),"short sequence");
            for(auto v:*seq)check(v<batch::vocab,"token");
        }
        check(fgetc(stdin)==EOF,"trailing input");
        Verify w(n+k-1,filesystem::path(argv[1])/"data.bin",true);
        w.prime(vector<unsigned>(input.begin(),input.end()-1));
        const string initial=scores?w.ancestor():"";
        vector<unsigned> order={0,4,8,12,14,18};
        mt19937 rng(320);
        for(int r=scores?0:-1;r<(scores?1:4);r++){
            if(!scores && r>=0){
                if(r%2)reverse(order.begin(),order.end());
                else shuffle(order.begin(),order.end(),rng);
            }
            for(unsigned mode:order)@autoreleasepool{
                if(!scores)[NSThread sleepForTimeInterval:.08];
                auto seq=mode?w.candidate(input,mode%10,r,scores,k-1,mode>10?&gold:nullptr):
                              w.expand({input.back()},k-1,0,r,scores);
                check(seq==gold,"native trajectory drift");
                if(scores){
                    check(w.ancestor()==initial,"modified prefix");
                    w.prefix=w.span;
                    auto hash=w.ancestor();
                    w.prefix=n;
                    fprintf(stderr,"state %u ",mode);
                    for(unsigned char c:hash)fprintf(stderr,"%02x",c);
                    fputc('\n',stderr);
                }
            }
        }
        w.memory();
    }}catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
