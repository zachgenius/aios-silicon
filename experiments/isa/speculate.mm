// E256. The prompt supplies guesses. Only the target can commit outputs.
#define AIOS_BRANCH_LIBRARY
#include "branch.mm"

struct Verify:Branches{
    using Branches::Branches;
    // Match the longest recent suffix of at least two IDs. Never read a future ID.
    static unsigned propose(const vector<unsigned>& history,unsigned width,unsigned* ids){
        unsigned n=unsigned(history.size());
        ids[0]=history.back();
        for(unsigned match=8;match>=2;match--){
            if(n<=match)continue;
            for(unsigned j=n-match;j>0;j--){
                unsigned p=j-1;
                if(!equal(history.end()-match,history.end(),history.begin()+p))continue;
                unsigned count=min(width-1,n-(p+match));
                copy_n(history.begin()+p+match,count,ids+1);
                return count+1;
            }
        }
        return 1;
    }
    vector<unsigned> candidate(const vector<unsigned>& input,unsigned width,int round,bool scores,
                               unsigned steps=32,const vector<unsigned>* known=nullptr){
        check(steps && steps<=64 && width && width<=8 && !input.empty() &&
              (!known || known->size()==steps),"verification schedule");
        auto start=batch::Clock::now();
        auto t=static_cast<batch::Tape*>(tape.contents);
        auto m=static_cast<unsigned char*>(data.contents);
        vector<unsigned> history=input;
        unsigned used=0,jobs=0,kept=0,offers=0;
        double gpu=0;
        for(unsigned done=0;done<steps;)@autoreleasepool{
            unsigned ids[8];
            // Reserve one target row per uncommitted output. The diagnostic
            // can separately replay a known history to measure perfect guesses.
            unsigned cap=min({width,steps-done,1+64-used-(steps-done)});
            unsigned n=cap;
            if(known){
                // Known inputs have no rollback risk. Abort on any mismatch.
                n=min(width,steps-done);
                ids[0]=history.back();
                copy_n(known->begin()+done,n-1,ids+1);
            }else n=propose(history,cap,ids);
            check(n && n<=8 && used+n<=64 && prefix+done+n<=span,"verification bounds");
            *t={};t->limit=n;t->vocabSize=batch::vocab;
            for(unsigned j=0;j<n;j++){
                *reinterpret_cast<int64_t*>(m+stride*j+inputs[0].off)=ids[j];
                *reinterpret_cast<int64_t*>(m+stride*j+inputs[1].off)=prefix+done+j;
            }
            auto cmd=[queue commandBuffer];auto e=[cmd computeCommandEncoder];
            if(n==1)encode(e,prefix+done,1,true,true);
            else group(e,prefix+done,n,true);
            [e endEncoding];gpu+=submit(cmd);
            check(t->count==n,"missing outputs");
            used+=n;jobs++;offers+=n-1;
            for(unsigned j=0;j<n;j++){
                if(scores)check(fwrite(m+outputs[0].off+stride*j,1,outputs[0].n,stdout)==outputs[0].n,"scores");
                history.push_back(t->output[j]);done++;
                if(known)check(t->output[j]==(*known)[done-1],"known position drift");
                if(j+1==n || ids[j+1]!=t->output[j])break;
                kept++;
            }
        }
        check(history.size()==input.size()+steps && kept+jobs==steps && used==jobs+offers,"accounting");
        if(!scores)printf("verify %d %u %.6f %.6f %u %u %u %u\n",round,known?10+width:width,
                           batch::ms(start,batch::Clock::now()),gpu,jobs,used,offers,kept);
        return vector<unsigned>(history.end()-steps,history.end());
    }
};

#ifndef AIOS_VERIFY_LIBRARY
int main(int argc,char** argv){
    try{@autoreleasepool{
        check(argc==3,"archive and mode");
        bool scores=string(argv[2])=="scores";
        check(scores || string(argv[2])=="time","mode");
        vector<unsigned> input(4097);
        check(fread(input.data(),4,input.size(),stdin)==input.size() && fgetc(stdin)==EOF,"input");
        for(auto x:input)check(x<batch::vocab,"token");
        Verify w(4096+32,filesystem::path(argv[1])/"data.bin",true);
        w.prime(vector<unsigned>(input.begin(),input.end()-1));
        vector<unsigned> order={0,4,8},baseline;
        mt19937 gen(256);
        for(int r=scores?0:-1;r<(scores?1:6);r++){
            if(!scores && r>=0){
                if(r%2)reverse(order.begin(),order.end());else shuffle(order.begin(),order.end(),gen);
            }
            for(unsigned width:order)@autoreleasepool{
                if(!scores)[NSThread sleepForTimeInterval:.08];
                auto seq=width?w.candidate(input,width,r,scores):
                               w.expand({input.back()},32,0,r,scores);
                if(baseline.empty())baseline=seq;
                check(seq==baseline,"verification drift");
            }
        }
        w.memory();
    }}catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
#endif
