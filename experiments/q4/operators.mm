#define Q4_PROBE
#include "target.mm"

int main(int argc,char** argv) {
    try {
        need(argc==2,"profile GGUF");
        Mapping weights(argv[1]);
        @autoreleasepool {
            Model m(weights);
            need(!m.group && !m.speculative && !m.neural,"use host control");
            OperatorMeter meter(m.gpu);
            m.meter=&meter;
            IDs prompt={7734,264,12654,709,310,3269,264,1103,13};
            vector<vector<float>> controls;
            for(int round=-1;round<3;++round) {
                for(int j=0;j<3;++j) {
                    meter.mode=round<0?j:(j+round)%3;
                    meter.round=round;
                    m.reset();
                    IDs input=prompt;
                    for(int k=0;k<4;++k) {
                        auto scores=m.eval(input);
                        int token=greedy(scores);
                        if(k==0) need(token==198,"first token");
                        if(round<0 && !j) controls.emplace_back(scores,scores+V);
                        else need(!memcmp(scores,controls[k].data(),V*4),"profile changed logits");
                        input={token};
                    }
                }
            }
            puts("E60 PASS 48 full logit vectors, 3 measured rotations");
        }
        return 0;
    } catch(const exception& e) { cerr<<e.what()<<"\n"; return 1; }
}
