// CPU-only request tests with deterministic scores. No model or accelerator needed.
#include "protocol.hpp"

struct Fixture {
    int calls=0, resets=0;
    std::vector<float> scores=std::vector<float>(V);
    void reset() { ++resets; calls=0; }
    const float* eval(const IDs& input) {
        ++calls;
        std::fill(scores.begin(),scores.end(),0.f);
        if (calls>1) need(input==IDs{7},"unexpected feedback");
        int next=input.front();
        if (next==7 && calls==2) next=248046;
        if (next==8) scores[6]=1;
        scores[next]=1;
        if (next==9) scores.back()=NAN;
        return scores.data();
    }
};

std::string run(Fixture& engine,const std::string& requests) {
    std::istringstream in(requests);
    std::ostringstream out;
    auto* oldin=std::cin.rdbuf(in.rdbuf());
    auto* oldout=std::cout.rdbuf(out.rdbuf());
    try {
        serve(engine,nullptr);
    } catch (...) {
        std::cin.rdbuf(oldin);
        std::cout.rdbuf(oldout);
        throw;
    }
    std::cin.rdbuf(oldin);
    std::cout.rdbuf(oldout);
    return out.str();
}

int main() {
    Fixture engine;
    std::string limit="1";
    for (int i=0;i<127;++i) limit+=" 8";
    std::istringstream replies(run(engine,"64 248044\n64 7\n1 7\n"+limit+"\n64 7\n"));
    need(engine.resets==5,"reset count");
    std::string line;
    for (auto want:std::vector<IDs>{{248044},{7,248046},{7},{6},{7,248046}}) {
        need(bool(std::getline(replies,line)),"missing reply");
        std::istringstream row(line);
        std::string marker;
        double a,b;
        need((row>>marker>>a>>b) && marker=="reply","header");
        IDs got;
        int id;
        while (row>>id) got.push_back(id);
        need(got==want,"generated ids");
    }
    need(!std::getline(replies,line),"extra reply");
    for (auto bad:std::vector<std::string>{limit+" 8","1 9","1-2","1+2","64 248320","0 1","65 1"}) {
        bool rejected=false;
        try { run(engine,bad+"\n"); }
        catch (const std::runtime_error&) { rejected=true; }
        need(rejected,"bad request accepted");
    }
    std::cout<<"Qwen4 CPU protocol PASS both EOS, reset, tie, context, feedback, cap, nonfinite and invalid inputs\n";
}
