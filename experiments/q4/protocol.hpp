#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>
using IDs=std::vector<int>;
using Clock=std::chrono::steady_clock;
constexpr int V=248320,C=128;
inline void need(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
inline double ms(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
inline int greedy(const float* scores) {
    int next=0;
    for(int j=0;j<V;++j) {
        need(std::isfinite(scores[j]),"nonfinite logit");
        if(scores[j]>scores[next]) next=j;
    }
    return next;
}
// One line per independent request. Optional captures occur outside benchmark runs.
template<class Engine>
int serve(Engine& engine,const char* capture) {
    std::ofstream file;
    if (capture) { file.open(capture,std::ios::binary); need(bool(file),"capture"); }
    std::string line;
    while (std::getline(std::cin,line)) {
        std::istringstream in(line);
#ifdef Q4_LAB
        unsigned mode=0;
        need(bool(in>>mode),"lab mode");
        engine.configure(mode);
#endif
        int limit=0,id;
        need(line.size()<=1024 && (in>>limit) && limit>0 && limit<=64,"output limit");
        need(in.peek()==' ' || in.peek()=='\t',"missing separator");
        IDs prompt,out;
        std::string word;
        while (in>>word) {
            size_t used=0;
            id=std::stoi(word,&used);
            need(used==word.size() && id>=0 && id<V,"input ID");
            prompt.push_back(id);
        }
        need(prompt.size()>0 && prompt.size()+limit<=C,"context");
        auto start=Clock::now();
        engine.reset();
        auto first=start;
        bool handled=false;
        if constexpr (requires { engine.generate(prompt,limit,out,first,&file); })
            handled=engine.generate(prompt,limit,out,first,capture?&file:nullptr);
        for (int i=0;!handled && i<limit;++i) {
            const float* scores=engine.eval(i?IDs{out.back()}:prompt);
            int next=greedy(scores);
            out.push_back(next);
            if (!i) first=Clock::now();
            if (capture) { file.write((const char*)scores,V*4); need(bool(file),"write"); }
            if (next==248044 || next==248046) break;
        }
        auto end=Clock::now();
        std::cout<<"reply "<<ms(start,first)<<" "<<ms(first,end);
        for (int x:out) std::cout<<" "<<x;
        std::cout<<std::endl;
    }
    return 0;
}
