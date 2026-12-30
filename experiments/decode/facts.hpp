#pragma once
#include "pipeline.hpp"
#include <sstream>

namespace reasoning {
using namespace engine;

inline unsigned seed(const Tokenizer& tok,const std::string& name) {
    auto ids=tok.encode(name);
    require(ids.size()==2,"each candidate must be one tok512 token, e.g. Lily or Tim");
    return ids.back();
}

// Separate binding, never part of a saved v1 fork. Entity IDs are tokenizer IDs.
// The compiler checks syntax and declarations without computing final owners.
enum Operation : unsigned { Initial, Give, Swap };
struct Fact { unsigned op,object,from,to; };
struct Facts {
    unsigned count=0,query=0;
    Fact events[16]{};

    void validate() const {
        require(count<=16 && query<4,"invalid facts header");
        bool declared[4]{};
        for (unsigned i=0;i<count;++i) {
            auto [op,obj,a,b]=events[i];
            require(op<=Swap && obj<4 && a>2 && a<vocab,"bad event");
            if (op==Initial) {
                require(!declared[obj] && !b,"duplicate initial possession");
                declared[obj]=true;
            } else {
                require(b>2 && b<vocab && b!=a,"invalid recipient");
                require(op==Swap ? obj==0 : declared[obj],"transfer requires initial possession");
            }
        }
    }
};
static_assert(sizeof(Facts)==66*4);

inline unsigned person(const Tokenizer& tok,const std::string& name) {
    require(name=="Lily" || name=="Tim" || name=="Timmy","expected Lily, Tim or Timmy");
    return seed(tok,name);
}
inline unsigned objectID(const std::string& s) {
    const char* names[]={"ball","hat","book","toy"};
    for (unsigned i=0;i<4;++i) if (s==names[i]) return i;
    throw std::runtime_error("expected ball, hat, book or toy");
}

inline Facts compileFacts(const Tokenizer& tok,const std::string& text) {
    Facts f;
    size_t start=0;
    while (true) {
        size_t end=text.find('.',start);
        std::istringstream clause(text.substr(start,end-start));
        std::vector<std::string> v;
        for (std::string s;clause>>s;) v.push_back(s);
        if (end==std::string::npos) {
            require(f.count && v.size()==5 && v[0]=="Now" && v[1]=="the" &&
                    v[3]=="belongs" && v[4]=="to","expected Now the OBJECT belongs to");
            f.query=objectID(v[2]);
            f.validate();
            return f;
        }
        require(!v.empty() && f.count<16,"expected 1 to 16 nonempty facts");
        auto a=person(tok,v[0]);
        if (v.size()==4 && (v[1]=="had" || v[1]=="owned") && v[2]=="the")
            f.events[f.count++]={Initial,objectID(v[3]),a,0};
        else if (v.size()==6 && v[2]=="the" &&
                 ((v[1]=="gave" && v[4]=="to") || (v[1]=="received" && v[4]=="from"))) {
            auto b=person(tok,v[5]);
            if (v[1]=="received") std::swap(a,b);
            f.events[f.count++]={Give,objectID(v[3]),a,b};
        } else if (v.size()==6 && v[1]=="and" && (v[3]=="swapped" || v[3]=="exchanged")
                   && v[4]=="their" && v[5]=="things")
            f.events[f.count++]={Swap,0,a,person(tok,v[2])};
        else throw std::runtime_error("unsupported ownership fact");
        start=end+1;
    }
}
}
