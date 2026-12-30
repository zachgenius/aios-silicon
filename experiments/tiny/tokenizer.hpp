#pragma once
#include "cpu.hpp"
#include <unordered_map>
#include <vector>

namespace tiny {
using Tokens = std::vector<unsigned>;

class Tokenizer {
    std::array<std::string,vocab> pieces;
    std::array<float,vocab> scores{};
    std::unordered_map<std::string,unsigned> index;
public:
    explicit Tokenizer(const std::string& path="models/tiny/tok512.bin") {
        std::ifstream in(path, std::ios::binary);
        int32_t limit;
        read(in,limit);
        if (limit!=7) throw std::runtime_error("wrong tok512 header");
        for (unsigned i=0;i<vocab;++i) {
            int32_t n;
            read(in,scores[i]);
            read(in,n);
            if (n<1 || n>limit) throw std::runtime_error("invalid token size");
            pieces[i].resize(n);
            if (!in.read(pieces[i].data(),n)) throw std::runtime_error("truncated tokenizer");
            if (i>=259) index.emplace(pieces[i],i);
        }
    }

    // tok512 uses a dummy space, character pieces, byte fallback and scored pair merges.
    Tokens encode(const std::string& text) const {
        if (text.size()>7*context) throw std::length_error("prompt too long");
        Tokens ids{1};
        if (!text.empty()) ids.push_back(index.at(" "));
        for (size_t i=0;i<text.size();) {
            size_t j=i+1;
            while (j<text.size() && j-i<4 && (text[j]&0xc0)==0x80) ++j;
            auto it=index.find(text.substr(i,j-i));
            if (it!=index.end()) ids.push_back(it->second);
            else for (size_t k=i;k<j;++k) ids.push_back(3u+static_cast<unsigned char>(text[k]));
            i=j;
        }
        while (true) {
            size_t at=0;
            unsigned best=0;
            for (size_t i=1;i+1<ids.size();++i) {
                auto it=index.find(pieces[ids[i]]+pieces[ids[i+1]]);
                if (it!=index.end() && (!best || scores[it->second]>scores[best])) {
                    best=it->second;
                    at=i;
                }
            }
            if (!best) break;
            ids[at]=best;
            ids.erase(ids.begin()+at+1);
        }
        return ids;
    }

    std::string piece(unsigned prev,unsigned id) const {
        if (id<=2) return {};
        if (id<259) return std::string(1,static_cast<char>(id-3));
        const auto& s=pieces.at(id);
        return prev==1 && s.front()==' ' ? s.substr(1) : s;
    }
};
}
