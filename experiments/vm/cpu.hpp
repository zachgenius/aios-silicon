#pragma once
#include "abi.h"
#include <array>
#include <bit>
#include <charconv>
#include <fstream>
#include <sstream>
#include <string_view>
#include <memory>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <CommonCrypto/CommonDigest.h>

namespace rvm {
inline void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
using IDs=std::vector<unsigned>;
struct Request {
    State state{};
    IDs ids[2];
};
inline Image load(const char* path) {
    static_assert(sizeof(unsigned)==4 && std::endian::native==std::endian::little);
    static_assert(sizeof(Image)==32+256*16 && sizeof(State)==(8+32+2+1+9+2+32+64+8+8*33)*4);
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    auto size=in.tellg();
    check(in && size>=80 && size<=long(sizeof(Image)+32),"invalid image size");
    size_t bytes=size_t(size)-32;
    Image p{};
    unsigned char expected[32],digest[32];
    in.seekg(0);
    in.read(reinterpret_cast<char*>(&p),bytes);
    in.read(reinterpret_cast<char*>(expected),32);
    CC_SHA256(&p,CC_LONG(bytes),digest);
    check(in && !std::memcmp(expected,digest,32),"image digest mismatch");
    check(p.magic==0x314d5652 && p.version==1 && p.length>=1 && p.length<=256 &&
          bytes==32+p.length*16 && p.inputs<=32 && p.steps && p.steps<=4096 &&
          p.depth<=8 && p.outputs<=64 && p.prompts<=2,"invalid program header");
    static constexpr const char* schema[]={
#define OP(name,a,b,c) #a #b #c,
#include "ops.inc"
#undef OP
    };
    for (unsigned i=0;i<p.length;++i) {
        auto ins=p.code[i];
        check(ins.op<op_count,"unknown opcode");
        unsigned fields[]={ins.a,ins.b,ins.c};
        for (unsigned k=0;k<3;++k) {
            unsigned x=fields[k];
            char t=schema[ins.op][k];
            check((t=='Z' && !x) || t=='I' || (t=='R' && x<32) || (t=='L' && x<p.length) ||
                  (t=='P' && x<p.prompts) || (t=='Q' && x<=28) ||
                  (t=='A' && p.inputs>=4 && x<=p.inputs-4),"invalid instruction operand");
        }
    }
    return p;
}

// The reference executes calls inline. Explicit snapshots contain only
// registers and a return address. Resource counters and outputs are global.
template<class Score>
State runCPU(const Image& p,const Request& job,Score score) {
    State s=job.state;
    auto& r=s.reg;
    std::vector<Frame> saved;
    while (s.status==Running) {
        if (s.pc>=p.length) { s.status=ProgramCounter; break; }
        if (s.steps==p.steps) { s.status=Fuel; break; }
        auto [op,a,b,c]=p.code[s.pc++];
        ++s.steps;
        switch (op) {
        case op_halt: s.status=Done; break;
        case op_li: r[a]=b; break;
        case op_mov: r[a]=r[b]; break;
        case op_input:
            if (r[b]>=p.inputs) s.status=Bounds;
            else r[a]=s.args[r[b]];
            break;
        case op_get:
            if (r[b]>=32) s.status=Bounds;
            else r[a]=r[r[b]];
            break;
        case op_add: r[a]=r[b]+r[c]; break;
        case op_sub: r[a]=r[b]-r[c]; break;
        case op_mul: r[a]=r[b]*r[c]; break;
        case op_gt: r[a]=r[b]>r[c]; break;
        case op_eq: r[a]=r[b]==r[c]; break;
        case op_jump: s.pc=a; break;
        case op_jz: if (!r[a]) s.pc=b; break;
        case op_fork: {
            if (saved.size()==p.depth) { s.status=Stack; break; }
            Frame f{};
            f.pc=a;
            std::copy_n(r,32,f.reg);
            saved.push_back(f);
            s.peak=std::max(s.peak,unsigned(saved.size()));
            break;
        }
        case op_back:
            if (saved.empty()) s.status=Done;
            else {
                s.pc=saved.back().pc;
                std::copy_n(saved.back().reg,32,r);
                saved.pop_back();
                ++s.backs;
            }
            break;
        case op_emit:
            if (s.count==p.outputs) s.status=Output;
            else s.out[s.count++]=r[a];
            break;
        case op_fits: r[a]=b>=s.nextSlot && s.lens[b]<=s.budget-s.forwards; break;
        case op_score: {
            if (b<s.nextSlot) { s.status=CallOrder; break; }
            if (s.lens[b]>s.budget-s.forwards) { s.status=Allowance; break; }
            auto logits=score(job.ids[b]);
            s.mask|=1u<<b;
            s.nextSlot=b+1;
            s.forwards+=s.lens[b];
            for (unsigned j=0;j<4;++j) {
                float x=logits.at(s.args[c+j]);
                if (!std::isfinite(x)) s.status=Numeric;
                r[a+j]=s.scores[4*b+j]=std::bit_cast<unsigned>(x);
            }
            break;
        }
        case op_fadd: case op_fgt: {
            float x=std::bit_cast<float>(r[b]),y=std::bit_cast<float>(r[c]);
            if (!std::isfinite(x) || !std::isfinite(y) || (op==op_fadd && !std::isfinite(x+y)))
                s.status=Numeric;
            else r[a]=op==op_fadd?std::bit_cast<unsigned>(x+y):unsigned(x>y);
            break;
        }
        default: throw std::runtime_error("unverified instruction");
        }
    }
    if (s.status!=Done) s.count=0;
    return s;
}
}
