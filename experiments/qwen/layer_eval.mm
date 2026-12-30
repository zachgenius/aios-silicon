// E31 held-out fidelity on fixed prefixes, with independent arithmetic branches.
#include "quality.hpp"
using namespace study;
static_assert(blocks::layered && compiled::bytes==460701696);

static void evaluate() {
    verifyInputs();
    qtext::Tokenizer tok(tokenizer);
    std::vector<Target> all;
    @autoreleasepool { all=reference(tok,readCases(tok,false)); }
    @autoreleasepool {
        qref::CPU q4(low(),0,nil);
        replay("q4",q4,all,tok);
    }
    @autoreleasepool {
        auto control=verified("build/qwen-mixed/weights.mix",460701696,
                              "e6d7009ab590fd4903fe63cb92373364f2dc1001c6a23cc1f87f77c148962f42");
        qref::CPU e30(control,6,nil);
        replay("e30",e30,all,tok);
    }
    @autoreleasepool {
        auto image=verified(std::string("build/qwen-layers/")+compiled::weightFile,compiled::bytes,compiled::sha);
        printf("E31 held bytes=%zu sha256=%s\n",compiled::bytes,compiled::sha);
        qref::CPU e31(image);
        replay("e31",e31,all,tok);
    }
    @autoreleasepool {
        qref::CPU q8(high(),31,nil);
        replay("q8",q8,all,tok);
    }
    puts("E31 held PASS cases=24 arithmetic=12 cap=4");
}

int main() {
    @autoreleasepool {
        try { evaluate(); }
        catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
    }
}
