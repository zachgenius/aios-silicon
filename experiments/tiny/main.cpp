#include "tokenizer.hpp"
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

namespace {
using Ids = std::vector<int>;
Ids generate(tiny::Decoder& decoder, const Ids& prompt, int count) {
    decoder.reset();
    Ids generated;
    tiny::Vec<tiny::vocab> logits{};
    for (int token : prompt) logits = decoder.step(token);
    for (int step = 0; step < count; ++step) {
        for (float x : logits)
            if (!std::isfinite(x)) throw std::runtime_error("non-finite logit");
        int id = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        generated.push_back(id);
        if (id == 1 || id == 2 || step+1 == count) break;
        logits = decoder.step(id);
    }
    return generated;
}

std::string decode(const Ids& ids, const tiny::Tokenizer& pieces) {
    std::string text;
    unsigned prev=1;
    for (int id : ids) {
        text += pieces.piece(prev,id);
        prev=id;
    }
    return text;
}

void check(tiny::Decoder& decoder, const tiny::Tokenizer& pieces) {
    std::ifstream expected("experiments/tiny/expected.txt");
    const Ids prompts[] = {{1}, {1,317}};
    Ids refs[2];
    for (auto& ids : refs) {
        std::string line;
        std::getline(expected, line);
        std::istringstream stream(line);
        for (int n; stream >> n;) ids.push_back(n);
        if (ids.size() != 64) throw std::runtime_error("invalid reference trace");
    }
    for (int r : {0,1,0}) {
        auto ids = generate(decoder, prompts[r], 64);
        if (ids != refs[r]) {
            auto diff = std::mismatch(ids.begin(), ids.end(), refs[r].begin());
            throw std::runtime_error("request " + std::to_string(r) + " diverged at token " +
                std::to_string(diff.first-ids.begin()));
        }
        if (r == 0 && decode(ids, pieces).find("Once upon a time,") != 0)
            throw std::runtime_error("tokenizer mismatch");
    }
    // Exercise both rejection paths and the final valid cache row.
    auto require_rejected = [&](int token) {
        try { decoder.step(token); }
        catch (const std::out_of_range&) { return; }
        throw std::runtime_error("accepted invalid input");
    };
    decoder.reset();
    require_rejected(-1);
    require_rejected(tiny::vocab);
    for (int pos = 0; pos < tiny::context; ++pos) decoder.step(1);
    require_rejected(1);
    if (generate(decoder, prompts[0], 1).front() != refs[0].front())
        throw std::runtime_error("reset after full context failed");
    std::cout << "E04 PASS | A, B, A | 3 x 64 greedy IDs matched | one decoder\n";
}
}

int main(int argc, char** argv) try {
    const bool packed = argc > 1 && std::string(argv[1]) == "--packed";
    const int next = packed ? 2 : 1;
    const bool checking = argc == next + 1 && std::string(argv[next]) == "--check";
    if (argc != next && !checking)
        throw std::runtime_error("usage: tiny [--packed] [--check]");
    auto weights = std::make_unique<tiny::Weights>();
    if (packed) {
        std::ifstream in("build/pack/weights.f32", std::ios::binary);
        tiny::read(in, *weights);
        if (in.peek() != EOF || in.bad())
            throw std::runtime_error("invalid packed weight length");
    } else {
        tiny::load(*weights, "models/tiny/stories260K.bin");
    }
    tiny::Tokenizer pieces;
    auto decoder = std::make_unique<tiny::Decoder>(*weights);
    if (checking) check(*decoder, pieces);
    else std::cout << decode(generate(*decoder, {1}, 128), pieces) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "E04 error: " << e.what() << '\n';
    return 1;
}
