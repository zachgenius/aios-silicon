#include "image.hpp"
#include "../qwen/tokenizer.hpp"
#include <charconv>
#include <filesystem>
#include <iostream>
#ifdef AOT_TEST
#include "cpu.hpp"
#endif
using namespace qgpu;
using namespace std;

using qaot::Image;
#ifdef AOT_TEST
#ifdef AIOS_QWEN_8B
#include "compare8.hpp"
#else
#include "compare.hpp"
#endif
#endif

int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            string dir=filesystem::canonical(argv[0]).parent_path().string();
            if (argc==2 && string(argv[1])=="--export") { exportArchive(dir); return 0; }
            verified(dir+"/tokenizer.json",11422654,compiled::tokens);
            qtext::Tokenizer tok(dir+"/tokenizer.json");
#ifdef AOT_TEST
            require(argc==1,"compare takes no arguments");
            compareImage(dir,tok);
#else
            require(argc==4 && (string(argv[1])=="--raw" || string(argv[1])=="--chat"),
                    "usage: run --raw|--chat TEXT LIMIT");
            unsigned limit=0;
            auto end=argv[3]+strlen(argv[3]);
            auto parsed=from_chars(argv[3],end,limit);
            require(parsed.ec==errc{} && parsed.ptr==end,"invalid limit");
            auto input=tok.encode(argv[2],string(argv[1])=="--chat");
            admit(input,limit);
            Image image(dir);
            auto result=image.run(input,limit);
            cout<<tok.decode(result)<<"\n";
            fprintf(stderr,"output=%zu stop=%s submissions=1 waits=1\n",result.size(),
                    eos(result.back())?"eos":"length");
#endif
            return 0;
        } catch (const exception& e) { cerr<<e.what()<<"\n"; return 1; }
    }
}
