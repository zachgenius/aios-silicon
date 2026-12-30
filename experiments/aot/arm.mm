#import <Foundation/Foundation.h>
#import <CommonCrypto/CommonDigest.h>
#include "cpu.hpp"
#include "tokenizer.hpp"
#include <charconv>
#include <filesystem>
#include <iostream>
#include <memory>
using namespace std;

static void check(bool ok,const char* why) { if (!ok) throw runtime_error(why); }

static NSData* mapped(const string& path,size_t length,const char* expected) {
    auto data=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]
                                    options:NSDataReadingMappedAlways error:nil];
    check(data && data.length==length && length<=UINT32_MAX,"image size");
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes,CC_LONG(length),hash);
    const char* hex="0123456789abcdef";
    for(unsigned j=0;j<sizeof(hash);++j)
        check(expected[2*j]==hex[hash[j]>>4] && expected[2*j+1]==hex[hash[j]&15],"image hash");
    return data;
}

int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            string dir=filesystem::canonical(argv[0]).parent_path().string()+"/";
            bool audit=argc==2 && string(argv[1])=="--check";
            check(audit || (argc==4 && (string(argv[1])=="--chat" || string(argv[1])=="--raw")),
                  "usage: arm --raw|--chat TEXT LIMIT");
            mapped(dir+"tokenizer.json",11422654,compiled::tokens);
            qtext::Tokenizer tok(dir+"tokenizer.json");
            unsigned limit=3;
            if(!audit) {
                auto end=argv[3]+strlen(argv[3]);
                auto parsed=from_chars(argv[3],end,limit);
                check(parsed.ec==errc{} && parsed.ptr==end,"limit");
            }
            auto ids=tok.encode(audit?"The capital of France is":argv[2],!audit && string(argv[1])=="--chat");
            check(!ids.empty() && limit && limit<=64 && ids.size()<=128-limit,"request bounds");
            auto parts=[NSMutableArray array];
            for(auto s:compiled::segments) [parts addObject:mapped(dir+s.name,s.length,s.sha)];
            qref::CPU cpu(parts);
            unique_ptr<qref::CPU> ref;
            if(audit) ref=make_unique<qref::CPU>("models/qwen3-8b");
            vector<unsigned> answer;
            unsigned token=ids.front();
            for(size_t i=0;i<ids.size()+limit-1;++i) {
                if(i<ids.size()) token=ids[i];
                bool emit=i+1>=ids.size();
                auto scores=cpu.step(token,nullptr,nullptr,emit);
                if(ref) {
                    auto expected=ref->step(token,nullptr,nullptr,emit);
                    if(emit) check(scores==expected,"assembly vs source");
                }
                if(!emit) continue;
                token=unsigned(max_element(scores.begin(),scores.end())-scores.begin());
                check(token<151669 && all_of(scores.begin(),scores.end(),[](float x){return isfinite(x);}),"scores");
                answer.push_back(token);
                if(token==151643 || token==151645) break;
            }
            cout<<tok.decode(answer)<<endl;
            if(audit) {
                cout<<"PASS ARM64 assembly vs source, logits="<<answer.size()*151936<<" ids";
                for(auto id:answer) cout<<" "<<id;
                cout<<endl;
            }
            return 0;
        } catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
    }
}
