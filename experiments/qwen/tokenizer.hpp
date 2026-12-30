#pragma once
#import <Foundation/Foundation.h>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace qtext {
// Pinned Qwen3-0.6B byte BPE. Each merge's rank is its output ID minus
// 256. Decode to raw bytes so token boundaries can split UTF-8 characters.
class Tokenizer {
    static constexpr unsigned base=151643, total=151669;
    static constexpr unsigned endText=151643, start=151644, end=151645;
    std::array<unsigned,256> byteId{};
    std::vector<std::string> pieces;
    std::unordered_map<uint64_t,unsigned> merges;
    NSRegularExpression* split=nil;

    static uint64_t pairKey(unsigned a,unsigned b) { return (uint64_t(a)<<32)|b; }
    static void check(bool ok) {
        if (!ok) throw std::runtime_error("invalid Qwen3 tokenizer or input");
    }

    void ordinary(NSString* input,std::vector<unsigned>& out) const {
        NSString* text=[input precomposedStringWithCanonicalMapping];
        NSUInteger offset=0;
        for (NSTextCheckingResult* match in
                [split matchesInString:text options:0 range:NSMakeRange(0,text.length)]) {
            check(match.range.location==offset && match.range.length);
            offset=NSMaxRange(match.range);
            NSData* data=[[text substringWithRange:match.range] dataUsingEncoding:NSUTF8StringEncoding];
            const auto* bytes=static_cast<const unsigned char*>(data.bytes);
            size_t first=out.size();
            for (NSUInteger i=0;i<data.length;++i) out.push_back(byteId[bytes[i]]);
            // Merge the leftmost lowest-rank pair inside this regex piece.
            for (;;) {
                unsigned best=base;
                size_t at=0;
                for (size_t i=first;i+1<out.size();++i) {
                    auto it=merges.find(pairKey(out[i],out[i+1]));
                    if (it!=merges.end() && it->second<best) {
                        best=it->second;
                        at=i;
                    }
                }
                if (best==base) break;
                out[at]=best;
                out.erase(out.begin()+at+1);
            }
        }
        check(offset==text.length);
    }

public:
    explicit Tokenizer(const std::string& tokenizerJsonPath):pieces(total) {
        @autoreleasepool {
            NSData* bytes=[NSData dataWithContentsOfFile:
                [NSString stringWithUTF8String:tokenizerJsonPath.c_str()]];
            check(bytes && bytes.length<16*1024*1024);
            NSDictionary* spec=[NSJSONSerialization JSONObjectWithData:bytes options:0 error:nil];
            check([spec isKindOfClass:[NSDictionary class]]);
            NSDictionary* vocab=spec[@"model"][@"vocab"];
            NSArray* rules=spec[@"model"][@"merges"];
            NSArray* added=spec[@"added_tokens"];
            check(vocab.count==base && rules.count==base-256 && added.count==total-base);
            NSString* pattern=spec[@"pre_tokenizer"][@"pretokenizers"][0][@"pattern"][@"Regex"];
            check(pattern && [spec[@"normalizer"][@"type"] isEqual:@"NFC"]);
            split=[NSRegularExpression regularExpressionWithPattern:pattern options:0 error:nil];
            check(split!=nil);

            // Invert the ByteLevel alphabet, assigning otherwise invisible
            // bytes consecutive Unicode symbols starting at U+0100.
            unichar next=256;
            std::array<bool,256> seen{};
            for (unsigned b=0;b<256;++b) {
                bool visible=(b>=33 && b<=126) || (b>=161 && b<=172) || b>=174;
                unichar c=visible ? unichar(b) : next++;
                NSNumber* n=vocab[[NSString stringWithCharacters:&c length:1]];
                check(n && n.unsignedIntValue<256 && !seen[n.unsignedIntValue]);
                unsigned id=byteId[b]=n.unsignedIntValue;
                seen[id]=true;
                pieces[id]=std::string(1,char(b));
            }
            merges.reserve(rules.count);
            unsigned id=256;
            for (NSArray* pair in rules) {
                check(pair.count==2);
                NSNumber *a=vocab[pair[0]], *b=vocab[pair[1]];
                check(a && b && a.unsignedIntValue<id && b.unsignedIntValue<id);
                unsigned l=a.unsignedIntValue,r=b.unsignedIntValue;
                pieces[id]=pieces[l]+pieces[r];
                check(pieces[id].size()<=256 && merges.emplace(pairKey(l,r),id).second);
                ++id;
            }
            for (NSDictionary* entry in added) {
                check([entry[@"id"] unsignedIntValue]==id && [entry[@"content"] length]);
                pieces[id++]=[entry[@"content"] UTF8String];
            }
            check(pieces[start]=="<|im_start|>" && pieces[end]=="<|im_end|>" &&
                  pieces[151667]=="<think>" && pieces[151668]=="</think>");
        }
    }

    std::vector<unsigned> encode(const std::string& text,bool chat) const {
        if (text.size()>4096) throw std::length_error("prompt exceeds 4096 bytes");
        for (unsigned i=base;i<total;++i)
            if (text.find(pieces[i])!=std::string::npos)
                throw std::invalid_argument("reserved token in prompt");
        std::vector<unsigned> out;
        @autoreleasepool {
            NSString* input=[[NSString alloc] initWithBytes:text.data() length:text.size()
                                                  encoding:NSUTF8StringEncoding];
            check(input!=nil);
            if (chat) {
                // A single user turn, add_generation_prompt=true, enable_thinking=false.
                out.push_back(start);
                ordinary([@"user\n" stringByAppendingString:input],out);
                out.push_back(end);
                ordinary(@"\n",out);
                out.push_back(start);
                ordinary(@"assistant\n",out);
                out.push_back(151667);
                ordinary(@"\n\n",out);
                out.push_back(151668);
                ordinary(@"\n\n",out);
            } else ordinary(input,out);
        }
        return out;
    }

    std::string decode(const std::vector<unsigned>& ids) const {
        std::string result;
        for (unsigned id:ids) {
            if (id==end || id==endText) break;
            if (id>=total) throw std::out_of_range("undefined Qwen3 token ID");
            result+=pieces[id];
        }
        return result;
    }
};
}
