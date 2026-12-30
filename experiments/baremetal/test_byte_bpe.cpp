#include "byte_bpe.hpp"
#include <cstring>

extern "C" unsigned check_text(const Word *data,const Byte *text,unsigned n,uint32_t *ids,unsigned limit) {
    unsigned count=encode(data,text,n,ids,limit);
    if(!count) return 0;
    Byte out[64*256];
    unsigned bytes=detokenize(data,ids,count,out);
    return bytes==n && !std::memcmp(text,out,n) ? count : 999;
}

extern "C" unsigned decode_one(const Word *data,unsigned token,Byte *out) {
    return detokenize(data,&token,1,out);
}
