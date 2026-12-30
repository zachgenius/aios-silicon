#include "byte_bpe.hpp"
extern "C" const Word guest_codec[] __attribute__((visibility("hidden")));

extern "C" unsigned guest_encode(unsigned *words,unsigned n) {
    if(!n || n>64) return 0;
    Byte text[64];
    for(unsigned i=0;i<n;i++) {
        if(words[i]>255) return 0;
        text[i]=Byte(words[i]);
    }
    return encode(guest_codec,text,n,words,64);
}
extern "C" unsigned guest_decode(const unsigned *ids,unsigned n,Byte *bytes) {
    return n>64 ? 0 : detokenize(guest_codec,ids,n,bytes);
}
