// Fixed 64-byte inputs. Table locations are in 64-bit words. Decode returns
// raw bytes so a partial UTF-8 sequence can span output token boundaries.
#include "codec.h"
#include <stdint.h>
using Byte=uint8_t;
using Word=uint64_t;
static Byte octet(const Word *data,unsigned base,unsigned index) {
    return Byte(data[base+index/8]>>((index%8)*8));
}

static unsigned classify(const Word *data,const Byte *text,unsigned n,unsigned i,unsigned &size) {
    unsigned a=text[i];
    size=a<128 ? 1 : a>=194 && a<224 ? 2 : a>=224 && a<240 ? 3 :
         a>=240 && a<245 ? 4 : 0;
    if(!size || i+size>n) return 0;
    unsigned code=a&(size==1 ? 127 : size==2 ? 31 : size==3 ? 15 : 7);
    for(unsigned j=1;j<size;j++) {
        Byte b=text[i+j];
        if((b&192)!=128) return 0;
        code=(code<<6)|(b&63);
    }
    if((size==3 && code<2048) || (size==4 && code<65536) || code>0x10ffff ||
       (code>=0xd800 && code<0xe000)) return 0;
    return octet(data,CLASSES,code);
}

static unsigned merge_piece(const Word *data,const Byte *text,unsigned n,uint32_t *ids,unsigned room) {
    uint32_t seq[64];
    for(unsigned j=0;j<n;j++) {
        seq[j]=uint32_t(data[SYMBOLS+text[j]]);
        if(seq[j]>=TOKENS) return 0;
    }
    for(unsigned pass=0;pass<63 && n>1;pass++) {
        unsigned best=65535,at=0,id=0;
        for(unsigned i=0;i+1<n;i++) {
            unsigned key=(seq[i]<<16)|seq[i+1];
            unsigned lo=0,hi=PAIRS;
            for(unsigned step=0;step<16 && lo<hi;step++) {
                unsigned mid=(hi+lo)/2;
                Word entry=data[RANKS+mid];
                unsigned pair_id=entry>>32;
                if(pair_id<key) lo=mid+1;
                else if(pair_id>key) hi=mid;
                else {
                    unsigned rank=(entry>>16)&65535;
                    if(rank<best) { best=rank; at=i; id=entry&65535; }
                    break;
                }
            }
        }
        if(best==65535) break;
        seq[at]=id;
        for(unsigned j=at+1;j+1<n;j++) seq[j]=seq[j+1];
        --n;
    }
    if(n>room) return 0;
    for(unsigned j=0;j<n;j++) ids[j]=seq[j];
    return n;
}

// Split Unicode numbers first. Within each remainder apply the contraction,
// optional leading space, letter/number/symbol and whitespace alternatives.
static unsigned encode(const Word *data,const Byte *text,unsigned n,uint32_t *ids,unsigned capacity) {
    if(!n || n>64) return 0;
    Byte kind[64],width[64];
    for(unsigned i=0;i<n;) {
        unsigned size=0,k=classify(data,text,n,i,size);
        if(!k) return 0;
        unsigned longest=0;
        for(unsigned t=0;t<SPECIALS;t++) {
            unsigned span=data[SPANS+t],len=span&255;
            if(i+len>n || len<=longest || text[i]!=octet(data,OCTETS,span>>8)) continue;
            bool match=true;
            for(unsigned j=1;j<len;j++) if(text[i+j]!=octet(data,OCTETS,(span>>8)+j)) match=false;
            if(match) { k=t+6; longest=len; }
        }
        if(longest) size=longest;
        width[i]=size; kind[i]=k; i+=size;
    }
    unsigned count=0;
    for(unsigned i=0;i<n;) {
        if(count>=capacity) return 0;
        unsigned k=kind[i],end=i+width[i];
        if(k>=6) { ids[count++]=k-6; i=end; continue; }
        unsigned contraction=0;
        if(text[i]==39 && i+1<n && kind[i+1]==2) {
            Byte a=text[i+1],b=i+2<n ? text[i+2] : 0;
            if(a=='s'||a=='t'||a=='m'||a=='d') contraction=2;
            if((a=='r' && b=='e')||(a=='v' && b=='e')||(a=='l' && b=='l')) contraction=3;
        }
        if(contraction) end=i+contraction;
        else if(k!=1) {
            if(text[i]==' ' && end<n && (kind[end]==2 || kind[end]==5)) {
                k=kind[end];
                end+=width[end];
            }
            unsigned last=i;
            while(end<n && kind[end]==k) { last=end; end+=width[end]; }
            if(k==4 && last>i && end<n && kind[end]!=1 && kind[end]<6) end=last;
        }
        unsigned used=merge_piece(data,text+i,end-i,ids+count,capacity-count);
        if(!used) return 0;
        count+=used;
        i=end;
    }
    return count;
}

static unsigned detokenize(const Word *data,const uint32_t *ids,unsigned n,Byte *out) {
    unsigned used=0;
    for(unsigned j=0;j<n;j++) {
        if(ids[j]>=TOKENS) return 0;
        unsigned span=data[SPANS+ids[j]];
        unsigned length=(span&255) ? (span&255) : 256;
        for(unsigned b=0;b<length;b++) out[used++]=octet(data,OCTETS,(span>>8)+b);
    }
    return used;
}
