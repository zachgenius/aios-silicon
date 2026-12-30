// E29 compiler primitive. No runtime dependency on this library.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

static_assert(std::endian::native==std::endian::little && sizeof(float)==4);

// src and dst are separate buffers. The caller chunks only on block boundaries.
extern "C" int pack_blocks(const uint8_t* src,size_t bytes,unsigned bits,
                           uint8_t* dst,size_t capacity,double* totals) {
    if (!src || !dst || !totals || (bits!=4 && bits!=8) || !bytes || bytes%64 ||
        capacity!=bytes/64*(4+4*bits)) return 1;
    const int limit=(1<<(bits-1))-1;
    double energy=0,error=0;
    for (size_t b=0;b<bytes;b+=64) {
        float values[32],peak=0;
        for (unsigned k=0;k<32;++k) {
            uint16_t raw;
            std::memcpy(&raw,src+b+2*k,2);
            float x=std::bit_cast<float>(uint32_t(raw)<<16);
            if (!std::isfinite(x)) return 2;
            values[k]=x;
            peak=std::max(peak,std::abs(x));
        }
        const float scale=peak/limit;
        if (peak && (!std::isnormal(scale) || !std::isfinite(scale*limit))) return 3;
        std::memcpy(dst,&scale,4);
        dst+=4;
        for (unsigned k=0;k<32;++k) {
            int q=scale ? std::clamp(int(std::round(values[k]/scale)),-limit,limit) : 0;
            if (bits==8) dst[k]=uint8_t(q);
            else if (k%2==0) dst[k/2]=uint8_t(q)&15;
            else dst[k/2]|=uint8_t((uint8_t(q)&15)<<4);
            double d=double(values[k])-float(q)*scale;
            energy+=double(values[k])*values[k];
            error+=d*d;
        }
        dst+=4*bits;
    }
    totals[0]=energy;
    totals[1]=error;
    return 0;
}
