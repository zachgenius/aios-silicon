#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
using uint=unsigned;
#include "x86.hpp"
int main(){
    for(uint value=0;value<65536;value++){
        unsigned short bits=value;
        _Float16 half;
        std::memcpy(&half,&bits,2);
        float actual=Half{&bits}[0],expected=static_cast<float>(half);
        if(std::isnan(expected)?!std::isnan(actual):std::memcmp(&actual,&expected,4))return 1;
    }
    puts("PASS 65536 half encodings incl. signed zero, denormals and NaN classification");
}
