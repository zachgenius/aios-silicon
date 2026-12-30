"""Generate the same read-only accessors for MSL and C++."""
def readers(metal):
    addr="device " if metal else ""
    qual=" thread" if metal else ""
    bitcast="as_type" if metal else "std::bit_cast"
    half="half" if metal else "_Float16"
    return f"""
struct BFRead {{
    {addr}const unsigned short* p;
    float operator[](uint i) const{qual} {{return {bitcast}<float>(uint(p[i])<<16);}}
}};
struct HalfRead {{
    {addr}const unsigned short* p;
    float operator[](uint i) const{qual} {{return float({bitcast}<{half}>(p[i]));}}
}};
struct BlockRead {{
    {addr}const unsigned char* p;
    float operator[](uint i) const{qual} {{
        uint j=(i/32)*34;
        unsigned short bits=p[j]|(uint(p[j+1])<<8);
        int v=int(p[j+2+i%32]);
        return float({bitcast}<{half}>(bits))*float(v>=128?v-256:v);
    }}
}};
"""


STORAGE={"bf16":("unsigned short","BFRead"),
         "fp16":("unsigned short","HalfRead"),
         "q8_0":("unsigned char","BlockRead")}
