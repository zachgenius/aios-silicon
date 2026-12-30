// The immutable prefix is packed. Rows appended by this request stay FP32.
// A head has 4,096 historical rows, then 64 reserved private positions.
inline float4 readKV(device const float4* base,uint pos,uint lane){
    if(pos>=4096)return base[(SLOTS+pos-4096)*32+lane];
#if BITS==16
    return float4(reinterpret_cast<device const half4*>(base)[pos*32+lane]);
#else
    constexpr uint bytes=4+BITS*4;
    device const uchar* group=reinterpret_cast<device const uchar*>(base)+(pos*4+lane/8)*bytes;
    float scale=*reinterpret_cast<device const float*>(group);
#if BITS==8
    char4 q=reinterpret_cast<device const char4*>(group+4)[lane%8];
#else
    uchar2 pair=reinterpret_cast<device const uchar2*>(group+4)[lane%8];
    int4 q=int4(pair.x&15,pair.x>>4,pair.y&15,pair.y>>4)-8;
#endif
    return float4(q)*scale;
#endif
}
