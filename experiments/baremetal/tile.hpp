#pragma once
// Called from generated code with consecutive scratch lanes. Weights and
// biases are shared, while each lane owns its input vector and output row.
struct NoBias {};
static inline float add_bias(float x,NoBias,uint){return x;}
template<class Bias> static inline float add_bias(float x,Bias bias,uint i){return x+bias[i];}

#ifdef AIOS_ZMM
// One ZMM holds exactly the two partial sums of the AVX2 decode kernel.
// This function alone targets AVX-512F. All feedback still uses AVX2.
template<uint K,bool fp16,uint L,uint Rows,class Bias,bool Striped=false,uint Locality=0>
static __attribute__((noinline,target("avx512f"))) void matrix_block(
        const float* x,const unsigned short* w,float* y,Bias bias,uint row,const unsigned short* next=nullptr){
    constexpr size_t stride=promptStride/sizeof(float);
    __m512 a[L]={},b[L]={},c[L]={},d[L]={};
    static_assert(!Striped || (Rows==4 && !fp16));
    for(uint j=0;j<K;j+=16){
        if constexpr(Locality && L==6)
            __builtin_prefetch(next+2*j,0,Locality);
        auto group=w+(Striped?4*j:j);
        constexpr uint step=Striped?16:K;
        auto u=_mm256_loadu_si256((const __m256i*)(group));
        auto v=_mm256_loadu_si256((const __m256i*)(group+step));
        auto p=fp16?_mm512_cvtph_ps(u):_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u),16));
        auto q=fp16?_mm512_cvtph_ps(v):_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v),16));
        auto z=_mm256_loadu_si256((const __m256i*)(group+2*step));
        auto r=fp16?_mm512_cvtph_ps(z):_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(z),16));
        __m512 s={};
        if constexpr(Rows==4){
            auto h=_mm256_loadu_si256((const __m256i*)(group+3*step));
            s=fp16?_mm512_cvtph_ps(h):_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h),16));
        }
        for(uint l=0;l<L;l++){
            auto input=_mm512_loadu_ps(x+l*stride+j);
            // Keep one load in a register for the row group. No instruction emitted.
            asm("" : "+v"(input));
#ifdef AIOS_PROJECT_ASM
            if constexpr(Rows==4 && !fp16){
                // Four independent columns. Early clobbers keep the input
                // live through the last FMA, including the first iteration.
                asm("vfmadd231ps %[x],%[p],%[a]\n\t"
                    "vfmadd231ps %[x],%[q],%[b]\n\t"
                    "vfmadd231ps %[x],%[r],%[c]\n\t"
                    "vfmadd231ps %[x],%[s],%[d]"
                    :[a]"+&v"(a[l]),[b]"+&v"(b[l]),[c]"+&v"(c[l]),[d]"+&v"(d[l])
                    :[x]"v"(input),[p]"v"(p),[q]"v"(q),[r]"v"(r),[s]"v"(s));
                continue;
            }
#endif
            a[l]=_mm512_fmadd_ps(p,input,a[l]);
            b[l]=_mm512_fmadd_ps(q,input,b[l]);
            c[l]=_mm512_fmadd_ps(r,input,c[l]);
            if constexpr(Rows==4)d[l]=_mm512_fmadd_ps(s,input,d[l]);
        }
    }
    // Dynamic indexing here forced GCC 13 to spill every accumulator
    // before reading it back for the horizontal fold.
#ifdef AIOS_REGISTER_FOLD
#pragma GCC unroll 8
#endif
    for(uint l=0;l<L;l++){
#ifdef AIOS_REGISTER_FOLD
#pragma GCC unroll 4
#endif
        for(uint r=0;r<Rows;r++){
            auto z=r==3?d[l]:r==2?c[l]:(r?b[l]:a[l]);
            auto pair=_mm256_add_ps(_mm512_castps512_ps256(z),
                _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(z),1)));
            auto v=_mm_add_ps(_mm256_castps256_ps128(pair),_mm256_extractf128_ps(pair,1));
            auto s=_mm_add_ps(v,_mm_shuffle_ps(v,v,0xb1));
            float val=_mm_cvtss_f32(_mm_add_ss(s,_mm_movehl_ps(s,s)));
            y[l*stride+r]=add_bias(val,bias,row+r);
        }
    }
}

template<uint N,uint K,bool Striped,uint Distance>
static void panel_project(uint active,const unsigned char* src,const unsigned char* matrix,unsigned char* dst){
    static_assert(N%4==0 && K%16==0);
    constexpr size_t stride=promptStride/sizeof(float);
    constexpr uint panel=N<3072 || K>2048?2:4;
    auto x=reinterpret_cast<const float*>(src);
    auto w=reinterpret_cast<const unsigned short*>(matrix);
    auto y=reinterpret_cast<float*>(dst);
    parallel_rows<N>([&](uint row){
        if(row%(panel*4))return;
        uint t=0;
        auto visit=[&]<uint L>(){
            for(uint r=row;r<N && r<row+panel*4;r+=4){
                // Two successive six-position passes cover both halves
                // of the future group. Never form an out-of-range pointer.
                constexpr uint offset=4*panel*Distance;
                uint future=r+offset<N?r+offset:r;
                auto next=w+size_t(future)*K+((t/6)%2)*2*K;
                constexpr uint locality=Distance?(Striped?2:3):0;
                matrix_block<K,false,L,4,NoBias,Striped,locality>(
                    x+t*stride,w+size_t(r)*K,y+t*stride+r,{},r,next);
            }
            t+=L;
        };
        while(active-t>=6 && active-t!=8)visit.template operator()<6>();
        while(active-t>=4)visit.template operator()<4>();
        if(active-t>=2)visit.template operator()<2>();
        if(t<active)visit.template operator()<1>();
    });
}
#endif

template<uint N,uint K,bool fp16,uint requestedRows=3,uint panel=4,class Bias>
static __attribute__((noinline)) void project(uint active,const unsigned char* src,
        const unsigned char* matrix,unsigned char* dst,Bias bias){
    constexpr size_t stride=promptStride/sizeof(float);
    auto x=reinterpret_cast<const float*>(src);
    auto y=reinterpret_cast<float*>(dst);
    auto weights=reinterpret_cast<const unsigned short*>(matrix);
#ifdef AIOS_ZMM
#ifdef AIOS_BLOCK_3X8
    constexpr uint matrixRows=3;
#else
    constexpr uint matrixRows=requestedRows;
#endif
    static_assert(matrixRows==3 || matrixRows==4);
    if constexpr(N>=matrixRows){
        if(active>=8){
            constexpr uint groups=(N+matrixRows-1)/matrixRows;
            // Cycle through a small panel of rows while each set of
            // inputs is hot. Adjacent panels are owned by independent workers.
            static_assert(panel>0 && panel<=16);
            // A panel can be expensive even when fewer than 128 groups
            // remain. Apply the parallel threshold to physical output rows.
#ifdef AIOS_PANELS
            constexpr uint scale=groups<128 && N>=128?matrixRows:1;
#else
            constexpr uint scale=1;
#endif
            parallel_rows<groups*scale>([&](uint unit){
                if(unit%scale)return;
                uint group=unit/scale;
                if(group%panel)return;
                uint end=group+panel<groups?group+panel:groups;
                uint finish=end*matrixRows>N?N:end*matrixRows;
                uint t=0;
                auto visit=[&]<uint L>(){
                    uint row=group*matrixRows;
                    for(;row+matrixRows<=finish;row+=matrixRows)
                        matrix_block<K,fp16,L,matrixRows>(x+t*stride,weights+size_t(row)*K,y+t*stride+row,bias,row);
                    for(;row<finish;row++)for(uint i=t;i<t+L;i++){
                        auto v=dot<K,fp16>(x+i*stride,weights+size_t(row)*K);
                        y[i*stride+row]=add_bias(v,bias,row);
                    }
                    t+=L;
                };
                // Both shapes fit 24 accumulators. Split the last eight
                // positions as 4+4 instead of 6+2 for the wider row group.
                if constexpr(matrixRows==4){
                    while(t+6<=active && active-t!=8)visit.template operator()<6>();
                    if(t+4<=active)visit.template operator()<4>();
                }else{
                    while(t+8<=active)visit.template operator()<8>();
                }
                if(t+4<=active)visit.template operator()<4>();
                if(t+2<=active)visit.template operator()<2>();
                if(t<active)visit.template operator()<1>();
            });
            return;
        }
    }
#endif
    parallel_rows<N>([&](uint row){
        auto w=weights+size_t(row)*K;
        uint t=0;
#ifdef AIOS_AVX2
        // Keep both partial sums per lane, exactly as in the one-row dot.
        auto lanes=[&]<uint L>(){
            __m256 a[L]={},b[L]={};
            for(uint j=0;j<K;j+=16){
                for(uint h=0;h<16;h+=8){
                    auto p=_mm_loadu_si128((const __m128i*)(w+j+h));
                    auto v=fp16 ? _mm256_cvtph_ps(p) :
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(p),16));
                    for(uint l=0;l<L;l++){
                        auto& sum=h?b[l]:a[l];
                        sum=_mm256_fmadd_ps(v,_mm256_loadu_ps(x+(t+l)*stride+j+h),sum);
                    }
                }
            }
            for(uint l=0;l<L;l++){
                auto pair=_mm256_add_ps(a[l],b[l]);
                auto sum=_mm_add_ps(_mm256_castps256_ps128(pair),_mm256_extractf128_ps(pair,1));
                auto pairs=_mm_add_ps(sum,_mm_shuffle_ps(sum,sum,0xb1));
                float value=_mm_cvtss_f32(_mm_add_ss(pairs,_mm_movehl_ps(pairs,pairs)));
                y[(t+l)*stride+row]=add_bias(value,bias,row);
            }
        };
        for(;t+4<=active;t+=4)lanes.template operator()<4>();
        if(active-t==3){lanes.template operator()<3>();return;}
        if(active-t==2){lanes.template operator()<2>();return;}
#endif
        for(;t<active;t++){
            float value=dot<K,fp16>(x+t*stride,w);
            y[t*stride+row]=add_bias(value,bias,row);
        }
    });
}
