#pragma once
#include "runtime.hpp"
namespace {
#ifdef FULL_QUERY
constexpr unsigned H=2048;
#else
constexpr unsigned H=128;
#endif
constexpr unsigned D=1024,N=64;
using Weights=std::array<__fp16,H*D>;
using Input=std::array<__fp16,D*N>;
using Output=std::array<__fp16,H*N>;
using Reference=std::vector<double>;
struct Fixture { Weights w; Input dense; std::array<double,H*N> original; };
static_assert(sizeof(Fixture)==2*H*D+2*D*N+8*H*N);

Reference reference(const Weights& w,const Input& x) {
    Reference r(H*N);
    for (unsigned j=0;j<H;++j)
        for (unsigned i=0;i<N;++i)
            for (unsigned k=0;k<D;++k)
                r[j*N+i]+=double(w[j*D+k])*double(x[k*N+i]);
    return r;
}

template<class T,class R>
bool compare(const char* name,const T& got,const R& expected,double tolerance) {
    require(got.size()==expected.size() && got.size()==H*N,@"output shape");
    double diff=0,norm=0,peak=0;
    for (unsigned i=0;i<expected.size();++i) {
        double d=double(got[i])-expected[i];
        require(std::isfinite(d),@"nonfinite result");
        peak=std::max(peak,std::abs(d));
        diff+=d*d;
        norm+=expected[i]*expected[i];
    }
    double error=std::sqrt(diff/norm);
    printf("E51 %s count=%zu rel_l2=%.9g max_abs=%.9g\n",name,expected.size(),error,peak);
    return norm>0 && error<=tolerance;
}

using Timestamp=std::chrono::steady_clock;
}
