#include "eb/kernels.hpp"
#if defined(EB_BUILD_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace eb {
bool avx2() {
#if defined(EB_BUILD_AVX2) && defined(_MSC_VER)
    static const bool supported=[] {
        int regs[4]{};
        __cpuid(regs,0);
        if(regs[0]<7) return false;
        __cpuidex(regs,1,0);
        constexpr int required=(1<<12)|(1<<27)|(1<<28);
        if((regs[2]&required)!=required || (_xgetbv(0)&6)!=6) return false;
        __cpuidex(regs,7,0);
        return (regs[1]&(1<<5))!=0;
    }();
    return supported;
#elif defined(EB_BUILD_AVX2)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}
void v3(const float* a,const float* b,float* c,std::size_t m,std::size_t n,std::size_t k) {
#ifdef EB_BUILD_AVX2
    if(avx2()) {
        detail::avx_gemm(a,b,c,m,n,k);
        return;
    }
#endif
    v2(a,b,c,m,n,k);
}
double fma_peak(unsigned threads) {
#ifdef EB_BUILD_AVX2
    if(avx2()) return detail::avx_fma_peak(threads);
#endif
    return 0;
}
}
