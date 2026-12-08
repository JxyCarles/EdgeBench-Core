#include "eb/kernels.hpp"
#include <algorithm>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
namespace eb {
void v2(const float* a,const float* b,float* c,std::size_t m,std::size_t n,std::size_t k) {
    constexpr std::size_t bm=32,bn=64,bk=64;
    std::fill_n(c,m*n,0.0f);
    #pragma omp parallel for schedule(static) if(m>=64)
    for(std::ptrdiff_t row=0;row<static_cast<std::ptrdiff_t>(m);row+=bm) {
        const auto ii=static_cast<std::size_t>(row);
        for(std::size_t jj=0;jj<n;jj+=bn)
            for(std::size_t pp=0;pp<k;pp+=bk)
                for(std::size_t i=ii;i<std::min(ii+bm,m);++i)
                    for(std::size_t p=pp;p<std::min(pp+bk,k);++p) {
#if defined(_M_X64) || defined(__x86_64__)
                        if(p+4<k) _mm_prefetch(reinterpret_cast<const char*>(b+(p+4)*n+jj),_MM_HINT_T0);
#endif
                        const float ai=a[i*k+p];
                        for(std::size_t j=jj;j<std::min(jj+bn,n);++j) c[i*n+j]+=ai*b[p*n+j];
                    }
    }
}
}
