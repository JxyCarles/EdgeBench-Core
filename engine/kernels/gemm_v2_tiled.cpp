#include "eb/kernels.hpp"
#include <algorithm>
namespace eb {
void v2(const float* a,const float* b,float* c,std::size_t m,std::size_t n,std::size_t k) {
    constexpr std::size_t bm=32,bn=64,bk=64;
    std::fill_n(c,m*n,0.0f);
    #pragma omp parallel for schedule(static) if(m>=64)
    for (std::ptrdiff_t row=0; row<static_cast<std::ptrdiff_t>(m); row+=bm) {
        const auto ii=static_cast<std::size_t>(row);
        const auto i_end=std::min(ii+bm,m);
        for (std::size_t jj=0; jj<n; jj+=bn) {
            const auto width=std::min(bn,n-jj);
            for (std::size_t pp=0; pp<k; pp+=bk) {
                const auto p_end=std::min(pp+bk,k);
                for (auto i=ii; i<i_end; ++i) {
                    auto* out=c+i*n+jj;
                    for (auto p=pp; p<p_end; ++p) {
                        const auto* rhs=b+p*n+jj;
                        const float ai=a[i*k+p];
                        if (width==bn) {
                            for (std::size_t j=0; j<bn; ++j) out[j]+=ai*rhs[j];
                        } else {
                            for (std::size_t j=0; j<width; ++j) out[j]+=ai*rhs[j];
                        }
                    }
                }
            }
        }
    }
}
}
