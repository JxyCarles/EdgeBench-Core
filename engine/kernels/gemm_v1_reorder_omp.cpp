#include "eb/kernels.hpp"
#include <algorithm>

namespace eb {
void v1(const float* a,const float* b,float* c,std::size_t m,std::size_t n,std::size_t k) {
    #pragma omp parallel for schedule(static) if(m>=8)
    for(std::ptrdiff_t row=0;row<static_cast<std::ptrdiff_t>(m);++row) {
        const auto i=static_cast<std::size_t>(row);
        auto* out=c+i*n;
        std::fill_n(out,n,0.0f);
        for(std::size_t p=0;p<k;++p) {
            const float ai=a[i*k+p];
            const auto* rhs=b+p*n;
            for(std::size_t j=0;j<n;++j) out[j]+=ai*rhs[j];
        }
    }
}
}
