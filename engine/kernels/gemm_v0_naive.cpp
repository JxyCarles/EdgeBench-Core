#include "eb/kernels.hpp"

namespace eb {
void v0(const float* a,const float* b,float* c,std::size_t m,std::size_t n,std::size_t k) {
    for(std::size_t i=0;i<m;++i)
        for(std::size_t j=0;j<n;++j) {
            float sum=0;
            for(std::size_t p=0;p<k;++p) sum+=a[i*k+p]*b[p*n+j];
            c[i*n+j]=sum;
        }
}
Floats transpose_weights(std::span<const float> rows,std::size_t n,std::size_t k) {
    Floats result(k*n);
    for(std::size_t j=0;j<n;++j)
        for(std::size_t p=0;p<k;++p) result[p*n+j]=rows[j*k+p];
    return result;
}
}
