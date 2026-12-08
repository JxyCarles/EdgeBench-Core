#include "eb/ops.hpp"
#include <immintrin.h>

namespace eb::detail {
float row_dot_avx2(const float* row,const float* input,std::size_t columns) noexcept {
    auto s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
    std::size_t i=0;
    for(;i+32<=columns;i+=32) {
        s0=_mm256_fmadd_ps(_mm256_loadu_ps(row+i),_mm256_loadu_ps(input+i),s0);
        s1=_mm256_fmadd_ps(_mm256_loadu_ps(row+i+8),_mm256_loadu_ps(input+i+8),s1);
        s2=_mm256_fmadd_ps(_mm256_loadu_ps(row+i+16),_mm256_loadu_ps(input+i+16),s2);
        s3=_mm256_fmadd_ps(_mm256_loadu_ps(row+i+24),_mm256_loadu_ps(input+i+24),s3);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes,_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
    float sum=0;
    for(float x:lanes) sum+=x;
    for(;i<columns;++i) sum+=row[i]*input[i];
    return sum;
}
}
