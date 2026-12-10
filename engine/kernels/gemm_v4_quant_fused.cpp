#include "eb/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <stdexcept>

namespace eb {
namespace {
unsigned block_bytes(Quant mode) { return mode==Quant::q8?36:20; }
float scalar_group(const float* a,const std::byte* block,Quant mode) {
    float sum=0;
    for(int i=0;i<32;++i) {
        int q;
        if(mode==Quant::q8) {
            std::int8_t digit;
            std::memcpy(&digit,block+4+i,1);
            q=digit;
        } else {
            const int packed=std::to_integer<int>(block[4+(i%16)]);
            q=((packed >> (i<16?0:4)) & 15)-8;
        }
        sum+=a[i]*static_cast<float>(q);
    }
    return sum;
}
template<Quant mode>
float scalar_row(const float* input, const std::byte* row, std::size_t groups) {
    float total = 0;
    for (std::size_t g = 0; g < groups; ++g) {
        const auto* block = row + g * block_bytes(mode);
        float scale;
        std::memcpy(&scale, block, sizeof scale);
        total += scale * scalar_group(input + g * 32, block, mode);
    }
    return total;
}
}
detail::QuantRowDot detail::quant_row_dot(Quant mode) {
#ifdef EB_BUILD_AVX2
    if (avx2()) return mode == Quant::q8 ? row_dot_q8_avx2 : row_dot_q4_avx2;
#endif
    return mode == Quant::q8 ? scalar_row<Quant::q8> : scalar_row<Quant::q4>;
}
Packed pack(std::span<const float> weights,std::size_t n,std::size_t k,Quant mode) {
    if(!n || !k || weights.size()%n || weights.size()/n!=k || k%32)
        throw std::invalid_argument("Quantized weights require complete groups of 32");
    const auto stride=block_bytes(mode);
    Packed packed{mode,n,k,std::vector<std::byte>(weights.size()/32*stride)};
    for(std::size_t group=0;group<weights.size()/32;++group) {
        const auto* data=weights.data()+32*group;
        float maximum=0;
        for(int i=0;i<32;++i) maximum=std::max(maximum,std::abs(data[i]));
        const int bound=mode==Quant::q8?127:7;
        const float scale=maximum/static_cast<float>(bound);
        auto* block=packed.bytes.data()+group*stride;
        std::memcpy(block,&scale,4);
        const auto value=[&](int i) {
            if(scale==0) return 0;
            const float normalized=data[i]/scale;
            return static_cast<int>(std::copysign(std::floor(std::abs(normalized)+0.5f),normalized));
        };
        if(mode==Quant::q8) {
            for(int i=0;i<32;++i) {
                const auto q=static_cast<std::int8_t>(std::clamp(value(i),-127,127));
                std::memcpy(block+4+i,&q,1);
            }
        } else {
            for(int i=0;i<16;++i) {
                const int low=std::clamp(value(i),-8,7)+8;
                const int high=std::clamp(value(i+16),-8,7)+8;
                block[4+i]=static_cast<std::byte>(low | (high<<4));
            }
        }
    }
    return packed;
}
void v4(const float* a,const Packed& weights,float* c,std::size_t m) {
    const auto k=weights.columns,n=weights.rows;
    const auto groups=k/32;
    const auto stride=block_bytes(weights.mode);
    const auto dot = detail::quant_row_dot(weights.mode);
    const auto row_bytes = groups * stride;
    if (m == 1) {
        #pragma omp parallel for schedule(static) if(n>=512)
        for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(n); ++j)
            c[j] = dot(a, weights.bytes.data() + j * row_bytes, groups);
        return;
    }
    #pragma omp parallel for schedule(static) if(n>=512 && m>=8)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(m); ++i)
        for (std::size_t j = 0; j < n; ++j)
            c[i*n+j] = dot(a+i*k, weights.bytes.data()+j*row_bytes, groups);
}
}
