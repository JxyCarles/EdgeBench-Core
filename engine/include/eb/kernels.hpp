#pragma once
#include "eb/tensor.hpp"
#include <cstddef>
#include <span>
#include <vector>

namespace eb {
enum class Quant { q8=1, q4=2 };
struct Packed {
    Quant mode;
    std::size_t rows, columns;
    std::vector<std::byte> bytes;
};
using Gemm = void (*)(const float* a, const float* b, float* c,
                     std::size_t m, std::size_t n, std::size_t k);
// A is [m,k], B is [k,n], C is [m,n], all row-major. Dimensions are positive.
void v0(const float*,const float*,float*,std::size_t,std::size_t,std::size_t);
void v1(const float*,const float*,float*,std::size_t,std::size_t,std::size_t);
void v2(const float*,const float*,float*,std::size_t,std::size_t,std::size_t);
void v3(const float*,const float*,float*,std::size_t,std::size_t,std::size_t);
bool avx2();
Packed pack(std::span<const float> weights, std::size_t rows, std::size_t columns, Quant);
Floats transpose_weights(std::span<const float> rows, std::size_t n, std::size_t k);
void v4(const float* a, const Packed&, float* c, std::size_t m);
double fma_peak(unsigned threads);
namespace detail {
using QuantRowDot = float (*)(const float*, const std::byte*, std::size_t);
QuantRowDot quant_row_dot(Quant mode);
#ifdef EB_BUILD_AVX2
void avx_gemm(const float*,const float*,float*,std::size_t,std::size_t,std::size_t);
float row_dot_q8_avx2(const float*, const std::byte*, std::size_t);
float row_dot_q4_avx2(const float*, const std::byte*, std::size_t);
double avx_fma_peak(unsigned);
#endif
}
}
