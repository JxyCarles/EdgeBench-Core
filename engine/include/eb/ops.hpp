#pragma once
#include "eb/loader.hpp"
#include <span>

namespace eb {
void rms_norm(std::span<const float> x,std::span<const float> weight,float epsilon,std::span<float> out) noexcept;
void rotate(std::span<float> head,std::span<const float> cosine,std::span<const float> sine) noexcept;
void swiglu(std::span<float> gate,std::span<const float> up) noexcept;
void project(TensorView matrix,std::span<const float> input,std::span<float> output) noexcept;
void embedding(TensorView matrix,std::size_t token,std::span<float> output) noexcept;
#ifdef EB_BUILD_AVX2
namespace detail { float row_dot_avx2(const float* row,const float* input,std::size_t columns) noexcept; }
#endif
}
