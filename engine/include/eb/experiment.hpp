#pragma once
#include "eb/kernels.hpp"
#include "eb/loader.hpp"
#include <array>
#include <cmath>
#include <random>
#include <stdexcept>

namespace eb {
inline constexpr std::array names={
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
    "model.layers.0.self_attn.q_proj.weight"
};
inline constexpr std::array fp_kernels={v0,v1,v2,v3};
inline Floats inputs(std::size_t m,std::size_t k) {
    std::mt19937 rng(42);
    Floats data(m*k);
    for(auto& x:data) x=static_cast<float>(rng()>>8)/8388608.0f-1.0f;
    return data;
}
struct Accuracy { double max_abs, cosine; };
inline Accuracy compare(std::span<const float> ref,std::span<const float> have) {
    if(ref.size()!=have.size()) throw std::invalid_argument("Result size differs");
    double diff=0,dot=0,a2=0,b2=0;
    for(std::size_t i=0;i<ref.size();++i) {
        const double a=ref[i],b=have[i];
        if(!std::isfinite(a)||!std::isfinite(b)) throw std::runtime_error("Non-finite kernel output");
        diff=std::max(diff,std::abs(a-b));
        dot+=a*b;
        a2+=a*a;
        b2+=b*b;
    }
    return {diff,a2*b2>0?dot/std::sqrt(a2*b2):(a2==b2?1.0:0.0)};
}
inline Packed load_blocks(ModelFile& file, std::string_view name,Quant q) {
    const auto t=file.tensor(name);
    if(t.shape.size()!=2 || t.dtype!=static_cast<unsigned>(q))
        throw std::runtime_error("Expected quantized weight matrix");
    return {q,static_cast<std::size_t>(t.shape[0]),static_cast<std::size_t>(t.shape[1]),{t.bytes.begin(),t.bytes.end()}};
}
}
