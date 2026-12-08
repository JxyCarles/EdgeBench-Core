#include "eb/ops.hpp"
#include "eb/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace eb {
namespace {
float read_scale(const std::byte* p) noexcept {
    float value;
    std::memcpy(&value,p,sizeof value);
    return value;
}
int digit(const std::byte* block,unsigned index,unsigned dtype) noexcept {
    if(dtype==1) {
        std::int8_t q;
        std::memcpy(&q,block+4+index,1);
        return q;
    }
    return static_cast<int>((std::to_integer<unsigned>(block[4+index%16])>>(index>=16?4:0))&15)-8;
}
float row_dot(const float* row,const float* input,std::size_t columns) noexcept {
    float sum=0;
    for(std::size_t i=0;i<columns;++i) sum+=row[i]*input[i];
    return sum;
}
float quant_dot(const std::byte* row,const float* input,std::size_t blocks,unsigned dtype,bool simd) noexcept {
    const auto stride=dtype==1?36u:20u;
    float sum=0;
    for(std::size_t block=0;block<blocks;++block) {
        const auto* data=row+block*stride;
        const auto* x=input+block*32;
        float dot=0;
#ifdef EB_BUILD_AVX2
        if(simd) dot=detail::avx_group(x,data,static_cast<Quant>(dtype));
        else
#endif
        for(unsigned i=0;i<32;++i) dot+=x[i]*static_cast<float>(digit(data,i,dtype));
        sum+=dot*read_scale(data);
    }
    return sum;
}
}
void rms_norm(std::span<const float> x,std::span<const float> weight,float epsilon,std::span<float> out) noexcept {
    float squares=0;
    for(float v:x) squares+=v*v;
    const float inverse=1.0f/std::sqrt(squares/static_cast<float>(x.size())+epsilon);
    for(std::size_t i=0;i<x.size();++i) out[i]=x[i]*inverse*weight[i];
}
void rotate(std::span<float> head,std::span<const float> cosine,std::span<const float> sine) noexcept {
    const auto half=head.size()/2;
    for(std::size_t i=0;i<half;++i) {
        const float left=head[i],right=head[i+half];
        head[i]=left*cosine[i]-right*sine[i];
        head[i+half]=right*cosine[i]+left*sine[i];
    }
}
void swiglu(std::span<float> gate,std::span<const float> up) noexcept {
    for(std::size_t i=0;i<gate.size();++i) gate[i]=(gate[i]/(1.0f+std::exp(-gate[i])))*up[i];
}
void project(TensorView matrix,std::span<const float> input,std::span<float> output) noexcept {
    const auto columns=input.size();
    const auto rows=static_cast<std::ptrdiff_t>(output.size());
    const bool simd=avx2();
    if(matrix.dtype==0) {
        const auto* start=reinterpret_cast<const float*>(matrix.bytes.data());
        auto dot=row_dot;
#ifdef EB_BUILD_AVX2
        if(simd) dot=detail::row_dot_avx2;
#endif
        #pragma omp parallel for schedule(static) if(rows>=512)
        for(std::ptrdiff_t row=0;row<rows;++row)
            output[row]=dot(start+row*columns,input.data(),columns);
    } else {
        const auto blocks=columns/32, stride=blocks*(matrix.dtype==1?36u:20u);
        #pragma omp parallel for schedule(static) if(rows>=512)
        for(std::ptrdiff_t row=0;row<rows;++row)
            output[row]=quant_dot(matrix.bytes.data()+row*stride,input.data(),blocks,matrix.dtype,simd);
    }
}
void embedding(TensorView matrix,std::size_t token,std::span<float> output) noexcept {
    if(matrix.dtype==0) {
        std::memcpy(output.data(),matrix.bytes.data()+token*output.size_bytes(),output.size_bytes());
    } else {
        const std::size_t blocks=output.size()/32, stride=matrix.dtype==1?36u:20u;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* block=matrix.bytes.data()+(token*blocks+b)*stride;
            const auto scale=read_scale(block);
            for(unsigned j=0;j<32;++j) output[b*32+j]=scale*digit(block,j,matrix.dtype);
        }
    }
}
}
