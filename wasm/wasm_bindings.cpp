#include "eb/kernels.hpp"
#include <array>
#include <bit>
#include <cstring>
#include <pthread.h>
#include <wasm_simd128.h>

namespace {
struct Job {
    const float* input;
    const std::byte* matrix;
    float* output;
    std::size_t columns,first,last;
};
void* q8_rows(void* data) {
    const auto& job=*static_cast<const Job*>(data);
    const auto groups=job.columns/32;
    for(std::size_t row=job.first;row<job.last;++row) {
        float out=0;
        for(std::size_t n=0;n<groups;++n) {
            const auto* record=job.matrix+(row*groups+n)*36;
            const auto* x=job.input+n*32;
            float scale;
            std::memcpy(&scale,record,4);
            auto acc=wasm_f32x4_splat(0);
            for(int j=0;j<32;j+=8) {
                const auto low=wasm_v128_load64_zero(record+4+j);
                const auto q=wasm_i16x8_extend_low_i8x16(low);
                const auto a=wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q));
                const auto b=wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q));
                acc=wasm_f32x4_add(acc,wasm_f32x4_mul(a,wasm_v128_load(x+j)));
                acc=wasm_f32x4_add(acc,wasm_f32x4_mul(b,wasm_v128_load(x+j+4)));
            }
            out+=scale*(wasm_f32x4_extract_lane(acc,0)+wasm_f32x4_extract_lane(acc,1)+
                        wasm_f32x4_extract_lane(acc,2)+wasm_f32x4_extract_lane(acc,3));
        }
        job.output[row]=out;
    }
    return nullptr;
}
}
extern "C" {
void eb_scalar(const float* x,const float* matrix,float* result,unsigned rows,unsigned cols) {
    eb::v0(x,matrix,result,1,rows,cols);
}
int eb_simd_q8(const float* x,const std::byte* matrix,float* result,unsigned rows,unsigned cols,unsigned threads) {
    if(!rows || !cols || cols%32 || (threads!=1 && threads!=4) || rows<threads) return 0;
    std::array<Job,4> jobs{};
    std::array<pthread_t,3> workers{};
    for(unsigned i=0;i<threads;++i) jobs[i]={x,matrix,result,cols,rows*i/threads,rows*(i+1)/threads};
    unsigned created=0;
    for(unsigned i=1;i<threads;++i) {
        if(pthread_create(&workers[i-1],nullptr,q8_rows,&jobs[i])!=0) break;
        ++created;
    }
    q8_rows(&jobs[0]);
    for(unsigned i=0;i<created;++i) pthread_join(workers[i],nullptr);
    return created+1;
}
}
