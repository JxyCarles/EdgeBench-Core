#include "eb/kernels.hpp"
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#include <omp.h>
namespace eb::detail {
namespace {
float sum8(__m256 v) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes,v);
    float total=0;
    for(float x:lanes) total+=x;
    return total;
}
template<std::size_t Rows>
void tile(const float* a,const float* b,float* c,std::size_t n,std::size_t k) {
    std::size_t j=0;
    for(;j+16<=n;j+=16) {
        __m256 low[Rows],high[Rows];
        for(std::size_t r=0;r<Rows;++r) low[r]=high[r]=_mm256_setzero_ps();
        for(std::size_t p=0;p<k;++p) {
            const auto left=_mm256_loadu_ps(b+p*n+j),right=_mm256_loadu_ps(b+p*n+j+8);
            for(std::size_t r=0;r<Rows;++r) {
                const auto x=_mm256_set1_ps(a[r*k+p]);
                low[r]=_mm256_fmadd_ps(x,left,low[r]);
                high[r]=_mm256_fmadd_ps(x,right,high[r]);
            }
        }
        for(std::size_t r=0;r<Rows;++r) {
            _mm256_storeu_ps(c+r*n+j,low[r]);
            _mm256_storeu_ps(c+r*n+j+8,high[r]);
        }
    }
    for(;j<n;++j)
        for(std::size_t r=0;r<Rows;++r) {
            float total=0;
            for(std::size_t p=0;p<k;++p) total+=a[r*k+p]*b[p*n+j];
            c[r*n+j]=total;
        }
}
}
void avx_gemm(const float* a,const float* b,float* c,std::size_t m,std::size_t n,std::size_t k) {
    const auto groups=static_cast<std::ptrdiff_t>(m/4);
    #pragma omp parallel for schedule(static) if(m>=32)
    for(std::ptrdiff_t t=0;t<groups;++t) tile<4>(a+4*t*k,b,c+4*t*n,n,k);
    for(std::size_t i=m/4*4;i<m;++i) tile<1>(a+i*k,b,c+i*n,n,k);
}
float avx_group(const float* a,const std::byte* block,Quant mode) {
    __m256 acc=_mm256_setzero_ps();
    for(int i=0;i<32;i+=8) {
        auto bits=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(block+4+(mode==Quant::q8?i:i%16)));
        if(mode==Quant::q4) {
            if(i>=16) bits=_mm_srli_epi16(bits,4);
            bits=_mm_sub_epi8(_mm_and_si128(bits,_mm_set1_epi8(15)),_mm_set1_epi8(8));
        }
        const auto q=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bits));
        acc=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),q,acc);
    }
    return sum8(acc);
}
double avx_fma_peak(unsigned threads) {
    constexpr int loops=2'000'000, chains=8;
    float checksum=0;
    int participants=0;
    const auto start=std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(threads) reduction(+:checksum,participants)
    {
        ++participants;
        __m256 reg[chains];
        for(int j=0;j<chains;++j) reg[j]=_mm256_set1_ps(0.5f+0.08f*j+0.01f*omp_get_thread_num());
        const auto scale=_mm256_set1_ps(0.999995f),bias=_mm256_set1_ps(0.00001f);
        for(int i=0;i<loops;++i)
            for(int j=0;j<chains;++j) reg[j]=_mm256_fmadd_ps(reg[j],scale,bias);
        for(auto v:reg) checksum+=sum8(v);
    }
    volatile float sink=checksum;
    (void)sink;
    return (2.0*8*chains*loops*participants)/std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/1e9;
}
}
