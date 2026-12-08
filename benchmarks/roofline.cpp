#include "eb/build.hpp"
#include "eb/experiment.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>

namespace {
using Clock=std::chrono::steady_clock;
template<class Run> double median(Run run,int repeat) {
    std::vector<double> times;
    for(int i=0;i<repeat;++i) times.push_back(run());
    std::sort(times.begin(),times.end());
    return times[times.size()/2-(times.size()%2==0)]/2+times[times.size()/2]/2;
}
double bandwidth(unsigned threads) {
    omp_set_num_threads(threads);
    constexpr std::size_t n=128ull*1024*1024/sizeof(float);
    eb::Floats a(n,0.0f),b(n,1.0f),c(n,2.0f);
    unsigned step=0;
    const auto ms=median([&] {
        const float scalar=1.7f+static_cast<float>(step++)*.1f;
        const auto start=Clock::now();
        #pragma omp parallel for schedule(static)
        for(std::ptrdiff_t i=0;i<static_cast<std::ptrdiff_t>(n);++i) a[i]=b[i]+scalar*c[i];
        const auto end=Clock::now();
        volatile float sink=a[n/2];
        (void)sink;
        return std::chrono::duration<double,std::milli>(end-start).count();
    },10);
    return (3.0*n*sizeof(float))/ms/1e6; // Effective bytes: 2 loads and 1 store; excludes write-allocate.
}
std::string quote(std::string_view input) {
    std::string out="\"";
    for(char c:input) {
        if(c=='"'||c=='\\') out+='\\';
        if(static_cast<unsigned char>(c)>=32) out+=c;
    }
    return out+'"';
}
void meta(std::ostream& out,const char* timestamp,const char* cpu) {
    out<<"{\n  \"timestamp_utc\":"<<quote(timestamp)
       <<",\n  \"git_commit\":"<<quote(EB_COMMIT)
       <<",\n  \"host_cpu_model\":"<<quote(cpu)
       <<",\n  \"compiler_or_runtime_version\":"<<quote(EB_COMPILER)
       <<",\n  \"build_flags\":"<<quote(EB_FLAGS)
       <<",\n  \"avx2_fma_dispatch\":"<<(eb::avx2()?"true":"false");
}
}
int main(int argc,char** argv) try {
    if(argc!=5) throw std::runtime_error("Usage: eb-bench WEIGHTS_DIR ARTIFACTS_DIR UTC_ISO CPU_MODEL");
    omp_set_dynamic(0);
    const std::filesystem::path weights=argv[1],out=argv[2];
    eb::ModelFile fp(weights/"smollm2-fp32.ebm"),q8(weights/"smollm2-q8.ebm"),q4(weights/"smollm2-q4.ebm");
    std::filesystem::create_directories(out);
    std::ofstream kernels(out/"kernels.json"),roof(out/"roofline.json");
    if(!kernels || !roof) throw std::runtime_error("Cannot open artifacts");
    kernels<<std::setprecision(10);
    roof<<std::setprecision(10);
    meta(kernels,argv[3],argv[4]);
    kernels<<",\n  \"timing\":\"7 iterations after 2 warmups, median wall time, packing excluded\",\n  \"runs\":[";
    meta(roof,argv[3],argv[4]);
    roof<<",\n  \"byte_model\":\"A + B + C compulsory tensor bytes; not DRAM hardware counters\",\n  \"flop_model\":\"2 * M * N * K equivalent FP32 FLOPs; unpack work excluded\",\n  \"stream_array_bytes\":"<<128ull*1024*1024<<",\n  \"ceilings\":[";
    bool first_ceiling=true;
    for(unsigned t:{1u,4u}) {
        const auto bw=bandwidth(t),peak=median([&]{return eb::fma_peak(t);},5);
        if(!first_ceiling) roof<<',';
        first_ceiling=false;
        roof<<"\n    {\"threads\":"<<t<<",\"stream_gb_s\":"<<bw<<",\"fma_gflops\":";
        if(peak>0) roof<<peak; else roof<<"null";
        roof<<'}';
        std::cout<<"Roofline "<<t<<"T: bandwidth="<<bw<<" GB/s, FMA="<<peak<<" GFLOP/s\n";
    }
    roof<<"\n  ],\n  \"points\":[";
    bool first=true;
    const auto append=[&](const char* name,unsigned threads,std::size_t m,std::size_t n,std::size_t k,const char* version,
                          std::size_t weights_bytes,double ms,double baseline,const eb::Accuracy& accuracy) {
        if(!first) { kernels<<','; roof<<','; }
        first=false;
        const auto flops=2.0*m*n*k, bytes=static_cast<double>(weights_bytes+(m*k+m*n)*sizeof(float));
        const auto fields=[&](std::ostream& stream) {
            stream<<"\n    {\"tensor\":"<<quote(name)<<",\"kernel\":"<<quote(version)
                  <<",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k
                  <<",\"phase\":"<<quote(m==1?"decode":"prefill")<<",\"threads\":"<<threads;
        };
        fields(kernels);
        kernels<<",\"median_ms\":"<<ms<<",\"speedup_vs_v0\":"<<baseline/ms
               <<",\"max_abs_diff\":"<<accuracy.max_abs<<",\"cosine_similarity\":"<<accuracy.cosine<<'}';
        fields(roof);
        roof<<",\"compulsory_bytes\":"<<bytes<<",\"arithmetic_intensity_estimate\":"<<flops/bytes
            <<",\"equivalent_gflops\":"<<flops/ms/1e6<<'}';
    };
    for(unsigned threads:{1u,4u}) {
        omp_set_num_threads(threads);
        for(const auto* name:eb::names) {
            const auto w=fp.tensor(name);
            const auto n=static_cast<std::size_t>(w.shape[0]),k=static_cast<std::size_t>(w.shape[1]);
            const auto b=eb::transpose_weights(w.fp32(),n,k);
            const auto block8=eb::load_blocks(q8,name,eb::Quant::q8);
            const auto block4=eb::load_blocks(q4,name,eb::Quant::q4);
            for(const auto m:{1u,128u}) {
                const auto a=eb::inputs(m,k);
                eb::Floats ref(m*n),got(m*n);
                eb::v0(a.data(),b.data(),ref.data(),m,n,k);
                const auto time=[&](auto run) {
                    run();run();
                    return median([&] {
                        const auto start=Clock::now();
                        run();
                        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                    },7);
                };
                double baseline=0;
                const char* labels[]{"v0","v1","v2","v3"};
                for(std::size_t i=0;i<eb::fp_kernels.size();++i) {
                    const auto elapsed=time([&]{eb::fp_kernels[i](a.data(),b.data(),got.data(),m,n,k);});
                    if(i==0) baseline=elapsed;
                    append(name,threads,m,n,k,labels[i],w.bytes.size(),elapsed,baseline,eb::compare(ref,got));
                }
                for(const auto* block:{&block8,&block4}) {
                    const auto elapsed=time([&]{eb::v4(a.data(),*block,got.data(),m);});
                    append(name,threads,m,n,k,block==&block8?"v4_q8":"v4_q4",block->bytes.size(),elapsed,baseline,eb::compare(ref,got));
                }
            }
        }
    }
    kernels<<"\n  ]\n}\n";
    roof<<"\n  ]\n}\n";
    if(!kernels || !roof) throw std::runtime_error("Failed writing artifacts");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
