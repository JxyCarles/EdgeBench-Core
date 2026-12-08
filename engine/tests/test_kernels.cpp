#include "eb/experiment.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <omp.h>

namespace {
void fp_checks(const eb::Floats& a,const eb::Floats& b,eb::Floats& ref,eb::Floats& got,
               std::size_t m,std::size_t n,std::size_t k) {
    eb::v0(a.data(),b.data(),ref.data(),m,n,k);
    for(std::size_t i=1;i<eb::fp_kernels.size();++i) {
        eb::fp_kernels[i](a.data(),b.data(),got.data(),m,n,k);
        const auto diff=eb::compare(ref,got).max_abs;
        std::cout<<" v"<<i<<" max_abs="<<diff;
        if(!(diff<1e-4)) throw std::runtime_error("FP32 error exceeded 1e-4");
    }
}
}
int main(int argc,char** argv) try {
    if(argc!=4) return 2;
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    std::cout<<std::setprecision(10);
    const std::filesystem::path invalid="bad-magic-test.ebm";
    {
        std::ofstream bad(invalid,std::ios::binary);
        bad<<std::string(256,'x');
    }
    bool rejected=false;
    try { eb::ModelFile bad(invalid); } catch(const std::runtime_error&) { rejected=true; }
    std::filesystem::remove(invalid);
    if(!rejected) throw std::runtime_error("Malformed EBM was accepted");
    std::cout<<"bad EBM rejected\n";
    {
        auto a=eb::inputs(5,13), b=eb::inputs(13,19);
        eb::Floats ref(5*19), got(5*19);
        std::cout<<"tail M=5 N=19 K=13";
        fp_checks(a,b,ref,got,5,19,13);
        std::cout<<'\n';
    }
    bool incomplete_group=false;
    try { (void)eb::pack(eb::inputs(1,31),1,31,eb::Quant::q4); }
    catch(const std::invalid_argument&) { incomplete_group=true; }
    if(!incomplete_group) throw std::runtime_error("Partial quantized group was accepted");
    eb::ModelFile fp(argv[1]),q8(argv[2]),q4(argv[3]);
    for(const auto* name:eb::names) for(const auto m:{1u,7u,128u}) {
        const auto w=fp.tensor(name);
        const auto n=static_cast<std::size_t>(w.shape[0]),k=static_cast<std::size_t>(w.shape[1]);
        const auto b=eb::transpose_weights(w.fp32(),n,k), a=eb::inputs(m,k);
        eb::Floats ref(m*n),got(m*n),repacked(m*n);
        std::cout<<name<<" M="<<m<<" N="<<n<<" K="<<k;
        fp_checks(a,b,ref,got,m,n,k);
        for(const auto q:{eb::Quant::q8,eb::Quant::q4}) {
            const auto saved=eb::load_blocks(q==eb::Quant::q8?q8:q4,name,q);
            const auto generated=eb::pack(w.fp32(),n,k,q);
            eb::v4(a.data(),saved,got.data(),m);
            eb::v4(a.data(),generated,repacked.data(),m);
            const auto cosine=eb::compare(ref,got).cosine;
            std::cout<<" Q"<<(q==eb::Quant::q8?8:4)<<" cosine="<<cosine;
            if(eb::compare(got,repacked).max_abs>=1e-4) throw std::runtime_error("Export and C++ packing diverge");
            if(!(cosine>(q==eb::Quant::q8?.995:.975))) throw std::runtime_error("Quantized error gate failed");
        }
        std::cout<<'\n';
    }
    std::cout<<"avx2_dispatch="<<eb::avx2()<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
