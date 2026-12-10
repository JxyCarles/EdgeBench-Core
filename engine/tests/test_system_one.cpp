#include "eb/system_one.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <stdexcept>

void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
int main(int argc,char** argv) try {
    using namespace eb::s1;
    if(argc!=2) throw std::invalid_argument("Expected Q4 weights");
    omp_set_dynamic(0); omp_set_num_threads(4);
    const eb::ModelFile file(argv[1]);
    eb::Model model(file,32,eb::KvMode::fp16);
    Tokens prefix(15,1), first{6,7,8}, second{9,11,13};
    auto forward=[&](const Tokens& ids){
        std::span<const float> result;
        for(std::size_t i=0;i<ids.size();++i) result=model.step(ids[i],i+1==ids.size());
        return result;
    };
    forward(prefix);forward(first);model.rewind(prefix.size());
    auto reused=forward(second);
    std::vector<float> saved(reused.begin(),reused.end());
    model.reset();forward(prefix);
    const auto fresh=forward(second);
    float error=0;
    for(std::size_t j=0;j<fresh.size();++j) {
        check(std::isfinite(fresh[j]) && std::isfinite(saved[j]),"Nonfinite logits");
        error=std::max(error,std::abs(fresh[j]-saved[j]));
    }
    check(error<1e-5,"Rewind changed logits");
    try {model.rewind(32); throw std::runtime_error("Forward rewind accepted");}
    catch(const std::out_of_range&) {}
    const std::vector<double> z{0,std::log(4.)};
    check(std::abs(probabilities(z,2)[1]-2./3)<1e-12,"Temperature scaling failed");
    std::vector<Question> qs{{Kind::choice,{17,18},{first,second}},
                             {Kind::noul,{9,8},{second}}, {Kind::score,{21,22,23},{first}}};
    auto a=evaluate(model,prefix,{},qs,Calibration::cyclic,1,true);
    auto b=evaluate(model,prefix,{},qs,Calibration::cyclic,1,false);
    check(a.prefix_steps==15 && b.prefix_steps==60 && a.tail_steps==12,"Unexpected prefill work");
    for(std::size_t i=0;i<qs.size();++i) {
        const auto& p=a.answers[i].probabilities;
        check(p==b.answers[i].probabilities,"Reuse changed answer distribution");
        check(std::abs(std::accumulate(p.begin(),p.end(),0.)-1)<1e-12,"Normalization failed");
    }
    qs[0].tails.resize(1);
    auto n=evaluate(model,prefix,prefix,qs,Calibration::null_cal,1,true);
    for(const auto& ans:n.answers)
        for(double p:ans.probabilities) check(std::abs(p-1./ans.probabilities.size())<1e-12,"Null prior mismatch");
    std::cout<<"Cross-page rewind full-vocabulary max_abs_diff="<<error<<" vocab="<<fresh.size()<<'\n';
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
