#include "eb/build.hpp"
#include "eb/system_one.hpp"
#include <algorithm>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>

namespace {
std::string word() {
    std::string s;
    if (!(std::cin>>s)) throw std::invalid_argument("Incomplete batch");
    return s;
}
unsigned number(unsigned limit) {
    auto s=word();
    unsigned n=0;
    const auto [end,error]=std::from_chars(s.data(),s.data()+s.size(),n);
    if (error!=std::errc{} || end!=s.data()+s.size() || n>limit)
        throw std::invalid_argument("Invalid batch integer");
    return n;
}
eb::s1::Tokens tokens(unsigned limit) {
    eb::s1::Tokens result(number(limit));
    for(auto& t:result) t=number(1000000);
    return result;
}
}
int main(int argc,char** argv) try {
    using namespace eb::s1;
    if(argc==2 && std::string_view(argv[1])=="build-info") {std::cout<<EB_COMMIT<<'\n';return 0;}
    if(argc!=2) throw std::invalid_argument("Usage: eb-systemone WEIGHTS < batch.txt");
    omp_set_dynamic(0); omp_set_num_threads(4);
    const auto calibration=word();
    Calibration mode;
    if(calibration=="raw") mode=Calibration::raw;
    else if(calibration=="null_cal") mode=Calibration::null_cal;
    else if(calibration=="cyclic") mode=Calibration::cyclic;
    else throw std::invalid_argument("Unknown calibration");
    double temp;
    if(!(std::cin>>temp)) throw std::invalid_argument("Expected temperature");
    const bool reuse=number(1)!=0;
    const auto prefix=tokens(8192), null_prefix=tokens(8192);
    std::vector<Question> qs;
    std::size_t longest=0;
    const auto count=number(128);
    for(unsigned i=0;i<count;++i) {
        Question q;
        const auto type=word();
        if(type=="choice") q.kind=Kind::choice;
        else if(type=="noul") q.kind=Kind::noul;
        else if(type=="score") q.kind=Kind::score;
        else throw std::invalid_argument("Unknown primitive");
        q.labels=tokens(10);
        const auto rotations=number(10);
        for(unsigned r=0;r<rotations;++r) {
            q.tails.push_back(tokens(8192));
            longest=std::max(longest,q.tails.back().size());
        }
        qs.push_back(std::move(q));
    }
    std::string extra;
    if(std::cin>>extra) throw std::invalid_argument("Trailing input");
    const eb::ModelFile file(argv[1]);
    eb::Model model(file,std::max(prefix.size(),null_prefix.size())+longest,eb::KvMode::fp16);
    const auto batch=evaluate(model,prefix,null_prefix,qs,mode,temp,reuse);
    std::cout<<std::setprecision(16)<<"{\"git_commit\":\""<<EB_COMMIT<<"\",\"latency_ms\":"<<batch.elapsed_ms
             <<",\"prefix_steps\":"<<batch.prefix_steps<<",\"question_tokens\":"<<batch.tail_steps<<",\"answers\":[";
    for(std::size_t i=0;i<qs.size();++i) {
        if(i) std::cout<<',';
        const auto& a=batch.answers[i];
        std::cout<<"{\"probabilities\":[";
        for(std::size_t j=0;j<a.probabilities.size();++j) {
            if(j) std::cout<<',';
            std::cout<<a.probabilities[j];
        }
        std::cout<<"],\"winner\":"<<a.winner<<",\"expected_score\":"<<a.expected_score
                 <<",\"latency_ms\":"<<a.latency_ms<<'}';
    }
    std::cout<<"]}\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
