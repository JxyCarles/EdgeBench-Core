#include "eb/model.hpp"
#include "eb/build.hpp"
#include <algorithm>
#include <charconv>
#include <iostream>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <string_view>

namespace {
std::size_t number(std::string_view text) {
    std::size_t value=0;
    const auto parsed=std::from_chars(text.data(),text.data()+text.size(),value);
    if(parsed.ec!=std::errc{} || parsed.ptr!=text.data()+text.size()) throw std::invalid_argument("Expected unsigned integer");
    return value;
}
eb::KvMode mode(std::string_view text) {
    if(text=="fp32") return eb::KvMode::fp32;
    if(text=="fp16") return eb::KvMode::fp16;
    if(text=="int8") return eb::KvMode::int8;
    throw std::invalid_argument("KV mode must be fp32, fp16, or int8");
}
}
int main(int argc,char** argv) try {
    if(argc==2 && std::string_view(argv[1])=="build-info") {
        std::cout<<EB_COMMIT<<'\n'<<EB_COMPILER<<'\n'<<EB_FLAGS<<'\n';
        return 0;
    }
    if(argc<6 || std::string_view(argv[1])!="run")
        throw std::invalid_argument("Usage: eb-run run WEIGHTS KV_MODE STEPS PROMPT_TOKEN [PROMPT_TOKEN ...]");
    const auto steps=number(argv[4]), n=static_cast<std::size_t>(argc-5);
    if(!steps || steps>std::numeric_limits<std::size_t>::max()-n) throw std::invalid_argument("Invalid generation length");
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    eb::ModelFile weights(argv[2]);
    eb::Model model(weights,n+steps-1,mode(argv[3]));
    std::span<const float> logits;
    for(int i=5;i<argc;++i) logits=model.step(number(argv[i]),i==argc-1);
    std::cout<<"[";
    for(std::size_t i=0;i<steps;++i) {
        const auto token=std::ranges::max_element(logits)-logits.begin();
        if(i) std::cout<<',';
        std::cout<<token;
        if(i+1<steps) logits=model.step(static_cast<std::size_t>(token));
    }
    std::cout<<"]\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
