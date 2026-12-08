#include "eb/model.hpp"
#include "eb/build.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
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

std::size_t top(std::span<const float> logits) {
    return static_cast<std::size_t>(std::ranges::max_element(logits)-logits.begin());
}
void compare_cache(const eb::ModelFile& file,eb::KvMode mode,std::size_t steps,int prompt_end,int argc,char** argv) {
    const auto prompt=static_cast<std::size_t>(prompt_end-5);
    eb::Model baseline(file,prompt+steps-1,eb::KvMode::fp32);
    eb::Model candidate(file,prompt+steps-1,mode);
    std::span<const float> a,b;
    for(int i=5;i<prompt_end;++i) {
        const auto token=number(argv[i]);
        a=baseline.step(token,i==prompt_end-1);
        b=candidate.step(token,i==prompt_end-1);
    }
    std::size_t agreed=0,first=steps,fp32_token=0,candidate_token=0;
    float maximum=0,first_margin=0;
    for(int i=prompt_end;i<argc;++i) {
        const auto reference=number(argv[i]);
        if(reference>=baseline.config().vocab) throw std::invalid_argument("Reference token outside vocabulary");
        const auto best_a=top(a),best_b=top(b);
        for(std::size_t j=0;j<a.size();++j) maximum=std::max(maximum,std::abs(a[j]-b[j]));
        if(best_a==best_b) ++agreed;
        else if(first==steps) {
            first=static_cast<std::size_t>(i-prompt_end);
            fp32_token=best_a;candidate_token=best_b;
            first_margin=a[best_a]-a[best_b];
        }
        if(i+1<argc) { a=baseline.step(reference);b=candidate.step(reference); }
    }
    std::cout<<"{\"same_prefix_top1_agreements\":"<<agreed<<",\"max_abs_logit_delta\":"<<maximum
             <<",\"first_difference\":";
    if(first==steps) std::cout<<"null";
    else std::cout<<"{\"token_position\":"<<first+1<<",\"fp32_id\":"<<fp32_token
                  <<",\"candidate_id\":"<<candidate_token<<",\"fp32_logit_margin\":"<<first_margin<<'}';
    std::cout<<"}\n";
}
}
int main(int argc,char** argv) try {
    if(argc==2 && std::string_view(argv[1])=="build-info") {
        std::cout<<EB_COMMIT<<'\n'<<EB_COMPILER<<'\n'<<EB_FLAGS<<'\n';
        return 0;
    }
    const std::string_view command=argc>1?argv[1]:"";
    if(argc<6 || (command!="run" && command!="compare-kv"))
        throw std::invalid_argument("Usage: eb-run run WEIGHTS KV_MODE STEPS PROMPT_TOKEN [PROMPT_TOKEN ...]");
    const auto steps=number(argv[4]), n=static_cast<std::size_t>(argc-5);
    if(!steps || steps>std::numeric_limits<std::size_t>::max()-n) throw std::invalid_argument("Invalid generation length");
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    eb::ModelFile weights(argv[2]);
    if(command=="compare-kv") {
        if(steps>=n) throw std::invalid_argument("Expected prompt tokens followed by STEPS reference tokens");
        compare_cache(weights,mode(argv[3]),steps,argc-static_cast<int>(steps),argc,argv);
        return 0;
    }
    eb::Model model(weights,n+steps-1,mode(argv[3]));
    std::span<const float> logits;
    for(int i=5;i<argc;++i) logits=model.step(number(argv[i]),i==argc-1);
    std::cout<<"[";
    for(std::size_t i=0;i<steps;++i) {
        const auto token=top(logits);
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
