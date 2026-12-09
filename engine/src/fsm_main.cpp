#include "eb/build.hpp"
#include "eb/fsm_decoder.hpp"
#include "eb/model.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <stdexcept>

namespace {
using Clock=std::chrono::steady_clock;
double millis(Clock::duration elapsed) { return std::chrono::duration<double,std::milli>(elapsed).count(); }
unsigned number(std::string_view s) {
    unsigned n=0;
    const auto parsed=std::from_chars(s.data(),s.data()+s.size(),n);
    if(parsed.ptr!=s.data()+s.size() || parsed.ec!=std::errc{}) throw std::invalid_argument("Expected nonnegative integer");
    return n;
}
std::size_t top(std::span<const float> logits) {
    const auto best=std::ranges::max_element(logits);
    if(!std::isfinite(*best)) throw std::runtime_error("No finite logit");
    return static_cast<std::size_t>(best-logits.begin());
}
template<class T> void array(std::span<const T> values) {
    std::cout<<'[';
    for(std::size_t i=0;i<values.size();++i) {
        if(i) std::cout<<',';
        std::cout<<values[i];
    }
    std::cout<<']';
}
void generate(eb::Model& model,std::span<const unsigned> prompt,unsigned limit,unsigned eos,
              const eb::ToolGrammar& grammar,const eb::TokenMask* mask) {
    model.reset();
    eb::Floats masked(mask?model.config().vocab:0);
    std::vector<std::size_t> ids;
    std::vector<double> mask_us;
    ids.reserve(limit);
    mask_us.reserve(limit);
    auto state=grammar.start;
    const auto started=Clock::now();
    std::span<const float> raw;
    for(std::size_t i=0;i<prompt.size();++i) raw=model.step(prompt[i],i+1==prompt.size());
    const auto prefetched=Clock::now();
    const char* stop="budget";
    for(unsigned i=0;i<limit;++i) {
        if(mask) {
            const auto begin=Clock::now();
            mask->apply_logit_mask(state,raw,masked);
            mask_us.push_back(millis(Clock::now()-begin)*1000);
        }
        const auto id=top(mask?std::span<const float>(masked):raw);
        if(!mask && id==eos) { stop="eos";break; }
        ids.push_back(id);
        if(mask) {
            state=mask->advance(state,id);
            if(state==grammar.rejected) throw std::logic_error("Selected token was masked");
            if(grammar.complete(state)) { stop="schema";break; }
        }
        if(i+1<limit) raw=model.step(id);
    }
    std::cout<<"{\"mode\":\""<<(mask?"fsm":"bare")<<"\",\"stop\":\""<<stop
             <<"\",\"prefill_ms\":"<<millis(prefetched-started)<<",\"decode_ms\":"<<millis(Clock::now()-prefetched)
             <<",\"token_ids\":";
    array(std::span<const std::size_t>(ids));
    std::cout<<",\"mask_us\":";array(std::span<const double>(mask_us));std::cout<<"}\n";
}
void batch(const char* weight,const char* vocab_file,const char* prompts_file,unsigned eos) {
    const eb::ModelFile file(weight);
    const auto config=eb::ModelConfig::from_file(file);
    const auto vocab=eb::read_vocabulary(vocab_file);
    if(vocab.size()!=config.vocab || eos>=vocab.size() || !vocab[eos].empty())
        throw std::invalid_argument("Vocab does not match model or EOS is not special");
    std::ifstream in(prompts_file);
    if(!in) throw std::runtime_error("Cannot read prompt tokens");
    std::vector<std::vector<unsigned>> prompts;
    std::string line;
    std::size_t longest=0;
    while(std::getline(in,line)) {
        std::istringstream words(line);
        std::vector<unsigned> prompt;
        for(std::string s;words>>s;) prompt.push_back(number(s));
        if(prompt.empty()) throw std::invalid_argument("Empty prompt");
        longest=std::max(longest,prompt.size());
        prompts.push_back(std::move(prompt));
    }
    if(prompts.empty()) throw std::invalid_argument("No prompts");
    const eb::ToolGrammar grammar;
    const auto start=Clock::now();
    const eb::TokenMask mask(grammar,vocab);
    std::cout<<"{\"index_ms\":"<<millis(Clock::now()-start)<<",\"dfa_states\":"<<grammar.state_count()
             <<",\"token_budget\":"<<eb::max_json_tokens<<"}\n";
    eb::Model model(file,longest+eb::max_json_tokens,eb::KvMode::fp32);
    for(std::size_t i=0;i<prompts.size();++i) {
        // Alternate execution order so the FSM path does not always see warmed model pages.
        const bool constrained_first=(i%2)!=0;
        generate(model,prompts[i],eb::max_json_tokens,eos,grammar,constrained_first?&mask:nullptr);
        generate(model,prompts[i],eb::max_json_tokens,eos,grammar,constrained_first?nullptr:&mask);
        std::cout.flush();
    }
}
void decode_bench(const char* weight,unsigned tokens,unsigned repeats) {
    if(!tokens || !repeats || repeats>100) throw std::invalid_argument("Invalid decode test dimensions");
    const eb::ModelFile file(weight);
    eb::Model model(file,tokens,eb::KvMode::fp32);
    const auto run=[&] {
        model.reset();
        const auto started=Clock::now();
        for(unsigned i=0;i<tokens;++i) (void)model.step((i*104729ull+1)%model.config().vocab);
        return tokens/(millis(Clock::now()-started)/1000);
    };
    (void)run();
    std::vector<double> rates;
    for(unsigned i=0;i<repeats;++i) rates.push_back(run());
    array(std::span<const double>(rates));std::cout<<'\n';
}
}
int main(int argc,char** argv) try {
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    std::cout<<std::setprecision(10);
    const std::string_view command=argc>1?argv[1]:"";
    if(command=="build-info" && argc==2) std::cout<<EB_COMMIT<<'\n'<<EB_COMPILER<<'\n'<<EB_FLAGS<<'\n';
    else if(command=="batch" && argc==6) batch(argv[2],argv[3],argv[4],number(argv[5]));
    else if(command=="bench-decode" && argc==5) decode_bench(argv[2],number(argv[3]),number(argv[4]));
    else throw std::invalid_argument("Usage: eb-fsm batch WEIGHTS VOCAB PROMPTS EOS | bench-decode WEIGHTS TOKENS REPEATS");
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
