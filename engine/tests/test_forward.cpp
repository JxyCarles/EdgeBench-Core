#include "eb/model.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <omp.h>
#include <stdexcept>

int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    eb::ModelFile file(argv[1]);
    eb::Model model(file,2,eb::KvMode::fp32);
    // Validate the state machine separately from the fixed Hugging Face prompts.
    try {
        (void)model.step(model.config().vocab);
        throw std::runtime_error("Invalid token was accepted");
    } catch(const std::invalid_argument&) {}
    if(model.position()!=0) throw std::runtime_error("Invalid token changed the model position");
    if(!model.step(1,false).empty()) throw std::runtime_error("Suppressed projection returned logits");
    const auto first=model.step(2);
    if(first.size()!=model.config().vocab || !std::ranges::all_of(first,[](float x){return std::isfinite(x);}))
        throw std::runtime_error("Invalid logits");
    const std::vector<float> expected(first.begin(),first.end());
    try {
        (void)model.step(1);
        throw std::runtime_error("Context overflow was accepted");
    } catch(const std::length_error&) {}
    model.reset();
    (void)model.step(1,false);
    if(!std::ranges::equal(expected,model.step(2))) throw std::runtime_error("Reset retained stale KV data");
    std::cout<<"Vocabulary bounds, context capacity, and deterministic reset passed\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
