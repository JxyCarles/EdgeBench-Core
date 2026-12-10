#include "eb/system_one.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace eb::s1 {
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
std::vector<double> probabilities(std::span<const double> logits, double temperature) {
    if (logits.empty() || !std::isfinite(temperature) || temperature<=0)
        throw std::invalid_argument("Expected finite positive temperature and nonempty logits");
    const double top=*std::ranges::max_element(logits);
    std::vector<double> p;
    double sum=0;
    for (double z : logits) {
        if (!std::isfinite(z)) throw std::invalid_argument("Nonfinite candidate logit");
        p.push_back(std::exp((z-top)/temperature));
        sum+=p.back();
    }
    for (auto& x : p) x/=sum;
    return p;
}
Batch evaluate(Model& model, const Tokens& prefix, const Tokens& null_prefix,
               const std::vector<Question>& questions, Calibration mode, double temperature, bool reuse) {
    const auto start=Clock::now();
    if (questions.empty() || (mode==Calibration::null_cal && null_prefix.empty()))
        throw std::invalid_argument("Missing questions or calibration prefix");
    Batch batch;
    std::vector<std::vector<double>> priors;
    auto prefill=[&](const Tokens& tokens) {
        model.reset();
        for (auto token : tokens) model.step(token,false);
        batch.prefix_steps+=tokens.size();
    };
    auto run=[&](const Question& q, const Tokens& tail) {
        if (tail.empty()) throw std::invalid_argument("Empty question suffix");
        std::span<const float> logits;
        for (std::size_t i=0;i<tail.size();++i) logits=model.step(tail[i],i+1==tail.size());
        batch.tail_steps+=tail.size();
        std::vector<double> selected;
        for (auto label:q.labels) {
            if (label>=logits.size()) throw std::invalid_argument("Candidate outside vocabulary");
            selected.push_back(logits[label]);
        }
        return selected;
    };
    std::vector<double> durations(questions.size());
    for (const auto& q : questions) {
        auto sorted=q.labels;
        std::ranges::sort(sorted);
        const auto count=sorted.size();
        const auto rotations=mode==Calibration::cyclic && q.kind==Kind::choice ? count : 1;
        if (count<2 || count>10 || (q.kind==Kind::noul && count!=2) ||
            q.tails.size()!=rotations || std::ranges::adjacent_find(sorted)!=sorted.end())
            throw std::invalid_argument("Invalid question labels or rotation count");
    }
    if (mode==Calibration::null_cal) {
        if (reuse) prefill(null_prefix);
        for (std::size_t i=0;i<questions.size();++i) {
            const auto t=Clock::now();
            if (reuse) model.rewind(null_prefix.size()); else prefill(null_prefix);
            priors.push_back(run(questions[i],questions[i].tails.front()));
            durations[i]=ms(t);
        }
    }
    if (reuse) prefill(prefix);
    for (std::size_t i=0;i<questions.size();++i) {
        const auto t=Clock::now();
        const auto& q=questions[i];
        std::vector<double> z(q.labels.size());
        for (std::size_t r=0;r<q.tails.size();++r) {
            if (reuse) model.rewind(prefix.size()); else prefill(prefix);
            const auto scores=run(q,q.tails[r]);
            for (std::size_t j=0;j<scores.size();++j)
                z[(r+j)%z.size()]+=scores[j]/q.tails.size();
        }
        if (mode==Calibration::null_cal)
            for (std::size_t j=0;j<z.size();++j) z[j]-=priors[i][j];
        auto p=probabilities(z,temperature);
        const auto winner=static_cast<std::size_t>(std::ranges::max_element(p)-p.begin());
        double expected=0;
        for (std::size_t j=0;j<p.size();++j) expected+=j*p[j];
        batch.answers.push_back({std::move(p),winner,expected,durations[i]+ms(t)});
    }
    batch.elapsed_ms=ms(start);
    return batch;
}
}
