#pragma once
#include "eb/model.hpp"
#include <vector>

namespace eb::s1 {
using Tokens = std::vector<unsigned>;
enum class Kind { noul, choice, score };
enum class Calibration { raw, null_cal, cyclic };
struct Question {
    Kind kind;
    Tokens labels; // Token for each displayed slot; noul slots are [No, Yes].
    std::vector<Tokens> tails; // Rotation r displays canonical option (slot+r)%K.
};
struct Result {
    std::vector<double> probabilities;
    std::size_t winner;
    double expected_score, latency_ms;
};
struct Batch {
    std::vector<Result> answers;
    std::size_t prefix_steps=0, tail_steps=0;
    double elapsed_ms=0;
};
std::vector<double> probabilities(std::span<const double> logits, double temperature);
Batch evaluate(Model&, const Tokens& prefix, const Tokens& null_prefix,
               const std::vector<Question>&, Calibration, double temperature, bool reuse);
}
