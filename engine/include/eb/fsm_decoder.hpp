#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace eb {
inline constexpr std::array tool_names{"get_runtime_metrics","list_recent_diagnostics","search_runbook"};
inline constexpr unsigned reason_limit=72;
inline constexpr unsigned max_json_tokens=256;

std::vector<std::string> read_vocabulary(const std::filesystem::path& path);

enum class SchemaOrder { tool_first, reason_first };

class ToolGrammar {
public:
    using State=std::uint16_t;
    static constexpr State rejected=UINT16_MAX;
    static constexpr State start=0;
    explicit ToolGrammar(SchemaOrder order=SchemaOrder::tool_first);
    [[nodiscard]] State advance(State state,std::string_view bytes) const noexcept;
    [[nodiscard]] bool complete(State state) const noexcept { return state==end_; }
    [[nodiscard]] std::size_t state_count() const noexcept { return table_.size(); }
private:
    State add_state();
    State link(State from,unsigned char byte);
    State literal(State from,std::string_view text);
    void optional_space(State state);
    std::vector<std::array<State,128>> table_;
    State end_=rejected;
};

class TokenMask {
public:
    TokenMask(const ToolGrammar& grammar,std::span<const std::string> pieces);
    void apply_logit_mask(ToolGrammar::State state,std::span<const float> logits,std::span<float> masked) const;
    [[nodiscard]] ToolGrammar::State advance(ToolGrammar::State state,std::size_t token) const;
private:
    struct Edge { std::uint32_t token; ToolGrammar::State next; };
    std::size_t vocab_;
    std::vector<std::vector<Edge>> allowed_;
};
}
