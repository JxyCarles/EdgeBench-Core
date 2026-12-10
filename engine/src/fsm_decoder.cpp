#include "eb/fsm_decoder.hpp"
#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace eb {
namespace {
unsigned octet(std::istream& in) {
    const auto ch=in.get();
    if(ch==std::char_traits<char>::eof()) throw std::runtime_error("Truncated vocabulary");
    return static_cast<unsigned>(ch);
}
unsigned u16(std::istream& in) {
    const auto low=octet(in);
    return low|(octet(in)<<8);
}
}
std::vector<std::string> read_vocabulary(const std::filesystem::path& path) {
    std::ifstream in(path,std::ios::binary);
    std::array<char,4> magic{};
    if(!in.read(magic.data(),4) || std::string_view(magic.data(),4)!="EBV1")
        throw std::runtime_error("Invalid vocabulary format");
    const auto count=u16(in);
    if(count==0) throw std::runtime_error("Empty vocabulary");
    std::vector<std::string> vocab(count);
    for(auto& piece:vocab) {
        const auto length=u16(in);
        if(length>512) throw std::runtime_error("Invalid token length");
        piece.resize(length);
        if(!in.read(piece.data(),length)) throw std::runtime_error("Truncated token");
    }
    if(in.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Trailing vocabulary bytes");
    return vocab;
}
ToolGrammar::State ToolGrammar::add_state() {
    const auto id=static_cast<State>(table_.size());
    table_.emplace_back().fill(rejected);
    return id;
}
ToolGrammar::State ToolGrammar::link(State state,unsigned char byte) {
    const auto existing=table_[state][byte];
    if(existing!=rejected) return existing;
    const auto next=add_state();
    table_[state][byte]=next;
    return next;
}
ToolGrammar::State ToolGrammar::literal(State state,std::string_view text) {
    for(unsigned char c:text) state=link(state,c);
    return state;
}
void ToolGrammar::optional_space(State state) {
    const auto next=add_state();
    table_[next]=table_[state];
    table_[state][' ']=next;
}
ToolGrammar::ToolGrammar(SchemaOrder order) {
    add_state();
    const auto tool_field=[&](State key) {
        const auto tool=literal(key,"\"tool\":");
        const auto text=link(tool,'"');
        const auto end=add_state();
        for(auto name:tool_names) table_[literal(text,name)]['"']=end;
        optional_space(tool);
        return end;
    };
    const auto reason_field=[&](State key) {
        const auto reason=literal(key,"\"reason\":");
        const auto reason_open=link(reason,'"');
        optional_space(reason);
        const auto reason_end=add_state();
        auto body=reason_open;
        for(unsigned length=0;length<reason_limit;++length) {
            const auto next=add_state(), escape=add_state();
            if(length!=0) table_[body]['"']=reason_end;
            table_[body]['\\']=escape;
            for(unsigned c=32;c<127;++c)
                if(c!='"' && c!='\\') table_[body][c]=next;
            for(unsigned char c:std::string_view("\"\\/bfnrt")) table_[escape][c]=next;
            body=next;
        }
        table_[body]['"']=reason_end;
        return reason_end;
    };
    const auto first=link(start,'{');
    const bool tool_first=order==SchemaOrder::tool_first;
    const auto comma=link(tool_first?tool_field(first):reason_field(first),',');
    const auto second_end=tool_first?reason_field(comma):tool_field(comma);
    optional_space(comma);
    const auto confidence_key=link(second_end,',');
    const auto confidence=literal(confidence_key,"\"confidence\":");
    optional_space(confidence_key);
    end_=add_state();
    for(unsigned char first:std::string_view("01")) {
        auto digit=link(confidence,first);
        table_[digit]['}']=end_;
        auto fractional=link(digit,'.');
        for(unsigned n=0;n<3;++n) {
            const auto next=add_state();
            for(unsigned c='0';c<=(first=='1'?'0':'9');++c) table_[fractional][c]=next;
            table_[next]['}']=end_;
            fractional=next;
        }
    }
    optional_space(confidence);
}
ToolGrammar::State ToolGrammar::advance(State state,std::string_view bytes) const noexcept {
    for(unsigned char c:bytes) {
        if(c>=128 || state>=table_.size()) return rejected;
        state=table_[state][c];
    }
    return state;
}
TokenMask::TokenMask(const ToolGrammar& grammar,std::span<const std::string> pieces)
    :vocab_(pieces.size()),allowed_(grammar.state_count()) {
    for(std::size_t state=0;state<allowed_.size();++state) {
        const auto current=static_cast<ToolGrammar::State>(state);
        if(grammar.complete(current)) continue;
        auto& choices=allowed_[state];
        for(std::size_t id=0;id<pieces.size();++id) {
            if(pieces[id].empty()) continue;
            const auto next=grammar.advance(current,pieces[id]);
            if(next!=ToolGrammar::rejected) choices.push_back({static_cast<std::uint32_t>(id),next});
        }
        if(choices.empty()) throw std::invalid_argument("Vocabulary cannot continue the tool grammar");
    }
}
void TokenMask::apply_logit_mask(ToolGrammar::State state,std::span<const float> logits,std::span<float> masked) const {
    if(logits.size()!=vocab_ || masked.size()!=vocab_ || logits.data()==masked.data())
        throw std::invalid_argument("Invalid or aliased mask buffers");
    const auto& edges=allowed_.at(state);
    if(edges.empty()) throw std::invalid_argument("Cannot sample a terminal state");
    std::ranges::fill(masked,-std::numeric_limits<float>::infinity());
    for(const auto& edge:edges) masked[edge.token]=logits[edge.token];
}
ToolGrammar::State TokenMask::advance(ToolGrammar::State state,std::size_t token) const {
    const auto& edges=allowed_.at(state);
    const auto entry=std::ranges::lower_bound(edges,token,{},&Edge::token);
    if(entry==edges.end() || entry->token!=token) return ToolGrammar::rejected;
    return entry->next;
}
}
