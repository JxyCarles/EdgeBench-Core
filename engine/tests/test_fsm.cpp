#include "eb/fsm_decoder.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() try {
    const eb::ToolGrammar grammar;
    const auto is_valid=[&](std::string_view text) { return grammar.complete(grammar.advance(grammar.start,text)); };
    const std::string head="{\"tool\":\"search_runbook\",\"reason\":\"";
    const std::string tail="\",\"confidence\":";
    for (auto text:{"{\"tool\": \"get_runtime_metrics\", \"reason\": \"live \\\\ metrics\", \"confidence\": 0.25}",
                    "{\"tool\":\"list_recent_diagnostics\",\"reason\":\"look up prior run\",\"confidence\":1.000}"})
        if(!is_valid(text)) throw std::runtime_error("Legal object did not reach terminal");
    for (auto confidence:{"1.1","-0.1","0.","0.1000","NaN","01","0} prose","0,\"tool\":\"search_runbook\""})
        if(is_valid(head+"usable"+tail+confidence+"}")) throw std::runtime_error("Bad confidence or extra keys accepted");
    if(is_valid(head+tail+"0}") || is_valid(head+std::string(73,'x')+tail+"0}") ||
       is_valid(head+"bad\\x"+tail+"0}") || is_valid(head+"a\nb"+tail+"0}") ||
       is_valid("{\"tool\":\"unknown\",\"reason\":\"x\",\"confidence\":0}"))
        throw std::runtime_error("Invalid tool or reason reached terminal");
    std::vector<std::string> pieces{"","{\"tool\":","freeform","\"search_runbook\""};
    for(int c=32;c<127;++c) pieces.emplace_back(1,static_cast<char>(c));
    const eb::TokenMask mask(grammar,pieces);
    std::vector<float> input(pieces.size(),1),result(pieces.size(),0);
    mask.apply_logit_mask(grammar.start,input,result);
    if(result[1]!=1 || !std::isinf(result[0]) || result[0]>=0 ||
       !std::isinf(result[2]) || result[2]>=0) throw std::runtime_error("Mask mismatch");
    if(mask.advance(mask.advance(grammar.start,1),3)!=grammar.advance(grammar.start,"{\"tool\":\"search_runbook\""))
        throw std::runtime_error("Multi-byte transition mismatch");
    const eb::ToolGrammar reverse(eb::SchemaOrder::reason_first);
    const std::string prefix=R"({"reason":"inspect the guide", "tool":)";
    const std::string suffix=R"("search_runbook","confidence":1})";
    if (!reverse.complete(reverse.advance(reverse.start,prefix+suffix)) || is_valid(prefix+suffix))
        throw std::runtime_error("Reason-first order mismatch");
    for (const auto& text : {prefix, prefix+R"("unknown","confidence":1})",
                             std::string(R"({"reason":"","tool":"search_runbook","confidence":1})"),
                             head+"valid"+tail+"0}", prefix+suffix+"extra"})
        if (reverse.complete(reverse.advance(reverse.start,text)))
            throw std::runtime_error("Invalid reason-first object accepted");
    pieces.push_back(prefix);
    pieces.push_back(suffix);
    const eb::TokenMask reverse_mask(reverse,pieces);
    const auto middle=reverse_mask.advance(reverse.start,pieces.size()-2);
    if (middle!=reverse.advance(reverse.start,prefix) ||
        !reverse.complete(reverse_mask.advance(middle,pieces.size()-1)) ||
        reverse_mask.advance(reverse.start,1)!=reverse.rejected)
        throw std::runtime_error("Reason-first multi-character token mismatch");
    std::cout<<"FSM valid/invalid branches and multi-character token masks passed\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
