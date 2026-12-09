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
    std::cout<<"FSM valid/invalid branches and multi-character token masks passed\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
