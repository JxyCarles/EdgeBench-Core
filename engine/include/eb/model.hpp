#pragma once
#include "eb/kv_cache.hpp"
#include "eb/loader.hpp"
#include <vector>

namespace eb {
struct ModelConfig {
    std::size_t width,hidden,layers,heads,kv_heads,vocab,max_context;
    float theta,epsilon;
    bool tied;
    [[nodiscard]] std::size_t head_dim() const noexcept { return width/heads; }
    static ModelConfig from_file(const ModelFile& model);
};
class Model {
public:
    Model(const ModelFile& weights,std::size_t capacity,KvMode mode);
    void reset() noexcept;
    void rewind(std::size_t position);
    std::span<const float> step(std::size_t token,bool need_logits=true);
    [[nodiscard]] std::size_t position() const noexcept { return position_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] std::size_t kv_reserved_bytes() const noexcept { return kv_.reserved_bytes(); }
private:
    struct Layer {
        std::span<const float> attention_norm,ffn_norm;
        TensorView wq,wk,wv,wo,gate,up,down;
    };
    ModelConfig config_;
    std::size_t capacity_,position_=0;
    KvCache kv_;
    TensorView embeddings_,vocabulary_;
    std::span<const float> final_norm_;
    std::vector<Layer> layers_;
    Floats x_,norm_,q_,k_,v_,attention_,residual_,gate_,up_,cos_,sin_,frequency_,scores_,logits_;
};
}
