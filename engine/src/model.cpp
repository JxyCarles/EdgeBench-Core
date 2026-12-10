#include "eb/model.hpp"
#include "eb/ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace eb {
namespace {
template<class T> T field(std::span<const std::byte> header,std::size_t off) {
    T out;
    std::memcpy(&out,header.data()+off,sizeof out);
    return out;
}
TensorView matrix(const ModelFile& file,std::string_view name,std::size_t rows,std::size_t columns) {
    auto view=file.tensor(name);
    if(view.shape.size()!=2 || view.shape[0]!=rows || view.shape[1]!=columns)
        throw std::invalid_argument("Incompatible matrix dimensions: "+std::string(name));
    return view;
}
std::span<const float> norm(const ModelFile& file,std::string_view name,std::size_t columns) {
    auto view=file.tensor(name);
    if(view.shape.size()!=1 || view.shape[0]!=columns)
        throw std::invalid_argument("Incompatible RMSNorm dimensions: "+std::string(name));
    return view.fp32();
}
std::size_t context_for(std::size_t capacity,const ModelConfig& config) {
    if(!capacity || capacity>config.max_context) throw std::invalid_argument("Context length outside model limits");
    return capacity;
}
}
ModelConfig ModelConfig::from_file(const ModelFile& model) {
    const auto h=model.header();
    ModelConfig c{field<std::uint32_t>(h,16),field<std::uint32_t>(h,20),field<std::uint32_t>(h,24),
                  field<std::uint32_t>(h,28),field<std::uint32_t>(h,32),field<std::uint32_t>(h,36),
                  field<std::uint32_t>(h,40),field<float>(h,48),field<float>(h,52),field<std::uint32_t>(h,44)!=0};
    if(!c.width || !c.hidden || !c.layers || !c.heads || !c.kv_heads || !c.vocab || !c.max_context ||
       c.width%c.heads || c.heads%c.kv_heads || c.head_dim()%2 ||
       !std::isfinite(c.theta) || !std::isfinite(c.epsilon) || c.theta<=0 || c.epsilon<=0)
        throw std::invalid_argument("Unsupported Llama dimensions or RoPE/RMSNorm parameters");
    return c;
}
Model::Model(const ModelFile& file,std::size_t capacity,KvMode mode)
    :config_(ModelConfig::from_file(file)),capacity_(context_for(capacity,config_)),
     kv_(config_.layers,capacity_,config_.kv_heads,config_.head_dim(),mode),
     embeddings_(matrix(file,"model.embed_tokens.weight",config_.vocab,config_.width)),
     vocabulary_(config_.tied?embeddings_:matrix(file,"lm_head.weight",config_.vocab,config_.width)),
     final_norm_(norm(file,"model.norm.weight",config_.width)),
     x_(config_.width),norm_(x_.size()),q_(x_.size()),k_(config_.kv_heads*config_.head_dim()),v_(k_.size()),
     attention_(x_.size()),residual_(x_.size()),gate_(config_.hidden),up_(gate_.size()),
     cos_(config_.head_dim()/2),sin_(cos_.size()),frequency_(cos_.size()),scores_(capacity_),logits_(config_.vocab) {
    for(std::size_t i=0;i<frequency_.size();++i)
        frequency_[i]=1.0f/std::pow(config_.theta,static_cast<float>(i)/frequency_.size());
    layers_.reserve(config_.layers);
    for(std::size_t layer=0;layer<config_.layers;++layer) {
        const auto prefix="model.layers."+std::to_string(layer)+".";
        layers_.push_back({norm(file,prefix+"input_layernorm.weight",x_.size()),
            norm(file,prefix+"post_attention_layernorm.weight",x_.size()),
            matrix(file,prefix+"self_attn.q_proj.weight",q_.size(),x_.size()),
            matrix(file,prefix+"self_attn.k_proj.weight",k_.size(),x_.size()),
            matrix(file,prefix+"self_attn.v_proj.weight",v_.size(),x_.size()),
            matrix(file,prefix+"self_attn.o_proj.weight",x_.size(),attention_.size()),
            matrix(file,prefix+"mlp.gate_proj.weight",gate_.size(),x_.size()),
            matrix(file,prefix+"mlp.up_proj.weight",up_.size(),x_.size()),
            matrix(file,prefix+"mlp.down_proj.weight",x_.size(),gate_.size())});
    }
}
void Model::reset() noexcept { position_=0;kv_.reset(); }
void Model::rewind(std::size_t position) {
    if (position > position_) throw std::out_of_range("Cannot rewind beyond current prefix");
    kv_.truncate(position);
    position_ = position;
}
std::span<const float> Model::step(std::size_t token,bool need_logits) {
    if(token>=config_.vocab) throw std::invalid_argument("Token outside vocabulary");
    if(position_>=capacity_) throw std::length_error("Model context is full");
    embedding(embeddings_,token,x_);
    for(std::size_t i=0;i<frequency_.size();++i) {
        const float angle=frequency_[i]*static_cast<float>(position_);
        cos_[i]=std::cos(angle);
        sin_[i]=std::sin(angle);
    }
    const auto d=config_.head_dim(), group=config_.heads/config_.kv_heads;
    for(std::size_t index=0;index<layers_.size();++index) {
        const auto& layer=layers_[index];
        rms_norm(x_,layer.attention_norm,config_.epsilon,norm_);
        project(layer.wq,norm_,q_);
        project(layer.wk,norm_,k_);
        project(layer.wv,norm_,v_);
        for(std::size_t h=0;h<config_.heads;++h) rotate(std::span(q_).subspan(h*d,d),cos_,sin_);
        for(std::size_t h=0;h<config_.kv_heads;++h) rotate(std::span(k_).subspan(h*d,d),cos_,sin_);
        kv_.append(index,k_,v_);
        for(std::size_t h=0;h<config_.heads;++h)
            kv_.attend(index,h/group,std::span(q_).subspan(h*d,d),scores_,std::span(attention_).subspan(h*d,d));
        project(layer.wo,attention_,residual_);
        for(std::size_t i=0;i<x_.size();++i) x_[i]+=residual_[i];
        rms_norm(x_,layer.ffn_norm,config_.epsilon,norm_);
        project(layer.gate,norm_,gate_);
        project(layer.up,norm_,up_);
        swiglu(gate_,up_);
        project(layer.down,gate_,residual_);
        for(std::size_t i=0;i<x_.size();++i) x_[i]+=residual_[i];
    }
    ++position_;
    if(!need_logits) return {};
    rms_norm(x_,final_norm_,config_.epsilon,norm_);
    project(vocabulary_,norm_,logits_);
    return logits_;
}
}
