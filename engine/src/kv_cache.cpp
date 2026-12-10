#include "eb/kv_cache.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace eb {
namespace {
std::size_t multiply(std::size_t a,std::size_t b) {
    if(a && b>std::numeric_limits<std::size_t>::max()/a) throw std::length_error("KV size overflow");
    return a*b;
}
template<class T> T load(const std::byte* p) noexcept {
    T out;
    std::memcpy(&out,p,sizeof out);
    return out;
}
template<class T> void store(std::byte* p,T value) noexcept { std::memcpy(p,&value,sizeof value); }

std::uint16_t to_half(float value) noexcept {
    const auto bits=std::bit_cast<std::uint32_t>(value);
    const unsigned sign=(bits>>16)&0x8000u, mantissa=bits&0x7fffffu;
    const int exponent=static_cast<int>((bits>>23)&255)-127;
    if(exponent>15) return static_cast<std::uint16_t>(sign|0x7c00u|((exponent==128 && mantissa)?0x200u:0u));
    if(exponent < -25) return static_cast<std::uint16_t>(sign);
    const auto round_even=[](unsigned x,unsigned shift) {
        const unsigned half=1u<<(shift-1);
        return (x+half-1+((x>>shift)&1u))>>shift;
    };
    if(exponent < -14) return static_cast<std::uint16_t>(sign|round_even(mantissa|0x800000u,-exponent-1));
    return static_cast<std::uint16_t>(sign|(((exponent+15)<<10)+round_even(mantissa,13)));
}

float from_half(std::uint16_t value) noexcept {
    const unsigned mantissa=value&1023u, exponent=(value>>10)&31u;
    if(exponent==0) {
        const float number=std::ldexp(static_cast<float>(mantissa),-24);
        return (value&0x8000u)?-number:number;
    }
    const auto bits=(static_cast<std::uint32_t>(value&0x8000u)<<16)|
        ((exponent==31?255u:exponent+112u)<<23)|(mantissa<<13);
    return std::bit_cast<float>(bits);
}
}
KvCache::KvCache(std::size_t layers,std::size_t capacity,std::size_t heads,std::size_t head_dim,KvMode mode)
    :capacity_(capacity),heads_(heads),dim_(head_dim),pages_per_layer_(capacity/block_size+(capacity%block_size!=0)),
     stride_(mode==KvMode::int8?sizeof(float)+head_dim:multiply(head_dim,mode==KvMode::fp32?4:2)),
     page_bytes_(multiply(multiply(block_size*2,heads),stride_)),mode_(mode) {
    if(!layers || !capacity || !heads || !head_dim) throw std::invalid_argument("KV dimensions must be positive");
    if(mode==KvMode::int8 && head_dim>std::numeric_limits<std::size_t>::max()-sizeof(float))
        throw std::length_error("KV INT8 stride overflow");
    const auto page_count=multiply(layers,pages_per_layer_);
    pool_.resize(multiply(page_count,page_bytes_));
    pages_.resize(page_count, std::numeric_limits<std::size_t>::max());
    lengths_.resize(layers);
}
void KvCache::reset() noexcept {
    std::fill(lengths_.begin(),lengths_.end(),0);
}
void KvCache::truncate(std::size_t length) noexcept {
    for (auto& current : lengths_) current = std::min(current, length);
}
std::size_t KvCache::reserved_bytes() const noexcept {
    return pool_.capacity()+(pages_.capacity()+lengths_.capacity())*sizeof(std::size_t);
}
std::span<const std::byte> KvCache::record(std::size_t page,std::size_t pos,std::size_t head,bool value) const noexcept {
    return {pool_.data()+page*page_bytes_+(((pos%block_size)*heads_+head)*2+value)*stride_,stride_};
}
void KvCache::write(std::byte* output,std::span<const float> input) const noexcept {
    if(mode_==KvMode::fp32) {
        std::memcpy(output,input.data(),input.size_bytes());
    } else if(mode_==KvMode::fp16) {
        for(std::size_t i=0;i<dim_;++i) store(output+i*2,to_half(input[i]));
    } else {
        float peak=0;
        for(float x:input) peak=std::max(peak,std::abs(x));
        const float scale=peak/127.0f;
        store(output,scale);
        for(std::size_t i=0;i<dim_;++i) {
            const auto q=scale>0?static_cast<std::int8_t>(std::clamp(std::round(input[i]/scale),-127.0f,127.0f)):0;
            store(output+sizeof(float)+i,static_cast<std::int8_t>(q));
        }
    }
}
float KvCache::value_at(const std::byte* input,std::size_t i,float scale) const noexcept {
    if(mode_==KvMode::fp32) return load<float>(input+i*4);
    if(mode_==KvMode::fp16) return from_half(load<std::uint16_t>(input+i*2));
    return scale*load<std::int8_t>(input+sizeof(float)+i);
}
void KvCache::append(std::size_t layer,std::span<const float> key,std::span<const float> value) {
    if(layer>=lengths_.size() || key.size()!=heads_*dim_ || value.size()!=key.size())
        throw std::invalid_argument("Invalid KV append shape");
    const auto pos=lengths_[layer];
    if(pos>=capacity_) throw std::length_error("KV cache is full");
    const auto finite=[](float x) { return std::isfinite(x); };
    if(!std::ranges::all_of(key,finite) || !std::ranges::all_of(value,finite))
        throw std::invalid_argument("KV values must be finite");
    auto& page=pages_[layer*pages_per_layer_+pos/block_size];
    if(page==std::numeric_limits<std::size_t>::max()) page=allocated_++;
    for(std::size_t head=0;head<heads_;++head) {
        auto* k=pool_.data()+page*page_bytes_+((pos%block_size)*heads_+head)*2*stride_;
        write(k,key.subspan(head*dim_,dim_));
        write(k+stride_,value.subspan(head*dim_,dim_));
    }
    ++lengths_[layer];
}
void KvCache::attend(std::size_t layer,std::size_t head,std::span<const float> query,
                     std::span<float> scores,std::span<float> output) const {
    if(layer>=lengths_.size() || head>=heads_ || query.size()!=dim_ || output.size()!=dim_)
        throw std::invalid_argument("Invalid attention shape");
    const auto count=lengths_[layer];
    if(count==0 || scores.size()<count) throw std::invalid_argument("Empty KV cache or insufficient score scratch");
    const auto* pages=pages_.data()+layer*pages_per_layer_;
    const float inv=1.0f/std::sqrt(static_cast<float>(dim_));
    float maximum=-std::numeric_limits<float>::infinity();
    for(std::size_t pos=0;pos<count;++pos) {
        const auto item=record(pages[pos/block_size],pos,head,false);
        const float scale=mode_==KvMode::int8?load<float>(item.data()):1.0f;
        float dot=0;
        for(std::size_t j=0;j<dim_;++j) dot+=query[j]*value_at(item.data(),j,scale);
        scores[pos]=dot*inv;
        maximum=std::max(maximum,scores[pos]);
    }
    float sum=0;
    for(auto& s:scores.first(count)) { s=std::exp(s-maximum); sum+=s; }
    std::ranges::fill(output,0.0f);
    const float inv_sum=1.0f/sum;
    for(std::size_t pos=0;pos<count;++pos) {
        const auto item=record(pages[pos/block_size],pos,head,true);
        const float scale=mode_==KvMode::int8?load<float>(item.data()):1.0f;
        const float weight=scores[pos]*inv_sum;
        for(std::size_t j=0;j<dim_;++j) output[j]+=weight*value_at(item.data(),j,scale);
    }
}
}
