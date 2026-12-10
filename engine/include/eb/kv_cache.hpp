#pragma once
#include "eb/tensor.hpp"
#include <cstddef>
#include <span>
#include <vector>

namespace eb {
enum class KvMode { fp32, fp16, int8 };

class KvCache {
public:
    static constexpr std::size_t block_size=16;
    KvCache(std::size_t layers,std::size_t capacity,std::size_t heads,std::size_t head_dim,KvMode mode);
    void reset() noexcept;
    void truncate(std::size_t length) noexcept;
    void append(std::size_t layer,std::span<const float> key,std::span<const float> value);
    void attend(std::size_t layer,std::size_t head,std::span<const float> query,
                std::span<float> scores,std::span<float> output) const;
    [[nodiscard]] std::size_t length(std::size_t layer) const { return lengths_.at(layer); }
    [[nodiscard]] std::size_t payload_bytes() const noexcept { return pool_.size(); }
    [[nodiscard]] std::size_t reserved_bytes() const noexcept;
private:
    std::span<const std::byte> record(std::size_t page,std::size_t pos,std::size_t head,bool value) const noexcept;
    void write(std::byte* output,std::span<const float> input) const noexcept;
    [[nodiscard]] float value_at(const std::byte* input,std::size_t i,float scale) const noexcept;
    std::size_t capacity_,heads_,dim_,pages_per_layer_,stride_,page_bytes_;
    KvMode mode_;
    std::vector<std::byte,AlignedAllocator<std::byte>> pool_;
    std::vector<std::size_t> pages_,lengths_;
    std::size_t allocated_=0;
};
}
