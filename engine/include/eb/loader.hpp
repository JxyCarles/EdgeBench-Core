#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>
#include <array>

namespace eb {
struct TensorView {
    std::string_view name;
    unsigned dtype;
    std::span<const std::uint64_t> shape;
    std::span<const std::byte> bytes;
    std::span<const float> fp32() const;
};
class ModelFile {
public:
    explicit ModelFile(const std::filesystem::path&);
    ~ModelFile();
    ModelFile(const ModelFile&)=delete;
    ModelFile& operator=(const ModelFile&)=delete;
    TensorView tensor(std::string_view) const;
    [[nodiscard]] std::span<const std::byte> header() const noexcept { return {data_,256}; }
    [[nodiscard]] unsigned quant_mode() const noexcept { return quant_; }
private:
    void release() noexcept;
    const std::byte* data_{};
    std::size_t length_{};
    unsigned quant_{};
#ifdef _WIN32
    void* file_{};
    void* mapping_{};
#endif
    struct Entry {
        std::string_view name;
        unsigned dtype, dims;
        std::array<std::uint64_t,4> shape;
        std::span<const std::byte> bytes;
    };
    std::vector<Entry> entries_;
};
}
