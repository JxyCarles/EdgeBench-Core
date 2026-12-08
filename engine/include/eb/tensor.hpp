#pragma once
#include <cstddef>
#include <limits>
#include <new>
#include <vector>

namespace eb {
template <typename T> struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() noexcept = default;
    template <class U> AlignedAllocator(const AlignedAllocator<U>&) noexcept {}
    T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_array_new_length{};
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64}));
    }
    void deallocate(T* p, std::size_t) noexcept { ::operator delete(p, std::align_val_t{64}); }
    template <class U> bool operator==(const AlignedAllocator<U>&) const noexcept { return true; }
};
using Floats = std::vector<float, AlignedAllocator<float>>;
}
