#include "eb/loader.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace eb {
namespace {
template<class U> U read(const std::byte* p) {
    static_assert(std::endian::native==std::endian::little);
    U out{};
    std::memcpy(&out,p,sizeof out);
    return out;
}
void check(bool condition,const char* message) {
    if(!condition) throw std::runtime_error(message);
}
}
ModelFile::ModelFile(const std::filesystem::path& path) {
    try {
#ifdef _WIN32
        file_=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        check(file_!=INVALID_HANDLE_VALUE,"Cannot open EBM file");
        LARGE_INTEGER length{};
        check(GetFileSizeEx(file_,&length) && length.QuadPart>0,"Cannot size EBM file");
        length_=static_cast<std::size_t>(length.QuadPart);
        mapping_=CreateFileMappingW(file_,nullptr,PAGE_READONLY,0,0,nullptr);
        check(mapping_!=nullptr,"Cannot create EBM map");
        data_=static_cast<const std::byte*>(MapViewOfFile(mapping_,FILE_MAP_READ,0,0,0));
#else
        const int fd=open(path.c_str(),O_RDONLY);
        check(fd>=0,"Cannot open EBM file");
        struct stat stats{};
        if(fstat(fd,&stats)!=0 || stats.st_size<=0) {
            close(fd);
            throw std::runtime_error("Cannot size EBM file");
        }
        length_=static_cast<std::size_t>(stats.st_size);
        void* mapped=mmap(nullptr,length_,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if(mapped!=MAP_FAILED) data_=static_cast<const std::byte*>(mapped);
#endif
        check(data_ && length_>=256 && std::memcmp(data_,"EBM1",4)==0,"Invalid EBM header");
        check(read<unsigned>(data_+4)==1 && read<unsigned>(data_+12)==32,"Unsupported EBM version or block size");
        quant_=read<unsigned>(data_+8);
        const auto count=read<unsigned>(data_+56);
        check(quant_<=2 && count && count<=(length_-256)/128,"Invalid EBM directory");
        std::size_t end=256+count*std::size_t{128};
        entries_.reserve(count);
        for(unsigned i=0;i<count;++i) {
            const auto* loc=data_+256+128*std::size_t{i};
            const auto* name=reinterpret_cast<const char*>(loc);
            const auto* terminator=static_cast<const char*>(std::memchr(name,0,64));
            check(terminator && terminator>name,"Invalid tensor name");
            Entry entry{{name,terminator},read<unsigned>(loc+64),read<unsigned>(loc+68),{},{}};
            check(entry.dims && entry.dims<=4 && entry.dtype<=2,"Invalid tensor rank or dtype");
            std::uint64_t elements=1;
            for(unsigned d=0;d<entry.dims;++d) {
                auto dim=read<std::uint64_t>(loc+72+8*d);
                check(dim && dim<=std::numeric_limits<std::uint64_t>::max()/elements,"Invalid tensor shape");
                entry.shape[d]=dim;
                elements*=dim;
            }
            const auto offset=read<std::uint64_t>(loc+104), size=read<std::uint64_t>(loc+112);
            check(offset%64==0 && offset>=end && offset<=length_ && size<=length_-offset,"Invalid tensor extents");
            if(entry.dtype==0) {
                check(size%4==0 && size/4==elements,"FP32 payload size mismatch");
            } else {
                const auto group_bytes=entry.dtype==1?36u:20u;
                check(entry.dims==2 && entry.shape[1]%32==0 && size%group_bytes==0
                      && size/group_bytes==elements/32 && entry.dtype==quant_,"Quantized payload size mismatch");
            }
            check(std::none_of(entries_.begin(),entries_.end(),[&](const Entry& e){return e.name==entry.name;}),"Duplicate tensor name");
            entry.bytes={data_+offset,static_cast<std::size_t>(size)};
            end=static_cast<std::size_t>(offset+size);
            entries_.push_back(entry);
        }
    } catch(...) {
        release();
        throw;
    }
}
void ModelFile::release() noexcept {
#ifdef _WIN32
    if(data_) UnmapViewOfFile(data_);
    if(mapping_) CloseHandle(mapping_);
    if(file_ && file_!=INVALID_HANDLE_VALUE) CloseHandle(file_);
#else
    if(data_) munmap(const_cast<std::byte*>(data_),length_);
#endif
}
ModelFile::~ModelFile() { release(); }
TensorView ModelFile::tensor(std::string_view name) const {
    const auto it=std::find_if(entries_.begin(),entries_.end(),[&](const Entry& e){return e.name==name;});
    check(it!=entries_.end(),"Tensor missing from EBM");
    return {it->name,it->dtype,{it->shape.data(),it->dims},it->bytes};
}
std::span<const float> TensorView::fp32() const {
    check(dtype==0,"Tensor is not FP32");
    return {reinterpret_cast<const float*>(bytes.data()),bytes.size()/sizeof(float)};
}
}
