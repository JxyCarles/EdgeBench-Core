#include "eb/kv_cache.hpp"
#include "eb/model.hpp"
#include "eb/build.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
thread_local bool tracking=false;
thread_local std::size_t allocation_calls=0;
void* allocate(std::size_t n,std::size_t alignment=0) {
    if(tracking) ++allocation_calls;
    n=std::max<std::size_t>(n,1);
    if(!alignment) {
        if(auto p=std::malloc(n)) return p;
    } else {
#ifdef _WIN32
        if(auto p=_aligned_malloc(n,alignment)) return p;
#else
        if(auto p=std::aligned_alloc(alignment,((n-1)/alignment+1)*alignment)) return p;
#endif
    }
    throw std::bad_alloc();
}
void aligned_release(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}
void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n,std::align_val_t a) { return allocate(n,static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n,std::align_val_t a) { return allocate(n,static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p,std::size_t) noexcept { std::free(p); }
void operator delete[](void* p,std::size_t) noexcept { std::free(p); }
void operator delete(void* p,std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p,std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p,std::size_t,std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p,std::size_t,std::align_val_t) noexcept { aligned_release(p); }

namespace {
using Clock=std::chrono::steady_clock;
struct Allocations {
    Allocations() { allocation_calls=0; tracking=true; }
    ~Allocations() { tracking=false; }
};
constexpr std::array modes{eb::KvMode::fp32,eb::KvMode::fp16,eb::KvMode::int8};
constexpr std::array names{"fp32","fp16","int8"};
void require(bool condition,const char* msg) { if(!condition) throw std::runtime_error(msg); }
void test() {
    for(auto mode:modes) {
        eb::KvCache cache(2,18,2,4,mode);
        std::array<float,8> key{1,-2,3,-4,0,1,-2,3}, value{.5f,-.25f,1,-2,2,4,6,8};
        std::array<float,4> query{.1f,.2f,-.5f,2}, out{};
        std::array<float,18> scratch{};
        {
            Allocations scope;
            for(std::size_t p=0;p<18;++p) {
                cache.append(1,key,value);
                cache.append(0,key,key);
            }
            cache.attend(1,1,query,scratch,out);
        }
        require(allocation_calls==0,"KV hot path allocated");
        for(std::size_t i=0;i<4;++i)
            require(std::abs(out[i]-value[i+4])<.04f,"Cross-page attention output mismatch");
        try {
            cache.append(1,key,value);
            throw std::runtime_error("Capacity overflow accepted");
        } catch(const std::length_error&) {}
        require(cache.length(1)==18,"Capacity error changed cache position");
        {
            Allocations scope;
            for (unsigned pass=0;pass<12;++pass) {
                cache.truncate(15);
                for (unsigned p=15;p<18;++p) {
                    cache.append(0,key,key);
                    cache.append(1,key,value);
                }
                cache.attend(1,1,query,scratch,out);
            }
        }
        require(allocation_calls==0,"KV rewind/reappend allocated");
        cache.reset();
        value[4]=0;
        cache.append(1,key,value);
        cache.attend(1,1,query,scratch,out);
        require(out[0]==0 && cache.length(0)==0,"Reset retained stale values");
        key[0]=std::numeric_limits<float>::quiet_NaN();
        try {
            cache.append(1,key,value);
            throw std::runtime_error("Non-finite key accepted");
        } catch(const std::invalid_argument&) {}
        require(cache.length(1)==1,"Invalid input advanced cache");
    }
    std::cout<<"KV allocation, cross-page access, layer isolation, reset and rejection passed\n";
}
void quote(std::ostream& out,std::string_view text) {
    out<<'"';
    for(char c:text) { if(c=='"'||c=='\\') out<<'\\'; if(static_cast<unsigned char>(c)>=32) out<<c; }
    out<<'"';
}
void bench(const char* weights,const char* path,const char* timestamp,const char* cpu) {
    const eb::ModelFile model(weights);
    const auto cfg=eb::ModelConfig::from_file(model);
    constexpr std::size_t capacity=1024,repeats=25;
    const auto d=cfg.head_dim(),w=d*cfg.kv_heads;
    eb::Floats keys(capacity*w),values(keys.size()),scratch(capacity),query(d),result(d),reference(d);
    std::mt19937 rng(73);
    for(auto* data:{&keys,&values,&query})
        for(auto& x:*data) x=static_cast<float>(rng()>>8)/8388608.0f-1.0f;
    std::ofstream out(path);
    require(static_cast<bool>(out),"Cannot write KV benchmark");
    out<<std::setprecision(10)<<"{\n  \"timestamp_utc\":";quote(out,timestamp);
    out<<",\n  \"git_commit\":";quote(out,EB_COMMIT);
    out<<",\n  \"host_cpu_model\":";quote(out,cpu);
    out<<",\n  \"compiler_or_runtime_version\":";quote(out,EB_COMPILER);
    out<<",\n  \"build_flags\":";quote(out,EB_FLAGS);
    out<<",\n  \"layers\":"<<cfg.layers<<", \"kv_heads\":"<<cfg.kv_heads<<", \"head_dim\":"<<d
       <<", \"seq_len\":"<<capacity<<", \"block_size\":"<<eb::KvCache::block_size
       <<", \"attention_repeats\":"<<repeats<<",\n  \"runs\":[";
    std::size_t fp32_bytes=0,fp16_bytes=0;
    for(std::size_t i=0;i<modes.size();++i) {
        eb::KvCache cache(cfg.layers,capacity,cfg.kv_heads,d,modes[i]);
        const auto push=[&](std::size_t tokens) {
            for(std::size_t pos=0;pos<tokens;++pos)
                for(std::size_t layer=0;layer<cfg.layers;++layer)
                    cache.append(layer,std::span(keys).subspan(pos*w,w),std::span(values).subspan(pos*w,w));
        };
        if(i==0) fp32_bytes=cache.reserved_bytes();
        if(i==1) fp16_bytes=cache.reserved_bytes();
        push(capacity-1);
        double append_us=0,attend_us=0;
        {
            Allocations scope;
            const auto start=Clock::now();
            for(std::size_t layer=0;layer<cfg.layers;++layer)
                cache.append(layer,std::span(keys).last(w),std::span(values).last(w));
            const auto appended=Clock::now();
            for(std::size_t j=0;j<repeats;++j) cache.attend(cfg.layers-1,j%cfg.kv_heads,query,scratch,result);
            const auto attended=Clock::now();
            append_us=std::chrono::duration<double,std::micro>(appended-start).count();
            attend_us=std::chrono::duration<double,std::micro>(attended-appended).count()/repeats;
        }
        require(allocation_calls==0,"Decode window allocated");
        require(cache.length(cfg.layers-1)==capacity,"Cache fill incomplete");
        if(i==0) reference=result;
        float error=0;
        for(std::size_t j=0;j<d;++j) error=std::max(error,std::abs(result[j]-reference[j]));
        const auto bytes=cache.reserved_bytes();
        if(i==2) {
            require(1.0-static_cast<double>(bytes)/fp32_bytes>=.70,"INT8 vs FP32 memory gate failed");
            require(1.0-static_cast<double>(bytes)/fp16_bytes>=.45,"INT8 vs FP16 memory gate failed");
            require(error<.02f,"INT8 attention difference too large");
        }
        if(i) out<<',';
        out<<"\n    {\"mode\":\""<<names[i]<<"\",\"payload_bytes\":"<<cache.payload_bytes()
           <<",\"pool_and_index_bytes\":"<<bytes<<",\"decode_cpp_allocations\":"<<allocation_calls
           <<",\"last_token_append_all_layers_us\":"<<append_us<<",\"mean_single_head_attention_us\":"<<attend_us
           <<",\"sample_max_abs_vs_fp32\":"<<error<<'}';
        std::cout<<names[i]<<": "<<bytes<<" bytes, allocations="<<allocation_calls<<", max_abs="<<error<<'\n';
    }
    out<<"\n  ]\n}\n";
    require(static_cast<bool>(out),"Failed writing KV benchmark");
}
}
int main(int argc,char** argv) try {
    if(argc==1) test();
    else if(argc==5) bench(argv[1],argv[2],argv[3],argv[4]);
    else return 2;
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
