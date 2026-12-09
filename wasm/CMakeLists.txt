cmake_minimum_required(VERSION 3.22)
project(EdgeBenchWeb LANGUAGES CXX)
if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "Use emcmake to configure the WASM target")
endif()
add_executable(edgebench wasm_bindings.cpp ../engine/kernels/gemm_v0_naive.cpp)
target_include_directories(edgebench PRIVATE ../engine/include)
target_compile_features(edgebench PRIVATE cxx_std_20)
target_compile_options(edgebench PRIVATE -O3 -msimd128 -pthread)
target_link_options(edgebench PRIVATE
  -O3 -msimd128 -pthread --no-entry
  "-sPTHREAD_POOL_SIZE=4" "-sPTHREAD_POOL_SIZE_STRICT=2" "-sEXIT_RUNTIME=0"
  "-sINITIAL_MEMORY=33554432" "-sSTACK_SIZE=1048576"
  "-sMODULARIZE=1" "-sEXPORT_ES6=1" "-sENVIRONMENT=web,worker"
  "-sEXPORTED_FUNCTIONS=_malloc,_free,_eb_scalar,_eb_simd_q8" "-sEXPORTED_RUNTIME_METHODS=HEAPU8")
set_target_properties(edgebench PROPERTIES
  SUFFIX ".mjs" RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/../frontend/public/wasm")
