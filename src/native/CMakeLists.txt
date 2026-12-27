cmake_minimum_required(VERSION 3.20)
project(pta_native_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 REQUIRED)
find_package(OpenMP)

add_library(bourdet_fast MODULE
    bindings/pybind_wrapper.cpp
    algorithms/bourdet_fast.cpp
    algorithms/stehfest_fast.cpp
    algorithms/lttb_fast.cpp
)

target_link_libraries(bourdet_fast PRIVATE pybind11::module)

if(OpenMP_CXX_FOUND)
    target_link_libraries(bourdet_fast PRIVATE OpenMP::OpenMP_CXX)
endif()

# Thiết lập cờ biên dịch tối ưu hóa SIMD & AVX2
if(MSVC)
    target_compile_options(bourdet_fast PRIVATE /O2 /Oi /Ot /openmp /fp:fast)
else()
    target_compile_options(bourdet_fast PRIVATE -O3 -fopenmp -ffast-math -mavx2)
endif()

set_target_properties(bourdet_fast PROPERTIES PREFIX "" SUFFIX "${PYTHON_MODULE_EXTENSION}")
