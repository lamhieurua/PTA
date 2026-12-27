from setuptools import setup
import sys

try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext
    has_pybind11 = True
except ImportError:
    has_pybind11 = False

ext_modules = []

if has_pybind11:
    extra_compile_args = []
    extra_link_args = []

    if sys.platform == "win32":
        extra_compile_args = ["/O2", "/Oi", "/Ot", "/std:c++20", "/openmp", "/fp:fast"]
    else:
        extra_compile_args = ["-O3", "-std=c++20", "-fopenmp", "-ffast-math", "-mavx2"]
        extra_link_args = ["-fopenmp"]

    ext_modules = [
        Pybind11Extension(
            "bourdet_fast",
            sources=[
                "src/native/bindings/pybind_wrapper.cpp",
                "src/native/algorithms/bourdet_fast.cpp",
                "src/native/algorithms/stehfest_fast.cpp",
                "src/native/algorithms/lttb_fast.cpp",
            ],
            include_dirs=[
                "src/native/algorithms",
            ],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            cxx_std=20,
        ),
    ]

setup(
    name="pta_native_engine",
    version="3.5.0",
    author="BabyLeeSiniuchi",
    description="High-Performance C++20 / CUDA / SIMD Numerical Core for Petroleum Well Testing",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext} if has_pybind11 else {},
    zip_safe=False,
)
