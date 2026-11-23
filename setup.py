"""Optional PyTorch CUDA C++ extension build script (Linux / nvcc environments)."""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="llm_runtime_perf_opt_cuda",
    ext_modules=[
        CUDAExtension(
            name="llm_runtime_perf_opt_cuda",
            sources=[
                "src/fused_d2d/csrc/bindings.cpp",
                "src/fused_d2d/csrc/fused_d2d_copy.cu",
                "src/fused_d2d/csrc/fused_quant_linear.cu",
            ],
            extra_compile_args={"nvcc": ["-O3", "--use_fast_math"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
