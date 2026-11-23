#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

namespace llm_opt {
void launch_fused_batch_d2d_copy(
    const void* src_pool,
    void* dst_pool,
    const int64_t* src_indices,
    const int64_t* dst_indices,
    int64_t row_bytes,
    int num_copies,
    cudaStream_t stream);
}  // namespace llm_opt

torch::Tensor fused_batch_d2d_copy_cuda(
    torch::Tensor src_pool,
    torch::Tensor dst_pool,
    torch::Tensor src_indices,
    torch::Tensor dst_indices) {
  TORCH_CHECK(src_pool.is_cuda() && dst_pool.is_cuda(), "Pools must be CUDA tensors");
  TORCH_CHECK(src_pool.is_contiguous() && dst_pool.is_contiguous(), "Pools must be contiguous");
  TORCH_CHECK(src_indices.is_cuda() && dst_indices.is_cuda(), "Indices must be CUDA tensors");
  TORCH_CHECK(src_indices.scalar_type() == torch::kInt64 && dst_indices.scalar_type() == torch::kInt64,
              "Indices must be int64");
  TORCH_CHECK(src_indices.numel() == dst_indices.numel(), "Index count mismatch");

  const int64_t row_bytes = src_pool[0].numel() * src_pool.element_size();
  const int num_copies = static_cast<int>(src_indices.numel());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  llm_opt::launch_fused_batch_d2d_copy(
      src_pool.data_ptr(),
      dst_pool.data_ptr(),
      src_indices.data_ptr<int64_t>(),
      dst_indices.data_ptr<int64_t>(),
      row_bytes,
      num_copies,
      stream);
  return dst_pool;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_batch_d2d_copy", &fused_batch_d2d_copy_cuda,
        "Single-launch 128-bit vectorized batch non-contiguous D2D block copy (CUDA)");
}
