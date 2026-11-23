// Production CUDA C++ fused batch non-contiguous D2D block copy kernel.
// Eliminates O(N) cudaMemcpyAsync / PyTorch copy_ launches from scheduler loops
// by copying all N (src_idx[i] -> dst_idx[i]) slots in a SINGLE kernel launch
// with 128-bit (float4) vectorized global memory transactions.

#include <cuda_runtime.h>
#include <stdint.h>

namespace llm_opt {

__global__ void fused_batch_d2d_copy_vec4_kernel(
    const uint8_t* __restrict__ src_pool,
    uint8_t* __restrict__ dst_pool,
    const int64_t* __restrict__ src_indices,
    const int64_t* __restrict__ dst_indices,
    const int64_t row_bytes,
    const int num_copies) {
  const int copy_id = blockIdx.x;
  if (copy_id >= num_copies) return;

  const int64_t src_row = src_indices[copy_id];
  const int64_t dst_row = dst_indices[copy_id];

  const uint8_t* src_ptr = src_pool + src_row * row_bytes;
  uint8_t* dst_ptr = dst_pool + dst_row * row_bytes;

  // 128-bit vectorized path (16 bytes per thread per iteration)
  const int64_t num_vec4 = row_bytes >> 4;
  const float4* src_v4 = reinterpret_cast<const float4*>(src_ptr);
  float4* dst_v4 = reinterpret_cast<float4*>(dst_ptr);

  for (int64_t i = threadIdx.x; i < num_vec4; i += blockDim.x) {
    dst_v4[i] = src_v4[i];
  }

  // Tail bytes if row_bytes is not 16-byte aligned
  const int64_t tail_start = num_vec4 << 4;
  for (int64_t i = tail_start + threadIdx.x; i < row_bytes; i += blockDim.x) {
    dst_ptr[i] = src_ptr[i];
  }
}

void launch_fused_batch_d2d_copy(
    const void* src_pool,
    void* dst_pool,
    const int64_t* src_indices,
    const int64_t* dst_indices,
    int64_t row_bytes,
    int num_copies,
    cudaStream_t stream) {
  if (num_copies <= 0 || row_bytes <= 0) return;
  constexpr int kThreads = 256;
  dim3 grid(num_copies);
  dim3 block(kThreads);
  fused_batch_d2d_copy_vec4_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(src_pool),
      reinterpret_cast<uint8_t*>(dst_pool),
      src_indices,
      dst_indices,
      row_bytes,
      num_copies);
}

}  // namespace llm_opt
