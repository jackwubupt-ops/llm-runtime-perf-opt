// Reference CUDA C++ fused per-token dynamic INT8 activation quantization kernel.
// Fuses abs-max warp/block reduction + scale computation + int8 clamp/round
// into a single HBM pass prior to INT8 GEMM (quant + FC pipeline).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace llm_opt {

__inline__ __device__ float warp_reduce_max(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
  }
  return val;
}

__global__ void fused_per_token_int8_quant_kernel(
    const half* __restrict__ x,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_scale,
    const int hidden_size) {
  const int token_id = blockIdx.x;
  const half* row_in = x + static_cast<int64_t>(token_id) * hidden_size;
  int8_t* row_out = out_q + static_cast<int64_t>(token_id) * hidden_size;

  // Pass 1: compute per-token absmax in registers
  float local_max = 0.0f;
  for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    local_max = fmaxf(local_max, fabsf(__half2float(row_in[i])));
  }

  local_max = warp_reduce_max(local_max);
  __shared__ float shared_max[32];
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  if (lane == 0) shared_max[warp_id] = local_max;
  __syncthreads();

  float block_max = 0.0f;
  if (warp_id == 0) {
    const int num_warps = (blockDim.x + 31) >> 5;
    block_max = (lane < num_warps) ? shared_max[lane] : 0.0f;
    block_max = warp_reduce_max(block_max);
    if (lane == 0) {
      shared_max[0] = fmaxf(block_max, 1e-6f) / 127.0f;
      out_scale[token_id] = shared_max[0];
    }
  }
  __syncthreads();

  // Pass 2: quantize and store int8 in one fused kernel
  const float inv_scale = 1.0f / shared_max[0];
  for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    float v = __half2float(row_in[i]) * inv_scale;
    int q = __float2int_rn(fminf(fmaxf(v, -128.0f), 127.0f));
    row_out[i] = static_cast<int8_t>(q);
  }
}

}  // namespace llm_opt
