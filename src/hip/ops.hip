#include "src/hip/ops.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <hip/hip_fp16.h>

namespace gufo::ext::ling3_air::hip {
namespace {

constexpr int kThreads = 256;

__global__ void KdaGateKernel(const float* pre, const float* bias, const float* a,
                              float* out, int channels, int head_dim,
                              float lower_bound) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= channels) {
    return;
  }
  const float scale = a[i / head_dim];
  out[i] = (1.0f / (1.0f + expf(-(pre[i] + bias[i]) * scale))) * lower_bound;
}

// KdaGateKernel for a chunk: `blockIdx.y` selects the row, so the per-channel bias and
// the per-head scale are indexed exactly as in the single-row kernel.
__global__ void KdaGateRowsKernel(const float* pre, const float* bias, const float* a,
                                  float* out, int channels, int head_dim,
                                  float lower_bound) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= channels) {
    return;
  }
  const int i = blockIdx.y * channels + j;
  const float scale = a[j / head_dim];
  out[i] = (1.0f / (1.0f + expf(-(pre[i] + bias[j]) * scale))) * lower_bound;
}

__global__ void SigmoidKernel(const float* x, float* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] = 1.0f / (1.0f + expf(-x[i]));
  }
}

__global__ void MulSigmoidKernel(float* out, const float* gate, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] *= 1.0f / (1.0f + expf(-gate[i]));
  }
}

__global__ void SplitQKernel(const float* q, float* q_nope, float* q_pe,
                             int heads, int nope, int rope) {
  const int head = blockIdx.x;
  const int d = threadIdx.x;
  if (head >= heads) {
    return;
  }
  const float* row = q + static_cast<std::size_t>(head) * (nope + rope);
  if (d < nope) {
    q_nope[static_cast<std::size_t>(head) * nope + d] = row[d];
  }
  if (d < rope) {
    q_pe[static_cast<std::size_t>(head) * rope + d] = row[nope + d];
  }
}

/// One block per (row, head) of the chunk: `blockIdx.x / heads` is the row.
__global__ void SplitQRowsKernel(const float* q, float* q_nope, float* q_pe, int heads,
                                 int nope, int rope, std::size_t q_stride) {
  const int block = blockIdx.x;
  const int head = block % heads;
  const int d = threadIdx.x;
  const float* row = q + static_cast<std::size_t>(block / heads) * q_stride +
                     static_cast<std::size_t>(head) * (nope + rope);
  const std::size_t slot = static_cast<std::size_t>(block) * nope;
  const std::size_t rope_slot = static_cast<std::size_t>(block) * rope;
  if (d < nope) {
    q_nope[slot + d] = row[d];
  }
  if (d < rope) {
    q_pe[rope_slot + d] = row[nope + d];
  }
}

__global__ void MlaAppendRowsKernel(const float* latent, std::size_t latent_stride,
                                    const float* k_pe, std::size_t k_pe_stride,
                                    float* cache, std::size_t position0,
                                    int latent_count, int rope) {
  const int row = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float* target = cache + (position0 + static_cast<std::size_t>(row)) *
                              static_cast<std::size_t>(latent_count + rope);
  const float* latent_row = latent + static_cast<std::size_t>(row) * latent_stride;
  const float* rope_row = k_pe + static_cast<std::size_t>(row) * k_pe_stride;
  if (i < latent_count) {
    target[i] = latent_row[i];
  }
  if (i < rope) {
    target[latent_count + i] = rope_row[i];
  }
}

__global__ void MlaAppendKernel(const float* latent, const float* k_pe,
                                float* cache, std::size_t position,
                                int latent_count, int rope) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float* row = cache + position * static_cast<std::size_t>(latent_count + rope);
  // fp32 on store: the reference's cache type made no difference to its output
  // (notes/correctness-investigation.md), and rounding here injected a relative
  // error into every later score instead.
  if (i < latent_count) {
    row[i] = latent[i];
  }
  if (i < rope) {
    row[latent_count + i] = k_pe[i];
  }
}

/// One element of one token's embedding row, shared by the per-row and batched gathers so the two
/// cannot drift: `type` 0 is F32, anything else Q8_0 (32-value blocks with an fp16 scale).
__device__ __forceinline__ float EmbeddingElement(const void* weights, int type, int cols,
                                                  int token, int i) {
  if (type == 0) {  // F32
    const auto* row = static_cast<const float*>(weights) +
                      static_cast<std::size_t>(token) * cols;
    return row[i];
  }
  // Q8_0: 32-value blocks with an fp16 scale.
  const int blocks_per_row = cols / 32;
  const auto* base = static_cast<const std::uint8_t*>(weights) +
                     static_cast<std::size_t>(token) * blocks_per_row * 34;
  const auto* block = reinterpret_cast<const std::uint8_t*>(base) + (i / 32) * 34;
  std::uint16_t scale_bits;
  std::memcpy(&scale_bits, block, sizeof(scale_bits));
  const __half scale = *reinterpret_cast<const __half*>(&scale_bits);
  const auto quant = static_cast<std::int8_t>(block[2 + (i % 32)]);
  return __half2float(scale) * static_cast<float>(quant);
}

__global__ void EmbeddingRowKernel(const void* weights, int type, int vocab,
                                   int cols, int token, float* out) {
  if (token < 0 || token >= vocab) {
    return;
  }
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cols) {
    return;
  }
  out[i] = EmbeddingElement(weights, type, cols, token, i);
}

/// One block row per token: a chunk's embeddings in one launch instead of one launch each (a
/// 3 381-row prompt was 3 381 launches of a 2 560-element gather).
__global__ void EmbeddingRowsKernel(const void* weights, int type, int vocab, int cols,
                                    const std::int32_t* tokens, float* out, int out_stride) {
  const int row = blockIdx.y;
  const int token = tokens[row];
  if (token < 0 || token >= vocab) {
    return;
  }
  float* target = out + static_cast<std::size_t>(row) * out_stride;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols;
       i += blockDim.x * gridDim.x) {
    target[i] = EmbeddingElement(weights, type, cols, token, i);
  }
}

__global__ void DequantizeQ8_0Kernel(const std::uint8_t* src, int blocks,
                                    float* dst) {
  const int block = blockIdx.x;
  const int i = threadIdx.x;
  if (block >= blocks) {
    return;
  }
  const std::uint8_t* base = src + static_cast<std::size_t>(block) * 34;
  std::uint16_t scale_bits;
  std::memcpy(&scale_bits, base, sizeof(scale_bits));
  const __half scale = *reinterpret_cast<const __half*>(&scale_bits);
  const auto quant = static_cast<std::int8_t>(base[2 + i]);
  dst[static_cast<std::size_t>(block) * 32 + i] =
      __half2float(scale) * static_cast<float>(quant);
}

/// Q4_0 blocks are 18 bytes: one fp16 scale, then 16 bytes whose low nibble is value `j`
/// and high nibble value `j + 16`, biased by 8. Block 42 (the MTP block) is Q4_0 in the
/// Q4_K_M file and is the only Q4_0 tensor, so reading its `attn_k_b`/`attn_v_b` as Q8_0
/// silently produced garbage absorb matrices and a draft that only echoed its input.
__global__ void DequantizeQ4_0Kernel(const std::uint8_t* src, int blocks, float* dst) {
  const int block = blockIdx.x;
  const int i = threadIdx.x;
  if (block >= blocks) {
    return;
  }
  const std::uint8_t* base = src + static_cast<std::size_t>(block) * 18;
  std::uint16_t scale_bits;
  std::memcpy(&scale_bits, base, sizeof(scale_bits));
  const __half scale = *reinterpret_cast<const __half*>(&scale_bits);
  const std::uint8_t packed = base[2 + (i & 15)];
  const int code = i < 16 ? (packed & 0x0F) : (packed >> 4);
  dst[static_cast<std::size_t>(block) * 32 + i] =
      __half2float(scale) * static_cast<float>(code - 8);
}

__global__ void ScaleCopyKernel(const float* x, float* y, float scale, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    y[i] = x[i] * scale;
  }
}

}  // namespace

void LaunchKdaGate(const float* pre, const float* bias, const float* a,
                   float* out, std::size_t channels, std::size_t head_dim,
                   float lower_bound, hipStream_t stream) {
  const int blocks = static_cast<int>((channels + kThreads - 1) / kThreads);
  KdaGateKernel<<<blocks, kThreads, 0, stream>>>(pre, bias, a, out,
                                                static_cast<int>(channels),
                                                static_cast<int>(head_dim),
                                                lower_bound);
}

void LaunchKdaGateRows(const float* pre, const float* bias, const float* a,
                       float* out, std::size_t rows, std::size_t channels,
                       std::size_t head_dim, float lower_bound, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>((channels + kThreads - 1) / kThreads),
                  static_cast<unsigned>(rows));
  KdaGateRowsKernel<<<grid, kThreads, 0, stream>>>(
      pre, bias, a, out, static_cast<int>(channels), static_cast<int>(head_dim),
      lower_bound);
}

void LaunchSigmoid(const float* x, float* out, std::size_t count,
                   hipStream_t stream) {
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  SigmoidKernel<<<blocks, kThreads, 0, stream>>>(x, out, static_cast<int>(count));
}

void LaunchMulSigmoid(float* out, const float* gate, std::size_t count,
                      hipStream_t stream) {
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  MulSigmoidKernel<<<blocks, kThreads, 0, stream>>>(out, gate,
                                                   static_cast<int>(count));
}

void LaunchSplitQ(const float* q, float* q_nope, float* q_pe, std::size_t heads,
                  std::size_t nope, std::size_t rope, hipStream_t stream) {
  SplitQKernel<<<static_cast<int>(heads), 192, 0, stream>>>(
      q, q_nope, q_pe, static_cast<int>(heads), static_cast<int>(nope),
      static_cast<int>(rope));
}

void LaunchMlaAppend(const float* latent, const float* k_pe, float* cache,
                     std::size_t position, std::size_t latent_count,
                     std::size_t rope, hipStream_t stream) {
  const int blocks = static_cast<int>((latent_count + kThreads - 1) / kThreads);
  MlaAppendKernel<<<blocks, kThreads, 0, stream>>>(
      latent, k_pe, cache, position, static_cast<int>(latent_count),
      static_cast<int>(rope));
}

void LaunchSplitQRows(const float* q, float* q_nope, float* q_pe, std::size_t rows,
                      std::size_t heads, std::size_t nope, std::size_t rope,
                      std::size_t q_stride, hipStream_t stream) {
  SplitQRowsKernel<<<static_cast<int>(rows * heads), 192, 0, stream>>>(
      q, q_nope, q_pe, static_cast<int>(heads), static_cast<int>(nope),
      static_cast<int>(rope), q_stride);
}

void LaunchMlaAppendRows(const float* latent, std::size_t latent_stride,
                         const float* k_pe, std::size_t k_pe_stride, float* cache,
                         std::size_t position0, std::size_t rows,
                         std::size_t latent_count, std::size_t rope,
                         hipStream_t stream) {
  const std::size_t count = latent_count > rope ? latent_count : rope;
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(rows));
  MlaAppendRowsKernel<<<grid, kThreads, 0, stream>>>(
      latent, latent_stride, k_pe, k_pe_stride, cache, position0,
      static_cast<int>(latent_count), static_cast<int>(rope));
}

void LaunchEmbeddingRow(const void* weights, int type, std::size_t vocab,
                        std::size_t cols, std::int32_t token, float* out,
                        hipStream_t stream) {
  const int blocks = static_cast<int>((cols + kThreads - 1) / kThreads);
  EmbeddingRowKernel<<<blocks, kThreads, 0, stream>>>(
      weights, type, static_cast<int>(vocab), static_cast<int>(cols),
      static_cast<int>(token), out);
}

void LaunchEmbeddingRows(const void* weights, int type, std::size_t vocab,
                         std::size_t cols, const std::int32_t* tokens, std::size_t rows,
                         float* out, std::size_t out_stride, hipStream_t stream) {
  if (rows == 0 || cols == 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned>((cols + kThreads - 1) / kThreads),
                  static_cast<unsigned>(rows));
  EmbeddingRowsKernel<<<grid, kThreads, 0, stream>>>(
      weights, type, static_cast<int>(vocab), static_cast<int>(cols), tokens, out,
      static_cast<int>(out_stride));
}

bool LaunchDequantize(const void* src, StorageType type, std::size_t count, float* dst,
                      hipStream_t stream) {
  if (type == kF32) {
    hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToDevice, stream);
    return true;
  }
  const int blocks = static_cast<int>(count / 32);
  if (type == kQ8_0) {
    DequantizeQ8_0Kernel<<<blocks, 32, 0, stream>>>(
        static_cast<const std::uint8_t*>(src), blocks, dst);
    return true;
  }
  if (type == kQ4_0) {
    DequantizeQ4_0Kernel<<<blocks, 32, 0, stream>>>(
        static_cast<const std::uint8_t*>(src), blocks, dst);
    return true;
  }
  return false;
}

void LaunchScaleCopy(const float* x, float* y, float scale, std::size_t count,
                     hipStream_t stream) {
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  ScaleCopyKernel<<<blocks, kThreads, 0, stream>>>(x, y, scale,
                                                  static_cast<int>(count));
}

}  // namespace gufo::ext::ling3_air::hip
