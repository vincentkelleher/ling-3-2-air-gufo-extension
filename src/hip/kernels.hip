// Ling 3.2 Air HIP kernels.
//
// Layouts are GGUF/llama.cpp's: Q8_0 in 32-weight blocks (fp16 scale + int8),
// Q4_K and Q6_K in 256-weight super-blocks. The unpacking matches Gufo's host
// reference (src/core/quant/ggml_dequant.cpp), which tests/dot_test.cpp checks
// against `Dot()`; tests/operator_gpu_test.cpp checks these kernels against a
// host dot on the same bytes.
#include "src/hip/kernels.hpp"

// The measured gfx1151 fp16 fragment map and mma wrapper, at file scope as its own header
// asks: the dense fp16 tile GEMM below is the only consumer here.
#include "src/hip/wmma_f16.hip"

#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace gufo::ext::ling3_air::hip {
namespace {

/// Threads per block for the one-warp-per-row GEMVs and the small elementwise kernels.
constexpr int kThreads = 256;

#pragma pack(push, 1)
struct BlockQ8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};
struct BlockQ4K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
struct BlockQ4_0 {
  std::uint16_t d;
  std::uint8_t qs[16];
};
struct BlockQ5K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};
struct BlockQ6K {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  std::uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block layout");
static_assert(sizeof(BlockQ4K) == 144, "Q4_K block layout");
static_assert(sizeof(BlockQ6K) == 210, "Q6_K block layout");
static_assert(sizeof(BlockQ5K) == 176, "Q5_K block layout");
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block layout");

__device__ __forceinline__ float HalfToFloat(std::uint16_t bits) {
  const __half value = *reinterpret_cast<const __half*>(&bits);
  return __half2float(value);
}

/// Q4_K sub-block scale and minimum (Gufo host: GetQ4ScaleMin).
__device__ __forceinline__ void Q4ScaleMin(int index, const std::uint8_t* packed,
                                           float& scale, float& minimum) {
  if (index < 4) {
    scale = static_cast<float>(packed[index] & 0x3FU);
    minimum = static_cast<float>(packed[index + 4] & 0x3FU);
    return;
  }
  scale = static_cast<float>((packed[index + 4] & 0x0FU) |
                             ((packed[index - 4] >> 6U) << 4U));
  minimum = static_cast<float>((packed[index + 4] >> 4U) |
                               ((packed[index] >> 6U) << 4U));
}

__device__ __forceinline__ float Q4Value(const BlockQ4K& block, int index) {
  const int group = index / 32;
  const int pair = group / 2;
  const bool high = (group & 1) != 0;
  const int lane = index % 32;
  const std::uint8_t packed = block.qs[pair * 32 + lane];
  const float quant = static_cast<float>(high ? (packed >> 4U) : (packed & 0x0FU));
  float scale = 0.0f;
  float minimum = 0.0f;
  Q4ScaleMin(group, block.scales, scale, minimum);
  return HalfToFloat(block.d) * scale * quant - HalfToFloat(block.dmin) * minimum;
}

__device__ __forceinline__ int Q4Code(const BlockQ4K& block, int index) {
  const int group = index / 32;
  const int lane = index % 32;
  const std::uint8_t packed = block.qs[(group / 2) * 32 + lane];
  return (group & 1) ? (packed >> 4) : (packed & 0x0F);
}

__device__ __forceinline__ int Q6Code(const BlockQ6K& block, int index) {
  const int half = index / 128;
  const int within = index % 128;
  const int segment = within / 32;
  const int lane = within % 32;
  const int ql_base = half * 64;
  const std::uint8_t qh = block.qh[half * 32 + lane];
  std::uint8_t low = 0, high = 0;
  switch (segment) {
    case 0: low = block.ql[ql_base + lane] & 0x0F; high = qh & 0x03; break;
    case 1: low = block.ql[ql_base + 32 + lane] & 0x0F; high = (qh >> 2) & 0x03; break;
    case 2: low = block.ql[ql_base + lane] >> 4; high = (qh >> 4) & 0x03; break;
    default: low = block.ql[ql_base + 32 + lane] >> 4; high = (qh >> 6) & 0x03; break;
  }
  return static_cast<int>((high << 4) | low) - 32;
}

/// Q4_0: one fp16 scale per 32 values (which may be negative); a byte holds the
/// low nibble of value `j` and the high nibble of value `j + 16`.
__device__ __forceinline__ int Q4_0Code(const BlockQ4_0& block, int index) {
  const int byte = index & 15;
  const int nibble = (index < 16) ? (block.qs[byte] & 0x0F) : (block.qs[byte] >> 4);
  return nibble - 8;
}

__device__ __forceinline__ float Q5Value(const BlockQ5K& block, int index) {
  const int group = index / 64;
  const int within = index % 64;
  const int lane = within % 32;
  const bool low_half = within < 32;
  const std::uint8_t packed = block.qs[group * 32 + lane];
  const std::uint8_t quant4 = low_half ? (packed & 0x0FU) : (packed >> 4U);
  const std::uint8_t high = block.qh[lane];
  const int bit = 2 * group + (low_half ? 0 : 1);
  const float quant =
      static_cast<float>(quant4) + (((high >> bit) & 1U) ? 16.0f : 0.0f);
  const int scale_index = 2 * group + (low_half ? 0 : 1);
  float scale = 0.0f;
  float minimum = 0.0f;
  Q4ScaleMin(scale_index, block.scales, scale, minimum);
  return HalfToFloat(block.d) * scale * quant - HalfToFloat(block.dmin) * minimum;
}

__device__ __forceinline__ float Q6Value(const BlockQ6K& block, int index) {
  const int half = index / 128;
  const int within = index % 128;
  const int segment = within / 32;
  const int lane = within % 32;
  const int ql_base = half * 64;
  const std::uint8_t qh = block.qh[half * 32 + lane];

  std::uint8_t low = 0;
  std::uint8_t high = 0;
  switch (segment) {
    case 0:
      low = block.ql[ql_base + lane] & 0x0FU;
      high = qh & 0x03U;
      break;
    case 1:
      low = block.ql[ql_base + 32 + lane] & 0x0FU;
      high = (qh >> 2U) & 0x03U;
      break;
    case 2:
      low = block.ql[ql_base + lane] >> 4U;
      high = (qh >> 4U) & 0x03U;
      break;
    default:
      low = block.ql[ql_base + 32 + lane] >> 4U;
      high = (qh >> 6U) & 0x03U;
      break;
  }
  const int scale_index = half * 8 + lane / 16 + segment * 2;
  const float quant = static_cast<float>(static_cast<int>((high << 4U) | low) - 32);
  return HalfToFloat(block.d) * static_cast<float>(block.scales[scale_index]) * quant;
}


/// llama.cpp quantizes activations to Q8_K (one fp16 scale per 256 weights,
/// int8 values) before the K-quant dot products. Matching that rounding is what
/// closes the last logit error; see notes/engine-plan.md.
__device__ __forceinline__ void ActivationScale(const float* x, int count,
                                               float& scale) {
  float amax = 0.0f;
  for (int i = 0; i < count; ++i) {
    const float value = fabsf(x[i]);
    amax = value > amax ? value : amax;
  }
  scale = amax > 0.0f ? amax / 127.0f : 1.0f;
}

__device__ __forceinline__ float QuantizedActivation(float value, float scale) {
  const float quantized = rintf(value / scale);
  const float clipped = fminf(127.0f, fmaxf(-127.0f, quantized));
  return clipped * scale;
}

__device__ __forceinline__ int WarpSumInt(int value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down(value, offset);
  }
  return __shfl(value, 0);
}

__device__ __forceinline__ float WarpMax(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down(value, offset));
  }
  return __shfl(value, 0);
}

__device__ __forceinline__ float WarpSum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down(value, offset);
  }
  return value;
}

template <int TYPE>
__device__ __forceinline__ float DotRow(const std::uint8_t* row, const float* x,
                                        int cols) {
  if constexpr (TYPE == kF32) {
    const float* weights = reinterpret_cast<const float*>(row);
    float sum = 0.0f;
    for (int i = threadIdx.x % 32; i < cols; i += 32) {
      sum += weights[i] * x[i];
    }
    return WarpSum(sum);
  } else if constexpr (TYPE == kQ8_0) {
    const auto* blocks = reinterpret_cast<const BlockQ8_0*>(row);
    const int count = cols / 32;
    float sum = 0.0f;
    for (int b = threadIdx.x % 32; b < count; b += 32) {
      float scale = 1.0f;
      ActivationScale(x + b * 32, 32, scale);
      const float inverse = 1.0f / scale;
      int total = 0;
      for (int j = 0; j < 32; ++j) {
        int a = __float2int_rn(x[b * 32 + j] * inverse);
        a = a > 127 ? 127 : (a < -127 ? -127 : a);
        total += static_cast<int>(blocks[b].qs[j]) * a;
      }
      sum += HalfToFloat(blocks[b].d) * scale * static_cast<float>(total);
    }
    return WarpSum(sum);
  } else if constexpr (TYPE == kQ4_0) {
    const auto* blocks = reinterpret_cast<const BlockQ4_0*>(row);
    const int count = cols / 32;
    float sum = 0.0f;
    // Warp-per-row: stride by LANE, not by threadIdx, or every warp but the
    // first starts at a shifted block (that was the 0.386/0.000 bug).
    for (int b = threadIdx.x & 31; b < count; b += 32) {
      float scale = 1.0f;
      ActivationScale(x + b * 32, 32, scale);
      const float inverse = 1.0f / scale;
      int total = 0;
      for (int j = 0; j < 32; ++j) {
        int a = __float2int_rn(x[b * 32 + j] * inverse);
        a = a > 127 ? 127 : (a < -127 ? -127 : a);
        total += Q4_0Code(blocks[b], j) * a;
      }
      sum += HalfToFloat(blocks[b].d) * scale * static_cast<float>(total);
    }
    return WarpSum(sum);
  } else if constexpr (TYPE == kQ4K) {
    const auto* blocks = reinterpret_cast<const BlockQ4K*>(row);
    const int count = cols / 256;
    float sum = 0.0f;
    for (int b = threadIdx.x % 32; b < count; b += 32) {
      float scale = 1.0f;
      ActivationScale(x + b * 256, 256, scale);
      const float d = HalfToFloat(blocks[b].d);
      const float dmin = HalfToFloat(blocks[b].dmin);
      float inner = 0.0f;
      for (int g = 0; g < 8; ++g) {
        int sum_qa = 0;
        int sum_a = 0;
        const float inverse = 1.0f / scale;
        for (int i = 0; i < 32; ++i) {
          const int j = g * 32 + i;
          int a = __float2int_rn(x[b * 256 + j] * inverse);
          a = a > 127 ? 127 : (a < -127 ? -127 : a);
          sum_qa += Q4Code(blocks[b], j) * a;
          sum_a += a;
        }
        float sc = 0.0f;
        float m = 0.0f;
        Q4ScaleMin(g, blocks[b].scales, sc, m);
        inner += (d * sc * static_cast<float>(sum_qa) - dmin * m * static_cast<float>(sum_a)) * scale;
      }
      sum += inner;
    }
    return WarpSum(sum);
  } else if constexpr (TYPE == kQ5K) {
    const auto* blocks = reinterpret_cast<const BlockQ5K*>(row);
    const int count = cols / 256;
    float sum = 0.0f;
    for (int b = threadIdx.x % 32; b < count; b += 32) {
      float scale = 1.0f;
      ActivationScale(x + b * 256, 256, scale);
      float inner = 0.0f;
      for (int j = 0; j < 256; ++j) {
        inner += Q5Value(blocks[b], j) *
                 QuantizedActivation(x[b * 256 + j], scale);
      }
      sum += inner;
    }
    return WarpSum(sum);
  } else {
    const auto* blocks = reinterpret_cast<const BlockQ6K*>(row);
    const int count = cols / 256;
    float sum = 0.0f;
    for (int b = threadIdx.x % 32; b < count; b += 32) {
      float scale = 1.0f;
      ActivationScale(x + b * 256, 256, scale);
      const float inverse = 1.0f / scale;
      const float d = HalfToFloat(blocks[b].d);
      float inner = 0.0f;
      // Segment-major, matching tests/dot_vs_gufo_test.cpp's verified form: the
      // 16-element groups never straddle a segment, so the nibble and 2-bit
      // selection hoist out of the inner loop.
      for (int g = 0; g < 16; ++g) {
        const int half = g / 8;
        const int segment = (g % 8) / 2;
        const int lane_base = (g * 16) % 32;
        const std::uint8_t* ql = blocks[b].ql + half * 64 + (segment % 2) * 32;
        const int ql_shift = (segment / 2) * 4;
        const int qh_shift = segment * 2;
        int total = 0;
        for (int i = 0; i < 16; ++i) {
          const int j = g * 16 + i;
          const int lane = lane_base + i;
          const int low = (ql[lane] >> ql_shift) & 0x0F;
          const int high = (blocks[b].qh[half * 32 + lane] >> qh_shift) & 0x03;
          const int code = ((high << 4) | low) - 32;
          int a = __float2int_rn(x[b * 256 + j] * inverse);
          a = a > 127 ? 127 : (a < -127 ? -127 : a);
          total += code * a;
        }
        inner += d * static_cast<float>(blocks[b].scales[g]) * scale *
                 static_cast<float>(total);
      }
      sum += inner;
    }
    return WarpSum(sum);
  }
}

/// Quantises one activation vector once per token for the Q4_K dot: `scales` holds a
/// scale per 256-element block and `sums` the eight per-group integer sums that the
/// Q4_K formula needs. The values are identical to what DotRow<kQ4K> computes per row,
/// so results stay bit-identical while the work stops being repeated per row.
__global__ void QuantizeActivationKernel(const float* x, int cols, std::int8_t* q,
                                         float* scales, int* sums) {
  const int blocks = cols / 256;
  const int b = blockIdx.x;
  if (b >= blocks) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const float* source = x + static_cast<std::size_t>(b) * 256;
  float amax = 0.0f;
  for (int i = lane; i < 256; i += 32) {
    const float value = fabsf(source[i]);
    amax = value > amax ? value : amax;
  }
  amax = WarpMax(amax);
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  for (int i = lane; i < 256; i += 32) {
    int a = __float2int_rn(source[i] * inverse);
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    q[static_cast<std::size_t>(b) * 256 + i] = static_cast<std::int8_t>(a);
  }
  if (lane == 0) {
    scales[b] = scale;
  }
  // One lane per element of the group, reduced across the warp: the sums must cover
  // all 32 values, which is what the per-row dot accumulated.
  for (int g = 0; g < 8; ++g) {
    const int value =
        static_cast<int>(q[static_cast<std::size_t>(b) * 256 + g * 32 + lane]);
    const int total = WarpSumInt(value);
    if (lane == 0) {
      sums[b * 8 + g] = total;
    }
  }
}

/// Per-slot quantisation: every selected expert has its own activation, so the MoE's
/// down matmul needs one quantised vector per slot.
__global__ void QuantizeActivationBatchKernel(const float* x, int cols, std::int8_t* q,
                                              float* scales, int* sums) {
  const int blocks = cols / 256;
  const int b = blockIdx.x;
  const int slot = blockIdx.y;
  if (b >= blocks) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const float* source = x + static_cast<std::size_t>(slot) * cols + b * 256;
  std::int8_t* target = q + static_cast<std::size_t>(slot) * cols + b * 256;
  float amax = 0.0f;
  for (int i = lane; i < 256; i += 32) {
    const float value = fabsf(source[i]);
    amax = value > amax ? value : amax;
  }
  amax = WarpMax(amax);
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  for (int i = lane; i < 256; i += 32) {
    int a = __float2int_rn(source[i] * inverse);
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    target[i] = static_cast<std::int8_t>(a);
  }
  const std::size_t scale_index = static_cast<std::size_t>(slot) * blocks + b;
  if (lane == 0) {
    scales[scale_index] = scale;
  }
  for (int g = 0; g < 8; ++g) {
    const int value = static_cast<int>(target[g * 32 + lane]);
    const int total = WarpSumInt(value);
    if (lane == 0) {
      sums[scale_index * 8 + g] = total;
    }
  }
}

/// `QuantizeActivationBatchKernel` with `rintf(x / scale)` -- the division form
/// `QuantizedActivation` uses -- because a Q5_K matrix is the one storage whose per-row dot
/// rounds that way.
__global__ void QuantizeActivationBatchRintKernel(const float* x, int cols,
                                                  std::int8_t* q, float* scales) {
  const int blocks = cols / 256;
  const int b = blockIdx.x;
  const int slot = blockIdx.y;
  if (b >= blocks) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const float* source = x + static_cast<std::size_t>(slot) * cols + b * 256;
  std::int8_t* target = q + static_cast<std::size_t>(slot) * cols + b * 256;
  float amax = 0.0f;
  for (int i = lane; i < 256; i += 32) {
    amax = fmaxf(amax, fabsf(source[i]));
  }
  amax = WarpMax(amax);
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  for (int i = lane; i < 256; i += 32) {
    float a = rintf(source[i] / scale);
    a = a > 127.0f ? 127.0f : (a < -127.0f ? -127.0f : a);
    target[i] = static_cast<std::int8_t>(a);
  }
  if (lane == 0) {
    scales[static_cast<std::size_t>(slot) * blocks + b] = scale;
  }
}

/// Per-slot quantisation at Q8_0's granularity: one scale per 32 values, the
/// rounding `DotRow<kQ8_0>` uses, so the tiled Q8_0 expert GEMM reproduces the
/// per-row dot's activation quantisation instead of the 256-wide one.
__global__ void QuantizeActivation32BatchKernel(const float* x, int cols,
                                                std::int8_t* q, float* scales) {
  const int group = blockIdx.x;  // 32-value group
  const int slot = blockIdx.y;
  if (group >= cols / 32) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const float* source = x + static_cast<std::size_t>(slot) * cols + group * 32;
  float amax = 0.0f;
  for (int i = lane; i < 32; i += 32) {
    const float value = fabsf(source[i]);
    amax = value > amax ? value : amax;
  }
  amax = WarpMax(amax);
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  int a = __float2int_rn(source[lane] * inverse);
  a = a > 127 ? 127 : (a < -127 ? -127 : a);
  q[static_cast<std::size_t>(slot) * cols + group * 32 + lane] =
      static_cast<std::int8_t>(a);
  if (lane == 0) {
    scales[static_cast<std::size_t>(slot) * (cols / 32) + group] = scale;
  }
}

__device__ __forceinline__ float DotRowQ4KPre(const std::uint8_t* row,
                                              const std::int8_t* q,
                                              const float* scales, const int* sums,
                                              int cols, int blocks_per_slot);

/// Q4_K row dot with the (block, group) work items spread across the warp. A 2560-wide
/// row is 10 blocks, so the block-per-lane loop left 22 of 32 lanes idle and each active
/// lane ran 8 groups serially; here every lane takes two or three of the 80 items.
/// Four bytes at an address that is only guaranteed 4-byte aligned (a Q6_K block is 210 bytes,
/// so `ql`/`qh` of an odd block sits at a non-16-byte offset): the `memcpy` form compiles to one
/// `global_load_dword` and carries no alignment assumption.
__device__ __forceinline__ std::uint32_t LoadWord(const std::uint8_t* p) {
  std::uint32_t value = 0;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

__device__ __forceinline__ float DotRowQ4KPreWide(const std::uint8_t* row,
                                                  const std::int8_t* q,
                                                  const float* scales, const int* sums,
                                                  int cols) {
  const auto* blocks = reinterpret_cast<const BlockQ4K*>(row);
  const int count = cols / 256;
  const int items = count * 8;
  const int lane = threadIdx.x & 31;
  float local = 0.0f;
  for (int item = lane; item < items; item += 32) {
    const int b = item >> 3;
    const int g = item & 7;
    const float d = HalfToFloat(blocks[b].d);
    const float dmin = HalfToFloat(blocks[b].dmin);
    // The item's 32 activations are 32 contiguous bytes, so two 128-bit loads where the
    // element form issued 32 byte loads (each of which touched its own sector, because a
    // lane's item is a 32-byte slice of a different 256-block), and the item's 32 packed
    // codes are eight words whose four nibble codes per word are one shift and one mask.
    // `sum_qa` is an exact integer sum, so its order cannot change the result.
    const std::int8_t* act = q + static_cast<std::size_t>(b) * 256 + g * 32;
    const uint4 a0 = reinterpret_cast<const uint4*>(act)[0];
    const uint4 a1 = reinterpret_cast<const uint4*>(act)[1];
    const std::uint32_t act_word[8] = {a0.x, a0.y, a0.z, a0.w,
                                       a1.x, a1.y, a1.z, a1.w};
    const std::uint32_t* packed =
        reinterpret_cast<const std::uint32_t*>(blocks[b].qs + (g / 2) * 32);
    const int nibble_shift = (g & 1) != 0 ? 4 : 0;
    int sum_qa = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::uint32_t codes = (packed[k] >> nibble_shift) & 0x0F0F0F0Fu;
      const std::uint32_t word = act_word[k];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int code = static_cast<int>((codes >> (8 * j)) & 0xFFu);
        const int a = static_cast<int>(word << (24 - 8 * j)) >> 24;
        sum_qa += code * a;
      }
    }
    float sc = 0.0f;
    float m = 0.0f;
    Q4ScaleMin(g, blocks[b].scales, sc, m);
    local += (d * sc * static_cast<float>(sum_qa) -
              dmin * m * static_cast<float>(sums[b * 8 + g])) *
             scales[b];
  }
  return WarpSum(local);
}

// ---------------------------------------------------------------------------
// Q6_K prepared dot with a sub-block lane map.
//
// The block-per-lane form gives a lane one whole 256-value block, so a 768-wide row
// (the routed `down` matrix, 630 B) keeps 3 of 32 lanes busy and a 2 560-wide row
// (`up`, 2 100 B) 10 -- measured 37 and 116 GB/s against 167 GB/s for the 2 560-wide
// Q4_K dot, which spreads its (block, group) items. This does the same spread for
// Q6_K: an item is one 32-value pair of 16-value groups (the pair shares its 32 `ql`
// and 32 `qh` bytes), i.e. 8 items per 256-value block, 24 at 768 columns and 80 at
// 2 560.
//
// The integer group sums are exact in any order, but the *float* fold is not: the
// reference adds the 16 group terms of a block left to right on one lane and then
// reduces across the warp. Splitting the fold would change the result, so instead
// each lane publishes its two integer sums to a per-warp LDS scratch and the block's
// owner lane (lane `b` owns block `b`, exactly as in `DotRow<kQ6K>`) performs the
// same left-to-right fold before the same `WarpSum`. Output is therefore bit-identical
// to the per-row float dot and to the grouped prefill dot.
constexpr int kExpertDotWarps = kThreads / 32;
/// Integer group sums one warp can stage: 16 per 256-value block, so 256 covers the
/// widest expert row (2 560 columns = 160). The launchers check the bound.
constexpr int kExpertDotScratch = 256;
/// The routed-MoE occupancy hint that removes the spilled registers (see
/// `kExpertWmmaMinBlocks`); the decode gather kernels are a third of the stage's
/// time and the same 256-VGPR cap with zero scratch is what took the prefill expert
/// stage from 249 to 202 ms a pass.
constexpr int kExpertDotMinBlocks = 2;

/// Exact Q6_K row dot with the (block, group-pair) items spread across the warp.
/// `scratch` is this warp's `kExpertDotScratch` integers.
__device__ __forceinline__ float DotRowQ6KPreWide(const std::uint8_t* row,
                                                  const std::int8_t* q,
                                                  const float* scales, int cols,
                                                  int* scratch) {
  const auto* blocks = reinterpret_cast<const BlockQ6K*>(row);
  const int count = cols / 256;
  const int lane = threadIdx.x & 31;
  const int items = count * 8;
  for (int item = lane; item < items; item += 32) {
    const int b = item >> 3;
    const int pair = item & 7;          // 32-value pair of groups within the block
    const int half = pair / 4;          // which 128-value half of the block
    const int segment = pair % 4;       // which 32-byte ql/qh segment of that half
    const std::uint8_t* ql = blocks[b].ql + half * 64 + (segment % 2) * 32;
    const int ql_shift = (segment / 2) * 4;
    const int qh_shift = segment * 2;
    const std::uint8_t* qh = blocks[b].qh + half * 32;
    // The pair's 32 ql bytes and 32 qh bytes are contiguous, so they are eight words each
    // here rather than 64 byte loads; the bits are extracted one byte at a time from the
    // words, which is the same code the byte form computes.
    std::uint32_t ql_word[8];
    std::uint32_t qh_word[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      ql_word[w] = LoadWord(ql + 4 * w);
      qh_word[w] = LoadWord(qh + 4 * w);
    }
    // The pair's 32 activations are 32 contiguous bytes, so two 128-bit loads where
    // the 16-value form needed 16 byte loads per group.
    const std::int8_t* act = q + static_cast<std::size_t>(b) * 256 + pair * 32;
    const uint4 values[2] = {reinterpret_cast<const uint4*>(act)[0],
                             reinterpret_cast<const uint4*>(act)[1]};
    const std::uint32_t word[8] = {values[0].x, values[0].y, values[0].z, values[0].w,
                                   values[1].x, values[1].y, values[1].z, values[1].w};
    int total[2] = {0, 0};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::uint32_t low_word = ql_word[k];
      const std::uint32_t high_word = qh_word[k];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = k * 4 + j;
        const int byte = 8 * j;
        const int low = (low_word >> byte >> ql_shift) & 0x0F;
        const int high = (high_word >> byte >> qh_shift) & 0x03;
        const int code = ((high << 4) | low) - 32;
        const int a = static_cast<int>(word[k] << (24 - byte)) >> 24;
        total[e >> 4] += code * a;
      }
    }
    scratch[b * 16 + pair * 2] = total[0];
    scratch[b * 16 + pair * 2 + 1] = total[1];
  }
  __syncwarp();
  float local = 0.0f;
  if (lane < count) {
    const float d = HalfToFloat(blocks[lane].d);
    const float scale = scales[lane];
    float inner = 0.0f;
    for (int g = 0; g < 16; ++g) {
      inner += d * static_cast<float>(blocks[lane].scales[g]) * scale *
               static_cast<float>(scratch[lane * 16 + g]);
    }
    local = inner;
  }
  return WarpSum(local);
}

/// Q5_K row dot against an activation quantised once with the `rintf(x / scale)` form: the
/// same block-per-lane loop, the same 256-term serial sum and the same `WarpSum` as
/// `DotRow<kQ5K>`, with `code * scale` standing in for `QuantizedActivation`, which is the
/// value that function returns. Only the per-element division leaves the per-row loop.
__device__ __forceinline__ float DotRowQ5KPreRint(const std::uint8_t* row,
                                                 const std::int8_t* q,
                                                 const float* scales, int cols) {
  const auto* blocks = reinterpret_cast<const BlockQ5K*>(row);
  const int count = cols / 256;
  float sum = 0.0f;
  for (int b = threadIdx.x & 31; b < count; b += 32) {
    const float scale = scales[b];
    float inner = 0.0f;
    for (int j = 0; j < 256; ++j) {
      inner += Q5Value(blocks[b], j) *
               (static_cast<float>(q[static_cast<std::size_t>(b) * 256 + j]) * scale);
    }
    sum += inner;
  }
  return WarpSum(sum);
}

/// The same Q5_K dot with the 256-term loop cut into the eight 32-value sub-blocks that
/// its scales are constant over. `Q5Value` re-derives the sub-block's scale and minimum,
/// the nibble/high-bit selection and the two half conversions on every one of the 256
/// elements; here they are hoisted to the sub-block and the element loop keeps only the
/// code extract and the identical `(d*sc*quant - dmin*m) * (q*scale)` term, accumulated
/// into the same `inner` in the same order. The values and the association are unchanged,
/// so the result is bit-identical to `DotRowQ5KPreRint`: 0 of 157 184 logits differ.
__device__ __forceinline__ float DotRowQ5KPreSub(const std::uint8_t* row,
                                                const std::int8_t* q,
                                                const float* scales, int cols) {
  const auto* blocks = reinterpret_cast<const BlockQ5K*>(row);
  const int count = cols / 256;
  float sum = 0.0f;
  for (int b = threadIdx.x & 31; b < count; b += 32) {
    const float scale = scales[b];
    const std::int8_t* block_act = q + static_cast<std::size_t>(b) * 256;
    float inner = 0.0f;
    for (int sub = 0; sub < 8; ++sub) {
      float sc = 0.0f;
      float mn = 0.0f;
      Q4ScaleMin(sub, blocks[b].scales, sc, mn);
      const float d = HalfToFloat(blocks[b].d);
      const float dmin = HalfToFloat(blocks[b].dmin);
      const std::uint8_t* qs = blocks[b].qs + (sub >> 1) * 32;
      const int shift = (sub & 1) != 0 ? 4 : 0;
      const std::int8_t* act = block_act + sub * 32;
      for (int j = 0; j < 32; ++j) {
        const int quant4 = (qs[j] >> shift) & 0x0F;
        const float quant = static_cast<float>(quant4) +
                            (((blocks[b].qh[j] >> sub) & 1U) ? 16.0f : 0.0f);
        inner += (d * sc * quant - dmin * mn) * (static_cast<float>(act[j]) * scale);
      }
    }
    sum += inner;
  }
  return WarpSum(sum);
}

/// One warp per (expert, row) with the prepared Q5_K dot. Every selected expert's `down`
/// matrix is 768 wide -- three 256-value blocks -- so a block-per-lane loop leaves 29 of 32
/// lanes idle; hoisting the activation's quantisation out of the loop is what is left that is
/// bit-identical (spreading the items across lanes would reorder the 256-term sum).
/// `grouped` selects `DotRowQ5KPreSub`'s sub-block-hoisted form of the same sums;
/// `LING3_Q5K_GROUPS` reads it per launch, so one binary can measure either.
__global__ void __launch_bounds__(kThreads, kExpertDotMinBlocks)
GemvExpertsQ5KPreRintKernel(const std::uint8_t* weights, const std::int32_t* ids,
                            const std::int8_t* q, const float* scales, float* y,
                            int rows_per_expert, int cols, int row_bytes, int experts,
                            int out_stride, int grouped) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= experts * rows_per_expert) {
    return;
  }
  const int expert_slot = warp / rows_per_expert;
  const int row_in_expert = warp - expert_slot * rows_per_expert;
  const int expert = ids[expert_slot];
  const std::uint8_t* row =
      weights + (static_cast<std::size_t>(expert) * rows_per_expert + row_in_expert) *
                    row_bytes;
  const std::size_t blocks_per_slot = static_cast<std::size_t>(cols) / 256;
  const float sum = (grouped != 0)
                        ? DotRowQ5KPreSub(
                              row, q + static_cast<std::size_t>(expert_slot) * cols,
                              scales + static_cast<std::size_t>(expert_slot) * blocks_per_slot,
                              cols)
                        : DotRowQ5KPreRint(
                              row, q + static_cast<std::size_t>(expert_slot) * cols,
                              scales + static_cast<std::size_t>(expert_slot) * blocks_per_slot,
                              cols);
  if (lane == 0) {
    y[static_cast<std::size_t>(expert_slot) * out_stride + row_in_expert] = sum;
  }
}

/// One warp per (expert, row); `PerSlot` selects each slot's own activation.
template <bool PerSlot>
__global__ void __launch_bounds__(kThreads, kExpertDotMinBlocks)
GemvExpertsQ6KPreWideKernel(const std::uint8_t* weights, const std::int32_t* ids,
                            const std::int8_t* q, const float* scales, float* y,
                            int rows_per_expert, int cols, int row_bytes, int experts,
                            int out_stride) {
  __shared__ int scratch[kExpertDotWarps][kExpertDotScratch];
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= experts * rows_per_expert) {
    return;
  }
  const int expert_slot = warp / rows_per_expert;
  const int row_in_expert = warp - expert_slot * rows_per_expert;
  const int expert = ids[expert_slot];
  const std::uint8_t* row = weights + (static_cast<std::size_t>(expert) * rows_per_expert +
                                      row_in_expert) * row_bytes;
  const std::size_t slot = PerSlot ? static_cast<std::size_t>(expert_slot) * cols : 0;
  const float* slot_scales =
      scales + (PerSlot ? static_cast<std::size_t>(expert_slot) * (cols / 256) : 0);
  const float sum =
      DotRowQ6KPreWide(row, q + slot, slot_scales, cols, scratch[threadIdx.x >> 5]);
  if (lane == 0) {
    y[static_cast<std::size_t>(expert_slot) * out_stride + row_in_expert] = sum;
  }
}

/// Slot-aware wide dot: each selected expert's own quantised activation, items spread
/// across the warp like DotRowQ4KPreWide.
__global__ void GemvExpertsQ4KPreSlotWideKernel(const std::uint8_t* weights,
                                                const std::int32_t* ids,
                                                const std::int8_t* q, const float* scales,
                                                const int* sums, float* y,
                                                int rows_per_expert, int cols,
                                                int row_bytes, int experts,
                                                int out_stride) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= experts * rows_per_expert) {
    return;
  }
  const int expert_slot = warp / rows_per_expert;
  const int row_in_expert = warp - expert_slot * rows_per_expert;
  const int expert = ids[expert_slot];
  const std::uint8_t* row = weights + (static_cast<std::size_t>(expert) * rows_per_expert +
                                      row_in_expert) * row_bytes;
  const int blocks_per_slot = cols / 256;
  const auto* slot_q = q + static_cast<std::size_t>(expert_slot) * cols;
  const auto* slot_scales =
      scales + static_cast<std::size_t>(expert_slot) * blocks_per_slot;
  const auto* slot_sums = sums + static_cast<std::size_t>(expert_slot) * blocks_per_slot * 8;
  const float sum = DotRowQ4KPreWide(row, slot_q, slot_scales, slot_sums, cols);
  if ((threadIdx.x & 31) == 0) {
    y[static_cast<std::size_t>(expert_slot) * out_stride + row_in_expert] = sum;
  }
}

/// One warp per (expert, row) with the wide dot (single activation shared by slots).
__global__ void GemvExpertsQ4KPreWideKernel(const std::uint8_t* weights,
                                            const std::int32_t* ids, const std::int8_t* q,
                                            const float* scales, const int* sums, float* y,
                                            int rows_per_expert, int cols, int row_bytes,
                                            int experts, int out_stride) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= experts * rows_per_expert) {
    return;
  }
  const int expert_slot = warp / rows_per_expert;
  const int row_in_expert = warp - expert_slot * rows_per_expert;
  const int expert = ids[expert_slot];
  const std::uint8_t* row = weights + (static_cast<std::size_t>(expert) * rows_per_expert +
                                      row_in_expert) * row_bytes;
  const float sum = DotRowQ4KPreWide(row, q, scales, sums, cols);
  if ((threadIdx.x & 31) == 0) {
    y[static_cast<std::size_t>(expert_slot) * out_stride + row_in_expert] = sum;
  }
}

/// One warp per (expert, row) against an activation quantised once per 32 values (Q8_0's
/// granularity). Identical arithmetic to `DotRow<kQ8_0>` -- the same lane-strided block
/// loop over `cols / 32` blocks, the same `d * scale * total` -- so every row matches the
/// unprepared dot exactly. What it drops is the per-row re-quantisation `DotRow` repeats for
/// each of the expert's output rows: an amax reduction, a divide and 32 integer roundings
/// per 32-value block. `slot_stride` is 0 when every slot shares one activation (gate and
/// up) and non-zero when each slot has its own (down), in which case the slot indexes the
/// activation rows rather than a shared vector.
__global__ void GemvExpertsQ8_0PreKernel(const std::uint8_t* weights,
                                        const std::int32_t* ids, const std::int8_t* q,
                                        const float* scales, float* y,
                                        int rows_per_expert, int cols, int row_bytes,
                                        int experts, int out_stride, int slot_stride) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= experts * rows_per_expert) {
    return;
  }
  const int expert_slot = warp / rows_per_expert;
  const int row_in_expert = warp - expert_slot * rows_per_expert;
  const int expert = ids[expert_slot];
  const std::uint8_t* row =
      weights + (static_cast<std::size_t>(expert) * rows_per_expert + row_in_expert) *
                    row_bytes;
  const auto* blocks = reinterpret_cast<const BlockQ8_0*>(row);
  const int slot = slot_stride ? expert_slot : 0;
  const std::int8_t* values = q + static_cast<std::size_t>(slot) * cols;
  const float* slot_scales = scales + static_cast<std::size_t>(slot) * (cols / 32);
  float sum = 0.0f;
  for (int b = lane; b < cols / 32; b += 32) {
    int total = 0;
    for (int j = 0; j < 32; ++j) {
      total += static_cast<int>(blocks[b].qs[j]) *
               static_cast<int>(values[static_cast<std::size_t>(b) * 32 + j]);
    }
    sum += HalfToFloat(blocks[b].d) * slot_scales[b] * static_cast<float>(total);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down(sum, offset);
  }
  if (lane == 0) {
    y[static_cast<std::size_t>(expert_slot) * out_stride + row_in_expert] = sum;
  }
}

/// One warp per (expert, row), each slot reading its own quantised activation.
__global__ void GemvExpertsQ4KPreSlotKernel(const std::uint8_t* weights,
                                            const std::int32_t* ids, const std::int8_t* q,
                                            const float* scales, const int* sums, float* y,
                                            int rows_per_expert, int cols, int row_bytes,
                                            int experts, int out_stride) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= experts * rows_per_expert) {
    return;
  }
  const int expert_slot = warp / rows_per_expert;
  const int row_in_expert = warp - expert_slot * rows_per_expert;
  const int expert = ids[expert_slot];
  const std::uint8_t* row = weights + (static_cast<std::size_t>(expert) * rows_per_expert +
                                      row_in_expert) * row_bytes;
  const int blocks_per_slot = cols / 256;
  const auto* slot_q = q + static_cast<std::size_t>(expert_slot) * cols;
  const auto* slot_scales = scales + static_cast<std::size_t>(expert_slot) * blocks_per_slot;
  const auto* slot_sums = sums + static_cast<std::size_t>(expert_slot) * blocks_per_slot * 8;
  const float sum = DotRowQ4KPre(row, slot_q, slot_scales, slot_sums, cols,
                                 blocks_per_slot);
  if ((threadIdx.x & 31) == 0) {
    y[static_cast<std::size_t>(expert_slot) * out_stride + row_in_expert] = sum;
  }
}

/// The Q4_K row dot against a pre-quantised activation (see the kernel above).
__device__ __forceinline__ float DotRowQ4KPre(const std::uint8_t* row,
                                              const std::int8_t* q,
                                              const float* scales, const int* sums,
                                              int cols, int blocks_per_slot) {
  const auto* blocks = reinterpret_cast<const BlockQ4K*>(row);
  const int count = cols / 256;
  float sum = 0.0f;
  for (int b = threadIdx.x & 31; b < count; b += 32) {
    const float d = HalfToFloat(blocks[b].d);
    const float dmin = HalfToFloat(blocks[b].dmin);
    const float scale = scales[b];
    const int sums_base = (blocks_per_slot >= 0 ? b : b) * 8;
    float inner = 0.0f;
    for (int g = 0; g < 8; ++g) {
      int sum_qa = 0;
      for (int i = 0; i < 32; ++i) {
        const int j = g * 32 + i;
        sum_qa += Q4Code(blocks[b], j) *
                  static_cast<int>(q[static_cast<std::size_t>(b) * 256 + j]);
      }
      float sc = 0.0f;
      float m = 0.0f;
      Q4ScaleMin(g, blocks[b].scales, sc, m);
      inner += (d * sc * static_cast<float>(sum_qa) -
                dmin * m * static_cast<float>(sums[sums_base + g])) *
               scale;
    }
    sum += inner;
  }
  return WarpSum(sum);
}

/// One warp per (expert, row) against a pre-quantised activation.
__global__ void GemvExpertsQ4KPreKernel(const std::uint8_t* weights,
                                        const std::int32_t* ids, const std::int8_t* q,
                                        const float* scales, const int* sums, float* y,
                                        int rows_per_expert, int cols, int row_bytes,
                                        int experts, int out_stride) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= experts * rows_per_expert) {
    return;
  }
  const int expert_slot = warp / rows_per_expert;
  const int row_in_expert = warp - expert_slot * rows_per_expert;
  const int expert = ids[expert_slot];
  const std::uint8_t* row = weights + (static_cast<std::size_t>(expert) * rows_per_expert +
                                      row_in_expert) * row_bytes;
  const float sum = DotRowQ4KPre(row, q, scales, sums, cols, 0);
  if ((threadIdx.x & 31) == 0) {
    y[static_cast<std::size_t>(expert_slot) * out_stride + row_in_expert] = sum;
  }
}

template <int TYPE>
__global__ void GemvKernel(const std::uint8_t* weights, const float* x,
                           float* y, int rows, int cols, int row_bytes) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= rows) {
    return;
  }
  const std::uint8_t* row = weights + static_cast<std::size_t>(warp) * row_bytes;
  const float sum = DotRow<TYPE>(row, x, cols);
  if (lane == 0) {
    y[warp] = sum;
  }
}

template <int TYPE>
__global__ void GemvAddKernel(const std::uint8_t* weights, const float* x,
                              const float* bias, float* y, int rows, int cols,
                              int row_bytes) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= rows) {
    return;
  }
  const std::uint8_t* row = weights + static_cast<std::size_t>(warp) * row_bytes;
  const float sum = DotRow<TYPE>(row, x, cols);
  if (lane == 0) {
    y[warp] = sum + (bias == nullptr ? 0.0f : bias[warp]);
  }
}

/// Warp-per-row F32 dot with ROWS rows to the warp. Each lane still accumulates
/// elements lane, lane+32, lane+64 ... in that exact order, so the per-row
/// rounding is identical to DotRow<kF32>; what changes is that one warp keeps
/// ROWS independent chains and UNROLL lines of both operands in flight. The
/// single-row form is limited by the 80-deep dependent FMA chain per lane, which
/// is why that shape measures 105 GB/s while the same kernel class reaches
/// 190-218 GB/s elsewhere.
template <int ROWS, int UNROLL>
__global__ void GemvF32RowWarpKernel(const float* weights, const float* x,
                                     float* y, int rows, int cols) {
  const int wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  for (int r = 0; r < ROWS; ++r) {
    const int row = wave * ROWS + r;
    if (row >= rows) {
      return;
    }
    const float* w = weights + static_cast<std::size_t>(row) * cols;
    float sum = 0.0f;
    int i = lane;
    for (; i + 32 * (UNROLL - 1) < cols; i += 32 * UNROLL) {
      float wv[UNROLL];
      float xv[UNROLL];
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        wv[u] = w[i + 32 * u];
        xv[u] = x[i + 32 * u];
      }
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        sum += wv[u] * xv[u];
      }
    }
    for (; i < cols; i += 32) {
      sum += w[i] * x[i];
    }
    const float total = WarpSum(sum);
    if (lane == 0) {
      y[row] = total;
    }
  }
}

/// One warp per (expert, row). The row pointer comes from the device-side id
/// list, so every selected expert is covered by a single launch. Each warp owns
/// its own row, so lane 0 writes DotRow's warp-reduced result directly -- a
/// block-wide sum would mix eight different rows.
template <int TYPE>
__global__ void GemvExpertsKernel(const std::uint8_t* weights,
                                  const std::int32_t* ids, const float* x,
                                  float* y, int rows_per_expert, int cols,
                                  int row_bytes, int experts, int batch_stride,
                                  int out_stride) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= experts * rows_per_expert) {
    return;
  }
  const int expert_slot = warp / rows_per_expert;
  const int row_in_expert = warp - expert_slot * rows_per_expert;
  const int expert = ids[expert_slot];
  const std::uint8_t* row =
      weights + (static_cast<std::size_t>(expert) * rows_per_expert +
                 row_in_expert) * row_bytes;
  const float* source = x + static_cast<std::size_t>(expert_slot) * batch_stride;
  const float sum = DotRow<TYPE>(row, source, cols);
  if ((threadIdx.x & 31) == 0) {
    y[static_cast<std::size_t>(expert_slot) * out_stride + row_in_expert] = sum;
  }
}

// Grouped expert GEMV. The bucket list (counts/offsets/pair_slots) is read from
// device memory inside the kernel, so one launch covers every selected expert
// and there is no host loop and no per-bucket launch. A warp owns one output row
// of one expert and iterates the bucket, which lets a packed weight value be
// loaded once and applied to several activations -- the reuse a bucket buys.
constexpr int kGroupedPairs = 4;

// Q4_K prepared dot against `Pairs` activations at once. Per pair the float
// arithmetic follows DotRowQ4KPreWide's item order, so a grouped result equals
// the per-row dot exactly while each packed nibble is fetched once for all pairs.
template <int Pairs>
__device__ __forceinline__ void DotRowPreGroupQ4K(const std::uint8_t* row,
                                                  const std::int8_t* const* q,
                                                  const float* const* scales,
                                                  const int* const* sums, int cols,
                                                  float* out) {
  const auto* blocks = reinterpret_cast<const BlockQ4K*>(row);
  const int count = cols / 256;
  const int items = count * 8;
  const int lane = threadIdx.x & 31;
  float local[Pairs];
#pragma unroll
  for (int p = 0; p < Pairs; ++p) local[p] = 0.0f;
  for (int item = lane; item < items; item += 32) {
    const int b = item >> 3;
    const int g = item & 7;
    const float d = HalfToFloat(blocks[b].d);
    const float dmin = HalfToFloat(blocks[b].dmin);
    float sc = 0.0f;
    float m = 0.0f;
    Q4ScaleMin(g, blocks[b].scales, sc, m);
    const std::int8_t* q_group[Pairs];
#pragma unroll
    for (int p = 0; p < Pairs; ++p) q_group[p] = q[p] + b * 256 + g * 32;
    int sum_qa[Pairs];
#pragma unroll
    for (int p = 0; p < Pairs; ++p) sum_qa[p] = 0;
    for (int i = 0; i < 32; ++i) {
      const int code = Q4Code(blocks[b], g * 32 + i);
#pragma unroll
      for (int p = 0; p < Pairs; ++p) {
        sum_qa[p] += code * static_cast<int>(q_group[p][i]);
      }
    }
#pragma unroll
    for (int p = 0; p < Pairs; ++p) {
      local[p] += (d * sc * static_cast<float>(sum_qa[p]) -
                   dmin * m * static_cast<float>(sums[p][b * 8 + g])) *
                  scales[p][b];
    }
  }
#pragma unroll
  for (int p = 0; p < Pairs; ++p) out[p] = WarpSum(local[p]);
}

// Q6_K prepared dot against `Pairs` activations. The accumulation order matches
// DotRow<kQ6K> (one 256-block per lane, groups in order), so results are exact.
template <int Pairs>
__device__ __forceinline__ void DotRowPreGroupQ6K(const std::uint8_t* row,
                                                  const std::int8_t* const* q,
                                                  const float* const* scales,
                                                  int cols, float* out) {
  const auto* blocks = reinterpret_cast<const BlockQ6K*>(row);
  const int count = cols / 256;
  float local[Pairs];
#pragma unroll
  for (int p = 0; p < Pairs; ++p) local[p] = 0.0f;
  for (int b = threadIdx.x & 31; b < count; b += 32) {
    const float d = HalfToFloat(blocks[b].d);
    float inner[Pairs];
#pragma unroll
    for (int p = 0; p < Pairs; ++p) inner[p] = 0.0f;
    for (int g = 0; g < 16; ++g) {
      const int half = g / 8;
      const int segment = (g % 8) / 2;
      const int lane_base = (g * 16) % 32;
      const std::uint8_t* ql = blocks[b].ql + half * 64 + (segment % 2) * 32;
      const int ql_shift = (segment / 2) * 4;
      const int qh_shift = segment * 2;
      int total[Pairs];
#pragma unroll
      for (int p = 0; p < Pairs; ++p) total[p] = 0;
      for (int i = 0; i < 16; ++i) {
        const int lane = lane_base + i;
        const int low = (ql[lane] >> ql_shift) & 0x0F;
        const int high = (blocks[b].qh[half * 32 + lane] >> qh_shift) & 0x03;
        const int code = ((high << 4) | low) - 32;
#pragma unroll
        for (int p = 0; p < Pairs; ++p) {
          total[p] += code * static_cast<int>(q[p][b * 256 + g * 16 + i]);
        }
      }
#pragma unroll
      for (int p = 0; p < Pairs; ++p) {
        inner[p] += d * static_cast<float>(blocks[b].scales[g]) * scales[p][b] *
                    static_cast<float>(total[p]);
      }
    }
#pragma unroll
    for (int p = 0; p < Pairs; ++p) local[p] += inner[p];
  }
#pragma unroll
  for (int p = 0; p < Pairs; ++p) out[p] = WarpSum(local[p]);
}

// Pair batch for the vectorised dots. Four pairs measured 8.22 ms/row of the routed-MoE
// stage at width 32 against 8.93 at eight pairs and 8.63 at two: past four the wider
// batch's register pressure costs more occupancy than the weight reloads it saves, and at
// width 32 a bucket averages 1.27 pairs anyway.
constexpr int kGroupedPairs2 = 4;

/// Vectorised DotRowPreGroupQ4K. Item-to-lane mapping, item order and the per-pair
/// float expression are unchanged, so the result is the same value bit for bit; what
/// changes is the load shape. The 32 int8 activations of an item are two 16-byte
/// vector loads instead of 32 scalar byte loads (each of which touched its own cache
/// sector, because a lane's item is a 32-byte slice of a different 256-block), and the
/// 32 packed Q4 codes are eight aligned words whose four nibble codes per word are one
/// shift and one mask. `sum_qa` is an exact integer sum, so the code/activation
/// products may be added in any order.
template <int Pairs>
__device__ __forceinline__ void DotRowPreGroupQ4K2(const std::uint8_t* row,
                                                   const std::int8_t* const* q,
                                                   const float* const* scales,
                                                   const int* const* sums, int cols,
                                                   float* out) {
  const auto* blocks = reinterpret_cast<const BlockQ4K*>(row);
  const int count = cols / 256;
  const int items = count * 8;
  const int lane = threadIdx.x & 31;
  float local[Pairs];
#pragma unroll
  for (int p = 0; p < Pairs; ++p) local[p] = 0.0f;
  for (int item = lane; item < items; item += 32) {
    const int b = item >> 3;
    const int g = item & 7;
    const float d = HalfToFloat(blocks[b].d);
    const float dmin = HalfToFloat(blocks[b].dmin);
    float sc = 0.0f;
    float m = 0.0f;
    Q4ScaleMin(g, blocks[b].scales, sc, m);
    // Blocks are 144 bytes and the row is 16-byte aligned, so `qs` (offset 4) is four
    // byte aligned and its eight words per group can be loaded as words.
    const std::uint32_t* packed =
        reinterpret_cast<const std::uint32_t*>(blocks[b].qs + (g / 2) * 32);
    const int nibble_shift = (g & 1) != 0 ? 4 : 0;
    int sum_qa[Pairs];
#pragma unroll
    for (int p = 0; p < Pairs; ++p) sum_qa[p] = 0;
    for (int half = 0; half < 2; ++half) {
      // Four codes per word, one per byte: the low nibbles are already in place, the
      // high ones need a shift. Hoisted out of the pair loop.
      std::uint32_t codes[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        codes[k] = (packed[half * 4 + k] >> nibble_shift) & 0x0F0F0F0Fu;
      }
#pragma unroll
      for (int p = 0; p < Pairs; ++p) {
        const std::int8_t* act = q[p] + b * 256 + g * 32;
        const uint4 values = reinterpret_cast<const uint4*>(act)[half];
        const std::uint32_t word[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int code = static_cast<int>((codes[k] >> (8 * j)) & 0xFFu);
            const int a = static_cast<int>(word[k] << (24 - 8 * j)) >> 24;
            sum_qa[p] += code * a;
          }
        }
      }
    }
#pragma unroll
    for (int p = 0; p < Pairs; ++p) {
      local[p] += (d * sc * static_cast<float>(sum_qa[p]) -
                   dmin * m * static_cast<float>(sums[p][b * 8 + g])) *
                  scales[p][b];
    }
  }
#pragma unroll
  for (int p = 0; p < Pairs; ++p) out[p] = WarpSum(local[p]);
}

/// Vectorised DotRowPreGroupQ6K, same contract: identical items, order and per-pair
/// float ops. Each 16-element group is one 16-byte activation load per pair, and the
/// group's 16 codes are extracted once for all pairs instead of once per pair.
template <int Pairs>
__device__ __forceinline__ void DotRowPreGroupQ6K2(const std::uint8_t* row,
                                                   const std::int8_t* const* q,
                                                   const float* const* scales,
                                                   int cols, float* out) {
  const auto* blocks = reinterpret_cast<const BlockQ6K*>(row);
  const int count = cols / 256;
  float local[Pairs];
#pragma unroll
  for (int p = 0; p < Pairs; ++p) local[p] = 0.0f;
  for (int b = threadIdx.x & 31; b < count; b += 32) {
    const float d = HalfToFloat(blocks[b].d);
    float inner[Pairs];
#pragma unroll
    for (int p = 0; p < Pairs; ++p) inner[p] = 0.0f;
    for (int g = 0; g < 16; ++g) {
      const int half = g / 8;
      const int segment = (g % 8) / 2;
      // A group is 16 consecutive lanes of the block's low/high bit planes, so the
      // codes are 16 byte loads each -- shared by every pair rather than reloaded per
      // pair.
      const int lane_base = (g * 16) % 32;
      const std::uint8_t* ql = blocks[b].ql + half * 64 + (segment % 2) * 32;
      const int ql_shift = (segment / 2) * 4;
      const int qh_shift = segment * 2;
      int codes[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int lane = lane_base + i;
        const int low = (ql[lane] >> ql_shift) & 0x0F;
        const int high = (blocks[b].qh[half * 32 + lane] >> qh_shift) & 0x03;
        codes[i] = ((high << 4) | low) - 32;
      }
      int total[Pairs];
#pragma unroll
      for (int p = 0; p < Pairs; ++p) total[p] = 0;
#pragma unroll
      for (int p = 0; p < Pairs; ++p) {
        const std::int8_t* act = q[p] + b * 256 + g * 16;
        const uint4 values = *reinterpret_cast<const uint4*>(act);
        const std::uint32_t word[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int a = static_cast<int>(word[k] << (24 - 8 * j)) >> 24;
            total[p] += codes[k * 4 + j] * a;
          }
        }
      }
#pragma unroll
      for (int p = 0; p < Pairs; ++p) {
        inner[p] += d * static_cast<float>(blocks[b].scales[g]) * scales[p][b] *
                    static_cast<float>(total[p]);
      }
    }
#pragma unroll
    for (int p = 0; p < Pairs; ++p) local[p] += inner[p];
  }
#pragma unroll
  for (int p = 0; p < Pairs; ++p) out[p] = WarpSum(local[p]);
}

template <int TYPE, int Pairs, bool Dot2 = false>
__device__ __forceinline__ void DotRowPreGroup(const std::uint8_t* row,
                                               const std::int8_t* const* q,
                                               const float* const* scales,
                                               const int* const* sums, int cols,
                                               float* out) {
  if constexpr (TYPE == kQ4K) {
    if constexpr (Dot2) {
      DotRowPreGroupQ4K2<Pairs>(row, q, scales, sums, cols, out);
    } else {
      DotRowPreGroupQ4K<Pairs>(row, q, scales, sums, cols, out);
    }
  } else if constexpr (TYPE == kQ6K) {
    if constexpr (Dot2) {
      DotRowPreGroupQ6K2<Pairs>(row, q, scales, cols, out);
    } else {
      DotRowPreGroupQ6K<Pairs>(row, q, scales, cols, out);
    }
  }
}

template <int TYPE, bool Dot2 = false>
__device__ __forceinline__ float DotRowPreSingle(const std::uint8_t* row,
                                                 const std::int8_t* q,
                                                 const float* scale,
                                                 const int* sums, int cols) {
  const std::int8_t* q_one[1] = {q};
  const float* scale_one[1] = {scale};
  const int* sums_one[1] = {sums};
  float out[1] = {0.0f};
  DotRowPreGroup<TYPE, 1, Dot2>(row, q_one, scale_one, sums_one, cols, out);
  return out[0];
}

template <int TYPE, int Pairs, bool Dot2 = false>
__device__ __forceinline__ void GroupedExpertRows(
    const std::uint8_t* row, const std::int8_t* q, const float* scales,
    const int* sums, int cols, int blocks, const std::int32_t* pair_slots,
    int base, int first, int count, int divisor, int pairs, float* y,
    int y_stride, int row_in_expert) {
  const std::int8_t* q_group[Pairs];
  const float* scale_group[Pairs];
  const int* sums_group[Pairs];
  int out_index[Pairs];
#pragma unroll
  for (int p = 0; p < Pairs; ++p) {
    const int slot = first + p;
    const int pair = slot < count ? pair_slots[base + slot] : -1;
    if (pair < 0 || pair >= pairs) {
      return;
    }
    const int index = pair / divisor;
    q_group[p] = q + static_cast<std::size_t>(index) * cols;
    scale_group[p] = scales + static_cast<std::size_t>(index) * blocks;
    sums_group[p] = sums + static_cast<std::size_t>(index) * blocks * 8;
    out_index[p] = pair;
  }
  float values[Pairs];
  DotRowPreGroup<TYPE, Pairs, Dot2>(row, q_group, scale_group, sums_group, cols, values);
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int p = 0; p < Pairs; ++p) {
      y[static_cast<std::size_t>(out_index[p]) * y_stride + row_in_expert] = values[p];
    }
  }
}

// `Dot2` selects the vectorised pair dots (LING3_EXPERT_DOT2=1) and with them the wider
// pair batch; every other type ignores it and keeps its own dot.
template <int TYPE, bool Dot2 = false>
__global__ void GroupedExpertGemvKernel(const std::uint8_t* weights,
                                        const std::int32_t* counts,
                                        const std::int32_t* offsets,
                                        const std::int32_t* pair_slots, int experts,
                                        int rows_per_expert, int cols, int row_bytes,
                                        int pairs, int divisor, const std::int8_t* q,
                                        const float* scales, const int* sums,
                                        const float* float_activation, float* y,
                                        int y_stride, int min_rows) {
  constexpr int kWarps = 8;  // kThreads / 32
  const int expert = blockIdx.x;
  const int row_in_expert = blockIdx.y * kWarps + (threadIdx.x >> 5);
  // Both indices come from the bucket table and the weight layout, never from a
  // hard-coded expert count.
  if (expert >= experts || row_in_expert >= rows_per_expert) {
    return;
  }
  const int count = counts[expert];
  if (count <= 0) {
    return;
  }
  // `min_rows` hands the buckets at or above it to the tiled GEMM: those are the
  // buckets it owns, and skipping them here keeps the dot from doing that work
  // twice (0 = this launch owns every bucket).
  if (min_rows > 0 && count >= min_rows) {
    return;
  }
  const int base = offsets[expert];
  // Guard a malformed bucket against reading a slot list or weight table out of bounds.
  if (base < 0 || count > pairs - base) {
    return;
  }
  const std::uint8_t* row =
      weights + (static_cast<std::size_t>(expert) * rows_per_expert + row_in_expert) *
                    row_bytes;
  const int blocks = cols / 256;
  if constexpr (TYPE == kQ4K || TYPE == kQ6K) {
    constexpr int kBatch = Dot2 ? kGroupedPairs2 : kGroupedPairs;
    int i = 0;
    for (; i + kBatch <= count; i += kBatch) {
      GroupedExpertRows<TYPE, kBatch, Dot2>(row, q, scales, sums, cols, blocks,
                                            pair_slots, base, i, count, divisor, pairs,
                                            y, y_stride, row_in_expert);
    }
    if (i + 2 <= count) {
      GroupedExpertRows<TYPE, 2, Dot2>(row, q, scales, sums, cols, blocks, pair_slots,
                                       base, i, count, divisor, pairs, y, y_stride,
                                       row_in_expert);
      i += 2;
    }
    for (; i < count; ++i) {
      const int pair = pair_slots[base + i];
      if (pair < 0 || pair >= pairs) {
        continue;
      }
      const int index = pair / divisor;
      const float value =
          DotRowPreSingle<TYPE, Dot2>(row, q + static_cast<std::size_t>(index) * cols,
                                scales + static_cast<std::size_t>(index) * blocks,
                                sums + static_cast<std::size_t>(index) * blocks * 8,
                                cols);
      if ((threadIdx.x & 31) == 0) {
        y[static_cast<std::size_t>(pair) * y_stride + row_in_expert] = value;
      }
    }
  } else {
    // Non-K-quant matrices keep the exact float dot the per-row path falls back to;
    // the win here is the single launch and the bucket read, not weight reuse.
    for (int i = 0; i < count; ++i) {
      const int pair = pair_slots[base + i];
      if (pair < 0 || pair >= pairs) {
        continue;
      }
      const int index = pair / divisor;
      const float value =
          DotRow<TYPE>(row, float_activation + static_cast<std::size_t>(index) * cols,
                       cols);
      if ((threadIdx.x & 31) == 0) {
        y[static_cast<std::size_t>(pair) * y_stride + row_in_expert] = value;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Tiled int8 matrix-core GEMMs (the routed expert path behind LING3_WMMA_MOE and
// the dense chunk projections behind LING3_GEMM_WMMA). The measured wave32 IU8
// fragment map and the LDS weight-tile staging are shared, so they live in
// src/hip/wmma_iu8.hip; the dense GEMM is in src/hip/gemm_wmma.hip and both are
// compiled here and by tools/gemm_bench.hip and tools/expert_gemm_bench.hip.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Prepared-activation buffers for the batched chunk GEMMs: 32-token tiles, one
// int8 value per activation plus the scales the storage's granularity needs, so
// the weight loop never quantizes. The wide tile (`LaunchGemmWide`) and the tiled
// one (`LaunchGemmVwmma`) share these and the same per-row values, which is why a
// switch between them can only reorder the float fold, not the integer sums.
//   g_gemm_q     per-256 values (Q4_K/Q5_K/Q6_K) and per-32 values (Q8_0)
//   g_gemm_s     one scale per 256-value block (K-quants)
//   g_gemm_s32   one scale per 32 values (Q8_0). Row-major on purpose: a [group][row] layout
//                measured 2.8 % slower in the tiled GEMM (notes/optimization-plan.md), because
//                the warps of a block share a row window across many groups and the transposed
//                layout gives each of them its own sector
//   g_gemm_sum   one integer sum per 32-value group (Q4_K/Q5_K's dmin*m term)
// kPreparedCols is the widest `cols` either tile handles. The buffers hold
// kGemmPreparedRows rows -- a whole prefill chunk -- because a launcher may be handed a
// norm's quantisation written once for the chunk (`LaunchQuantizeGemmActivations32`,
// `PreparedActivations`): every launcher indexes a row by its prepared stride plus the
// window it was given, so a per-tile quantiser still writes rows 0..tile-1 and the
// 32-row paths never touch rows beyond their own tile.
constexpr int kGemmWideBatch = 32;
constexpr int kPreparedCols = 8192;
__device__ signed char g_gemm_q[kGemmPreparedRows * kPreparedCols];
__device__ float g_gemm_s[kGemmPreparedRows * (kPreparedCols / 256)];
__device__ float g_gemm_s32[kGemmPreparedRows * (kPreparedCols / 32)];
__device__ int g_gemm_sum[kGemmPreparedRows * (kPreparedCols / 32)];

#include "src/hip/wmma_iu8.hip"
#include "src/hip/gemm_wmma.hip"

// The routed expert kernel's `__launch_bounds__` occupancy hint (blocks per CU). The
// hint is not an occupancy lever (it lowers residency from 32 to 24 waves per CU) but
// a register-allocation one: it caps the allocation at 256 VGPRs and removes the
// 12-28 B of scratch, which is what puts enough of a lane's weight staging loads in
// flight to stop the 128 B lines being re-fetched from DRAM. Measured 1.10-1.25x on
// the stage with bitwise-identical output; 2, 3 and 4 blocks per CU land within 1 %.
constexpr int kExpertWmmaMinBlocks = 2;
/// The routed expert kernel's wide bucket tile: two 16-row MMA slices over one staged
/// weight tile (`GroupedExpertWmmaGemvKernel<QT, 2>`), one block per 64 output columns
/// and 32 activation rows.
constexpr int kExpertWmmaTileRows = 2 * kTileRows;

/// One bucket through the tiled GEMM: Y[pair][n] = sum_k A[row][k] * W[expert][n][k],
/// int8 x int8 -> int32 matrix cores with the prepared dot's per-(block, group) float
/// scaling. Weights are addressed column (output row) major, as the tower stores
/// them; the bucket's slots come from offsets/counts like the grouped dot's, and
/// `divisor` maps a pair to its activation row. Only buckets with
/// `count >= min_rows` are handled here, so a matrix that loses on small buckets can
/// keep the dot for those.
///
/// `kSlices` sets the bucket tile's row width: the block runs `kSlices` copies of the
/// warp set, copy `s` owning activation rows `s * kTileRows` of the tile and every
/// copy reading the same staged weight tile, so the tile is read from DRAM once for
/// `kSlices * kTileRows` rows instead of once per 16 (the dense tile's "stage once,
/// sweep more slices"). `kSlices == 1` is the original 16-row path; the launcher
/// sends a bucket to the 32-row form only when it is wider than one slice, because a
/// bucket that does not fill the second slice would pay its MMAs for nothing. The
/// per-thread work is the same in both, which is why the wider tile costs no
/// registers. The launch bound (`kExpertWmmaMinBlocks`) is part of the kernel: it is
/// what fixes the stage's memory-level parallelism, not an occupancy hint.
template <int QT, int kSlices>
__global__ void __launch_bounds__(kWmmaThreads * kSlices,
                                 kSlices == 1 ? kExpertWmmaMinBlocks : 1)
GroupedExpertWmmaGemvKernel(const std::uint8_t* weights,
                            const std::int32_t* counts,
                            const std::int32_t* offsets,
                            const std::int32_t* pair_slots,
                            int experts, int out_rows, int cols,
                            int row_bytes, int pairs, int divisor,
                            int max_rows, int min_rows, int count_limit,
                            const std::int8_t* q, const float* scales,
                            const int* sums, const std::int8_t* q32,
                            const float* scales32, float* y,
                            int y_stride) {
  constexpr int kBytes = QT == kQ4K   ? sizeof(BlockQ4K)
                         : QT == kQ5K ? sizeof(BlockQ5K)
                         : QT == kQ8_0 ? 8 * sizeof(BlockQ8_0)  // one 256-code group
                                       : sizeof(BlockQ6K);
  // Q6_K folds every mma (its group is 16 codes); Q4_K, Q5_K and Q8_0 fold every
  // second one (their group is 32 codes) and carry the first half's integer
  // accumulation into the second mma.
  constexpr bool kPairFold = QT != kQ6K;
  __shared__ std::uint32_t lds[kWmmaWarps][kTileRows * kTileDwords];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  // The block is `kSlices` copies of the 4-warp, 64-column set, and every copy reads
  // the same per-warp weight tile.
  const int group = warp % kWmmaWarps;    // this warp's 16 output columns
  const int slice = warp / kWmmaWarps;    // this warp's 16-row slice of the tile
  const int expert = blockIdx.y;
  // Every exit below is uniform across the block (expert and the column tile are
  // block-wide), and the warps that fall off the end of out_rows keep looping so
  // the block's __syncthreads() stays convergent; they only skip their stores.
  if (expert >= experts) return;
  const int count = counts[expert];
  if (count < min_rows || count <= 0) return;
  // The two tile widths split the schedule between them: a bucket at or below one
  // slice's rows belongs to the narrow launch, a wider one to the wide launch.
  // `count_limit` is the narrow launch's ceiling, so a single launch covers every
  // bucket when the wide form is off.
  if (kSlices == 1 ? count > count_limit : count <= kTileRows) return;
  const int slot_base = offsets[expert];
  if (slot_base < 0 || count > pairs - slot_base) return;
  const int rows = count < max_rows ? count : max_rows;
  const int n0 = blockIdx.x * kWmmaColumns + group * 16;
  const bool warp_active = n0 < out_rows;
  const int n_base = warp_active ? n0 : 0;

  const int col = lane & 15;       // B operand: weight row n0 + col
  const int half_row = lane >> 4;  // D rows 8*half_row + 0..7 of this warp's slice
  // A operand: row r sits in lane 2r (r < 8) or 2r + 1 (r >= 8); the other lanes
  // are ignored by the hardware, so they may load any in-range row.
  const int act_row = (lane < 16) ? (lane >> 1) : 8 + ((lane - 16) >> 1);
  const int kblocks = cols / 256;

  // Two different weight rows per lane: the staging row (this lane dequantises
  // tile row lane/2) and the reading row (this lane holds column col of D, so it
  // carries that weight row's block scales).
  const std::uint8_t* stage_row =
      weights +
      (static_cast<std::size_t>(expert) * out_rows + n_base + (lane >> 1)) * row_bytes;
  const std::uint8_t* read_row =
      weights +
      (static_cast<std::size_t>(expert) * out_rows + n_base + col) * row_bytes;

  std::uint32_t* tile = lds[group];

  for (int row_base = kTileRows * slice; row_base < rows;
       row_base += kTileRows * kSlices) {
    float accf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) accf[j] = 0.0f;
    v8i zero;
#pragma unroll
    for (int j = 0; j < 8; ++j) zero[j] = 0;

    // This lane's A fragment row and its D rows for the whole tile: the scales
    // are per (activation row, block), so they are read once per row tile.
    const int a_local = row_base + act_row;
    const int a_slot = slot_base + (a_local < rows ? a_local : rows - 1);
    const int a_pair = pair_slots[a_slot];
    const int a_index = (a_pair >= 0 && a_pair < pairs) ? a_pair / divisor : 0;
    const std::int8_t* act_values = (QT == kQ8_0) ? q32 : q;
    const std::uint8_t* a_row =
        reinterpret_cast<const std::uint8_t*>(act_values) +
        static_cast<std::size_t>(a_index) * cols;
    int d_index[8];
    const int* d_sums[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int local = row_base + 8 * half_row + j;
      const int slot = slot_base + (local < rows ? local : rows - 1);
      const int pair = pair_slots[slot];
      d_index[j] = (pair >= 0 && pair < pairs) ? pair / divisor : 0;
      // The `dmin * m * sum(q)` term is the K-quants' alone (Q8_0 has no minimum).
      d_sums[j] = (QT == kQ8_0)
                      ? nullptr
                      : sums + static_cast<std::size_t>(d_index[j]) * (kblocks * 8);
    }

    for (int b = 0; b < kblocks; ++b) {
      __threadfence_block();
      if constexpr (kSlices == 1) {
        StageTile<QT>(stage_row + b * kBytes, tile, lane >> 1, lane & 1);
      } else {
        // This warp stages its half of the K range for all 16 tile rows, so the two
        // warps of a group together stage the whole tile with every lane busy.
        StageTilePart<QT>(stage_row + b * kBytes, tile, lane >> 1, slice, 0);
        StageTilePart<QT>(stage_row + b * kBytes, tile, lane >> 1, slice, 1);
      }
      __syncthreads();
      const std::uint32_t* src = tile;
      const std::uint8_t* block = read_row + b * kBytes;

      // Activation scales for this lane's D rows: one per 256-code block for the
      // K-quants, one per 32-code group for Q8_0 (re-read every second mma).
      float act_scale[8];
      if constexpr (QT != kQ8_0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          act_scale[j] = scales[static_cast<std::size_t>(d_index[j]) * kblocks + b];
        }
      }

      // Per-block weight scale data for this lane's weight row.
      float block_scale = 0.0f;
      float block_min = 0.0f;
      if constexpr (QT == kQ6K) {
        const auto* blocks = reinterpret_cast<const BlockQ6K*>(block);
        block_scale = HalfToFloat(blocks->d);
      } else if constexpr (QT == kQ8_0) {
        // Q8_0's scale is per 32-code block, so it is read with each pair of
        // mmas in the loop below rather than once per 256-code group here.
      } else if constexpr (QT == kQ5K) {
        const auto* blocks = reinterpret_cast<const BlockQ5K*>(block);
        block_scale = HalfToFloat(blocks->d);
        block_min = HalfToFloat(blocks->dmin);
      } else {
        const auto* blocks = reinterpret_cast<const BlockQ4K*>(block);
        block_scale = HalfToFloat(blocks->d);
        block_min = HalfToFloat(blocks->dmin);
      }

      // One mma per 16 codes, so 16 per 256-code group for every quant here:
      // Q6_K folds every one, the others fold every second (their group is 32
      // codes) and carry the first half's integer accumulation into the second
      // mma, so the folded integer is the exact 32-code sum.
      v8i acc_prev = zero;
      // The wide tile's second slice already keeps the load pipeline full, so its
      // k-steps are unrolled half as deep: at the 16-row tile's depth the allocator
      // runs out of the 256 VGPRs a 256-thread block leaves and spills.
      constexpr int kStepUnroll = kSlices == 1 ? 16 : 8;
#pragma unroll kStepUnroll
      for (int t = 0; t < 16; ++t) {
        const uint4 bfrag = *reinterpret_cast<const uint4*>(
            src + col * kTileDwords + 4 * (t ^ (col & 7)));
        float weight_scale = 0.0f;
        float weight_bias = 0.0f;
        if constexpr (QT == kQ6K) {
          // Byte loads: a Q6_K block is 210 bytes, so for odd block indices the
          // scale array sits at an address that is not 4-byte aligned.
          weight_scale = block_scale * static_cast<float>(
                                          reinterpret_cast<const std::int8_t*>(
                                              reinterpret_cast<const BlockQ6K*>(block)
                                                  ->scales)[t]);
        } else if constexpr (QT == kQ8_0) {
          // One Q8_0 block per 32 codes, i.e. per pair of mmas: its own d and its
          // own activation scale, so the pair is folded like a K-quant group.
          const std::size_t group_index = static_cast<std::size_t>(8 * b + (t >> 1));
          if ((t & 1) == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              act_scale[j] = scales32[static_cast<std::size_t>(d_index[j]) *
                                          (cols / 32) +
                                      group_index];
            }
          }
          weight_scale =
              HalfToFloat((reinterpret_cast<const BlockQ8_0*>(block) + (t >> 1))->d);
        } else {
          float sc = 0.0f;
          float m = 0.0f;
          const std::uint8_t* scale_bits =
              QT == kQ4K ? reinterpret_cast<const BlockQ4K*>(block)->scales
                         : reinterpret_cast<const BlockQ5K*>(block)->scales;
          Q4ScaleMin(t >> 1, scale_bits, sc, m);
          weight_scale = block_scale * sc;
          weight_bias = block_min * m;
        }
        const bool fold = !kPairFold || ((t & 1) == 1);
        const uint4 afrag =
            *reinterpret_cast<const uint4*>(a_row + 256 * b + 16 * t);
        v8i acc;
        if constexpr (kPairFold) {
          acc = MmaIu8(afrag, bfrag, (t & 1) != 0 ? acc_prev : zero);
          acc_prev = acc;
        } else {
          acc = MmaIu8(afrag, bfrag, zero);
        }
        if (!fold) continue;

        const int group_index = (QT == kQ6K) ? t : (t >> 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float value = weight_scale * static_cast<float>(acc[j]);
          if constexpr (QT == kQ4K || QT == kQ5K) {
            value -= weight_bias * static_cast<float>(d_sums[j][b * 8 + group_index]);
          }
          accf[j] = fmaf(value, act_scale[j], accf[j]);
        }
      }
    }

    if (!warp_active) continue;
    // D: lane L, dword j -> row 8*(L/16) + j of the tile, column n0 + L%16.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int local = row_base + 8 * half_row + j;
      if (local >= rows) continue;
      const int pair = pair_slots[slot_base + local];
      if (pair < 0 || pair >= pairs) continue;
      y[static_cast<std::size_t>(pair) * y_stride + n0 + col] = accf[j];
    }
  }
}

/// Batched form of the quantized dot: `out[m][row] = dot(W[row], X[m])` for up
/// to `kMaxBatch` tokens. One block per row, so each weight block is read once
/// and reused across the batch -- that is what makes prefill pay, because the
/// weights stop being read once per token.
constexpr int kMaxGemmBatch = 8;

__global__ void QuantizeGemmActivationsKernel(const float* x, int batch, int cols,
                                              int x_stride) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;  // 256-block index
  const int m = blockIdx.y;
  if (m >= batch || b >= cols / 256) {
    return;
  }
  const float* row = x + static_cast<std::size_t>(m) * x_stride + b * 256;
  float amax = 0.0f;
  for (int j = 0; j < 256; ++j) {
    const float v = fabsf(row[j]);
    amax = v > amax ? v : amax;
  }
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  g_gemm_s[m * (kPreparedCols / 256) + b] = scale;
  signed char* quantized = g_gemm_q + static_cast<std::size_t>(m) * kPreparedCols +
                           b * 256;
  for (int j = 0; j < 256; ++j) {
    int a = __float2int_rn(row[j] * inverse);
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    quantized[j] = static_cast<signed char>(a);
  }
  int* sums = g_gemm_sum + static_cast<std::size_t>(m) * (kPreparedCols / 32) + b * 8;
  for (int g = 0; g < 8; ++g) {
    int total = 0;
    for (int j = 0; j < 32; ++j) {
      total += static_cast<int>(quantized[g * 32 + j]);
    }
    sums[g] = total;
  }
}

// The Q8_0 activation granularity (one scale per 32 values) over a token tile.
__global__ void QuantizeGemmActivations32Kernel(const float* x, int batch, int cols,
                                                int x_stride) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;  // 32-block index
  const int m = blockIdx.y;
  if (m >= batch || b >= cols / 32) {
    return;
  }
  const float* row = x + static_cast<std::size_t>(m) * x_stride + b * 32;
  float amax = 0.0f;
  for (int j = 0; j < 32; ++j) {
    amax = fmaxf(amax, fabsf(row[j]));
  }
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  g_gemm_s32[m * (kPreparedCols / 32) + b] = scale;
  signed char* dst = g_gemm_q + static_cast<std::size_t>(m) * kPreparedCols + b * 32;
  for (int j = 0; j < 32; ++j) {
    int a = __float2int_rn(row[j] * inverse);
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    dst[j] = static_cast<signed char>(a);
  }
}

// ---------------------------------------------------------------------------
// Dense fp16 tile GEMM (`LING3_GEMM_F16`): the router `ffn_gate_inp`, the KDA
// `ssm_beta` and the MLA `attn_gate` projections are stored F32 in this GGUF, so the
// chunk path ran them through `GemmDotRowWideF32Kernel`: 32 tokens per weight read, on
// the vector ALUs, 4 bytes per weight. Their arithmetic is negligible (0.05 GFLOP of the
// pass's 22.7 TOPs) and their weight traffic is not, so the fix is both halves of the
// byte count: cast them to fp16 once at load (210 MB -> 105 MB) and give them a 64-row
// activation tile, so a weight is read once per 64 tokens instead of once per 32.
//
// The fp16 B operand needs no repacking: lane `c` of a warp carries output column `c`'s
// 16 k values and lane `c + 16` carries the same ones (the split is by D row half, not
// replication -- see src/hip/wmma_f16.hip), and an fp16 weight row is contiguous in k, so
// both lanes read the same 32 bytes of the row. The A operand is the exception: only 16
// of 32 lanes hold a row, at 16 halves each, so each lane converts its own 16 floats out
// of the activations. That is 4x the activation traffic per block the LDS staging would
// use, and it is L2-resident (a 64-row tile is 0.6 MB), so the kernel keeps no LDS and no
// barriers: every warp owns 16 output columns and 4 slices of 16 rows, and the weight
// fragment it loads for a k-step feeds all four MMAs.
constexpr int kF16Cols = 4 * wmma_f16::kSide;    // output columns per block (4 warps)
constexpr int kF16Slices = 4;                    // 16-row MMA slices per warp
constexpr int kF16Rows = kF16Slices * wmma_f16::kSide;  // activation rows per tile

__global__ void GemmF16TileKernel(const std::uint16_t* weights, const float* x, float* y,
                                  int rows, int cols, int batch, int x_stride,
                                  int y_stride) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col_in_tile = lane & 15;  // B: this lane's output column
  const int row_half = lane >> 4;     // B: which half of the D rows it feeds
  // A: row r sits in lane 2r (r < 8) and 2r + 1 (r >= 8); the other lanes are ignored by
  // the hardware, so they may load any in-range row.
  const int act_row = (lane < 16) ? (lane >> 1) : 8 + ((lane - 16) >> 1);
  const int n = blockIdx.x * kF16Cols + wmma_f16::kSide * warp + col_in_tile;
  const int m0 = blockIdx.y * kF16Rows;
  // A tail column tile clamps to the last row and drops its stores.
  const int read_n = n < rows ? n : rows - 1;
  const std::uint16_t* const wrow =
      weights + static_cast<std::size_t>(read_n) * static_cast<std::size_t>(cols);

  const float* a_rows[kF16Slices];
  wmma_f16::v8f acc[kF16Slices];
#pragma unroll
  for (int s = 0; s < kF16Slices; ++s) {
    const int token = m0 + wmma_f16::kSide * s + act_row;
    a_rows[s] = x + static_cast<std::size_t>(token < batch ? token : batch - 1) * x_stride;
#pragma unroll
    for (int f = 0; f < wmma_f16::kDFloats; ++f) acc[s][f] = 0.0f;
  }

  const int ksteps = cols / wmma_f16::kSide;
  for (int t = 0; t < ksteps; ++t) {
    wmma_f16::v16h bfrag;
    std::memcpy(&bfrag, wrow + wmma_f16::kHalfPerLane * t, sizeof(bfrag));
#pragma unroll
    for (int s = 0; s < kF16Slices; ++s) {
      const float* source = a_rows[s] + wmma_f16::kHalfPerLane * t;
      wmma_f16::v16h afrag;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(source + 4 * i);
        afrag[4 * i + 0] = static_cast<_Float16>(v.x);
        afrag[4 * i + 1] = static_cast<_Float16>(v.y);
        afrag[4 * i + 2] = static_cast<_Float16>(v.z);
        afrag[4 * i + 3] = static_cast<_Float16>(v.w);
      }
      acc[s] = wmma_f16::MmaF16(afrag, bfrag, acc[s]);
    }
  }

  if (n >= rows) return;
  // D: (lane L, float f) = row 8*(L/16) + f, column L % 16 of the slice.
#pragma unroll
  for (int s = 0; s < kF16Slices; ++s) {
    const int token = m0 + wmma_f16::kSide * s + 8 * row_half;
    if (token >= batch) continue;
#pragma unroll
    for (int f = 0; f < wmma_f16::kDFloats; ++f) {
      if (token + f >= batch) continue;
      y[static_cast<std::size_t>(token + f) * y_stride + n] = acc[s][f];
    }
  }
}

// One warp per token, all reading the same weight row. Using the GEMV dot
// also preserves its lane-local accumulation order before the warp reduction.
template <int TYPE>
__global__ void GemmDotRowKernel(const std::uint8_t* weights, const float* x, float* y,
                             int cols, int row_bytes, int x_stride, int y_stride) {
  const int token = threadIdx.x / 32;
  const auto* row = weights + static_cast<std::size_t>(blockIdx.x) * row_bytes;
  const float sum = DotRow<TYPE>(row, x + token * x_stride, cols);
  if ((threadIdx.x & 31) == 0) {
    y[token * y_stride + blockIdx.x] = sum;
  }
}

// The F32 wide tile: one warp per output row and 32 tokens per launch, so a weight row
// is read once per 32 tokens instead of once per `kMaxGemmBatch` (8). Lane `L`
// accumulates `i = L, L+32, ...` and the warp reduces with DotRow's shuffle tree, so each
// token's value is bit-identical to `GemmDotRowKernel<kF32>` -- the tile only changes how
// many tokens share a weight read.
// The token tile is read straight from global, not staged in LDS: the block's warps walk
// the same 4 KB window of the tile per column step, so L1 serves the reuse, while an LDS
// stage needs a block-wide barrier per staged chunk and serialises the whole block behind
// one global load round per chunk.
constexpr int kF32WideTokens = 32;   // tokens per tile (= kGemmWideBatch)
constexpr int kF32WideWarps = 8;     // output rows per block
static_assert(kF32WideTokens == kGemmWideBatch, "one tile per wide GEMM slice");

__global__ void GemmDotRowWideF32Kernel(const float* weights, const float* x, float* y,
                                        int rows, int cols, int x_stride, int y_stride) {
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * kF32WideWarps + (threadIdx.x >> 5);
  if (row >= rows) {
    return;
  }
  const float* weight_row = weights + static_cast<std::size_t>(row) * cols;
  float sum[kF32WideTokens];
#pragma unroll
  for (int t = 0; t < kF32WideTokens; ++t) {
    sum[t] = 0.0f;
  }
  for (int i = lane; i < cols; i += 32) {
    const float weight = weight_row[i];
#pragma unroll
    for (int t = 0; t < kF32WideTokens; ++t) {
      sum[t] += weight * x[static_cast<std::size_t>(t) * x_stride + i];
    }
  }
#pragma unroll
  for (int t = 0; t < kF32WideTokens; ++t) {
    sum[t] = WarpSum(sum[t]);
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < kF32WideTokens; ++t) {
      y[static_cast<std::size_t>(t) * y_stride + row] = sum[t];
    }
  }
}

template <int TYPE, int BATCH>
__global__ void GemmKernel(const std::uint8_t* weights, const float* x, float* y,
                           int rows, int cols, int row_bytes, int batch,
                           int x_stride, int y_stride) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const std::uint8_t* weight_row =
      weights + static_cast<std::size_t>(row) * row_bytes;
  float accumulator[BATCH];
#pragma unroll
  for (int m = 0; m < BATCH; ++m) {
    accumulator[m] = 0.0f;
  }
  if constexpr (TYPE == kQ4K) {
    // Same arithmetic as the per-row Q4_K dot: per 32-value group, the weight is
    // d*sc*code - dmin*m, and the activations are quantized per 256-block.
    const auto* blocks = reinterpret_cast<const BlockQ4K*>(weight_row);
    for (int b = threadIdx.x; b < cols / 256; b += blockDim.x) {
      const float d = HalfToFloat(blocks[b].d);
      const float dmin = HalfToFloat(blocks[b].dmin);
      for (int g = 0; g < 8; ++g) {
        float sc = 0.0f;
        float m_min = 0.0f;
        Q4ScaleMin(g, blocks[b].scales, sc, m_min);
        const float weight_scale = d * sc;
        const float weight_min = dmin * m_min;
        for (int i = 0; i < 32; ++i) {
          const int j = b * 256 + g * 32 + i;
          const int code = Q4Code(blocks[b], g * 32 + i);
          const float weight = weight_scale * static_cast<float>(code) - weight_min;
#pragma unroll
          for (int m = 0; m < BATCH; ++m) {
            accumulator[m] += weight * static_cast<float>(
                static_cast<int>(g_gemm_q[m * kPreparedCols + j]));
          }
        }
      }
#pragma unroll
      for (int m = 0; m < BATCH; ++m) {
        accumulator[m] *= g_gemm_s[m * (kPreparedCols / 256) + b];
      }
    }
  } else if constexpr (TYPE == kQ6K) {
    const auto* blocks = reinterpret_cast<const BlockQ6K*>(weight_row);
    for (int b = threadIdx.x; b < cols / 256; b += blockDim.x) {
      const float d = HalfToFloat(blocks[b].d);
      for (int g = 0; g < 16; ++g) {
        const int half = g / 8;
        const int segment = (g % 8) / 2;
        const int lane_base = (g * 16) % 32;
        const std::uint8_t* ql = blocks[b].ql + half * 64 + (segment % 2) * 32;
        const int ql_shift = (segment / 2) * 4;
        const int qh_shift = segment * 2;
        const float group_scale = d * static_cast<float>(blocks[b].scales[g]);
        for (int i = 0; i < 16; ++i) {
          const int j = b * 256 + g * 16 + i;
          const int lane = lane_base + i;
          const int low = (ql[lane] >> ql_shift) & 0x0F;
          const int high = (blocks[b].qh[half * 32 + lane] >> qh_shift) & 0x03;
          const int code = ((high << 4) | low) - 32;
          const float weight = group_scale * static_cast<float>(code);
#pragma unroll
          for (int m = 0; m < BATCH; ++m) {
            accumulator[m] += weight * static_cast<float>(
                static_cast<int>(g_gemm_q[m * kPreparedCols + j]));
          }
        }
      }
#pragma unroll
      for (int m = 0; m < BATCH; ++m) {
        accumulator[m] *= g_gemm_s[m * (kPreparedCols / 256) + b];
      }
    }
  } else {
    // K-quants go through the dequantising value functions, which are already
    // validated against Gufo's reference.
    for (int b = threadIdx.x; b < cols / 256; b += blockDim.x) {
      const auto* block = reinterpret_cast<const BlockQ4K*>(weight_row) + b;
      for (int j = 0; j < 256; ++j) {
        const float weight = TYPE == kQ4K
                                 ? Q4Value(*reinterpret_cast<const BlockQ4K*>(
                                       reinterpret_cast<const BlockQ4K*>(weight_row) + b),
                                           j)
                                 : 0.0f;
        const int k = b * 256 + j;
        for (int m = 0; m < batch; ++m) {
          accumulator[m] += weight * x[m * x_stride + k];
        }
      }
      (void)block;
    }
  }
  // Deterministic reduction: per-warp partials, then a fixed-order sum by lane 0
  // of each warp, which writes its own token's result.
  __shared__ float warp_sums[BATCH][8];
#pragma unroll
  for (int m = 0; m < BATCH; ++m) {
    float value = accumulator[m];
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down(value, offset);
    }
    if ((threadIdx.x & 31) == 0) {
      warp_sums[m][threadIdx.x >> 5] = value;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int m = 0; m < batch; ++m) {
      float total = 0.0f;
      for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w) {
        total += warp_sums[m][w];
      }
      y[m * y_stride + row] = total;
    }
  }
}

/// Wide Q8_0 tile: 32 tokens per launch, four warps per output row so the row's
/// weight blocks are fetched once per tile and each warp applies them to eight
/// tokens. Every token
/// keeps `DotRow<kQ8_0>`'s chain exactly -- lane-strided blocks, the prepared
/// per-32-value activation, `d * scale * total`, then the same shuffle tree -- so a
/// row's value does not depend on how many tokens share the launch. `act_row` is the
/// prepared-buffer row of its token 0 (`PreparedActivations`: a whole norm quantised once,
/// so several launches read windows of it), 0 when this launch quantised its own tile.
constexpr int kGemmWideRowsPerBlock = 2;      // 8 warps / 4 warps per row
constexpr int kGemmWideTokensPerWarp = 8;     // 4 warps x 8 = 32 tokens per row

__global__ void GemmWideQ8_0Kernel(const std::uint8_t* weights, float* y, int rows,
                                   int cols, int row_bytes, int batch, int y_stride,
                                   int act_row) {
  const int row = blockIdx.x * kGemmWideRowsPerBlock + (threadIdx.x >> 7);
  if (row >= rows) {
    return;
  }
  const int group = (threadIdx.x >> 5) & 3;
  const int lane = threadIdx.x & 31;
  const auto* blocks = reinterpret_cast<const BlockQ8_0*>(
      weights + static_cast<std::size_t>(row) * row_bytes);
  float accumulator[kGemmWideTokensPerWarp];
#pragma unroll
  for (int g = 0; g < kGemmWideTokensPerWarp; ++g) {
    accumulator[g] = 0.0f;
  }
  const int count = cols / 32;
  for (int b = lane; b < count; b += 32) {
    const float d = HalfToFloat(blocks[b].d);
    const std::int8_t* q = blocks[b].qs;
#pragma unroll
    for (int g = 0; g < kGemmWideTokensPerWarp; ++g) {
      const int m = act_row + group * kGemmWideTokensPerWarp + g;
      const signed char* a =
          g_gemm_q + static_cast<std::size_t>(m) * kPreparedCols + b * 32;
      int total = 0;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        total += static_cast<int>(q[j]) * static_cast<int>(a[j]);
      }
      accumulator[g] += d * g_gemm_s32[m * (kPreparedCols / 32) + b] *
                        static_cast<float>(total);
    }
  }
#pragma unroll
  for (int g = 0; g < kGemmWideTokensPerWarp; ++g) {
    const int m = group * kGemmWideTokensPerWarp + g;
    float value = accumulator[g];
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down(value, offset);
    }
    if (lane == 0 && m < batch) {
      y[m * y_stride + row] = value;
    }
  }
}

/// Quantizes activations in 256-wide blocks (the Q8_K shape llama.cpp uses for
/// K-quants) into caller-owned buffers, for the batched/prepared-activation
/// paths. Each thread owns one block, so it also owns that block's scale.
__global__ void QuantizeActivationsKernel(const float* x, int blocks,
                                          signed char* values, float* scales) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  float amax = 0.0f;
  for (int j = 0; j < 256; ++j) {
    const float v = fabsf(x[b * 256 + j]);
    amax = v > amax ? v : amax;
  }
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  scales[b] = scale;
  for (int j = 0; j < 256; ++j) {
    int a = __float2int_rn(x[b * 256 + j] * inverse);
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    values[b * 256 + j] = static_cast<signed char>(a);
  }
}

/// K-quant GEMV against activations that were quantized once by
/// LaunchQuantizeActivations. Must reproduce the per-row path exactly (both use
/// the same activation rounding); the operator suite asserts that.
template <int TYPE>
__global__ void GemvPreparedKernel(const std::uint8_t* weights,
                                   const signed char* values, const float* scales,
                                   float* y, int rows, int cols, int row_bytes) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= rows) {
    return;
  }
  const std::uint8_t* row = weights + static_cast<std::size_t>(warp) * row_bytes;
  float sum = 0.0f;
  if constexpr (TYPE == kQ4K) {
    const auto* blocks = reinterpret_cast<const BlockQ4K*>(row);
    for (int b = threadIdx.x & 31; b < cols / 256; b += 32) {
      const float d = HalfToFloat(blocks[b].d);
      const float dmin = HalfToFloat(blocks[b].dmin);
      float inner = 0.0f;
      for (int g = 0; g < 8; ++g) {
        int sum_qa = 0;
        int sum_a = 0;
        for (int i = 0; i < 32; ++i) {
          const int j = g * 32 + i;
          const int a = static_cast<int>(values[b * 256 + j]);
          sum_qa += Q4Code(blocks[b], j) * a;
          sum_a += a;
        }
        float sc = 0.0f;
        float m = 0.0f;
        Q4ScaleMin(g, blocks[b].scales, sc, m);
        inner += d * sc * static_cast<float>(sum_qa) -
                 dmin * m * static_cast<float>(sum_a);
      }
      sum += inner * scales[b];
    }
  } else if constexpr (TYPE == kQ8_0) {
    // Prepared Q8_0 dot against 32-value activation quantisation: identical arithmetic to
    // DotRow<kQ8_0>, with the activation quantised once per matvec instead of per output row.
    const auto* blocks = reinterpret_cast<const BlockQ8_0*>(row);
    for (int b = threadIdx.x & 31; b < cols / 32; b += 32) {
      int total = 0;
      for (int j = 0; j < 32; ++j) {
        total += static_cast<int>(blocks[b].qs[j]) * static_cast<int>(values[b * 32 + j]);
      }
      sum += HalfToFloat(blocks[b].d) * scales[b] * static_cast<float>(total);
    }
  } else if constexpr (TYPE == kQ6K) {
    const auto* blocks = reinterpret_cast<const BlockQ6K*>(row);
    for (int b = threadIdx.x & 31; b < cols / 256; b += 32) {
      const float d = HalfToFloat(blocks[b].d);
      float inner = 0.0f;
      for (int g = 0; g < 16; ++g) {
        const int half = g / 8;
        const int segment = (g % 8) / 2;
        const int lane_base = (g * 16) % 32;
        const std::uint8_t* ql = blocks[b].ql + half * 64 + (segment % 2) * 32;
        const int ql_shift = (segment / 2) * 4;
        const int qh_shift = segment * 2;
        int total = 0;
        for (int i = 0; i < 16; ++i) {
          const int j = g * 16 + i;
          const int lane = lane_base + i;
          const int low = (ql[lane] >> ql_shift) & 0x0F;
          const int high = (blocks[b].qh[half * 32 + lane] >> qh_shift) & 0x03;
          total += (((high << 4) | low) - 32) * static_cast<int>(values[b * 256 + j]);
        }
        inner += d * static_cast<float>(blocks[b].scales[g]) *
                 static_cast<float>(total);
      }
      sum += inner * scales[b];
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down(sum, offset);
  }
  if ((threadIdx.x & 31) == 0) {
    y[warp] = sum;
  }
}

/// Four signed int8 products per instruction (`v_dot4_i32_i8`): result = c + a[0]*b[0] + ...
/// for the four packed int8 lanes. The toolchain's `__builtin_amdgcn_sdot4` needs a target
/// feature that is unavailable for gfx1151 here, and forcing it on produced wrong numbers
/// (IMPROVEMENTS.md); the inline asm is the route the expert bench verified by disassembly.
__device__ __forceinline__ int VDot4I32I8(int a, int b, int c) {
  int result;
  asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(result) : "v"(a), "v"(b), "v"(c));
  return result;
}

/// Q8_0's 34-byte blocks split into a structure of arrays: every block's fp16 scale in
/// `scales`, every block's 32 codes verbatim in `codes` at a 32-byte stride. The codes and
/// the scale *bits* are copied, never converted, so the repack is byte-faithful.
__global__ void RepackQ8_0SoaKernel(const std::uint8_t* weights, int blocks,
                                    std::uint16_t* scales, std::int8_t* codes) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  const auto* block = reinterpret_cast<const BlockQ8_0*>(weights) + b;
  scales[b] = block->d;
  std::int8_t* target = codes + static_cast<std::size_t>(b) * 32;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    target[j] = block->qs[j];
  }
}

/// `GemvPreparedKernel<kQ8_0>` with the shared expert's epilogue folded in, so the 768- and
/// 2 560-element elementwise kernels it would otherwise need are not separate launches:
///
///   epi 0  y[row] = sum                       (the plain dot)
///   epi 1  y[row] = aux[row] + sum            (`AxpyKernel(y, aux, 1.0f)`: the residual add)
///   epi 2  y[row] = silu(aux[row]) * sum      (`SiluMulIntoKernel`: the gate's silu times this
///                                              dot's product)
///
/// Both epilogues add or multiply the two same operands the separate kernels do, in the same
/// float expressions (`a + b` and `v / (1 + expf(-v)) * s`), so the results are bit-identical.
/// `aux` may alias `y` (the up dot reads the gate row it overwrites).
__global__ void __launch_bounds__(kThreads) GemvPreparedQ8EpiKernel(
    const std::uint8_t* weights, const signed char* values, const float* scales,
    float* y, int rows, int cols, int row_bytes, const float* aux, int epi) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= rows) {
    return;
  }
  const std::uint8_t* row =
      weights + static_cast<std::size_t>(warp) * row_bytes;
  const auto* blocks = reinterpret_cast<const BlockQ8_0*>(row);
  float sum = 0.0f;
  for (int b = threadIdx.x & 31; b < cols / 32; b += 32) {
    int total = 0;
    for (int j = 0; j < 32; ++j) {
      total += static_cast<int>(blocks[b].qs[j]) * static_cast<int>(values[b * 32 + j]);
    }
    sum += HalfToFloat(blocks[b].d) * scales[b] * static_cast<float>(total);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down(sum, offset);
  }
  if ((threadIdx.x & 31) == 0) {
    if (epi == 1) {
      y[warp] = aux[warp] + sum;
    } else if (epi == 2) {
      const float v = aux[warp];
      y[warp] = (v / (1.0f + expf(-v))) * sum;
    } else {
      y[warp] = sum;
    }
  }
}

/// Two rows against one weight read: the same Q8_0 prepared dot for two prepared
/// activations, with the block's 34 bytes loaded once and each row's integer sum computed
/// from them. Per row the arithmetic is `GemvPreparedKernel<kQ8_0>`'s exactly -- the same
/// lane-to-block map, the same per-block `total`, the same `d * scale * total` fold and the
/// same `__shfl_down` tree -- so `y[0]` and `y[1]` are bit-identical to two single-row
/// launches; what changes is that the weight stream is read once for both.
__global__ void __launch_bounds__(kThreads) GemvPreparedPairKernel(
    const std::uint8_t* weights, const signed char* values0, const float* scales0,
    const signed char* values1, const float* scales1, float* y0, float* y1, int rows,
    int cols, int row_bytes) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= rows) {
    return;
  }
  const std::uint8_t* row = weights + static_cast<std::size_t>(warp) * row_bytes;
  const auto* blocks = reinterpret_cast<const BlockQ8_0*>(row);
  float sum0 = 0.0f;
  float sum1 = 0.0f;
  for (int b = threadIdx.x & 31; b < cols / 32; b += 32) {
    // Both rows' 32 activations are 32-byte aligned, so they are two 128-bit loads each instead
    // of 32 byte loads: the pair's cost is issue-bound, and the activation side is half of it.
    const auto* act0 = reinterpret_cast<const uint4*>(values0 + static_cast<std::size_t>(b) * 32);
    const auto* act1 = reinterpret_cast<const uint4*>(values1 + static_cast<std::size_t>(b) * 32);
    const std::uint32_t words0[8] = {act0[0].x, act0[0].y, act0[0].z, act0[0].w,
                                     act0[1].x, act0[1].y, act0[1].z, act0[1].w};
    const std::uint32_t words1[8] = {act1[0].x, act1[0].y, act1[0].z, act1[0].w,
                                     act1[1].x, act1[1].y, act1[1].z, act1[1].w};
    // The codes are 32 contiguous bytes at a 34-byte stride, so they cannot be four-byte loaded in
    // place. Assembling them from the aligned words that cover them (nine loads, a shift-and-or per
    // word) and taking four codes an instruction measured *slower* than these byte loads: the bytes
    // are L1-resident and the divergent shift costs more than the loads it saves. The activation
    // loads above are where the pair's issue cost actually was.
    int total0 = 0;
    int total1 = 0;
    const std::int8_t* qs = blocks[b].qs;
    for (int j = 0; j < 32; ++j) {
      const int code = static_cast<int>(qs[j]);
      const int a0 = static_cast<int>(words0[j / 4] << (24 - 8 * (j % 4))) >> 24;
      const int a1 = static_cast<int>(words1[j / 4] << (24 - 8 * (j % 4))) >> 24;
      total0 += code * a0;
      total1 += code * a1;
    }
    const float d = HalfToFloat(blocks[b].d);
    sum0 += d * scales0[b] * static_cast<float>(total0);
    sum1 += d * scales1[b] * static_cast<float>(total1);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_down(sum0, offset);
    sum1 += __shfl_down(sum1, offset);
  }
  if ((threadIdx.x & 31) == 0) {
    y0[warp] = sum0;
    y1[warp] = sum1;
  }
}

/// The pair over the repacked layout: two rows share each block's codes, four integer products an
/// instruction. The pair dot is ALU-bound -- it does twice the integer work per weight byte that a
/// single row does, which took it from the single row's 316 GB/s to 185 -- and `v_dot4_i32_i8`
/// quarters that work. The per-block integer total is the same sum (integer addition is
/// associative, and the four chains are summed in `GemvPreparedDot4Kernel`'s order), so each row's
/// output is bit-identical to `GemvPreparedPairKernel`'s.
__global__ void __launch_bounds__(kThreads) GemvPreparedPairDot4Kernel(
    const std::uint16_t* scales, const std::int8_t* codes, const signed char* values0,
    const float* scales0, const signed char* values1, const float* scales1, float* y0,
    float* y1, int rows, int cols) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= rows) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int count = cols / 32;
  const std::uint16_t* row_scales = scales + static_cast<std::size_t>(warp) * count;
  const std::int8_t* row_codes = codes + static_cast<std::size_t>(warp) * count * 32;
  float sum0 = 0.0f;
  float sum1 = 0.0f;
  for (int b = lane; b < count; b += 32) {
    const int* q = reinterpret_cast<const int*>(row_codes + static_cast<std::size_t>(b) * 32);
    const int* a0 = reinterpret_cast<const int*>(values0 + static_cast<std::size_t>(b) * 32);
    const int* a1 = reinterpret_cast<const int*>(values1 + static_cast<std::size_t>(b) * 32);
    int p0 = 0;
    int p1 = 0;
    int p2 = 0;
    int p3 = 0;
    int r0 = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
#pragma unroll
    for (int k = 0; k < 8; k += 4) {
      p0 = VDot4I32I8(q[k + 0], a0[k + 0], p0);
      p1 = VDot4I32I8(q[k + 1], a0[k + 1], p1);
      p2 = VDot4I32I8(q[k + 2], a0[k + 2], p2);
      p3 = VDot4I32I8(q[k + 3], a0[k + 3], p3);
      r0 = VDot4I32I8(q[k + 0], a1[k + 0], r0);
      r1 = VDot4I32I8(q[k + 1], a1[k + 1], r1);
      r2 = VDot4I32I8(q[k + 2], a1[k + 2], r2);
      r3 = VDot4I32I8(q[k + 3], a1[k + 3], r3);
    }
    const int total0 = (p0 + p1) + (p2 + p3);
    const int total1 = (r0 + r1) + (r2 + r3);
    const float d = HalfToFloat(row_scales[b]);
    sum0 += d * scales0[b] * static_cast<float>(total0);
    sum1 += d * scales1[b] * static_cast<float>(total1);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_down(sum0, offset);
    sum1 += __shfl_down(sum1, offset);
  }
  if (lane == 0) {
    y0[warp] = sum0;
    y1[warp] = sum1;
  }
}

/// The Q8_0 prepared dot over the repacked layout. Identical arithmetic to
/// `GemvPreparedKernel<kQ8_0>` -- the per-block integer product sums are exact, so the
/// instruction that computes them cannot change the result -- with four independent
/// accumulator chains over the eight packed words of a block.
__global__ void __launch_bounds__(kThreads) GemvPreparedDot4Kernel(
    const std::uint16_t* scales, const std::int8_t* codes, const signed char* values,
    const float* value_scales, float* y, int rows, int cols) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= rows) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const int count = cols / 32;
  const std::uint16_t* row_scales = scales + static_cast<std::size_t>(warp) * count;
  const std::int8_t* row_codes = codes + static_cast<std::size_t>(warp) * count * 32;
  float sum = 0.0f;
  for (int b = lane; b < count; b += 32) {
    const int* q = reinterpret_cast<const int*>(row_codes + static_cast<std::size_t>(b) * 32);
    const int* a = reinterpret_cast<const int*>(values + static_cast<std::size_t>(b) * 32);
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    int c3 = 0;
#pragma unroll
    for (int k = 0; k < 8; k += 4) {
      c0 = VDot4I32I8(q[k + 0], a[k + 0], c0);
      c1 = VDot4I32I8(q[k + 1], a[k + 1], c1);
      c2 = VDot4I32I8(q[k + 2], a[k + 2], c2);
      c3 = VDot4I32I8(q[k + 3], a[k + 3], c3);
    }
    const int total = (c0 + c1) + (c2 + c3);
    sum += HalfToFloat(row_scales[b]) * value_scales[b] * static_cast<float>(total);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down(sum, offset);
  }
  if (lane == 0) {
    y[warp] = sum;
  }
}

__global__ void RmsNormKernel(const float* x, std::size_t x_stride, const float* weight,
                              float* y, std::size_t y_stride, int rows, int cols,
                              float eps) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const float* source = x + static_cast<std::size_t>(row) * x_stride;
  float* target = y + static_cast<std::size_t>(row) * y_stride;
  // Deterministic reduction: per-warp sums in shared memory, then a fixed-order
  // sum by thread 0. atomicAdd made the result depend on warp arrival order,
  // which flipped tokens at 0.02 logit margins (see notes/engine-plan.md).
  __shared__ float warp_sums[32];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    sum += source[i] * source[i];
  }
  sum = WarpSum(sum);
  if ((threadIdx.x & 31) == 0) {
    warp_sums[threadIdx.x >> 5] = sum;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>((blockDim.x + 31) / 32); ++w) {
    total += warp_sums[w];
  }
  const float scale = rsqrtf(total / static_cast<float>(cols) + eps);
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    target[i] = source[i] * scale * weight[i];
  }
}

/// RmsNorm and the 32-value (Q8_0) activation quantisation in one launch. The normalised
/// value is computed once -- the same expression `RmsNormKernel` stores, so `y` is
/// bit-identical -- and the quantiser sees exactly those values, so `values`/`scales` match
/// a separate `LaunchQuantizeActivations32(y)` byte for byte. One launch instead of two, and
/// the redundant re-quantisations of the same vector in the layer prologue can be dropped.
__global__ void RmsNormQuant32Kernel(const float* x, std::size_t x_stride,
                                     const float* weight, float* y,
                                     std::size_t y_stride, signed char* values,
                                     float* scales, int rows, int cols, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const float* source = x + static_cast<std::size_t>(row) * x_stride;
  float* target = y + static_cast<std::size_t>(row) * y_stride;
  __shared__ float warp_sums[32];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    sum += source[i] * source[i];
  }
  sum = WarpSum(sum);
  if ((threadIdx.x & 31) == 0) {
    warp_sums[threadIdx.x >> 5] = sum;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>((blockDim.x + 31) / 32); ++w) {
    total += warp_sums[w];
  }
  const float inverse_rms = rsqrtf(total / static_cast<float>(cols) + eps);
  const int count = cols / 32;
  for (int b = threadIdx.x; b < count; b += blockDim.x) {
    float normalized[32];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int i = b * 32 + j;
      normalized[j] = source[i] * inverse_rms * weight[i];
      target[i] = normalized[j];
      amax = fmaxf(amax, fabsf(normalized[j]));
    }
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inverse = 1.0f / scale;
    for (int j = 0; j < 32; ++j) {
      int a = __float2int_rn(normalized[j] * inverse);
      a = a > 127 ? 127 : (a < -127 ? -127 : a);
      values[b * 32 + j] = static_cast<signed char>(a);
    }
    scales[b] = scale;
  }
}

/// `RmsNormKernel`, `MulSigmoidKernel` and `QuantizeActivations32Kernel` over one `[rows][cols]`
/// buffer in one launch: the KDA output gate's whole epilogue, where `cols` is one head's 128
/// channels and `rows` the head count. The norm keeps `RmsNormKernel`'s reduction (128 threads
/// stride by 1, the same shuffle tree, the warps summed in order), the gate multiply is
/// `MulSigmoidKernel`'s `v * 1/(1+expf(-gate))`, and each 32-value group is quantised exactly as
/// `QuantizeActivations32Kernel` does (amax over the group -- a maximum, so a tree and a serial
/// scan agree -- `amax / 127`, `__float2int_rn(v * (1/scale))` with the same clamp). `y` is the
/// gated value the output projection's float path reads, and the 16 KB never leaves registers.
__global__ void RmsNormMulSigmoidQuant32Kernel(const float* x, const float* weight,
                                               const float* gate, float* y,
                                               signed char* values, float* scales,
                                               int rows, int cols, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const float* source = x + static_cast<std::size_t>(row) * cols;
  float* target = y + static_cast<std::size_t>(row) * cols;
  __shared__ float warp_sums[32];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    sum += source[i] * source[i];
  }
  sum = WarpSum(sum);
  if ((threadIdx.x & 31) == 0) {
    warp_sums[threadIdx.x >> 5] = sum;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>((blockDim.x + 31) / 32); ++w) {
    total += warp_sums[w];
  }
  const float scale = rsqrtf(total / static_cast<float>(cols) + eps);
  // `gate` is the flat [rows][cols] gate projection, i.e. this row's slice starts at
  // row * cols -- not at 0, which is what the first version read for every head.
  const float* const gate_row = gate + static_cast<std::size_t>(row) * cols;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    const float normalized = source[i] * scale * weight[i];
    target[i] = normalized * (1.0f / (1.0f + expf(-gate_row[i])));
  }
  __syncthreads();
  // One warp per 32-value group: the group's maximum is a warp reduction and lane `j` owns the
  // group's value `j`, so the codes and the scale are the shipped quantiser's.
  const int groups = cols / 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  for (int b = warp; b < groups; b += static_cast<int>(blockDim.x / 32)) {
    const int index = b * 32 + lane;
    const float value = target[index];
    const float block_amax = WarpMax(fabsf(value));
    const float group_scale = block_amax > 0.0f ? block_amax / 127.0f : 1.0f;
    int a = __float2int_rn(value * (1.0f / group_scale));
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    values[static_cast<std::size_t>(row) * cols + index] = static_cast<signed char>(a);
    if (lane == 0) {
      scales[static_cast<std::size_t>(row) * groups + b] = group_scale;
    }
  }
}

__global__ void SiluKernel(const float* x, float* y, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float v = x[i];
    y[i] = v / (1.0f + expf(-v));
  }
}

/// `act = silu(act) * up`: `SiluKernel`'s expression on the same value, multiplied by `up`
/// in the same launch. One launch instead of two, and no round trip of the gated activation
/// between them.
__global__ void SiluMulIntoKernel(float* act, const float* up, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float v = act[i];
    const float silu = v / (1.0f + expf(-v));
    act[i] = silu * up[i];
  }
}

__global__ void SiluMulKernel(const float* x, const float* gate, float* y,
                              std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float v = x[i];
    y[i] = (v / (1.0f + expf(-v))) * (1.0f / (1.0f + expf(-gate[i])));
  }
}

/// The routed Mixture-of-Experts epilogue in one launch: `Silu(gate)` times `up`, the fp32
/// product itself, and the per-slot quantisations the down matrix's readers need. The three
/// separate launches read and wrote the same pair rows three times (`LaunchSilu` in place,
/// `LaunchMulInto` in place, then `LaunchQuantizeActivationBatch` and, for a Q8_0 down
/// matrix, `LaunchQuantizeActivation32Batch`); here a value is computed once and every
/// buffer is written from it. The arithmetic is theirs element for element --
/// `v / (1 + expf(-v)) * up` with the same operand order, amax over the same 256-value
/// block (or 32-value group), `__float2int_rn(v * (1/scale))`, the same clamp -- so the
/// codes, scales, integer sums and fp32 product are bit-identical; the block maximum and
/// the integer sums are order-independent reductions over the same values.
///
/// One warp per 256-value block, lane `l` owning the eight values `8l .. 8l+7`: the block
/// maximum is one warp reduction, and the eight 32-value groups (four lanes each) are a
/// quad shuffle, which is also where the per-256 integer sums come from.
template <bool kQ8_0>
__global__ void SiluMulQuantizeBatchKernel(const float* gate, const float* up, float* act,
                                           int cols, std::int8_t* q, float* scales,
                                           int* sums, std::int8_t* q32, float* scales32) {
  const int blocks = cols / 256;
  const int b = blockIdx.x;
  const int slot = blockIdx.y;
  if (b >= blocks) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const std::size_t base = static_cast<std::size_t>(slot) * cols + b * 256;
  float value[8];
  float amax = 0.0f;
  float quad_amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = 8 * lane + j;
    const float g = gate[base + i];
    const float product = (g / (1.0f + expf(-g))) * up[base + i];
    value[j] = product;
    act[base + i] = product;
    const float magnitude = fabsf(product);
    amax = fmaxf(amax, magnitude);
    quad_amax = fmaxf(quad_amax, magnitude);
  }
  const float block_amax = WarpMax(amax);
  const float scale = block_amax > 0.0f ? block_amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  if (lane == 0) {
    scales[static_cast<std::size_t>(slot) * blocks + b] = scale;
  }
  int code_sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int a = __float2int_rn(value[j] * inverse);
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    q[base + 8 * lane + j] = static_cast<std::int8_t>(a);
    code_sum += a;
  }
  if constexpr (kQ8_0) {
    // Q8_0's granularity: the four lanes that own a 32-value group reduce within it.
    quad_amax = fmaxf(quad_amax, __shfl_xor(quad_amax, 1));
    quad_amax = fmaxf(quad_amax, __shfl_xor(quad_amax, 2));
    const float group_scale = quad_amax > 0.0f ? quad_amax / 127.0f : 1.0f;
    const float group_inverse = 1.0f / group_scale;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int a = __float2int_rn(value[j] * group_inverse);
      a = a > 127 ? 127 : (a < -127 ? -127 : a);
      q32[base + 8 * lane + j] = static_cast<std::int8_t>(a);
    }
    if ((lane & 3) == 0) {
      scales32[static_cast<std::size_t>(slot) * (cols / 32) + b * 8 + (lane >> 2)] =
          group_scale;
    }
  }
  // The per-256 integer sums are over the codes just written, group `lane >> 2` per lane.
  code_sum += __shfl_xor(code_sum, 1);
  code_sum += __shfl_xor(code_sum, 2);
  if ((lane & 3) == 0) {
    sums[(static_cast<std::size_t>(slot) * blocks + b) * 8 + (lane >> 2)] = code_sum;
  }
}


}  // namespace

/// Measurement knob (`LING3_EXPERT_HIST=1` in the caller): one line per chunk with the
/// routed bucket-width histogram in the row-tile terms the expert GEMM dispatches on --
/// how many buckets fit one 16-row MMA slice, how many take the 32-row tile, and the
/// tile counts those widths add up to. A bucket wider than its tile re-reads its
/// expert's weights once per tile, so `buckets` against `tiles32` says whether the wide
/// tile covers the schedule. It syncs the stream, so it is a profiling path only.
void ReportGroupedExpertBuckets(const std::int32_t* counts, std::size_t experts,
                                std::size_t pairs, hipStream_t stream) {
  if (experts == 0 || experts > 4096) {
    return;
  }
  std::vector<std::int32_t> host(experts, 0);
  if (hipMemcpyAsync(host.data(), counts, experts * sizeof(std::int32_t),
                     hipMemcpyDeviceToHost, stream) != hipSuccess) {
    return;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return;
  }
  int up_to_16 = 0;
  int seventeenth_to_32 = 0;
  int wider = 0;
  std::size_t buckets = 0;
  std::size_t occupied = 0;
  std::size_t tiles16 = 0;
  std::size_t tiles32 = 0;
  for (std::size_t e = 0; e < experts; ++e) {
    const int count = host[e];
    if (count <= 0) {
      continue;
    }
    ++buckets;
    occupied += static_cast<std::size_t>(count);
    const std::size_t width = static_cast<std::size_t>(count);
    tiles16 += (width + kTileRows - 1) / kTileRows;
    tiles32 += (width + kExpertWmmaTileRows - 1) / kExpertWmmaTileRows;
    if (count <= kTileRows) {
      ++up_to_16;
    } else if (count <= kExpertWmmaTileRows) {
      ++seventeenth_to_32;
    } else {
      ++wider;
    }
  }
  std::fprintf(stderr,
               "[buckets] pairs=%zu occupied=%zu buckets=%zu mean=%.2f rows "
               "1-16=%d 17-32=%d >32=%d tiles16=%zu tiles32=%zu\n",
               pairs, occupied, buckets,
               buckets > 0 ? static_cast<double>(occupied) / buckets : 0.0, up_to_16,
               seventeenth_to_32, wider, tiles16, tiles32);
}



std::size_t RowBytes(StorageType type, std::size_t cols) {
  switch (type) {
    case kF32:
      return cols * sizeof(float);
    case kQ8_0:
      return cols / 32 * sizeof(BlockQ8_0);
    case kQ4K:
      return cols / 256 * sizeof(BlockQ4K);
    case kQ4_0:
      return cols / 32 * sizeof(BlockQ4_0);
    case kQ5K:
      return cols / 256 * sizeof(BlockQ5K);
    case kQ6K:
      return cols / 256 * sizeof(BlockQ6K);
  }
  return 0;
}

void LaunchGemv(const void* weights, StorageType type, std::size_t rows,
                std::size_t cols, const float* x, float* y,
                hipStream_t stream) {
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const int warps = static_cast<int>(rows);
  const int blocks = (warps * 32 + kThreads - 1) / kThreads;
  const auto* data = static_cast<const std::uint8_t*>(weights);
  switch (type) {
    case kF32: {
      // Rows-per-warp F32 dot, on by default with four rows to the warp and
      // eight lines of each operand in flight. LING3_GEMV_F32ROWS=2|8 picks the
      // other measured widths and `=0` restores the warp-per-row form below.
      // Every width keeps the per-row accumulation order and the WarpSum tree
      // of `GemvKernel<kF32>`, which is why the logits are bit-identical.
      const char* rows_env = std::getenv("LING3_GEMV_F32ROWS");
      const int per_warp = rows_env == nullptr ? 4 : std::atoi(rows_env);
      if (per_warp >= 2 && rows >= 8) {
        const auto* float_rows = reinterpret_cast<const float*>(data);
        const int waves = (static_cast<int>(rows) + per_warp - 1) / per_warp;
        const int grid = (waves * 32 + 63) / 64;
        if (per_warp >= 8) {
          GemvF32RowWarpKernel<8, 8><<<grid, 64, 0, stream>>>(
              float_rows, x, y, static_cast<int>(rows), static_cast<int>(cols));
        } else if (per_warp >= 4) {
          GemvF32RowWarpKernel<4, 8><<<grid, 64, 0, stream>>>(
              float_rows, x, y, static_cast<int>(rows), static_cast<int>(cols));
        } else {
          GemvF32RowWarpKernel<2, 8><<<grid, 64, 0, stream>>>(
              float_rows, x, y, static_cast<int>(rows), static_cast<int>(cols));
        }
        break;
      }
      GemvKernel<kF32><<<blocks, kThreads, 0, stream>>>(
          data, x, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
    }
    case kQ8_0:
      GemvKernel<kQ8_0><<<blocks, kThreads, 0, stream>>>(
          data, x, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
    case kQ4K:
      GemvKernel<kQ4K><<<blocks, kThreads, 0, stream>>>(
          data, x, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
    case kQ4_0:
      GemvKernel<kQ4_0><<<blocks, kThreads, 0, stream>>>(
          data, x, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
    case kQ5K:
      GemvKernel<kQ5K><<<blocks, kThreads, 0, stream>>>(
          data, x, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
    case kQ6K:
      GemvKernel<kQ6K><<<blocks, kThreads, 0, stream>>>(
          data, x, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
  }
}

void LaunchGemvAdd(const void* weights, StorageType type, std::size_t rows,
                   std::size_t cols, const float* x, const float* bias, float* y,
                   hipStream_t stream) {
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const int warps = static_cast<int>(rows);
  const int blocks = (warps * 32 + kThreads - 1) / kThreads;
  const auto* data = static_cast<const std::uint8_t*>(weights);
  switch (type) {
    case kF32:
      GemvAddKernel<kF32><<<blocks, kThreads, 0, stream>>>(
          data, x, bias, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
    case kQ8_0:
      GemvAddKernel<kQ8_0><<<blocks, kThreads, 0, stream>>>(
          data, x, bias, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
    case kQ4K:
      GemvAddKernel<kQ4K><<<blocks, kThreads, 0, stream>>>(
          data, x, bias, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
    case kQ5K:
      GemvAddKernel<kQ5K><<<blocks, kThreads, 0, stream>>>(
          data, x, bias, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
    case kQ6K:
      GemvAddKernel<kQ6K><<<blocks, kThreads, 0, stream>>>(
          data, x, bias, y, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
      break;
  }
}

void LaunchQuantizeActivation(const float* x, std::size_t cols, std::int8_t* q,
                              float* scales, int* sums, hipStream_t stream) {
  const int blocks = static_cast<int>(cols / 256);
  if (blocks == 0) {
    return;
  }
  QuantizeActivationKernel<<<blocks, 32, 0, stream>>>(x, static_cast<int>(cols), q,
                                                      scales, sums);
}

/// A prepared wide dot exists for Q4_K and Q6_K; any other K-quant (and the float
/// storages) keep the exact float dot the per-row path falls back to. Q6_K is the
/// one that was starved: `down` is 768 wide (3 of 32 lanes) and `up` 2 560 (10 of 32).
namespace {
/// `LING3_EXPERT_Q6K=0` restores the float per-row dot for Q6_K so the two can be
/// paired in one binary; read per launch like `LING3_EXPERT_DOT2`.
bool Q6kWideEnabled() {
  const char* env = std::getenv("LING3_EXPERT_Q6K");
  return !(env != nullptr && env[0] == '0');
}

bool WidePrepared(const void* weights, StorageType type, const std::int32_t* ids,
                  std::size_t experts, std::size_t rows_per_expert, std::size_t cols,
                  const std::int8_t* q, const float* scales, float* y,
                  std::size_t out_stride, bool per_slot, hipStream_t stream) {
  if (type != kQ6K || cols % 256 != 0 || cols / 256 > kExpertDotScratch / 16 ||
      !Q6kWideEnabled()) {
    return false;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const int total_rows = static_cast<int>(experts * rows_per_expert);
  const int blocks = (total_rows + kExpertDotWarps - 1) / kExpertDotWarps;
  if (per_slot) {
    GemvExpertsQ6KPreWideKernel<true><<<blocks, kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(weights), ids, q, scales, y,
        static_cast<int>(rows_per_expert), static_cast<int>(cols), row_bytes,
        static_cast<int>(experts), static_cast<int>(out_stride));
  } else {
    GemvExpertsQ6KPreWideKernel<false><<<blocks, kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(weights), ids, q, scales, y,
        static_cast<int>(rows_per_expert), static_cast<int>(cols), row_bytes,
        static_cast<int>(experts), static_cast<int>(out_stride));
  }
  return true;
}
}  // namespace

void LaunchGemvExpertsPreSlotsWide(const void* weights, StorageType type,
                                   const std::int32_t* ids, std::size_t experts,
                                   std::size_t rows_per_expert, std::size_t cols,
                                   const float* x, const std::int8_t* q,
                                   const float* scales, const int* sums,
                                   const std::int8_t* q32, const float* scales32,
                                   const std::int8_t* q_rint,
                                   const float* scales_rint, float* y,
                                   std::size_t out_stride, hipStream_t stream) {
  if (WidePrepared(weights, type, ids, experts, rows_per_expert, cols, q, scales, y,
                   out_stride, /*per_slot=*/true, stream)) {
    return;
  }
  if (type == kQ8_0 && q32 != nullptr && scales32 != nullptr && cols % 32 == 0) {
    const int row_bytes = static_cast<int>(RowBytes(type, cols));
    const int total_rows = static_cast<int>(experts * rows_per_expert);
    const int blocks = (total_rows + kThreads / 32 - 1) / (kThreads / 32);
    GemvExpertsQ8_0PreKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(weights), ids, q32, scales32, y,
        static_cast<int>(rows_per_expert), static_cast<int>(cols), row_bytes,
        static_cast<int>(experts), static_cast<int>(out_stride), /*slot_stride=*/1);
    return;
  }
  if (type == kQ5K && q_rint != nullptr && scales_rint != nullptr && cols % 256 == 0) {
    const int row_bytes = static_cast<int>(RowBytes(type, cols));
    const int total_rows = static_cast<int>(experts * rows_per_expert);
    const int blocks = (total_rows + kThreads / 32 - 1) / (kThreads / 32);
    const char* groups_env = std::getenv("LING3_Q5K_GROUPS");
    const int grouped = (groups_env != nullptr && groups_env[0] == '0') ? 0 : 1;
    GemvExpertsQ5KPreRintKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(weights), ids, q_rint, scales_rint, y,
        static_cast<int>(rows_per_expert), static_cast<int>(cols), row_bytes,
        static_cast<int>(experts), static_cast<int>(out_stride), grouped);
    return;
  }
  if (type != kQ4K) {
    LaunchGemvExperts(weights, type, ids, experts, rows_per_expert, cols, x,
                      /*batch_stride=*/cols, y, out_stride, stream);
    return;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const int total_rows = static_cast<int>(experts * rows_per_expert);
  const int blocks = (total_rows + kThreads / 32 - 1) / (kThreads / 32);
  GemvExpertsQ4KPreSlotWideKernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(weights), ids, q, scales, sums, y,
      static_cast<int>(rows_per_expert), static_cast<int>(cols), row_bytes,
      static_cast<int>(experts), static_cast<int>(out_stride));
}

void LaunchQuantizeActivationBatch(const float* x, std::size_t cols, std::size_t slots,
                                   std::int8_t* q, float* scales, int* sums,
                                   hipStream_t stream) {
  const int blocks = static_cast<int>(cols / 256);
  if (blocks == 0 || slots == 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(slots));
  QuantizeActivationBatchKernel<<<grid, 32, 0, stream>>>(x, static_cast<int>(cols), q,
                                                         scales, sums);
}

void LaunchQuantizeActivationBatchRint(const float* x, std::size_t cols,
                                       std::size_t slots, std::int8_t* q,
                                       float* scales, hipStream_t stream) {
  const int blocks = static_cast<int>(cols / 256);
  if (blocks == 0 || slots == 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(slots));
  QuantizeActivationBatchRintKernel<<<grid, 32, 0, stream>>>(
      x, static_cast<int>(cols), q, scales);
}

void LaunchQuantizeActivation32Batch(const float* x, std::size_t cols,
                                     std::size_t slots, std::int8_t* q,
                                     float* scales, hipStream_t stream) {
  const int groups = static_cast<int>(cols / 32);
  if (groups == 0 || slots == 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned>(groups), static_cast<unsigned>(slots));
  QuantizeActivation32BatchKernel<<<grid, 32, 0, stream>>>(
      x, static_cast<int>(cols), q, scales);
}

void LaunchGemvExpertsPreSlots(const void* weights, StorageType type,
                               const std::int32_t* ids, std::size_t experts,
                               std::size_t rows_per_expert, std::size_t cols,
                               const float* x, const std::int8_t* q, const float* scales,
                               const int* sums, float* y, std::size_t out_stride,
                               hipStream_t stream) {
  if (type != kQ4K) {
    LaunchGemvExperts(weights, type, ids, experts, rows_per_expert, cols, x,
                      /*batch_stride=*/cols, y, out_stride, stream);
    return;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const int total_rows = static_cast<int>(experts * rows_per_expert);
  const int blocks = (total_rows + kThreads / 32 - 1) / (kThreads / 32);
  GemvExpertsQ4KPreSlotKernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(weights), ids, q, scales, sums, y,
      static_cast<int>(rows_per_expert), static_cast<int>(cols), row_bytes,
      static_cast<int>(experts), static_cast<int>(out_stride));
}

void LaunchGemvExpertsPreWide(const void* weights, StorageType type,
                              const std::int32_t* ids, std::size_t experts,
                              std::size_t rows_per_expert, std::size_t cols,
                              const float* x, const std::int8_t* q, const float* scales,
                              const int* sums, const std::int8_t* q32,
                              const float* scales32, float* y, std::size_t out_stride,
                              hipStream_t stream) {
  if (WidePrepared(weights, type, ids, experts, rows_per_expert, cols, q, scales, y,
                   out_stride, /*per_slot=*/false, stream)) {
    return;
  }
  if (type == kQ8_0 && q32 != nullptr && scales32 != nullptr && cols % 32 == 0) {
    const int row_bytes = static_cast<int>(RowBytes(type, cols));
    const int total_rows = static_cast<int>(experts * rows_per_expert);
    const int blocks = (total_rows + kThreads / 32 - 1) / (kThreads / 32);
    GemvExpertsQ8_0PreKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(weights), ids, q32, scales32, y,
        static_cast<int>(rows_per_expert), static_cast<int>(cols), row_bytes,
        static_cast<int>(experts), static_cast<int>(out_stride), /*slot_stride=*/0);
    return;
  }
  if (type != kQ4K) {
    LaunchGemvExperts(weights, type, ids, experts, rows_per_expert, cols, x,
                      /*batch_stride=*/0, y, out_stride, stream);
    return;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const int total_rows = static_cast<int>(experts * rows_per_expert);
  const int blocks = (total_rows + kThreads / 32 - 1) / (kThreads / 32);
  GemvExpertsQ4KPreWideKernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(weights), ids, q, scales, sums, y,
      static_cast<int>(rows_per_expert), static_cast<int>(cols), row_bytes,
      static_cast<int>(experts), static_cast<int>(out_stride));
}

void LaunchGemvExpertsPre(const void* weights, StorageType type,
                          const std::int32_t* ids, std::size_t experts,
                          std::size_t rows_per_expert, std::size_t cols, const float* x,
                          const std::int8_t* q, const float* scales, const int* sums,
                          float* y, std::size_t out_stride, hipStream_t stream) {
  if (type != kQ4K) {
    // Only Q4_K has the pre-quantised path; other storages keep the float activation.
    LaunchGemvExperts(weights, type, ids, experts, rows_per_expert, cols, x,
                      /*batch_stride=*/0, y, out_stride, stream);
    return;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const int total_rows = static_cast<int>(experts * rows_per_expert);
  const int blocks = (total_rows + kThreads / 32 - 1) / (kThreads / 32);
  GemvExpertsQ4KPreKernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(weights), ids, q, scales, sums, y,
      static_cast<int>(rows_per_expert), static_cast<int>(cols), row_bytes,
      static_cast<int>(experts), static_cast<int>(out_stride));
}

void LaunchGemvExperts(const void* weights, StorageType type,
                       const std::int32_t* ids, std::size_t experts,
                       std::size_t rows_per_expert, std::size_t cols,
                       const float* x, std::size_t batch_stride, float* y,
                       std::size_t out_stride, hipStream_t stream) {
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const int total_rows = static_cast<int>(experts * rows_per_expert);
  const int blocks = (total_rows + kThreads / 32 - 1) / (kThreads / 32);
  const auto* data = static_cast<const std::uint8_t*>(weights);
  const int rows_int = static_cast<int>(rows_per_expert);
  const int cols_int = static_cast<int>(cols);
  const int experts_int = static_cast<int>(experts);
  const int batch_int = static_cast<int>(batch_stride);
  const int out_int = static_cast<int>(out_stride);
  switch (type) {
    case kF32:
      GemvExpertsKernel<kF32><<<blocks, kThreads, 0, stream>>>(
          data, ids, x, y, rows_int, cols_int, row_bytes, experts_int, batch_int, out_int);
      break;
    case kQ8_0:
      GemvExpertsKernel<kQ8_0><<<blocks, kThreads, 0, stream>>>(
          data, ids, x, y, rows_int, cols_int, row_bytes, experts_int, batch_int, out_int);
      break;
    case kQ4K:
      GemvExpertsKernel<kQ4K><<<blocks, kThreads, 0, stream>>>(
          data, ids, x, y, rows_int, cols_int, row_bytes, experts_int, batch_int, out_int);
      break;
    case kQ5K:
      GemvExpertsKernel<kQ5K><<<blocks, kThreads, 0, stream>>>(
          data, ids, x, y, rows_int, cols_int, row_bytes, experts_int, batch_int, out_int);
      break;
    case kQ6K:
      GemvExpertsKernel<kQ6K><<<blocks, kThreads, 0, stream>>>(
          data, ids, x, y, rows_int, cols_int, row_bytes, experts_int, batch_int, out_int);
      break;
    // Block 42 (the MTP block) is the file's only Q4_0 expert table, so a missing case here
    // launched nothing at all and every draft's routed FFN read whatever the scratch held:
    // measured as a total draft/trunk disagreement (notes/optimization-plan.md D4).
    case kQ4_0:
      GemvExpertsKernel<kQ4_0><<<blocks, kThreads, 0, stream>>>(
          data, ids, x, y, rows_int, cols_int, row_bytes, experts_int, batch_int, out_int);
      break;
  }
}

bool LaunchGroupedExpertGemv(const void* weights, StorageType type,
                             std::size_t experts, std::size_t rows_per_expert,
                             std::size_t cols, const std::int32_t* counts,
                             const std::int32_t* offsets,
                             const std::int32_t* pair_slots, std::size_t pairs,
                             std::size_t divisor, const std::int8_t* activation,
                             const float* scales, const int* sums,
                             const float* x, float* y, std::size_t out_stride,
                             hipStream_t stream, std::size_t min_rows) {
  if (cols == 0 || ((type == kQ4K || type == kQ6K) && cols % 256 != 0)) {
    return false;
  }
  if (experts == 0 || rows_per_expert == 0 || pairs == 0) {
    return true;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const dim3 grid(static_cast<unsigned>(experts),
                  static_cast<unsigned>((rows_per_expert + 7) / 8));
  // Vectorised pair dots by default (notes/prefill-design.md): bit-identical to the
  // scalar grouped dots (operator suite worst diff 0 against both the per-row and the
  // scalar grouped forms) and +9.5 % on pp2048. LING3_EXPERT_DOT2=0 restores the scalar
  // form; read per launch so a test can select either without a second engine build.
  const char* dot2_env = std::getenv("LING3_EXPERT_DOT2");
  const bool dot2 = !(dot2_env != nullptr && dot2_env[0] == '0');
  const auto* data = static_cast<const std::uint8_t*>(weights);
  const int experts_int = static_cast<int>(experts);
  const int rows_int = static_cast<int>(rows_per_expert);
  const int cols_int = static_cast<int>(cols);
  const int pairs_int = static_cast<int>(pairs);
  const int divisor_int = static_cast<int>(divisor);
  const int out_int = static_cast<int>(out_stride);
  const int min_rows_int = static_cast<int>(min_rows);
  switch (type) {
    case kF32:
      GroupedExpertGemvKernel<kF32><<<grid, kThreads, 0, stream>>>(
          data, counts, offsets, pair_slots, experts_int, rows_int, cols_int, row_bytes,
          pairs_int, divisor_int, activation, scales, sums, x, y, out_int,
            min_rows_int);
      break;
    case kQ8_0:
      GroupedExpertGemvKernel<kQ8_0><<<grid, kThreads, 0, stream>>>(
          data, counts, offsets, pair_slots, experts_int, rows_int, cols_int, row_bytes,
          pairs_int, divisor_int, activation, scales, sums, x, y, out_int,
            min_rows_int);
      break;
    case kQ4K:
      if (dot2) {
        GroupedExpertGemvKernel<kQ4K, true><<<grid, kThreads, 0, stream>>>(
            data, counts, offsets, pair_slots, experts_int, rows_int, cols_int,
            row_bytes, pairs_int, divisor_int, activation, scales, sums, x, y, out_int,
            min_rows_int);
      } else {
        GroupedExpertGemvKernel<kQ4K><<<grid, kThreads, 0, stream>>>(
            data, counts, offsets, pair_slots, experts_int, rows_int, cols_int,
            row_bytes, pairs_int, divisor_int, activation, scales, sums, x, y, out_int,
            min_rows_int);
      }
      break;
    case kQ6K:
      if (dot2) {
        GroupedExpertGemvKernel<kQ6K, true><<<grid, kThreads, 0, stream>>>(
            data, counts, offsets, pair_slots, experts_int, rows_int, cols_int,
            row_bytes, pairs_int, divisor_int, activation, scales, sums, x, y, out_int,
            min_rows_int);
      } else {
        GroupedExpertGemvKernel<kQ6K><<<grid, kThreads, 0, stream>>>(
            data, counts, offsets, pair_slots, experts_int, rows_int, cols_int,
            row_bytes, pairs_int, divisor_int, activation, scales, sums, x, y, out_int,
            min_rows_int);
      }
      break;
    case kQ5K:
      GroupedExpertGemvKernel<kQ5K><<<grid, kThreads, 0, stream>>>(
          data, counts, offsets, pair_slots, experts_int, rows_int, cols_int, row_bytes,
          pairs_int, divisor_int, activation, scales, sums, x, y, out_int,
            min_rows_int);
      break;
    case kQ4_0:
      GroupedExpertGemvKernel<kQ4_0><<<grid, kThreads, 0, stream>>>(
          data, counts, offsets, pair_slots, experts_int, rows_int, cols_int, row_bytes,
          pairs_int, divisor_int, activation, scales, sums, x, y, out_int,
            min_rows_int);
      break;
  }
  return true;
}

namespace {

/// The two bucket-width launches of one routed matmul: the 32-row tile for the buckets
/// wider than a 16-row slice, then the 16-row tile for the rest (every bucket when
/// `wide` is off). They write disjoint rows of `y`, so their order does not matter;
/// the narrow launch carries `pairs` as its count ceiling when nothing else ran, which
/// is what makes it take every bucket.
template <int QT>
void LaunchGroupedExpertWmmaSlices(bool wide, const std::uint8_t* data, dim3 grid,
                                   const std::int32_t* counts,
                                   const std::int32_t* offsets,
                                   const std::int32_t* pair_slots, int experts_int,
                                   int rows_int, int cols_int, int row_bytes,
                                   int pairs_int, int divisor_int, int max_rows_int,
                                   int min_rows_int, const std::int8_t* activation,
                                   const float* scales, const int* sums,
                                   const std::int8_t* activation32,
                                   const float* scales32, float* y, int out_int,
                                   hipStream_t stream) {
  if (wide) {
    GroupedExpertWmmaGemvKernel<QT, 2>
        <<<grid, kWmmaThreads * 2, 0, stream>>>(
            data, counts, offsets, pair_slots, experts_int, rows_int, cols_int,
            row_bytes, pairs_int, divisor_int, max_rows_int, min_rows_int, kTileRows,
            activation, scales, sums, activation32, scales32, y, out_int);
  }
  GroupedExpertWmmaGemvKernel<QT, 1><<<grid, kWmmaThreads, 0, stream>>>(
      data, counts, offsets, pair_slots, experts_int, rows_int, cols_int, row_bytes,
      pairs_int, divisor_int, max_rows_int, min_rows_int,
      wide ? kTileRows : pairs_int, activation, scales, sums, activation32, scales32, y,
      out_int);
}

}  // namespace

bool LaunchGroupedExpertGemmWmma(const void* weights, StorageType type,
                                 std::size_t experts, std::size_t rows_per_expert,
                                 std::size_t cols, const std::int32_t* counts,
                                 const std::int32_t* offsets,
                                 const std::int32_t* pair_slots, std::size_t pairs,
                                 std::size_t divisor, const std::int8_t* activation,
                                 const float* scales, const int* sums,
                                 const std::int8_t* activation32,
                                 const float* scales32, float* y,
                                 std::size_t out_stride, std::size_t min_rows,
                                 hipStream_t stream) {
  // The tiled GEMM stages whole 256-code groups (one LDS tile) and writes 16-wide
  // output tiles, so it takes the 256-code quants and Q8_0 (whose rows are whole
  // numbers of 256-code groups at these widths). Anything else is the caller's to
  // take with the dot.
  const bool staged = type == kQ4K || type == kQ5K || type == kQ6K || type == kQ8_0;
  if (!staged || cols == 0 || cols % 256 != 0) {
    return false;
  }
  if (type == kQ8_0 && (activation32 == nullptr || scales32 == nullptr)) {
    return false;
  }
  if (experts == 0 || rows_per_expert == 0 || pairs == 0) {
    return true;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const dim3 grid(
      static_cast<unsigned>((rows_per_expert + kWmmaColumns - 1) / kWmmaColumns),
      static_cast<unsigned>(experts));
  const auto* data = static_cast<const std::uint8_t*>(weights);
  const int experts_int = static_cast<int>(experts);
  const int rows_int = static_cast<int>(rows_per_expert);
  const int cols_int = static_cast<int>(cols);
  const int pairs_int = static_cast<int>(pairs);
  const int divisor_int = static_cast<int>(divisor);
  const int max_rows_int = static_cast<int>(pairs);
  const int min_rows_int = static_cast<int>(min_rows);
  const int out_int = static_cast<int>(out_stride);
  // Bucket-aware tile width (`LING3_WMMA_TILE32=1`): the wide launch takes the buckets
  // wider than one 16-row slice, the narrow one the rest, so each bucket reads its
  // expert's weight tile once. Off by default: measured 5 % slower on the stage at chunk
  // 1 024 (notes/optimization-plan.md, P3 results), because a 256-thread block at one
  // block per CU keeps half the tiles in flight per CU that the 16-row tile's two
  // 128-thread blocks do. Read per launch like the other expert knobs, so a test can
  // select either form without a rebuild.
  const char* tile32_env = std::getenv("LING3_WMMA_TILE32");
  const bool wide_tile = tile32_env != nullptr && tile32_env[0] == '1';
  switch (type) {
    case kQ4K:
      LaunchGroupedExpertWmmaSlices<kQ4K>(
          wide_tile, data, grid, counts, offsets, pair_slots, experts_int, rows_int,
          cols_int, row_bytes, pairs_int, divisor_int, max_rows_int, min_rows_int,
          activation, scales, sums, activation32, scales32, y, out_int, stream);
      break;
    case kQ5K:
      LaunchGroupedExpertWmmaSlices<kQ5K>(
          wide_tile, data, grid, counts, offsets, pair_slots, experts_int, rows_int,
          cols_int, row_bytes, pairs_int, divisor_int, max_rows_int, min_rows_int,
          activation, scales, sums, activation32, scales32, y, out_int, stream);
      break;
    case kQ8_0:
      LaunchGroupedExpertWmmaSlices<kQ8_0>(
          wide_tile, data, grid, counts, offsets, pair_slots, experts_int, rows_int,
          cols_int, row_bytes, pairs_int, divisor_int, max_rows_int, min_rows_int,
          activation, scales, sums, activation32, scales32, y, out_int, stream);
      break;
    case kQ6K:
      LaunchGroupedExpertWmmaSlices<kQ6K>(
          wide_tile, data, grid, counts, offsets, pair_slots, experts_int, rows_int,
          cols_int, row_bytes, pairs_int, divisor_int, max_rows_int, min_rows_int,
          activation, scales, sums, activation32, scales32, y, out_int, stream);
      break;
    default:
      return false;
  }
  return true;
}

void LaunchGemm(const void* weights, StorageType type, std::size_t rows,
                std::size_t cols, const float* x_block, std::size_t batch,
                std::size_t x_stride, float* y_block, std::size_t y_stride,
                hipStream_t stream) {
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const auto* data = static_cast<const std::uint8_t*>(weights);
  const int rows_int = static_cast<int>(rows);
  const int cols_int = static_cast<int>(cols);
  const int x_int = static_cast<int>(x_stride);
  const int y_int = static_cast<int>(y_stride);
  // The kernel keeps one accumulator per token in registers, so a large chunk is
  // issued as several slices of at most kMaxGemmBatch tokens.
  const float* x = x_block;
  float* y = y_block;
  for (std::size_t offset = 0; offset < batch; offset += kMaxGemmBatch) {
    const std::size_t slice = batch - offset < kMaxGemmBatch ? batch - offset : kMaxGemmBatch;
    const int batch_int = static_cast<int>(slice);
    x = x_block + offset * x_stride;
    y = y_block + offset * y_stride;
    if (type == kQ4K || type == kQ6K) {
      // Quantize this tile immediately before its GEMM: the prepared buffers hold
      // kMaxGemmBatch tokens, and same-stream ordering makes the dependency hold
      // without a synchronisation.
      const dim3 grid(static_cast<unsigned>((cols / 256 + 31) / 32),
                      static_cast<unsigned>(slice));
      QuantizeGemmActivationsKernel<<<grid, 32, 0, stream>>>(
          x, batch_int, static_cast<int>(cols), static_cast<int>(x_stride));
    }
  switch (type) {
    case kF32:
      GemmDotRowKernel<kF32><<<rows_int, batch_int * 32, 0, stream>>>(
          data, x, y, cols_int, row_bytes, x_int, y_int);
      break;
    case kQ8_0:
      GemmDotRowKernel<kQ8_0><<<rows_int, batch_int * 32, 0, stream>>>(
          data, x, y, cols_int, row_bytes, x_int, y_int);
      break;
    case kQ4K:
      GemmKernel<kQ4K, kMaxGemmBatch><<<rows_int, kThreads, 0, stream>>>(
          data, x, y, rows_int, cols_int, row_bytes, batch_int, x_int, y_int);
      break;
    case kQ6K:
      GemmKernel<kQ6K, kMaxGemmBatch><<<rows_int, kThreads, 0, stream>>>(
          data, x, y, rows_int, cols_int, row_bytes, batch_int, x_int, y_int);
      break;
    default:
      // No batched kernel for this storage: run the batch as per-token GEMVs, which every type
      // supports. Correct for any type, slower than a GEMM, and better than silently producing
      // nothing for a tensor whose type the batched path does not know.
      for (int m = 0; m < batch_int; ++m) {
        LaunchGemv(data, type, rows, cols, x + static_cast<std::size_t>(m) * x_int,
                   y + static_cast<std::size_t>(m) * y_int, stream);
      }
      break;
  }
  }
}

void LaunchGemmWide(const void* weights, StorageType type, std::size_t rows,
                    std::size_t cols, const float* x_block, std::size_t batch,
                    std::size_t x_stride, float* y_block, std::size_t y_stride,
                    hipStream_t stream, PreparedActivations prepared) {
  // F32 reads its activations straight from the token tile (nothing to prepare), so the
  // wide tile covers any width for it; the quantized types need whole 256-code groups.
  const bool wide_type = type == kQ4K || type == kQ6K || type == kQ8_0 || type == kF32;
  const bool quantized_type = type != kF32;
  if (!wide_type ||
      (quantized_type && (cols > static_cast<std::size_t>(kPreparedCols) || cols % 256 != 0))) {
    LaunchGemm(weights, type, rows, cols, x_block, batch, x_stride, y_block, y_stride,
               stream);
    return;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const auto* data = static_cast<const std::uint8_t*>(weights);
  const int rows_int = static_cast<int>(rows);
  const int cols_int = static_cast<int>(cols);
  const int x_int = static_cast<int>(x_stride);
  const int y_int = static_cast<int>(y_stride);
  std::size_t offset = 0;
  for (; offset + kGemmWideBatch <= batch; offset += kGemmWideBatch) {
    const float* x = x_block + offset * x_stride;
    float* y = y_block + offset * y_stride;
    if (type == kF32) {
      const int blocks = (rows_int + kF32WideWarps - 1) / kF32WideWarps;
      GemmDotRowWideF32Kernel<<<blocks, kF32WideWarps * 32, 0, stream>>>(
          reinterpret_cast<const float*>(data), x, y, rows_int, cols_int, x_int, y_int);
    } else if (type == kQ8_0) {
      // Quantize the tile immediately before its GEMM: same-stream ordering makes the
      // dependency hold without a synchronisation. A prepared tile is one the caller
      // already quantised for the whole norm, so the slice reads its own window of it.
      int act_row = 0;
      if (prepared.prepared) {
        act_row = prepared.row + static_cast<int>(offset);
      } else {
        const dim3 grid(static_cast<unsigned>((cols / 32 + 31) / 32),
                        static_cast<unsigned>(kGemmWideBatch));
        QuantizeGemmActivations32Kernel<<<grid, 32, 0, stream>>>(
            x, kGemmWideBatch, cols_int, x_int);
      }
      const int blocks =
          (rows_int + kGemmWideRowsPerBlock - 1) / kGemmWideRowsPerBlock;
      GemmWideQ8_0Kernel<<<blocks, kThreads, 0, stream>>>(
          data, y, rows_int, cols_int, row_bytes, kGemmWideBatch, y_int, act_row);
    } else {
      const dim3 grid(static_cast<unsigned>((cols / 256 + 31) / 32),
                      static_cast<unsigned>(kGemmWideBatch));
      QuantizeGemmActivationsKernel<<<grid, 32, 0, stream>>>(
          x, kGemmWideBatch, cols_int, x_int);
      if (type == kQ4K) {
        GemmKernel<kQ4K, kGemmWideBatch><<<rows_int, kThreads, 0, stream>>>(
            data, x, y, rows_int, cols_int, row_bytes, kGemmWideBatch, x_int, y_int);
      } else {
        GemmKernel<kQ6K, kGemmWideBatch><<<rows_int, kThreads, 0, stream>>>(
            data, x, y, rows_int, cols_int, row_bytes, kGemmWideBatch, x_int, y_int);
      }
    }
  }
  if (offset < batch) {
    // The wide tile's rows are independent of its width, so the tail can stay narrow.
    // `LaunchGemm` reads the activations itself (its Q8_0 path is the inline dot), so the
    // prepared window is not forwarded: nothing below reads the prepared buffers.
    LaunchGemm(weights, type, rows, cols, x_block + offset * x_stride, batch - offset,
               x_stride, y_block + offset * y_stride, y_stride, stream);
  }
}

__global__ void CastF32ToF16Kernel(const float* source, std::uint16_t* dest,
                                std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  _Float16 value = static_cast<_Float16>(source[i]);
  std::memcpy(dest + i, &value, sizeof(value));
}

void LaunchCastF32ToF16(const float* source, std::uint16_t* dest, std::size_t count,
                        hipStream_t stream) {
  if (count == 0) return;
  CastF32ToF16Kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads,
                       0, stream>>>(source, dest, count);
}

bool LaunchGemmF16Tile(const std::uint16_t* weights, const float* x, float* y,
                       std::size_t rows, std::size_t cols, std::size_t batch,
                       std::size_t x_stride, std::size_t y_stride, hipStream_t stream) {
  // The A fragment is read as float4s out of the activation row and the B fragment as one
  // 16-half group of the weight row, so the shapes have to be whole mma steps.
  if (rows == 0 || batch == 0 || cols == 0 || cols % wmma_f16::kSide != 0 ||
      x_stride % 4 != 0 || cols > static_cast<std::size_t>(1) << 20) {
    return false;
  }
  const int rows_int = static_cast<int>(rows);
  const dim3 grid(static_cast<unsigned>((rows_int + kF16Cols - 1) / kF16Cols),
                  static_cast<unsigned>((batch + kF16Rows - 1) / kF16Rows));
  GemmF16TileKernel<<<grid, kF16Cols / wmma_f16::kSide * 32, 0, stream>>>(
      weights, x, y, rows_int, static_cast<int>(cols), static_cast<int>(batch),
      static_cast<int>(x_stride), static_cast<int>(y_stride));
  return true;
}

template <int QT>
void LaunchGemmWmmaTile(const std::uint8_t* data, float* y, int rows, int cols,
                        int row_bytes, int batch, int y_stride, dim3 grid,
                        int act_row, hipStream_t stream) {
  GemmVwmmaKernel<QT><<<grid, 32, 0, stream>>>(data, y, rows, cols, row_bytes, batch,
                                               y_stride, act_row);
}

/// Tiled int8 GEMM for the chunk projections (LING3_GEMM_WMMA): the same shapes the
/// wide tile owns, on the matrix cores instead of the integer dot. Returns false for a
/// storage or shape it does not stage, so the caller keeps the wide GEMM for those.
bool LaunchGemmVwmma(const void* weights, StorageType type, std::size_t rows,
                     std::size_t cols, const float* x_block, std::size_t batch,
                     std::size_t x_stride, float* y_block, std::size_t y_stride,
                     hipStream_t stream, PreparedActivations prepared) {
  const bool tiled = type == kQ4K || type == kQ5K || type == kQ6K || type == kQ8_0;
  if (!tiled || rows == 0 || batch == 0 || cols == 0 || cols % 256 != 0 ||
      cols > static_cast<std::size_t>(kPreparedCols)) {
    return false;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const auto* data = static_cast<const std::uint8_t*>(weights);
  const int rows_int = static_cast<int>(rows);
  const int cols_int = static_cast<int>(cols);
  const int x_int = static_cast<int>(x_stride);
  const int y_int = static_cast<int>(y_stride);
  for (std::size_t offset = 0; offset < batch; offset += kGemmWideBatch) {
    const std::size_t slice =
        batch - offset < kGemmWideBatch ? batch - offset : kGemmWideBatch;
    const int slice_int = static_cast<int>(slice);
    const float* x = x_block + offset * x_stride;
    float* y = y_block + offset * y_stride;
    // Quantize the tile immediately before its GEMM: same-stream ordering makes the
    // dependency hold without a synchronisation. A prepared Q8_0 slice is one the caller
    // quantised for the whole norm; it reads its own window of the buffer instead.
    const bool use_prepared = prepared.prepared && type == kQ8_0;
    int act_row = 0;
    if (use_prepared) {
      act_row = prepared.row + static_cast<int>(offset);
    } else if (type == kQ8_0) {
      const dim3 grid(static_cast<unsigned>((cols / 32 + 31) / 32),
                      static_cast<unsigned>(slice_int));
      QuantizeGemmActivations32Kernel<<<grid, 32, 0, stream>>>(x, slice_int, cols_int,
                                                               x_int);
    } else {
      const dim3 grid(static_cast<unsigned>((cols / 256 + 31) / 32),
                      static_cast<unsigned>(slice_int));
      QuantizeGemmActivationsKernel<<<grid, 32, 0, stream>>>(x, slice_int, cols_int,
                                                             x_int);
    }
    // One warp per 16-column tile: rows/16 blocks, which is what gives the dense
    // widths enough blocks to hide the weight staging's latency.
    const dim3 grid(static_cast<unsigned>((rows_int + kTileRows - 1) / kTileRows),
                    static_cast<unsigned>((slice_int + kGemmWmmaRows - 1) / kGemmWmmaRows));
    switch (type) {
      case kQ4K:
        LaunchGemmWmmaTile<kQ4K>(data, y, rows_int, cols_int, row_bytes, slice_int,
                                 y_int, grid, act_row, stream);
        break;
      case kQ5K:
        LaunchGemmWmmaTile<kQ5K>(data, y, rows_int, cols_int, row_bytes, slice_int,
                                 y_int, grid, act_row, stream);
        break;
      case kQ6K:
        LaunchGemmWmmaTile<kQ6K>(data, y, rows_int, cols_int, row_bytes, slice_int,
                                 y_int, grid, act_row, stream);
        break;
      default:
        LaunchGemmWmmaTile<kQ8_0>(data, y, rows_int, cols_int, row_bytes, slice_int,
                                  y_int, grid, act_row, stream);
        break;
    }
  }
  return true;
}

/// One launch over a whole number of tiles: `grid.y` is the tile index, which the kernel
/// already derives `m0` from, so the batch no longer has to be sliced on the host.
template <int QT, bool kPreswz, int kGroups, int kWarpsPerGroup, int kPasses,
          int kRowTiles, int kMinBlocks>
void LaunchGemmVwmmaTileRowsGrid(const std::uint8_t* data, const std::int8_t* codes,
                                 const std::uint16_t* scales, float* y, int rows, int cols,
                                 int row_bytes, int batch, int y_stride, int act_row,
                                 dim3 grid, hipStream_t stream) {
  constexpr int kCols = kGroups * kTileRows;
  constexpr int kThreads = kGroups * kWarpsPerGroup * 32;
  GemmVwmmaTileKernel<QT, kPreswz, kGroups, kWarpsPerGroup, kPasses, kRowTiles,
                      kMinBlocks>
      <<<grid, kThreads, 0, stream>>>(data, codes, scales, y, rows, cols, row_bytes,
                                      batch, y_stride, act_row);
}

template <int QT, bool kPreswz, int kGroups, int kWarpsPerGroup, int kPasses,
          int kRowTiles, int kMinBlocks>
void LaunchGemmVwmmaTileRows(const std::uint8_t* data, const std::int8_t* codes,
                             const std::uint16_t* scales, float* y, int rows, int cols,
                             int row_bytes, int batch, int y_stride, int act_row,
                             hipStream_t stream) {
  constexpr int kCols = kGroups * kTileRows;
  constexpr int kThreads = kGroups * kWarpsPerGroup * 32;
  // One block per kCols output columns; the caller slices the batch by tile, so the
  // grid's y stays 1.
  const dim3 grid(static_cast<unsigned>((rows + kCols - 1) / kCols), 1);
  GemmVwmmaTileKernel<QT, kPreswz, kGroups, kWarpsPerGroup, kPasses, kRowTiles,
                      kMinBlocks>
      <<<grid, kThreads, 0, stream>>>(data, codes, scales, y, rows, cols, row_bytes,
                                      batch, y_stride, act_row);
}

/// Multi-slice tile: the same prepared activations and the same fold as
/// `LaunchGemmVwmma`, but a block owns kGroups*16 output columns and a whole
/// kRowTiles*16-row activation tile, so one staged weight block feeds kRowTiles 16-row
/// MMA slices and a weight block is read once per tile instead of once per 32 tokens.
/// Slices the batch into tile-row batches; the under-one-tile remainder is the 32-row
/// `LaunchGemmWide`'s unless `tails` asks the tile for it (see below). Returns false for a
/// storage or shape it does not stage, and the caller keeps `LaunchGemmWide` for those.
template <int kGroups, int kWarpsPerGroup, int kPasses, int kRowTiles, int kMinBlocks>
bool LaunchGemmVwmmaRows(const void* weights, StorageType type, std::size_t rows,
                         std::size_t cols, const float* x_block, std::size_t batch,
                         std::size_t x_stride, float* y_block, std::size_t y_stride,
                         hipStream_t stream, PreswzQ8_0 preswz, bool tails,
                         PreparedActivations prepared) {
  constexpr std::size_t kTileBatch = static_cast<std::size_t>(kRowTiles * kTileRows);
  const bool tiled = type == kQ4K || type == kQ5K || type == kQ6K || type == kQ8_0;
  // The multi-slice tiles win on every dense projection of this model (bench: 1.24-3.3x
  // for the 576..6144-row shapes at 128 rows), so they only keep the wide GEMM for
  // matrices narrower than the smallest of them.
  constexpr std::size_t kMinRows = 512;
  if (!tiled || rows < kMinRows || cols == 0 || cols % 256 != 0 ||
      cols > static_cast<std::size_t>(kPreparedCols)) {
    return false;
  }
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const auto* data = static_cast<const std::uint8_t*>(weights);
  const int rows_int = static_cast<int>(rows);
  const int cols_int = static_cast<int>(cols);
  const int x_int = static_cast<int>(x_stride);
  const int y_int = static_cast<int>(y_stride);
  std::size_t offset = 0;
  // The tiles of a batch go into one launch: the kernel's `blockIdx.y` is the tile index
  // (`m0 = blockIdx.y * kRows`), so a 1 024-row chunk is one grid of 4 or 8 tiles per matrix
  // instead of that many launches with the batch sliced on the host. Every tile keeps its own
  // activation window, so the values are the tile's own.
  constexpr int kTileColsOut = kGroups * kTileRows;
  const std::size_t full_tiles = batch / kTileBatch;
  const std::size_t tiled_rows = full_tiles * kTileBatch;
  if (full_tiles > 0) {
    const bool use_prepared = prepared.prepared && type == kQ8_0;
    const int act_row = use_prepared ? prepared.row : 0;
    const int tiled = static_cast<int>(tiled_rows);
    if (!use_prepared) {
      if (type == kQ8_0) {
        const dim3 quant_grid(static_cast<unsigned>((cols / 32 + 31) / 32),
                              static_cast<unsigned>(tiled));
        QuantizeGemmActivations32Kernel<<<quant_grid, 32, 0, stream>>>(x_block, tiled,
                                                                      cols_int, x_int);
      } else {
        const dim3 quant_grid(static_cast<unsigned>((cols / 256 + 31) / 32),
                              static_cast<unsigned>(tiled));
        QuantizeGemmActivationsKernel<<<quant_grid, 32, 0, stream>>>(x_block, tiled,
                                                                    cols_int, x_int);
      }
    }
    const dim3 grid(static_cast<unsigned>((rows_int + kTileColsOut - 1) / kTileColsOut),
                    static_cast<unsigned>(full_tiles));
    switch (type) {
      case kQ4K:
        LaunchGemmVwmmaTileRowsGrid<kQ4K, false, kGroups, kWarpsPerGroup, kPasses,
                                    kRowTiles, kMinBlocks>(
            data, nullptr, nullptr, y_block, rows_int, cols_int, row_bytes, tiled, y_int,
            act_row, grid, stream);
        break;
      case kQ5K:
        LaunchGemmVwmmaTileRowsGrid<kQ5K, false, kGroups, kWarpsPerGroup, kPasses,
                                    kRowTiles, kMinBlocks>(
            data, nullptr, nullptr, y_block, rows_int, cols_int, row_bytes, tiled, y_int,
            act_row, grid, stream);
        break;
      case kQ6K:
        LaunchGemmVwmmaTileRowsGrid<kQ6K, false, kGroups, kWarpsPerGroup, kPasses,
                                    kRowTiles, kMinBlocks>(
            data, nullptr, nullptr, y_block, rows_int, cols_int, row_bytes, tiled, y_int,
            act_row, grid, stream);
        break;
      default:
        if (preswz.codes != nullptr) {
          LaunchGemmVwmmaTileRowsGrid<kQ8_0, true, kGroups, kWarpsPerGroup, kPasses,
                                      kRowTiles, kMinBlocks>(
              data, preswz.codes, preswz.scales, y_block, rows_int, cols_int, row_bytes,
              tiled, y_int, act_row, grid, stream);
        } else {
          LaunchGemmVwmmaTileRowsGrid<kQ8_0, false, kGroups, kWarpsPerGroup, kPasses,
                                      kRowTiles, kMinBlocks>(
              data, nullptr, nullptr, y_block, rows_int, cols_int, row_bytes, tiled, y_int,
              act_row, grid, stream);
        }
        break;
    }
    offset = tiled_rows;
  }
  // The under-one-tile remainder: `tails` runs it through the tile (the kernel predicates its
  // rows and its stores, so a partial tile clamps into the prepared buffer and drops the rows
  // past `batch`); otherwise it is the 32-row wide tile's, which re-reads the weights for
  // those rows and pays the integer dot.
  if (offset < batch && tails) {
    const std::size_t slice = batch - offset;
    const float* x = x_block + offset * x_stride;
    float* y = y_block + offset * y_stride;
    const int tile_rows = static_cast<int>(slice);
    const bool use_prepared = prepared.prepared && type == kQ8_0;
    int act_row = 0;
    if (use_prepared) {
      act_row = prepared.row + static_cast<int>(offset);
    } else if (type == kQ8_0) {
      const dim3 quant_grid(static_cast<unsigned>((cols / 32 + 31) / 32),
                            static_cast<unsigned>(tile_rows));
      QuantizeGemmActivations32Kernel<<<quant_grid, 32, 0, stream>>>(x, tile_rows,
                                                                    cols_int, x_int);
    } else {
      const dim3 quant_grid(static_cast<unsigned>((cols / 256 + 31) / 32),
                            static_cast<unsigned>(tile_rows));
      QuantizeGemmActivationsKernel<<<quant_grid, 32, 0, stream>>>(x, tile_rows, cols_int,
                                                                  x_int);
    }
    switch (type) {
      case kQ4K:
        LaunchGemmVwmmaTileRows<kQ4K, false, kGroups, kWarpsPerGroup, kPasses,
                                kRowTiles, kMinBlocks>(data, nullptr, nullptr, y,
                                                       rows_int, cols_int, row_bytes,
                                                       tile_rows, y_int, act_row, stream);
        break;
      case kQ5K:
        LaunchGemmVwmmaTileRows<kQ5K, false, kGroups, kWarpsPerGroup, kPasses,
                                kRowTiles, kMinBlocks>(data, nullptr, nullptr, y,
                                                       rows_int, cols_int, row_bytes,
                                                       tile_rows, y_int, act_row, stream);
        break;
      case kQ6K:
        LaunchGemmVwmmaTileRows<kQ6K, false, kGroups, kWarpsPerGroup, kPasses,
                                kRowTiles, kMinBlocks>(data, nullptr, nullptr, y,
                                                       rows_int, cols_int, row_bytes,
                                                       tile_rows, y_int, act_row, stream);
        break;
      default:
        if (preswz.codes != nullptr) {
          LaunchGemmVwmmaTileRows<kQ8_0, true, kGroups, kWarpsPerGroup, kPasses,
                                  kRowTiles, kMinBlocks>(data, preswz.codes,
                                                         preswz.scales, y, rows_int,
                                                         cols_int, row_bytes, tile_rows,
                                                         y_int, act_row, stream);
        } else {
          LaunchGemmVwmmaTileRows<kQ8_0, false, kGroups, kWarpsPerGroup, kPasses,
                                  kRowTiles, kMinBlocks>(data, nullptr, nullptr, y,
                                                         rows_int, cols_int, row_bytes,
                                                         tile_rows, y_int, act_row,
                                                         stream);
        }
        break;
    }
  }
  if (!tails && offset < batch) {
    // Under one tile the 32-row wide tile is the better path (`LING3_GEMM_TAILS=0`), on the
    // prepared window that starts at this offset.
    PreparedActivations tail = prepared;
    tail.row = prepared.row + static_cast<int>(offset);
    LaunchGemmWide(weights, type, rows, cols, x_block + offset * x_stride, batch - offset,
                   x_stride, y_block + offset * y_stride, y_stride, stream, tail);
  }
  return true;
}

/// 128-row tile (LING3_GEMM_128): four warps, eight 16-row slices, 32 output columns.
bool LaunchGemmVwmma128(const void* weights, StorageType type, std::size_t rows,
                        std::size_t cols, const float* x_block, std::size_t batch,
                        std::size_t x_stride, float* y_block, std::size_t y_stride,
                        hipStream_t stream, PreswzQ8_0 preswz, bool tails,
                        PreparedActivations prepared) {
  return LaunchGemmVwmmaRows<kGemm128Groups, kGemm128WarpsPerGroup, kGemm128Passes,
                             kGemm128RowTiles, kGemm128MinBlocks>(
      weights, type, rows, cols, x_block, batch, x_stride, y_block, y_stride, stream,
      preswz, tails, prepared);
}

/// 256-row tile (LING3_GEMM_256): eight warps, sixteen 16-row slices, the same 32
/// output columns and the same 8 KB weight tile as the 128-row one.
bool LaunchGemmVwmma256(const void* weights, StorageType type, std::size_t rows,
                        std::size_t cols, const float* x_block, std::size_t batch,
                        std::size_t x_stride, float* y_block, std::size_t y_stride,
                        hipStream_t stream, PreswzQ8_0 preswz, bool tails,
                        PreparedActivations prepared) {
  return LaunchGemmVwmmaRows<kGemm256Groups, kGemm256WarpsPerGroup, kGemm256Passes,
                             kGemm256RowTiles, kGemm256MinBlocks>(
      weights, type, rows, cols, x_block, batch, x_stride, y_block, y_stride, stream,
      preswz, tails, prepared);
}

/// One scale per 32 values (the Q8_0 layout). The 256-value quantiser above is what the
/// Q4_K/Q6_K prepared dots take; Q8_0 weights carry one scale per 32 values, so their prepared
/// dot needs the matching activation granularity to keep the numerics of DotRow<kQ8_0>.
__global__ void QuantizeActivations32Kernel(const float* x, int blocks, signed char* values,
                                            float* scales) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  const float* source = x + static_cast<std::size_t>(b) * 32;
  float amax = 0.0f;
  for (int j = 0; j < 32; ++j) {
    amax = fmaxf(amax, fabsf(source[j]));
  }
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  for (int j = 0; j < 32; ++j) {
    int a = __float2int_rn(source[j] * inverse);
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    values[b * 32 + j] = static_cast<signed char>(a);
  }
  scales[b] = scale;
}

/// `QuantizeGemmActivations32Kernel` over a whole norm output (`LING3_FUSED_QUANT`): the
/// per-tile quantisation the launchers run writes rows 0..tile-1, this one writes rows
/// 0..rows-1, so every projection of the norm can read its own window of the prepared
/// Q8_0 values and scales. The per-(row, 32) work is the same expression either way, so a
/// row's prepared values and scale do not depend on how many rows share the launch.
void LaunchQuantizeGemmActivations32(const float* x, std::size_t rows, std::size_t cols,
                                     std::size_t x_stride, hipStream_t stream) {
  if (rows == 0 || cols == 0 || cols % 32 != 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned>((cols / 32 + 31) / 32),
                  static_cast<unsigned>(rows));
  QuantizeGemmActivations32Kernel<<<grid, 32, 0, stream>>>(
      x, static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(x_stride));
}

void LaunchQuantizeActivations32(const float* x, std::size_t cols, signed char* values,
                                 float* scales, hipStream_t stream) {
  const int blocks = static_cast<int>(cols / 32);
  if (blocks == 0) {
    return;
  }
  QuantizeActivations32Kernel<<<(blocks + 31) / 32, 32, 0, stream>>>(x, blocks, values,
                                                                    scales);
}

void LaunchQuantizeActivations(const float* x, std::size_t cols,
                               signed char* values, float* scales,
                               hipStream_t stream) {
  const int blocks = static_cast<int>(cols / 256);
  QuantizeActivationsKernel<<<(blocks + 31) / 32, 32, 0, stream>>>(
      x, blocks, values, scales);
}

void LaunchGemvPrepared(const void* weights, StorageType type, std::size_t rows,
                        std::size_t cols, const signed char* values,
                        const float* scales, float* y, hipStream_t stream) {
  const int row_bytes = static_cast<int>(RowBytes(type, cols));
  const int warps = static_cast<int>(rows);
  const int blocks = (warps * 32 + kThreads - 1) / kThreads;
  const auto* data = static_cast<const std::uint8_t*>(weights);
  if (type == kQ4K) {
    GemvPreparedKernel<kQ4K><<<blocks, kThreads, 0, stream>>>(
        data, values, scales, y, static_cast<int>(rows), static_cast<int>(cols),
        row_bytes);
  } else if (type == kQ8_0) {
    GemvPreparedKernel<kQ8_0><<<blocks, kThreads, 0, stream>>>(
        data, values, scales, y, static_cast<int>(rows), static_cast<int>(cols),
        row_bytes);
  } else if (type == kQ6K) {
    GemvPreparedKernel<kQ6K><<<blocks, kThreads, 0, stream>>>(
        data, values, scales, y, static_cast<int>(rows), static_cast<int>(cols),
        row_bytes);
  }
}

void LaunchGemvPreparedEpi(const void* weights, std::size_t rows, std::size_t cols,
                           const signed char* values, const float* scales, float* y,
                           const float* aux, int epi, hipStream_t stream) {
  const int row_bytes = static_cast<int>(RowBytes(kQ8_0, cols));
  const int warps = static_cast<int>(rows);
  const int blocks = (warps * 32 + kThreads - 1) / kThreads;
  GemvPreparedQ8EpiKernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(weights), values, scales, y, warps,
      static_cast<int>(cols), row_bytes, aux, epi);
}

void LaunchGemvPreparedPair(const void* weights, std::size_t rows, std::size_t cols,
                            const signed char* values0, const float* scales0,
                            const signed char* values1, const float* scales1, float* y0,
                            float* y1, hipStream_t stream) {
  const int row_bytes = static_cast<int>(RowBytes(kQ8_0, cols));
  const int warps = static_cast<int>(rows);
  const int blocks = (warps * 32 + kThreads - 1) / kThreads;
  GemvPreparedPairKernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(weights), values0, scales0, values1, scales1, y0,
      y1, warps, static_cast<int>(cols), row_bytes);
}

void LaunchGemvPreparedPairDot4(const std::uint16_t* scales, const std::int8_t* codes,
                                std::size_t rows, std::size_t cols,
                                const signed char* values0, const float* scales0,
                                const signed char* values1, const float* scales1,
                                float* y0, float* y1, hipStream_t stream) {
  const int warps = static_cast<int>(rows);
  const int blocks = (warps * 32 + kThreads - 1) / kThreads;
  GemvPreparedPairDot4Kernel<<<blocks, kThreads, 0, stream>>>(
      scales, codes, values0, scales0, values1, scales1, y0, y1, warps,
      static_cast<int>(cols));
}

void LaunchGemvPreparedDot4(const std::uint16_t* scales, const std::int8_t* codes,
                            std::size_t rows, std::size_t cols,
                            const signed char* values, const float* value_scales,
                            float* y, hipStream_t stream) {
  const int warps = static_cast<int>(rows);
  const int blocks = (warps * 32 + kThreads - 1) / kThreads;
  GemvPreparedDot4Kernel<<<blocks, kThreads, 0, stream>>>(
      scales, codes, values, value_scales, y, static_cast<int>(rows),
      static_cast<int>(cols));
}

void LaunchRepackQ8_0Soa(const void* weights, std::size_t rows, std::size_t cols,
                         std::uint16_t* scales, std::int8_t* codes,
                         hipStream_t stream) {
  const std::size_t blocks = rows * (cols / 32);
  RepackQ8_0SoaKernel<<<static_cast<int>((blocks + kThreads - 1) / kThreads), kThreads,
                        0, stream>>>(static_cast<const std::uint8_t*>(weights),
                                     static_cast<int>(blocks), scales, codes);
}

void LaunchRmsNormQuant32(const float* x, const float* weight, float* y,
                          signed char* values, float* scales, std::size_t rows,
                          std::size_t cols, float eps, hipStream_t stream) {
  RmsNormQuant32Kernel<<<static_cast<int>(rows), kThreads, 0, stream>>>(
      x, cols, weight, y, cols, values, scales, static_cast<int>(rows),
      static_cast<int>(cols), eps);
}

void LaunchRmsNorm(const float* x, const float* weight, float* y,
                   std::size_t rows, std::size_t cols, float eps,
                   hipStream_t stream) {
  RmsNormKernel<<<static_cast<int>(rows), kThreads, 0, stream>>>(
      x, cols, weight, y, cols, static_cast<int>(rows), static_cast<int>(cols), eps);
}

void LaunchRmsNormRows(const float* x, std::size_t x_stride, const float* weight, float* y,
                       std::size_t y_stride, std::size_t rows, std::size_t cols,
                       float eps, hipStream_t stream) {
  RmsNormKernel<<<static_cast<int>(rows), kThreads, 0, stream>>>(
      x, x_stride, weight, y, y_stride, static_cast<int>(rows), static_cast<int>(cols),
      eps);
}

void LaunchRmsNormMulSigmoidQuant32(const float* x, const float* weight, const float* gate,
                                    float* y, signed char* values, float* scales,
                                    std::size_t rows, std::size_t cols, float eps,
                                    hipStream_t stream) {
  RmsNormMulSigmoidQuant32Kernel<<<static_cast<int>(rows), static_cast<int>(cols), 0,
                                   stream>>>(x, weight, gate, y, values, scales,
                                             static_cast<int>(rows),
                                             static_cast<int>(cols), eps);
}

void LaunchSilu(const float* x, float* y, std::size_t count, hipStream_t stream) {
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  SiluKernel<<<blocks, kThreads, 0, stream>>>(x, y, count);
}

void LaunchSiluMulInto(float* act, const float* up, std::size_t count,
                       hipStream_t stream) {
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  SiluMulIntoKernel<<<blocks, kThreads, 0, stream>>>(act, up, count);
}

void LaunchSiluMul(const float* x, const float* gate, float* y, std::size_t count,
                   hipStream_t stream) {
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  SiluMulKernel<<<blocks, kThreads, 0, stream>>>(x, gate, y, count);
}

bool LaunchSiluMulQuantizeBatch(const float* gate, const float* up, float* act,
                                std::size_t cols, std::size_t slots, std::int8_t* q,
                                float* scales, int* sums, std::int8_t* q32,
                                float* scales32, hipStream_t stream) {
  // The kernel owns whole 256-value blocks; a width that is not a multiple of 256 keeps
  // the three-launch path (nothing in this model is that shape).
  const int blocks = static_cast<int>(cols / 256);
  if (blocks == 0 || cols % 256 != 0 || slots == 0) {
    return false;
  }
  const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(slots));
  if (q32 != nullptr) {
    SiluMulQuantizeBatchKernel<true><<<grid, 32, 0, stream>>>(gate, up, act,
                                                             static_cast<int>(cols), q,
                                                             scales, sums, q32, scales32);
  } else {
    SiluMulQuantizeBatchKernel<false><<<grid, 32, 0, stream>>>(
        gate, up, act, static_cast<int>(cols), q, scales, sums, nullptr, nullptr);
  }
  return true;
}

}  // namespace gufo::ext::ling3_air::hip
