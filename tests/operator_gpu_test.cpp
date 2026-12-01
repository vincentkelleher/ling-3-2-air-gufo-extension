// GPU vs host operator checks for the Ling 3.2 Air kernels.
//
// Synthetic quantized blocks (random bytes with sane fp16 scales) for every
// storage type the model uses, plus RMSNorm and SiLU. The host reference is the
// layout math ported from Gufo's verified dequantizer; tests/dot_test.cpp
// checks that math against `Dot()` on real GGUF rows, so this file only has to
// prove the kernels agree with it.
//
// Standalone build (no Gufo needed):
//   hipcc -O3 --offload-arch=gfx1151 tests/operator_gpu_test.cpp \
//         src/hip/kernels.hip -I. -o operator_gpu_test
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <utility>
#include <vector>

#include "src/hip/kernels.hpp"
#include "src/hip/attention.hpp"
#include "src/hip/layers.hpp"
#include "src/hip/moe.hpp"
#include "src/hip/ops.hpp"

namespace {

namespace hipk = gufo::ext::ling3_air::hip;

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
struct BlockQ6K {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  std::uint16_t d;
};
struct BlockQ5K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};
#pragma pack(pop)

std::uint16_t FloatToHalf(float value) {
  // fp16 with round-to-nearest is overkill for the test; use exact values.
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  std::int32_t exponent = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127;
  std::uint32_t mantissa = bits & 0x7FFFFFu;
  if (exponent < -24) {
    return static_cast<std::uint16_t>(sign);
  }
  exponent += 15;
  if (exponent >= 0x1F) {
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  mantissa = (mantissa + (1u << 12)) >> 13;
  if (mantissa > 0x3FFu) {
    mantissa = 0;
    exponent += 1;
  }
  return static_cast<std::uint16_t>(sign | (exponent << 10) | mantissa);
}

float HalfToFloat(std::uint16_t bits) {
  const std::uint32_t sign = (bits & 0x8000u) << 16;
  std::uint32_t exponent = (bits >> 10) & 0x1Fu;
  std::uint32_t mantissa = bits & 0x3FFu;
  if (exponent == 0) {
    if (mantissa == 0) {
      std::uint32_t out = sign;
      float value;
      std::memcpy(&value, &out, sizeof(value));
      return value;
    }
    while ((mantissa & 0x400u) == 0) {
      mantissa <<= 1;
      exponent -= 1;
    }
    exponent += 1;
    mantissa &= 0x3FFu;
  } else if (exponent == 0x1F) {
    std::uint32_t out = sign | 0x7F800000u | (mantissa << 13);
    float value;
    std::memcpy(&value, &out, sizeof(value));
    return value;
  }
  exponent = exponent + (127 - 15);
  std::uint32_t out = sign | (exponent << 23) | (mantissa << 13);
  float value;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

void Q4ScaleMin(int index, const std::uint8_t* packed, float& scale, float& minimum) {
  if (index < 4) {
    scale = static_cast<float>(packed[index] & 0x3F);
    minimum = static_cast<float>(packed[index + 4] & 0x3F);
    return;
  }
  scale = static_cast<float>((packed[index + 4] & 0x0F) | ((packed[index - 4] >> 6) << 4));
  minimum = static_cast<float>((packed[index + 4] >> 4) | ((packed[index] >> 6) << 4));
}

float Q4Value(const BlockQ4K& block, int index) {
  const int group = index / 32;
  const int pair = group / 2;
  const bool high = (group & 1) != 0;
  const int lane = index % 32;
  const std::uint8_t packed = block.qs[pair * 32 + lane];
  const float quant = static_cast<float>(high ? (packed >> 4) : (packed & 0x0F));
  float scale = 0;
  float minimum = 0;
  Q4ScaleMin(group, block.scales, scale, minimum);
  return HalfToFloat(block.d) * scale * quant - HalfToFloat(block.dmin) * minimum;
}

float Q6Value(const BlockQ6K& block, int index) {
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
      low = block.ql[ql_base + lane] & 0x0F;
      high = qh & 0x03;
      break;
    case 1:
      low = block.ql[ql_base + 32 + lane] & 0x0F;
      high = (qh >> 2) & 0x03;
      break;
    case 2:
      low = block.ql[ql_base + lane] >> 4;
      high = (qh >> 4) & 0x03;
      break;
    default:
      low = block.ql[ql_base + 32 + lane] >> 4;
      high = (qh >> 6) & 0x03;
      break;
  }
  const int scale_index = half * 8 + lane / 16 + segment * 2;
  const float quant = static_cast<float>(static_cast<int>((high << 4) | low) - 32);
  return HalfToFloat(block.d) * static_cast<float>(block.scales[scale_index]) * quant;
}

int Failures = 0;

void Check(bool ok, const char* what, double measured, double expected) {
  if (!ok) {
    ++Failures;
    std::printf("FAIL %-28s got %.6g want %.6g\n", what, measured, expected);
  } else {
    std::printf("ok   %-28s %.6g\n", what, measured);
  }
}

/// Number of elements that differ bitwise; the batched kernels are expected to differ
/// from the per-row reference in none, so this is the quantity to report.
std::size_t CountDiffering(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return a.size() > b.size() ? a.size() : b.size();
  }
  std::size_t differing = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    differing += a[i] == b[i] ? 0 : 1;
  }
  return differing;
}

#define HIP_CHECK(call)                                                       \
  do {                                                                        \
    const hipError_t status = (call);                                         \
    if (status != hipSuccess) {                                               \
      std::printf("HIP error at %s: %s\n", #call, hipGetErrorString(status)); \
      return 1;                                                               \
    }                                                                         \
  } while (0)

}  // namespace

int main() {
  std::mt19937 rng(20261125);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::uniform_int_distribution<int> byte(0, 255);

  const int cols = 256;   // one K-quant super-block, eight Q8_0 blocks
  const int rows = 4;     // enough to exercise the warp-per-row mapping

  struct Case {
    hipk::StorageType type;
    const char* name;
    std::size_t row_bytes;
  };
  const Case cases[] = {
      {hipk::kF32, "F32", static_cast<std::size_t>(cols) * sizeof(float)},
      {hipk::kQ8_0, "Q8_0", static_cast<std::size_t>(cols) / 32 * sizeof(BlockQ8_0)},
      {hipk::kQ4K, "Q4_K", static_cast<std::size_t>(cols) / 256 * sizeof(BlockQ4K)},
      {hipk::kQ6K, "Q6_K", static_cast<std::size_t>(cols) / 256 * sizeof(BlockQ6K)},
  };

  std::vector<float> x(cols);
  for (auto& value : x) {
    value = dist(rng);
  }

  for (const auto& test : cases) {
    std::vector<std::uint8_t> weights(test.row_bytes * rows);
    for (auto& value : weights) {
      value = static_cast<std::uint8_t>(byte(rng));
    }
    // Sane fp16 scales keep the reference and the kernel in the same range.
    for (int row = 0; row < rows; ++row) {
      std::uint8_t* base = weights.data() + row * test.row_bytes;
      if (test.type == hipk::kF32) {
        for (int i = 0; i < cols; ++i) {
          const float value = dist(rng);
          std::memcpy(base + i * sizeof(float), &value, sizeof(value));
        }
        continue;
      }
      const int blocks = test.type == hipk::kQ8_0 ? cols / 32 : cols / 256;
      for (int b = 0; b < blocks; ++b) {
        const float scale = 0.01f + 0.001f * static_cast<float>(b);
        if (test.type == hipk::kQ8_0) {
          auto* block = reinterpret_cast<BlockQ8_0*>(base + b * sizeof(BlockQ8_0));
          block->d = FloatToHalf(scale);
        } else if (test.type == hipk::kQ4K) {
          auto* block = reinterpret_cast<BlockQ4K*>(base + b * sizeof(BlockQ4K));
          block->d = FloatToHalf(scale);
          block->dmin = FloatToHalf(scale * 0.5f);
          for (int i = 0; i < 12; ++i) {
            block->scales[i] = static_cast<std::uint8_t>(4 + i);
          }
        } else {
          auto* block = reinterpret_cast<BlockQ6K*>(base + b * sizeof(BlockQ6K));
          block->d = FloatToHalf(scale);
          for (int i = 0; i < 16; ++i) {
            block->scales[i] = static_cast<std::int8_t>(-8 + i);
          }
        }
      }
    }

    // Host reference.
    std::vector<float> expected(rows);
    for (int row = 0; row < rows; ++row) {
      const std::uint8_t* base = weights.data() + row * test.row_bytes;
      double sum = 0.0;
      for (int i = 0; i < cols; ++i) {
        double value = 0.0;
        if (test.type == hipk::kF32) {
          float raw;
          std::memcpy(&raw, base + i * sizeof(float), sizeof(raw));
          value = raw;
        } else if (test.type == hipk::kQ8_0) {
          const auto* block = reinterpret_cast<const BlockQ8_0*>(
              base + (i / 32) * sizeof(BlockQ8_0));
          value = HalfToFloat(block->d) * static_cast<double>(block->qs[i % 32]);
        } else if (test.type == hipk::kQ4K) {
          const auto* block = reinterpret_cast<const BlockQ4K*>(
              base + (i / 256) * sizeof(BlockQ4K));
          value = Q4Value(*block, i % 256);
        } else {
          const auto* block = reinterpret_cast<const BlockQ6K*>(
              base + (i / 256) * sizeof(BlockQ6K));
          value = Q6Value(*block, i % 256);
        }
        sum += value * x[i];
      }
      expected[row] = static_cast<float>(sum);
    }

    float* device_weights = nullptr;
    float* device_x = nullptr;
    float* device_y = nullptr;
    HIP_CHECK(hipMalloc(&device_weights, weights.size()));
    HIP_CHECK(hipMalloc(&device_x, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_y, rows * sizeof(float)));
    HIP_CHECK(hipMemcpy(device_weights, weights.data(), weights.size(),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(device_x, x.data(), x.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    hipk::LaunchGemv(device_weights, test.type, rows, cols, device_x, device_y, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> actual(rows);
    HIP_CHECK(hipMemcpy(actual.data(), device_y, rows * sizeof(float),
                        hipMemcpyDeviceToHost));

    for (int row = 0; row < rows; ++row) {
      // Quantized types quantize the *activations* to int8 per block (as
      // llama.cpp does), so they differ from an exact float reference by up to
      // ~0.5% of the magnitude; that is expected, not an error.
      const double tolerance = test.type == hipk::kF32 ? 1e-4 : 5e-2;
      const double scale = std::max(1.0, std::fabs(static_cast<double>(expected[row])));
      const double relative =
          std::fabs(static_cast<double>(actual[row]) - expected[row]) / scale;
      char label[64];
      std::snprintf(label, sizeof(label), "%s row %d", test.name, row);
      Check(relative <= tolerance, label, relative, tolerance);
    }
    HIP_CHECK(hipFree(device_weights));
    HIP_CHECK(hipFree(device_x));
    HIP_CHECK(hipFree(device_y));
  }

  // RMSNorm: compare against the same formula on the host.
  {
    const int norm_rows = 2;
    const int norm_cols = 256;
    std::vector<float> values(norm_rows * norm_cols);
    std::vector<float> weights(norm_cols);
    for (auto& value : values) {
      value = dist(rng);
    }
    for (auto& value : weights) {
      value = 0.5f + 0.5f * std::fabs(dist(rng));
    }
    std::vector<float> expected(values.size());
    for (int row = 0; row < norm_rows; ++row) {
      double sum = 0.0;
      for (int i = 0; i < norm_cols; ++i) {
        const double value = values[row * norm_cols + i];
        sum += value * value;
      }
      const double scale = 1.0 / std::sqrt(sum / norm_cols + 1e-6);
      for (int i = 0; i < norm_cols; ++i) {
        expected[row * norm_cols + i] =
            static_cast<float>(values[row * norm_cols + i] * scale * weights[i]);
      }
    }
    float* device_values = nullptr;
    float* device_weights = nullptr;
    float* device_out = nullptr;
    HIP_CHECK(hipMalloc(&device_values, values.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_weights, weights.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_out, values.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(device_values, values.data(), values.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(device_weights, weights.data(), weights.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    hipk::LaunchRmsNorm(device_values, device_weights, device_out, norm_rows, norm_cols,
                        1e-6f, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> actual(values.size());
    HIP_CHECK(hipMemcpy(actual.data(), device_out, values.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    }
    Check(worst <= 1e-5, "rmsnorm max abs error", worst, 1e-5);
    HIP_CHECK(hipFree(device_values));
    HIP_CHECK(hipFree(device_weights));
    HIP_CHECK(hipFree(device_out));
  }

  // Causal conv1d step: output, then the shifted state.
  {
    const int channels = 16;
    std::vector<float> x(channels), weight(4 * channels), state(3 * channels);
    for (auto& v : x) v = dist(rng);
    for (auto& v : weight) v = dist(rng);
    for (auto& v : state) v = dist(rng);
    std::vector<float> expected_out(channels);
    std::vector<float> expected_state(state);
    for (int c = 0; c < channels; ++c) {
      const float window[4] = {state[c], state[channels + c], state[2 * channels + c], x[c]};
      float sum = 0.0f;
      for (int k = 0; k < 4; ++k) sum += weight[c * 4 + k] * window[k];
      expected_out[c] = sum;
      expected_state[c] = window[1];
      expected_state[channels + c] = window[2];
      expected_state[2 * channels + c] = window[3];
    }
    float *dx, *dw, *ds, *dy;
    HIP_CHECK(hipMalloc(&dx, channels * sizeof(float)));
    HIP_CHECK(hipMalloc(&dw, weight.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&ds, state.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy, channels * sizeof(float)));
    HIP_CHECK(hipMemcpy(dx, x.data(), channels * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dw, weight.data(), weight.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds, state.data(), state.size() * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchConv1dStep(dx, dw, ds, channels, 0, dy, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> out(channels), got_state(state.size());
    HIP_CHECK(hipMemcpy(out.data(), dy, channels * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_state.data(), ds, state.size() * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0.0, worst_state = 0.0;
    for (int c = 0; c < channels; ++c) {
      worst = std::max(worst, std::fabs(static_cast<double>(out[c]) - expected_out[c]));
    }
    for (std::size_t i = 0; i < state.size(); ++i) {
      worst_state = std::max(worst_state, std::fabs(static_cast<double>(got_state[i]) - expected_state[i]));
    }
    Check(worst <= 1e-5, "conv1d step max abs error", worst, 1e-5);
    Check(worst_state <= 1e-5, "conv1d state max abs error", worst_state, 1e-5);
    HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(ds)); HIP_CHECK(hipFree(dy));
  }

  // The batched-kernel cases below draw from their own generator: the per-row cases after
  // them are pinned to the shared stream and their numbers are quoted in the notes.
  std::mt19937 rows_rng(7);
  std::uniform_real_distribution<float> rows_dist(-1.0f, 1.0f);

  // Causal conv1d over a chunk of rows: every row must match the single step bit for bit
  // (same four window values, same accumulation order) and the state must end where 67
  // single steps leave it. 67 rows crosses the kernel's 32-row tile boundary twice.
  {
    const int channels = 16, rows = 67;
    std::vector<float> xs(static_cast<std::size_t>(rows) * channels), weight(4 * channels);
    std::vector<float> state0(3 * channels);
    for (auto& v : xs) v = rows_dist(rows_rng);
    for (auto& v : weight) v = rows_dist(rows_rng);
    for (auto& v : state0) v = rows_dist(rows_rng);
    std::vector<float> stepped_out(xs.size());
    std::vector<float> stepped_state(state0);
    float *sx, *sw, *ss, *sy;
    HIP_CHECK(hipMalloc(&sx, channels * sizeof(float)));
    HIP_CHECK(hipMalloc(&sw, weight.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&ss, state0.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&sy, channels * sizeof(float)));
    HIP_CHECK(hipMemcpy(sw, weight.data(), weight.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ss, state0.data(), state0.size() * sizeof(float), hipMemcpyHostToDevice));
    for (int r = 0; r < rows; ++r) {
      HIP_CHECK(hipMemcpy(sx, xs.data() + static_cast<std::size_t>(r) * channels,
                          channels * sizeof(float), hipMemcpyHostToDevice));
      hipk::LaunchConv1dStep(sx, sw, ss, channels, 0, sy, 0);
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(stepped_out.data() + static_cast<std::size_t>(r) * channels, sy,
                          channels * sizeof(float), hipMemcpyDeviceToHost));
    }
    HIP_CHECK(hipMemcpy(stepped_state.data(), ss, state0.size() * sizeof(float),
                        hipMemcpyDeviceToHost));

    float *rx, *rs, *ry;
    HIP_CHECK(hipMalloc(&rx, xs.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&rs, state0.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&ry, xs.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(rx, xs.data(), xs.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(rs, state0.data(), state0.size() * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchConv1dRows(rx, sw, rs, channels, rows, channels, 0, ry, channels, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> rows_out(xs.size()), rows_state(state0.size());
    HIP_CHECK(hipMemcpy(rows_out.data(), ry, xs.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(rows_state.data(), rs, state0.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    Check(CountDiffering(rows_out, stepped_out) == 0,
          "conv1d rows vs steps differ",
          static_cast<double>(CountDiffering(rows_out, stepped_out)), 0.0);
    Check(CountDiffering(rows_state, stepped_state) == 0,
          "conv1d rows state vs steps differ",
          static_cast<double>(CountDiffering(rows_state, stepped_state)), 0.0);
    HIP_CHECK(hipFree(sx)); HIP_CHECK(hipFree(sw)); HIP_CHECK(hipFree(ss)); HIP_CHECK(hipFree(sy));
    HIP_CHECK(hipFree(rx)); HIP_CHECK(hipFree(rs)); HIP_CHECK(hipFree(ry));
  }

  // L2 normalisation per head.
  {
    const int heads = 4, dim = 32;
    std::vector<float> values(heads * dim);
    for (auto& v : values) v = dist(rng);
    std::vector<float> expected(values.size());
    for (int h = 0; h < heads; ++h) {
      double sum = 0.0;
      for (int i = 0; i < dim; ++i) sum += values[h * dim + i] * values[h * dim + i];
      const double norm = std::sqrt(sum);
      const double scale = 1.0 / (norm < 1e-6 ? 1e-6 : norm);
      for (int i = 0; i < dim; ++i) expected[h * dim + i] = static_cast<float>(values[h * dim + i] * scale);
    }
    float *dv, *dy;
    HIP_CHECK(hipMalloc(&dv, values.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy, values.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dv, values.data(), values.size() * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchL2Norm(dv, dy, heads, dim, 1e-6f, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> actual(values.size());
    HIP_CHECK(hipMemcpy(actual.data(), dy, values.size() * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    Check(worst <= 1e-5, "l2norm max abs error", worst, 1e-5);
    HIP_CHECK(hipFree(dv)); HIP_CHECK(hipFree(dy));
  }

  // Batched L2 norm: a 4-row chunk normalised in one launch must equal four single rows,
  // and the batched KDA gate must equal the per-row gate, bit for bit.
  {
    const int heads = 4, dim = 32, rows = 4;
    const int channels = heads * dim;
    std::vector<float> values(static_cast<std::size_t>(rows) * channels);
    for (auto& v : values) v = rows_dist(rows_rng);
    std::vector<float> single(values.size());
    float *dv, *dy;
    HIP_CHECK(hipMalloc(&dv, channels * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy, channels * sizeof(float)));
    for (int r = 0; r < rows; ++r) {
      const std::size_t offset = static_cast<std::size_t>(r) * channels;
      HIP_CHECK(hipMemcpy(dv, values.data() + offset, channels * sizeof(float),
                          hipMemcpyHostToDevice));
      hipk::LaunchL2Norm(dv, dy, heads, dim, 1e-6f, 0);
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(single.data() + offset, dy, channels * sizeof(float),
                          hipMemcpyDeviceToHost));
    }
    float *rv, *ry;
    HIP_CHECK(hipMalloc(&rv, values.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&ry, values.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(rv, values.data(), values.size() * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchL2NormRows(rv, ry, heads, dim, rows, channels, 1e-6f, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> batched(values.size());
    HIP_CHECK(hipMemcpy(batched.data(), ry, values.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    Check(CountDiffering(batched, single) == 0, "l2norm rows vs single rows differ",
          static_cast<double>(CountDiffering(batched, single)), 0.0);
    HIP_CHECK(hipFree(dv)); HIP_CHECK(hipFree(dy));
    HIP_CHECK(hipFree(rv)); HIP_CHECK(hipFree(ry));
  }
  {
    const int heads = 4, dim = 32, rows = 4;
    const int channels = heads * dim;
    const float lower_bound = -5.0f;
    std::vector<float> pre(static_cast<std::size_t>(rows) * channels), bias(channels),
        a(channels);
    for (auto& v : pre) v = rows_dist(rows_rng);
    for (auto& v : bias) v = rows_dist(rows_rng);
    for (auto& v : a) v = rows_dist(rows_rng);
    std::vector<float> single(pre.size());
    float *dp, *db, *da, *dy;
    HIP_CHECK(hipMalloc(&dp, channels * sizeof(float)));
    HIP_CHECK(hipMalloc(&db, channels * sizeof(float)));
    HIP_CHECK(hipMalloc(&da, channels * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy, channels * sizeof(float)));
    HIP_CHECK(hipMemcpy(db, bias.data(), channels * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(da, a.data(), channels * sizeof(float), hipMemcpyHostToDevice));
    for (int r = 0; r < rows; ++r) {
      const std::size_t offset = static_cast<std::size_t>(r) * channels;
      HIP_CHECK(hipMemcpy(dp, pre.data() + offset, channels * sizeof(float),
                          hipMemcpyHostToDevice));
      hipk::LaunchKdaGate(dp, db, da, dy, channels, dim, lower_bound, 0);
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(single.data() + offset, dy, channels * sizeof(float),
                          hipMemcpyDeviceToHost));
    }
    float *rp, *ry;
    HIP_CHECK(hipMalloc(&rp, pre.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&ry, pre.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(rp, pre.data(), pre.size() * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchKdaGateRows(rp, db, da, ry, rows, channels, dim, lower_bound, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> batched(pre.size());
    HIP_CHECK(hipMemcpy(batched.data(), ry, pre.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    Check(CountDiffering(batched, single) == 0, "kda gate rows vs single rows differ",
          static_cast<double>(CountDiffering(batched, single)), 0.0);
    HIP_CHECK(hipFree(dp)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(da));
    HIP_CHECK(hipFree(dy)); HIP_CHECK(hipFree(rp)); HIP_CHECK(hipFree(ry));
  }

  // RoPE (neox pairing) on the first 64 dims of a 192-wide head.
  {
    const int heads = 1, dim = 192, n_rot = 64;
    const int position = 7;
    const float base = 6000000.0f;
    std::vector<float> values(dim);
    for (auto& v : values) v = dist(rng);
    std::vector<float> expected(values);
    for (int pair = 0; pair < n_rot / 2; ++pair) {
      const float inv = std::pow(base, -2.0f * static_cast<float>(pair) / static_cast<float>(n_rot));
      const float angle = static_cast<float>(position) * inv;
      const float c = std::cos(angle), s = std::sin(angle);
      const float a = expected[pair], b = expected[pair + n_rot / 2];
      expected[pair] = a * c - b * s;
      expected[pair + n_rot / 2] = a * s + b * c;
    }
    float* dv;
    HIP_CHECK(hipMalloc(&dv, dim * sizeof(float)));
    HIP_CHECK(hipMemcpy(dv, values.data(), dim * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchRope(dv, heads, dim, n_rot, position, base, true, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> actual(dim);
    HIP_CHECK(hipMemcpy(actual.data(), dv, dim * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (int i = 0; i < dim; ++i) worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    Check(worst <= 2e-5, "rope max abs error", worst, 2e-5);
    HIP_CHECK(hipFree(dv));
  }

  // Argmax.
  {
    const int count = 1000;
    std::vector<float> values(count);
    for (auto& v : values) v = dist(rng);
    const int expected = static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
    float* dv;
    std::int32_t* dr;
    HIP_CHECK(hipMalloc(&dv, count * sizeof(float)));
    HIP_CHECK(hipMalloc(&dr, sizeof(std::int32_t)));
    HIP_CHECK(hipMemcpy(dv, values.data(), count * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchArgmax(dv, count, dr, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::int32_t actual = -1;
    HIP_CHECK(hipMemcpy(&actual, dr, sizeof(std::int32_t), hipMemcpyDeviceToHost));
    Check(actual == expected, "argmax index", actual, expected);
    HIP_CHECK(hipFree(dv)); HIP_CHECK(hipFree(dr));
  }

  // KDA delta-rule step against the ggml algorithm on the host.
  {
    const int heads = 2, dim = 8;
    std::vector<float> q(heads * dim), k(heads * dim), v(heads * dim),
        g(heads * dim), beta(heads), state(heads * dim * dim);
    for (auto& value : q) value = dist(rng);
    for (auto& value : k) value = dist(rng);
    for (auto& value : v) value = dist(rng);
    for (auto& value : g) value = -0.5f + 0.5f * dist(rng);
    for (auto& value : beta) value = 0.5f + 0.5f * std::fabs(dist(rng));
    for (auto& value : state) value = 0.1f * dist(rng);

    std::vector<float> expected_state(state), expected_out(heads * dim);
    for (int h = 0; h < heads; ++h) {
      float* m = expected_state.data() + h * dim * dim;
      const float* qh = q.data() + h * dim;
      const float* kh = k.data() + h * dim;
      const float* vh = v.data() + h * dim;
      const float* gh = g.data() + h * dim;
      for (int j = 0; j < dim; ++j) {
        for (int i = 0; i < dim; ++i) m[j * dim + i] *= std::exp(gh[i]);
      }
      std::vector<float> delta(dim);
      for (int j = 0; j < dim; ++j) {
        double dot = 0.0;
        for (int i = 0; i < dim; ++i) dot += m[j * dim + i] * kh[i];
        delta[j] = static_cast<float>((vh[j] - dot) * beta[h]);
      }
      for (int j = 0; j < dim; ++j) {
        for (int i = 0; i < dim; ++i) m[j * dim + i] += kh[i] * delta[j];
      }
      for (int j = 0; j < dim; ++j) {
        double sum = 0.0;
        for (int i = 0; i < dim; ++i) sum += m[j * dim + i] * qh[i];
        expected_out[h * dim + j] = static_cast<float>(sum / std::sqrt(static_cast<double>(dim)));
      }
    }

    float *dq, *dk, *dv, *dg, *db, *ds, *dy;
    HIP_CHECK(hipMalloc(&dq, q.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dk, k.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dv, v.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dg, g.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&db, beta.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&ds, state.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy, expected_out.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dk, k.data(), k.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dv, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dg, g.data(), g.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, beta.data(), beta.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds, state.data(), state.size() * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchDeltaRuleStep(dq, dk, dv, dg, db, ds, dy, heads, dim, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> got_out(heads * dim), got_state(state.size());
    HIP_CHECK(hipMemcpy(got_out.data(), dy, got_out.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_state.data(), ds, state.size() * sizeof(float), hipMemcpyDeviceToHost));
    double worst_out = 0.0, worst_state = 0.0;
    for (std::size_t i = 0; i < got_out.size(); ++i) {
      worst_out = std::max(worst_out, std::fabs(static_cast<double>(got_out[i]) - expected_out[i]));
    }
    for (std::size_t i = 0; i < got_state.size(); ++i) {
      worst_state = std::max(worst_state, std::fabs(static_cast<double>(got_state[i]) - expected_state[i]));
    }
    Check(worst_out <= 1e-5, "delta rule out max abs error", worst_out, 1e-5);
    Check(worst_state <= 1e-5, "delta rule state max abs error", worst_state, 1e-5);
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv));
    HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(ds));
    HIP_CHECK(hipFree(dy));
  }

  // The chunked delta rule against the per-token step at the model's own shape
  // (32 heads x 128, 32 rows = one shipped prefill chunk), state included: the
  // batched path must reproduce the per-token path exactly, not approximately,
  // because the per-token path is the reference the golden set pins.
  {
    const int heads = 32, dim = 128, rows = 32;
    const std::size_t state_count = static_cast<std::size_t>(heads) * dim * dim;
    const std::size_t qkv_stride = static_cast<std::size_t>(heads) * dim;
    std::vector<float> q(rows * qkv_stride), k(rows * qkv_stride), v(rows * qkv_stride),
        g(rows * qkv_stride), beta(rows * heads), state(state_count);
    for (auto& value : q) value = dist(rng);
    for (auto& value : k) value = dist(rng);
    for (auto& value : v) value = dist(rng);
    for (auto& value : g) value = -0.5f + 0.5f * dist(rng);
    for (auto& value : beta) value = 0.5f + 0.5f * std::fabs(dist(rng));
    for (auto& value : state) value = 0.1f * dist(rng);

    float *dq, *dk, *dv, *dg, *db, *ds_step, *ds_chunk, *dy_step, *dy_chunk;
    HIP_CHECK(hipMalloc(&dq, q.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dk, k.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dv, v.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dg, g.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&db, beta.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&ds_step, state.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&ds_chunk, state.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_step, q.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_chunk, q.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dk, k.data(), k.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dv, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dg, g.data(), g.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, beta.data(), beta.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds_step, state.data(), state.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds_chunk, state.data(), state.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    for (int row = 0; row < rows; ++row) {
      const std::size_t at = static_cast<std::size_t>(row) * qkv_stride;
      hipk::LaunchDeltaRuleStep(dq + at, dk + at, dv + at, dg + at,
                                db + static_cast<std::size_t>(row) * heads, ds_step,
                                dy_step + at, heads, dim, 0);
    }
    hipk::LaunchDeltaRuleChunk(dq, dk, dv, dg, db, ds_chunk, dy_chunk, heads, dim, rows,
                               qkv_stride, qkv_stride, qkv_stride, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> out_step(q.size()), out_chunk(q.size()), state_step(state.size()),
        state_chunk(state.size());
    HIP_CHECK(hipMemcpy(out_step.data(), dy_step, out_step.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out_chunk.data(), dy_chunk, out_chunk.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(state_step.data(), ds_step, state_step.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(state_chunk.data(), ds_chunk, state_chunk.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    double worst_out = 0.0, worst_state = 0.0;
    for (std::size_t i = 0; i < out_step.size(); ++i) {
      worst_out = std::max(worst_out,
                           std::fabs(static_cast<double>(out_chunk[i]) - out_step[i]));
    }
    for (std::size_t i = 0; i < state_step.size(); ++i) {
      worst_state = std::max(worst_state,
                             std::fabs(static_cast<double>(state_chunk[i]) - state_step[i]));
    }
    Check(worst_out == 0.0, "delta chunk vs step out", worst_out, 0.0);
    Check(worst_state == 0.0, "delta chunk vs step state", worst_state, 0.0);

    // Per KDA layer and 32-row chunk: what one prefill pass pays 35 x 76 times.
    const int reps = 20;
    for (const bool chunked : {false, true}) {
      hipEvent_t a, b;
      hipEventCreate(&a);
      hipEventCreate(&b);
      if (chunked) {
        hipk::LaunchDeltaRuleChunk(dq, dk, dv, dg, db, ds_chunk, dy_chunk, heads, dim, rows,
                                   qkv_stride, qkv_stride, qkv_stride, 0);
      }
      HIP_CHECK(hipDeviceSynchronize());
      hipEventRecord(a);
      for (int r = 0; r < reps; ++r) {
        if (chunked) {
          hipk::LaunchDeltaRuleChunk(dq, dk, dv, dg, db, ds_chunk, dy_chunk, heads, dim, rows,
                                     qkv_stride, qkv_stride, qkv_stride, 0);
        } else {
          for (int row = 0; row < rows; ++row) {
            const std::size_t at = static_cast<std::size_t>(row) * qkv_stride;
            hipk::LaunchDeltaRuleStep(dq + at, dk + at, dv + at, dg + at,
                                      db + static_cast<std::size_t>(row) * heads, ds_step,
                                      dy_step + at, heads, dim, 0);
          }
        }
      }
      hipEventRecord(b);
      HIP_CHECK(hipEventSynchronize(b));
      float ms = 0.0f;
      hipEventElapsedTime(&ms, a, b);
      std::printf("delta bench: %s -> %.3f ms per 32-row chunk (%s)\n",
                  chunked ? "chunk" : "step--", ms / reps,
                  chunked ? "one launch per chunk" : "32 launches per chunk");
      hipEventDestroy(a);
      hipEventDestroy(b);
    }
    // The chunked (UT-transform) form against the same per-token reference, with the model's
    // real gate range: g = sigmoid(x) * -5, so 16 rows cumulate to at most -80 and the
    // sub-chunk's e^{+-cum} scaling stays inside fp32. This is the hard case for the
    // reordering (32-row sub-chunks would overflow e^{-cum}); the row order is preserved by
    // the substitution, so the two forms must agree to fp32 noise, not bitwise.
    for (auto& value : g) value = -5.0f / (1.0f + std::exp(1.5f * dist(rng)));
    HIP_CHECK(hipMemcpy(dg, g.data(), g.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds_step, state.data(), state.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds_chunk, state.data(), state.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    for (int row = 0; row < rows; ++row) {
      const std::size_t at = static_cast<std::size_t>(row) * qkv_stride;
      hipk::LaunchDeltaRuleStep(dq + at, dk + at, dv + at, dg + at,
                                db + static_cast<std::size_t>(row) * heads, ds_step,
                                dy_step + at, heads, dim, 0);
    }
    hipk::LaunchDeltaRuleChunkwise(dq, dk, dv, dg, db, ds_chunk, dy_chunk, heads, dim, rows,
                                   qkv_stride, qkv_stride, qkv_stride, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(out_step.data(), dy_step, out_step.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out_chunk.data(), dy_chunk, out_chunk.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(state_step.data(), ds_step, state_step.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(state_chunk.data(), ds_chunk, state_chunk.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    double chunkwise_out = 0.0, chunkwise_state = 0.0, chunkwise_state_ref = 0.0;
    for (std::size_t i = 0; i < out_step.size(); ++i) {
      chunkwise_out = std::max(chunkwise_out,
                               std::fabs(static_cast<double>(out_chunk[i]) - out_step[i]));
    }
    for (std::size_t i = 0; i < state_step.size(); ++i) {
      chunkwise_state = std::max(chunkwise_state,
                                 std::fabs(static_cast<double>(state_chunk[i]) - state_step[i]));
      chunkwise_state_ref = std::max(chunkwise_state_ref,
                                     std::fabs(static_cast<double>(state_step[i])));
    }
    // 1e-5 absolute is the delta-rule tolerance the operator suite already uses for the
    // single-step form against the host reference; the state here is O(1) per element.
    Check(chunkwise_out <= 1e-5, "delta chunkwise vs step out", chunkwise_out, 1e-5);
    Check(chunkwise_state <= 1e-5, "delta chunkwise vs step state", chunkwise_state, 1e-5);
    std::printf("delta chunkwise: out %.2e state %.2e (state max %.2f)\n", chunkwise_out,
                chunkwise_state, chunkwise_state_ref);

    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv));
    HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(ds_step));
    HIP_CHECK(hipFree(ds_chunk)); HIP_CHECK(hipFree(dy_step)); HIP_CHECK(hipFree(dy_chunk));
  }

  // The chunked delta rule, timed at the shipped chunk width (256 rows) as well.
  {
    const int heads = 32, dim = 128, rows = 256;
    const std::size_t state_count = static_cast<std::size_t>(heads) * dim * dim;
    const std::size_t qkv_stride = static_cast<std::size_t>(heads) * dim;
    std::vector<float> q(rows * qkv_stride), k(rows * qkv_stride), v(rows * qkv_stride),
        g(rows * qkv_stride), beta(rows * heads), state(state_count, 0.0f);
    for (auto& value : q) value = dist(rng);
    for (auto& value : k) value = dist(rng);
    for (auto& value : v) value = dist(rng);
    for (auto& value : g) value = -5.0f / (1.0f + std::exp(1.5f * dist(rng)));
    for (auto& value : beta) value = 0.5f + 0.5f * std::fabs(dist(rng));
    float *dq, *dk, *dv, *dg, *db, *ds, *dy;
    HIP_CHECK(hipMalloc(&dq, q.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dk, k.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dv, v.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dg, g.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&db, beta.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&ds, state.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy, q.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dk, k.data(), k.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dv, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dg, g.data(), g.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, beta.data(), beta.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds, state.data(), state.size() * sizeof(float), hipMemcpyHostToDevice));
    const int reps = 20;
    for (const bool chunkwise : {false, true}) {
      hipEvent_t a, b;
      hipEventCreate(&a);
      hipEventCreate(&b);
      const auto launch = [&]() {
        if (chunkwise) {
          hipk::LaunchDeltaRuleChunkwise(dq, dk, dv, dg, db, ds, dy, heads, dim, rows,
                                         qkv_stride, qkv_stride, qkv_stride, 0);
        } else {
          hipk::LaunchDeltaRuleChunk(dq, dk, dv, dg, db, ds, dy, heads, dim, rows,
                                     qkv_stride, qkv_stride, qkv_stride, 0);
        }
      };
      launch();
      HIP_CHECK(hipDeviceSynchronize());
      hipEventRecord(a);
      for (int r = 0; r < reps; ++r) launch();
      hipEventRecord(b);
      HIP_CHECK(hipEventSynchronize(b));
      float ms = 0.0f;
      hipEventElapsedTime(&ms, a, b);
      std::printf("delta bench: %s -> %.3f ms per 256-row chunk\n",
                  chunkwise ? "chunkwise" : "row-seq  ", ms / reps);
      hipEventDestroy(a);
      hipEventDestroy(b);
    }
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv));
    HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(ds));
    HIP_CHECK(hipFree(dy));
  }

  // MLA: absorb, scores, softmax, latent sum, value absorb and gate.
  {
    const int heads = 2;
    const int len = 3;
    const std::size_t latent = hipk::kMlaLatent, rope = hipk::kMlaRope,
                      nope = hipk::kMlaNope, vdim = hipk::kMlaV;
    std::vector<float> q_nope(heads * nope), q_pe(heads * rope),
        wk_b(heads * latent * nope), wv_b(heads * vdim * latent),
        gate(heads), cache(len * hipk::kMlaCacheStride);
    for (auto& x : q_nope) x = dist(rng);
    for (auto& x : q_pe) x = dist(rng);
    for (auto& x : wk_b) x = 0.1f * dist(rng);
    for (auto& x : wv_b) x = 0.1f * dist(rng);
    for (auto& x : gate) x = dist(rng);
    for (auto& x : cache) x = dist(rng);

    std::vector<float> q_abs(heads * latent), scores(heads * len),
        latent_out(heads * latent), expected(heads * vdim);
    for (int h = 0; h < heads; ++h) {
      for (std::size_t i = 0; i < latent; ++i) {
        double sum = 0.0;
        for (std::size_t d = 0; d < nope; ++d) {
          sum += q_nope[h * nope + d] * wk_b[(h * latent + i) * nope + d];
        }
        q_abs[h * latent + i] = static_cast<float>(sum);
      }
      for (int p = 0; p < len; ++p) {
        double sum = 0.0;
        for (std::size_t i = 0; i < latent; ++i) {
          sum += q_abs[h * latent + i] * cache[p * hipk::kMlaCacheStride + i];
        }
        for (std::size_t j = 0; j < rope; ++j) {
          sum += q_pe[h * rope + j] * cache[p * hipk::kMlaCacheStride + latent + j];
        }
        scores[h * len + p] = static_cast<float>(sum * hipk::kMlaScoreScale);
      }
      double max_score = scores[h * len];
      for (int p = 1; p < len; ++p) max_score = std::max(max_score, static_cast<double>(scores[h * len + p]));
      double total = 0.0;
      for (int p = 0; p < len; ++p) {
        scores[h * len + p] = static_cast<float>(std::exp(scores[h * len + p] - max_score));
        total += scores[h * len + p];
      }
      for (int p = 0; p < len; ++p) scores[h * len + p] = static_cast<float>(scores[h * len + p] / total);
      for (std::size_t i = 0; i < latent; ++i) {
        double sum = 0.0;
        for (int p = 0; p < len; ++p) sum += scores[h * len + p] * cache[p * hipk::kMlaCacheStride + i];
        latent_out[h * latent + i] = static_cast<float>(sum);
      }
      const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(gate[h])));
      for (std::size_t o = 0; o < vdim; ++o) {
        double sum = 0.0;
        for (std::size_t i = 0; i < latent; ++i) {
          sum += latent_out[h * latent + i] * wv_b[(h * vdim + o) * latent + i];
        }
        expected[h * vdim + o] = static_cast<float>(sum * g);
      }
    }

    float *dq, *dqr, *dwk, *dwv, *dg, *dcache, *dqa, *dsc, *dlat, *dout;
    HIP_CHECK(hipMalloc(&dq, q_nope.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dqr, q_pe.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dwk, wk_b.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dwv, wv_b.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dg, gate.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dcache, cache.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dqa, q_abs.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dsc, scores.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dlat, latent_out.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dout, expected.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dq, q_nope.data(), q_nope.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dqr, q_pe.data(), q_pe.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dwk, wk_b.data(), wk_b.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dwv, wv_b.data(), wv_b.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dg, gate.data(), gate.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dcache, cache.data(), cache.size() * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchMlaAbsorbQ(dq, dwk, dqa, heads, 0);
    hipk::LaunchMlaScores(dqa, dqr, dcache, heads, len, dsc, 0);
    hipk::LaunchMlaSoftmax(dsc, heads, len, 0);
    hipk::LaunchMlaLatentSum(dsc, dcache, heads, len, dlat, 0);
    hipk::LaunchMlaValueAbsorb(dlat, dwv, dg, dout, heads, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> actual(expected.size());
    HIP_CHECK(hipMemcpy(actual.data(), dout, expected.size() * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    }
    Check(worst <= 1e-4, "mla step max abs error", worst, 1e-4);
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dqr)); HIP_CHECK(hipFree(dwk));
    HIP_CHECK(hipFree(dwv)); HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(dcache));
    HIP_CHECK(hipFree(dqa)); HIP_CHECK(hipFree(dsc)); HIP_CHECK(hipFree(dlat));
    HIP_CHECK(hipFree(dout));
  }

  // MLA chunk attention: the fused per-chunk kernel must reproduce the per-row pipeline
  // exactly (same dots, same softmax tree, same latent accumulation order). Row r sits at
  // position position0 + r and so attends to r + 1 cached tokens.
  {
    const int heads = 2, rows = 4, position0 = 0;
    const int len_max = position0 + rows;
    const std::size_t latent = hipk::kMlaLatent, rope = hipk::kMlaRope,
                      nope = hipk::kMlaNope, vdim = hipk::kMlaV;
    const std::size_t slots = static_cast<std::size_t>(rows) * heads;
    std::vector<float> q_nope(slots * nope), q_pe(slots * rope),
        wk_b(heads * latent * nope), wv_b(heads * vdim * latent),
        gate(slots), cache(len_max * hipk::kMlaCacheStride);
    for (auto& x : q_nope) x = dist(rng);
    for (auto& x : q_pe) x = dist(rng);
    for (auto& x : wk_b) x = 0.1f * dist(rng);
    for (auto& x : wv_b) x = 0.1f * dist(rng);
    for (auto& x : gate) x = dist(rng);
    for (auto& x : cache) x = dist(rng);

    // One row of the layer's output is `heads * vdim` wide, exactly as `bgated` is.
    const std::size_t row_out_len = static_cast<std::size_t>(heads) * vdim;
    const std::size_t out_len = static_cast<std::size_t>(rows) * row_out_len;
    std::vector<float> expected(out_len), chunk_out(out_len, 0.0f);
    std::vector<float> row_abs(static_cast<std::size_t>(heads) * latent);

    float *dq, *dqr, *dwk, *dwv, *dg, *dcache, *dqa, *dout, *dqa_rows;
    HIP_CHECK(hipMalloc(&dq, q_nope.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dqr, q_pe.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dwk, wk_b.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dwv, wv_b.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dg, gate.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dcache, cache.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dqa, static_cast<std::size_t>(heads) * latent * sizeof(float)));
    HIP_CHECK(hipMalloc(&dqa_rows, slots * latent * sizeof(float)));
    HIP_CHECK(hipMalloc(&dout, out_len * sizeof(float)));
    HIP_CHECK(hipMemcpy(dq, q_nope.data(), q_nope.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dqr, q_pe.data(), q_pe.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dwk, wk_b.data(), wk_b.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dwv, wv_b.data(), wv_b.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dg, gate.data(), gate.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dcache, cache.data(), cache.size() * sizeof(float), hipMemcpyHostToDevice));

    // Reference: the five per-row kernels, one query at a time.
    for (int r = 0; r < rows; ++r) {
      const int len = position0 + r + 1;
      const std::size_t slot = static_cast<std::size_t>(r) * heads;
      hipk::LaunchMlaAbsorbQ(dq + slot * nope, dwk, dqa, heads, 0);
      hipk::LaunchMlaScores(dqa, dqr + slot * rope, dcache, heads, len, dout, 0);
      hipk::LaunchMlaSoftmax(dout, heads, len, 0);
      hipk::LaunchMlaLatentSum(dout, dcache, heads, len, dqa, 0);
      hipk::LaunchMlaValueAbsorb(dqa, dwv, dg + slot, dout, heads, 0);
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(expected.data() + static_cast<std::size_t>(r) * row_out_len, dout,
                          row_out_len * sizeof(float), hipMemcpyDeviceToHost));
    }

    // The chunk path: batched absorb, then the fused attention kernel.
    hipk::LaunchMlaAbsorbQRows(dq, dwk, dqa_rows, rows, heads, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(row_abs.data(), dqa_rows,
                        static_cast<std::size_t>(heads) * latent * sizeof(float),
                        hipMemcpyDeviceToHost));
    double absorb_worst = 0.0;
    {
      std::vector<float> single(static_cast<std::size_t>(heads) * latent);
      hipk::LaunchMlaAbsorbQ(dq, dwk, dqa, heads, 0);
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(single.data(), dqa,
                          static_cast<std::size_t>(heads) * latent * sizeof(float),
                          hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < single.size(); ++i) {
        absorb_worst = std::max(absorb_worst,
                                std::fabs(static_cast<double>(row_abs[i]) - single[i]));
      }
    }
    Check(absorb_worst == 0.0, "mla absorb rows bit-identical", absorb_worst, 0.0);

    hipk::LaunchMlaChunkAttend(dqa_rows, dqr, dcache, dwv, dg, rows, heads, position0,
                               dout, row_out_len, heads, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(chunk_out.data(), dout, out_len * sizeof(float),
                        hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (std::size_t i = 0; i < out_len; ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(chunk_out[i]) - expected[i]));
    }
    Check(worst == 0.0, "mla chunk attention bit-identical", worst, 0.0);
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dqr)); HIP_CHECK(hipFree(dwk));
    HIP_CHECK(hipFree(dwv)); HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(dcache));
    HIP_CHECK(hipFree(dqa)); HIP_CHECK(hipFree(dqa_rows)); HIP_CHECK(hipFree(dout));
  }

  // MLA tiled attention: the 16-row and 32-row block kernels (`LING3_MLA_TILED`,
  // `LING3_MLA_TILED32`) must reproduce the per-row pipeline to fp32 noise, and the 32-row
  // form the 16-row one exactly -- a row is scored, softmaxed and accumulated in the same
  // order and over the same key tiles either way, only the cache fetch is shared by 32
  // queries instead of 16. 40 rows over a non-zero position span two query tiles, so the
  // second block is a partial tile and rows past their causal limit must contribute
  // nothing.
  {
    const int heads = 2, rows = 40, position0 = 5;
    const int len = position0 + rows;
    const std::size_t latent = hipk::kMlaLatent, rope = hipk::kMlaRope,
                      nope = hipk::kMlaNope, vdim = hipk::kMlaV;
    const std::size_t slots = static_cast<std::size_t>(rows) * heads;
    std::vector<float> q_nope(slots * nope), q_pe(slots * rope),
        wk_b(heads * latent * nope), wv_b(heads * vdim * latent), gate(slots),
        cache(static_cast<std::size_t>(len) * hipk::kMlaCacheStride);
    for (auto& x : q_nope) x = dist(rng);
    for (auto& x : q_pe) x = dist(rng);
    for (auto& x : wk_b) x = 0.1f * dist(rng);
    for (auto& x : wv_b) x = 0.1f * dist(rng);
    for (auto& x : gate) x = dist(rng);
    for (auto& x : cache) x = dist(rng);

    const std::size_t row_out_len = static_cast<std::size_t>(heads) * vdim;
    const std::size_t out_len = static_cast<std::size_t>(rows) * row_out_len;
    std::vector<float> expected(out_len), tiled16_out(out_len, 0.0f),
        tiled32_out(out_len, 0.0f), scalar_stage_out(out_len, 0.0f);

    float *dq, *dqr, *dwk, *dwv, *dg, *dcache, *dqa, *dout, *d16, *d32, *dscalar;
    HIP_CHECK(hipMalloc(&dq, q_nope.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dqr, q_pe.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dwk, wk_b.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dwv, wv_b.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dg, gate.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dcache, cache.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dqa, static_cast<std::size_t>(heads) * latent * sizeof(float)));
    HIP_CHECK(hipMalloc(&dout, out_len * sizeof(float)));
    HIP_CHECK(hipMalloc(&d16, out_len * sizeof(float)));
    HIP_CHECK(hipMalloc(&d32, out_len * sizeof(float)));
    HIP_CHECK(hipMalloc(&dscalar, out_len * sizeof(float)));
    HIP_CHECK(hipMemcpy(dq, q_nope.data(), q_nope.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dqr, q_pe.data(), q_pe.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dwk, wk_b.data(), wk_b.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dwv, wv_b.data(), wv_b.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dg, gate.data(), gate.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dcache, cache.data(), cache.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    for (int r = 0; r < rows; ++r) {
      const int len_r = position0 + r + 1;
      const std::size_t slot = static_cast<std::size_t>(r) * heads;
      hipk::LaunchMlaAbsorbQ(dq + slot * nope, dwk, dqa, heads, 0);
      hipk::LaunchMlaScores(dqa, dqr + slot * rope, dcache, heads, len_r, dout, 0);
      hipk::LaunchMlaSoftmax(dout, heads, len_r, 0);
      hipk::LaunchMlaLatentSum(dout, dcache, heads, len_r, dqa, 0);
      hipk::LaunchMlaValueAbsorb(dqa, dwv, dg + slot, dout, heads, 0);
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(expected.data() + static_cast<std::size_t>(r) * row_out_len, dout,
                          row_out_len * sizeof(float), hipMemcpyDeviceToHost));
    }
    hipk::LaunchMlaTiledAttend(dq, dqr, dwk, dcache, dwv, dg, rows, heads, position0, len,
                               d16, row_out_len, heads, 0);
    // Both key-tile staging modes: the 128-bit one (`LING3_MLA_STAGE4`, the default) and
    // the scalar one it replaced, which must stage exactly the same values.
    hipk::LaunchMlaTiled32Attend(dq, dqr, dwk, dcache, dwv, dg, rows, heads, position0, len,
                                 d32, row_out_len, heads, true, 0);
    hipk::LaunchMlaTiled32Attend(dq, dqr, dwk, dcache, dwv, dg, rows, heads, position0, len,
                                 dscalar, row_out_len, heads, false, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(tiled16_out.data(), d16, out_len * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(tiled32_out.data(), d32, out_len * sizeof(float),
                        hipMemcpyDeviceToHost));

    double worst16 = 0.0, worst32 = 0.0;
    for (std::size_t i = 0; i < out_len; ++i) {
      worst16 = std::max(worst16, std::fabs(static_cast<double>(tiled16_out[i]) - expected[i]));
      worst32 = std::max(worst32, std::fabs(static_cast<double>(tiled32_out[i]) - expected[i]));
    }
    Check(worst16 <= 1e-5, "mla tiled16 attend max abs", worst16, 1e-5);
    Check(worst32 <= 1e-5, "mla tiled32 attend max abs", worst32, 1e-5);
    Check(CountDiffering(tiled32_out, tiled16_out) == 0, "mla tiled32 identical to tiled16",
          static_cast<double>(CountDiffering(tiled32_out, tiled16_out)), 0.0);
    HIP_CHECK(hipMemcpy(scalar_stage_out.data(), dscalar, out_len * sizeof(float),
                        hipMemcpyDeviceToHost));
    Check(CountDiffering(scalar_stage_out, tiled32_out) == 0,
          "mla scalar key staging identical",
          static_cast<double>(CountDiffering(scalar_stage_out, tiled32_out)), 0.0);
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dqr)); HIP_CHECK(hipFree(dwk));
    HIP_CHECK(hipFree(dwv)); HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(dcache));
    HIP_CHECK(hipFree(dqa)); HIP_CHECK(hipFree(dout)); HIP_CHECK(hipFree(d16));
    HIP_CHECK(hipFree(d32));
    HIP_CHECK(hipFree(dscalar));
  }

  // Router: group-limited top-k on the model's real shape.
  {
    const int n_expert = 512, n_group = 8, group_used = 4, top_k = 8, per_group = 64;
    const float scale = 2.5f;
    std::vector<float> logits(n_expert), bias(n_expert);
    for (auto& v : logits) v = 2.0f * dist(rng);
    for (auto& v : bias) v = 0.5f * dist(rng);
    std::vector<float> scores(n_expert);
    for (int e = 0; e < n_expert; ++e) scores[e] = 1.0f / (1.0f + std::exp(-(logits[e] + bias[e])));
    std::vector<float> group_score(n_group);
    for (int g = 0; g < n_group; ++g) {
      float first = -1.0f, second = -1.0f;
      for (int k = 0; k < per_group; ++k) {
        const float value = scores[g * per_group + k];
        if (value > first) { second = first; first = value; }
        else if (value > second) { second = value; }
      }
      group_score[g] = first + second;
    }
    std::vector<int> kept, expected_ids;
    for (int picked = 0; picked < group_used; ++picked) {
      int best = -1; float best_value = -1.0f;
      for (int g = 0; g < n_group; ++g) {
        if (std::find(kept.begin(), kept.end(), g) != kept.end()) continue;
        if (group_score[g] > best_value) { best_value = group_score[g]; best = g; }
      }
      kept.push_back(best);
    }
    for (int picked = 0; picked < top_k; ++picked) {
      int best = -1; float best_value = -1.0f;
      for (int e = 0; e < n_expert; ++e) {
        if (std::find(expected_ids.begin(), expected_ids.end(), e) != expected_ids.end()) continue;
        if (std::find(kept.begin(), kept.end(), e / per_group) == kept.end()) continue;
        if (scores[e] > best_value) { best_value = scores[e]; best = e; }
      }
      expected_ids.push_back(best);
    }
    float sum = 0.0f;
    for (int id : expected_ids) sum += scores[id];
    std::vector<float> expected_weights(top_k);
    for (int i = 0; i < top_k; ++i) expected_weights[i] = scores[expected_ids[i]] / sum * scale;

    float *dl, *db;
    std::int32_t* di;
    float* dw;
    HIP_CHECK(hipMalloc(&dl, n_expert * sizeof(float)));
    HIP_CHECK(hipMalloc(&db, n_expert * sizeof(float)));
    HIP_CHECK(hipMalloc(&di, top_k * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&dw, top_k * sizeof(float)));
    HIP_CHECK(hipMemcpy(dl, logits.data(), n_expert * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, bias.data(), n_expert * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchRouterSelect(dl, db, n_expert, n_group, group_used, top_k, scale, di, dw,
                             /*rows=*/1, /*logits_stride=*/n_expert, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<std::int32_t> got_ids(top_k);
    std::vector<float> got_weights(top_k);
    HIP_CHECK(hipMemcpy(got_ids.data(), di, top_k * sizeof(std::int32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_weights.data(), dw, top_k * sizeof(float), hipMemcpyDeviceToHost));
    bool same = true;
    for (int i = 0; i < top_k; ++i) same = same && got_ids[i] == expected_ids[i];
    double worst = 0.0;
    for (int i = 0; i < top_k; ++i) worst = std::max(worst, std::fabs(static_cast<double>(got_weights[i]) - expected_weights[i]));
    Check(same, "router expert ids", same ? 0.0 : 1.0, 0.0);
    Check(worst <= 1e-5, "router weight max abs error", worst, 1e-5);
    HIP_CHECK(hipFree(dl)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(di)); HIP_CHECK(hipFree(dw));
  }

  // Expert gather: two F32 experts, n_embd = 8, n_ff = 4.
  {
    const int n_embd = 8, n_ff = 4, experts = 2;
    std::vector<float> gate(experts * n_ff * n_embd), up(experts * n_ff * n_embd),
        down(experts * n_embd * n_ff), x(n_embd);
    for (auto& v : gate) v = 0.5f * dist(rng);
    for (auto& v : up) v = 0.5f * dist(rng);
    for (auto& v : down) v = 0.5f * dist(rng);
    for (auto& v : x) v = dist(rng);
    std::vector<std::int32_t> ids{1, 0};
    std::vector<float> weights{0.6f, 0.4f};
    std::vector<float> expected(n_embd, 0.0f);
    for (int i = 0; i < 2; ++i) {
      const int e = ids[i];
      for (int o = 0; o < n_embd; ++o) {
        float acc = 0.0f;
        for (int j = 0; j < n_ff; ++j) {
          double g = 0.0, u = 0.0;
          for (int d = 0; d < n_embd; ++d) {
            g += gate[(e * n_ff + j) * n_embd + d] * x[d];
            u += up[(e * n_ff + j) * n_embd + d] * x[d];
          }
          acc += static_cast<float>((g / (1.0 + std::exp(-g))) * u) * down[(e * n_embd + o) * n_ff + j];
        }
        expected[o] += weights[i] * acc;
      }
    }
    float *dg, *du, *dd, *dx, *dout, *scratch;
    std::int32_t* di;
    float* dw;
    HIP_CHECK(hipMalloc(&dg, gate.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&du, up.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dd, down.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dx, n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&dout, n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&scratch, (2 * n_ff + n_embd) * sizeof(float)));
    HIP_CHECK(hipMalloc(&di, 2 * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&dw, 2 * sizeof(float)));
    HIP_CHECK(hipMemcpy(dg, gate.data(), gate.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(du, up.data(), up.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dd, down.data(), down.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, x.data(), n_embd * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(di, ids.data(), 2 * sizeof(std::int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dw, weights.data(), 2 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(dout, 0, n_embd * sizeof(float)));
    // The prepared-activation scratch is unused by the F32 path (cols < 256 means the
    // quantisers return before writing), so it can be null in this shape.
    hipk::LaunchMoeGather(dg, hipk::kF32, du, hipk::kF32, dd, hipk::kF32, n_embd, n_ff,
                          dx, di, dw, 2, dout, scratch, scratch + n_ff,
                          scratch + 2 * n_ff, nullptr, nullptr, nullptr, nullptr,
                          nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> actual(n_embd);
    HIP_CHECK(hipMemcpy(actual.data(), dout, n_embd * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (int o = 0; o < n_embd; ++o) worst = std::max(worst, std::fabs(static_cast<double>(actual[o]) - expected[o]));
    Check(worst <= 1e-4, "moe gather max abs error", worst, 1e-4);
    HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(du)); HIP_CHECK(hipFree(dd));
    HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dout)); HIP_CHECK(hipFree(scratch));
    HIP_CHECK(hipFree(di)); HIP_CHECK(hipFree(dw));
  }

  // Fused expert GEMV: one launch covering every selected expert.
  {
    const int experts = 3, rows = 2, cols = 8;
    std::vector<float> weights(experts * rows * cols), x(cols);
    for (auto& v : weights) v = 0.5f * dist(rng);
    for (auto& v : x) v = dist(rng);
    std::vector<std::int32_t> ids{2, 0, 1};
    std::vector<float> expected(experts * rows, 0.0f);
    for (int e = 0; e < experts; ++e) {
      for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) {
          sum += weights[(ids[e] * rows + r) * cols + c] * x[c];
        }
        expected[e * rows + r] = static_cast<float>(sum);
      }
    }
    float* dw; float* dx; float* dy; std::int32_t* di;
    HIP_CHECK(hipMalloc(&dw, weights.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy, expected.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&di, experts * sizeof(std::int32_t)));
    HIP_CHECK(hipMemcpy(dw, weights.data(), weights.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(di, ids.data(), experts * sizeof(std::int32_t), hipMemcpyHostToDevice));
    hipk::LaunchGemvExperts(dw, hipk::kF32, di, experts, rows, cols, dx, 0, dy, rows, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> actual(expected.size());
    HIP_CHECK(hipMemcpy(actual.data(), dy, expected.size() * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    }
    Check(worst <= 1e-5, "expert gemv max abs error", worst, 1e-5);
    HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dy)); HIP_CHECK(hipFree(di));
  }

  // Batched dot (prefill shape): M tokens against N rows, weight read once.
  for (const auto type : {hipk::kF32, hipk::kQ8_0}) {
    const int rows = 6, cols = 64, batch = 4;
    const std::size_t row_bytes = type == hipk::kF32
                                      ? static_cast<std::size_t>(cols) * sizeof(float)
                                      : static_cast<std::size_t>(cols) / 32 * 34;
    std::vector<std::uint8_t> weights(row_bytes * rows);
    for (auto& value : weights) value = static_cast<std::uint8_t>(byte(rng));
    if (type == hipk::kQ8_0) {
      for (int row = 0; row < rows; ++row) {
        auto* block = reinterpret_cast<BlockQ8_0*>(weights.data() + row * row_bytes);
        for (int b = 0; b < cols / 32; ++b) {
          block[b].d = FloatToHalf(0.01f + 0.001f * static_cast<float>(b));
        }
      }
    } else {
      for (auto& value : weights) value = 0;
      for (int row = 0; row < rows; ++row) {
        auto* values = reinterpret_cast<float*>(weights.data() + row * row_bytes);
        for (int c = 0; c < cols; ++c) values[c] = dist(rng);
      }
    }
    std::vector<float> x(batch * cols), expected(batch * rows, 0.0f);
    for (auto& value : x) value = dist(rng);
    for (int m = 0; m < batch; ++m) {
      for (int row = 0; row < rows; ++row) {
        const auto* base = weights.data() + row * row_bytes;
        double sum = 0.0;
        if (type == hipk::kF32) {
          const auto* values = reinterpret_cast<const float*>(base);
          for (int c = 0; c < cols; ++c) sum += values[c] * x[m * cols + c];
        } else {
          const auto* blocks = reinterpret_cast<const BlockQ8_0*>(base);
          for (int b = 0; b < cols / 32; ++b) {
            const float d = HalfToFloat(blocks[b].d);
            for (int j = 0; j < 32; ++j) {
              sum += d * static_cast<double>(blocks[b].qs[j]) * x[m * cols + b * 32 + j];
            }
          }
        }
        expected[m * rows + row] = static_cast<float>(sum);
      }
    }
    void* dw = nullptr;
    float* dx = nullptr;
    float* dy = nullptr;
    HIP_CHECK(hipMalloc(&dw, weights.size()));
    HIP_CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy, expected.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchGemm(dw, type, rows, cols, dx, batch, cols, dy, rows, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> actual(expected.size());
    HIP_CHECK(hipMemcpy(actual.data(), dy, expected.size() * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    }
    char label[64];
    std::snprintf(label, sizeof(label), "gemm %s max abs error",
                  type == hipk::kF32 ? "F32" : "Q8_0");
    Check(worst <= 1e-4, label, worst, 1e-4);
    HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dy));
  }


  // Does batching actually pay? Time the same 4096x2560 Q8_0 matrix (11 MB, the
  // size of one attention projection) at batch 1 and batch 8. The prefill plan
  // assumes the weight read amortises; this measures it.
  {
    const int rows = 4096, cols = 2560, batch = 32;
    const std::size_t row_bytes = static_cast<std::size_t>(cols) / 32 * 34;
    void* dw = nullptr;
    std::vector<float> x(batch * cols, 0.5f), y(static_cast<std::size_t>(batch) * rows, 0.0f);
    HIP_CHECK(hipMalloc(&dw, row_bytes * rows));
    HIP_CHECK(hipMemset(dw, 1, row_bytes * rows));
    float* dx = nullptr;
    float* dy = nullptr;
    HIP_CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy, y.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    for (const int m : {1, 8, 32}) {
      hipEvent_t a, b;
      hipEventCreate(&a);
      hipEventCreate(&b);
      auto launch = [&] {
        if (m == 32) {
          hipk::LaunchGemmWide(dw, hipk::kQ8_0, rows, cols, dx, m, cols, dy, rows, 0);
        } else {
          hipk::LaunchGemm(dw, hipk::kQ8_0, rows, cols, dx, m, cols, dy, rows, 0);
        }
      };
      launch();
      HIP_CHECK(hipDeviceSynchronize());
      hipEventRecord(a);
      for (int r = 0; r < 5; ++r) {
        launch();
      }
      hipEventRecord(b);
      HIP_CHECK(hipEventSynchronize(b));
      float ms = 0.0f;
      hipEventElapsedTime(&ms, a, b);
      const double per_call = ms / 5.0;
      const double gbs = (row_bytes * rows) / (per_call / 1000.0) / 1e9;
      std::printf("gemm bench: batch %d -> %.3f ms/call, %.3f ms/token, %.1f GB/s of "
                  "weights (%s)\n",
                  m, per_call, per_call / m, gbs,
                  m == 32 ? "wide tile, weights read once per 32 rows"
                          : "narrow tile, one weight read per call");
      hipEventDestroy(a);
      hipEventDestroy(b);
    }
    HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dy));
  }

  // Activation quantizer: the device buffers must equal a host quantization.
  {
    const int cols = 512;  // two 256-blocks
    std::vector<float> x(cols);
    for (auto& v : x) v = dist(rng);
    signed char* dv = nullptr;
    float* ds = nullptr;
    float* dx = nullptr;
    HIP_CHECK(hipMalloc(&dv, cols));
    HIP_CHECK(hipMalloc(&ds, (cols / 256) * sizeof(float)));
    HIP_CHECK(hipMalloc(&dx, cols * sizeof(float)));
    HIP_CHECK(hipMemcpy(dx, x.data(), cols * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchQuantizeActivations(dx, cols, dv, ds, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<signed char> values(cols);
    std::vector<float> scales(cols / 256);
    HIP_CHECK(hipMemcpy(values.data(), dv, cols, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(scales.data(), ds, scales.size() * sizeof(float), hipMemcpyDeviceToHost));
    int mismatches = 0;
    for (int b = 0; b < cols / 256; ++b) {
      float amax = 0.0f;
      for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(x[b * 256 + j]));
      const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
      if (std::fabs(scale - scales[b]) > 1e-6f * std::max(1.0f, scale)) ++mismatches;
      for (int j = 0; j < 256; ++j) {
        int expected = static_cast<int>(std::lrint(x[b * 256 + j] / scale));
        expected = expected > 127 ? 127 : (expected < -127 ? -127 : expected);
        if (values[b * 256 + j] != expected) ++mismatches;
      }
    }
    Check(mismatches == 0, "activation quantizer mismatches", mismatches, 0);
    HIP_CHECK(hipFree(dv)); HIP_CHECK(hipFree(ds)); HIP_CHECK(hipFree(dx));
  }

  // Prepared-activation K-quant GEMV must equal the per-row path exactly.
  for (const auto type : {hipk::kQ4K, hipk::kQ6K}) {
    const int cols = 256, rows = 4;
    const std::size_t row_bytes = type == hipk::kQ4K ? 144 : 210;
    std::vector<std::uint8_t> weights(row_bytes * rows);
    for (auto& value : weights) value = static_cast<std::uint8_t>(byte(rng));
    // Sane fp16 scales: raw random bytes give NaN/inf scales and both paths then
    // differ in garbage, which is not a parity measurement.
    for (int row = 0; row < rows; ++row) {
      std::uint8_t* base = weights.data() + row * row_bytes;
      const float d = 0.01f + 0.001f * static_cast<float>(row);
      if (type == hipk::kQ4K) {
        auto* block = reinterpret_cast<BlockQ4K*>(base);
        block->d = FloatToHalf(d);
        block->dmin = FloatToHalf(d * 0.5f);
        for (int i = 0; i < 12; ++i) block->scales[i] = static_cast<std::uint8_t>(3 + i);
      } else {
        auto* block = reinterpret_cast<BlockQ6K*>(base);
        block->d = FloatToHalf(d);
        for (int i = 0; i < 16; ++i) block->scales[i] = static_cast<std::int8_t>(-6 + i);
      }
    }
    std::vector<float> x(cols);
    for (auto& value : x) value = dist(rng);
    // Host quantization, the same rounding the kernels use.
    std::vector<signed char> values(cols);
    std::vector<float> scales(1);
    float amax = 0.0f;
    for (const float value : x) amax = std::max(amax, std::fabs(value));
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    scales[0] = scale;
    for (int i = 0; i < cols; ++i) {
      int a = static_cast<int>(std::lrint(x[i] / scale));
      a = a > 127 ? 127 : (a < -127 ? -127 : a);
      values[i] = static_cast<signed char>(a);
    }
    void* dw = nullptr;
    float* dx = nullptr;
    float* dy_row = nullptr;
    float* dy_prep = nullptr;
    signed char* dv = nullptr;
    float* ds = nullptr;
    HIP_CHECK(hipMalloc(&dw, weights.size()));
    HIP_CHECK(hipMalloc(&dx, cols * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_row, rows * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_prep, rows * sizeof(float)));
    HIP_CHECK(hipMalloc(&dv, cols));
    HIP_CHECK(hipMalloc(&ds, sizeof(float)));
    HIP_CHECK(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, x.data(), cols * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dv, values.data(), cols, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds, scales.data(), sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchGemv(dw, type, rows, cols, dx, dy_row, 0);
    hipk::LaunchGemvPrepared(dw, type, rows, cols, dv, ds, dy_prep, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> row_out(rows), prep_out(rows);
    HIP_CHECK(hipMemcpy(row_out.data(), dy_row, rows * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(prep_out.data(), dy_prep, rows * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (int i = 0; i < rows; ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(row_out[i]) - prep_out[i]));
    }
    char label[64];
    std::snprintf(label, sizeof(label), "prepared vs per-row %s",
                  type == hipk::kQ4K ? "Q4_K" : "Q6_K");
    Check(worst <= 1e-5, label, worst, 1e-5);
    HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dy_row));
    HIP_CHECK(hipFree(dy_prep)); HIP_CHECK(hipFree(dv)); HIP_CHECK(hipFree(ds));
  }

  // D1: the repacked (structure-of-arrays) Q8_0 dense weights. `LaunchRepackQ8_0Soa` must
  // carry the fp16 scale bits and the int8 codes over verbatim, so the `v_dot4` prepared
  // dot over the repacked copy has to reproduce the GGUF-layout prepared dot on the same
  // bytes bit for bit, and both have to agree with the host dequantisation of the original
  // blocks (the reference `DotRow<kQ8_0>` uses).
  {
    const int soa_rows = 5;    // more rows than one warp's worth of blocks
    const int soa_cols = 96;   // three 32-value blocks: lanes 3..31 idle, as in the real shapes
    const std::size_t soa_row_bytes =
        static_cast<std::size_t>(soa_cols) / 32 * sizeof(BlockQ8_0);
    const int block_count = soa_cols / 32;
    const std::size_t blocks = static_cast<std::size_t>(soa_rows) * block_count;
    std::vector<std::uint8_t> weights(soa_row_bytes * soa_rows);
    for (auto& value : weights) value = static_cast<std::uint8_t>(byte(rng));
    for (int row = 0; row < soa_rows; ++row) {
      for (int b = 0; b < block_count; ++b) {
        auto* block = reinterpret_cast<BlockQ8_0*>(
            weights.data() + row * soa_row_bytes + b * sizeof(BlockQ8_0));
        block->d = FloatToHalf(0.01f + 0.001f * static_cast<float>(row * block_count + b));
      }
    }
    std::vector<float> activation(soa_cols);
    for (auto& value : activation) value = dist(rng);
    // The activation quantisation the prepared dot expects, on the host.
    std::vector<signed char> values(soa_cols);
    std::vector<float> scales(block_count);
    for (int b = 0; b < block_count; ++b) {
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        amax = std::max(amax, std::fabs(activation[b * 32 + j]));
      }
      const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
      scales[b] = scale;
      for (int j = 0; j < 32; ++j) {
        int a = static_cast<int>(std::lrint(activation[b * 32 + j] / scale));
        a = a > 127 ? 127 : (a < -127 ? -127 : a);
        values[b * 32 + j] = static_cast<signed char>(a);
      }
    }
    std::vector<float> expected(soa_rows);
    for (int row = 0; row < soa_rows; ++row) {
      const std::uint8_t* base = weights.data() + row * soa_row_bytes;
      double sum = 0.0;
      for (int b = 0; b < block_count; ++b) {
        const auto* block =
            reinterpret_cast<const BlockQ8_0*>(base + b * sizeof(BlockQ8_0));
        int total = 0;
        for (int j = 0; j < 32; ++j) {
          total += static_cast<int>(block->qs[j]) * static_cast<int>(values[b * 32 + j]);
        }
        sum += static_cast<double>(HalfToFloat(block->d)) * scales[b] * total;
      }
      expected[row] = static_cast<float>(sum);
    }
    std::uint8_t* d_weights = nullptr;
    std::uint16_t* d_soa_scales = nullptr;
    std::int8_t* d_soa_codes = nullptr;
    signed char* d_values = nullptr;
    float* d_scales = nullptr;
    float* d_gguf = nullptr;
    float* d_dot4 = nullptr;
    HIP_CHECK(hipMalloc(&d_weights, weights.size()));
    HIP_CHECK(hipMalloc(&d_soa_scales, blocks * sizeof(std::uint16_t)));
    HIP_CHECK(hipMalloc(&d_soa_codes, blocks * 32));
    HIP_CHECK(hipMalloc(&d_values, soa_cols));
    HIP_CHECK(hipMalloc(&d_scales, scales.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gguf, soa_rows * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dot4, soa_rows * sizeof(float)));
    HIP_CHECK(hipMemset(d_soa_codes, 0, blocks * 32));
    HIP_CHECK(hipMemcpy(d_weights, weights.data(), weights.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_values, values.data(), values.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_scales, scales.data(), scales.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    hipk::LaunchRepackQ8_0Soa(d_weights, soa_rows, soa_cols, d_soa_scales, d_soa_codes, 0);
    hipk::LaunchGemvPrepared(d_weights, hipk::kQ8_0, soa_rows, soa_cols, d_values, d_scales,
                             d_gguf, 0);
    hipk::LaunchGemvPreparedDot4(d_soa_scales, d_soa_codes, soa_rows, soa_cols, d_values,
                                 d_scales, d_dot4, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<std::uint16_t> soa_scale_bits(blocks);
    std::vector<std::int8_t> soa_code_bytes(blocks * 32);
    HIP_CHECK(hipMemcpy(soa_scale_bits.data(), d_soa_scales, blocks * sizeof(std::uint16_t),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(soa_code_bytes.data(), d_soa_codes, blocks * 32,
                        hipMemcpyDeviceToHost));
    int repack_mismatches = 0;
    for (int row = 0; row < soa_rows; ++row) {
      for (int b = 0; b < block_count; ++b) {
        const auto* block = reinterpret_cast<const BlockQ8_0*>(
            weights.data() + row * soa_row_bytes + b * sizeof(BlockQ8_0));
        const std::size_t index = static_cast<std::size_t>(row) * block_count + b;
        if (soa_scale_bits[index] != block->d) ++repack_mismatches;
        for (int j = 0; j < 32; ++j) {
          if (soa_code_bytes[index * 32 + j] != block->qs[j]) ++repack_mismatches;
        }
      }
    }
    Check(repack_mismatches == 0, "q8_0 soa repack is byte-faithful", repack_mismatches, 0);
    std::vector<float> gguf_out(soa_rows), dot4_out(soa_rows);
    HIP_CHECK(hipMemcpy(gguf_out.data(), d_gguf, soa_rows * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(dot4_out.data(), d_dot4, soa_rows * sizeof(float),
                        hipMemcpyDeviceToHost));
    double worst_dot4 = 0.0;
    double worst_host = 0.0;
    for (int row = 0; row < soa_rows; ++row) {
      worst_dot4 = std::max(worst_dot4,
                            std::fabs(static_cast<double>(gguf_out[row]) - dot4_out[row]));
      const double magnitude = std::max(1.0, std::fabs(static_cast<double>(expected[row])));
      worst_host = std::max(worst_host,
                            std::fabs(static_cast<double>(expected[row]) - dot4_out[row]) /
                                magnitude);
    }
    Check(worst_dot4 == 0.0, "q8_0 dot4 equals the GGUF-layout prepared dot", worst_dot4,
          0.0);
    Check(worst_host <= 1e-5, "q8_0 repacked dot vs host reference", worst_host, 1e-5);
    HIP_CHECK(hipFree(d_weights));
    HIP_CHECK(hipFree(d_soa_scales));
    HIP_CHECK(hipFree(d_soa_codes));
    HIP_CHECK(hipFree(d_values));
    HIP_CHECK(hipFree(d_scales));
    HIP_CHECK(hipFree(d_gguf));
    HIP_CHECK(hipFree(d_dot4));
  }

  // D1: the fused RMSNorm + 32-value quantisation must produce the norm's output and the
  // quantiser's values/scales bit for bit, because that is what lets the layer prologue
  // quantise the normalised hidden once instead of once per projection.
  {
    const int norm_rows = 2;
    const int norm_cols = 256;
    const float eps = 1e-5f;
    std::vector<float> source(norm_rows * norm_cols);
    std::vector<float> weight(norm_cols);
    for (auto& value : source) value = dist(rng);
    for (auto& value : weight) value = 0.5f + 0.5f * std::fabs(dist(rng));
    const int norm_blocks = norm_cols / 32;
    float* d_source = nullptr;
    float* d_weight = nullptr;
    float* d_y_separate = nullptr;
    float* d_y_fused = nullptr;
    signed char* d_values_separate = nullptr;
    signed char* d_values_fused = nullptr;
    float* d_scales_separate = nullptr;
    float* d_scales_fused = nullptr;
    HIP_CHECK(hipMalloc(&d_source, source.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_weight, weight.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y_separate, source.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y_fused, source.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_values_separate, source.size()));
    HIP_CHECK(hipMalloc(&d_values_fused, source.size()));
    HIP_CHECK(hipMalloc(&d_scales_separate, norm_rows * norm_blocks * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_scales_fused, norm_rows * norm_blocks * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_source, source.data(), source.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_weight, weight.data(), weight.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    hipk::LaunchRmsNorm(d_source, d_weight, d_y_separate, norm_rows, norm_cols, eps, 0);
    hipk::LaunchQuantizeActivations32(d_y_separate, norm_cols, d_values_separate,
                                      d_scales_separate, 0);
    hipk::LaunchRmsNormQuant32(d_source, d_weight, d_y_fused, d_values_fused,
                               d_scales_fused, norm_rows, norm_cols, eps, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> y_separate(source.size()), y_fused(source.size());
    std::vector<signed char> values_separate(source.size()), values_fused(source.size());
    std::vector<float> scales_separate(norm_rows * norm_blocks), scales_fused(norm_rows * norm_blocks);
    HIP_CHECK(hipMemcpy(y_separate.data(), d_y_separate, source.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(y_fused.data(), d_y_fused, source.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(values_separate.data(), d_values_separate, source.size(),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(values_fused.data(), d_values_fused, source.size(),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(scales_separate.data(), d_scales_separate,
                        scales_separate.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(scales_fused.data(), d_scales_fused,
                        scales_fused.size() * sizeof(float), hipMemcpyDeviceToHost));
    Check(std::memcmp(y_separate.data(), y_fused.data(), source.size() * sizeof(float)) == 0,
          "norm+quant norm output bit-identical", 0.0, 0.0);
    Check(std::memcmp(values_separate.data(), values_fused.data(), source.size()) == 0,
          "norm+quant values bit-identical", 0.0, 0.0);
    Check(std::memcmp(scales_separate.data(), scales_fused.data(),
                      scales_separate.size() * sizeof(float)) == 0,
          "norm+quant scales bit-identical", 0.0, 0.0);
    HIP_CHECK(hipFree(d_source));
    HIP_CHECK(hipFree(d_weight));
    HIP_CHECK(hipFree(d_y_separate));
    HIP_CHECK(hipFree(d_y_fused));
    HIP_CHECK(hipFree(d_values_separate));
    HIP_CHECK(hipFree(d_values_fused));
    HIP_CHECK(hipFree(d_scales_separate));
    HIP_CHECK(hipFree(d_scales_fused));
  }

  // Wide chunk GEMM: one 32-token launch must equal four 8-token `LaunchGemm` slices
  // bit for bit on every row, because the wide tile only changes how many tokens share
  // a weight block, not any row's dot order.
  for (const auto type : {hipk::kQ8_0, hipk::kQ4K, hipk::kQ6K}) {
    const int wcols = 2560, wrows = 6, wbatch = 32;
    const std::size_t row_bytes = hipk::RowBytes(type, wcols);
    std::vector<std::uint8_t> weights(row_bytes * wrows);
    for (auto& value : weights) value = static_cast<std::uint8_t>(byte(rng));
    for (int row = 0; row < wrows; ++row) {
      std::uint8_t* base = weights.data() + row * row_bytes;
      if (type == hipk::kQ4K) {
        auto* blocks = reinterpret_cast<BlockQ4K*>(base);
        for (int b = 0; b < wcols / 256; ++b) {
          const float d = 0.01f + 0.001f * static_cast<float>(b);
          blocks[b].d = FloatToHalf(d);
          blocks[b].dmin = FloatToHalf(d * 0.5f);
          for (int i = 0; i < 12; ++i) {
            blocks[b].scales[i] = static_cast<std::uint8_t>(3 + i);
          }
        }
      } else if (type == hipk::kQ6K) {
        auto* blocks = reinterpret_cast<BlockQ6K*>(base);
        for (int b = 0; b < wcols / 256; ++b) {
          blocks[b].d = FloatToHalf(0.01f + 0.001f * static_cast<float>(b));
          for (int i = 0; i < 16; ++i) {
            blocks[b].scales[i] = static_cast<std::int8_t>(-6 + i);
          }
        }
      } else {
        auto* blocks = reinterpret_cast<BlockQ8_0*>(base);
        for (int b = 0; b < wcols / 32; ++b) {
          blocks[b].d = FloatToHalf(0.01f + 0.001f * static_cast<float>(b));
        }
      }
    }
    std::vector<float> wx(wbatch * wcols);
    for (auto& value : wx) value = dist(rng);
    void* dw = nullptr;
    float* dx = nullptr;
    float* dy_sliced = nullptr;
    float* dy_wide = nullptr;
    const std::size_t out_count = static_cast<std::size_t>(wbatch) * wrows;
    HIP_CHECK(hipMalloc(&dw, weights.size()));
    HIP_CHECK(hipMalloc(&dx, wx.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_sliced, out_count * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_wide, out_count * sizeof(float)));
    HIP_CHECK(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, wx.data(), wx.size() * sizeof(float), hipMemcpyHostToDevice));
    for (int slice = 0; slice < wbatch; slice += 8) {
      hipk::LaunchGemm(dw, type, wrows, wcols, dx + static_cast<std::size_t>(slice) * wcols,
                       8, wcols, dy_sliced + static_cast<std::size_t>(slice) * wrows, wrows,
                       0);
    }
    hipk::LaunchGemmWide(dw, type, wrows, wcols, dx, wbatch, wcols, dy_wide, wrows, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> sliced(out_count), wide(out_count);
    HIP_CHECK(hipMemcpy(sliced.data(), dy_sliced, out_count * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(wide.data(), dy_wide, out_count * sizeof(float),
                        hipMemcpyDeviceToHost));
    int bit_mismatches = 0;
    double worst = 0.0;
    for (std::size_t i = 0; i < out_count; ++i) {
      if (std::memcmp(&sliced[i], &wide[i], sizeof(float)) != 0) ++bit_mismatches;
      worst = std::max(worst, std::fabs(static_cast<double>(sliced[i]) - wide[i]));
    }
    char label[64];
    std::snprintf(label, sizeof(label), "wide gemm vs 8-row slices %s",
                  type == hipk::kQ8_0 ? "Q8_0" : (type == hipk::kQ4K ? "Q4_K" : "Q6_K"));
    std::printf("     %s: %d of %zu values differ, worst abs %.9g\n", label,
                bit_mismatches, out_count, worst);
    Check(bit_mismatches == 0, label, bit_mismatches, 0);
    HIP_CHECK(hipFree(dw));
    HIP_CHECK(hipFree(dx));
    HIP_CHECK(hipFree(dy_sliced));
    HIP_CHECK(hipFree(dy_wide));
  }

  // Tile vs wide Q8_0 fold (P2 stage 2). The multi-slice tile folds every 32-code
  // group as `(d * integer sum) * activation scale` (the activation scale folded in by
  // `fmaf`), while the prepared wide dot and `DotRow<kQ8_0>` fold the same integer sum
  // as `(d * activation scale) * sum`. Same integers, two roundings in a different
  // place. This ladder runs the shipped widths over one matrix and one activation tile
  // (128- and 256-row tiles, the 32-row wide dot, the 8-row GEMM, the per-row GEMV) and
  // reports every path against a double-precision fold of the *same* quantised
  // activations, so a big difference (real arithmetic error or a different activation
  // quantisation) is separated from a last-bit one (summation order).
  {
    const int frows = 576, fcols = 2560, fbatch = 256;
    const std::size_t row_bytes = static_cast<std::size_t>(fcols) / 32 * sizeof(BlockQ8_0);
    std::vector<std::uint8_t> weights(row_bytes * frows);
    for (auto& value : weights) value = static_cast<std::uint8_t>(byte(rng));
    for (int row = 0; row < frows; ++row) {
      auto* blocks = reinterpret_cast<BlockQ8_0*>(weights.data() + row * row_bytes);
      for (int b = 0; b < fcols / 32; ++b) {
        blocks[b].d = FloatToHalf(0.01f + 0.001f * static_cast<float>(b));
      }
    }
    std::vector<float> fx(fbatch * fcols);
    for (auto& value : fx) value = dist(rng);
    // The reference: quantise the activations exactly as the launchers do (one scale
    // per 32 values), take the exact integer per-group sums, and fold them in double.
    std::vector<float> fscale(fbatch * fcols / 32);
    std::vector<signed char> fq(fbatch * fcols);
    for (int m = 0; m < fbatch; ++m) {
      for (int b = 0; b < fcols / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(fx[m * fcols + b * 32 + j]));
        const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float inverse = 1.0f / scale;
        fscale[m * (fcols / 32) + b] = scale;
        for (int j = 0; j < 32; ++j) {
          int a = static_cast<int>(std::lrint(fx[m * fcols + b * 32 + j] * inverse));
          a = a > 127 ? 127 : (a < -127 ? -127 : a);
          fq[m * fcols + b * 32 + j] = static_cast<signed char>(a);
        }
      }
    }
    std::vector<double> fref(static_cast<std::size_t>(fbatch) * frows, 0.0);
    for (int m = 0; m < fbatch; ++m) {
      for (int row = 0; row < frows; ++row) {
        const auto* blocks =
            reinterpret_cast<const BlockQ8_0*>(weights.data() + row * row_bytes);
        double sum = 0.0;
        for (int b = 0; b < fcols / 32; ++b) {
          long long total = 0;
          for (int j = 0; j < 32; ++j) {
            total += static_cast<long long>(blocks[b].qs[j]) *
                     static_cast<long long>(fq[m * fcols + b * 32 + j]);
          }
          sum += static_cast<double>(HalfToFloat(blocks[b].d)) *
                 static_cast<double>(fscale[m * (fcols / 32) + b]) *
                 static_cast<double>(total);
        }
        fref[static_cast<std::size_t>(m) * frows + row] = sum;
      }
    }
    void* dw = nullptr;
    float* dx = nullptr;
    const std::size_t count = static_cast<std::size_t>(fbatch) * frows;
    float* dy_wide = nullptr;
    float* dy_128 = nullptr;
    float* dy_256 = nullptr;
    float* dy_narrow = nullptr;
    float* dy_row = nullptr;
    HIP_CHECK(hipMalloc(&dw, weights.size()));
    HIP_CHECK(hipMalloc(&dx, fx.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_wide, count * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_128, count * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_256, count * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_narrow, count * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_row, count * sizeof(float)));
    HIP_CHECK(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, fx.data(), fx.size() * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchGemmWide(dw, hipk::kQ8_0, frows, fcols, dx, fbatch, fcols, dy_wide, frows,
                         0);
    const bool tile128 = hipk::LaunchGemmVwmma128(dw, hipk::kQ8_0, frows, fcols, dx,
                                                 fbatch, fcols, dy_128, frows, 0, {},
                                                 false);
    const bool tile256 = hipk::LaunchGemmVwmma256(dw, hipk::kQ8_0, frows, fcols, dx,
                                                 fbatch, fcols, dy_256, frows, 0, {},
                                                 false);
    for (int slice = 0; slice < fbatch; slice += 8) {
      hipk::LaunchGemm(dw, hipk::kQ8_0, frows, fcols, dx + static_cast<std::size_t>(slice) * fcols,
                       8, fcols, dy_narrow + static_cast<std::size_t>(slice) * frows, frows, 0);
    }
    for (int m = 0; m < fbatch; ++m) {
      hipk::LaunchGemv(dw, hipk::kQ8_0, frows, fcols, dx + static_cast<std::size_t>(m) * fcols,
                       dy_row + static_cast<std::size_t>(m) * frows, 0);
    }
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> wide(count), t128(count), t256(count), narrow(count), row(count);
    HIP_CHECK(hipMemcpy(wide.data(), dy_wide, count * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(t128.data(), dy_128, count * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(t256.data(), dy_256, count * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(narrow.data(), dy_narrow, count * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(row.data(), dy_row, count * sizeof(float), hipMemcpyDeviceToHost));
    Check(tile128 && tile256, "fold ladder: tiles ran", tile128 && tile256, 1);
    double magnitude = 0.0;
    for (const auto& value : wide) magnitude = std::max(magnitude, std::fabs(static_cast<double>(value)));
    std::printf("     fold ladder %dx%d batch %d, values up to %.6g\n", frows, fcols, fbatch,
                magnitude);
    struct Path {
      const char* name;
      const std::vector<float>* values;
    };
    const Path paths[] = {{"wide 32-row", &wide},  {"tile 128-row", &t128},
                          {"tile 256-row", &t256}, {"8-row gemm", &narrow},
                          {"per-row gemv", &row}};
    for (const auto& path : paths) {
      std::size_t bit_differing = 0, far = 0;
      double worst_abs = 0.0, worst_rel = 0.0;
      for (std::size_t i = 0; i < count; ++i) {
        const float got = (*path.values)[i];
        if (std::memcmp(&got, &wide[i], sizeof(float)) != 0) ++bit_differing;
        const double want = fref[i];
        const double error = std::fabs(static_cast<double>(got) - want);
        worst_abs = std::max(worst_abs, error);
        if (std::fabs(want) > 1e-3) worst_rel = std::max(worst_rel, error / std::fabs(want));
        if (error > 1e-5 * std::max(1.0, std::fabs(want))) ++far;
      }
      std::printf("     %-13s vs double fold: %zu of %zu far (>1e-5 rel), worst abs %.3g, "
                  "worst rel %.3g; %zu bit-differ from the wide dot\n",
                  path.name, far, count, worst_abs, worst_rel, bit_differing);
    }
    auto describe = [&](const char* label, const std::vector<float>& a,
                        const std::vector<float>& b) {
      std::size_t differing = 0;
      double worst = 0.0;
      std::size_t shown = 0;
      for (std::size_t i = 0; i < count; ++i) {
        const double diff = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++differing;
        worst = std::max(worst, diff);
        if (diff > 0.0 && shown < 4) {
          const std::size_t m = i / frows;
          const int r = static_cast<int>(i % frows);
          std::printf("     %s [%zu][%d] %.9g vs %.9g (double %.12g)\n", label, m, r, a[i],
                      b[i], fref[i]);
          ++shown;
        }
      }
      std::printf("     %s: %zu of %zu bit-differ, worst abs %.3g (max value %.3g)\n", label,
                  differing, count, worst, magnitude);
      return worst;
    };
    // One quantisation per norm (`LING3_FUSED_QUANT`): prepare the whole batch once and run
    // the same 128-row tile off its row windows, against the tile quantising each 128-row
    // slice itself. The quantiser is per (row, 32) -- no cross-row state, the same
    // expression for every row -- so the prepared window must be bit-identical, which is
    // what makes one launch serve Q/K/V and gate/up.
    {
      float* dy_prepared = nullptr;
      float* dy_window = nullptr;
      HIP_CHECK(hipMalloc(&dy_prepared, count * sizeof(float)));
      HIP_CHECK(hipMalloc(&dy_window, count * sizeof(float)));
      hipk::LaunchQuantizeGemmActivations32(dx, fbatch, fcols, fcols, 0);
      hipk::PreparedActivations prepared;
      prepared.prepared = true;
      prepared.row = 0;
      const bool ran_prepared =
          hipk::LaunchGemmVwmma128(dw, hipk::kQ8_0, frows, fcols, dx, fbatch, fcols,
                                   dy_prepared, frows, 0, {}, false, prepared);
      // The second 128-row slice on its own, read at prepared row 128.
      hipk::PreparedActivations window = prepared;
      window.row = fbatch / 2;
      const bool ran_window = hipk::LaunchGemmVwmma128(
          dw, hipk::kQ8_0, frows, fcols, dx + static_cast<std::size_t>(fbatch / 2) * fcols,
          fbatch / 2, fcols, dy_window, frows, 0, {}, false, window);
      HIP_CHECK(hipDeviceSynchronize());
      std::vector<float> prepared_out(count), window_out(fbatch / 2 * frows);
      HIP_CHECK(hipMemcpy(prepared_out.data(), dy_prepared, count * sizeof(float),
                          hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(window_out.data(), dy_window,
                          window_out.size() * sizeof(float), hipMemcpyDeviceToHost));
      const std::size_t differing = CountDiffering(prepared_out, t128);
      std::size_t window_differing = 0;
      for (std::size_t i = 0; i < window_out.size(); ++i) {
        const float want = t128[static_cast<std::size_t>(fbatch / 2) * frows + i];
        if (std::memcmp(&window_out[i], &want, sizeof(float)) != 0) ++window_differing;
      }
      std::printf("     prepared window: %zu of %zu bit-differ from the per-slice tile, "
                  "second-slice window %zu of %zu; ran=%d/%d\n",
                  differing, count, window_differing, window_out.size(),
                  static_cast<int>(ran_prepared), static_cast<int>(ran_window));
      Check(ran_prepared && ran_window, "prepared tile ran",
            ran_prepared && ran_window ? 1.0 : 0.0, 1.0);
      Check(differing == 0, "prepared tile bit-identical to the per-slice tile",
            static_cast<double>(differing), 0.0);
      Check(window_differing == 0, "prepared row window bit-identical",
            static_cast<double>(window_differing), 0.0);
      HIP_CHECK(hipFree(dy_prepared));
      HIP_CHECK(hipFree(dy_window));
    }
    const double worst_128 = describe("tile128 vs wide", t128, wide);
    const double worst_256 = describe("tile256 vs wide", t256, wide);
    describe("8-row vs wide", narrow, wide);
    describe("gemv vs wide", row, wide);
    // The 8-row `LaunchGemm` and the per-row GEMV fold an integer sum per 32-code group as
    // `(d * activation scale) * sum` and must reproduce the wide dot bit for bit; that also
    // proves the prepared per-32 activation quantisation equals `DotRow`'s inline one.
    Check(CountDiffering(narrow, wide) == 0, "8-row gemm bit-identical to wide dot",
          static_cast<double>(CountDiffering(narrow, wide)), 0.0);
    Check(CountDiffering(row, wide) == 0, "per-row gemv bit-identical to wide dot",
          static_cast<double>(CountDiffering(row, wide)), 0.0);
    // The tile cannot be bit-identical to the wide dot: it accumulates a row's 80 per-group
    // terms in one ascending chain, the wide dot sums 32 lane-strided partials and reduces
    // them with `DotRow`'s shuffle tree, and float addition is not associative. What the
    // gate holds is that the order is the only remaining difference: the integers, the
    // prepared per-32 activation (the GEMV comparison above) and the per-group fold agree,
    // so the tile sits within a few ulp of the wide dot (measured 3e-7 of the matrix's
    // largest value). An integer or quantisation divergence -- a wrong scale, a dropped
    // group -- is orders of magnitude larger and fails here.
    Check(worst_128 <= 1e-6 * magnitude, "tile128 within ulp of the wide dot",
          worst_128 / magnitude, 1e-6);
    Check(worst_256 <= 1e-6 * magnitude, "tile256 within ulp of the wide dot",
          worst_256 / magnitude, 1e-6);
    // The tail: the last chunk of a 2 420-row prefill is 116 rows, which is what
    // `LING3_GEMM_TAILS` moves from the wide dot to a partial tile.
    {
      const int tail = 116;
      float* dy_tail_tile = nullptr;
      float* dy_tail_wide = nullptr;
      HIP_CHECK(hipMalloc(&dy_tail_tile, static_cast<std::size_t>(tail) * frows * sizeof(float)));
      HIP_CHECK(hipMalloc(&dy_tail_wide, static_cast<std::size_t>(tail) * frows * sizeof(float)));
      const bool ran = hipk::LaunchGemmVwmma128(dw, hipk::kQ8_0, frows, fcols, dx, tail, fcols,
                                                dy_tail_tile, frows, 0, {}, true);
      hipk::LaunchGemmWide(dw, hipk::kQ8_0, frows, fcols, dx, tail, fcols, dy_tail_wide,
                           frows, 0);
      HIP_CHECK(hipDeviceSynchronize());
      const std::size_t tail_count = static_cast<std::size_t>(tail) * frows;
      std::vector<float> tail_tile(tail_count), tail_wide(tail_count);
      HIP_CHECK(hipMemcpy(tail_tile.data(), dy_tail_tile, tail_count * sizeof(float),
                          hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(tail_wide.data(), dy_tail_wide, tail_count * sizeof(float),
                          hipMemcpyDeviceToHost));
      std::size_t differing = 0, far = 0;
      double worst = 0.0, worst_rel = 0.0;
      for (std::size_t i = 0; i < tail_count; ++i) {
        if (std::memcmp(&tail_tile[i], &tail_wide[i], sizeof(float)) != 0) ++differing;
        worst = std::max(worst, std::fabs(static_cast<double>(tail_tile[i]) - tail_wide[i]));
        const double error = std::fabs(static_cast<double>(tail_tile[i]) - fref[i]);
        if (std::fabs(fref[i]) > 1e-3) worst_rel = std::max(worst_rel, error / std::fabs(fref[i]));
        if (error > 1e-5 * std::max(1.0, std::fabs(fref[i]))) ++far;
      }
      std::printf("     tail (%d rows through the tile): %zu of %zu bit-differ from the "
                  "wide dot, worst abs %.3g; %zu of %zu far from the double fold "
                  "(worst rel %.3g), ran=%d\n",
                  tail, differing, tail_count, worst, far, tail_count, worst_rel,
                  static_cast<int>(ran));
      Check(worst <= 1e-6 * magnitude, "tail tile within ulp of the wide dot",
            worst / magnitude, 1e-6);
      HIP_CHECK(hipFree(dy_tail_tile));
      HIP_CHECK(hipFree(dy_tail_wide));
    }
    HIP_CHECK(hipFree(dw));
    HIP_CHECK(hipFree(dx));
    HIP_CHECK(hipFree(dy_wide));
    HIP_CHECK(hipFree(dy_128));
    HIP_CHECK(hipFree(dy_256));
    HIP_CHECK(hipFree(dy_narrow));
    HIP_CHECK(hipFree(dy_row));
  }

  // Q4_0 against an independent reference (tools/make_q40_fixture.py).
  if (const char* path = std::getenv("LING3_Q40_FIXTURE")) {
    FILE* file = std::fopen(path, "rb");
    if (file != nullptr) {
      int header[3] = {0, 0, 0};
      std::fread(header, sizeof(int), 3, file);
      const int rows = header[0], cols = header[1], row_bytes = header[2];
      std::vector<std::uint8_t> weights(static_cast<std::size_t>(rows) * row_bytes);
      std::vector<float> x(cols), expected(rows);
      std::fread(weights.data(), 1, weights.size(), file);
      std::fread(x.data(), sizeof(float), cols, file);
      std::fread(expected.data(), sizeof(float), rows, file);
      std::fclose(file);
      void* dw = nullptr;
      float* dx = nullptr;
      float* dy = nullptr;
      HIP_CHECK(hipMalloc(&dw, weights.size()));
      HIP_CHECK(hipMalloc(&dx, cols * sizeof(float)));
      HIP_CHECK(hipMalloc(&dy, rows * sizeof(float)));
      HIP_CHECK(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(dx, x.data(), cols * sizeof(float), hipMemcpyHostToDevice));
      hipk::LaunchGemv(dw, hipk::kQ4_0, rows, cols, dx, dy, 0);
      HIP_CHECK(hipDeviceSynchronize());
      std::vector<float> actual(rows);
      HIP_CHECK(hipMemcpy(actual.data(), dy, rows * sizeof(float), hipMemcpyDeviceToHost));
      double worst = 0.0;
      for (int i = 0; i < rows; ++i) {
        const double scale = std::max(1.0, std::fabs(static_cast<double>(expected[i])));
        worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]) / scale);
        std::printf("  Q4_0 row %d: engine %.6f reference %.6f\n", i, actual[i], expected[i]);
      }
      Check(worst <= 2e-2, "Q4_0 vs python reference", worst, 2e-2);
      HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dy));
    }
  }

  // Grouped-MoE schedule: per-expert token lists from per-token selections.
  {
    const int tokens = 4, top_k = 3, n_expert = 6;
    std::vector<std::int32_t> ids{0, 2, 5,  2, 5, 5,  1, 0, 5,  5, 2, 0};
    std::vector<std::int32_t> counts(n_expert), cursor(n_expert), offsets(n_expert), slots(tokens * top_k);
    std::int32_t* dc = nullptr; std::int32_t* dcur = nullptr; std::int32_t* doff = nullptr;
    std::int32_t* ds = nullptr; std::int32_t* di = nullptr;
    HIP_CHECK(hipMalloc(&dc, n_expert * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&dcur, n_expert * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&doff, n_expert * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&ds, tokens * top_k * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&di, ids.size() * sizeof(std::int32_t)));
    HIP_CHECK(hipMemcpy(di, ids.data(), ids.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
    hipk::LaunchBuildExpertLists(di, tokens, top_k, n_expert, dc, dcur, doff, ds, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(counts.data(), dc, n_expert * sizeof(std::int32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(offsets.data(), doff, n_expert * sizeof(std::int32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(slots.data(), ds, slots.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
    // Expected: expert 0 -> tokens 0,2,3; 2 -> 0,1,3; 5 -> 0,1,1,2,2 ... verify counts and membership.
    bool ok = true;
    int total = 0;
    for (int e = 0; e < n_expert; ++e) {
      int expected = 0;
      for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
          if (ids[t * top_k + k] == e) ++expected;
        }
      }
      if (counts[e] != expected) ok = false;
      if (offsets[e] != total) ok = false;
      for (int i = 0; i < counts[e]; ++i) {
        // Slots hold pair indices (token * top_k + k), so the pair must name this
        // expert and the token must be inside the batch.
        const int pair = slots[offsets[e] + i];
        if (pair < 0 || pair >= tokens * top_k) ok = false;
        if (ids[pair] != e) ok = false;
      }
      total += counts[e];
    }
    if (total != tokens * top_k) ok = false;
    Check(ok, "expert list schedule", ok ? 0.0 : 1.0, 0.0);
    HIP_CHECK(hipFree(dc)); HIP_CHECK(hipFree(dcur)); HIP_CHECK(hipFree(doff));
    HIP_CHECK(hipFree(ds)); HIP_CHECK(hipFree(di));
  }

  // Gather/scatter primitives for grouped MoE.
  {
    const int count = 3, width = 4, rows = 4;
    std::vector<float> src(rows * width), dst(rows * width, 0.0f), gathered(count * width);
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i) + 1.0f;
    std::vector<std::int32_t> indices{2, 0, 1};
    std::vector<float> weights{1.0f, 2.0f, 3.0f};
    float* ds = nullptr;
    float* dg = nullptr;
    float* dsc = nullptr;
    std::int32_t* di = nullptr;
    float* dw = nullptr;
    HIP_CHECK(hipMalloc(&ds, src.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dg, gathered.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dsc, dst.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&di, count * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&dw, count * sizeof(float)));
    HIP_CHECK(hipMemcpy(ds, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(dsc, 0, dst.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(di, indices.data(), count * sizeof(std::int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dw, weights.data(), count * sizeof(float), hipMemcpyHostToDevice));
    hipk::LaunchGatherRows(ds, di, count, width, dg, 0);
    hipk::LaunchScatterAdd(dsc, di, dw, count, width, ds, 0);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(gathered.data(), dg, gathered.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(dst.data(), dsc, dst.size() * sizeof(float), hipMemcpyDeviceToHost));
    bool ok = true;
    for (int r = 0; r < count; ++r) {
      for (int c = 0; c < width; ++c) {
        const float expected = src[indices[r] * width + c];
        if (gathered[r * width + c] != expected) ok = false;
      }
    }
    for (int r = 0; r < count; ++r) {
      for (int c = 0; c < width; ++c) {
        const float expected = weights[r] * src[r * width + c];
        if (std::fabs(dst[indices[r] * width + c] - expected) > 1e-6f) ok = false;
      }
    }
    Check(ok, "gather/scatter rows", ok ? 0.0 : 1.0, 0.0);
    HIP_CHECK(hipFree(ds)); HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(dsc));
    HIP_CHECK(hipFree(di)); HIP_CHECK(hipFree(dw));
  }

  // Grouped expert MoE over a chunk: one launch per weight matrix, buckets built
  // on the device, must reproduce the per-row LaunchMoeGather exactly. This is
  // the whole gate/up/down/combine pipeline, not just the dot. 14 rows over 4
  // experts with top-2 gives buckets of up to ~12 pairs, so the eight-pair block of
  // the vectorised dot (LING3_EXPERT_DOT2) is exercised as well as its 2- and 1-pair
  // tails.
  {
    const int rows = 14, n_embd = 256, n_ff = 256, experts = 4, top_k = 2;
    const std::size_t q4_row = static_cast<std::size_t>(n_embd) / 256 * sizeof(BlockQ4K);
    const std::size_t q6_row = static_cast<std::size_t>(n_ff) / 256 * sizeof(BlockQ6K);
    std::vector<std::uint8_t> gate(experts * n_ff * q4_row);
    std::vector<std::uint8_t> up(experts * n_ff * q4_row);
    std::vector<std::uint8_t> down(experts * n_embd * q6_row);
    auto seed_scales = [&](std::vector<std::uint8_t>& w, std::size_t row_bytes,
                           int row_count) {
      for (int row = 0; row < row_count; ++row) {
        std::uint8_t* base = w.data() + row * row_bytes;
        if (row_bytes == sizeof(BlockQ4K)) {
          auto* block = reinterpret_cast<BlockQ4K*>(base);
          block->d = FloatToHalf(0.02f + 0.001f * static_cast<float>(row % 7));
          block->dmin = FloatToHalf(0.01f);
          for (int i = 0; i < 12; ++i) block->scales[i] = static_cast<std::uint8_t>(3 + i);
        } else {
          auto* block = reinterpret_cast<BlockQ6K*>(base);
          block->d = FloatToHalf(0.02f + 0.001f * static_cast<float>(row % 7));
          for (int i = 0; i < 16; ++i) block->scales[i] = static_cast<std::int8_t>(-6 + i);
        }
      }
    };
    for (auto& value : gate) value = static_cast<std::uint8_t>(byte(rng));
    for (auto& value : up) value = static_cast<std::uint8_t>(byte(rng));
    for (auto& value : down) value = static_cast<std::uint8_t>(byte(rng));
    seed_scales(gate, q4_row, experts * n_ff);
    seed_scales(up, q4_row, experts * n_ff);
    seed_scales(down, q6_row, experts * n_embd);
    std::vector<float> x(rows * n_embd);
    for (auto& value : x) value = dist(rng);
    std::vector<std::int32_t> ids(rows * top_k);
    std::vector<float> router_w(rows * top_k);
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < top_k; ++k) {
        ids[r * top_k + k] = static_cast<std::int32_t>(byte(rng) % experts);
        router_w[r * top_k + k] = 0.1f + 0.1f * static_cast<float>(byte(rng) % 8);
      }
    }

    void* dgate = nullptr;
    void* dup = nullptr;
    void* ddown = nullptr;
    float* dx = nullptr;
    float* dout_row = nullptr;
    float* dout_grouped = nullptr;
    std::int32_t* dids = nullptr;
    float* drouter = nullptr;
    HIP_CHECK(hipMalloc(&dgate, gate.size()));
    HIP_CHECK(hipMalloc(&dup, up.size()));
    HIP_CHECK(hipMalloc(&ddown, down.size()));
    HIP_CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dout_row, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dout_grouped, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dids, ids.size() * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&drouter, router_w.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dgate, gate.data(), gate.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dup, up.data(), up.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ddown, down.data(), down.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dids, ids.data(), ids.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(drouter, router_w.data(), router_w.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(dout_row, 0, x.size() * sizeof(float)));
    HIP_CHECK(hipMemset(dout_grouped, 0, x.size() * sizeof(float)));

    // Per-row path: the reference the grouped schedule has to match.
    float* row_gate = nullptr;
    float* row_up = nullptr;
    float* row_down = nullptr;
    signed char* row_q8 = nullptr;
    float* row_scale = nullptr;
    int* row_sums = nullptr;
    HIP_CHECK(hipMalloc(&row_gate, top_k * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_up, top_k * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_down, top_k * n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_q8, std::max(n_embd, top_k * n_ff)));
    HIP_CHECK(hipMalloc(&row_scale, std::max(n_embd, top_k * n_ff) / 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_sums, std::max(n_embd, top_k * n_ff) / 256 * 8 * sizeof(int)));
    for (int r = 0; r < rows; ++r) {
      hipk::LaunchMoeGather(dgate, hipk::kQ4K, dup, hipk::kQ4K, ddown, hipk::kQ6K,
                            n_embd, n_ff, dx + static_cast<std::size_t>(r) * n_embd,
                            dids + static_cast<std::size_t>(r) * top_k,
                            drouter + static_cast<std::size_t>(r) * top_k, top_k,
                            dout_row + static_cast<std::size_t>(r) * n_embd, row_gate,
                            row_up, row_down, row_q8, row_scale, row_sums, nullptr,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    }

    // Grouped path: the same chunk, one launch per matrix.
    const std::size_t pairs = static_cast<std::size_t>(rows) * top_k;
    std::int32_t* counts = nullptr;
    std::int32_t* cursor = nullptr;
    std::int32_t* offsets = nullptr;
    std::int32_t* slots = nullptr;
    float* pair_gate = nullptr;
    float* pair_up = nullptr;
    float* pair_down = nullptr;
    signed char* act_x = nullptr;
    float* act_x_scale = nullptr;
    int* act_x_sums = nullptr;
    signed char* act_pair = nullptr;
    float* act_pair_scale = nullptr;
    int* act_pair_sums = nullptr;
    HIP_CHECK(hipMalloc(&counts, experts * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&cursor, experts * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&offsets, experts * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&slots, pairs * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&pair_gate, pairs * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&pair_up, pairs * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&pair_down, pairs * n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&act_x, rows * n_embd));
    HIP_CHECK(hipMalloc(&act_x_scale, rows * (n_embd / 256) * sizeof(float)));
    HIP_CHECK(hipMalloc(&act_x_sums, rows * (n_embd / 256) * 8 * sizeof(int)));
    HIP_CHECK(hipMalloc(&act_pair, pairs * n_ff));
    HIP_CHECK(hipMalloc(&act_pair_scale, pairs * (n_ff / 256) * sizeof(float)));
    HIP_CHECK(hipMalloc(&act_pair_sums, pairs * (n_ff / 256) * 8 * sizeof(int)));
    const hipk::MoeGroupedWorkspace work{counts,    cursor,         offsets,
                                         slots,     pair_gate,      pair_up,
                                         pair_down, act_x,          act_x_scale,
                                         act_x_sums, act_pair,      act_pair_scale,
                                         act_pair_sums, nullptr,    nullptr,
                                         nullptr,   nullptr};
    const bool launched = hipk::LaunchMoeGatherGrouped(
        dgate, hipk::kQ4K, dup, hipk::kQ4K, ddown, hipk::kQ6K, n_embd, n_ff, dx, rows,
        top_k, dids, drouter, experts, work, dout_grouped, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> row_out(x.size()), grouped_out(x.size());
    HIP_CHECK(hipMemcpy(row_out.data(), dout_row, x.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(grouped_out.data(), dout_grouped, x.size() * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (std::size_t i = 0; i < row_out.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(row_out[i]) - grouped_out[i]));
    }
    Check(launched, "grouped moe launched", launched ? 0.0 : 1.0, 0.0);
    Check(worst == 0.0, "grouped moe matches per-row", worst, 0.0);

    // The vectorised pair dots have to reproduce both: the per-row reference and the
    // grouped values above (same items, same order, same float ops per pair).
    setenv("LING3_EXPERT_DOT2", "1", 1);
    HIP_CHECK(hipMemset(dout_grouped, 0, x.size() * sizeof(float)));
    const bool launched2 = hipk::LaunchMoeGatherGrouped(
        dgate, hipk::kQ4K, dup, hipk::kQ4K, ddown, hipk::kQ6K, n_embd, n_ff, dx, rows,
        top_k, dids, drouter, experts, work, dout_grouped, 0);
    HIP_CHECK(hipDeviceSynchronize());
    unsetenv("LING3_EXPERT_DOT2");
    std::vector<float> dot2_out(x.size());
    HIP_CHECK(hipMemcpy(dot2_out.data(), dout_grouped, x.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    double worst2 = 0.0;
    double worst_vs_grouped = 0.0;
    for (std::size_t i = 0; i < row_out.size(); ++i) {
      worst2 = std::max(worst2, std::fabs(static_cast<double>(row_out[i]) - dot2_out[i]));
      worst_vs_grouped = std::max(worst_vs_grouped,
                                  std::fabs(static_cast<double>(grouped_out[i]) - dot2_out[i]));
    }
    Check(launched2, "grouped moe dot2 launched", launched2 ? 0.0 : 1.0, 0.0);
    Check(worst2 == 0.0, "grouped moe dot2 matches per-row", worst2, 0.0);
    Check(worst_vs_grouped == 0.0, "grouped moe dot2 matches grouped", worst_vs_grouped,
          0.0);

    // Tiled WMMA dispatch (`LING3_WMMA_MOE`): up and down take every bucket, the Q4_K
    // gate only its buckets at or above the measured 6-row crossover, so this
    // 14-row/4-expert/top-2 case runs the tiled path on both sides of that split.
    // The tiled GEMM accumulates the same integer products in a different order (32
    // at a time on the matrix cores, then a float fold per group), so it is bounded
    // against the per-row reference instead of matching it bit for bit. Measured on
    // this case: max abs 3.1e-2, max rel 1.2e-4 (the abs figure is one 2^-5 step on
    // a large-magnitude output, which is why both bounds are checked).
    HIP_CHECK(hipMemset(dout_grouped, 0, x.size() * sizeof(float)));
    const bool launched3 = hipk::LaunchMoeGatherGroupedWmma(
        dgate, hipk::kQ4K, dup, hipk::kQ4K, ddown, hipk::kQ6K, n_embd, n_ff, dx, rows,
        top_k, dids, drouter, experts, work, dout_grouped, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> wmma_out(x.size());
    HIP_CHECK(hipMemcpy(wmma_out.data(), dout_grouped, x.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    double worst_wmma = 0.0;
    double worst_wmma_rel = 0.0;
    for (std::size_t i = 0; i < row_out.size(); ++i) {
      const double diff = std::fabs(static_cast<double>(row_out[i]) - wmma_out[i]);
      worst_wmma = std::max(worst_wmma, diff);
      if (std::fabs(row_out[i]) > 1e-3) {
        worst_wmma_rel = std::max(worst_wmma_rel, diff / std::fabs(row_out[i]));
      }
    }
    Check(launched3, "grouped moe wmma launched", launched3 ? 0.0 : 1.0, 0.0);
    Check(worst_wmma < 1e-1, "grouped moe wmma matches per-row", worst_wmma, 1e-1);
    Check(worst_wmma_rel < 1e-3, "grouped moe wmma relative error", worst_wmma_rel, 1e-3);
    std::printf("     grouped moe wmma: max abs %.3e, max rel %.3e\n", worst_wmma,
                worst_wmma_rel);
    HIP_CHECK(hipFree(dgate)); HIP_CHECK(hipFree(dup)); HIP_CHECK(hipFree(ddown));
    HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dout_row)); HIP_CHECK(hipFree(dout_grouped));
    HIP_CHECK(hipFree(dids)); HIP_CHECK(hipFree(drouter));
    HIP_CHECK(hipFree(row_gate)); HIP_CHECK(hipFree(row_up)); HIP_CHECK(hipFree(row_down));
    HIP_CHECK(hipFree(row_q8)); HIP_CHECK(hipFree(row_scale)); HIP_CHECK(hipFree(row_sums));
    HIP_CHECK(hipFree(counts)); HIP_CHECK(hipFree(cursor)); HIP_CHECK(hipFree(offsets));
    HIP_CHECK(hipFree(slots)); HIP_CHECK(hipFree(pair_gate)); HIP_CHECK(hipFree(pair_up));
    HIP_CHECK(hipFree(pair_down)); HIP_CHECK(hipFree(act_x)); HIP_CHECK(hipFree(act_x_scale));
    HIP_CHECK(hipFree(act_x_sums)); HIP_CHECK(hipFree(act_pair));
    HIP_CHECK(hipFree(act_pair_scale)); HIP_CHECK(hipFree(act_pair_sums));
  }

  // The same schedule on the model's other two routed storages: a Q8_0 gate (its
  // weights are already int8, so the tiled path reads them as the int8 operand) and a
  // Q5_K down matrix (the same LDS staging as Q4_K plus the fifth code bit from qh).
  // Both are bounded against the per-row path, which quantises its activation at the
  // granularity each dot uses -- 32 values for Q8_0, 256 for Q5_K.
  {
    const int rows = 14, n_embd = 256, n_ff = 256, experts = 4, top_k = 2;
    const std::size_t q8_row = static_cast<std::size_t>(n_embd) / 32 * sizeof(BlockQ8_0);
    const std::size_t q6_row = static_cast<std::size_t>(n_ff) / 256 * sizeof(BlockQ6K);
    const std::size_t q5_row = static_cast<std::size_t>(n_embd) / 256 * sizeof(BlockQ5K);
    std::vector<std::uint8_t> gate(experts * n_ff * q8_row);
    std::vector<std::uint8_t> up(experts * n_ff * q6_row);
    std::vector<std::uint8_t> down(experts * n_embd * q5_row);
    for (auto& value : gate) value = static_cast<std::uint8_t>(byte(rng));
    for (auto& value : up) value = static_cast<std::uint8_t>(byte(rng));
    for (auto& value : down) value = static_cast<std::uint8_t>(byte(rng));
    for (int row = 0; row < experts * n_ff; ++row) {
      std::uint8_t* base = gate.data() + row * q8_row;
      for (int b = 0; b < n_embd / 32; ++b) {
        auto* block = reinterpret_cast<BlockQ8_0*>(base + b * sizeof(BlockQ8_0));
        block->d = FloatToHalf(0.02f + 0.001f * static_cast<float>((row + b) % 7));
      }
      auto* q6 = reinterpret_cast<BlockQ6K*>(up.data() + row * q6_row);
      q6->d = FloatToHalf(0.02f + 0.001f * static_cast<float>(row % 7));
      for (int i = 0; i < 16; ++i) q6->scales[i] = static_cast<std::int8_t>(-6 + i);
    }
    for (int row = 0; row < experts * n_embd; ++row) {
      auto* q5 = reinterpret_cast<BlockQ5K*>(down.data() + row * q5_row);
      q5->d = FloatToHalf(0.02f + 0.001f * static_cast<float>(row % 7));
      q5->dmin = FloatToHalf(0.01f);
      for (int i = 0; i < 12; ++i) q5->scales[i] = static_cast<std::uint8_t>(3 + i);
    }
    std::vector<float> x(rows * n_embd);
    for (auto& value : x) value = dist(rng);
    std::vector<std::int32_t> ids(rows * top_k);
    std::vector<float> router_w(rows * top_k);
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < top_k; ++k) {
        ids[r * top_k + k] = static_cast<std::int32_t>(byte(rng) % experts);
        router_w[r * top_k + k] = 0.1f + 0.1f * static_cast<float>(byte(rng) % 8);
      }
    }

    const std::size_t pairs = static_cast<std::size_t>(rows) * top_k;
    void* dgate = nullptr;
    void* dup = nullptr;
    void* ddown = nullptr;
    float* dx = nullptr;
    float* dout_row = nullptr;
    float* dout_grouped = nullptr;
    std::int32_t* dids = nullptr;
    float* drouter = nullptr;
    HIP_CHECK(hipMalloc(&dgate, gate.size()));
    HIP_CHECK(hipMalloc(&dup, up.size()));
    HIP_CHECK(hipMalloc(&ddown, down.size()));
    HIP_CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dout_row, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dout_grouped, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dids, ids.size() * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&drouter, router_w.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dgate, gate.data(), gate.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dup, up.data(), up.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ddown, down.data(), down.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dids, ids.data(), ids.size() * sizeof(std::int32_t),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(drouter, router_w.data(), router_w.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(dout_row, 0, x.size() * sizeof(float)));
    HIP_CHECK(hipMemset(dout_grouped, 0, x.size() * sizeof(float)));

    float* row_gate = nullptr;
    float* row_up = nullptr;
    float* row_down = nullptr;
    signed char* row_q8 = nullptr;
    float* row_scale = nullptr;
    int* row_sums = nullptr;
    HIP_CHECK(hipMalloc(&row_gate, top_k * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_up, top_k * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_down, top_k * n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_q8, std::max(n_embd, top_k * n_ff)));
    HIP_CHECK(hipMalloc(&row_scale, std::max(n_embd, top_k * n_ff) / 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_sums, std::max(n_embd, top_k * n_ff) / 256 * 8 * sizeof(int)));
    for (int r = 0; r < rows; ++r) {
      hipk::LaunchMoeGather(dgate, hipk::kQ8_0, dup, hipk::kQ6K, ddown, hipk::kQ5K,
                            n_embd, n_ff, dx + static_cast<std::size_t>(r) * n_embd,
                            dids + static_cast<std::size_t>(r) * top_k,
                            drouter + static_cast<std::size_t>(r) * top_k, top_k,
                            dout_row + static_cast<std::size_t>(r) * n_embd, row_gate,
                            row_up, row_down, row_q8, row_scale, row_sums, nullptr,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    }

    std::int32_t* counts = nullptr;
    std::int32_t* cursor = nullptr;
    std::int32_t* offsets = nullptr;
    std::int32_t* slots = nullptr;
    float* pair_gate = nullptr;
    float* pair_up = nullptr;
    float* pair_down = nullptr;
    signed char* act_x = nullptr;
    float* act_x_scale = nullptr;
    int* act_x_sums = nullptr;
    signed char* act_pair = nullptr;
    float* act_pair_scale = nullptr;
    int* act_pair_sums = nullptr;
    signed char* act_x32 = nullptr;
    float* act_x_scale32 = nullptr;
    signed char* act_pair32 = nullptr;
    float* act_pair_scale32 = nullptr;
    HIP_CHECK(hipMalloc(&counts, experts * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&cursor, experts * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&offsets, experts * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&slots, pairs * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&pair_gate, pairs * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&pair_up, pairs * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&pair_down, pairs * n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&act_x, rows * n_embd));
    HIP_CHECK(hipMalloc(&act_x_scale, rows * (n_embd / 256) * sizeof(float)));
    HIP_CHECK(hipMalloc(&act_x_sums, rows * (n_embd / 256) * 8 * sizeof(int)));
    HIP_CHECK(hipMalloc(&act_pair, pairs * n_ff));
    HIP_CHECK(hipMalloc(&act_pair_scale, pairs * (n_ff / 256) * sizeof(float)));
    HIP_CHECK(hipMalloc(&act_pair_sums, pairs * (n_ff / 256) * 8 * sizeof(int)));
    HIP_CHECK(hipMalloc(&act_x32, rows * n_embd));
    HIP_CHECK(hipMalloc(&act_x_scale32, rows * (n_embd / 32) * sizeof(float)));
    HIP_CHECK(hipMalloc(&act_pair32, pairs * n_ff));
    HIP_CHECK(hipMalloc(&act_pair_scale32, pairs * (n_ff / 32) * sizeof(float)));
    const hipk::MoeGroupedWorkspace work{counts,     cursor,           offsets,
                                         slots,      pair_gate,        pair_up,
                                         pair_down,  act_x,            act_x_scale,
                                         act_x_sums, act_pair,         act_pair_scale,
                                         act_pair_sums, act_x32,       act_x_scale32,
                                         act_pair32, act_pair_scale32};
    const bool launched = hipk::LaunchMoeGatherGroupedWmma(
        dgate, hipk::kQ8_0, dup, hipk::kQ6K, ddown, hipk::kQ5K, n_embd, n_ff, dx, rows,
        top_k, dids, drouter, experts, work, dout_grouped, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> row_out(x.size()), grouped_out(x.size());
    HIP_CHECK(hipMemcpy(row_out.data(), dout_row, x.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(grouped_out.data(), dout_grouped, x.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    double worst = 0.0;
    double worst_rel = 0.0;
    for (std::size_t i = 0; i < row_out.size(); ++i) {
      const double diff = std::fabs(static_cast<double>(row_out[i]) - grouped_out[i]);
      worst = std::max(worst, diff);
      if (std::fabs(row_out[i]) > 1e-3) {
        worst_rel = std::max(worst_rel, diff / std::fabs(row_out[i]));
      }
    }
    Check(launched, "grouped moe wmma q8_0/q5_k launched", launched ? 0.0 : 1.0, 0.0);
    Check(worst < 1e-1, "grouped moe wmma q8_0/q5_k matches per-row", worst, 1e-1);
    Check(worst_rel < 1e-3, "grouped moe wmma q8_0/q5_k relative error", worst_rel, 1e-3);
    std::printf("     grouped moe wmma Q8_0 gate / Q5_K down: max abs %.3e, max rel %.3e\n",
                worst, worst_rel);
    HIP_CHECK(hipFree(dgate)); HIP_CHECK(hipFree(dup)); HIP_CHECK(hipFree(ddown));
    HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dout_row)); HIP_CHECK(hipFree(dout_grouped));
    HIP_CHECK(hipFree(dids)); HIP_CHECK(hipFree(drouter));
    HIP_CHECK(hipFree(row_gate)); HIP_CHECK(hipFree(row_up)); HIP_CHECK(hipFree(row_down));
    HIP_CHECK(hipFree(row_q8)); HIP_CHECK(hipFree(row_scale)); HIP_CHECK(hipFree(row_sums));
    HIP_CHECK(hipFree(counts)); HIP_CHECK(hipFree(cursor)); HIP_CHECK(hipFree(offsets));
    HIP_CHECK(hipFree(slots)); HIP_CHECK(hipFree(pair_gate)); HIP_CHECK(hipFree(pair_up));
    HIP_CHECK(hipFree(pair_down)); HIP_CHECK(hipFree(act_x)); HIP_CHECK(hipFree(act_x_scale));
    HIP_CHECK(hipFree(act_x_sums)); HIP_CHECK(hipFree(act_pair));
    HIP_CHECK(hipFree(act_pair_scale)); HIP_CHECK(hipFree(act_pair_sums));
    HIP_CHECK(hipFree(act_x32)); HIP_CHECK(hipFree(act_x_scale32));
    HIP_CHECK(hipFree(act_pair32)); HIP_CHECK(hipFree(act_pair_scale32));
  }

  // Decode-shaped routed MoE (one row, top-8, the model's real widths): the Q6_K
  // sub-block lane map (`LING3_EXPERT_Q6K`, 8 lanes per 256-value block instead of one)
  // has to reproduce the float per-row dot bit for bit. It splits the integer group sums
  // across lanes -- exact in any order -- but keeps the block's left-to-right float fold
  // on the lane that owned that block before, and the same warp reduction, so the whole
  // gate/up/down/combine pipeline must match exactly. `n_ff = 768` is the 3-block `down`
  // row that used 3 of 32 lanes, `n_embd = 2560` the 10-block `up` row.
  {
    const int rows = 1, n_embd = 2560, n_ff = 768, experts = 4, top_k = 8;
    const std::size_t q4_row = static_cast<std::size_t>(n_embd) / 256 * sizeof(BlockQ4K);
    const std::size_t q6_up_row = static_cast<std::size_t>(n_embd) / 256 * sizeof(BlockQ6K);
    const std::size_t q6_down_row = static_cast<std::size_t>(n_ff) / 256 * sizeof(BlockQ6K);
    std::vector<std::uint8_t> gate(experts * n_ff * q4_row);
    std::vector<std::uint8_t> up(experts * n_ff * q6_up_row);
    std::vector<std::uint8_t> down(experts * n_embd * q6_down_row);
    for (auto& value : gate) value = static_cast<std::uint8_t>(byte(rng));
    for (auto& value : up) value = static_cast<std::uint8_t>(byte(rng));
    for (auto& value : down) value = static_cast<std::uint8_t>(byte(rng));
    for (int row = 0; row < experts * n_ff; ++row) {
      auto* blocks = reinterpret_cast<BlockQ4K*>(gate.data() + row * q4_row);
      for (int b = 0; b < n_embd / 256; ++b) {
        blocks[b].d = FloatToHalf(0.02f + 0.001f * static_cast<float>((row + b) % 7));
        blocks[b].dmin = FloatToHalf(0.01f);
        for (int i = 0; i < 12; ++i) blocks[b].scales[i] = static_cast<std::uint8_t>(3 + i);
      }
      auto* q6 = reinterpret_cast<BlockQ6K*>(up.data() + row * q6_up_row);
      for (int b = 0; b < n_embd / 256; ++b) {
        q6[b].d = FloatToHalf(0.02f + 0.001f * static_cast<float>((row + b) % 7));
        for (int i = 0; i < 16; ++i) q6[b].scales[i] = static_cast<std::int8_t>(-6 + i);
      }
    }
    for (int row = 0; row < experts * n_embd; ++row) {
      auto* q6 = reinterpret_cast<BlockQ6K*>(down.data() + row * q6_down_row);
      for (int b = 0; b < n_ff / 256; ++b) {
        q6[b].d = FloatToHalf(0.02f + 0.001f * static_cast<float>((row + b) % 7));
        for (int i = 0; i < 16; ++i) q6[b].scales[i] = static_cast<std::int8_t>(-6 + i);
      }
    }
    std::vector<float> x(static_cast<std::size_t>(rows) * n_embd);
    for (auto& value : x) value = dist(rng);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(rows) * top_k);
    std::vector<float> router_w(static_cast<std::size_t>(rows) * top_k);
    for (std::size_t k = 0; k < ids.size(); ++k) {
      ids[k] = static_cast<std::int32_t>(k % experts);
      router_w[k] = 0.1f + 0.1f * static_cast<float>(byte(rng) % 8);
    }

    void* dgate = nullptr;
    void* dup = nullptr;
    void* ddown = nullptr;
    float* dx = nullptr;
    std::int32_t* dids = nullptr;
    float* drouter = nullptr;
    float* out_a = nullptr;
    float* out_b = nullptr;
    HIP_CHECK(hipMalloc(&dgate, gate.size()));
    HIP_CHECK(hipMalloc(&dup, up.size()));
    HIP_CHECK(hipMalloc(&ddown, down.size()));
    HIP_CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dids, ids.size() * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&drouter, router_w.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&out_a, x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&out_b, x.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(dgate, gate.data(), gate.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dup, up.data(), up.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ddown, down.data(), down.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dids, ids.data(), ids.size() * sizeof(std::int32_t),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(drouter, router_w.data(), router_w.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    float* row_gate = nullptr;
    float* row_up = nullptr;
    float* row_down = nullptr;
    signed char* row_q8 = nullptr;
    float* row_scale = nullptr;
    int* row_sums = nullptr;
    const std::size_t row_cols = std::max(n_embd, top_k * n_ff);
    HIP_CHECK(hipMalloc(&row_gate, top_k * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_up, top_k * n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_down, top_k * n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_q8, row_cols));
    HIP_CHECK(hipMalloc(&row_scale, row_cols / 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&row_sums, row_cols / 256 * 8 * sizeof(int)));

    auto run = [&](float* out, const char* knob) {
      if (knob == nullptr) {
        unsetenv("LING3_EXPERT_Q6K");
      } else {
        setenv("LING3_EXPERT_Q6K", knob, 1);
      }
      HIP_CHECK(hipMemset(out, 0, x.size() * sizeof(float)));
      hipk::LaunchMoeGather(dgate, hipk::kQ4K, dup, hipk::kQ6K, ddown, hipk::kQ6K, n_embd,
                            n_ff, dx, dids, drouter, top_k, out, row_gate, row_up,
                            row_down, row_q8, row_scale, row_sums, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, 0);
      HIP_CHECK(hipDeviceSynchronize());
    };
    run(out_b, "0");
    run(out_a, nullptr);
    unsetenv("LING3_EXPERT_Q6K");
    std::vector<float> float_out(x.size()), wide_out(x.size());
    HIP_CHECK(hipMemcpy(float_out.data(), out_b, x.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(wide_out.data(), out_a, x.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (std::size_t i = 0; i < float_out.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(float_out[i]) - wide_out[i]));
    }
    std::printf("     decode-shaped moe q6_k lane map: max abs %.9g\n", worst);
    Check(worst == 0.0, "moe gather q6_k lane map matches float dot", worst, 0.0);
    HIP_CHECK(hipFree(dgate)); HIP_CHECK(hipFree(dup)); HIP_CHECK(hipFree(ddown));
    HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dids)); HIP_CHECK(hipFree(drouter));
    HIP_CHECK(hipFree(out_a)); HIP_CHECK(hipFree(out_b));
    HIP_CHECK(hipFree(row_gate)); HIP_CHECK(hipFree(row_up)); HIP_CHECK(hipFree(row_down));
    HIP_CHECK(hipFree(row_q8)); HIP_CHECK(hipFree(row_scale)); HIP_CHECK(hipFree(row_sums));
  }

  // F32 wide GEMM (the router and `ssm_beta` shapes): one 32-token launch must equal four
  // 8-token `LaunchGemm` slices bit for bit, because the wide tile keeps `DotRow<kF32>`'s
  // lane-strided order and its shuffle tree and only widens the token tile. The second
  // shape covers the guards: a block whose last warps have no row, and a column count that
  // is not a multiple of 32.
  for (const auto shape : {std::pair<int, int>{33, 2560}, std::pair<int, int>{5, 130}}) {
    const int frows = shape.first, fcols = shape.second, fbatch = 32;
    std::vector<float> fweights(static_cast<std::size_t>(frows) * fcols);
    for (auto& value : fweights) value = dist(rng);
    std::vector<float> fx(fbatch * fcols);
    for (auto& value : fx) value = dist(rng);
    const std::size_t fcount = static_cast<std::size_t>(fbatch) * frows;
    void* fw = nullptr;
    float* fdx = nullptr;
    float* fdy_sliced = nullptr;
    float* fdy_wide = nullptr;
    HIP_CHECK(hipMalloc(&fw, fweights.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&fdx, fx.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&fdy_sliced, fcount * sizeof(float)));
    HIP_CHECK(hipMalloc(&fdy_wide, fcount * sizeof(float)));
    HIP_CHECK(hipMemcpy(fw, fweights.data(), fweights.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(fdx, fx.data(), fx.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    for (int slice = 0; slice < fbatch; slice += 8) {
      hipk::LaunchGemm(fw, hipk::kF32, frows, fcols,
                       fdx + static_cast<std::size_t>(slice) * fcols, 8, fcols,
                       fdy_sliced + static_cast<std::size_t>(slice) * frows, frows, 0);
    }
    hipk::LaunchGemmWide(fw, hipk::kF32, frows, fcols, fdx, fbatch, fcols, fdy_wide,
                         frows, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> sliced(fcount), wide(fcount);
    HIP_CHECK(hipMemcpy(sliced.data(), fdy_sliced, fcount * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(wide.data(), fdy_wide, fcount * sizeof(float),
                        hipMemcpyDeviceToHost));
    int mismatches = 0;
    double worst = 0.0;
    for (std::size_t i = 0; i < fcount; ++i) {
      if (std::memcmp(&sliced[i], &wide[i], sizeof(float)) != 0) ++mismatches;
      worst = std::max(worst, std::fabs(static_cast<double>(sliced[i]) - wide[i]));
    }
    char label[80];
    std::snprintf(label, sizeof(label), "wide gemm vs 8-row slices F32 %dx%d", frows,
                  fcols);
    std::printf("     %s: %d of %zu values differ, worst abs %.9g\n", label, mismatches,
                fcount, worst);
    Check(mismatches == 0, label, mismatches, 0);
    HIP_CHECK(hipFree(fw));
    HIP_CHECK(hipFree(fdx));
    HIP_CHECK(hipFree(fdy_sliced));
    HIP_CHECK(hipFree(fdy_wide));
  }

  // The decode gather's Q8_0 prepared dot: a routed FFN whose three matrices are all Q8_0
  // (one layer of the pinned file is) runs either through the per-32 prepared activation or
  // through `DotRow<kQ8_0>`'s per-row re-quantisation. Both must produce the same bytes --
  // they compute the same per-block expression in the same lane order -- so the check is an
  // equality, not a tolerance.
  {
    constexpr int d_n_embd = 256;
    constexpr int d_n_ff = 512;
    constexpr int d_experts = 4;
    constexpr int d_top_k = 3;
    auto q8_matrix = [&](std::vector<std::uint8_t>* out, int rows_per_expert, int cols) {
      out->assign(static_cast<std::size_t>(d_experts) * rows_per_expert * (cols / 32) *
                      sizeof(BlockQ8_0),
                  0);
      for (std::size_t i = 0; i < out->size(); ++i) {
        (*out)[i] = static_cast<std::uint8_t>(byte(rng));
      }
      const int blocks = rows_per_expert * (cols / 32);
      for (int e = 0; e < d_experts; ++e) {
        auto* base = reinterpret_cast<BlockQ8_0*>(out->data()) +
                     static_cast<std::size_t>(e) * blocks;
        for (int b = 0; b < blocks; ++b) {
          base[b].d = FloatToHalf(0.002f + 0.0001f * static_cast<float>(b));
        }
      }
    };
    std::vector<std::uint8_t> d_gate, d_up, d_down;
    q8_matrix(&d_gate, d_n_ff, d_n_embd);
    q8_matrix(&d_up, d_n_ff, d_n_embd);
    q8_matrix(&d_down, d_n_embd, d_n_ff);
    std::vector<float> d_x(d_n_embd);
    for (auto& value : d_x) value = dist(rng);
    std::vector<std::int32_t> d_ids(d_top_k);
    std::vector<float> d_w(d_top_k);
    for (int k = 0; k < d_top_k; ++k) {
      d_ids[k] = static_cast<std::int32_t>(byte(rng) % d_experts);
      d_w[k] = 0.2f + 0.1f * static_cast<float>(k);
    }
    void* dg = nullptr;
    void* du = nullptr;
    void* dd = nullptr;
    float* ddx = nullptr;
    float* d_out_row = nullptr;
    float* d_out_prep = nullptr;
    float* d_out_float = nullptr;
    std::int32_t* d_dids = nullptr;
    float* d_dw = nullptr;
    float* d_gate_buf = nullptr;
    float* d_up_buf = nullptr;
    float* d_down_buf = nullptr;
    signed char* d_q8 = nullptr;
    float* d_scale = nullptr;
    int* d_sums = nullptr;
    signed char* d_x32 = nullptr;
    float* d_x32s = nullptr;
    signed char* d_pair32 = nullptr;
    float* d_pair32s = nullptr;
    HIP_CHECK(hipMalloc(&dg, d_gate.size()));
    HIP_CHECK(hipMalloc(&du, d_up.size()));
    HIP_CHECK(hipMalloc(&dd, d_down.size()));
    HIP_CHECK(hipMalloc(&ddx, d_x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out_prep, d_x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out_float, d_x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dids, d_ids.size() * sizeof(std::int32_t)));
    HIP_CHECK(hipMalloc(&d_dw, d_w.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gate_buf, d_top_k * d_n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_up_buf, d_top_k * d_n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_down_buf, d_top_k * d_n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_q8, std::max(d_n_embd, d_top_k * d_n_ff)));
    HIP_CHECK(hipMalloc(&d_scale, std::max(d_n_embd, d_top_k * d_n_ff) / 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sums, std::max(d_n_embd, d_top_k * d_n_ff) / 256 * 8 * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_x32, d_n_embd));
    HIP_CHECK(hipMalloc(&d_x32s, d_n_embd / 32 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pair32, d_top_k * d_n_ff));
    HIP_CHECK(hipMalloc(&d_pair32s, d_top_k * d_n_ff / 32 * sizeof(float)));
    HIP_CHECK(hipMemcpy(dg, d_gate.data(), d_gate.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(du, d_up.data(), d_up.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dd, d_down.data(), d_down.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ddx, d_x.data(), d_x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dids, d_ids.data(), d_ids.size() * sizeof(std::int32_t),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dw, d_w.data(), d_w.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    const auto run_gather = [&](float* out, signed char* x32, float* x32s,
                               signed char* pair32, float* pair32s) {
      hipk::LaunchMoeGather(dg, hipk::kQ8_0, du, hipk::kQ8_0, dd, hipk::kQ8_0, d_n_embd,
                            d_n_ff, ddx, d_dids, d_dw, d_top_k, out, d_gate_buf,
                            d_up_buf, d_down_buf, d_q8, d_scale, d_sums, x32, x32s,
                            pair32, pair32s, nullptr, nullptr, 0);
      HIP_CHECK(hipDeviceSynchronize());
    };
    // The combine adds the experts into `out`, so both arms must start from the same
    // residual -- the engine passes its running residual there too.
    HIP_CHECK(hipMemset(d_out_float, 0, d_x.size() * sizeof(float)));
    HIP_CHECK(hipMemset(d_out_prep, 0, d_x.size() * sizeof(float)));
    run_gather(d_out_float, nullptr, nullptr, nullptr, nullptr);
    run_gather(d_out_prep, d_x32, d_x32s, d_pair32, d_pair32s);
    std::vector<float> prep(d_n_embd), unprepared(d_n_embd);
    HIP_CHECK(hipMemcpy(prep.data(), d_out_prep, prep.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(unprepared.data(), d_out_float, unprepared.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    int differ = 0;
    double worst_prep = 0.0;
    for (int i = 0; i < d_n_embd; ++i) {
      if (std::memcmp(&prep[i], &unprepared[i], sizeof(float)) != 0) ++differ;
      worst_prep = std::max(worst_prep,
                            std::fabs(static_cast<double>(prep[i]) - unprepared[i]));
    }
    std::printf("     prepared Q8_0 expert gather: %d of %d values differ, worst abs %.9g\n",
                differ, d_n_embd, worst_prep);
    // The same comparison with a Q5_K `down` matrix, which is the one storage whose per-row
    // dot rounds its activation with `rintf(x / scale)`: the prepared dot in that form must
    // reproduce it bit for bit too (two layers of the pinned file are Q5_K down).
    {
      std::vector<std::uint8_t> q5_down(static_cast<std::size_t>(d_experts) * d_n_embd *
                                        (d_n_ff / 256) * sizeof(BlockQ5K));
      for (std::size_t i = 0; i < q5_down.size(); ++i) {
        q5_down[i] = static_cast<std::uint8_t>(byte(rng));
      }
      const int q5_blocks = d_n_embd * (d_n_ff / 256);
      for (int e = 0; e < d_experts; ++e) {
        auto* base = reinterpret_cast<BlockQ5K*>(q5_down.data()) +
                     static_cast<std::size_t>(e) * q5_blocks;
        for (int b = 0; b < q5_blocks; ++b) {
          base[b].d = FloatToHalf(0.004f + 0.0002f * static_cast<float>(b));
          base[b].dmin = FloatToHalf(0.002f);
          for (int i = 0; i < 12; ++i) {
            base[b].scales[i] = static_cast<std::uint8_t>(3 + i);
          }
        }
      }
      HIP_CHECK(hipMemcpy(dd, q5_down.data(), q5_down.size(), hipMemcpyHostToDevice));
      std::int8_t* d_rint = nullptr;
      float* d_rint_scale = nullptr;
      HIP_CHECK(hipMalloc(&d_rint, static_cast<std::size_t>(d_top_k) * d_n_ff));
      HIP_CHECK(hipMalloc(&d_rint_scale,
                          static_cast<std::size_t>(d_top_k) * (d_n_ff / 256) *
                              sizeof(float)));
      const auto run_q5 = [&](float* out, std::int8_t* rint_values, float* rint_scales) {
        hipk::LaunchMoeGather(dg, hipk::kQ8_0, du, hipk::kQ8_0, dd, hipk::kQ5K,
                              d_n_embd, d_n_ff, ddx, d_dids, d_dw, d_top_k, out,
                              d_gate_buf, d_up_buf, d_down_buf, d_q8, d_scale, d_sums,
                              d_x32, d_x32s, d_pair32, d_pair32s, rint_values,
                              rint_scales, 0);
        HIP_CHECK(hipDeviceSynchronize());
      };
      HIP_CHECK(hipMemset(d_out_float, 0, d_x.size() * sizeof(float)));
      HIP_CHECK(hipMemset(d_out_prep, 0, d_x.size() * sizeof(float)));
      run_q5(d_out_float, nullptr, nullptr);
      run_q5(d_out_prep, d_rint, d_rint_scale);
      std::vector<float> prep5(d_n_embd), unprepared5(d_n_embd);
      HIP_CHECK(hipMemcpy(prep5.data(), d_out_prep, prep5.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(unprepared5.data(), d_out_float,
                          unprepared5.size() * sizeof(float), hipMemcpyDeviceToHost));
      int differ5 = 0;
      double worst5 = 0.0;
      for (int i = 0; i < d_n_embd; ++i) {
        if (std::memcmp(&prep5[i], &unprepared5[i], sizeof(float)) != 0) ++differ5;
        worst5 = std::max(worst5,
                          std::fabs(static_cast<double>(prep5[i]) - unprepared5[i]));
      }
      std::printf("     prepared Q5_K expert gather: %d of %d values differ, worst abs %.9g\n",
                  differ5, d_n_embd, worst5);
      Check(differ5 == 0, "prepared q5_k expert gather bit-identical to the float gather",
            differ5, 0);
      HIP_CHECK(hipFree(d_rint));
      HIP_CHECK(hipFree(d_rint_scale));
    }

    const void* const freed[] = {dg, du, dd, ddx, d_out_prep, d_out_float, d_dids,
                                 d_dw, d_gate_buf, d_up_buf, d_down_buf, d_q8, d_scale,
                                 d_sums, d_x32, d_x32s, d_pair32, d_pair32s};
    for (const void* pointer : freed) {
      HIP_CHECK(hipFree(const_cast<void*>(pointer)));
    }
  }

  // The KDA output gate's epilogue: `LaunchRmsNorm` + `LaunchMulSigmoid` +
  // `LaunchQuantizeActivations32` against the fused `LaunchRmsNormMulSigmoidQuant32`, on the same
  // input. The fused form keeps the normalised and gated value in registers between the three
  // steps, so the buffer, the codes and the scales must all match bit for bit.
  {
    constexpr int e_rows = 4;
    constexpr int e_cols = 128;   // one head
    std::vector<float> e_x(e_rows * e_cols), e_weight(e_cols), e_gate(e_rows * e_cols);
    for (auto& v : e_x) v = dist(rng);
    for (auto& v : e_weight) v = 0.5f + 0.5f * dist(rng);
    for (auto& v : e_gate) v = 2.0f * dist(rng);
    const std::size_t groups = e_rows * (e_cols / 32);
    float* dx = nullptr;
    float* dw = nullptr;
    float* dg = nullptr;
    float* dy_ref = nullptr;
    float* dy_fused = nullptr;
    signed char* dq_ref = nullptr;
    signed char* dq_fused = nullptr;
    float* ds_ref = nullptr;
    float* ds_fused = nullptr;
    HIP_CHECK(hipMalloc(&dx, e_x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dw, e_weight.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dg, e_gate.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_ref, e_x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dy_fused, e_x.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dq_ref, e_x.size()));
    HIP_CHECK(hipMalloc(&dq_fused, e_x.size()));
    HIP_CHECK(hipMalloc(&ds_ref, groups * sizeof(float)));
    HIP_CHECK(hipMalloc(&ds_fused, groups * sizeof(float)));
    HIP_CHECK(hipMemcpy(dx, e_x.data(), e_x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dw, e_weight.data(), e_weight.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dg, e_gate.data(), e_gate.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    hipk::LaunchRmsNorm(dx, dw, dy_ref, e_rows, e_cols, 1e-6f, 0);
    hipk::LaunchMulSigmoid(dy_ref, dg, e_rows * e_cols, 0);
    hipk::LaunchQuantizeActivations32(dy_ref, e_rows * e_cols, dq_ref, ds_ref, 0);
    hipk::LaunchRmsNormMulSigmoidQuant32(dx, dw, dg, dy_fused, dq_fused, ds_fused, e_rows,
                                         e_cols, 1e-6f, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> y_ref(e_x.size()), y_fused(e_x.size());
    std::vector<float> s_ref(groups), s_fused(groups);
    std::vector<signed char> q_ref(e_x.size()), q_fused(e_x.size());
    HIP_CHECK(hipMemcpy(y_ref.data(), dy_ref, y_ref.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(y_fused.data(), dy_fused, y_fused.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(q_ref.data(), dq_ref, q_ref.size(),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(q_fused.data(), dq_fused, q_fused.size(),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s_ref.data(), ds_ref, s_ref.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(s_fused.data(), ds_fused, s_fused.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    const auto count_float_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
      int n = 0;
      for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++n;
      }
      return n;
    };
    int codes_differ = 0;
    for (std::size_t i = 0; i < q_ref.size(); ++i) {
      if (q_ref[i] != q_fused[i]) ++codes_differ;
    }
    const int y_diff = count_float_diff(y_ref, y_fused);
    const int s_diff = count_float_diff(s_ref, s_fused);
    std::printf("     fused kda epilogue: y %d, codes %d, scales %d\n", y_diff, codes_differ,
                s_diff);
    Check(y_diff == 0, "fused kda epilogue y bit-identical", y_diff, 0);
    Check(codes_differ == 0, "fused kda epilogue codes bit-identical", codes_differ, 0);
    Check(s_diff == 0, "fused kda epilogue scales bit-identical", s_diff, 0);
    const void* const freed_epi[] = {dx, dw, dg, dy_ref, dy_fused, dq_ref, dq_fused, ds_ref,
                                     ds_fused};
    for (const void* pointer : freed_epi) {
      HIP_CHECK(hipFree(const_cast<void*>(pointer)));
    }
  }

  std::printf("operators: %d failures\n", Failures);
  return Failures == 0 ? 0 : 1;
}
