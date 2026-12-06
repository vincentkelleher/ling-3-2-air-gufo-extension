// Decode MLA latent sum, split across position tiles (flash-decoding's combine side).
//
// `LaunchMlaLatentSum` gives each head one block that walks the whole cache, so at a long context
// the per-head accumulation is a serial 8 192-iteration chain over 16 blocks -- a twentieth of this
// APU's 40 CUs, each waiting on its own dependency chain. This splits the walk: one block per
// (head, position tile) produces a partial 512-vector, and a combine kernel sums the tiles. The
// arithmetic per position is unchanged (each thread still accumulates `prob * latent[i]` for one
// latent index i in increasing position order), so the only difference is the order in which the
// tiles are added -- fp32 noise, not a precision change. `tools/mla_decode_bench.hip` records the
// max abs/rel against the shipped form at cache 512/2048/2420/8192.
#pragma once

#include <cstddef>

#include <hip/hip_runtime.h>

#include "src/hip/attention.hpp"

namespace gufo::ext::ling3_air::hip {

/// Positions a block owns: 256 while that already fills the device with `heads * tiles` blocks
/// (the model's 32 hidden heads need only a handful), then doubling so the tile count stays under
/// `kMaxTiles` and the partial buffer stays small.
[[nodiscard]] inline std::size_t MlaSplitKTileForImpl(std::size_t cache_len) {
  constexpr std::size_t kMinTile = 256;
  constexpr std::size_t kMaxTiles = 64;
  std::size_t tile = kMinTile;
  while (tile * kMaxTiles < cache_len && tile < 4096) {
    tile *= 2;
  }
  return tile < cache_len ? tile : (cache_len > 0 ? cache_len : 1);
}

/// Tiles a cache of `cache_len` positions produces, and the partial buffer a worst-case context
/// needs (`kMaxPartials` tiles).
inline constexpr std::size_t kMlaSplitKMaxPartials = 64;

[[nodiscard]] inline std::size_t MlaSplitKPartialsForImpl(std::size_t heads) {
  return kMlaSplitKMaxPartials * heads * kMlaLatent * sizeof(float);
}

/// Bytes a partial buffer needs: `tiles * heads * kMlaLatent` floats.
[[nodiscard]] inline std::size_t MlaSplitKPartialsBytes(std::size_t heads,
                                                        std::size_t cache_len,
                                                        std::size_t tile) {
  const std::size_t tiles = (cache_len + tile - 1) / tile;
  return tiles * heads * kMlaLatent * sizeof(float);
}

inline int MlaSplitKThreads() { return static_cast<int>(kMlaLatent); }

/// `partial[t][h][i] = sum over the tile's positions p of probs[h][p] * cache[p][i]`.
__global__ void MlaSplitKLatentKernel(const float* probs, const float* cache, int heads,
                                      int cache_len, int tile, float* partial) {
  const int h = blockIdx.y;
  const int t = blockIdx.x;
  const int begin = t * tile;
  const int end = begin + tile < cache_len ? begin + tile : cache_len;
  const int i = threadIdx.x;
  const std::size_t tiles = static_cast<std::size_t>((cache_len + tile - 1) / tile);
  float sum = 0.0f;
  for (int p = begin; p < end; ++p) {
    const float weight = probs[static_cast<std::size_t>(h) * cache_len + p];
    sum += weight * cache[static_cast<std::size_t>(p) * kMlaCacheStride + i];
  }
  partial[(static_cast<std::size_t>(t) * heads + h) * kMlaLatent + i] = sum;
  (void)tiles;
}

/// Sums the tiles into `latent[h][i]`.
__global__ void MlaSplitKCombineKernel(const float* partial, int heads, int tiles,
                                       float* latent) {
  const int h = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<int>(kMlaLatent)) {
    return;
  }
  float sum = 0.0f;
  for (int t = 0; t < tiles; ++t) {
    sum += partial[(static_cast<std::size_t>(t) * heads + h) * kMlaLatent + i];
  }
  latent[static_cast<std::size_t>(h) * kMlaLatent + i] = sum;
}

/// The split form: `partial` is the caller's scratch (`MlaSplitKPartialsBytes`), and `latent` is
/// written exactly where `LaunchMlaLatentSum` would write it.
inline void LaunchMlaSplitKLatentImpl(const float* probs, const float* cache, std::size_t heads,
                                  std::size_t cache_len, std::size_t tile, float* partial,
                                  float* latent, hipStream_t stream) {
  const std::size_t tiles = (cache_len + tile - 1) / tile;
  const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(heads));
  MlaSplitKLatentKernel<<<grid, MlaSplitKThreads(), 0, stream>>>(
      probs, cache, static_cast<int>(heads), static_cast<int>(cache_len),
      static_cast<int>(tile), partial);
  const int threads = 128;
  const dim3 combine_grid(static_cast<unsigned>((kMlaLatent + threads - 1) / threads),
                          static_cast<unsigned>(heads));
  MlaSplitKCombineKernel<<<combine_grid, threads, 0, stream>>>(
      partial, static_cast<int>(heads), static_cast<int>(tiles), latent);
}

}  // namespace gufo::ext::ling3_air::hip
