// Empirical extraction of the gfx11 wave32 v_wmma_f32_16x16x16_f16 (and
// v_wmma_f16_16x16x16_f16) register-fragment layout, with no assumption about
// what the layout is -- the same method that solved the IU8 map in
// tools/wmma_iu8_layout_probe.hip, run on the fp16 instruction.
//
// The probe only relies on facts that hold for any 16x16x16 matrix multiply:
//
//   * a one-hot element in one operand with the other operand all ones lights
//     the D elements of exactly one operand row (A) or column (B), so equal lit
//     sets identify slots that share a row / column;
//   * for a one-hot B element, D holds A's value of the slot with the same k, so
//     pumping 1.0/0.0 bitplanes of the A slot index through A recovers, for every
//     D element, which A slot fed it -- no pairwise one-hot sweep needed;
//   * therefore the k correspondence, the row/column of every operand slot and
//     the D element map all follow, and a random 16x16x16 product can be checked
//     against a scalar reference using only the recovered maps.
//
// The wave32 f16 operand is 16 half per lane (32 bytes, 8 VGPRs) x 32 lanes =
// 512 slots for a 256-element matrix, so the operand space carries 2x
// replication; the probe reports which slots are live. D is 8 elements per lane
// (8 f32 for the f32-out form, 8 f16 for the f16-out form) = 256 = 16x16.
//
// Everything is one launch per (A slot, B slot) pair, batched into one grid, so
// the whole sweep costs seconds instead of minutes.
//
// Also measures 16x16x16 f16 MMA throughput from LDS, and the same for the int8
// MmaIu8, so the plan knows the fp16 ceiling per instruction issue.
//
// Usage: wmma_f16_layout_probe
#include <hip/hip_runtime.h>

#include "src/hip/wmma_f16.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace gufo::ext::ling3_air::hip::wmma_f16 {}  // the shipped header's namespace

namespace {

namespace wmma_f16 = gufo::ext::ling3_air::hip::wmma_f16;

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

constexpr int kLanes = 32;
constexpr int kHalfPerLane = 16;                   // v16f16 operand = 8 dwords
constexpr int kSlots = kLanes * kHalfPerLane;      // 512 half per operand
constexpr int kDPerLane = 8;                       // 8 accumulators per lane
constexpr int kDElems = kLanes * kDPerLane;        // 256 = 16x16
constexpr int kSide = 16;
constexpr int kMmaFlops = 2 * kSide * kSide * kSide;  // 8192 per 16x16x16

__device__ __forceinline__ v8f MmaF32Out(const v16h& a, const v16h& b,
                                         const v8f& c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ v16h MmaF16Out(const v16h& a, const v16h& b,
                                         const v16h& c) {
  return __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a, b, c, false);
}

__device__ __forceinline__ v8i MmaIu8(const v4i& a, const v4i& b,
                                      const v8i& c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false);
}

/// One operand register: `slot` one-hot at 1.0, or every slot 1.0 when negative.
__device__ __forceinline__ v16h OperandOneHot(int slot, int lane) {
  const _Float16 one = static_cast<_Float16>(1.0f);
  const _Float16 zero = static_cast<_Float16>(0.0f);
  const int owner = slot / kHalfPerLane;
  const int index = slot % kHalfPerLane;
  v16h v;
#pragma unroll
  for (int i = 0; i < kHalfPerLane; ++i) {
    v[i] = (slot < 0 || (lane == owner && i == index)) ? one : zero;
  }
  return v;
}

/// Nonzero mask of the accumulator readouts of each lane, bit h = readout h. The
/// f16-out form takes a v16f16 accumulator (measured: 16 halves per lane for 256
/// values, i.e. 2x replication), the f32-out form 8 floats, so the readout count
/// differs per form and is carried through the extraction.
constexpr int kDOutPerLane(bool f16_out) { return f16_out ? 16 : 8; }

template <bool kF16Out>
__device__ __forceinline__ std::uint32_t MaskBits(const v16h& a, const v16h& b) {
  std::uint32_t bits = 0;
  if constexpr (kF16Out) {
    v16h c;
#pragma unroll
    for (int h = 0; h < 16; ++h) c[h] = static_cast<_Float16>(0.0f);
    const v16h d = MmaF16Out(a, b, c);
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      bits |= static_cast<std::uint32_t>(d[h] != static_cast<_Float16>(0.0f)) << h;
    }
  } else {
    v8f c{};
    const v8f d = MmaF32Out(a, b, c);
#pragma unroll
    for (int h = 0; h < kDPerLane; ++h) {
      bits |= static_cast<std::uint32_t>(d[h] != 0.0f) << h;
    }
  }
  return bits;
}

/// One block per (A slot, B slot) pair: blockIdx.x indexes `slots_a`,
/// blockIdx.y indexes `slots_b`; a negative slot means "all ones".
template <bool kF16Out>
__global__ void PairMaskKernel(const int* slots_a, int n_a, const int* slots_b,
                               int n_b, std::uint32_t* masks) {
  const int lane = threadIdx.x;
  const v16h a = OperandOneHot(slots_a[blockIdx.x], lane);
  const v16h b = OperandOneHot(slots_b[blockIdx.y], lane);
  masks[(static_cast<long>(blockIdx.y) * n_a + blockIdx.x) * kLanes + lane] =
      MaskBits<kF16Out>(a, b);
}

/// One warp computes one 16x16x16 product from full operand arrays in global
/// memory, so the host can drive it with a map-derived packing.
template <bool kF16Out>
__global__ void TileKernel(const _Float16* a, const _Float16* b, void* d_out) {
  const int lane = threadIdx.x;
  v16h av;
  v16h bv;
  std::memcpy(&av, a + lane * kHalfPerLane, sizeof(av));
  std::memcpy(&bv, b + lane * kHalfPerLane, sizeof(bv));
  if constexpr (kF16Out) {
    v16h c;
#pragma unroll
    for (int h = 0; h < 16; ++h) c[h] = static_cast<_Float16>(0.0f);
    const v16h d = MmaF16Out(av, bv, c);
    auto* out = static_cast<_Float16*>(d_out);
#pragma unroll
    for (int h = 0; h < 16; ++h) out[lane * 16 + h] = d[h];
  } else {
    v8f c{};
    const v8f d = MmaF32Out(av, bv, c);
    auto* out = static_cast<float*>(d_out);
#pragma unroll
    for (int h = 0; h < kDPerLane; ++h) out[lane * kDPerLane + h] = d[h];
  }
}

/// MMA throughput from LDS: the hot loop reads the operand registers out of LDS
/// (8 copies of the same tile, rotating, so the loads cannot be hoisted) and
/// issues `kAccs` independent accumulator chains, which is the shape a tiled
/// GEMM has when one warp owns several output tiles.
template <int kKind>  // 0 = f16 in / f32 out, 1 = f16 in / f16 out, 2 = iu8
__global__ void BenchKernel(const _Float16* __restrict__ src, long iters,
                            float* __restrict__ out) {
  extern __shared__ _Float16 smem[];
  const int lane = threadIdx.x;
  constexpr int kCopies = 8;
  constexpr int kAccs = 4;
  constexpr int kTileHalves = kSlots;  // one operand tile = all 32 lanes
  // Two operands, kCopies copies each, in LDS.
  for (int i = lane; i < 2 * kCopies * kTileHalves; i += kLanes) {
    smem[i] = src[i % (2 * kTileHalves)];
  }
  __syncthreads();
  const _Float16* lds_a = smem;
  const _Float16* lds_b = smem + kCopies * kTileHalves;

  v8f accf[kAccs];
  v16h acch[kAccs];
  v8i acci[kAccs];
#pragma unroll
  for (int t = 0; t < kAccs; ++t) {
#pragma unroll
    for (int h = 0; h < kDPerLane; ++h) {
      accf[t][h] = 0.0f;
      acci[t][h] = 0;
    }
#pragma unroll
    for (int h = 0; h < 16; ++h) acch[t][h] = static_cast<_Float16>(0.0f);
  }

  const int lane_off = lane * kHalfPerLane;
  for (long it = 0; it < iters; ++it) {
    const int copy = static_cast<int>(it & (kCopies - 1));
    v16h a;
    v16h b;
    std::memcpy(&a, lds_a + copy * kTileHalves + lane_off, sizeof(a));
    std::memcpy(&b, lds_b + copy * kTileHalves + lane_off, sizeof(b));
    v4i ai;
    v4i bi;
    std::memcpy(&ai, &a, sizeof(ai));
    std::memcpy(&bi, &b, sizeof(bi));
    if constexpr (kKind == 0) {
#pragma unroll
      for (int t = 0; t < kAccs; ++t) accf[t] = MmaF32Out(a, b, accf[t]);
    } else if constexpr (kKind == 1) {
#pragma unroll
      for (int t = 0; t < kAccs; ++t) acch[t] = MmaF16Out(a, b, acch[t]);
    } else {
#pragma unroll
      for (int t = 0; t < kAccs; ++t) acci[t] = MmaIu8(ai, bi, acci[t]);
    }
  }

  float sum = 0.0f;
  if constexpr (kKind == 0) {
#pragma unroll
    for (int t = 0; t < kAccs; ++t) sum += static_cast<float>(accf[t][0]);
  } else if constexpr (kKind == 1) {
#pragma unroll
    for (int t = 0; t < kAccs; ++t) sum += static_cast<float>(acch[t][0]);
  } else {
#pragma unroll
    for (int t = 0; t < kAccs; ++t) sum += static_cast<float>(acci[t][0]);
  }
  if (sum == 12345.0f) out[0] = sum;
}

/// Drives the shipped header end to end: stage a row-major A tile and a k-major B
/// tile into LDS fragments with wmma_f16::StoreAFragment/StoreBFragment, reload
/// them as this lane's operand registers and run the mma, writing D out in the
/// header's D order.
__global__ void HeaderTileKernel(const _Float16* a, int a_stride,
                                 const _Float16* b, int b_stride,
                                 float* d_out) {
  __shared__ _Float16 frag[2 * wmma_f16::kFragmentHalves];
  const int lane = threadIdx.x;
  wmma_f16::StoreAFragment(a, a_stride, frag, lane);
  wmma_f16::StoreBFragment(b, b_stride, frag + wmma_f16::kFragmentHalves, lane);
  __syncwarp();
  const wmma_f16::v16h av = wmma_f16::LoadFragment(frag, lane);
  const wmma_f16::v16h bv =
      wmma_f16::LoadFragment(frag + wmma_f16::kFragmentHalves, lane);
  wmma_f16::v8f acc;
  for (int f = 0; f < wmma_f16::kDFloats; ++f) acc[f] = 0.0f;
  const wmma_f16::v8f d = wmma_f16::MmaF16(av, bv, acc);
#pragma unroll
  for (int f = 0; f < wmma_f16::kDFloats; ++f) d_out[lane * 8 + f] = d[f];
}

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

struct Device {
  int* slots = nullptr;
  std::uint32_t* masks = nullptr;
  _Float16* tile_a = nullptr;
  _Float16* tile_b = nullptr;
  void* d = nullptr;
  float* bench = nullptr;
  float* dummy = nullptr;

  Device(int max_pairs) {
    Check(hipMalloc(&slots, 2 * kSlots * sizeof(int)), "malloc slots");
    Check(hipMalloc(&masks, static_cast<size_t>(max_pairs) * kLanes *
                                sizeof(std::uint32_t)),
          "malloc masks");
    Check(hipMalloc(&tile_a, kSlots * sizeof(_Float16)), "malloc tile a");
    Check(hipMalloc(&tile_b, kSlots * sizeof(_Float16)), "malloc tile b");
    Check(hipMalloc(&d, kLanes * 16 * sizeof(float)), "malloc d");
    Check(hipMalloc(&bench, 2 * kSlots * sizeof(_Float16)), "malloc bench");
    Check(hipMalloc(&dummy, kDElems * sizeof(float)), "malloc dummy");
  }
  ~Device() {
    hipFree(slots);
    hipFree(masks);
    hipFree(tile_a);
    hipFree(tile_b);
    hipFree(d);
    hipFree(bench);
    hipFree(dummy);
  }

  /// Masks of every (slots_a[i], slots_b[j]) pair, 32 lane masks per pair.
  template <bool kF16Out>
  std::vector<std::uint32_t> Pairs(const std::vector<int>& a,
                                   const std::vector<int>& b) {
    Check(hipMemcpy(slots, a.data(), a.size() * sizeof(int),
                    hipMemcpyHostToDevice),
          "copy slots a");
    Check(hipMemcpy(slots + kSlots, b.data(), b.size() * sizeof(int),
                    hipMemcpyHostToDevice),
          "copy slots b");
    const int n_a = static_cast<int>(a.size());
    const int n_b = static_cast<int>(b.size());
    PairMaskKernel<kF16Out><<<dim3(n_a, n_b), kLanes>>>(
        slots, n_a, slots + kSlots, n_b, masks);
    Check(hipGetLastError(), "launch pairs");
    Check(hipDeviceSynchronize(), "sync pairs");
    std::vector<std::uint32_t> host(static_cast<size_t>(n_a) * n_b * kLanes);
    Check(hipMemcpy(host.data(), masks, host.size() * sizeof(std::uint32_t),
                    hipMemcpyDeviceToHost),
          "copy masks");
    return host;
  }

  template <bool kF16Out>
  std::vector<double> Tile(const std::vector<_Float16>& a,
                           const std::vector<_Float16>& b) {
    Check(hipMemcpy(tile_a, a.data(), kSlots * sizeof(_Float16),
                    hipMemcpyHostToDevice),
          "copy tile a");
    Check(hipMemcpy(tile_b, b.data(), kSlots * sizeof(_Float16),
                    hipMemcpyHostToDevice),
          "copy tile b");
    TileKernel<kF16Out><<<1, kLanes>>>(tile_a, tile_b, d);
    Check(hipGetLastError(), "launch tile");
    Check(hipDeviceSynchronize(), "sync tile");
    const int n_d = kLanes * kDOutPerLane(kF16Out);
    std::vector<double> out(n_d);
    if constexpr (kF16Out) {
      std::vector<_Float16> raw(n_d);
      Check(hipMemcpy(raw.data(), d, n_d * sizeof(_Float16),
                      hipMemcpyDeviceToHost),
            "copy tile d");
      for (int s = 0; s < n_d; ++s) out[s] = static_cast<double>(raw[s]);
    } else {
      std::vector<float> raw(kDElems);
      Check(hipMemcpy(raw.data(), d, kDElems * sizeof(float),
                      hipMemcpyDeviceToHost),
            "copy tile d");
      for (int s = 0; s < kDElems; ++s) out[s] = static_cast<double>(raw[s]);
    }
    return out;
  }
};

/// Slot -> class id, where a class is a distinct lit-slot set. Slots whose
/// one-hot lights nothing (dead operand space) get -1.
std::vector<int> ClassifyByLitSet(const std::vector<std::vector<int>>& lit_sets) {
  std::map<std::vector<int>, int> ids;
  std::vector<int> ids_by_slot(lit_sets.size(), -1);
  for (std::size_t slot = 0; slot < lit_sets.size(); ++slot) {
    if (lit_sets[slot].empty()) continue;
    const auto [it, inserted] =
        ids.emplace(lit_sets[slot], static_cast<int>(ids.size()));
    ids_by_slot[slot] = it->second;
  }
  return ids_by_slot;
}

void ReportClasses(const char* name, const std::vector<int>& ids) {
  std::map<int, int> sizes;
  int dead = 0;
  for (const int id : ids) {
    if (id < 0) {
      ++dead;
    } else {
      ++sizes[id];
    }
  }
  std::map<int, int> by_size;
  for (const auto& [id, size] : sizes) ++by_size[size];
  std::printf("%s: %zu classes, %d slots unused (", name, sizes.size(), dead);
  bool first = true;
  for (const auto& [size, count] : by_size) {
    std::printf("%s%d class(es) of %d slots", first ? "" : ", ", count, size);
    first = false;
  }
  std::printf(")\n");
}

/// Lit D elements of one pair, from the packed lane masks.
std::vector<int> LitElements(const std::vector<std::uint32_t>& masks,
                             int pair_index, int d_per_lane) {
  std::vector<int> lit;
  for (int lane = 0; lane < kLanes; ++lane) {
    const std::uint32_t bits = masks[pair_index * kLanes + lane];
    for (int h = 0; h < d_per_lane; ++h) {
      if (bits >> h & 1u) lit.push_back(lane * d_per_lane + h);
    }
  }
  return lit;
}

/// The recovered operand/D map, in the form the shipped header documents.
struct Map {
  int d_per_lane = kDPerLane;  // accumulator readouts per lane
  std::vector<int> row_of;   // A slot -> row, -1 dead
  std::vector<int> col_of;   // B slot -> column, -1 dead
  std::vector<int> k_of_a;   // A slot -> k, -1 unknown
  std::vector<int> k_of_b;   // B slot -> k, -1 unknown
  std::vector<int> row_of_d; // D element -> row
  std::vector<int> col_of_d; // D element -> column
  int conflicts = 0;
  int missing = 0;
  int k_conflicts = 0;
};

/// Full extraction for one instruction form.
template <bool kF16Out>
Map Extract(Device& dev, const char* label, bool verbose) {
  std::printf("\n-- %s --\n", label);
  constexpr int kDep = kDOutPerLane(kF16Out);
  const int n_d = kLanes * kDep;
  std::vector<int> all(kSlots);
  for (int s = 0; s < kSlots; ++s) all[s] = s;

  // 1. Rows and columns from one-hot light sets.
  const std::vector<std::uint32_t> a_pairs =
      dev.Pairs<kF16Out>(all, std::vector<int>{-1});
  const std::vector<std::uint32_t> b_pairs =
      dev.Pairs<kF16Out>(std::vector<int>{-1}, all);

  std::vector<std::vector<int>> a_lit(kSlots);
  for (int q = 0; q < kSlots; ++q) a_lit[q] = LitElements(a_pairs, q, kDep);
  std::vector<std::vector<int>> b_lit(kSlots);
  for (int p = 0; p < kSlots; ++p) b_lit[p] = LitElements(b_pairs, p, kDep);

  Map m;
  m.d_per_lane = kDep;
  m.row_of_d.assign(n_d, -1);
  m.col_of_d.assign(n_d, -1);
  m.row_of = ClassifyByLitSet(a_lit);
  const std::vector<int> col_class = ClassifyByLitSet(b_lit);
  ReportClasses("A", m.row_of);
  ReportClasses("B", col_class);
  m.col_of.assign(kSlots, -1);

  std::vector<int> live_a;
  std::vector<int> live_b;
  for (int q = 0; q < kSlots; ++q) {
    if (m.row_of[q] >= 0) live_a.push_back(q);
  }
  for (int p = 0; p < kSlots; ++p) {
    if (col_class[p] >= 0) live_b.push_back(p);
  }
  std::printf("live slots: A %zu, B %zu\n", live_a.size(), live_b.size());

  // 2. Columns are a labelling of the D elements: every A row class lights one
  // element per column, so the ascending order of a row's lit set numbers the
  // columns, and all 16 rows must agree on that numbering.
  int n_rows = 0;
  int n_cols = 0;
  for (int q = 0; q < kSlots; ++q) n_rows = std::max(n_rows, m.row_of[q] + 1);
  std::vector<std::vector<int>> row_lit(kSlots);
  for (int q : live_a) row_lit[m.row_of[q]] = a_lit[q];
  std::vector<int> d_col(n_d, -1);
  int col_conflicts = 0;
  for (int r = 0; r < n_rows; ++r) {
    std::vector<int> lit = row_lit[r];
    std::sort(lit.begin(), lit.end());
    if (static_cast<int>(lit.size()) != kSide) {
      ++m.conflicts;
      continue;
    }
    for (int c = 0; c < static_cast<int>(lit.size()); ++c) {
      const int prior = d_col[lit[c]];
      if (prior < 0) {
        d_col[lit[c]] = c;
      } else if (prior != c) {
        ++col_conflicts;
      }
    }
  }

  // 2b. A B class's lit elements all belong to its column, which is a second,
  // independent read of the same numbering.
  for (int p : live_b) {
    int col = -1;
    for (int e : b_lit[p]) {
      const int cand = d_col[e];
      if (cand < 0) continue;
      if (col < 0) {
        col = cand;
      } else if (col != cand) {
        ++col_conflicts;
      }
    }
    m.col_of[p] = col;
  }

  // 3. Pairwise one-hot: a (A slot, B slot) pair lights one D element iff the
  // two slots share k, which yields the D element's (row, column).
  const std::vector<std::uint32_t> pairs = dev.Pairs<kF16Out>(live_a, live_b);
  const int n_b = static_cast<int>(live_b.size());
  std::vector<std::set<std::pair<int, int>>> d_rc(n_d);
  for (std::size_t i = 0; i < live_a.size(); ++i) {
    const int q = live_a[i];
    for (int j = 0; j < n_b; ++j) {
      const std::vector<int> lit =
          LitElements(pairs, static_cast<int>(j * live_a.size() + i), kDep);
      if (lit.size() == 1) {
        d_rc[lit[0]].insert({m.row_of[q], m.col_of[live_b[j]]});
      } else if (!lit.empty()) {
        ++m.conflicts;
      }
    }
  }

  // 4. D rows: the row of the A slot that feeds each element.
  for (int s = 0; s < n_d; ++s) {
    for (const auto& [row, col] : d_rc[s]) {
      if (row < 0 || d_col[s] != col) continue;
      if (m.row_of_d[s] < 0) {
        m.row_of_d[s] = row;
      } else if (m.row_of_d[s] != row) {
        ++m.conflicts;
      }
    }
    m.col_of_d[s] = d_col[s];
    if (m.row_of_d[s] < 0 || m.col_of_d[s] < 0) ++m.missing;
  }

  // 5. k: label each slot's k by its element index inside the lane, then prove
  // the labelling -- every (A slot, B slot) pair that lights a D element must
  // have equal element indices, and every pair that does not must differ.
  for (int p = 0; p < kSlots; ++p) n_cols = std::max(n_cols, m.col_of[p] + 1);
  m.k_of_a.assign(kSlots, -1);
  m.k_of_b.assign(kSlots, -1);
  for (int q = 0; q < kSlots; ++q) {
    m.k_of_a[q] = m.row_of[q] < 0 ? -1 : q % kHalfPerLane;
  }
  for (int p = 0; p < kSlots; ++p) {
    m.k_of_b[p] = m.col_of[p] < 0 ? -1 : p % kHalfPerLane;
  }
  // Every (row, column, k) triple: pick the A slot with that row and element
  // index, the B slot with that column and element index, and require the pair to
  // light exactly the D element the map assigns to (row, column). A pair whose
  // slots are not on the same k must light nothing.
  // Each (row, k) and (column, k) can have several slots (the operands split the
  // 16 row halves over two lane groups), so this walks every slot of the class.
  std::vector<std::vector<int>> a_slots_of(kSide * kSide);
  std::vector<std::vector<int>> b_slots_of(kSide * kSide);
  for (int q : live_a) a_slots_of[m.row_of[q] * kSide + q % kHalfPerLane].push_back(q);
  for (int p : live_b) b_slots_of[m.col_of[p] * kSide + p % kHalfPerLane].push_back(p);
  const auto pair_index = [&](int q, int p) {
    const auto ai = std::find(live_a.begin(), live_a.end(), q);
    const auto bi = std::find(live_b.begin(), live_b.end(), p);
    return static_cast<int>((bi - live_b.begin()) * live_a.size() +
                            (ai - live_a.begin()));
  };
  for (int r = 0; r < kSide; ++r) {
    for (int c = 0; c < kSide; ++c) {
      int want = -1;
      for (int e = 0; e < n_d; ++e) {
        if (m.row_of_d[e] == r && m.col_of_d[e] == c) want = e;
      }
      for (int k = 0; k < kSide; ++k) {
        int hits = 0;
        int wrong = 0;
        for (int q : a_slots_of[r * kSide + k]) {
          for (int p : b_slots_of[c * kSide + k]) {
            const std::vector<int> lit =
                LitElements(pairs, pair_index(q, p), kDep);
            if (lit.size() == 1 && lit[0] == want) {
              ++hits;
            } else if (!lit.empty()) {
              ++wrong;
            }
          }
        }
        if (hits == 0 || wrong != 0) ++m.k_conflicts;
      }
    }
  }

  std::printf("rows=%d columns=%d; %d lit-set conflicts, %d column conflicts, "
              "%d unmapped D readouts, %d k conflicts\n", n_rows, n_cols,
              m.conflicts, col_conflicts, m.missing, m.k_conflicts);

  if (verbose) {
    for (int r = 0; r < n_rows; ++r) {
      std::printf("  A row %2d:", r);
      for (int q : live_a) {
        if (m.row_of[q] != r) continue;
        std::printf(" k%d=%d.%d", m.k_of_a[q], q / kHalfPerLane,
                    q % kHalfPerLane);
      }
      std::printf("\n");
    }
    for (int c = 0; c < n_cols; ++c) {
      std::printf("  B col %2d:", c);
      for (int p : live_b) {
        if (m.col_of[p] != c) continue;
        std::printf(" k%d=%d.%d", m.k_of_b[p], p / kHalfPerLane,
                    p % kHalfPerLane);
      }
      std::printf("\n");
    }
    for (int r = 0; r < kSide; ++r) {
      std::printf("  D row %2d:", r);
      for (int c = 0; c < kSide; ++c) {
        for (int s = 0; s < n_d; ++s) {
          if (m.row_of_d[s] == r && m.col_of_d[s] == c) {
            std::printf(" %d.%d", s / kDep, s % kDep);
          }
        }
      }
      std::printf("\n");
    }
  }
  return m;
}

// The map in closed form -- this is exactly what src/hip/wmma_f16.hip documents.
// A row r lives in lane 2r (r < 8) or 2r + 1 (r >= 8); B column c owns lane c (for
// D rows 0-7) and lane c + 16 (for D rows 8-15); D (lane L, dword d) is row
// d + 8*(L/16), column L%16.
int LaneOfRow(int r) { return r < 8 ? 2 * r : 2 * r + 1; }
int SlotOfA(int r, int k) { return LaneOfRow(r) * kHalfPerLane + k; }
int SlotOfB(int c, int k, int row_half) {
  return (c + kSide * row_half) * kHalfPerLane + k;
}
int SlotOfD(int r, int c) { return (c + kSide * (r / 8)) * kDPerLane + r % 8; }

/// Pack a 16x16 A tile (row-major [r][k]) by the closed-form map.
std::vector<_Float16> PackA(const Map&, const _Float16 a[kSide][kSide]) {
  std::vector<_Float16> out(kSlots, static_cast<_Float16>(0.0f));
  for (int r = 0; r < kSide; ++r) {
    for (int k = 0; k < kSide; ++k) out[SlotOfA(r, k)] = a[r][k];
  }
  return out;
}

/// Pack a 16x16 B tile ([k][column]) by the closed-form map: the low row half goes
/// to lane c, the high row half to lane c + 16, and the halves carry the same k.
std::vector<_Float16> PackB(const Map&, const _Float16 b[kSide][kSide]) {
  std::vector<_Float16> out(kSlots, static_cast<_Float16>(0.0f));
  for (int c = 0; c < kSide; ++c) {
    for (int k = 0; k < kSide; ++k) {
      for (int half = 0; half < 2; ++half) {
        out[SlotOfB(c, k, half)] = b[k][c];
      }
    }
  }
  return out;
}

/// Does the measured map equal the closed form above?
int CrossCheckClosedForm(const Map& m, const char* label) {
  int diffs = 0;
  for (int r = 0; r < kSide; ++r) {
    for (int k = 0; k < kSide; ++k) {
      const int q = SlotOfA(r, k);
      if (m.row_of[q] != r || m.k_of_a[q] != k) ++diffs;
    }
  }
  for (int c = 0; c < kSide; ++c) {
    for (int k = 0; k < kSide; ++k) {
      for (int half = 0; half < 2; ++half) {
        const int p = SlotOfB(c, k, half);
        if (m.col_of[p] != c || m.k_of_b[p] != k) ++diffs;
      }
    }
  }
  for (int r = 0; r < kSide; ++r) {
    for (int c = 0; c < kSide; ++c) {
      const int s = m.d_per_lane == kDPerLane
                        ? SlotOfD(r, c)
                        : (c + kSide * (r / 8)) * 16 + 2 * (r % 8);
      if (m.row_of_d[s] != r || m.col_of_d[s] != c) ++diffs;
    }
  }
  // Dead operand slots: everything the closed form does not name.
  std::vector<int> named(kSlots, 0);
  for (int r = 0; r < kSide; ++r) {
    for (int k = 0; k < kSide; ++k) {
      named[SlotOfA(r, k)] = 1;
      named[SlotOfB(r, k, 0)] = 1;
      named[SlotOfB(r, k, 1)] = 1;
    }
  }
  for (int q = 0; q < kSlots; ++q) {
    if (m.row_of[q] >= 0 && !named[q]) ++diffs;
  }
  std::printf("%s: closed-form map vs measured, %d differing entries\n", label,
              diffs);
  return diffs;
}

struct Validation {
  double all_ones_min = 0.0;
  double all_ones_max = 0.0;
  double max_abs_err = 0.0;
  double max_rel_err = 0.0;
  int mismatched = 0;
  bool pass = false;
};

/// All-ones and random-tile checks against a scalar reference.
template <bool kF16Out>
Validation Validate(Device& dev, const Map& m) {
  Validation v;
  _Float16 ones[kSide][kSide];
  for (int r = 0; r < kSide; ++r) {
    for (int k = 0; k < kSide; ++k) ones[r][k] = static_cast<_Float16>(1.0f);
  }
  const std::vector<double> d = dev.Tile<kF16Out>(PackA(m, ones), PackB(m, ones));
  // Only the mapped readouts carry D; the f16-out form leaves half the accumulator
  // register per lane dead (measured).
  bool first = true;
  for (int s = 0; s < static_cast<int>(d.size()); ++s) {
    if (m.row_of_d[s] < 0) continue;
    if (first) {
      v.all_ones_min = d[s];
      v.all_ones_max = d[s];
      first = false;
    }
    v.all_ones_min = std::min(v.all_ones_min, d[s]);
    v.all_ones_max = std::max(v.all_ones_max, d[s]);
  }

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  _Float16 a[kSide][kSide];
  _Float16 b[kSide][kSide];
  for (int r = 0; r < kSide; ++r) {
    for (int k = 0; k < kSide; ++k) {
      a[r][k] = static_cast<_Float16>(dist(rng));
      b[r][k] = static_cast<_Float16>(dist(rng));
    }
  }
  // The f32-out form accumulates in fp32 and the products of two fp16 values are
  // exact, so it must reproduce a double-precision reference to fp32 rounding.
  // The f16-out form accumulates in fp16, so a 16-deep dot lands within a few
  // fp16 ULP of the exact value -- recorded, not a layout error.
  constexpr double kTolerance = kF16Out ? 2e-3 : 1e-6;
  const std::vector<double> got = dev.Tile<kF16Out>(PackA(m, a), PackB(m, b));
  const int n_d = static_cast<int>(got.size());
  double scale = 0.0;
  for (int r = 0; r < kSide; ++r) {
    for (int c = 0; c < kSide; ++c) {
      double ref = 0.0;
      for (int k = 0; k < kSide; ++k) {
        ref += static_cast<double>(a[r][k]) * static_cast<double>(b[k][c]);
      }
      scale = std::max(scale, std::fabs(ref));
      int readouts = 0;
      for (int s = 0; s < n_d; ++s) {
        // The f32-out form puts D at (lane, dword) = SlotOfD. The f16-out form
        // has 16 readouts per lane and keeps D in the even halves only (measured),
        // so its index is lane*16 + 2*(r % 8).
        const int f16_pos = (c + kSide * (r / 8)) * 16 + 2 * (r % 8);
        if (s != (kF16Out ? f16_pos : SlotOfD(r, c))) continue;
        ++readouts;
        const double err = std::fabs(got[s] - ref);
        v.max_abs_err = std::max(v.max_abs_err, err);
        v.max_rel_err =
            std::max(v.max_rel_err, err / std::max(1.0, std::fabs(ref)));
        if (err > kTolerance * std::max(1.0, std::fabs(ref))) ++v.mismatched;
      }
      if (readouts == 0) ++v.mismatched;
    }
  }
  // Header check: the same random tile through src/hip/wmma_f16.hip's staging,
  // mma wrapper and D order, which must reproduce the tile kernel exactly. The
  // header ships the f32-out form only, so this runs once.
  int header_diffs = 0;
  if constexpr (!kF16Out) {
    _Float16* dev_a = nullptr;
    _Float16* dev_b = nullptr;
    float* dev_out = nullptr;
    Check(hipMalloc(&dev_a, kSide * kSide * sizeof(_Float16)), "malloc header a");
    Check(hipMalloc(&dev_b, kSide * kSide * sizeof(_Float16)), "malloc header b");
    Check(hipMalloc(&dev_out, wmma_f16::kOutFloats * sizeof(float)), "malloc header d");
    Check(hipMemcpy(dev_a, a, kSide * kSide * sizeof(_Float16),
                    hipMemcpyHostToDevice),
          "copy header a");
    Check(hipMemcpy(dev_b, b, kSide * kSide * sizeof(_Float16),
                    hipMemcpyHostToDevice),
          "copy header b");
    HeaderTileKernel<<<1, kLanes>>>(dev_a, kSide, dev_b, kSide, dev_out);
    Check(hipGetLastError(), "launch header tile");
    Check(hipDeviceSynchronize(), "sync header tile");
    std::vector<float> out(wmma_f16::kOutFloats);
    Check(hipMemcpy(out.data(), dev_out, wmma_f16::kOutFloats * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy header d");
    for (int r = 0; r < kSide; ++r) {
      for (int c = 0; c < kSide; ++c) {
        // 16 half of A and B are packed into the vectors the header documents, so
        // the D order is the only thing left to compare.
        const int want = wmma_f16::DIndex(r, c);
        if (std::fabs(static_cast<double>(out[want]) - got[SlotOfD(r, c)]) > 0.0) {
          ++header_diffs;
        }
      }
    }
    hipFree(dev_a);
    hipFree(dev_b);
    hipFree(dev_out);
  }
  if constexpr (!kF16Out) {
    std::printf("header staging/mma/D order vs tile kernel: %d differing "
                "elements\n", header_diffs);
  }
  v.pass = header_diffs == 0 && v.all_ones_min == 16.0 && v.all_ones_max == 16.0 &&
           v.max_rel_err <= kTolerance && v.mismatched == 0;
  std::printf("all-ones D = %.1f .. %.1f (expect 16.0); random tile: max |err| "
              "= %.3g (%.3g relative, |ref| <= %.2f), %d mismatched\n",
              v.all_ones_min, v.all_ones_max, v.max_abs_err, v.max_rel_err,
              scale, v.mismatched);
  return v;
}

/// MMA throughput from LDS in TFLOP/s, median of `kRuns` timed runs.
template <int kKind>
double BenchThroughput(Device& dev, const char* label) {
  constexpr int kBlocks = 40 * 64;  // 64 warps per CU worth of blocks
  constexpr long kIters = 4096;
  constexpr int kMmasPerIter = 4;   // four independent accumulators
  _Float16 host[2 * kSlots];
  for (int s = 0; s < 2 * kSlots; ++s) {
    // Small identical values so both the f16 and the iu8 path stay in range.
    host[s] = static_cast<_Float16>(kKind == 2 ? 1.0f : 0.01f);
  }
  Check(hipMemcpy(dev.bench, host, sizeof(host), hipMemcpyHostToDevice),
        "copy bench");
  const size_t smem = 2 * 8 * kSlots * sizeof(_Float16);
  Check(hipFuncSetAttribute((const void*)BenchKernel<kKind>,
                            hipFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(smem)),
        "smem attr");
  std::vector<double> tf;
  float* out = dev.dummy;
  for (int run = 0; run < 3; ++run) {
    BenchKernel<kKind><<<kBlocks, kLanes, smem>>>((const _Float16*)dev.bench, kIters, out);
    Check(hipGetLastError(), "launch bench");
    hipEvent_t start;
    hipEvent_t stop;
    Check(hipEventCreate(&start), "event");
    Check(hipEventCreate(&stop), "event");
    Check(hipEventRecord(start), "record");
    BenchKernel<kKind><<<kBlocks, kLanes, smem>>>((const _Float16*)dev.bench, kIters, out);
    Check(hipGetLastError(), "launch bench timed");
    Check(hipEventRecord(stop), "record");
    Check(hipEventSynchronize(stop), "sync");
    float ms = 0.0f;
    Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
    hipEventDestroy(start);
    hipEventDestroy(stop);
    const double flops = static_cast<double>(kBlocks) * kIters * kMmasPerIter *
                         kMmaFlops;
    tf.push_back(flops / (ms * 1e-3) / 1e12);
  }
  std::sort(tf.begin(), tf.end());
  std::printf("%s: %.2f TFLOP/s (runs %.2f / %.2f / %.2f)\n", label, tf[1],
              tf[0], tf[1], tf[2]);
  return tf[1];
}

}  // namespace

int main() {
  Device dev(kSlots * kSlots);
  std::printf("== gfx11 wave32 fp16 WMMA fragment layout ==\n");
  std::printf("operand space: %d lanes x %d half; D: %d lanes x %d accumulators "
              "(%d values)\n", kLanes, kHalfPerLane, kLanes, kDPerLane, kDElems);

  const Map m32 = Extract<false>(dev, "v_wmma_f32_16x16x16_f16", true);
  const int form32 = CrossCheckClosedForm(m32, "v_wmma_f32_16x16x16_f16");
  const Validation v32 = Validate<false>(dev, m32);

  const Map m16 = Extract<true>(dev, "v_wmma_f16_16x16x16_f16", true);
  const int form16 = CrossCheckClosedForm(m16, "v_wmma_f16_16x16x16_f16");
  const Validation v16 = Validate<true>(dev, m16);

  int operand_diffs = 0;
  for (int s = 0; s < kSlots; ++s) {
    if (m32.row_of[s] != m16.row_of[s]) ++operand_diffs;
    if (m32.k_of_a[s] != m16.k_of_a[s]) ++operand_diffs;
    if (m32.col_of[s] != m16.col_of[s]) ++operand_diffs;
    if (m32.k_of_b[s] != m16.k_of_b[s]) ++operand_diffs;
  }
  // The f16-out accumulator has 16 readouts per lane for 256 values; check which
  // of them carry D and whether that is the f32-out (lane, dword) map.
  int d_diffs = 0;
  int d_match = 0;
  for (int r = 0; r < kSide; ++r) {
    for (int c = 0; c < kSide; ++c) {
      int lane32 = -1;
      int h32 = -1;
      int lane16 = -1;
      int h16 = -1;
      for (int s = 0; s < static_cast<int>(m32.row_of_d.size()); ++s) {
        if (m32.row_of_d[s] == r && m32.col_of_d[s] == c) {
          lane32 = s / m32.d_per_lane;
          h32 = s % m32.d_per_lane;
        }
      }
      for (int s = 0; s < static_cast<int>(m16.row_of_d.size()); ++s) {
        if (m16.row_of_d[s] == r && m16.col_of_d[s] == c) {
          lane16 = s / m16.d_per_lane;
          h16 = s % m16.d_per_lane;
        }
      }
      if (lane16 == lane32 && h16 == h32) {
        ++d_match;
      } else {
        ++d_diffs;
      }
    }
  }
  std::printf("f16-out vs f32-out: %d differing operand entries; %d of %d D "
              "elements on the same (lane, readout) as the f32-out form, %d "
              "different\n", operand_diffs, d_match, kDElems, d_diffs);

  std::printf("\n== throughput (16x16x16, from LDS, 4 independent accumulators) "
              "==\n");
  BenchThroughput<0>(dev, "f16 in / f32 out");
  BenchThroughput<1>(dev, "f16 in / f16 out");
  BenchThroughput<2>(dev, "iu8 in / i32 out");

  const bool pass = v32.pass && v16.pass && form32 == 0 && form16 == 0;
  std::printf("\nprobe: %s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
