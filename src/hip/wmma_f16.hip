// Tiled fp16 matrix-core primitives: the measured gfx1151 wave32
// v_wmma_f32_16x16x16_f16 fragment map, the mma wrapper and the LDS tile staging
// an MLA or KDA tile will share.
//
// Header-only and currently unwired: nothing includes it yet, so adding it cannot
// change decode or prefill. The consumer keeps its own fp32 accumulators and only
// the 16x16x16 fp16 multiply itself runs on the matrix cores. Include it at file
// scope, like the benches do: it pulls in <hip/hip_runtime.h> itself.
//
// gfx1151 wave32 v_wmma_f32_16x16x16_f16. The map below is measured by
// tools/wmma_f16_layout_probe.hip -- it is not the wave64 map and not the iu8
// operand map, so do not re-guess it:
//
//   A (activations, 16 rows x 16 k). The operand register is 8 dwords = 16 half
//     per lane, so the operand space holds 512 half for a 256-value matrix and
//     half of it is dead. Row r < 8 lives in lane 2r, row r >= 8 in lane 2r + 1,
//     and that lane's halves 0..15 are k 0..15. The dead lanes are the odd lanes
//     below 16 and the even lanes from 16 up.
//   B (weights, 16 k x 16 columns). All 32 lanes are live, each with 16 halves, so
//     the 512 slots carry the 256 words twice -- not as replication but split by
//     row half: lane c feeds D rows 0..7 of column c, lane c + 16 feeds D rows
//     8..15 of the same column, and both index k by their halves 0..15. A
//     column's two lanes must carry the same 16 k values.
//   D (fp32 accumulator, 8 floats per lane): (lane L, float f) is
//     row f + 8*(L/16), column L % 16 -- the iu8 mma's D map, so a 16x16 output
//     tile needs no repacking when a kernel alternates the two instructions.
//
// Exactness: the product of two fp16 values is exact in fp32, so a 16-deep dot
// reproduces a double-precision reference to <= 4e-7 absolute (measured on a
// random tile) and all-ones gives exactly 16.0. v_wmma_f16_16x16x16_f16 also
// encodes and executes here, but it accumulates in fp16 (~2e-3 absolute on the
// same tile), keeps D in the even halves of a v16f16 accumulator, and runs slower
// (30.8 vs 44.5 TFLOP/s from LDS; MmaIu8 measures 45.8). Use the f32-out form.
//
// The mma is 16 deep in K exactly, so a GEMM walks K in 16-wide steps, staging one
// 16x16 fp16 tile per step and folding each D into fp32 accumulators with a
// vector add.
#ifndef LING3_WMMA_F16_HIP_
#define LING3_WMMA_F16_HIP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

namespace gufo::ext::ling3_air::hip {
namespace wmma_f16 {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

constexpr int kLanes = 32;
constexpr int kHalfPerLane = 16;  // v16f16 operand = 8 dwords
constexpr int kSide = 16;         // rows, columns and k of one mma
constexpr int kDFloats = 8;       // fp32 accumulator floats per lane
constexpr int kFragmentHalves = kLanes * kHalfPerLane;  // 512 half per operand
constexpr int kOutFloats = kLanes * kDFloats;           // 256 = 16 x 16

/// True for the 16 lanes whose halves are A data (see the map above).
__device__ __host__ __forceinline__ constexpr bool AActive(int lane) {
  return lane % 2 == 0 ? lane < kSide : lane >= kSide + 1;
}

/// A row owned by `lane`; only meaningful when AActive(lane).
__device__ __host__ __forceinline__ constexpr int ARow(int lane) {
  return lane % 2 == 0 ? lane / 2 : (lane - 1) / 2;
}

/// Column owned by `lane` in the low row half, or its row-8 partner above.
__device__ __host__ __forceinline__ constexpr int BColumn(int lane) {
  return lane % kSide;
}

/// 0 for the lane group feeding D rows 0..7, 1 for rows 8..15.
__device__ __host__ __forceinline__ constexpr int BRowHalf(int lane) {
  return lane / kSide;
}

/// Fragment half index of the A slot (row `r`, k `k`).
__device__ __host__ __forceinline__ constexpr int ASlot(int r, int k) {
  return (r < 8 ? 2 * r : 2 * r + 1) * kHalfPerLane + k;
}

/// Fragment half index of the B slot (column `c`, k `k`, D row half `row_half`).
__device__ __host__ __forceinline__ constexpr int BSlot(int c, int k,
                                                        int row_half) {
  return (c + kSide * row_half) * kHalfPerLane + k;
}

/// Accumulator float index of output element (row `r`, column `c`).
__device__ __host__ __forceinline__ constexpr int DIndex(int r, int c) {
  return (c + kSide * (r / 8)) * kDFloats + r % 8;
}

/// One 16x16x16 fp16 matrix multiply into an fp32 accumulator: `a` and `b` are
/// this lane's operand registers, `c` its 8 accumulator floats.
__device__ __forceinline__ v8f MmaF16(const v16h& a, const v16h& b,
                                     const v8f& c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

/// Write the 16x16 fp16 `tile` (row-major, `stride` halves per row) into the
/// caller's own slots of an A fragment in LDS: every lane writes its 16 halves,
/// which is one 32-byte store, and dead lanes write zeros so the fragment can be
/// reused without clearing it.
__device__ __forceinline__ void StoreAFragment(const _Float16* tile, int stride,
                                               _Float16* fragment, int lane) {
  const bool active = AActive(lane);
  const int row = ARow(lane);
  for (int k = 0; k < kHalfPerLane; ++k) {
    fragment[lane * kHalfPerLane + k] =
        active ? tile[row * stride + k] : static_cast<_Float16>(0.0f);
  }
}

/// Write the 16x16 fp16 `tile` (k-major: `tile[k][column]`, `stride` halves per
/// row) into the caller's own slots of a B fragment in LDS. Both row halves get
/// the same k values, which is the invariant the hardware relies on.
__device__ __forceinline__ void StoreBFragment(const _Float16* tile, int stride,
                                               _Float16* fragment, int lane) {
  const int column = BColumn(lane);
  for (int k = 0; k < kHalfPerLane; ++k) {
    fragment[lane * kHalfPerLane + k] = tile[k * stride + column];
  }
}

/// This lane's operand register out of a fragment laid out as above: one 32-byte
/// LDS load, or two dwordx4 loads.
__device__ __forceinline__ v16h LoadFragment(const _Float16* fragment, int lane) {
  v16h v;
  std::memcpy(&v, fragment + lane * kHalfPerLane, sizeof(v));
  return v;
}

}  // namespace wmma_f16
}  // namespace gufo::ext::ling3_air::hip

#endif  // LING3_WMMA_F16_HIP_
