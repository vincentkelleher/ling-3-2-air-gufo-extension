// Tiled int8 matrix-core primitives: the measured gfx1151 wave32 IU8 fragment
// map and the LDS weight-tile staging both tiled GEMMs share.
//
// Included by src/hip/kernels.hip and by tools/gemm_bench.hip, so the bench
// compiles the engine's primitives rather than a copy. The includer must have
// defined the GGUF block layouts (BlockQ4K/Q5K/Q6K, BlockQ8_0) first -- this
// header only unpacks them into the tile.
//
// gfx1151 wave32 v_wmma_i32_16x16x16_iu8. The fragment map below is measured by
// tools/wmma_iu8_layout_probe.hip -- it is not the wave64 map, not the f16 map
// and not llama.cpp's RDNA3 tile, so do not re-guess it:
//   A (activations, signed): 16 rows x 16 k. Row r lives in lane 2r for r < 8 and
//     lane 2r + 1 for r >= 8, and that lane's 16 bytes are k 0..15. The other 16
//     lanes of the operand space are dead.
//   B (weight codes, signed): 16 columns x 16 k. Column c lives in lanes c and
//     c + 16 (2x replication, which is why 512 operand bytes carry a 256-value
//     matrix), 16 bytes = k 0..15.
//   D: (lane L, dword d) = row d + 8*(L/16), column L%16; 8 int32 per lane.
//   neg_a / neg_b select each operand's *signedness* (both true = signed x
//     signed); they are not negations.
//
// The mma is 16 deep in K, which is exactly one Q6_K group, so Q6_K needs one
// mma and one float fold per group. Q6_K codes are centred at 32 while staging
// (a per-byte -32 with no borrow, see Centre32), which cancels the engine dot's
// -32*sum(q) term; Q4_K keeps uncentred codes and pays its dmin*m*sum(q) term
// with a per-group activation sum read.
// ---------------------------------------------------------------------------
// Tiled WMMA iu8 expert GEMM (LING3_WMMA_MOE, tools/expert_gemm_bench.hip).
//
// gfx1151 wave32 v_wmma_i32_16x16x16_iu8. The fragment map below is measured by
// tools/wmma_iu8_layout_probe.hip -- it is not the wave64 map, not the f16 map
// and not llama.cpp's RDNA3 tile, so do not re-guess it:
//   A (activations, signed): 16 rows x 16 k. Row r lives in lane 2r for r < 8 and
//     lane 2r + 1 for r >= 8, and that lane's 16 bytes are k 0..15. The other 16
//     lanes of the operand space are dead.
//   B (weight codes, signed): 16 columns x 16 k. Column c lives in lanes c and
//     c + 16 (2x replication, which is why 512 operand bytes carry a 256-value
//     matrix), 16 bytes = k 0..15.
//   D: (lane L, dword d) = row d + 8*(L/16), column L%16; 8 int32 per lane.
//   neg_a / neg_b select each operand's *signedness* (both true = signed x
//     signed); they are not negations.
//
// The mma is 16 deep in K, which is exactly one Q6_K group, so Q6_K needs one
// mma and one float fold per group. Q6_K codes are centred at 32 while staging
// (a per-byte -32 with no borrow, see Centre32), which cancels the engine dot's
// -32*sum(q) term; Q4_K keeps uncentred codes and pays its dmin*m*sum(q) term
// with a per-group activation sum read.
// ---------------------------------------------------------------------------
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8i MmaIu8(const uint4& a, const uint4& b,
                                      const v8i& c) {
  v4i av;
  v4i bv;
  std::memcpy(&av, &a, sizeof(av));
  std::memcpy(&bv, &b, sizeof(bv));
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av, true, bv, c, false);
}

constexpr int kWmmaWarps = 4;
constexpr int kWmmaThreads = kWmmaWarps * 32;
constexpr int kWmmaColumns = kWmmaWarps * 16;  // output columns per block
constexpr int kTileRows = 16;                  // activation rows per mma tile
constexpr int kTileDwords = 64;  // one 256-code block of one weight row

/// LDS dword index of dword d (0..63, holding codes 4d..4d+3) of tile row n. The
/// swizzle permutes whole 16-byte quads, so the 16 lanes reading the same quad of
/// 16 different rows spread over the banks while a lane's uint4 load stays
/// contiguous (a XOR by a multiple of 4).
__device__ __forceinline__ int Swzl(int n, int d) {
  return n * kTileDwords + 4 * ((d >> 2) ^ (n & 7)) + (d & 3);
}

/// Per-byte subtraction of 32 from 6-bit Q6_K codes: x + 0x60 per byte cannot
/// carry out of a byte (codes <= 63), and the final XOR of the top bit turns
/// code + 96 into code - 32 in two's complement.
__device__ __forceinline__ std::uint32_t Centre32(std::uint32_t codes) {
  return (codes + 0x60606060u) ^ 0x80808080u;
}

/// GGUF K-quant blocks are 144/210 bytes and a Q6_K row is a multiple of 210, so
/// a block's fields are only guaranteed 2-byte aligned: every read below is a
/// plain 4-byte global load through a byte pointer (memcpy form, so no alignment
/// assumption), which the ISA serves for any address.
__device__ __forceinline__ std::uint32_t LoadU32(const std::uint8_t* p) {
  std::uint32_t value = 0;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

/// Dequantise `part` (0 or 1) of the half `a` (0 or 1) of one 256-code weight
/// block into tile row `row`: 16 of the half's 32 dwords, so two threads can
/// share a row-half and a wider block keeps its staging time flat.
template <int QT>
__device__ __forceinline__ void StageTilePart(const std::uint8_t* block,
                                              std::uint32_t* tile, int row, int a,
                                              int part) {
  if constexpr (QT == kQ4K || QT == kQ5K) {
    // Q5_K shares Q4_K's 4-bit `qs` layout and its 12-byte scale array; it adds a
    // fifth bit per code in `qh`, where byte `index % 32` holds bit
    // `index / 32` of each code. Tile dword d therefore takes its high bits from
    // `qh[4*(d%8) .. +3]` at bit `d/8` (one bit per byte, so the shift keeps each
    // bit inside its own byte), which is `16` per byte where the bit is set.
    const std::uint8_t* packed =
        (QT == kQ4K ? reinterpret_cast<const BlockQ4K*>(block)->qs
                    : reinterpret_cast<const BlockQ5K*>(block)->qs) +
        64 * a;
    const std::uint8_t* qh =
        QT == kQ5K ? reinterpret_cast<const BlockQ5K*>(block)->qh : nullptr;
    const int p = 2 * a + part;              // Q4_K group pair
#pragma unroll
    for (int i = 0; i < 8; ++i) {            // qs dwords of group pair p
      const std::uint32_t word = LoadU32(packed + 4 * (8 * part + i));
      const int d = 16 * p + i;
      std::uint32_t high_lo = 0;
      std::uint32_t high_hi = 0;
      if constexpr (QT == kQ5K) {
        const std::uint32_t bits = LoadU32(qh + 4 * (i & 7));
        high_lo = ((bits >> (2 * p)) & 0x01010101u) << 4;
        high_hi = ((bits >> (2 * p + 1)) & 0x01010101u) << 4;
      }
      tile[Swzl(row, d)] = (word & 0x0F0F0F0Fu) | high_lo;
      tile[Swzl(row, d + 8)] = ((word >> 4) & 0x0F0F0F0Fu) | high_hi;
    }
  } else if constexpr (QT == kQ8_0) {
    // Q8_0 codes are already int8: no unpack, just the copy into the swizzled
    // tile. The 256 codes are 8 Q8_0 blocks of 32, so the lane's half is blocks
    // 4a..4a+3 and tile dword 32a + 8*bi + i holds codes 128a + 32bi + 4i.
    const std::uint8_t* qs = block;
#pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
      const std::uint8_t* codes = qs + 34 * (4 * a + 2 * part + bi) + 2;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        tile[Swzl(row, 32 * a + 8 * (2 * part + bi) + i)] = LoadU32(codes + 4 * i);
      }
    }
  } else {
    const auto* blocks = reinterpret_cast<const BlockQ6K*>(block);
    const std::uint8_t* ql = blocks->ql + 64 * a;
    const std::uint8_t* qh = blocks->qh + 32 * a;
    // A part owns two of the four 64-code quarters `s`; both need the whole `ql`
    // half (its low nibble for s%2 == 0, high nibble for s%2 == 1), so the split
    // re-reads those 64 bytes rather than shrinking the load.
    std::uint32_t qlw[16];
    std::uint32_t qhw[8];
#pragma unroll
    for (int i = 0; i < 16; ++i) qlw[i] = LoadU32(ql + 4 * i);
#pragma unroll
    for (int i = 0; i < 8; ++i) qhw[i] = LoadU32(qh + 4 * i);
#pragma unroll
    for (int si = 0; si < 2; ++si) {
      const int ql_shift = part * 4;
      const int qh_shift = 4 * part + 2 * si;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const std::uint32_t low = (qlw[si * 8 + j] >> ql_shift) & 0x0F0F0F0Fu;
        const std::uint32_t high = (qhw[j] >> qh_shift) & 0x03030303u;
        const int d = 32 * a + 16 * part + 8 * si + j;
        tile[Swzl(row, d)] = Centre32(low | (high << 4));
      }
    }
  }
}

/// The whole block of one weight row: lane l owns tile row l/2 and half a =
/// l%2 of the K range, i.e. 128 codes = 32 dwords. One thread per (row, half).
template <int QT>
__device__ __forceinline__ void StageTile(const std::uint8_t* block,
                                          std::uint32_t* tile, int row, int a) {
  StageTilePart<QT>(block, tile, row, a, 0);
  StageTilePart<QT>(block, tile, row, a, 1);
}
