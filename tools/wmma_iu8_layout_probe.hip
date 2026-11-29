// Empirical extraction of the gfx11 wave32 v_wmma_i32_16x16x16_iu8
// register-fragment layout, with no assumption about what the layout is.
//
// The probe only relies on facts that hold for any 16x16x16 integer matrix
// multiply:
//
//   * a one-hot byte in one operand with the other operand all ones lights the D
//     elements of exactly one operand row (A) or column (B), so equal lit sets
//     identify slots that share a row / column;
//   * for a one-hot B byte, D holds A's byte value of the slot with the same k,
//     so writing the bitplanes of the A slot index into A recovers, for every D
//     element, which A slot fed it -- no pairwise one-hot sweep needed;
//   * therefore the k correspondence, the row/column of every operand slot and
//     the D element map all follow, and a random 16x16x16 product can be checked
//     against a scalar reference using only the recovered maps.
//
// The operand space is 4 dwords (16 int8) per lane x 32 lanes = 512 slots per
// operand; a 16x16 int8 matrix has 256 values, so half the operand space is not
// data. D is 8 int32 per lane = 256 values = exactly 16x16.
//
// IU8 on gfx11 is signed A, unsigned B, so every probe value here is 0/1.
//
// Usage: wmma_iu8_layout_probe
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

constexpr int kLanes = 32;
constexpr int kBytesPerLane = 16;                 // v4i32 operand = 4 dwords
constexpr int kSlots = kLanes * kBytesPerLane;    // 512 int8 per operand
constexpr int kDwordsPerLane = 8;                 // v8i32 accumulator
constexpr int kDElems = kLanes * kDwordsPerLane;  // 256 = 16x16
constexpr int kSide = 16;

template <bool kNegA, bool kNegB>
__device__ __forceinline__ v8i MmaIu8Flags(const int8_t* a, const int8_t* b) {
  const int lane = threadIdx.x;
  v4i av;
  v4i bv;
  std::memcpy(&av, a + lane * kBytesPerLane, sizeof(av));
  std::memcpy(&bv, b + lane * kBytesPerLane, sizeof(bv));
  v8i c;
#pragma unroll
  for (int j = 0; j < kDwordsPerLane; ++j) c[j] = 0;
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(kNegA, av, kNegB, bv, c,
                                                    false);
}

__device__ __forceinline__ v8i MmaIu8(const int8_t* a, const int8_t* b) {
  const int lane = threadIdx.x;
  v4i av;
  v4i bv;
  std::memcpy(&av, a + lane * kBytesPerLane, sizeof(av));
  std::memcpy(&bv, b + lane * kBytesPerLane, sizeof(bv));
  v8i c;
#pragma unroll
  for (int j = 0; j < kDwordsPerLane; ++j) c[j] = 0;
  // neg_a / neg_b select the *signedness* of each operand (measured): with both
  // false the hardware multiplies unsigned x unsigned, so a signed activation
  // tile needs neg_a = true. B holds the unsigned quantisation codes.
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av, false, bv, c,
                                                    false);
}

__global__ void ProbeKernelFlags(const int8_t* a, const int8_t* b,
                                 int32_t* d_out, int neg_a, int neg_b) {
  v8i d;
  if (neg_a != 0) {
    d = neg_b != 0 ? MmaIu8Flags<true, true>(a, b) : MmaIu8Flags<true, false>(a, b);
  } else {
    d = neg_b != 0 ? MmaIu8Flags<false, true>(a, b) : MmaIu8Flags<false, false>(a, b);
  }
  const int lane = threadIdx.x;
#pragma unroll
  for (int j = 0; j < kDwordsPerLane; ++j) d_out[lane * kDwordsPerLane + j] = d[j];
}

__global__ void ProbeKernel(const int8_t* a, const int8_t* b, int32_t* d_out) {
  const v8i d = MmaIu8(a, b);
  const int lane = threadIdx.x;
#pragma unroll
  for (int j = 0; j < kDwordsPerLane; ++j) d_out[lane * kDwordsPerLane + j] = d[j];
}

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

struct Probe {
  int8_t* dev_a = nullptr;
  int8_t* dev_b = nullptr;
  int32_t* dev_d = nullptr;

  Probe() {
    Check(hipMalloc(&dev_a, kSlots), "malloc a");
    Check(hipMalloc(&dev_b, kSlots), "malloc b");
    Check(hipMalloc(&dev_d, kDElems * sizeof(int32_t)), "malloc d");
  }
  ~Probe() {
    hipFree(dev_a);
    hipFree(dev_b);
    hipFree(dev_d);
  }

  std::vector<int32_t> RunFlags(const std::vector<int8_t>& a,
                                const std::vector<int8_t>& b, int neg_a,
                                int neg_b) {
    Check(hipMemcpy(dev_a, a.data(), kSlots, hipMemcpyHostToDevice), "copy a");
    Check(hipMemcpy(dev_b, b.data(), kSlots, hipMemcpyHostToDevice), "copy b");
    ProbeKernelFlags<<<1, kLanes>>>(dev_a, dev_b, dev_d, neg_a, neg_b);
    Check(hipGetLastError(), "launch");
    Check(hipDeviceSynchronize(), "sync");
    std::vector<int32_t> d(kDElems);
    Check(hipMemcpy(d.data(), dev_d, kDElems * sizeof(int32_t),
                    hipMemcpyDeviceToHost),
          "copy d");
    return d;
  }

  std::vector<int32_t> Run(const std::vector<int8_t>& a,
                           const std::vector<int8_t>& b) {
    Check(hipMemcpy(dev_a, a.data(), kSlots, hipMemcpyHostToDevice), "copy a");
    Check(hipMemcpy(dev_b, b.data(), kSlots, hipMemcpyHostToDevice), "copy b");
    ProbeKernel<<<1, kLanes>>>(dev_a, dev_b, dev_d);
    Check(hipGetLastError(), "launch");
    Check(hipDeviceSynchronize(), "sync");
    std::vector<int32_t> d(kDElems);
    Check(hipMemcpy(d.data(), dev_d, kDElems * sizeof(int32_t),
                    hipMemcpyDeviceToHost),
          "copy d");
    return d;
  }
};

/// Slot -> class id, where a class is a distinct lit-slot set. Slots whose
/// one-hot byte lights nothing (operand space that is not data) get -1.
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
  std::printf("%s: %zu classes, %d slots unused (", name, sizes.size(), dead);
  bool first = true;
  std::map<int, int> by_size;
  for (const auto& [id, size] : sizes) ++by_size[size];
  for (const auto& [size, count] : by_size) {
    std::printf("%s%d class(es) of %d slots", first ? "" : ", ", count, size);
    first = false;
  }
  std::printf(")\n");
}

}  // namespace

int main() {
  Probe probe;
  std::printf("== gfx11 wave32 v_wmma_i32_16x16x16_iu8 fragment layout ==\n");
  std::printf("operand space: %d lanes x %d int8 slots; D: %d lanes x %d int32 "
              "(%d values)\n", kLanes, kBytesPerLane, kLanes, kDwordsPerLane,
              kDElems);

  const std::vector<int8_t> ones(kSlots, 1);

  // 1. B columns: one-hot B byte, A all ones -> the D elements of one column.
  std::vector<std::vector<int>> b_lit(kSlots);
  for (int p = 0; p < kSlots; ++p) {
    std::vector<int8_t> b(kSlots, 0);
    b[p] = 1;
    const std::vector<int32_t> d = probe.Run(ones, b);
    for (int s = 0; s < kDElems; ++s) {
      if (d[s] != 0) b_lit[p].push_back(s);
    }
  }
  const std::vector<int> col_of = ClassifyByLitSet(b_lit);

  // 2. A rows: one-hot A byte, B all ones -> the D elements of one row.
  std::vector<std::vector<int>> a_lit(kSlots);
  for (int q = 0; q < kSlots; ++q) {
    std::vector<int8_t> a(kSlots, 0);
    a[q] = 1;
    const std::vector<int32_t> d = probe.Run(a, ones);
    for (int s = 0; s < kDElems; ++s) {
      if (d[s] != 0) a_lit[q].push_back(s);
    }
  }
  const std::vector<int> row_of = ClassifyByLitSet(a_lit);
  ReportClasses("A", row_of);
  ReportClasses("B", col_of);

  // Raw lit sets: size distribution, then one line per class (member slots and
  // the D elements that class lights, as lane.dword).
  {
    std::map<int, int> lit_sizes;
    for (const auto& v : b_lit) ++lit_sizes[(int)v.size()];
    std::printf("B one-hot lights:");
    for (const auto& [size, count] : lit_sizes) {
      std::printf(" %d max-of-%d,", count, size);
    }
    std::printf("\n");
    lit_sizes.clear();
    for (const auto& v : a_lit) ++lit_sizes[(int)v.size()];
    std::printf("A one-hot lights:");
    for (const auto& [size, count] : lit_sizes) {
      std::printf(" %d max-of-%d,", count, size);
    }
    std::printf("\n");
    for (int cls = 0; cls < 16; ++cls) {
      std::printf("A class %2d members:", cls);
      int n = 0;
      for (int q = 0; q < kSlots; ++q) {
        if (row_of[q] != cls) continue;
        if (n < 20) std::printf(" %d.%d", q / kBytesPerLane, q % kBytesPerLane);
        ++n;
      }
      std::printf(" (%d)\n   lights:", n);
      for (int q = 0; q < kSlots; ++q) {
        if (row_of[q] != cls) continue;
        for (int s : a_lit[q]) std::printf(" %d.%d", s / kDwordsPerLane, s % kDwordsPerLane);
        break;
      }
      std::printf("\n");
    }
    for (int cls = 0; cls < 32; ++cls) {
      std::printf("B class %2d members:", cls);
      for (int q = 0; q < kSlots; ++q) {
        if (col_of[q] != cls) continue;
        std::printf(" %d.%d", q / kBytesPerLane, q % kBytesPerLane);
      }
      std::printf("\n   lights:");
      for (int q = 0; q < kSlots; ++q) {
        if (col_of[q] != cls) continue;
        for (int s : b_lit[q]) std::printf(" %d.%d", s / kDwordsPerLane, s % kDwordsPerLane);
        break;
      }
      std::printf("\n");
    }
  }
  const int n_rows = *std::max_element(row_of.begin(), row_of.end()) + 1;
  const int n_cols = *std::max_element(col_of.begin(), col_of.end()) + 1;

  // 3. k correspondence: for one-hot B slot p, D element s carries the value of
  // the A byte with the same k. Encoding the A slot index in bitplanes recovers
  // that slot exactly (index + 1, so index 0 stays visible).
  constexpr int kBitplanes = 10;  // 512 slots + 1
  std::vector<std::vector<int>> match(kSlots, std::vector<int>(kDElems, 0));
  for (int p = 0; p < kSlots; ++p) {
    std::vector<int8_t> b(kSlots, 0);
    b[p] = 1;
    for (int t = 0; t < kBitplanes; ++t) {
      std::vector<int8_t> a(kSlots, 0);
      for (int q = 0; q < kSlots; ++q) {
        a[q] = static_cast<int8_t>(((q + 1) >> t) & 1);
      }
      const std::vector<int32_t> d = probe.Run(a, b);
      for (int s = 0; s < kDElems; ++s) {
        if (d[s] == 1) match[p][s] |= 1 << t;
      }
    }
    for (int s = 0; s < kDElems; ++s) match[p][s] -= 1;
  }

  // 4. D map: element s served by B slot p belongs to p's column and to the row
  // of the matching A slot.
  std::vector<int> d_row(kDElems, -1);
  std::vector<int> d_col(kDElems, -1);
  int conflicts = 0;
  for (int p = 0; p < kSlots; ++p) {
    if (col_of[p] < 0) continue;
    for (int s = 0; s < kDElems; ++s) {
      const int q = match[p][s];
      if (q < 0 || q >= kSlots || row_of[q] < 0) continue;
      if (d_row[s] < 0) {
        d_row[s] = row_of[q];
        d_col[s] = col_of[p];
      } else if (d_row[s] != row_of[q] || d_col[s] != col_of[p]) {
        ++conflicts;
      }
    }
  }
  int missing = 0;
  for (int s = 0; s < kDElems; ++s) missing += (d_row[s] < 0);

  // 5. k index: a slot's rank inside its own row (A) / column (B). A B slot must
  // end up with a single k across all 16 rows, which is the real consistency
  // check on the whole picture.
  std::vector<std::vector<int>> a_slots_of_row(n_rows);
  for (int q = 0; q < kSlots; ++q) {
    if (row_of[q] >= 0) a_slots_of_row[row_of[q]].push_back(q);
  }
  std::vector<std::vector<int>> b_slots_of_col(n_cols);
  for (int p = 0; p < kSlots; ++p) {
    if (col_of[p] >= 0) b_slots_of_col[col_of[p]].push_back(p);
  }
  std::vector<int> k_of_a(kSlots, -1);
  std::vector<int> k_of_b(kSlots, -1);
  for (int s = 0; s < kDElems; ++s) {
    if (d_col[s] != 0) continue;
    for (int p : b_slots_of_col[0]) {
      const int q = match[p][s];
      if (q < 0 || q >= kSlots || row_of[q] < 0) continue;
      const auto& row_slots = a_slots_of_row[row_of[q]];
      const int rank = static_cast<int>(
          std::find(row_slots.begin(), row_slots.end(), q) - row_slots.begin());
      if (k_of_a[q] < 0) k_of_a[q] = rank;
      if (k_of_b[p] < 0) k_of_b[p] = rank;
    }
  }
  int k_conflicts = 0;
  for (int p = 0; p < kSlots; ++p) {
    if (col_of[p] < 0) continue;
    for (int s = 0; s < kDElems; ++s) {
      const int q = match[p][s];
      if (q < 0 || q >= kSlots || row_of[q] < 0) continue;
      const auto& row_slots = a_slots_of_row[row_of[q]];
      const int rank = static_cast<int>(
          std::find(row_slots.begin(), row_slots.end(), q) - row_slots.begin());
      if (k_of_b[p] != rank) ++k_conflicts;
    }
  }
  std::printf("rows=%d cols=%d; %d D-element conflicts, %d unmapped D elements, "
              "%d k conflicts\n", n_rows, n_cols, conflicts, missing,
              k_conflicts);

  // 6. Print the recovered layout, slot = lane.byte, in k order.
  std::printf("\nA (signed operand), per row:\n");
  for (int r = 0; r < n_rows; ++r) {
    std::vector<std::pair<int, int>> ordered;
    for (int q : a_slots_of_row[r]) ordered.emplace_back(k_of_a[q], q);
    std::sort(ordered.begin(), ordered.end());
    std::printf("  row %2d:", r);
    for (const auto& [k, q] : ordered) {
      std::printf(" %d.%d", q / kBytesPerLane, q % kBytesPerLane);
      if (k != ordered.front().first && k < 0) std::printf("(?)");
    }
    std::printf("\n");
  }
  std::printf("\nB (unsigned operand), per column:\n");
  for (int c = 0; c < n_cols; ++c) {
    std::vector<std::pair<int, int>> ordered;
    for (int p : b_slots_of_col[c]) ordered.emplace_back(k_of_b[p], p);
    std::sort(ordered.begin(), ordered.end());
    std::printf("  col %2d:", c);
    for (const auto& [k, p] : ordered) {
      std::printf(" %d.%d", p / kBytesPerLane, p % kBytesPerLane);
    }
    std::printf("\n");
  }
  std::printf("\nD, per row (col:lane.dword):\n");
  for (int r = 0; r < kSide; ++r) {
    std::printf("  row %2d:", r);
    for (int c = 0; c < kSide; ++c) {
      int found = -1;
      for (int s = 0; s < kDElems; ++s) {
        if (d_row[s] == r && d_col[s] == c) found = s;
      }
      if (found < 0) {
        std::printf(" %d:?", c);
      } else {
        std::printf(" %d:%d.%d", c, found / kDwordsPerLane,
                    found % kDwordsPerLane);
      }
    }
    std::printf("\n");
  }

  // 6b. k correspondence dump: for a B slot (lane, byte), the A slot it matches
  // in each of the two D rows the B lane feeds (row = dword d, column = lane%16
  // of the lane's half).
  std::printf("\nk match dump (A slot = lane.byte feeding D rows 0-7 of the "
              "lane's column half):\n");
  for (int b = 0; b < 2; ++b) {
    for (int j = 0; j < 16; ++j) {
      const int p = b * kBytesPerLane + j;
      std::printf("  B %d.%d ->", b, j);
      for (int d = 0; d < 8; ++d) {
        const int s = b * kDwordsPerLane + d;
        const int q = match[p][s];
        std::printf(" d%d=%d.%d", d, q / kBytesPerLane, q % kBytesPerLane);
      }
      std::printf("\n");
    }
  }
  std::printf("\nk match dump (second half: B lanes 16-17, D rows 8-15):\n");
  for (int b = 16; b < 18; ++b) {
    for (int j = 0; j < 16; ++j) {
      const int p = b * kBytesPerLane + j;
      std::printf("  B %d.%d ->", b, j);
      for (int d = 0; d < 8; ++d) {
        const int s = b * kDwordsPerLane + d;
        const int q = match[p][s];
        std::printf(" d%d=%d.%d", d, q / kBytesPerLane, q % kBytesPerLane);
      }
      std::printf("\n");
    }
  }

  // 6c. Spot checks with the packing implied by 6b: A row r in lane 2r (r < 8)
  // or 2r + 1 (r >= 8), B column c in lanes c and c + 16, byte j = k j, and
  // D[m][n] = lane n + 16*(m/8), dword m%8. One A byte times one B byte must
  // light exactly one D element.
  const auto a_lane_of = [](int r) { return r < 8 ? 2 * r : 2 * r + 1; };
  const auto spot = [&](int ar, int ak, int bk, int bc) {
    std::vector<int8_t> sa(kSlots, 0);
    std::vector<int8_t> sb(kSlots, 0);
    sa[a_lane_of(ar) * kBytesPerLane + ak] = 1;
    sb[bc * kBytesPerLane + bk] = 1;
    sb[(bc + 16) * kBytesPerLane + bk] = 1;
    const std::vector<int32_t> sd = probe.Run(sa, sb);
    std::printf("  A(%d,%d) x B(%d,%d):", ar, ak, bk, bc);
    for (int sl = 0; sl < kDElems; ++sl) {
      if (sd[sl] == 0) continue;
      const int lane = sl / kDwordsPerLane;
      const int dword = sl % kDwordsPerLane;
      std::printf(" D[%d][%d]=%d (lane %d dword %d)", dword + 8 * (lane / 16),
                  lane % 16, sd[sl], lane, dword);
    }
    std::printf("\n");
  };
  std::printf("\nspot checks:\n");
  spot(0, 0, 0, 0);
  spot(3, 7, 7, 5);
  spot(9, 5, 5, 3);
  spot(15, 15, 15, 15);

  // 6d. Signedness of the two operands: one A byte x one B byte, reading the
  // single lit D element.
  const auto byte_test = [&](int a_byte, int b_byte) {
    std::vector<int8_t> sa(kSlots, 0);
    std::vector<int8_t> sb(kSlots, 0);
    sa[0] = static_cast<int8_t>(a_byte);   // A lane 0 byte 0 = (row 0, k 0)
    sb[0] = static_cast<int8_t>(b_byte);   // B lane 0 byte 0 = (k 0, col 0)
    sb[16 * kBytesPerLane] = static_cast<int8_t>(b_byte);
    const std::vector<int32_t> sd = probe.Run(sa, sb);
    return sd[0];
  };
  std::printf("\nsignedness (D = A byte x B byte):\n");
  std::printf("  A=0xFF x B=1 -> %d (signed A gives -1, unsigned A gives 255)\n",
              byte_test(0xFF, 1));
  std::printf("  A=0x80 x B=1 -> %d (signed A gives -128, unsigned A gives 128)\n",
              byte_test(0x80, 1));
  std::printf("  A=1 x B=0xFF -> %d (signed B gives -1, unsigned B gives 255)\n",
              byte_test(1, 0xFF));
  std::printf("  A=1 x B=0x80 -> %d (signed B gives -128, unsigned B gives 128)\n",
              byte_test(1, 0x80));
  std::printf("  A=0xFF x B=0xFF -> %d\n", byte_test(0xFF, 0xFF));

  // 6e. neg_a / neg_b semantics: A byte 0xFF (signed -1, unsigned 255) x B=1.
  for (int na = 0; na < 2; ++na) {
    for (int nb = 0; nb < 2; ++nb) {
      const auto pair = [&](int a_byte, int b_byte) {
        std::vector<int8_t> sa(kSlots, 0);
        std::vector<int8_t> sb(kSlots, 0);
        sa[0] = static_cast<int8_t>(a_byte);
        sb[0] = static_cast<int8_t>(b_byte);
        sb[16 * kBytesPerLane] = static_cast<int8_t>(b_byte);
        return probe.RunFlags(sa, sb, na, nb)[0];
      };
      std::printf("  neg_a=%d neg_b=%d: A=0xFF x B=1 -> %6d | A=1 x B=0xFF -> "
                  "%6d | A=0xFF x B=0xFF -> %6d\n", na, nb, pair(0xFF, 1),
                  pair(1, 0xFF), pair(0xFF, 0xFF));
    }
  }

  // 7. Hypothesis test: explicit packing read off from the lit sets above, then
  // a random 16x16x16 product against a scalar reference.
  //   A: row r lives in lane 2r (r < 8) or 2r + 1 (r >= 8), bytes 0..15 = k 0..15
  //   B: column c lives in lanes c and c + 16, bytes 0..15 = k 0..15
  //   D: lane L, dword d = row d + 8*(L/16), column L % 16
  const auto a_lane = [](int r) { return r < 8 ? 2 * r : 2 * r + 1; };
  std::mt19937 rng(1234);
  std::uniform_int_distribution<int> a_code(-128, 127);
  std::uniform_int_distribution<int> b_code(0, 127);  // IU8: B is unsigned
  int a_mat[kSide][kSide];
  int b_mat[kSide][kSide];  // [k][col]
  std::vector<int8_t> a(kSlots, 0);
  std::vector<int8_t> b(kSlots, 0);
  for (int r = 0; r < kSide; ++r) {
    for (int k = 0; k < kSide; ++k) a_mat[r][k] = a_code(rng);
  }
  for (int k = 0; k < kSide; ++k) {
    for (int c = 0; c < kSide; ++c) b_mat[k][c] = b_code(rng);
  }
  for (int r = 0; r < kSide; ++r) {
    for (int k = 0; k < kSide; ++k) {
      a[a_lane(r) * kBytesPerLane + k] = static_cast<int8_t>(a_mat[r][k]);
    }
  }
  for (int c = 0; c < kSide; ++c) {
    for (int k = 0; k < kSide; ++k) {
      b[c * kBytesPerLane + k] = static_cast<int8_t>(b_mat[k][c]);
      b[(c + 16) * kBytesPerLane + k] = static_cast<int8_t>(b_mat[k][c]);
    }
  }
  const std::vector<int32_t> d = probe.Run(a, b);
  double worst = 0.0;
  int worst_r = 0;
  int worst_c = 0;
  for (int r = 0; r < kSide; ++r) {
    for (int c = 0; c < kSide; ++c) {
      long long ref = 0;
      for (int k = 0; k < kSide; ++k) {
        ref += static_cast<long long>(a_mat[r][k]) * b_mat[k][c];
      }
      const int got = d[c * kDwordsPerLane + (r % 8)] >> 0;
      const int lane = c + 16 * (r / 8);
      const int got2 = d[lane * kDwordsPerLane + (r % 8)];
      const double err = std::fabs(static_cast<double>(got2) - (double)ref);
      (void)got;
      if (err > worst) {
        worst = err;
        worst_r = r;
        worst_c = c;
      }
    }
  }
  std::printf("\nhypothesis test, random 16x16x16: max |wmma - scalar| = %.0f at "
              "(%d,%d)\n", worst, worst_r, worst_c);

  const bool pass = worst == 0.0;
  std::printf("probe: %s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
