#pragma once

// The smooth_of_value nodes of a model (detail_smooths): the blocks of the smooths and, for a pass of order K,
// the list of the entries of the unit's derivative tensors that can differ from zero.
//
// The bases of a pass of order K are the R linear predictors eta and, for each smooth s, the K channels t_{s,k}
// (k = 0 .. K - 1): t_{s,k} is the direction of the coefficients c_s through the row r_s^(k)(u_s0). Along it
//   zeta_s = g_s(u_s) + sum_k t_{s,k} h_k(u_s),  h_k(u) = (u - u_s0)^k / k!,  g_s^(j)(u_s0) = r_s^(j)(u_s0)' c_s,
// where the argument u_s reads predictors and, in a nested model, earlier smooths. A derivative of the log-density is
// taken at t = 0 and u_s = u_s0, where h_k has a zero of order k: every channel t_{s,k} of an entry needs k other
// members of the entry that move u_s, each used once: a predictor that u_s reads, or a channel of an earlier smooth
// that it reads. The entries for which such an assignment does not exist are zero, and the list leaves them out.
//
// Included by row_model.hpp. The lists are built in src/engine/build_row_model.cpp.

#include <laplace/core/config.hpp>
#include <laplace/engine/detail/runtime_chain_rule.hpp>
#include <laplace/engine/formula_node.hpp>
#include <laplace/engine/pointwise_node.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace laplace::engine::detail_smooths {

inline constexpr int smooth_set_capacity = 8;  // the nodes of a model (row_node_capacity)

// One distinct partition of the members of an entry into n blocks: how many partitions of the positions give it, and
// the list position of each block.
struct partition_term {
  int coefficient = 0, n = 0;
  int block[5] = {};
};

// One entry of order `order`: its sorted bases x, and how the value zeta_s differentiates along it.
struct channel_entry {
  int order = 0;
  int x[5] = {};
  // per smooth s: -2 when the derivative of zeta_s is zero, -1 when the entry has no channel of s (the derivative of
  // g_s(u_s)), else the channel k of s in the entry (the derivative of h_k(u_s) along the entry without it, at rest[s])
  signed char channel[smooth_set_capacity] = {};
  int rest[smooth_set_capacity] = {};
  int eta_position = -1;  // packed position over the E = R + S directions of an entry of predictors only, else -1
  int term_begin = 0, term_end = 0;
};

// The entries of orders 1 to K of a pass of order K over NB = R + S K bases; those of order m are at
// [begin[m], begin[m + 1]).
struct smooth_channel_list {
  int K = 0, NB = 0;
  int begin[7] = {};
  const channel_entry* entry = nullptr;
  const partition_term* term = nullptr;
  LAPLACE_HD int size() const { return begin[K + 1]; }
};

// The smooths of a model, in the order of their nodes.
struct smooth_set {
  int n = 0;
  int columns = 0;                                   // the active columns of all the smooths at one point
  smooth_of_value_block block[smooth_set_capacity];  // B-spline knots on the device
  int node[smooth_set_capacity] = {};                // the node of each smooth
  int of_node[smooth_set_capacity] = {};             // the smooth of each node, or -1
  bool reads_smooth[smooth_set_capacity] = {};       // whether its argument depends on an earlier smooth
  smooth_channel_list list[6];                       // by K, 1 to 5; K = 0 in one that is not built yet
};

// What the argument of a smooth depends on, directly or through other nodes: predictors and earlier smooths
struct argument_reads {
  std::vector<char> predictor;
  std::array<bool, smooth_set_capacity> smooth{};
};

struct smooth_list_storage {
  std::vector<channel_entry> entry;
  std::vector<partition_term> term;
  smooth_channel_list head;
};

// The smooths of a model and their lists: the set on the device, that the kernels read, and its copy on the host, whose
// sizes and blocks the host reads (its pointers are the device's).
struct smooth_storage {
  using mem = Kokkos::DefaultExecutionSpace::memory_space;
  int R = 0;
  std::vector<argument_reads> reads;
  smooth_set host;
  Kokkos::View<channel_entry*, mem> entry[6];
  Kokkos::View<partition_term*, mem> term[6];
  Kokkos::View<smooth_set*, mem> device;
  void copy_to_device();
};

// Builds the list of a pass of order K if it is not built yet. The set on the
// device is overwritten in place, so every copy of the model's view reads it.
void prepare_smooth_list(smooth_storage* st, int K);

// Doubles of a unit's columns, of the values on the list and of the spread over the coordinates, for a pass of order K
// (carved by unit_columns_at() and list_values()); W design entries.
LAPLACE_HD int list_values_ws_doubles(const smooth_set& Z, int W, int K) {
  const int n = W + Z.columns, N = Z.list[K].size(), NB = Z.list[K].NB;
  return n * K + (2 * n + 1) / 2 + (Z.n + 2) * N + n * NB;
}

// Doubles of the backward step of a row kernel: the values and one NB x NB matrix, and dp / db (E x NB) for the
// expected information
LAPLACE_HD int list_rows_ws_doubles(const smooth_set& Z, int R, int W, int K) {
  const int NB = Z.list[K].NB;
  return list_values_ws_doubles(Z, W, K) + NB * NB + (R + Z.n) * NB;
}

// Doubles of the step of an outer pass: the values and the contractions; for the expected information also p and its
// derivatives to order Order - 1 over the bases, w K_b and its two derivatives and the core's work
LAPLACE_HD int list_outer_ws_doubles(const smooth_set& Z, int R, int W, int Order, bool observed) {
  const int NB = Z.list[Order].NB, NP = NB * (NB + 1) / 2, E = R + Z.n;
  int n = list_values_ws_doubles(Z, W, Order) + 5 * NB * NB + 4 * NB;
  if (observed) return n + 9 * NB + NB * (NB + 1) * (NB + 2) / 6 + 9 * 9 * NB + 9 * NB * NB;
  return n + E * (E + 1) / 2 + E * detail_runtime::rt_value_stride(NB, Order - 1) + NP * NB + (Order == 4 ? NP * NP : 0) +
         detail_runtime::rt_expected_core_ws_doubles(NB, E, Order);
}

}  // namespace laplace::engine::detail_smooths
