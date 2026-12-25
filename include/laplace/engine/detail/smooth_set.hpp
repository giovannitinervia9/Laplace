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
// Included by row_model.hpp.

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

// Whether every channel k of the entry x[0..m-1] has k members of its own that move its argument (a matching)
inline bool entry_can_differ_from_zero(const int* x, int m, int R, int K, const std::vector<argument_reads>& reads) {
  int unit[5], n_unit = 0;  // the smooth of each member needed
  for (int j = 0; j < m; ++j) {
    if (x[j] < R) continue;
    for (int k = (x[j] - R) % K; k > 0; --k) {
      if (n_unit == m) return false;
      unit[n_unit++] = (x[j] - R) / K;
    }
  }
  int taken[5] = {-1, -1, -1, -1, -1};
  auto moves = [&](int s, int j) {
    const auto& a = reads[static_cast<std::size_t>(s)];
    return x[j] < R ? a.predictor[static_cast<std::size_t>(x[j])] != 0 : a.smooth[static_cast<std::size_t>((x[j] - R) / K)];
  };
  auto place = [&](auto&& self, int q, unsigned& seen) -> bool {
    for (int j = 0; j < m; ++j) {
      if ((seen >> j & 1u) || !moves(unit[q], j)) continue;
      seen |= 1u << j;
      if (taken[j] < 0 || self(self, taken[j], seen)) {
        taken[j] = q;
        return true;
      }
    }
    return false;
  };
  for (int q = 0; q < n_unit; ++q) {
    unsigned seen = 0;
    if (!place(place, q, seen)) return false;
  }
  return true;
}

// Builds the list of a pass of order K for S smooths over R predictors.
inline smooth_list_storage build_channel_list(int R, int S, int K, const std::vector<argument_reads>& reads) {
  using tuple = std::array<int, 5>;
  smooth_list_storage L;
  const int NB = R + S * K, E = R + S;
  std::map<tuple, int> at[6];
  auto find = [&](const tuple& t, int m) {
    const auto it = at[m].find(t);
    return it == at[m].end() ? -1 : it->second;
  };
  L.head.K = K, L.head.NB = NB;
  for (int m = 1; m <= K; ++m) {
    L.head.begin[m] = static_cast<int>(L.entry.size());
    auto add = [&](const int* x) {
      if (!entry_can_differ_from_zero(x, m, R, K, reads)) return;
      channel_entry e;
      e.order = m;
      tuple t{};
      bool predictors = true;
      for (int j = 0; j < m; ++j) e.x[j] = t[static_cast<std::size_t>(j)] = x[j], predictors = predictors && x[j] < R;
      if (predictors) e.eta_position = detail_runtime::rt_packed_position(x, m, E);
      for (int s = 0; s < S; ++s) {
        const auto& a = reads[static_cast<std::size_t>(s)];
        int own = -1, n_own = 0;
        bool zero = false;
        for (int j = 0; j < m; ++j) {
          if (x[j] < R) zero = zero || !a.predictor[static_cast<std::size_t>(x[j])];
          else if ((x[j] - R) / K == s) own = j, ++n_own;
          else zero = zero || !a.smooth[static_cast<std::size_t>((x[j] - R) / K)];
        }
        const int k = own < 0 ? -1 : (x[own] - R) % K;
        if (n_own > 1 || (k == 0 && m > 1)) zero = true;  // zeta_s is linear in c_s, and h_0 = 1 is constant
        e.rest[s] = -1;
        if (!zero && k > 0) {
          tuple r{};
          for (int j = 0, q = 0; j < m; ++j)
            if (j != own) r[static_cast<std::size_t>(q++)] = x[j];
          e.rest[s] = m > 1 ? find(r, m - 1) : -1;
          if (e.rest[s] < 0) zero = true;
        }
        e.channel[s] = static_cast<signed char>(zero ? -2 : k);
      }
      at[m][t] = static_cast<int>(L.entry.size());
      L.entry.push_back(e);
    };
    // the sorted tuples with at most m members needed in all: x[j ..] from base b, `need` members still allowed
    int x[5] = {};
    auto walk = [&](auto&& self, int j, int b, int need) -> void {
      if (j == m) return add(x);
      for (int q = b; q < NB; ++q) {
        const int k = q < R ? 0 : (q - R) % K;
        if (k > need) continue;
        x[j] = q;
        self(self, j + 1, q, need - k);
      }
    };
    walk(walk, 0, 0, m - 1);
    // the partitions of each entry whose blocks can all differ from zero, equal ones counted together
    for (int q = L.head.begin[m]; q < static_cast<int>(L.entry.size()); ++q) {
      std::map<std::vector<int>, int> count;
      int rg[5] = {};
      while (true) {
        int nb = 0;
        for (int i = 0; i < m; ++i) nb = std::max(nb, rg[i] + 1);
        std::vector<int> blocks;
        for (int j = 0; j < nb; ++j) {
          tuple t{};
          int c = 0;
          for (int i = 0; i < m; ++i)
            if (rg[i] == j) t[static_cast<std::size_t>(c++)] = L.entry[static_cast<std::size_t>(q)].x[i];
          const int p = find(t, c);
          bool any = p >= 0 && c == 1;
          for (int s = 0; p >= 0 && s < S; ++s) any = any || L.entry[static_cast<std::size_t>(p)].channel[s] != -2;
          if (!any) break;
          blocks.push_back(p);
        }
        if (static_cast<int>(blocks.size()) == nb) {
          std::sort(blocks.begin(), blocks.end());
          ++count[blocks];
        }
        int i = m - 1;  // the next restricted growth string
        for (; i > 0; --i) {
          int mx = 0;
          for (int h = 0; h < i; ++h) mx = std::max(mx, rg[h]);
          if (rg[i] <= mx) {
            ++rg[i];
            for (int h = i + 1; h < m; ++h) rg[h] = 0;
            break;
          }
        }
        if (i == 0) break;
      }
      L.entry[static_cast<std::size_t>(q)].term_begin = static_cast<int>(L.term.size());
      for (const auto& [blocks, c] : count) {
        partition_term t;
        t.coefficient = c, t.n = static_cast<int>(blocks.size());
        for (int j = 0; j < t.n; ++j) t.block[j] = blocks[static_cast<std::size_t>(j)];
        L.term.push_back(t);
      }
      L.entry[static_cast<std::size_t>(q)].term_end = static_cast<int>(L.term.size());
    }
  }
  for (int m = K + 1; m < 7; ++m) L.head.begin[m] = static_cast<int>(L.entry.size());
  return L;
}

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
  void copy_to_device() {
    auto h = Kokkos::create_mirror_view(device);
    h(0) = host;
    Kokkos::deep_copy(device, h);
  }
};

// Builds the list of a pass of order K if it is not built yet. The set on the
// device is overwritten in place, so every copy of the model's view reads it.
inline void prepare_smooth_list(smooth_storage* st, int K) {
  if (!st || st->host.list[K].K == K) return;
  const smooth_list_storage L = build_channel_list(st->R, st->host.n, K, st->reads);
  st->entry[K] = detail_formula_node::copy_to_mem("laplace::engine::smooth_entries", L.entry);
  st->term[K] = detail_formula_node::copy_to_mem("laplace::engine::smooth_terms", L.term);
  st->host.list[K] = L.head;
  st->host.list[K].entry = st->entry[K].data(), st->host.list[K].term = st->term[K].data();
  st->copy_to_device();
}

// The smooths of a model at build time: what each argument depends on, and the lists of orders 1 and 2 of the row kernels
inline std::shared_ptr<smooth_storage> make_smooth_storage(int R, const std::vector<pointwise_node>& nodes,
                                                           const std::vector<formula_node_spec>& formulas,
                                                           const std::vector<int>& smooth_nodes,
                                                           const std::vector<smooth_of_value_block>& blocks) {
  if (R < 0) throw std::invalid_argument("make_smooth_storage: a negative number of predictors");
  auto st = std::make_shared<smooth_storage>();
  st->R = R;
  st->host.n = static_cast<int>(smooth_nodes.size());
  std::vector<argument_reads> value(static_cast<std::size_t>(R) + nodes.size());  // of every value of the model
  for (auto& v : value) v.predictor.assign(static_cast<std::size_t>(R), 0);
  for (int r = 0; r < R; ++r) value[static_cast<std::size_t>(r)].predictor[static_cast<std::size_t>(r)] = 1;
  int s = 0;
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    const auto& nd = nodes[k];
    auto& v = value[static_cast<std::size_t>(R) + k];
    auto read = [&](int from) {
      const auto& u = value[static_cast<std::size_t>(from)];
      for (std::size_t r = 0; r < v.predictor.size(); ++r) v.predictor[r] = v.predictor[r] || u.predictor[r];
      for (std::size_t j = 0; j < u.smooth.size(); ++j) v.smooth[j] = v.smooth[j] || u.smooth[j];
    };
    if (nd.kind == pointwise_node_kind::formula) {
      for (int from : formulas[static_cast<std::size_t>(nd.formula)].input) read(from);
    } else {
      for (int j = 0; j < nd.n_inputs(); ++j) read(nd.input[j]);
    }
    st->host.of_node[k] = -1;
    if (nd.kind != pointwise_node_kind::smooth_of_value) continue;
    st->reads.push_back(v);  // of the argument: the smooth itself is added below
    st->host.block[s] = blocks[static_cast<std::size_t>(s)];
    st->host.node[s] = static_cast<int>(k), st->host.of_node[k] = s;
    st->host.columns += smooth_of_value_node_type::row_width(blocks[static_cast<std::size_t>(s)]);
    for (bool q : v.smooth) st->host.reads_smooth[s] = st->host.reads_smooth[s] || q;
    v.smooth[static_cast<std::size_t>(s++)] = true;
  }
  st->device = Kokkos::View<smooth_set*, smooth_storage::mem>("laplace::engine::smooth_set", 1);
  prepare_smooth_list(st.get(), 1);
  prepare_smooth_list(st.get(), 2);
  return st;
}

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
