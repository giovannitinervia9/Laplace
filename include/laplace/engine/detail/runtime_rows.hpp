#pragma once

// Run-time node layer for the row kernels: E, P, and node input counts are run-time integers and
// every intermediate array lives in a caller-supplied workspace instead of on the thread stack.
// Included by row_kernels.hpp after namespace detail_rows is complete.

#include <laplace/engine/detail/runtime_layer_sizes.hpp>

namespace laplace::engine {
namespace detail_runtime {

// Position of the sorted k-tuple t[0..k-1] (k = 1 to 5) in block dk over n variables, matching
// packed_pair, packed_triple, packed_quad, and packed_quint in lexicographic order.
LAPLACE_HD int rt_packed_position(const int* t, int k, int n) {
  switch (k) {
    case 1: return t[0];
    case 2: return packed_pair(t[0], t[1], n);
    case 3: {
      const int a = t[0], b = t[1], c = t[2];
      const int m = n - a;
      return (n + 2) * (n + 1) * n / 6 - (m + 2) * (m + 1) * m / 6 + packed_pair(b - a, c - a, m);
    }
    case 4: {
      const int a = t[0], b = t[1], c = t[2], d = t[3];
      const int m = n - a, b0 = b - a, c0 = c - a, d0 = d - a;
      const int m3 = m - b0;
      const int t3 = (m + 2) * (m + 1) * m / 6 - (m3 + 2) * (m3 + 1) * m3 / 6 + packed_pair(c0 - b0, d0 - b0, m3);
      return (n + 3) * (n + 2) * (n + 1) * n / 24 - (m + 3) * (m + 2) * (m + 1) * m / 24 + t3;
    }
    default: {
      const int a = t[0], b = t[1], c = t[2], d = t[3], e = t[4];
      const int m = n - a, b0 = b - a, c0 = c - a, d0 = d - a, e0 = e - a;
      const int m4 = m - b0, c1 = c0 - b0, d1 = d0 - b0, e1 = e0 - b0;
      const int m3 = m4 - c1;
      const int t3 = (m4 + 2) * (m4 + 1) * m4 / 6 - (m3 + 2) * (m3 + 1) * m3 / 6 + packed_pair(d1 - c1, e1 - c1, m3);
      const int t4 = (m + 3) * (m + 2) * (m + 1) * m / 24 - (m4 + 3) * (m4 + 2) * (m4 + 1) * m4 / 24 + t3;
      return (n + 4) * (n + 3) * (n + 2) * (n + 1) * n / 120 - (m + 4) * (m + 3) * (m + 2) * (m + 1) * m / 120 + t4;
    }
  }
}

// Position of an arbitrary k-tuple t[0..k-1] (k = 1 to 5) in block dk over n variables.
LAPLACE_HD int rt_any_position(const int* t, int k, int n) {
  int s[5];
  for (int j = 0; j < k; ++j) {
    const int v = t[j];
    int i = j;
    for (; i > 0 && s[i - 1] > v; --i) s[i] = s[i - 1];
    s[i] = v;
  }
  return rt_packed_position(s, k, n);
}

// Evaluates the order-k derivative block ok of a node with Mn inputs by enumerating all set
// partitions of {0..k-1} (restricted growth strings) and contracting only nonzero input entries.
LAPLACE_HD void rt_chain_rule_order(int k, int E, int Mn, const double* const* in, const double* const* f,
                                    double* ok, double* work) {
  double* const gv = work;
  int* const gi = reinterpret_cast<int*>(work + 5 * Mn);
  int ix[5] = {0, 0, 0, 0, 0};
  for (int pos = 0;; ++pos) {
    double s = 0.0;
    int rg[5] = {0, 0, 0, 0, 0};
    while (true) {
      int nb = 0;
      for (int i = 0; i < k; ++i) nb = rg[i] + 1 > nb ? rg[i] + 1 : nb;
      int cnt[5];
      bool any = true;
      for (int j = 0; j < nb && any; ++j) {
        int dirs[5], m = 0;
        for (int i = 0; i < k; ++i)
          if (rg[i] == j) dirs[m++] = ix[i];
        const int off = rt_block_offset(E, m) + rt_packed_position(dirs, m, E);
        int c = 0;
        for (int p = 0; p < Mn; ++p) {
          const double v = in[p][off];
          if (v != 0.0) {
            gv[j * Mn + c] = v;
            gi[j * Mn + c] = p;
            ++c;
          }
        }
        cnt[j] = c;
        any = c > 0;
      }
      if (any) {
        int idx[5] = {0, 0, 0, 0, 0};
        int pp[5];
        while (true) {
          double prod = 1.0;
          for (int j = 0; j < nb; ++j) {
            const int off_j = j * Mn + idx[j];
            prod *= gv[off_j];
            pp[j] = gi[off_j];
          }
          if (prod != 0.0) s += f[nb - 1][rt_any_position(pp, nb, Mn)] * prod;
          int j = 0;
          while (j < nb && ++idx[j] == cnt[j]) idx[j++] = 0;
          if (j == nb) break;
        }
      }
      // Advance to the next restricted growth string.
      int i = k - 1;
      for (; i > 0; --i) {
        int mx = 0;
        for (int h = 0; h < i; ++h) mx = rg[h] > mx ? rg[h] : mx;
        if (rg[i] <= mx) {
          ++rg[i];
          for (int h = i + 1; h < k; ++h) rg[h] = 0;
          break;
        }
      }
      if (i == 0) break;
    }
    ok[pos] = s;
    int u = k - 1;
    while (u >= 0 && ix[u] == E - 1) --u;
    if (u < 0) break;
    ++ix[u];
    for (int l = u + 1; l < k; ++l) ix[l] = ix[u];
  }
}

// Initializes a flat value to linear predictor r with scalar value eta: d1 is unit vector r and
// blocks d2..dK are zero.
LAPLACE_HD void rt_linear_value(int E, int K, int r, double eta, double* o) {
  o[0] = eta;
  for (int a = 0; a < E; ++a) o[1 + a] = a == r ? 1.0 : 0.0;
  const int stride = rt_value_stride(E, K);
  for (int q = 1 + E; q < stride; ++q) o[q] = 0.0;
}

template <class T>
LAPLACE_HD void rt_walk_node_of_type(const row_model_view& M, int i, int E, int K, int S, const pointwise_node& nd,
                                     const double* ws, double* o, double* work) {
  constexpr int n = T::n_inputs;
  const double* in[n];
  double x[n];
  for (int j = 0; j < n; ++j) in[j] = ws + nd.input[j] * S, x[j] = in[j][0];
  double t = 0.0;
  if constexpr (T::reads_data_column) {
    t = M.data(i, nd.data_column);
  }
  o[0] = T::value(nd, x, t);
  if (K >= 1) {
    if constexpr (T::max_order >= 1) {
      double f1[detail_node::packed_size(n, 1)];
      T::d1(nd, x, t, f1);
      const double* f[5] = {f1, nullptr, nullptr, nullptr, nullptr};
      rt_chain_rule_order(1, E, n, in, f, o + rt_block_offset(E, 1), work);
      if (K >= 2) {
        if constexpr (T::max_order >= 2) {
          double f2[detail_node::packed_size(n, 2)];
          T::d2(nd, x, t, f2);
          f[1] = f2;
          rt_chain_rule_order(2, E, n, in, f, o + rt_block_offset(E, 2), work);
          if (K >= 3) {
            if constexpr (T::max_order >= 3) {
              double f3[detail_node::packed_size(n, 3)];
              T::d3(nd, x, t, f3);
              f[2] = f3;
              rt_chain_rule_order(3, E, n, in, f, o + rt_block_offset(E, 3), work);
              if (K >= 4) {
                if constexpr (T::max_order >= 4) {
                  double f4[detail_node::packed_size(n, 4)];
                  T::d4(nd, x, t, f4);
                  f[3] = f4;
                  rt_chain_rule_order(4, E, n, in, f, o + rt_block_offset(E, 4), work);
                  if (K >= 5) {
                    if constexpr (T::max_order >= 5) {
                      double f5[detail_node::packed_size(n, 5)];
                      T::d5(nd, x, t, f5);
                      f[4] = f5;
                      rt_chain_rule_order(5, E, n, in, f, o + rt_block_offset(E, 5), work);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

template <class T>
LAPLACE_HD void rt_walk_node_or_skip(const row_model_view& M, int i, int E, int K, int S, const pointwise_node& nd,
                                     const double* ws, double* o, double* work) {
  if constexpr (T::kind != pointwise_node_kind::smooth_of_value) {
    rt_walk_node_of_type<T>(M, i, E, K, S, nd, ws, o, work);
  }
}

template <class... Ts>
LAPLACE_HD void rt_walk_node_in(node_type_list<Ts...>, const row_model_view& M, int i, int E, int K, int S,
                                const pointwise_node& nd, const double* ws, double* o, double* work) {
  (void)((nd.kind == Ts::kind ? (rt_walk_node_or_skip<Ts>(M, i, E, K, S, nd, ws, o, work), true) : false) || ...);
}

// Forward pass of unit i to derivative order K in workspace ws, writing the P distribution
// parameters to th and leaving all unit values in ws for the backward pass.
inline LAPLACE_HD_NOINLINE void rt_forward(const row_model_view& M, int i, const double* xl, int K, int P, double* ws,
                                           double* th) {
  const int E = M.R;
  const int S = rt_value_stride(E, K);
  double* const work = ws + (E + M.n_nodes) * S;
  for (int r = 0; r < E; ++r) ws[r * S] = M.has_offset ? M.offset(i, r) : 0.0;
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s >= 0) ws[M.entry_predictor(e) * S] += M.design_value(i, e) * xl[s];
  }
  for (int r = 0; r < E; ++r) rt_linear_value(E, K, r, ws[r * S], ws + r * S);
  for (int k = 0; k < M.n_nodes; ++k)
    rt_walk_node_in(library_node_types{}, M, i, E, K, S, M.nodes[k], ws, ws + (E + k) * S, work);
  for (int j = 0; j < P; ++j) th[j] = ws[M.param_value[j] * S];
}

// Row-kernel backward pass of unit i: carries the distribution's score l1 and second-order tensor h
// (observed d2 l or expected information I, packed on sorted pairs over P) to the linear predictors
// and spreads them into the block's local gradient gl and lower-triangle Hessian Hl.
template <row_quantity Q>
LAPLACE_HD_NOINLINE void rt_row_backward(const row_model_view& M, int i, int P, double* ws, double wi,
                                         const double* l1, const double* h, double* gl, double* Hl) {
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr int K = Q == row_quantity::observed_information ? 2 : 1;
  const int E = M.R, NP = E * (E + 1) / 2;
  const int S = rt_value_stride(E, K);
  double* const work = ws + (E + M.n_nodes) * S;
  double* const o = ws + rt_forward_ws_doubles(E, M.n_nodes, K, P);
  double* const info = o + S;
  const double* pin[row_param_capacity];
  for (int j = 0; j < P; ++j) pin[j] = ws + M.param_value[j] * S;
  const double* const f1[1] = {l1};
  rt_chain_rule_order(1, E, P, pin, f1, o + 1, work);
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s >= 0) gl[s] -= wi * M.design_value(i, e) * o[1 + M.entry_predictor(e)];
  }
  if constexpr (want_h) {
    if constexpr (Q == row_quantity::observed_information) {
      const double* const f2[2] = {l1, h};
      double* const d2 = o + rt_block_offset(E, 2);
      rt_chain_rule_order(2, E, P, pin, f2, d2, work);
      for (int q = 0; q < NP; ++q) info[q] = -wi * d2[q];
    } else {
      for (int ra = 0; ra < E; ++ra)
        for (int rb = ra; rb < E; ++rb) {
          double t = 0.0;
          for (int j = 0; j < P; ++j)
            for (int k = 0; k < P; ++k)
              t += h[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)] * pin[j][1 + ra] * pin[k][1 + rb];
          info[packed_pair(ra, rb, E)] = wi * t;
        }
    }
    for (int e1 = 0; e1 < M.width; ++e1) {
      const int s1 = M.design_slot(i, e1);
      if (s1 < 0) continue;
      const double v1 = M.design_value(i, e1);
      const int p1 = M.entry_predictor(e1);
      for (int e2 = 0; e2 <= e1; ++e2) {
        const int s2 = M.design_slot(i, e2);
        if (s2 < 0) continue;
        const int p2 = M.entry_predictor(e2);
        double c = v1 * M.design_value(i, e2) * info[p1 <= p2 ? packed_pair(p1, p2, E) : packed_pair(p2, p1, E)];
        if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
        Hl[s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
      }
    }
  } else {
    (void)NP, (void)info, (void)h, (void)Hl;
  }
}

}  // namespace detail_runtime
}  // namespace laplace::engine
