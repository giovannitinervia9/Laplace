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
  const int E = M.R + (M.smooth_node >= 0 ? 1 : 0);
  const int S = rt_value_stride(E, K);
  double* const work = ws + (E + M.n_nodes) * S;
  for (int r = 0; r < M.R; ++r) ws[r * S] = M.has_offset ? M.offset(i, r) : 0.0;
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s >= 0) ws[M.entry_predictor(e) * S] += M.design_value(i, e) * xl[s];
  }
  for (int r = 0; r < M.R; ++r) rt_linear_value(E, K, r, ws[r * S], ws + r * S);
  for (int k = 0; k < M.n_nodes; ++k) {
    if (k == M.smooth_node) {
      rt_linear_value(E, K, E - 1, smooth_of_value_node_type::value_at(M.smooth, ws[M.nodes[k].input[0] * S], xl),
                      ws + (M.R + k) * S);
      continue;
    }
    rt_walk_node_in(library_node_types{}, M, i, E, K, S, M.nodes[k], ws, ws + (M.R + k) * S, work);
  }
  for (int j = 0; j < P; ++j) th[j] = ws[M.param_value[j] * S];
  if (M.has_contribution) th[P] = ws[M.param_value[P] * S];  // a response model: P = n_params + 1
}

// zeta = s(u; c) as a flat value z over NB = Rp - 1 + KC bases to order KC (run-time port of
// detail_rows::smooth_zeta<Rp, KC>): u is the smooth node's input, a flat value over Rp directions (order >= KC);
// gh holds KC flat values over Rp at order KC (g, then h_1..h_{KC-1}); work is a chain-rule area for Rp inputs.
template <int KC>
LAPLACE_HD void rt_smooth_zeta(int Rp, const double* u, const detail_rows::smooth_unit_rows<KC>& SU, double* z,
                               double* gh, double* work) {
  const int RL = Rp - 1, NB = RL + KC;
  const int SRp = rt_value_stride(Rp, KC);
  const double* const in[1] = {u};
  double fa[5][1];
  const double* const f[5] = {fa[0], fa[1], fa[2], fa[3], fa[4]};
  double* const g = gh;
  for (int j = 0; j < 5; ++j) fa[j][0] = j < KC ? SU.rho[j + 1] : 0.0;
  for (int m = 1; m <= KC; ++m) rt_chain_rule_order(m, Rp, 1, in, f, g + rt_block_offset(Rp, m), work);
  for (int k = 1; k < KC; ++k) {
    double* const hk = gh + k * SRp;
    for (int j = 0; j < 5; ++j) fa[j][0] = j + 1 == k ? 1.0 : 0.0;
    for (int m = 1; m <= KC; ++m) rt_chain_rule_order(m, Rp, 1, in, f, hk + rt_block_offset(Rp, m), work);
  }
  z[0] = SU.rho[0];
  for (int m = 1; m <= KC; ++m) {
    const int off_nb = rt_block_offset(NB, m);
    const int off_rp = rt_block_offset(Rp, m);
    const int off_rp_prev = m > 1 ? rt_block_offset(Rp, m - 1) : 0;
    int x[5] = {0, 0, 0, 0, 0};
    for (int pos = 0;; ++pos) {
      int nch = 0;
      for (int j = 0; j < m; ++j) nch += x[j] >= RL ? 1 : 0;
      double v = 0.0;
      if (nch == 0) {
        v = g[off_rp + rt_packed_position(x, m, Rp)];
      } else if (nch == 1) {
        const int k = x[m - 1] - RL;
        if (m == 1) v = k == 0 ? 1.0 : 0.0;
        else if (k > 0) v = (gh + k * SRp)[off_rp_prev + rt_packed_position(x, m - 1, Rp)];
      }
      z[off_nb + pos] = v;
      int j = m - 1;
      while (j >= 0 && x[j] == NB - 1) --j;
      if (j < 0) break;
      ++x[j];
      for (int l = j + 1; l < m; ++l) x[l] = x[j];
    }
  }
}

// p = (eta_0..eta_{RL-1}, zeta) over the NB bases as flat values at order KC (port of smooth_p_inputs): area pz
// holds Rp values of stride rt_value_stride(NB, KC): the RL linear values (rt_linear_value(NB, KC, r, 0.0, ...))
// then z; pin[r] points at each. gh and work as in rt_smooth_zeta.
template <int KC>
LAPLACE_HD void rt_smooth_p_inputs(int Rp, const double* u, const detail_rows::smooth_unit_rows<KC>& SU,
                                   double* pz, const double** pin, double* gh, double* work) {
  const int RL = Rp - 1, NB = RL + KC;
  const int SNB = rt_value_stride(NB, KC);
  for (int r = 0; r < RL; ++r) {
    double* const er = pz + r * SNB;
    rt_linear_value(NB, KC, r, 0.0, er);
    pin[r] = er;
  }
  double* const z = pz + RL * SNB;
  rt_smooth_zeta<KC>(Rp, u, SU, z, gh, work);
  pin[RL] = z;
}

// Run-time port of detail_rows::smooth_spread_rows<Rp, KC, Hess, Observed>; sw is the area counted by
// rt_smooth_rows_ws_doubles(Rp, KC), carved in this order: pz (Rp values over NB at KC), gh (KC values over Rp at
// KC), work (rt_chain_work_doubles(Rp > 3 ? Rp : 3)), ob (one value over NB at KC), info (NB (NB + 1) / 2).
template <int KC, bool Hess, bool Observed>
LAPLACE_HD_NOINLINE void rt_smooth_spread_rows(const row_model_view& M, int i, const double* xl, const double* u,
                                               int Rp, double wi, const double* g1, const double* h2, double* gl,
                                               double* Hl, double* sw) {
  const int RL = Rp - 1, NB = RL + KC;
  const int SNB = rt_value_stride(NB, KC);
  const int SRp = rt_value_stride(Rp, KC);
  double* cur = sw;
  double* const pz = cur;
  cur += Rp * SNB;
  double* const gh = cur;
  cur += KC * SRp;
  double* const work = cur;
  cur += rt_chain_work_doubles(Rp > 3 ? Rp : 3);
  double* const ob = cur;
  cur += SNB;
  double* const info = cur;
  detail_rows::smooth_unit_rows<KC> SU;
  detail_rows::smooth_unit_rows_at<KC>(M, i, RL, u[0], xl, SU);
  const double* pin[row_predictor_capacity + 1];
  rt_smooth_p_inputs<KC>(Rp, u, SU, pz, pin, gh, work);
  const double* const f1[1] = {g1};
  rt_chain_rule_order(1, NB, Rp, pin, f1, ob + 1, work);
  for (int e = 0; e < SU.n(); ++e) {
    const int s = SU.slot(e);
    if (s >= 0) gl[s] -= wi * SU.value(e) * ob[1 + SU.base(e)];
  }
  if constexpr (Hess) {
    if constexpr (Observed) {
      const double* const f2[2] = {g1, h2};
      double* const ob2 = ob + rt_block_offset(NB, 2);
      rt_chain_rule_order(2, NB, Rp, pin, f2, ob2, work);
      const int NPB = NB * (NB + 1) / 2;
      for (int q = 0; q < NPB; ++q) info[q] = -wi * ob2[q];
    } else {
      for (int a = 0; a < NB; ++a)
        for (int c = a; c < NB; ++c) {
          double t = 0.0;
          for (int p = 0; p < Rp; ++p)
            for (int q = 0; q < Rp; ++q)
              t += h2[p <= q ? packed_pair(p, q, Rp) : packed_pair(q, p, Rp)] * pin[p][1 + a] * pin[q][1 + c];
          info[packed_pair(a, c, NB)] = t;
        }
    }
    for (int e1 = 0; e1 < SU.n(); ++e1) {
      const int s1 = SU.slot(e1);
      if (s1 < 0) continue;
      const double v1 = SU.value(e1);
      const int p1 = SU.base(e1);
      for (int e2 = 0; e2 <= e1; ++e2) {
        const int s2 = SU.slot(e2);
        if (s2 < 0) continue;
        const int p2 = SU.base(e2);
        double c = v1 * SU.value(e2) * info[p1 <= p2 ? packed_pair(p1, p2, NB) : packed_pair(p2, p1, NB)];
        if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
        Hl[s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
      }
    }
  } else {
    (void)info, (void)h2, (void)Hl;
  }
}

// Row-kernel backward pass of unit i: carries the distribution's score l1 and second-order tensor h
// (observed d2 l or expected information I, packed on sorted pairs over P) to the linear predictors
// (or through the smooth bases in a smooth model) and spreads them into the block's local gradient gl
// and lower-triangle Hessian Hl.
template <row_quantity Q>
LAPLACE_HD_NOINLINE void rt_row_backward(const row_model_view& M, int i, const double* xl, int P, double* ws,
                                         double wi, const double* l1, const double* h, double* gl, double* Hl) {
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr int K = Q == row_quantity::observed_information ? 2 : 1;
  const int E = M.R + (M.smooth_node >= 0 ? 1 : 0), NP = E * (E + 1) / 2;
  const int S = rt_value_stride(E, K);
  double* const work = ws + (E + M.n_nodes) * S;
  double* const o = ws + rt_forward_ws_doubles(E, M.n_nodes, K, P);
  double* const info = o + S;
  const double* pin[row_param_capacity];
  for (int j = 0; j < P; ++j) pin[j] = ws + M.param_value[j] * S;
  const double* const f1[1] = {l1};
  rt_chain_rule_order(1, E, P, pin, f1, o + 1, work);
  // a response model's contribution value (never in a smooth model): its derivatives added after the chain rule
  const double* const cv = M.has_contribution ? ws + M.param_value[P] * S : nullptr;
  if (cv)
    for (int q = 1; q <= E; ++q) o[q] += cv[q];
  if (M.smooth_node >= 0) {
    const double* const u = ws + M.nodes[M.smooth_node].input[0] * S;
    double* const sw = info + NP;
    if constexpr (!want_h) {
      rt_smooth_spread_rows<K, false, false>(M, i, xl, u, E, wi, o + 1, nullptr, gl, Hl, sw);
    } else if constexpr (Q == row_quantity::observed_information) {
      const double* const f2[2] = {l1, h};
      double* const d2 = o + rt_block_offset(E, 2);
      rt_chain_rule_order(2, E, P, pin, f2, d2, work);
      rt_smooth_spread_rows<K, true, true>(M, i, xl, u, E, wi, o + 1, d2, gl, Hl, sw);
    } else {
      for (int ra = 0; ra < E; ++ra)
        for (int rb = ra; rb < E; ++rb) {
          double t = 0.0;
          for (int j = 0; j < P; ++j)
            for (int k = 0; k < P; ++k)
              t += h[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)] * pin[j][1 + ra] * pin[k][1 + rb];
          info[packed_pair(ra, rb, E)] = wi * t;
        }
      rt_smooth_spread_rows<K, true, false>(M, i, xl, u, E, wi, o + 1, info, gl, Hl, sw);
    }
    return;
  }
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s >= 0) gl[s] -= wi * M.design_value(i, e) * o[1 + M.entry_predictor(e)];
  }
  if constexpr (want_h) {
    if constexpr (Q == row_quantity::observed_information) {
      const double* const f2[2] = {l1, h};
      double* const d2 = o + rt_block_offset(E, 2);
      rt_chain_rule_order(2, E, P, pin, f2, d2, work);
      if (cv)
        for (int q = 0; q < NP; ++q) d2[q] += cv[rt_block_offset(E, 2) + q];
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
