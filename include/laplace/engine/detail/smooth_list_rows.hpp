#pragma once

// The unit's values over the list of admissible entries (smooth_set.hpp) and the backward step of the row kernels, for
// a model with several smooth_of_value nodes. Included by row_kernels.hpp, after detail_rows and row_model_view.

namespace laplace::engine::detail_smooths {

// The coordinates a unit's bases reach, one column each: a design entry (one basis, its predictor) or a coefficient of
// a smooth (the K channels of its segment, value r^(k)). Column c is on local slot slot[c] and has value(c)[j] on basis
// base[c] + j, j < bases(c).
struct unit_columns {
  int W = 0, n = 0, K = 0;
  double* v = nullptr;
  int* slot = nullptr;
  int* base = nullptr;
  LAPLACE_HD int bases(int c) const { return c < W ? 1 : K; }
  LAPLACE_HD const double* value(int c) const { return v + c * K; }
};

// The unit's working arrays, carved from ws in the order of list_values_ws_doubles(); `rest` is what follows them.
struct unit_list_values {
  unit_columns col;
  double* zeta = nullptr;   // zeta_s on the list, N each
  double* argument = nullptr;
  double* out = nullptr;    // the result of list_chain_rule(), N
  double* pair = nullptr;   // n x NB, used by the spreads
  double* rest = nullptr;
};

LAPLACE_HD unit_list_values carve_list_values(const smooth_set& Z, int W, int K, double* ws) {
  unit_list_values U;
  const int n = W + Z.columns, N = Z.list[K].size();
  U.col.W = W, U.col.n = n, U.col.K = K;
  U.col.v = ws, ws += n * K;
  U.col.slot = reinterpret_cast<int*>(ws);
  U.col.base = U.col.slot + n, ws += (2 * n + 1) / 2;
  U.zeta = ws, ws += Z.n * N;
  U.argument = ws, ws += N;
  U.out = ws, ws += N;
  U.pair = ws, ws += n * Z.list[K].NB;
  U.rest = ws;
  return U;
}

// The derivatives of orders from .. to, along the entries of the list, of a function of p = (eta, zeta_1 .. zeta_S):
// f[m - 1] holds its derivatives of order m in p, packed over E = R + S; the first n_smooths zetas are read.
LAPLACE_HD_NOINLINE inline void list_chain_rule(const smooth_channel_list& L, int R, int E, int n_smooths, int from, int to,
                                         const double* const* f, const double* zeta, double* out) {
  const int N = L.size();
  for (int q = L.begin[from]; q < L.begin[to + 1]; ++q) {
    const channel_entry& e = L.entry[q];
    double sum = 0.0;
    for (int t = e.term_begin; t < e.term_end; ++t) {
      const partition_term& T = L.term[t];
      double v[5][smooth_set_capacity + 1];
      int in[5][smooth_set_capacity + 1], count[5];
      bool any = true;
      for (int j = 0; j < T.n && any; ++j) {
        const int p = T.block[j];
        const channel_entry& b = L.entry[p];
        int c = 0;
        if (b.order == 1 && b.x[0] < R) v[j][c] = 1.0, in[j][c++] = b.x[0];
        for (int s = 0; s < n_smooths; ++s)
          if (b.channel[s] != -2 && zeta[s * N + p] != 0.0) v[j][c] = zeta[s * N + p], in[j][c++] = R + s;
        count[j] = c;
        any = c > 0;
      }
      if (!any) continue;
      double s = 0.0;
      int at[5] = {0, 0, 0, 0, 0}, x[5];
      while (true) {
        double prod = 1.0;
        for (int j = 0; j < T.n; ++j) prod *= v[j][at[j]], x[j] = in[j][at[j]];
        s += prod * f[T.n - 1][detail_runtime::rt_any_position(x, T.n, E)];
        int j = 0;
        while (j < T.n && ++at[j] == count[j]) at[j++] = 0;
        if (j == T.n) break;
      }
      sum += T.coefficient * s;
    }
    out[q] = sum;
  }
}

// Fills the unit's columns and the derivatives of every zeta_s along the list of a pass of order K. val holds the
// walk's values (rt_forward), stride S doubles each, over the E = R + n directions.
template <int K>
LAPLACE_HD_NOINLINE void list_values(const row_model_view& M, const smooth_set& Z, int i, const double* xl,
                                     const double* val, int S, const unit_list_values& U) {
  using node = smooth_of_value_node_type;
  const smooth_channel_list& L = Z.list[K];
  const int R = M.R, E = R + Z.n, N = L.size();
  for (int e = 0; e < M.width; ++e) {
    U.col.slot[e] = M.design_slot(i, e), U.col.base[e] = M.entry_predictor(e);
    U.col.v[e * K] = U.col.slot[e] >= 0 ? M.design_value(i, e) : 0.0;
  }
  int c = M.width;
  for (int s = 0; s < Z.n; ++s) {
    const smooth_of_value_block& sb = Z.block[s];
    const double* const u = val + M.nodes[Z.node[s]].input[0] * S;
    const int w = node::row_width(sb);
    double rho[K + 1], r[smooth_row_capacity];
    for (int k = 0; k <= K; ++k) {
      const int first = node::row(sb, k, u[0], r);  // the same for every k
      rho[k] = 0.0;
      for (int m = 0; m < w; ++m) {
        rho[k] += r[m] * xl[sb.coefficient_first + first + m];
        if (k < K) U.col.v[(c + m) * K + k] = r[m];
        U.col.slot[c + m] = sb.coefficient_first + first + m, U.col.base[c + m] = R + s * K;
      }
    }
    c += w;
    // the argument along the list
    double* const a = U.argument;
    if (Z.reads_smooth[s]) {
      const double* f[5];
      for (int m = 1; m <= 5; ++m) f[m - 1] = m <= K ? u + detail_runtime::rt_block_offset(E, m) : nullptr;
      list_chain_rule(L, R, E, s, 1, K, f, U.zeta, a);
    } else {
      for (int m = 1; m <= K; ++m) {
        const double* const um = u + detail_runtime::rt_block_offset(E, m);
        for (int q = L.begin[m]; q < L.begin[m + 1]; ++q)
          a[q] = L.entry[q].eta_position >= 0 ? um[L.entry[q].eta_position] : 0.0;
      }
    }
    // zeta_s along the list: g_s(u_s) without a channel of s, h_k(u_s) along the rest of the entry with one
    double* const z = U.zeta + s * N;
    for (int q = 0; q < N; ++q) {
      const channel_entry& e = L.entry[q];
      const int k = e.channel[s];
      double sum = 0.0;
      if (k == 0) {
        sum = 1.0;
      } else if (k != -2) {
        const channel_entry& b = k > 0 ? L.entry[e.rest[s]] : e;
        for (int t = b.term_begin; t < b.term_end; ++t) {
          const partition_term& T = L.term[t];
          if (k > 0 && T.n != k) continue;
          double prod = k > 0 ? T.coefficient : T.coefficient * rho[T.n];
          for (int j = 0; j < T.n; ++j) prod *= a[T.block[j]];
          sum += prod;
        }
      }
      z[q] = sum;
    }
  }
}

// gl += w B' g, g over the bases: the columns' values against the bases they reach
LAPLACE_HD void spread_vector(const unit_columns& C, double w, const double* g, double* gl) {
  for (int c = 0; c < C.n; ++c) {
    if (C.slot[c] < 0) continue;
    const double* const v = C.value(c);
    double t = 0.0;
    for (int j = 0; j < C.bases(c); ++j) t += v[j] * g[C.base[c] + j];
    gl[C.slot[c]] += w * t;
  }
}

// The lower triangle Hl += B' A B, A symmetric over the NB bases (NB x NB); pair is n x NB work
LAPLACE_HD void spread_matrix(const unit_columns& C, int NB, const double* A, double* pair, double* Hl) {
  for (int c = 0; c < C.n; ++c) {
    if (C.slot[c] < 0) continue;
    const double* const v = C.value(c);
    double* const t = pair + c * NB;
    for (int q = 0; q < NB; ++q) t[q] = 0.0;
    for (int j = 0; j < C.bases(c); ++j)
      for (int q = 0; q < NB; ++q) t[q] += v[j] * A[(C.base[c] + j) * NB + q];
    for (int d = 0; d <= c; ++d) {
      if (C.slot[d] < 0) continue;
      const double* const vd = C.value(d);
      double h = 0.0;
      for (int j = 0; j < C.bases(d); ++j) h += t[C.base[d] + j] * vd[j];
      const int s1 = C.slot[c], s2 = C.slot[d];
      if (c != d && s1 == s2) h *= 2.0;  // both orders of the pair fall on the diagonal
      Hl[s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += h;
    }
  }
}

// The backward step of a row kernel: g1 and h2 are the derivatives of orders 1 and 2 of the log-density in
// p = (eta, zeta) (observed), or h2 is the weighted expected information in p; K = 2 for the observed information,
// else 1. ws has list_rows_ws_doubles() doubles.
template <int K, bool Hess, bool Observed>
LAPLACE_HD_NOINLINE void list_spread_rows(const row_model_view& M, int i, const double* xl, const double* val, int S,
                                          double wi, const double* g1, const double* h2, double* gl, double* Hl,
                                          double* ws) {
  const smooth_set& Z = *M.smooths;
  const smooth_channel_list& L = Z.list[K];
  const int R = M.R, E = R + Z.n, NB = L.NB, N = L.size();
  const unit_list_values U = carve_list_values(Z, M.width, K, ws);
  list_values<K>(M, Z, i, xl, val, S, U);
  double* const A = U.rest;
  const double* const f[5] = {g1, h2, nullptr, nullptr, nullptr};
  list_chain_rule(L, R, E, Z.n, 1, Hess && Observed ? 2 : 1, f, U.zeta, U.out);
  for (int q = 0; q < NB; ++q) A[q] = 0.0;
  for (int q = 0; q < L.begin[2]; ++q) A[L.entry[q].x[0]] = U.out[q];
  spread_vector(U.col, -wi, A, gl);
  if constexpr (Hess) {
    for (int q = 0; q < NB * NB; ++q) A[q] = 0.0;
    if constexpr (Observed) {
      for (int q = L.begin[2]; q < L.begin[3]; ++q) {
        const int* const x = L.entry[q].x;
        A[x[0] * NB + x[1]] = A[x[1] * NB + x[0]] = -wi * U.out[q];
      }
    } else {
      double* const G = A + NB * NB;  // dp / db, E x NB
      for (int q = 0; q < E * NB; ++q) G[q] = 0.0;
      for (int q = 0; q < L.begin[2]; ++q) {
        const int b = L.entry[q].x[0];
        if (b < R) G[b * NB + b] = 1.0;
        for (int s = 0; s < Z.n; ++s) G[(R + s) * NB + b] = U.zeta[s * N + q];
      }
      for (int a = 0; a < NB; ++a)
        for (int b = 0; b < NB; ++b) {
          double t = 0.0;
          for (int p = 0; p < E; ++p)
            for (int r = 0; r < E; ++r)
              t += h2[p <= r ? packed_pair(p, r, E) : packed_pair(r, p, E)] * G[p * NB + a] * G[r * NB + b];
          A[a * NB + b] = t;
        }
    }
    spread_matrix(U.col, NB, A, U.pair, Hl);
  } else {
    (void)h2, (void)Hl, (void)N;
  }
}

}  // namespace laplace::engine::detail_smooths
