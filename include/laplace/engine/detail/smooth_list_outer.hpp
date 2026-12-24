#pragma once

// The contractions of a unit of an outer pass over the list of admissible entries (smooth_set.hpp), for a model with
// several smooth_of_value nodes. The quantities are those of detail_runtime::rt_outer_contract(); every sum over the
// bases runs over the entries that can differ from zero, each counted for its distinct orderings, and the sums over the
// coordinates run over the unit's columns. Included by runtime_outer.hpp.

namespace laplace::engine::detail_smooths {

// The number of distinct orderings of the sorted triple p <= q <= t
LAPLACE_HD int triple_orderings(int p, int q, int t) { return p == t ? 1 : (p == q || q == t ? 3 : 6); }

// Mq = B H B' over the bases, H the information's inverse on the unit's coordinates
LAPLACE_HD void bases_covariance(const row_model_view& M, int b, const unit_columns& C, int NB,
                                 const outer_information_view& Hi, double* pair, double* Mq) {
  for (int q = 0; q < C.n * NB; ++q) pair[q] = 0.0;
  for (int q = 0; q < NB * NB; ++q) Mq[q] = 0.0;
  for (int c = 0; c < C.n; ++c) {
    const int s1 = C.slot[c];
    if (s1 < 0) continue;
    for (int d = 0; d <= c; ++d) {
      const int s2 = C.slot[d];
      if (s2 < 0) continue;
      const double h = Hi(s1 >= s2 ? M.information_position(b, s1, s2) : M.information_position(b, s2, s1));
      for (int j = 0; j < C.bases(d); ++j) pair[c * NB + C.base[d] + j] += h * C.value(d)[j];
      if (c != d)
        for (int j = 0; j < C.bases(c); ++j) pair[d * NB + C.base[c] + j] += h * C.value(c)[j];
    }
  }
  for (int c = 0; c < C.n; ++c) {
    if (C.slot[c] < 0) continue;
    for (int j = 0; j < C.bases(c); ++j)
      for (int q = 0; q < NB; ++q) Mq[(C.base[c] + j) * NB + q] += C.value(c)[j] * pair[c * NB + q];
  }
}

// The third moment K_pqt = kappa[W_p, W_q, W_t] on p <= q <= t, packed, contracted one index at a time
LAPLACE_HD void bases_third_moment(int NB, int nJ, const double* Wp,
                                   const Kokkos::View<const double*, row_model_view::mem>& kappa, double* Kt, double* w2,
                                   double* w1) {
  constexpr int JC = outer_cumulant_vector_capacity;
  for (int j = 0; j < nJ; ++j)
    for (int k = 0; k < nJ; ++k)
      for (int t = 0; t < NB; ++t) {
        double v = 0.0;
        for (int l = 0; l < nJ; ++l) v += kappa((j * nJ + k) * nJ + l) * Wp[t * JC + l];
        w2[(j * JC + k) * NB + t] = v;
      }
  for (int j = 0; j < nJ; ++j)
    for (int q = 0; q < NB; ++q)
      for (int t = q; t < NB; ++t) {
        double v = 0.0;
        for (int k = 0; k < nJ; ++k) v += w2[(j * JC + k) * NB + t] * Wp[q * JC + k];
        w1[(j * NB + q) * NB + t] = v;
      }
  int x = 0;
  for (int p = 0; p < NB; ++p)
    for (int q = p; q < NB; ++q)
      for (int t = q; t < NB; ++t, ++x) {
        double v = 0.0;
        for (int j = 0; j < nJ; ++j) v += w1[(j * NB + q) * NB + t] * Wp[p * JC + j];
        Kt[x] = v;
      }
}

// One unit of an outer pass. val: the walk's values, stride S; o: the flat derivatives of the log-density in
// p = (eta, zeta) to Order (observed); K2p, K3p, K4p: the weighted expected information in p and its derivatives
// (expected). ws has list_outer_ws_doubles() doubles; the other arguments are those of rt_outer_contract().
template <int Order, marginal_determinant_information Info>
LAPLACE_HD_NOINLINE void list_outer_unit(
    const row_model_view& M, int i, int b, const double* xl, const double* val, int S, double wi, const double* o,
    const double* K2p, const double* K3p, const double* K4p, const outer_information_view& Hi,
    const outer_matrix_view& V, const Kokkos::View<const double*, row_model_view::mem>& third_cumulant, int nA, int nJ,
    const int* gi, double* tau, const detail_rows::scratch_rows& hd, const detail_rows::scratch_rows& rh, double* qq,
    const detail_rows::scratch_rows& vl, double* ph, double* h5, double* k5, double* xi_buf, double* ws) {
  constexpr bool observed = Info == marginal_determinant_information::observed;
  const smooth_set& Z = *M.smooths;
  const smooth_channel_list& L = Z.list[Order];
  const int R = M.R, E = R + Z.n, NB = L.NB, N = L.size();
  const unit_list_values U = carve_list_values(Z, M.width, Order, ws);
  const unit_columns& B = U.col;
  list_values<Order>(M, Z, i, xl, val, S, U);
  double* cur = U.rest;
  auto take = [&cur](int n) {
    double* const p = cur;
    cur += n;
    return p;
  };
  double* const Mq = take(NB * NB);
  double* const N4 = take(NB * NB);
  double* const C = take(NB * NB);
  double* const G5 = take(NB * NB);
  double* const K5 = take(NB * NB);
  double* const c3 = take(NB);
  double* const z = take(NB);
  double* const mp = take(NB);
  double* const F4 = take(NB);
  bases_covariance(M, b, B, NB, Hi, U.pair, Mq);
  for (int q = 0; q < NB; ++q) c3[q] = 0.0;
  // the directions carried to the bases
  const detail_rows::scratch_rows xi{xi_buf, NB};
  if constexpr (Order >= 4) {
    for (int dd = 0; dd < nA; ++dd)
      for (int p = 0; p < NB; ++p) xi[dd][p] = 0.0;
    for (int c = 0; c < B.n; ++c) {
      if (B.slot[c] < 0) continue;
      for (int j = 0; j < B.bases(c); ++j)
        for (int dd = 0; dd < nA; ++dd) xi[dd][B.base[c] + j] += B.value(c)[j] * vl[dd][B.slot[c]];
    }
    for (int q = 0; q < NB * NB; ++q) N4[q] = 0.0;
  }
  if constexpr (observed) {
    (void)K2p, (void)K3p, (void)K4p;
    const double* f[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    for (int m = 1; m <= Order; ++m) f[m - 1] = o + detail_runtime::rt_block_offset(E, m);
    list_chain_rule(L, R, E, Z.n, 3, Order, f, U.zeta, U.out);
    const double* const d = U.out;
    // third derivatives: the members t of an entry against the pair (p <= q) that is left
    for (int e = L.begin[3]; e < L.begin[4]; ++e) {
      const int* const x = L.entry[e].x;
      const double v = -wi * d[e];
      for (int k = 0; k < 3; ++k) {
        if (k > 0 && x[k] == x[k - 1]) continue;
        const int p = x[k == 0 ? 1 : 0], q = x[k == 2 ? 1 : 2];
        c3[x[k]] += (p == q ? 1.0 : 2.0) * v * Mq[p * NB + q];
      }
    }
    if constexpr (Order >= 4) {
      for (int dd = 0; dd < nA; ++dd) {
        for (int q = 0; q < NB * NB; ++q) C[q] = 0.0;
        for (int e = L.begin[3]; e < L.begin[4]; ++e) {
          const int* const x = L.entry[e].x;
          const double v = -wi * d[e];
          for (int k = 0; k < 3; ++k) {
            if (k > 0 && x[k] == x[k - 1]) continue;
            C[x[k == 0 ? 1 : 0] * NB + x[k == 2 ? 1 : 2]] += v * xi[dd][x[k]];
          }
        }
        for (int p = 0; p < NB; ++p)
          for (int q = p + 1; q < NB; ++q) C[q * NB + p] = C[p * NB + q];
        spread_matrix(B, NB, C, U.pair, hd[dd]);
      }
      // fourth derivatives: the pairs (t <= u) of an entry against the pair that is left
      for (int e = L.begin[4]; e < L.begin[5]; ++e) {
        const int* const x = L.entry[e].x;
        for (int k = 0; k < 4; ++k) {
          if (k > 0 && x[k] == x[k - 1]) continue;
          for (int l = k + 1; l < 4; ++l) {
            if (l > k + 1 && x[l] == x[l - 1]) continue;
            int r[2], n = 0;
            for (int j = 0; j < 4; ++j)
              if (j != k && j != l) r[n++] = x[j];
            N4[x[k] * NB + x[l]] += (r[0] == r[1] ? 1.0 : 2.0) * d[e] * Mq[r[0] * NB + r[1]];
          }
        }
      }
      for (int t = 0; t < NB; ++t)
        for (int u = t; u < NB; ++u) N4[t * NB + u] = N4[u * NB + t] = -wi * N4[t * NB + u];
    }
    if constexpr (Order >= 4) {
      if (Order == 5 || nJ > 0) {
        double* const Wp = take(NB * outer_cumulant_vector_capacity);
        double* const Kt = take(NB * (NB + 1) * (NB + 2) / 6);
        double* const w2 = take(outer_cumulant_vector_capacity * outer_cumulant_vector_capacity * NB);
        double* const w1 = take(outer_cumulant_vector_capacity * NB * NB);
        constexpr int JC = outer_cumulant_vector_capacity;
        for (int p = 0; p < NB; ++p) {
          mp[p] = 0.0;
          for (int j = 0; j < nJ; ++j) Wp[p * JC + j] = 0.0;
        }
        for (int c = 0; c < B.n; ++c) {
          const int s = B.slot[c];
          if (s < 0) continue;
          for (int k = 0; k < B.bases(c); ++k) {
            const int p = B.base[c] + k;
            const double v = B.value(c)[k];
            mp[p] += v * V(gi[s], nA);
            for (int j = 0; j < nJ; ++j) Wp[p * JC + j] += v * V(gi[s], nA + 1 + j);
          }
        }
        if (nJ > 0) bases_third_moment(NB, nJ, Wp, third_cumulant, Kt, w2, w1);
        // E3 and m x M summed over the orderings of a sorted triple, divided by their number
        auto mean_covariance = [&](int p, int q, int t) {
          return mp[p] * Mq[q * NB + t] + mp[q] * Mq[p * NB + t] + mp[t] * Mq[p * NB + q];
        };
        auto cumulant = [&](int p, int q, int t) {
          const int x[3] = {p, q, t};
          return nJ > 0 ? Kt[detail_runtime::rt_packed_position(x, 3, NB)] : 0.0;
        };
        if (nJ > 0) {
          for (int q = 0; q < NB; ++q) F4[q] = 0.0;
          for (int e = L.begin[4]; e < L.begin[5]; ++e) {
            const int* const x = L.entry[e].x;
            for (int k = 0; k < 4; ++k) {
              if (k > 0 && x[k] == x[k - 1]) continue;
              const int p = x[k == 0 ? 1 : 0], q = x[k <= 1 ? 2 : 1], t = x[k == 3 ? 2 : 3];
              F4[x[k]] += triple_orderings(p, q, t) * d[e] * (mean_covariance(p, q, t) + cumulant(p, q, t));
            }
          }
          spread_vector(B, -wi, F4, ph);
        }
        if constexpr (Order == 5) {
          for (int q = 0; q < NB * NB; ++q) G5[q] = 0.0, K5[q] = 0.0;
          for (int e = L.begin[5]; e < L.begin[6]; ++e) {
            const int* const x = L.entry[e].x;
            for (int k = 0; k < 5; ++k) {
              if (k > 0 && x[k] == x[k - 1]) continue;
              for (int l = k + 1; l < 5; ++l) {
                if (l > k + 1 && x[l] == x[l - 1]) continue;
                int r[3], n = 0;
                for (int j = 0; j < 5; ++j)
                  if (j != k && j != l) r[n++] = x[j];
                const double v = -wi * triple_orderings(r[0], r[1], r[2]) * d[e];
                G5[x[k] * NB + x[l]] += v * mean_covariance(r[0], r[1], r[2]) / 3.0;
                K5[x[k] * NB + x[l]] += v * cumulant(r[0], r[1], r[2]);
              }
            }
          }
          int ab = 0;
          for (int da = 0; da < nA; ++da)
            for (int db = da; db < nA; ++db, ++ab)
              for (int u = 0; u < NB; ++u)
                for (int v = u; v < NB; ++v) {
                  const double xx = u == v ? xi[da][u] * xi[db][u] : xi[da][u] * xi[db][v] + xi[da][v] * xi[db][u];
                  h5[ab] += G5[u * NB + v] * xx, k5[ab] += K5[u * NB + v] * xx;
                }
        }
      }
    }
  } else {
    // the expected information in the bases: p along the list, scattered into flat values, then the dense core
    (void)o, (void)z;
    const int NP = NB * (NB + 1) / 2, NPp = E * (E + 1) / 2, SP = detail_runtime::rt_value_stride(NB, Order - 1);
    double* const pz = take(E * SP);
    const double* pin[row_predictor_capacity + smooth_set_capacity];
    for (int q = 0; q < E * SP; ++q) pz[q] = 0.0;
    for (int p = 0; p < E; ++p) {
      pin[p] = pz + p * SP;
      if (p < R) pz[p * SP + 1 + p] = 1.0;
    }
    for (int m = 1; m < Order; ++m)
      for (int e = L.begin[m]; e < L.begin[m + 1]; ++e) {
        const int at = detail_runtime::rt_block_offset(NB, m) + detail_runtime::rt_packed_position(L.entry[e].x, m, NB);
        for (int s = 0; s < Z.n; ++s) pz[(R + s) * SP + at] = U.zeta[s * N + e];
      }
    double* const K3 = take(NP * NB);
    double* const K4 = take(Order == 4 ? NP * NP : 0);
    auto i0 = [K2p](int x) { return K2p[x]; };
    auto i1 = [K3p, E](int x, int c) { return K3p[x * E + c]; };
    auto i2 = [K4p, NPp](int x, int ce) { return K4p[x * NPp + ce]; };
    detail_runtime::rt_expected_info_core<Order>(NB, E, i0, i1, i2, pin, 1.0, K3, K4, cur);
    for (int p = 0; p < NB; ++p)
      for (int q = p; q < NB; ++q)
        for (int t = 0; t < NB; ++t)
          c3[t] += (p == q ? 1.0 : 2.0) * K3[packed_pair(p, q, NB) * NB + t] * Mq[p * NB + q];
    if constexpr (Order >= 4) {
      for (int dd = 0; dd < nA; ++dd) {
        for (int p = 0; p < NB; ++p)
          for (int q = p; q < NB; ++q) {
            double v = 0.0;
            for (int t = 0; t < NB; ++t) v += K3[packed_pair(p, q, NB) * NB + t] * xi[dd][t];
            C[p * NB + q] = C[q * NB + p] = v;
          }
        spread_matrix(B, NB, C, U.pair, hd[dd]);
      }
      for (int p = 0; p < NB; ++p)
        for (int q = p; q < NB; ++q) {
          const double m = (p == q ? 1.0 : 2.0) * Mq[p * NB + q];
          const double* const k4 = K4 + packed_pair(p, q, NB) * NP;
          for (int t = 0, x = 0; t < NB; ++t)
            for (int u = t; u < NB; ++u, ++x) N4[t * NB + u] += m * k4[x];
        }
      for (int t = 0; t < NB; ++t)
        for (int u = t + 1; u < NB; ++u) N4[u * NB + t] = N4[t * NB + u];
    }
  }
  spread_vector(B, 1.0, c3, tau);
  if constexpr (Order >= 4) {
    int ab = 0;
    for (int da = 0; da < nA; ++da)
      for (int db = da; db < nA; ++db, ++ab) {
        double v = 0.0;
        for (int t = 0; t < NB; ++t)
          for (int u = 0; u < NB; ++u) v += N4[t * NB + u] * xi[da][t] * xi[db][u];
        qq[ab] += v;
        if constexpr (observed) {
          for (int q = 0; q < NB; ++q) z[q] = 0.0;
          for (int e = L.begin[3]; e < L.begin[4]; ++e) {
            const int* const x = L.entry[e].x;
            const double w = -wi * U.out[e];
            for (int k = 0; k < 3; ++k) {
              if (k > 0 && x[k] == x[k - 1]) continue;
              const int p = x[k == 0 ? 1 : 0], q = x[k == 2 ? 1 : 2];
              z[x[k]] += w * (p == q ? xi[da][p] * xi[db][p] : xi[da][p] * xi[db][q] + xi[da][q] * xi[db][p]);
            }
          }
          spread_vector(B, 1.0, z, rh[ab]);
        }
      }
  } else {
    (void)N4, (void)C, (void)hd, (void)rh, (void)qq, (void)vl, (void)xi_buf;
  }
  (void)G5, (void)K5, (void)F4, (void)mp, (void)V, (void)third_cumulant, (void)gi, (void)nJ, (void)nA, (void)ph,
      (void)h5, (void)k5, (void)z;
}

}  // namespace laplace::engine::detail_smooths
