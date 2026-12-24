#pragma once

// Run-time node layer for the outer passes: E and P are run-time integers and every R-dependent
// array lives in a caller-supplied workspace instead of on the thread stack.
// Included by outer_rows.hpp after namespace detail_outer is complete.

namespace laplace::engine {
namespace detail_runtime {

// Unit derivative tensors in R linear predictors, with R and observed stored at run time.
struct rt_unit_tensors {
  const double* d3 = nullptr;
  const double* d4 = nullptr;
  const double* d5 = nullptr;
  double s3 = 1.0, s5 = 1.0;
  int R = 0;
  bool observed = true;

  LAPLACE_HD double l3(int p, int q, int t) const {
    if (observed) {
      const int x[3] = {p, q, t};
      return s3 * d3[rt_any_position(x, 3, R)];
    }
    return d3[packed_pair(p, q, R) * R + t];
  }

  LAPLACE_HD double l4(int p, int q, int t, int u) const {
    if (observed) {
      const int x[4] = {p, q, t, u};
      return d4[rt_any_position(x, 4, R)];
    }
    return d4[packed_pair(p, q, R) * (R * (R + 1) / 2) + (t <= u ? packed_pair(t, u, R) : packed_pair(u, t, R))];
  }

  LAPLACE_HD double l5(int p, int q, int t, int u, int v) const {
    const int x[5] = {p, q, t, u, v};
    return s5 * d5[rt_any_position(x, 5, R)];
  }
};

// Run-time port of detail_outer::expected_info_core: computes the first (K3) and, at order 4,
// second (K4) derivatives of w * J' I(theta) J in the R linear predictors using workspace cw.
template <int Order, class I0F, class I1F, class I2F>
LAPLACE_HD void rt_expected_info_core(int R, int P, const I0F& i0, const I1F& i1, const I2F& i2,
                                      const double* const* pin, double w, double* K3, double* K4, double* cw) {
  double* const G = cw;
  double* const B = G + P * R;
  double* const A1 = B + P * R * R;
  double* const U = A1 + P * P * R;
  double* const U1 = U + P * R;
  double* const A2 = U1 + P * R * R;
  const int off2 = rt_block_offset(R, 2);
  for (int j = 0; j < P; ++j)
    for (int p = 0; p < R; ++p) {
      G[j * R + p] = pin[j][1 + p];
      for (int t = p; t < R; ++t) {
        const double b = pin[j][off2 + packed_pair(p, t, R)];
        B[(j * R + p) * R + t] = B[(j * R + t) * R + p] = b;
      }
    }
  auto jk = [P](int j, int k) { return j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P); };
  // I'_jk,t
  for (int j = 0; j < P; ++j)
    for (int k = j; k < P; ++k)
      for (int t = 0; t < R; ++t) {
        double v = 0.0;
        for (int c = 0; c < P; ++c) v += i1(jk(j, k), c) * G[c * R + t];
        A1[(j * P + k) * R + t] = A1[(k * P + j) * R + t] = v;
      }
  // U[j][q] = sum_k I_jk th_k,q and U1[j][q][t] = sum_k I'_jk,t th_k,q
  for (int j = 0; j < P; ++j)
    for (int q = 0; q < R; ++q) {
      double v = 0.0;
      for (int k = 0; k < P; ++k) v += i0(jk(j, k)) * G[k * R + q];
      U[j * R + q] = v;
      for (int t = 0; t < R; ++t) {
        double z = 0.0;
        for (int k = 0; k < P; ++k) z += A1[(j * P + k) * R + t] * G[k * R + q];
        U1[(j * R + q) * R + t] = z;
      }
    }
  for (int p = 0; p < R; ++p)
    for (int q = p; q < R; ++q)
      for (int t = 0; t < R; ++t) {
        double v = 0.0;
        for (int j = 0; j < P; ++j)
          v += G[j * R + p] * U1[(j * R + q) * R + t] + B[(j * R + p) * R + t] * U[j * R + q] +
               B[(j * R + q) * R + t] * U[j * R + p];
        K3[packed_pair(p, q, R) * R + t] = w * v;
      }
  if constexpr (Order == 4) {
    const int NP = R * (R + 1) / 2;
    const int off3 = rt_block_offset(R, 3);
    for (int t = 0; t < R; ++t)
      for (int u = t; u < R; ++u) {
        // A2_jk = I''_jk,tu
        for (int j = 0; j < P; ++j)
          for (int k = j; k < P; ++k) {
            double v = 0.0;
            for (int c = 0; c < P; ++c) {
              v += i1(jk(j, k), c) * B[(c * R + t) * R + u];
              for (int e = 0; e < P; ++e)
                v += i2(jk(j, k), c <= e ? packed_pair(c, e, P) : packed_pair(e, c, P)) * G[c * R + t] * G[e * R + u];
            }
            A2[j * P + k] = A2[k * P + j] = v;
          }
        for (int p = 0; p < R; ++p)
          for (int q = p; q < R; ++q) {
            const int xp[3] = {p, t, u}, xq[3] = {q, t, u};
            const int ip = rt_any_position(xp, 3, R), iq = rt_any_position(xq, 3, R);
            double v = 0.0;
            for (int j = 0; j < P; ++j)
              for (int k = 0; k < P; ++k) {
                const double i0v = i0(jk(j, k));
                v += A2[j * P + k] * G[j * R + p] * G[k * R + q];
                v += A1[(j * P + k) * R + t] *
                     (B[(j * R + p) * R + u] * G[k * R + q] + G[j * R + p] * B[(k * R + q) * R + u]);
                v += A1[(j * P + k) * R + u] *
                     (B[(j * R + p) * R + t] * G[k * R + q] + G[j * R + p] * B[(k * R + q) * R + t]);
                v += i0v * (pin[j][off3 + ip] * G[k * R + q] + B[(j * R + p) * R + t] * B[(k * R + q) * R + u] +
                            B[(j * R + p) * R + u] * B[(k * R + q) * R + t] + G[j * R + p] * pin[k][off3 + iq]);
              }
            K4[packed_pair(p, q, R) * NP + packed_pair(t, u, R)] = w * v;
          }
      }
  } else {
    (void)A2, (void)K4, (void)i2;
  }
}

// The entries a unit's contractions run over: the design entries (kc == 0), or a smooth unit's leaf list
// (detail_rows::smooth_unit_rows): the W design entries, then kc * w channel entries, entry W + k w + m on local
// slot cf + first[k] + m with value r[k * smooth_row_capacity + m] and base RL + k.
struct rt_unit_leaves {
  const row_model_view* M = nullptr;
  int i = 0, W = 0, kc = 0, w = 1, cf = 0, RL = 0;
  const int* first = nullptr;
  const double* r = nullptr;
  LAPLACE_HD int n() const { return W + kc * w; }
  LAPLACE_HD int slot(int e) const { return e < W ? M->design_slot(i, e) : cf + first[(e - W) / w] + (e - W) % w; }
  LAPLACE_HD double value(int e) const {
    return e < W ? M->design_value(i, e) : r[((e - W) / w) * smooth_row_capacity + (e - W) % w];
  }
  LAPLACE_HD int base(int e) const { return e < W ? M->entry_predictor(e) : RL + (e - W) / w; }
};

LAPLACE_HD rt_unit_leaves rt_design_leaves(const row_model_view& M, int i) {
  rt_unit_leaves lv;
  lv.M = &M;
  lv.i = i;
  lv.W = M.width;
  lv.kc = 0;
  lv.w = 1;
  return lv;
}

template <int KC>
LAPLACE_HD rt_unit_leaves rt_smooth_leaves(const detail_rows::smooth_unit_rows<KC>& SU) {
  rt_unit_leaves lv;
  lv.M = SU.M;
  lv.i = SU.i;
  lv.W = SU.W;
  lv.kc = KC;
  lv.w = SU.w;
  lv.cf = SU.cf;
  lv.RL = SU.RL;
  lv.first = SU.first;
  lv.r = &SU.r[0][0];
  return lv;
}

// Run-time port of the unit contractions for an outer pass: all R-dependent arrays are carved from cw
// in the order counted by rt_outer_contract_ws_doubles.
template <int Order, marginal_determinant_information Info>
LAPLACE_HD_NOINLINE void rt_outer_contract(
    const row_model_view& M, int i, int b, const rt_unit_leaves& LV, const rt_unit_tensors& T, double w4,
    const outer_information_view& Hi, const outer_matrix_view& V,
    const Kokkos::View<const double*, row_model_view::mem>& third_cumulant, int nA, int nJ, const int* gi,
    double* tau, const detail_rows::scratch_rows& hd, const detail_rows::scratch_rows& rh, double* qq,
    const detail_rows::scratch_rows& vl, double* ph, double* h5, double* k5, double* xi_buf, double* cw) {
  (void)i;
  const int R = T.R;
  const int NP2 = R * (R + 1) / 2;
  constexpr bool observed = Info == marginal_determinant_information::observed;
  double* cur = cw;
  double* const L3c = cur;
  cur += NP2 * R;
  double* const Mq = cur;
  cur += R * R;
  double* const c3 = cur;
  cur += R;
  // L3 once per unit on (p <= q, t), pair-major.
  if constexpr (observed) {
    for (int a3 = 0; a3 < R; ++a3)
      for (int b3 = a3; b3 < R; ++b3)
        for (int c3i = b3; c3i < R; ++c3i) {
          const int t3[3] = {a3, b3, c3i};
          const double v = T.s3 * T.d3[rt_packed_position(t3, 3, R)];
          L3c[packed_pair(a3, b3, R) * R + c3i] = v;
          L3c[packed_pair(a3, c3i, R) * R + b3] = v;
          L3c[packed_pair(b3, c3i, R) * R + a3] = v;
        }
  } else {
    for (int p = 0; p < R; ++p)
      for (int q = p; q < R; ++q)
        for (int t = 0; t < R; ++t) L3c[packed_pair(p, q, R) * R + t] = T.l3(p, q, t);
  }
  // M_pq over the pairs of design entries, each unordered pair once (M is symmetric).
  for (int p = 0; p < R; ++p)
    for (int q = 0; q < R; ++q) Mq[p * R + q] = 0.0;
  for (int e1 = 0; e1 < LV.n(); ++e1) {
    const int s1 = LV.slot(e1);
    if (s1 < 0) continue;
    const double v1 = LV.value(e1);
    const int p1 = LV.base(e1);
    for (int e2 = 0; e2 <= e1; ++e2) {
      const int s2 = LV.slot(e2);
      if (s2 < 0) continue;
      const double h = Hi(s1 >= s2 ? M.information_position(b, s1, s2) : M.information_position(b, s2, s1));
      const double c = v1 * LV.value(e2) * h;
      const int p2 = LV.base(e2);
      Mq[p1 * R + p2] += c;
      if (e2 != e1) Mq[p2 * R + p1] += c;
    }
  }
  for (int t = 0; t < R; ++t) {
    double v = 0.0;
    for (int p = 0; p < R; ++p)
      for (int q = p; q < R; ++q) v += (p == q ? 1.0 : 2.0) * L3c[packed_pair(p, q, R) * R + t] * Mq[p * R + q];
    c3[t] = v;
  }
  for (int e = 0; e < LV.n(); ++e) {
    const int s = LV.slot(e);
    if (s >= 0) tau[s] += LV.value(e) * c3[LV.base(e)];
  }
  if constexpr (Order >= 4) {
    const detail_rows::scratch_rows xi{xi_buf, R};
    for (int dd = 0; dd < nA; ++dd)
      for (int p = 0; p < R; ++p) xi[dd][p] = 0.0;
    for (int e = 0; e < LV.n(); ++e) {
      const int s = LV.slot(e);
      if (s < 0) continue;
      const double v = LV.value(e);
      const int p = LV.base(e);
      for (int dd = 0; dd < nA; ++dd) xi[dd][p] += v * vl[dd][s];
    }
    double* const L4c = cur;
    cur += NP2 * NP2;
    double* const N4 = cur;
    cur += R * R;
    double* const z = cur;
    cur += R;
    double* const C = cur;
    cur += R * R;
    constexpr int JC = outer_cumulant_vector_capacity;
    const int NT3 = (R + 2) * (R + 1) * R / 6;
    double* const mp = cur;
    cur += R;
    double* const Wp = cur;
    cur += R * JC;
    double* const Kt = cur;
    cur += NT3;
    double* const Ktc = cur;
    cur += NP2 * R;
    double* const E3s = cur;
    cur += NP2 * R;
    double* const F4 = cur;
    cur += R;
    // L4 once per unit on (p <= q, t <= u), pair-major.
    if constexpr (observed) {
      for (int x0 = 0; x0 < R; ++x0)
        for (int x1 = x0; x1 < R; ++x1)
          for (int x2 = x1; x2 < R; ++x2)
            for (int x3 = x2; x3 < R; ++x3) {
              const int t4[4] = {x0, x1, x2, x3};
              const double v = T.d4[rt_packed_position(t4, 4, R)];
              const int p01 = packed_pair(x0, x1, R), p23 = packed_pair(x2, x3, R);
              const int p02 = packed_pair(x0, x2, R), p13 = packed_pair(x1, x3, R);
              const int p03 = packed_pair(x0, x3, R), p12 = packed_pair(x1, x2, R);
              L4c[p01 * NP2 + p23] = L4c[p23 * NP2 + p01] = v;
              L4c[p02 * NP2 + p13] = L4c[p13 * NP2 + p02] = v;
              L4c[p03 * NP2 + p12] = L4c[p12 * NP2 + p03] = v;
            }
    } else {
      for (int p = 0; p < R; ++p)
        for (int q = p; q < R; ++q)
          for (int t = 0; t < R; ++t)
            for (int u = t; u < R; ++u) L4c[packed_pair(p, q, R) * NP2 + packed_pair(t, u, R)] = T.l4(p, q, t, u);
    }
    // N4_tu = sum_pq L4_pqtu M_pq, on t <= u.
    for (int t = 0; t < R; ++t)
      for (int u = t; u < R; ++u) {
        double v = 0.0;
        for (int p = 0; p < R; ++p)
          for (int q = p; q < R; ++q)
            v += (p == q ? 1.0 : 2.0) * L4c[packed_pair(p, q, R) * NP2 + packed_pair(t, u, R)] * Mq[p * R + q];
        N4[t * R + u] = N4[u * R + t] = w4 * v;
      }
    int ab = 0;
    for (int da = 0; da < nA; ++da)
      for (int db = da; db < nA; ++db, ++ab) {
        double qv = 0.0;
        for (int t = 0; t < R; ++t) {
          double v = 0.0;
          if constexpr (observed) {
            for (int p = 0; p < R; ++p)
              for (int q = p; q < R; ++q)
                v += L3c[packed_pair(p, q, R) * R + t] *
                     (p == q ? xi[da][p] * xi[db][p] : xi[da][p] * xi[db][q] + xi[da][q] * xi[db][p]);
          }
          z[t] = v;
          for (int u = 0; u < R; ++u) qv += N4[t * R + u] * xi[da][t] * xi[db][u];
        }
        qq[ab] += qv;
        if constexpr (observed) {
          for (int e = 0; e < LV.n(); ++e) {
            const int s = LV.slot(e);
            if (s >= 0) rh[ab][s] += LV.value(e) * z[LV.base(e)];
          }
        }
      }
    for (int dd = 0; dd < nA; ++dd) {
      for (int p = 0; p < R; ++p)
        for (int q = p; q < R; ++q) {
          double v = 0.0;
          for (int t = 0; t < R; ++t) v += L3c[packed_pair(p, q, R) * R + t] * xi[dd][t];
          C[p * R + q] = C[q * R + p] = v;
        }
      for (int e1 = 0; e1 < LV.n(); ++e1) {
        const int s1 = LV.slot(e1);
        if (s1 < 0) continue;
        const double v1 = LV.value(e1);
        const int p1 = LV.base(e1);
        for (int e2 = 0; e2 <= e1; ++e2) {
          const int s2 = LV.slot(e2);
          if (s2 < 0) continue;
          double c = v1 * LV.value(e2) * C[p1 * R + LV.base(e2)];
          if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
          hd[dd][s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
        }
      }
    }
    if (Order == 5 || nJ > 0) {
      // m_p and W_pj from the columns of V after the directions, then K_pqt = kappa[W, W, W].
      for (int p = 0; p < R; ++p) {
        mp[p] = 0.0;
        for (int j = 0; j < nJ; ++j) Wp[p * JC + j] = 0.0;
      }
      for (int e = 0; e < LV.n(); ++e) {
        const int s = LV.slot(e);
        if (s < 0) continue;
        const double v = LV.value(e);
        const int p = LV.base(e);
        mp[p] += v * V(gi[s], nA);
        for (int j = 0; j < nJ; ++j) Wp[p * JC + j] += v * V(gi[s], nA + 1 + j);
      }
      for (int x = 0; x < NT3; ++x) Kt[x] = 0.0;
      for (int j = 0; j < nJ; ++j)
        for (int k = 0; k < nJ; ++k)
          for (int l = 0; l < nJ; ++l) {
            const double kap = third_cumulant((j * nJ + k) * nJ + l);
            if (kap == 0.0) continue;
            for (int p = 0; p < R; ++p)
              for (int q = p; q < R; ++q) {
                const double pq = kap * Wp[p * JC + j] * Wp[q * JC + k];
                for (int t = q; t < R; ++t) {
                  const int t3[3] = {p, q, t};
                  Kt[rt_packed_position(t3, 3, R)] += pq * Wp[t * JC + l];
                }
              }
          }
      // Scatter Kt to pair-major Ktc once per unit.
      for (int a3 = 0; a3 < R; ++a3)
        for (int b3 = a3; b3 < R; ++b3)
          for (int c3i = b3; c3i < R; ++c3i) {
            const int t3[3] = {a3, b3, c3i};
            const double v = Kt[rt_packed_position(t3, 3, R)];
            Ktc[packed_pair(a3, b3, R) * R + c3i] = v;
            Ktc[packed_pair(a3, c3i, R) * R + b3] = v;
            Ktc[packed_pair(b3, c3i, R) * R + a3] = v;
          }
      // Fourth derivatives against the third moment E3_pqt = 3 m_p M_qt + K_pqt.
      if (nJ > 0) {
        for (int p = 0; p < R; ++p)
          for (int q = p; q < R; ++q)
            for (int t = 0; t < R; ++t) {
              const double kt = Ktc[packed_pair(p, q, R) * R + t];
              E3s[packed_pair(p, q, R) * R + t] = p == q ? 3.0 * mp[p] * Mq[p * R + t] + kt
                                                         : 3.0 * (mp[p] * Mq[q * R + t] + mp[q] * Mq[p * R + t]) + 2.0 * kt;
            }
        for (int u = 0; u < R; ++u) {
          double f = 0.0;
          for (int pq = 0; pq < NP2; ++pq)
            for (int t = 0; t < R; ++t)
              f += L4c[pq * NP2 + (t <= u ? packed_pair(t, u, R) : packed_pair(u, t, R))] * E3s[pq * R + t];
          F4[u] = w4 * f;
        }
        for (int e = 0; e < LV.n(); ++e) {
          const int s = LV.slot(e);
          if (s >= 0) ph[s] += LV.value(e) * F4[LV.base(e)];
        }
      }
      if constexpr (Order == 5) {
        double* const G5 = cur;
        cur += R * R;
        double* const K5 = cur;
        cur += R * R;
        // G5_uv = sum_pqt L5_pqtuv M_pq m_t and K5_uv = sum_pqt L5_pqtuv K_pqt, on u <= v and p <= q.
        for (int u = 0; u < R; ++u)
          for (int v = u; v < R; ++v) {
            double g = 0.0, k = 0.0;
            for (int p = 0; p < R; ++p)
              for (int q = p; q < R; ++q) {
                double gt = 0.0, kt = 0.0;
                for (int t = 0; t < R; ++t) {
                  const double l5 = T.l5(p, q, t, u, v);
                  gt += l5 * mp[t];
                  kt += l5 * Ktc[packed_pair(p, q, R) * R + t];
                }
                const double f = p == q ? 1.0 : 2.0;
                g += f * Mq[p * R + q] * gt, k += f * kt;
              }
            G5[u * R + v] = G5[v * R + u] = g, K5[u * R + v] = K5[v * R + u] = k;
          }
        int ab5 = 0;
        for (int da = 0; da < nA; ++da)
          for (int db = da; db < nA; ++db, ++ab5) {
            double hv = 0.0, kv = 0.0;
            for (int u = 0; u < R; ++u)
              for (int v = 0; v < R; ++v) {
                const double xx = xi[da][u] * xi[db][v];
                hv += G5[u * R + v] * xx, kv += K5[u * R + v] * xx;
              }
            h5[ab5] += hv, k5[ab5] += kv;
          }
      } else {
        (void)h5, (void)k5;
      }
    } else {
      (void)h5, (void)k5;
    }
    if constexpr (!observed) {
      (void)rh;
    }
  } else {
    (void)w4, (void)V, (void)third_cumulant, (void)nA, (void)nJ, (void)gi, (void)hd, (void)rh, (void)qq, (void)vl,
        (void)ph, (void)h5, (void)k5, (void)xi_buf;
  }
}

// Run-time port of detail_outer::smooth_outer_unit<Rp, Order, Info>: o (observed: the flat value over Rp at Order
// holding the derivatives of l in p), K2p, K3p, K4p (expected: w K_p and its derivatives in p, as
// rt_outer_backward lays them out over Rp) to the NB = Rp - 1 + Order bases, then rt_outer_contract over NB with
// the smooth leaf list. sw is the area after K2p counted by rt_smooth_outer_ws_doubles, carved in this order: pz
// (Rp values over NB at Order), gh (Order values over Rp at Order), work (rt_chain_work_doubles(Rp > 3 ? Rp : 3)),
// ob (one value over NB at Order), K3b (NP2b * NB), K4b (NP2b * NP2b, Order >= 4 only), core (expected only:
// rt_expected_core_ws_doubles(NB, Rp, Order)), cw (rt_outer_contract_ws_doubles(NB, Order, observed)).
template <int Order, marginal_determinant_information Info>
LAPLACE_HD_NOINLINE void rt_smooth_outer_unit(
    const row_model_view& M, int i, int b, const double* xl, const double* u, int Rp, double wi, const double* o,
    const double* K2p, const double* K3p, const double* K4p, const outer_information_view& Hi,
    const outer_matrix_view& V, const Kokkos::View<const double*, row_model_view::mem>& third_cumulant, int nA,
    int nJ, const int* gi, double* tau, const detail_rows::scratch_rows& hd, const detail_rows::scratch_rows& rh,
    double* qq, const detail_rows::scratch_rows& vl, double* ph, double* h5, double* k5, double* xi_buf, double* sw) {
  constexpr bool observed = Info == marginal_determinant_information::observed;
  const int RL = Rp - 1, NB = RL + Order;
  const int NP2b = NB * (NB + 1) / 2;
  const int SNB = rt_value_stride(NB, Order);
  const int SRp = rt_value_stride(Rp, Order);
  double* cur = sw;
  double* const pz = cur;
  cur += Rp * SNB;
  double* const gh = cur;
  cur += Order * SRp;
  double* const work = cur;
  cur += rt_chain_work_doubles(Rp > 3 ? Rp : 3);
  double* const ob = cur;
  cur += SNB;
  double* const K3b = cur;
  cur += NP2b * NB;
  double* const K4b = cur;
  if constexpr (Order >= 4) {
    cur += NP2b * NP2b;
  }
  double* const core = cur;
  if constexpr (!observed) {
    cur += rt_expected_core_ws_doubles(NB, Rp, Order);
  }
  double* const cw = cur;
  detail_rows::smooth_unit_rows<Order> SU;
  detail_rows::smooth_unit_rows_at<Order>(M, i, RL, u[0], xl, SU);
  const double* pin[row_predictor_capacity + 1];
  rt_smooth_p_inputs<Order>(Rp, u, SU, pz, pin, gh, work);
  rt_unit_tensors T;
  T.R = NB;
  T.observed = observed;
  double w4 = 1.0;
  if constexpr (observed) {
    (void)K2p, (void)K3p, (void)K4p, (void)K3b, (void)K4b, (void)core;
    const double* f[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    for (int j = 0; j < Order; ++j) f[j] = o + rt_block_offset(Rp, j + 1);
    for (int m = 3; m <= Order; ++m)
      rt_chain_rule_order(m, NB, Rp, pin, f, ob + rt_block_offset(NB, m), work);
    T.d3 = ob + rt_block_offset(NB, 3), T.s3 = -wi;
    if constexpr (Order >= 4) {
      T.d4 = ob + rt_block_offset(NB, 4);
    }
    if constexpr (Order == 5) {
      T.d5 = ob + rt_block_offset(NB, 5), T.s5 = -wi;
    }
    w4 = -wi;
  } else {
    (void)o, (void)ob;
    const int NPp = Rp * (Rp + 1) / 2;
    auto i0 = [K2p](int x) { return K2p[x]; };
    auto i1 = [K3p, Rp](int x, int c) { return K3p[x * Rp + c]; };
    if constexpr (Order == 4) {
      auto i2 = [K4p, NPp](int x, int ce) { return K4p[x * NPp + ce]; };
      rt_expected_info_core<Order>(NB, Rp, i0, i1, i2, pin, 1.0, K3b, K4b, core);
    } else {
      (void)K4p, (void)NPp;
      auto i2 = [](int, int) { return 0.0; };
      rt_expected_info_core<Order>(NB, Rp, i0, i1, i2, pin, 1.0, K3b, K4b, core);
    }
    T.d3 = K3b, T.d4 = K4b;
  }
  rt_outer_contract<Order, Info>(M, i, b, rt_smooth_leaves(SU), T, w4, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh,
                                 qq, vl, ph, h5, k5, xi_buf, cw);
}

}  // namespace detail_runtime
}  // namespace laplace::engine

// a model with several smooths: the contractions over the list of entries
#include <laplace/engine/detail/smooth_list_outer.hpp>

namespace laplace::engine {
namespace detail_runtime {

// Run-time port of detail_layer::outer_backward_at: carries the distribution's derivatives or expected
// information tensors from theta to the E directions, then runs rt_smooth_outer_unit in a smooth model
// or rt_outer_contract over the design entries otherwise, in the trailing part of workspace ws.
template <int Order, marginal_determinant_information Info>
LAPLACE_HD_NOINLINE void rt_outer_backward(
    const row_model_view& M, int i, int b, const double* xl, int P, double* ws, double wi, const double* const* d,
    const double* i0, const double* i1, const double* i2, const outer_information_view& Hi,
    const outer_matrix_view& V, const Kokkos::View<const double*, row_model_view::mem>& third_cumulant, int nA,
    int nJ, const int* gi, double* tau, const detail_rows::scratch_rows& hd, const detail_rows::scratch_rows& rh,
    double* qq, const detail_rows::scratch_rows& vl, double* ph, double* h5, double* k5, double* xi_buf) {
  constexpr bool observed = Info == marginal_determinant_information::observed;
  const bool smooth = M.smooth_node >= 0;
  const int E = M.R + M.n_smooths;
  const int NP2 = E * (E + 1) / 2;
  const int S = rt_value_stride(E, Order);
  double* const work = ws + (E + M.n_nodes) * S;
  double* cur = ws + rt_forward_ws_doubles(E, M.n_nodes, Order, P);
  double* const o = cur;
  cur += S;
  double* const K3p = cur;
  cur += NP2 * E;
  double* const K4p = cur;
  if constexpr (Order >= 4) {
    cur += NP2 * NP2;
  }
  double* const core_ws = cur;
  if constexpr (!observed) {
    cur += rt_expected_core_ws_doubles(E, P, Order);
  }
  double* const cw = cur;
  const double* pin[row_param_capacity];
  for (int j = 0; j < P; ++j) pin[j] = ws + M.param_value[j] * S;
  rt_unit_tensors T;
  T.R = E;
  T.observed = observed;
  double w4 = 1.0;
  if constexpr (!observed) {
    (void)o, (void)work, (void)d;
    const int NPP = P * (P + 1) / 2;
    auto f_i0 = [i0](int x) { return i0[x]; };
    auto f_i1 = [i1, P](int x, int c) { return i1[x * P + c]; };
    if constexpr (Order == 4) {
      auto f_i2 = [i2, NPP](int x, int ce) { return i2[x * NPP + ce]; };
      rt_expected_info_core<Order>(E, P, f_i0, f_i1, f_i2, pin, wi, K3p, K4p, core_ws);
    } else {
      (void)i2, (void)NPP;
      auto f_i2 = [](int, int) { return 0.0; };
      rt_expected_info_core<Order>(E, P, f_i0, f_i1, f_i2, pin, wi, K3p, K4p, core_ws);
    }
    T.d3 = K3p;
    T.d4 = K4p;
  } else {
    (void)i0, (void)i1, (void)i2, (void)K3p, (void)K4p, (void)core_ws;
    if (smooth) {
      rt_chain_rule_order(1, E, P, pin, d, o + 1, work);
      rt_chain_rule_order(2, E, P, pin, d, o + rt_block_offset(E, 2), work);
    }
    double* const d3 = o + rt_block_offset(E, 3);
    rt_chain_rule_order(3, E, P, pin, d, d3, work);
    // a response model's contribution value (never in a smooth model): its derivatives added order by order
    const double* const cv = M.has_contribution ? ws + M.param_value[P] * S : nullptr;
    auto add_c = [&](double* dk, int k) {
      if (cv)
        for (int q = 0; q < rt_tensor_size(E, k); ++q) dk[q] += cv[rt_block_offset(E, k) + q];
    };
    add_c(d3, 3);
    T.d3 = d3, T.s3 = -wi;
    if constexpr (Order >= 4) {
      double* const d4 = o + rt_block_offset(E, 4);
      rt_chain_rule_order(4, E, P, pin, d, d4, work);
      add_c(d4, 4);
      T.d4 = d4;
      if constexpr (Order == 5) {
        double* const d5 = o + rt_block_offset(E, 5);
        rt_chain_rule_order(5, E, P, pin, d, d5, work);
        add_c(d5, 5);
        T.d5 = d5, T.s5 = -wi;
      }
    }
    w4 = -wi;
  }
  if (smooth) {
    double* const K2p = cw;
    if constexpr (!observed) {
      for (int p = 0; p < E; ++p)
        for (int q = p; q < E; ++q) {
          double t = 0.0;
          for (int j = 0; j < P; ++j)
            for (int k = 0; k < P; ++k)
              t += i0[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)] * pin[j][1 + p] * pin[k][1 + q];
          K2p[packed_pair(p, q, E)] = wi * t;
        }
    }
    if (M.smooths) {
      detail_smooths::list_outer_unit<Order, Info>(M, i, b, xl, ws, S, wi, o, K2p, K3p, K4p, Hi, V, third_cumulant, nA, nJ,
                                                   gi, tau, hd, rh, qq, vl, ph, h5, k5, xi_buf, K2p + NP2);
      return;
    }
    rt_smooth_outer_unit<Order, Info>(M, i, b, xl, ws + M.nodes[M.smooth_node].input[0] * S, E, wi, o, K2p, K3p, K4p,
                                      Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5, xi_buf,
                                      K2p + NP2);
    return;
  }
  rt_outer_contract<Order, Info>(M, i, b, rt_design_leaves(M, i), T, w4, Hi, V, third_cumulant, nA, nJ, gi, tau, hd,
                                 rh, qq, vl, ph, h5, k5, xi_buf, cw);
}

}  // namespace detail_runtime
}  // namespace laplace::engine
