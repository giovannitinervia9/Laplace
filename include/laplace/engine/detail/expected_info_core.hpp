#pragma once

// Expected information derivatives in the linear predictors: `expected_core_ws_doubles`
// (workspace sizing), `packed_position` and `sorted_triple` (packed index helpers), and
// `expected_info_core` (first and second derivatives of the weighted expected information
// K = J' I(theta) J in the linear predictors). Both the outer passes (outer_rows.hpp) and
// the recursion's scaled score (recursion_score.hpp) use them.

#include <laplace/core/config.hpp>
#include <laplace/engine/predictor_tensor.hpp>

namespace laplace::engine::detail_outer {

// Doubles of expected_info_core's work buffer over R directions and P inputs
LAPLACE_HD constexpr int expected_core_ws_doubles(int R, int P) {
  return P * R + P * R * R + P * P * R + P * R + P * R * R + P * P;
}

// The packed position of a tuple of 3, 4 or 5 indices in any order: sorted in place, then the position of the
// sorted tuple (packed_triple, packed_quad, packed_quint)
template <int R, int N>
LAPLACE_HD int packed_position(int (&x)[N]) {
  for (int j = 1; j < N; ++j)
    for (int i = j; i > 0 && x[i - 1] > x[i]; --i) {
      const int z = x[i];
      x[i] = x[i - 1], x[i - 1] = z;
    }
  if constexpr (N == 3) {
    return packed_triple<R>(x[0], x[1], x[2]);
  } else if constexpr (N == 4) {
    return packed_quad<R>(x[0], x[1], x[2], x[3]);
  } else {
    return packed_quint<R>(x[0], x[1], x[2], x[3], x[4]);
  }
}

template <int R>
LAPLACE_HD int sorted_triple(int p, int q, int t) {
  int x[3] = {p, q, t};
  return packed_position<R>(x);
}

// The derivatives in the linear predictors of one unit's weighted expected information w K (header), which do not
// depend on the distrib, on p <= q since K is symmetric: K3[packed_pair(p, q) R + t] = w d_t K_pq, and at order 4
// K4[packed_pair(p, q) NP + packed_pair(t, u)] = w d2_tu K_pq with t <= u, NP = R (R + 1) / 2. From the matrix I of the inputs (P of
// them, with derivatives pin in the R bases) read through i0(jk) = I_jk, i1(jk, c) = d_c I_jk and
// i2(jk, ce) = d2_ce I_jk (jk, ce packed sorted pairs of inputs; i2 read at order 4 only).
template <int R, int P, int Order, class I0F, class I1F, class I2F, class Val>
LAPLACE_HD void expected_info_core(const I0F& i0, const I1F& i1, const I2F& i2, const Val* const* pin, double w,
                                   double* K3, double* K4, double* work) {
  constexpr int oG = 0, oB = oG + P * R, oA1 = oB + P * R * R, oU = oA1 + P * P * R, oU1 = oU + P * R,
                oA2 = oU1 + P * R * R;
  static_assert(oA2 + P * P == expected_core_ws_doubles(R, P),
                "expected_core_ws_doubles must match expected_info_core's work layout");
  double (&G)[P][R] = *reinterpret_cast<double (*)[P][R]>(work + oG);
  double (&B)[P][R][R] = *reinterpret_cast<double (*)[P][R][R]>(work + oB);
  double (&A1)[P][P][R] = *reinterpret_cast<double (*)[P][P][R]>(work + oA1);
  double (&U)[P][R] = *reinterpret_cast<double (*)[P][R]>(work + oU);
  double (&U1)[P][R][R] = *reinterpret_cast<double (*)[P][R][R]>(work + oU1);
  double (&A2)[P][P] = *reinterpret_cast<double (*)[P][P]>(work + oA2);
  for (int j = 0; j < P; ++j)
    for (int p = 0; p < R; ++p) {
      G[j][p] = pin[j]->d1[p];
      for (int t = p; t < R; ++t) B[j][p][t] = B[j][t][p] = pin[j]->d2[packed_pair(p, t, R)];
    }
  auto jk = [](int j, int k) { return j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P); };  // packed (j, k)
  // I'_jk,t
  for (int j = 0; j < P; ++j)
    for (int k = j; k < P; ++k)
      for (int t = 0; t < R; ++t) {
        double v = 0.0;
        for (int c = 0; c < P; ++c) v += i1(jk(j, k), c) * G[c][t];
        A1[j][k][t] = A1[k][j][t] = v;
      }
  // U[j][q] = sum_k I_jk th_k,q and U1[j][q][t] = sum_k I'_jk,t th_k,q, then the pieces of the header
  for (int j = 0; j < P; ++j)
    for (int q = 0; q < R; ++q) {
      double v = 0.0;
      for (int k = 0; k < P; ++k) v += i0(jk(j, k)) * G[k][q];
      U[j][q] = v;
      for (int t = 0; t < R; ++t) {
        double z = 0.0;
        for (int k = 0; k < P; ++k) z += A1[j][k][t] * G[k][q];
        U1[j][q][t] = z;
      }
    }
  for (int p = 0; p < R; ++p)
    for (int q = p; q < R; ++q)
      for (int t = 0; t < R; ++t) {
        double v = 0.0;
        for (int j = 0; j < P; ++j) v += G[j][p] * U1[j][q][t] + B[j][p][t] * U[j][q] + B[j][q][t] * U[j][p];
        K3[packed_pair(p, q, R) * R + t] = w * v;
      }
  if constexpr (Order == 4) {
    constexpr int NP = R * (R + 1) / 2;
    for (int t = 0; t < R; ++t)
      for (int u = t; u < R; ++u) {
        // A2_jk = I''_jk,tu
        for (int j = 0; j < P; ++j)
          for (int k = j; k < P; ++k) {
            double v = 0.0;
            for (int c = 0; c < P; ++c) {
              v += i1(jk(j, k), c) * B[c][t][u];
              for (int e = 0; e < P; ++e)
                v += i2(jk(j, k), c <= e ? packed_pair(c, e, P) : packed_pair(e, c, P)) * G[c][t] * G[e][u];
            }
            A2[j][k] = A2[k][j] = v;
          }
        for (int p = 0; p < R; ++p)
          for (int q = p; q < R; ++q) {
            // C_j,ptu and C_k,qtu, the third derivatives of theta, read in place
            const int ip = sorted_triple<R>(p, t, u), iq = sorted_triple<R>(q, t, u);
            double v = 0.0;
            for (int j = 0; j < P; ++j)
              for (int k = 0; k < P; ++k) {
                const double i0v = i0(jk(j, k));
                v += A2[j][k] * G[j][p] * G[k][q];
                v += A1[j][k][t] * (B[j][p][u] * G[k][q] + G[j][p] * B[k][q][u]);
                v += A1[j][k][u] * (B[j][p][t] * G[k][q] + G[j][p] * B[k][q][t]);
                v += i0v * (pin[j]->d3[ip] * G[k][q] + B[j][p][t] * B[k][q][u] + B[j][p][u] * B[k][q][t] +
                           G[j][p] * pin[k]->d3[iq]);
              }
            K4[packed_pair(p, q, R) * NP + packed_pair(t, u, R)] = w * v;
          }
      }
  } else {
    (void)K4, (void)i2, (void)A2;
  }
}

}  // namespace laplace::engine::detail_outer
