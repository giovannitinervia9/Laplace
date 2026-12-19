#pragma once

// Expected information derivatives in the linear predictors: `expected_core_ws_doubles`
// (workspace sizing), `packed_position` and `sorted_triple` (packed index helpers), and
// `expected_info_core` (first and second derivatives of the weighted expected information
// K = J' I(theta) J in the linear predictors). Both the outer passes (outer_rows.hpp) and
// the recursion's scaled score (recursion_score.hpp) use them.

#include <laplace/core/config.hpp>
#include <laplace/distrib/generic_info.hpp>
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

// The derivative of f at the n indices idx (any order, 0 <= n <= 5): n = 0 is f.v, 1 is f.d1[idx[0]], 2 to 5 the
// packed d2 .. d5; 0.0 when n > K
template <int R, int K>
LAPLACE_HD double derivative_at(const predictor_value<R, K>& f, const int* idx, int n) {
  if (n > K) return 0.0;
  if (n == 0) return f.v;
  if (n == 1) return f.d1[idx[0]];
  if (n == 2) {
    const int a = idx[0], b = idx[1];
    return f.d2[a <= b ? packed_pair(a, b, R) : packed_pair(b, a, R)];
  }
  if (n == 3) {
    if constexpr (K >= 3) {
      int x[3] = {idx[0], idx[1], idx[2]};
      return f.d3[packed_position<R>(x)];
    }
  }
  if (n == 4) {
    if constexpr (K >= 4) {
      int x[4] = {idx[0], idx[1], idx[2], idx[3]};
      return f.d4[packed_position<R>(x)];
    }
  }
  if (n == 5) {
    if constexpr (K >= 5) {
      int x[5] = {idx[0], idx[1], idx[2], idx[3], idx[4]};
      return f.d5[packed_position<R>(x)];
    }
  }
  return 0.0;
}

// K_abc on the GG entry for every sorted triple a <= b <= c of the E predictors, at
// K3g[packed_triple<E>(a, b, c)]; reads theta to order 4 (Val's K >= 4)
template <int E, int P, class D, int K>
LAPLACE_HD void expected_info_gg_d3(int G, const D& dist, const predictor_value<E, K>* const* pin, double* K3g) {
  static_assert(K >= 4, "expected_info_gg_d3 needs values of order 4");
  constexpr int n_triples = E * (E + 1) * (E + 2) / 6;
  for (int q = 0; q < n_triples; ++q) K3g[q] = 0.0;
  const auto I0 = distrib::distrib_expected_info<0>(dist);
  const auto I1 = distrib::distrib_expected_info<1>(dist);
  const auto I2 = distrib::distrib_expected_info<2>(dist);
  const auto I3 = distrib::distrib_expected_info<3>(dist);
  for (int j = 0; j < P; ++j)
    for (int k = j; k < P; ++k) {
      const int jk = packed_pair(j, k, P);
      predictor_value<E, K> A;
      A.v = I0.v[jk];
      chain_rule_d1<E, P>(pin, I1.pair[jk].v, A);
      chain_rule_d2<E, P>(pin, I1.pair[jk].v, I2.pair[jk].v, A);
      chain_rule_d3<E, P>(pin, I1.pair[jk].v, I2.pair[jk].v, I3.pair[jk].v, A);
      for (int a = 0; a < E; ++a)
        for (int b = a; b < E; ++b)
          for (int c = b; c < E; ++c) {
            const int T[3] = {a, b, c};
            double sum = 0.0;
            for (int code = 0; code < 27; ++code) {
              int s1[4], s2[5], s3[5];
              int n1 = 0, n2 = 1, n3 = 1;
              s2[0] = G;
              s3[0] = G;
              int m = code;
              for (int p = 0; p < 3; ++p) {
                const int f = m % 3;
                m /= 3;
                if (f == 0) {
                  s1[n1++] = T[p];
                } else if (f == 1) {
                  s2[n2++] = T[p];
                } else {
                  s3[n3++] = T[p];
                }
              }
              const double a_val = derivative_at<E, K>(A, s1, n1);
              const double bj2 = derivative_at<E, K>(*pin[j], s2, n2);
              const double bk3 = derivative_at<E, K>(*pin[k], s3, n3);
              double prod = bj2 * bk3;
              if (j < k) {
                const double bk2 = derivative_at<E, K>(*pin[k], s2, n2);
                const double bj3 = derivative_at<E, K>(*pin[j], s3, n3);
                prod += bk2 * bj3;
              }
              sum += a_val * prod;
            }
            K3g[packed_triple<E>(a, b, c)] += sum;
          }
    }
}

// K_abcd at K4g[packed_quad<E>(a, b, c, d)] for every sorted quad; reads theta to order 5 (K >= 5)
template <int E, int P, class D, int K>
LAPLACE_HD void expected_info_gg_d4(int G, const D& dist, const predictor_value<E, K>* const* pin, double* K4g) {
  static_assert(K >= 5, "expected_info_gg_d4 needs values of order 5");
  constexpr int n_quads = E * (E + 1) * (E + 2) * (E + 3) / 24;
  for (int q = 0; q < n_quads; ++q) K4g[q] = 0.0;
  const auto I0 = distrib::distrib_expected_info<0>(dist);
  const auto I1 = distrib::distrib_expected_info<1>(dist);
  const auto I2 = distrib::distrib_expected_info<2>(dist);
  const auto I3 = distrib::distrib_expected_info<3>(dist);
  const auto I4 = distrib::distrib_expected_info<4>(dist);
  for (int j = 0; j < P; ++j)
    for (int k = j; k < P; ++k) {
      const int jk = packed_pair(j, k, P);
      predictor_value<E, K> A;
      A.v = I0.v[jk];
      chain_rule_d1<E, P>(pin, I1.pair[jk].v, A);
      chain_rule_d2<E, P>(pin, I1.pair[jk].v, I2.pair[jk].v, A);
      chain_rule_d3<E, P>(pin, I1.pair[jk].v, I2.pair[jk].v, I3.pair[jk].v, A);
      chain_rule_d4<E, P>(pin, I1.pair[jk].v, I2.pair[jk].v, I3.pair[jk].v, I4.pair[jk].v, A);
      for (int a = 0; a < E; ++a)
        for (int b = a; b < E; ++b)
          for (int c = b; c < E; ++c)
            for (int d = c; d < E; ++d) {
              const int T[4] = {a, b, c, d};
              double sum = 0.0;
              for (int code = 0; code < 81; ++code) {
                int s1[4], s2[5], s3[5];
                int n1 = 0, n2 = 1, n3 = 1;
                s2[0] = G;
                s3[0] = G;
                int m = code;
                for (int p = 0; p < 4; ++p) {
                  const int f = m % 3;
                  m /= 3;
                  if (f == 0) {
                    s1[n1++] = T[p];
                  } else if (f == 1) {
                    s2[n2++] = T[p];
                  } else {
                    s3[n3++] = T[p];
                  }
                }
                const double a_val = derivative_at<E, K>(A, s1, n1);
                const double bj2 = derivative_at<E, K>(*pin[j], s2, n2);
                const double bk3 = derivative_at<E, K>(*pin[k], s3, n3);
                double prod = bj2 * bk3;
                if (j < k) {
                  const double bk2 = derivative_at<E, K>(*pin[k], s2, n2);
                  const double bj3 = derivative_at<E, K>(*pin[j], s3, n3);
                  prod += bk2 * bj3;
                }
                sum += a_val * prod;
              }
              K4g[packed_quad<E>(a, b, c, d)] += sum;
            }
    }
}

// The expected information I_jk of the P parameters as functions of the E predictors, chained to order Order
// (<= 4 and <= K) through pin: Ach[packed_pair(j, k, P)] for j <= k
template <int E, int P, int Order, class D, int K>
LAPLACE_HD void expected_info_chained(const D& dist, const predictor_value<E, K>* const* pin,
                                      predictor_value<E, K>* Ach) {
  static_assert(Order >= 0 && Order <= 4 && Order <= K, "expected_info_chained: order 0 to 4, at most K");
  const auto I0 = distrib::distrib_expected_info<0>(dist);
  for (int j = 0; j < P; ++j)
    for (int k = j; k < P; ++k) {
      const int jk = packed_pair(j, k, P);
      predictor_value<E, K>& A = Ach[jk];
      A = predictor_value<E, K>{};
      A.v = I0.v[jk];
      if constexpr (Order >= 1) {
        const auto I1 = distrib::distrib_expected_info<1>(dist);
        chain_rule_d1<E, P>(pin, I1.pair[jk].v, A);
        if constexpr (Order >= 2) {
          const auto I2 = distrib::distrib_expected_info<2>(dist);
          chain_rule_d2<E, P>(pin, I1.pair[jk].v, I2.pair[jk].v, A);
          if constexpr (Order >= 3) {
            const auto I3 = distrib::distrib_expected_info<3>(dist);
            chain_rule_d3<E, P>(pin, I1.pair[jk].v, I2.pair[jk].v, I3.pair[jk].v, A);
            if constexpr (Order >= 4) {
              const auto I4 = distrib::distrib_expected_info<4>(dist);
              chain_rule_d4<E, P>(pin, I1.pair[jk].v, I2.pair[jk].v, I3.pair[jk].v, I4.pair[jk].v, A);
            }
          }
        }
      }
    }
}

// D^tau I_ab, the derivative along the m <= 4 predictor indices tau (any order) of the predictors' expected
// information I_ab = sum_{j,k} I_jk(theta) theta_{j,a} theta_{k,b} for any pair (a, b) of predictors: the sum over
// the 3^m ways to give each index of tau to I_jk, to theta_{j,a} or to theta_{k,b}. Ach from
// expected_info_chained to order >= m; pin to order >= m + 1.
template <int E, int P, int K>
LAPLACE_HD double expected_info_pair_at(int a, int b, const predictor_value<E, K>* Ach,
                                        const predictor_value<E, K>* const* pin, const int* tau, int m) {
  int n3 = 1;
  for (int p = 0; p < m; ++p) n3 *= 3;
  double sum = 0.0;
  for (int code = 0; code < n3; ++code) {
    int s1[4], s2[5], s3[5];
    int n1 = 0, n2 = 1, n3s = 1;
    s2[0] = a;
    s3[0] = b;
    int c = code;
    for (int p = 0; p < m; ++p) {
      const int f = c % 3;
      c /= 3;
      if (f == 0) {
        s1[n1++] = tau[p];
      } else if (f == 1) {
        s2[n2++] = tau[p];
      } else {
        s3[n3s++] = tau[p];
      }
    }
    for (int j = 0; j < P; ++j) {
      const double tj = derivative_at<E, K>(*pin[j], s2, n2);
      if (tj == 0.0) continue;
      for (int k = 0; k < P; ++k) {
        const double ajk = derivative_at<E, K>(Ach[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)], s1, n1);
        sum += ajk * tj * derivative_at<E, K>(*pin[k], s3, n3s);
      }
    }
  }
  return sum;
}

}  // namespace laplace::engine::detail_outer
