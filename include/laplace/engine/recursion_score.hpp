#pragma once

// The scaled score u = K^{-d} dl/deta_G of a recursive model and its derivatives in the E linear
// predictors to order 0, 1 or 2, where K = sum_{j,k} I_jk(theta) theta_{j,G} theta_{k,G} is the
// expected information of predictor G. At d == 0 the unscaled path is taken without reading the
// distribution's expected information.

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/engine/detail/expected_info_core.hpp>
#include <laplace/engine/predictor_tensor.hpp>
#include <laplace/math/matrix_power.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <type_traits>

namespace laplace::engine::detail_recursion {

template <class D>
concept has_mixture_components = requires { D::n_components; };

// the limit of linear predictors of a law that does not state one: 8 for a finite mixture of 3 or more components, whose
// chain needs at least 2 predictors of its own, 4 for any other law
template <class D>
constexpr int default_max_predictors() {
  if constexpr (has_mixture_components<D>) return D::n_components >= 3 ? 8 : 4;
  else return 4;
}

// The law of a hidden_chain_distrib_list inside the passes: D itself under a type of its own, so that the kernels of a
// chain are instantiated apart from those of a recursive_distrib_list and leave out what a chain never runs.
template <class D>
struct chain_law : D {
  LAPLACE_HD chain_law at_unit(const double* theta, const double* fields) const {
    return chain_law{distrib::distrib_at_unit(static_cast<const D&>(*this), theta, fields)};
  }
};

// whether the passes of law D run hidden chains only (the steps regime2 and regime)
template <class D>
inline constexpr bool chain_only_v = false;
template <class D>
inline constexpr bool chain_only_v<chain_law<D>> = true;

}  // namespace laplace::engine::detail_recursion

namespace laplace::engine {

/**
 * \ingroup engine_nodes_recursion
 * \brief The largest number of linear predictors for which the passes of `gas_pq`, `gas_joint` and `regime` are compiled
 *        for the law `D`: 8 for a finite mixture of 3 or more components, 4 for any other law.
 *
 * A model with more predictors than this is refused when it is assembled. A program that needs more specializes it, with a
 * value from 4 to 8, before the first use of the law in a recursive_distrib_list or a hidden_chain_distrib_list, and in
 * every translation unit that uses the law there:
 * \code
 * template <>
 * inline constexpr int laplace::engine::recursion_max_predictors<laplace::distrib::student_t1_distrib> = 6;
 * \endcode
 * Each value above 4 compiles the inner and the outer passes once more for that law. `gas` and `regime2` take at most 4
 * whatever this says.
 * \see row_recursion, recursive_distrib_list, \ref engine_nodes_recursion
 */
template <class D>
inline constexpr int recursion_max_predictors = detail_recursion::default_max_predictors<D>();

/// \cond LAPLACE_INTERNAL
template <class D>
inline constexpr int recursion_max_predictors<detail_recursion::chain_law<D>> = recursion_max_predictors<D>;
/// \endcond

}  // namespace laplace::engine

namespace laplace::engine::detail_recursion {

// Whether the scaled-score path (d != 0) is compiled for distrib D: a finite mixture of 3 or more components
// exceeds the 512 KB per-thread local-memory limit on CUDA when its expected-information derivatives are
// compiled, so CUDA omits that path for it, and, for every law, at more than 4 linear predictors, where the frame has
// not been measured; the host always compiles it.
template <class D, int E = 1>
LAPLACE_HD constexpr bool score_scaling_compiled() {
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Cuda>) {
    if constexpr (has_mixture_components<D>) {
      return D::n_components <= 2 && E <= 4;
    } else {
      return E <= 4;
    }
  } else {
    return true;
  }
#else
  return true;
#endif
}

// Doubles of scaled_score's work buffer at E predictors and P parameters
LAPLACE_HD constexpr int scaled_score_ws_doubles(int E, int P) {
  return E * (E + 1) / 2 * E + (E * (E + 1) / 2) * (E * (E + 1) / 2) + detail_outer::expected_core_ws_doubles(E, P);
}

// The score u = K^{-d} dl/deta_G and its derivatives in the E predictors to order Order (0, 1 or 2).
// Returns false when d != 0 and K is not finite and > 0 (the point is unusable), setting the requested
// outputs to quiet NaN.
template <int E, int P, int Order, class D, class Val>
LAPLACE_HD bool scaled_score(double d, int G, const D& dist, const Val* const* pin, const Val& out, double& u,
                             double* du /* E, when Order >= 1 */,
                             double* hu /* E(E+1)/2 packed, when Order == 2 */,
                             double* work /* scaled_score_ws_doubles(E, P) */) {
  constexpr int NP = E * (E + 1) / 2;
  const double s = out.d1[G];
  if (d == 0.0) {
    u = s;
    if constexpr (Order >= 1) {
      for (int a = 0; a < E; ++a) du[a] = out.d2[G <= a ? packed_pair(G, a, E) : packed_pair(a, G, E)];
    } else {
      (void)du;
    }
    if constexpr (Order == 2) {
      for (int a = 0; a < E; ++a)
        for (int b = a; b < E; ++b) hu[packed_pair(a, b, E)] = out.d3[detail_outer::sorted_triple<E>(G, a, b)];
    } else {
      (void)hu;
    }
    (void)dist, (void)pin, (void)work;
    return true;
  }

  if constexpr (score_scaling_compiled<D, E>()) {
    const auto I0 = distrib::distrib_expected_info<0>(dist);
    double K = 0.0;
    for (int j = 0; j < P; ++j)
      for (int k = 0; k < P; ++k)
        K += I0.v[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)] * pin[j]->d1[G] * pin[k]->d1[G];
    if (!(Kokkos::isfinite(K) && K > 0.0)) {
      const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
      u = nan;
      if constexpr (Order >= 1) {
        for (int a = 0; a < E; ++a) du[a] = nan;
      } else {
        (void)du;
      }
      if constexpr (Order == 2) {
        for (int q = 0; q < NP; ++q) hu[q] = nan;
      } else {
        (void)hu;
      }
      (void)work;
      return false;
    }

    const double h = Kokkos::pow(K, -d);
    u = h * s;
    if constexpr (Order >= 1) {
      const double h1 = -d * h / K;
      const auto I1 = distrib::distrib_expected_info<1>(dist);
      auto i0 = [&](int x) { return I0.v[x]; };
      auto i1 = [&](int x, int c) { return I1.pair[x][c]; };
      double* const K3 = work;
      double* const K4 = K3 + NP * E;
      double* const ew = K4 + NP * NP;
      if constexpr (Order == 1) {
        auto i2zero = [](int, int) { return 0.0; };
        detail_outer::expected_info_core<E, P, 3>(i0, i1, i2zero, pin, 1.0, K3, K4, ew);
      } else {
        const auto I2 = distrib::distrib_expected_info<2>(dist);
        auto i2 = [&](int x, int ce) { return I2.pair[x][ce]; };
        detail_outer::expected_info_core<E, P, 4>(i0, i1, i2, pin, 1.0, K3, K4, ew);
      }
      const int gg = packed_pair(G, G, E);
      for (int a = 0; a < E; ++a) {
        const double Ka = K3[gg * E + a];
        const double l2_a = out.d2[G <= a ? packed_pair(G, a, E) : packed_pair(a, G, E)];
        du[a] = h1 * Ka * s + h * l2_a;
      }
      if constexpr (Order == 2) {
        const double h2 = d * (d + 1.0) * h / (K * K);
        for (int a = 0; a < E; ++a) {
          const double Ka = K3[gg * E + a];
          const double l2_a = out.d2[G <= a ? packed_pair(G, a, E) : packed_pair(a, G, E)];
          for (int b = a; b < E; ++b) {
            const double Kb = K3[gg * E + b];
            const double l2_b = out.d2[G <= b ? packed_pair(G, b, E) : packed_pair(b, G, E)];
            const int ab = packed_pair(a, b, E);
            const double Kab = K4[gg * NP + ab];
            const double l3_ab = out.d3[detail_outer::sorted_triple<E>(G, a, b)];
            hu[ab] = h2 * Ka * Kb * s + h1 * Kab * s + h1 * (Ka * l2_b + Kb * l2_a) + h * l3_ab;
          }
        }
      } else {
        (void)hu;
      }
    } else {
      (void)du, (void)hu, (void)work;
    }
    return true;
  } else {
    const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
    u = nan;
    if constexpr (Order >= 1) {
      for (int a = 0; a < E; ++a) du[a] = nan;
    } else {
      (void)du;
    }
    if constexpr (Order == 2) {
      for (int q = 0; q < NP; ++q) hu[q] = nan;
    } else {
      (void)hu;
    }
    (void)dist, (void)pin, (void)work;
    return false;
  }
}

// Doubles of the work buffer of scaled_score_d3 and scaled_score_d4 at E predictors and P parameters:
// scaled_score_ws_doubles(E, P) for expected_info_core's K3, K4 and its buffer, then n_triples for K3g, then
// n_quads for K4g (n_triples = E(E+1)(E+2)/6, n_quads = E(E+1)(E+2)(E+3)/24)
LAPLACE_HD constexpr int scaled_score_d34_ws_doubles(int E, int P) {
  const int n_triples = E * (E + 1) * (E + 2) / 6;
  const int n_quads = E * (E + 1) * (E + 2) * (E + 3) / 24;
  return scaled_score_ws_doubles(E, P) + n_triples + n_quads;
}

// u's third derivatives at u3[packed_triple<E>(a, b, c)] for every sorted triple; out to order 4, pin to order 4
template <int E, int P, class D, int K>
LAPLACE_HD bool scaled_score_d3(double d, int G, const D& dist, const predictor_value<E, K>* const* pin,
                                const predictor_value<E, K>& out, double* u3, double* work) {
  static_assert(K >= 4, "scaled_score_d3 needs values of order 4");
  constexpr int NP = E * (E + 1) / 2;
  constexpr int n_triples = E * (E + 1) * (E + 2) / 6;
  if (d == 0.0) {
    for (int a = 0; a < E; ++a)
      for (int b = a; b < E; ++b)
        for (int c = b; c < E; ++c) {
          const int idx[4] = {G, a, b, c};
          u3[packed_triple<E>(a, b, c)] = detail_outer::derivative_at<E, K>(out, idx, 4);
        }
    (void)dist, (void)pin, (void)work;
    return true;
  }

  if constexpr (score_scaling_compiled<D, E>()) {
    const auto I0 = distrib::distrib_expected_info<0>(dist);
    double K0 = 0.0;
    for (int j = 0; j < P; ++j)
      for (int k = 0; k < P; ++k)
        K0 += I0.v[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)] * pin[j]->d1[G] * pin[k]->d1[G];
    if (!(Kokkos::isfinite(K0) && K0 > 0.0)) {
      const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
      for (int q = 0; q < n_triples; ++q) u3[q] = nan;
      (void)work;
      return false;
    }

    const double h = Kokkos::pow(K0, -d);
    const double h1 = -d * h / K0;
    const double h2 = (-d - 1.0) * h1 / K0;
    const double h3 = (-d - 2.0) * h2 / K0;

    const auto I1 = distrib::distrib_expected_info<1>(dist);
    const auto I2 = distrib::distrib_expected_info<2>(dist);
    auto i0 = [&](int x) { return I0.v[x]; };
    auto i1 = [&](int x, int c) { return I1.pair[x][c]; };
    auto i2 = [&](int x, int ce) { return I2.pair[x][ce]; };
    double* const K3 = work;
    double* const K4 = K3 + NP * E;
    double* const ew = K4 + NP * NP;
    double* const K3g = work + scaled_score_ws_doubles(E, P);
    detail_outer::expected_info_core<E, P, 4>(i0, i1, i2, pin, 1.0, K3, K4, ew);
    detail_outer::expected_info_gg_d3<E, P>(G, dist, pin, K3g);

    const int gg = packed_pair(G, G, E);
    for (int a = 0; a < E; ++a)
      for (int b = a; b < E; ++b)
        for (int c = b; c < E; ++c) {
          const int T[3] = {a, b, c};
          double sum = 0.0;
          for (int mask = 0; mask < 8; ++mask) {
            int s[3], comp[4];
            int ns = 0, nc = 1;
            comp[0] = G;
            for (int p = 0; p < 3; ++p) {
              if ((mask >> p) & 1) {
                s[ns++] = T[p];
              } else {
                comp[nc++] = T[p];
              }
            }
            double g = 0.0;
            if (ns == 0) {
              g = h;
            } else if (ns == 1) {
              g = h1 * K3[gg * E + s[0]];
            } else if (ns == 2) {
              const int i = s[0], j = s[1];
              const double Ki = K3[gg * E + i], Kj = K3[gg * E + j];
              const double Kij = K4[gg * NP + packed_pair(i, j, E)];
              g = h2 * Ki * Kj + h1 * Kij;
            } else {
              const int i = s[0], j = s[1], k = s[2];
              const double Ki = K3[gg * E + i], Kj = K3[gg * E + j], Kk = K3[gg * E + k];
              const double Kij = K4[gg * NP + packed_pair(i, j, E)];
              const double Kik = K4[gg * NP + packed_pair(i, k, E)];
              const double Kjk = K4[gg * NP + packed_pair(j, k, E)];
              const double Kijk = K3g[packed_triple<E>(i, j, k)];
              g = h3 * Ki * Kj * Kk + h2 * (Kij * Kk + Kik * Kj + Kjk * Ki) + h1 * Kijk;
            }
            sum += g * detail_outer::derivative_at<E, K>(out, comp, nc);
          }
          u3[packed_triple<E>(a, b, c)] = sum;
        }
    return true;
  } else {
    const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
    for (int q = 0; q < n_triples; ++q) u3[q] = nan;
    (void)NP, (void)G, (void)dist, (void)pin, (void)out, (void)work;
    return false;
  }
}

// u's fourth derivatives at u4[packed_quad<E>(a, b, c, d)] for every sorted quad; out and pin to order 5
template <int E, int P, class D, int K>
LAPLACE_HD bool scaled_score_d4(double d, int G, const D& dist, const predictor_value<E, K>* const* pin,
                                const predictor_value<E, K>& out, double* u4, double* work) {
  static_assert(K >= 5, "scaled_score_d4 needs values of order 5");
  constexpr int NP = E * (E + 1) / 2;
  constexpr int n_triples = E * (E + 1) * (E + 2) / 6;
  constexpr int n_quads = E * (E + 1) * (E + 2) * (E + 3) / 24;
  if (d == 0.0) {
    for (int a = 0; a < E; ++a)
      for (int b = a; b < E; ++b)
        for (int c = b; c < E; ++c)
          for (int e = c; e < E; ++e) {
            const int idx[5] = {G, a, b, c, e};
            u4[packed_quad<E>(a, b, c, e)] = detail_outer::derivative_at<E, K>(out, idx, 5);
          }
    (void)dist, (void)pin, (void)work;
    return true;
  }

  if constexpr (score_scaling_compiled<D, E>()) {
    const auto I0 = distrib::distrib_expected_info<0>(dist);
    double K0 = 0.0;
    for (int j = 0; j < P; ++j)
      for (int k = 0; k < P; ++k)
        K0 += I0.v[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)] * pin[j]->d1[G] * pin[k]->d1[G];
    if (!(Kokkos::isfinite(K0) && K0 > 0.0)) {
      const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
      for (int q = 0; q < n_quads; ++q) u4[q] = nan;
      (void)work;
      return false;
    }

    const double h = Kokkos::pow(K0, -d);
    const double h1 = -d * h / K0;
    const double h2 = (-d - 1.0) * h1 / K0;
    const double h3 = (-d - 2.0) * h2 / K0;
    const double h4 = (-d - 3.0) * h3 / K0;

    const auto I1 = distrib::distrib_expected_info<1>(dist);
    const auto I2 = distrib::distrib_expected_info<2>(dist);
    auto i0 = [&](int x) { return I0.v[x]; };
    auto i1 = [&](int x, int c) { return I1.pair[x][c]; };
    auto i2 = [&](int x, int ce) { return I2.pair[x][ce]; };
    double* const K3 = work;
    double* const K4 = K3 + NP * E;
    double* const ew = K4 + NP * NP;
    double* const K3g = work + scaled_score_ws_doubles(E, P);
    double* const K4g = K3g + n_triples;
    detail_outer::expected_info_core<E, P, 4>(i0, i1, i2, pin, 1.0, K3, K4, ew);
    detail_outer::expected_info_gg_d3<E, P>(G, dist, pin, K3g);
    detail_outer::expected_info_gg_d4<E, P>(G, dist, pin, K4g);

    const int gg = packed_pair(G, G, E);
    for (int a = 0; a < E; ++a)
      for (int b = a; b < E; ++b)
        for (int c = b; c < E; ++c)
          for (int e = c; e < E; ++e) {
            const int T[4] = {a, b, c, e};
            double sum = 0.0;
            for (int mask = 0; mask < 16; ++mask) {
              int s[4], comp[5];
              int ns = 0, nc = 1;
              comp[0] = G;
              for (int p = 0; p < 4; ++p) {
                if ((mask >> p) & 1) {
                  s[ns++] = T[p];
                } else {
                  comp[nc++] = T[p];
                }
              }
              double g = 0.0;
              if (ns == 0) {
                g = h;
              } else if (ns == 1) {
                g = h1 * K3[gg * E + s[0]];
              } else if (ns == 2) {
                const int i = s[0], j = s[1];
                const double Ki = K3[gg * E + i], Kj = K3[gg * E + j];
                const double Kij = K4[gg * NP + packed_pair(i, j, E)];
                g = h2 * Ki * Kj + h1 * Kij;
              } else if (ns == 3) {
                const int i = s[0], j = s[1], k = s[2];
                const double Ki = K3[gg * E + i], Kj = K3[gg * E + j], Kk = K3[gg * E + k];
                const double Kij = K4[gg * NP + packed_pair(i, j, E)];
                const double Kik = K4[gg * NP + packed_pair(i, k, E)];
                const double Kjk = K4[gg * NP + packed_pair(j, k, E)];
                const double Kijk = K3g[packed_triple<E>(i, j, k)];
                g = h3 * Ki * Kj * Kk + h2 * (Kij * Kk + Kik * Kj + Kjk * Ki) + h1 * Kijk;
              } else {
                const int i = s[0], j = s[1], k = s[2], l = s[3];
                const double Ki = K3[gg * E + i], Kj = K3[gg * E + j], Kk = K3[gg * E + k], Kl = K3[gg * E + l];
                const double Kij = K4[gg * NP + packed_pair(i, j, E)];
                const double Kik = K4[gg * NP + packed_pair(i, k, E)];
                const double Kil = K4[gg * NP + packed_pair(i, l, E)];
                const double Kjk = K4[gg * NP + packed_pair(j, k, E)];
                const double Kjl = K4[gg * NP + packed_pair(j, l, E)];
                const double Kkl = K4[gg * NP + packed_pair(k, l, E)];
                const double Kijk = K3g[packed_triple<E>(i, j, k)];
                const double Kijl = K3g[packed_triple<E>(i, j, l)];
                const double Kikl = K3g[packed_triple<E>(i, k, l)];
                const double Kjkl = K3g[packed_triple<E>(j, k, l)];
                const double Kijkl = K4g[packed_quad<E>(i, j, k, l)];
                g = h4 * Ki * Kj * Kk * Kl +
                    h3 * (Kij * Kk * Kl + Kik * Kj * Kl + Kil * Kj * Kk + Kjk * Ki * Kl + Kjl * Ki * Kk + Kkl * Ki * Kj) +
                    h2 * (Kij * Kkl + Kik * Kjl + Kil * Kjk + Kijk * Kl + Kijl * Kk + Kikl * Kj + Kjkl * Ki) +
                    h1 * Kijkl;
              }
              sum += g * detail_outer::derivative_at<E, K>(out, comp, nc);
            }
            u4[packed_quad<E>(a, b, c, e)] = sum;
          }
    return true;
  } else {
    const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
    for (int q = 0; q < n_quads; ++q) u4[q] = nan;
    (void)NP, (void)n_triples, (void)G, (void)dist, (void)pin, (void)out, (void)work;
    return false;
  }
}

// The joint scaled score u = I^{-d} s of n_u scores (2 <= n_u <= E), with s_j = dl/deta_{U_j} and I the expected
// information of the predictors U (I_ab = sum_{j,k} I_jk(theta) theta_{j,U_a} theta_{k,U_b}), differentiated along a
// sorted tuple tau of m <= 4 predictor indices. Over the truncated Taylor arithmetic of tau
// (math/detail/matrix_taylor.hpp), A(eps) = I(eta + sum eps_v e_{tau_v}) has coefficient D^mu I / mu! on the
// monomial mu, s(eps) likewise; one power_element call gives F(eps) = A(eps)^{-d}, and D^tau u is the top
// coefficient of F(eps) s(eps) times prod_v m_v!. Returns false when I is not finite and positive definite.
template <int E, int P, int K>
LAPLACE_HD bool joint_score_tuple(double d, const int* U, int n_u, const predictor_value<E, K>* Ach,
                                  const predictor_value<E, K>* const* pin, const predictor_value<E, K>& out,
                                  const int* tau, int m, double* res /* n_u */) {
  namespace dt = laplace::math::detail_matrix_taylor;
  constexpr int PPC = E * E, NC = 16 * PPC;
  double A[NC], F[NC], sv[16 * E], w[6 * NC + 4 * PPC + E];
  const int p = n_u, pp = p * p;
  if (d == 0.0) {
    int idx[5] = {0, 0, 0, 0, 0};
    for (int q = 0; q < m; ++q) idx[1 + q] = tau[q];
    for (int j = 0; j < p; ++j) {
      idx[0] = U[j];
      res[j] = detail_outer::derivative_at<E, K>(out, idx, m + 1);
    }
    (void)Ach, (void)pin;
    return true;
  }
  dt::taylor_index g;
  for (int q = 0; q < m;) {
    int r = q + 1;
    while (r < m && tau[r] == tau[q]) ++r;
    g.add(tau[q], r - q);
    q = r;
  }
  for (int T = 0; T < g.size; ++T) {
    int idx[5], n = 0;
    double fct = 1.0;
    for (int v = 0; v < g.nv; ++v) {
      const int t = g.digit(T, v);
      for (int c = 0; c < t; ++c) idx[1 + n++] = g.coord[v], fct *= c + 1;
    }
    for (int a = 0; a < p; ++a) {
      for (int b = a; b < p; ++b) {
        const double v = detail_outer::expected_info_pair_at<E, P, K>(U[a], U[b], Ach, pin, idx + 1, n) / fct;
        A[T * pp + a * p + b] = A[T * pp + b * p + a] = v;
      }
      idx[0] = U[a];
      sv[T * p + a] = detail_outer::derivative_at<E, K>(out, idx, n + 1) / fct;
    }
  }
  const bool ok = dt::power_element(p, d, g, m, A, F, w);
  const int top = g.size - 1;
  for (int j = 0; j < p; ++j) res[j] = 0.0;
  g.below(top, [&](int Um) {
    const double* f = F + Um * pp;
    const double* s = sv + (top - Um) * p;
    for (int j = 0; j < p; ++j)
      for (int k = 0; k < p; ++k) res[j] += f[j * p + k] * s[k];
  });
  const double fc = g.factorials();
  for (int j = 0; j < p; ++j) res[j] *= fc;
  return ok;
}

// The joint scaled score u[j] and its derivatives to order Order (0, 1 or 2) in the E predictors, du[j * E + a]
// and hu[j * NP + packed_pair(a, b, E)], for j < n_u. Returns false (every requested output NaN) when the
// information block is not finite and positive definite. out and pin to order Order + 1.
template <int E, int P, int Order, class D, int K>
LAPLACE_HD bool joint_scaled_score(double d, const int* U, int n_u, const D& dist,
                                   const predictor_value<E, K>* const* pin, const predictor_value<E, K>& out,
                                   double* u, double* du, double* hu) {
  static_assert(Order >= 0 && Order <= 2 && K >= Order + 1, "joint_scaled_score needs values of order Order + 1");
  constexpr int NP = E * (E + 1) / 2;
  if constexpr (score_scaling_compiled<D, E>()) {
    predictor_value<E, K> Ach[P * (P + 1) / 2];
    detail_outer::expected_info_chained<E, P, Order>(dist, pin, Ach);
    double r[E];
    bool ok = joint_score_tuple<E, P, K>(d, U, n_u, Ach, pin, out, nullptr, 0, u);
    if constexpr (Order >= 1) {
      for (int a = 0; a < E; ++a) {
        const int t[1] = {a};
        ok = joint_score_tuple<E, P, K>(d, U, n_u, Ach, pin, out, t, 1, r) && ok;
        for (int j = 0; j < n_u; ++j) du[j * E + a] = r[j];
      }
    }
    if constexpr (Order == 2) {
      for (int a = 0; a < E; ++a)
        for (int b = a; b < E; ++b) {
          const int t[2] = {a, b};
          ok = joint_score_tuple<E, P, K>(d, U, n_u, Ach, pin, out, t, 2, r) && ok;
          for (int j = 0; j < n_u; ++j) hu[j * NP + packed_pair(a, b, E)] = r[j];
        }
    }
    if (!ok) {
      const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
      for (int j = 0; j < n_u; ++j) u[j] = nan;
      if constexpr (Order >= 1) {
        for (int q = 0; q < n_u * E; ++q) du[q] = nan;
      }
      if constexpr (Order == 2) {
        for (int q = 0; q < n_u * NP; ++q) hu[q] = nan;
      }
    }
    return ok;
  } else {
    const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
    for (int j = 0; j < n_u; ++j) u[j] = nan;
    if constexpr (Order >= 1) {
      for (int q = 0; q < n_u * E; ++q) du[q] = nan;
    } else {
      (void)du;
    }
    if constexpr (Order == 2) {
      for (int q = 0; q < n_u * NP; ++q) hu[q] = nan;
    } else {
      (void)hu;
    }
    (void)d, (void)U, (void)dist, (void)pin, (void)out;
    return false;
  }
}

// The joint scaled score's third derivatives, u3[j * n_triples + packed_triple<E>(a, b, c)]; out and pin to order 4
template <int E, int P, class D, int K>
LAPLACE_HD bool joint_scaled_score_d3(double d, const int* U, int n_u, const D& dist,
                                      const predictor_value<E, K>* const* pin, const predictor_value<E, K>& out,
                                      double* u3) {
  static_assert(K >= 4, "joint_scaled_score_d3 needs values of order 4");
  constexpr int n_triples = E * (E + 1) * (E + 2) / 6;
  if constexpr (score_scaling_compiled<D, E>()) {
    predictor_value<E, K> Ach[P * (P + 1) / 2];
    detail_outer::expected_info_chained<E, P, 3>(dist, pin, Ach);
    double r[E];
    bool ok = true;
    for (int a = 0; a < E; ++a)
      for (int b = a; b < E; ++b)
        for (int c = b; c < E; ++c) {
          const int t[3] = {a, b, c};
          ok = joint_score_tuple<E, P, K>(d, U, n_u, Ach, pin, out, t, 3, r) && ok;
          for (int j = 0; j < n_u; ++j) u3[j * n_triples + packed_triple<E>(a, b, c)] = r[j];
        }
    if (!ok)
      for (int q = 0; q < n_u * n_triples; ++q) u3[q] = Kokkos::Experimental::quiet_NaN_v<double>;
    return ok;
  } else {
    for (int q = 0; q < n_u * n_triples; ++q) u3[q] = Kokkos::Experimental::quiet_NaN_v<double>;
    (void)d, (void)U, (void)dist, (void)pin, (void)out;
    return false;
  }
}

// The joint scaled score's fourth derivatives, u4[j * n_quads + packed_quad<E>(a, b, c, e)]; out and pin to order 5
template <int E, int P, class D, int K>
LAPLACE_HD bool joint_scaled_score_d4(double d, const int* U, int n_u, const D& dist,
                                      const predictor_value<E, K>* const* pin, const predictor_value<E, K>& out,
                                      double* u4) {
  static_assert(K >= 5, "joint_scaled_score_d4 needs values of order 5");
  constexpr int n_quads = E * (E + 1) * (E + 2) * (E + 3) / 24;
  if constexpr (score_scaling_compiled<D, E>()) {
    predictor_value<E, K> Ach[P * (P + 1) / 2];
    detail_outer::expected_info_chained<E, P, 4>(dist, pin, Ach);
    double r[E];
    bool ok = true;
    for (int a = 0; a < E; ++a)
      for (int b = a; b < E; ++b)
        for (int c = b; c < E; ++c)
          for (int e = c; e < E; ++e) {
            const int t[4] = {a, b, c, e};
            ok = joint_score_tuple<E, P, K>(d, U, n_u, Ach, pin, out, t, 4, r) && ok;
            for (int j = 0; j < n_u; ++j) u4[j * n_quads + packed_quad<E>(a, b, c, e)] = r[j];
          }
    if (!ok)
      for (int q = 0; q < n_u * n_quads; ++q) u4[q] = Kokkos::Experimental::quiet_NaN_v<double>;
    return ok;
  } else {
    for (int q = 0; q < n_u * n_quads; ++q) u4[q] = Kokkos::Experimental::quiet_NaN_v<double>;
    (void)d, (void)U, (void)dist, (void)pin, (void)out;
    return false;
  }
}

}  // namespace laplace::engine::detail_recursion
