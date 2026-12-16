#pragma once

// The scaled score u = K^{-d} dl/deta_G of a recursive model and its derivatives in the E linear
// predictors to order 0, 1 or 2, where K = sum_{j,k} I_jk(theta) theta_{j,G} theta_{k,G} is the
// expected information of predictor G. At d == 0 the unscaled path is taken without reading the
// distribution's expected information.

#include <laplace/core/config.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/engine/detail/expected_info_core.hpp>
#include <laplace/engine/predictor_tensor.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>

namespace laplace::engine::detail_recursion {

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
}

}  // namespace laplace::engine::detail_recursion
