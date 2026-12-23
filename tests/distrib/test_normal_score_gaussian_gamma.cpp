// Normal score z = Phi^-1(F(y; theta)) and its derivatives for gaussian1 and gamma1
// against mpmath references (tests/data/reference/distrib_normal_score.csv),
// plus support-end limits and log-slope identities.
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>

#include "normal_score_reference.hpp"

#include <Kokkos_Core.hpp>

#include <cmath>

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

void normal_score_eval_support_ends(double (&out_vals)[3]) {
  Kokkos::View<double*, Kokkos::LayoutRight> out("normal_score_ends", 3);
  Kokkos::parallel_for(
      "normal_score_ends", 1, KOKKOS_LAMBDA(const int) {
        const ld::gamma1_distrib d{2.0, 0.5};
        out(0) = ld::distrib_normal_score(d, 0.0);
        out(1) = ld::distrib_normal_score(d, -1.0);
        out(2) = ld::distrib_normal_score(d, ld::distrib_infinity);
      });
  auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < 3; ++i) out_vals[i] = h_out(i);
}

void normal_score_eval_log_slope(ld::normal_score_orders<2>& result) {
  Kokkos::View<ld::normal_score_orders<2>*, Kokkos::LayoutRight> out("normal_score_log_slope", 1);
  Kokkos::parallel_for(
      "normal_score_log_slope", 1, KOKKOS_LAMBDA(const int) {
        const ld::gamma1_distrib d{2.0, 0.5};
        out(0) = ld::distrib_normal_score_orders<6>(d, 1.7);
      });
  auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  result = h_out(0);
}

TEST_CASE("normal score: gaussian1 against mpmath") {
  const double bound_theta[5] = {4, 4, 4, 4, 7.8};
  const double bound_y[2][6] = {{15, 87, 550, 3600, 24000, 160000},
                                {70, 2100, 63000, 1.9e+06, 5.7e+07, 1.8e+09}};
  normal_score_reference_case<ld::gaussian1_distrib>("gaussian1", bound_theta, bound_y);
}

TEST_CASE("normal score: gamma1 against mpmath") {
  const double bound_theta[5] = {9.5, 13, 14, 59, 160};
  const double bound_y[2][6] = {{84, 580, 4000, 28000, 200000, 1.4e+06},
                                {1100, 41000, 1.7e+06, 6.3e+07, 2.5e+09, 9.6e+10}};
  normal_score_reference_case<ld::gamma1_distrib>("gamma1", bound_theta, bound_y);
}

TEST_CASE("normal score: ends of the support") {
  double vals[3] = {};
  normal_score_eval_support_ends(vals);
  CHECK(vals[0] == -ld::distrib_infinity);
  CHECK(vals[1] == -ld::distrib_infinity);
  CHECK(vals[2] == ld::distrib_infinity);
}

TEST_CASE("normal score: log slope") {
  ld::normal_score_orders<2> ord;
  normal_score_eval_log_slope(ord);

  const double ref_w00 = std::log(ord.z0[1]);
  CHECK(std::fabs(ord.w0[0] - ref_w00) <= 1e-13 * std::fabs(ref_w00));

  const double ref_w01 = ord.z0[2] / ord.z0[1];
  CHECK(std::fabs(ord.w0[1] - ref_w01) <= 1e-13 * std::fabs(ref_w01));

  for (int p = 0; p < 2; ++p) {
    const double ref_w10p = ord.z1[1][p] / ord.z0[1];
    CHECK(std::fabs(ord.w1[0][p] - ref_w10p) <= 1e-13 * std::fabs(ref_w10p));
  }
}
