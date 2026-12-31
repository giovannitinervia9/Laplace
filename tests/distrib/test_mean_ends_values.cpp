// The log-densities of the exponential, gamma1 and beta laws at a mean at the end of its range, or rounded to it: the limit
// is -infinity, where the formula alone would give infinity minus infinity. And the derivatives of a law adjusted at 0, at
// y = 1 and a mean so small that both its terms overflow: they are finite there.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/beta.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/poisson.hpp>

#include <Kokkos_Core.hpp>
#include <limits>

namespace ld = laplace::distrib;

void mean_ends_values_kernel(const Kokkos::View<double*>& out) {
  Kokkos::parallel_for(
      "mean_ends_values", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(int) {
        const double inf = Kokkos::Experimental::infinity_v<double>;
        out(0) = ld::exponential_distrib{0.0}.logpdf(1.3);
        out(1) = ld::exponential_distrib{inf}.logpdf(1.3);
        out(2) = ld::gamma1_distrib{0.0, 0.5}.logpdf(1.3);
        out(3) = ld::gamma1_distrib{inf, 0.5}.logpdf(1.3);
        out(4) = ld::beta_distrib{0.0, 2.0}.logpdf(0.3);
        out(5) = ld::beta_distrib{1.0, 2.0}.logpdf(0.3);
      });
}

TEST_CASE("distrib: the log-density of exponential, gamma1 and beta at the ends of the mean") {
  const Kokkos::View<double*> out("out", 6);
  mean_ends_values_kernel(out);
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < 6; ++i) {
    CAPTURE(i);
    CHECK(h(i) == -std::numeric_limits<double>::infinity());
  }
}

template <int K, class D>
LAPLACE_HD int not_finite(const D& d, double y) {
  const auto t = d.template logpmf_dk<K>(y);
  int n = 0;
  for (int i = 0; i < t.size; ++i) n += !(t[i] - t[i] == 0.0);
  return n;
}

void adjusted_small_mean_kernel(const Kokkos::View<int**, Kokkos::LayoutRight>& out) {
  Kokkos::parallel_for(
      "adjusted_small_mean", Kokkos::RangePolicy<>(0, 2), KOKKOS_LAMBDA(int k) {
        const double mu = k == 0 ? 1e-200 : 1e-280;
        const auto p = ld::zero_adjusted(ld::poisson_distrib{mu}, 0.4);
        const auto q = ld::zero_adjusted(ld::negbin1_distrib{mu, 0.7}, 0.4);
        out(k, 0) = not_finite<2>(p, 1.0) + not_finite<2>(q, 1.0);
        out(k, 1) = not_finite<4>(p, 1.0) + not_finite<4>(q, 1.0);
        out(k, 2) = not_finite<6>(p, 1.0) + not_finite<6>(q, 1.0);
        out(k, 3) = not_finite<2>(p, 2.0);  // the mass at 2 goes to 0: the derivative is infinite, and it is not hidden
      });
}

TEST_CASE("distrib: the derivatives of a law adjusted at 0, at y = 1 and a tiny mean") {
  const Kokkos::View<int**, Kokkos::LayoutRight> out("out", 2, 4);
  adjusted_small_mean_kernel(out);
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int k = 0; k < 2; ++k) {
    CAPTURE(k);
    for (int j = 0; j < 3; ++j) CHECK(h(k, j) == 0);
    CHECK(h(k, 3) > 0);
  }
}
