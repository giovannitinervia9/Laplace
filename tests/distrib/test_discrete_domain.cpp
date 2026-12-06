// The log mass of poisson, negbin2, negbin1, geometric, binomial and betabinom off their support (a
// negative, non-integer or infinite point, and NaN) is -infinity, inside a Kokkos kernel on the default
// execution space; on the support it is finite.
#include <doctest/doctest.h>

#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/geometric.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>

namespace ld = laplace::distrib;

namespace {
constexpr int n_laws = 6;
constexpr int n_points = 7;
constexpr int n_off = 5;  // the first n_off points are off the support, the last two on it
constexpr double points[n_points] = {-1.0, 2.5, -0.5, 1e-300, ld::distrib_infinity, 0.0, 3.0};
}  // namespace

// out(law, point); a named function with external linkage holds the kernel (not a lambda in a TEST_CASE:
// see the comment on gaussian3_kernel_case in test_gaussian3.cpp)
void discrete_domain_kernel(Kokkos::View<double**, Kokkos::LayoutRight> out) {
  Kokkos::parallel_for(
      "discrete_domain", n_points + 1, KOKKOS_LAMBDA(const int i) {
        const double pts[n_points] = {-1.0, 2.5, -0.5, 1e-300, ld::distrib_infinity, 0.0, 3.0};
        const double y = i < n_points ? pts[i] : Kokkos::nan("");
        out(0, i) = ld::poisson_distrib{3.0}.logpmf(y);
        out(1, i) = ld::negbin2_distrib{2.0, 1.5}.logpmf(y);
        out(2, i) = ld::negbin1_distrib{2.0, 1.5}.logpmf(y);
        out(3, i) = ld::geometric_distrib{2.0}.logpmf(y);
        out(4, i) = ld::binomial_distrib{0.3, 20.0}.logpmf(y);
        out(5, i) = ld::betabinom_distrib{0.3, 0.2, 20.0}.logpmf(y);
      });
}

TEST_CASE("distrib poisson, negbin2, negbin1, geometric, binomial, betabinom: log mass off the support") {
  Kokkos::View<double**, Kokkos::LayoutRight> out("out", n_laws, n_points + 1);
  discrete_domain_kernel(out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int law = 0; law < n_laws; ++law)
    for (int i = 0; i <= n_points; ++i) {
      INFO("law " << law << " point " << (i < n_points ? points[i] : NAN));
      if (i >= n_off && i < n_points) CHECK(std::isfinite(h(law, i)));
      else CHECK(h(law, i) == -INFINITY);
    }
}
