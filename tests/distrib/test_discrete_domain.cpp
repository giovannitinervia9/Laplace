// The log mass of poisson, negbin2, negbin1 and geometric off their support (a negative or non-integer
// point, and NaN) is -infinity, inside a Kokkos kernel on the default execution space; on the support it
// is finite.
#include <doctest/doctest.h>

#include <laplace/distrib/geometric.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>

namespace ld = laplace::distrib;

namespace {
constexpr int n_points = 6;
constexpr double points[n_points] = {-1.0, 2.5, -0.5, 1e-300, 0.0, 3.0};  // the last two on the support
}  // namespace

// out(law, point); a named function with external linkage holds the kernel (not a lambda in a TEST_CASE:
// see the comment on gaussian3_kernel_case in test_gaussian3.cpp)
void discrete_domain_kernel(Kokkos::View<double**, Kokkos::LayoutRight> out) {
  Kokkos::parallel_for(
      "discrete_domain", n_points + 1, KOKKOS_LAMBDA(const int i) {
        const double pts[n_points] = {-1.0, 2.5, -0.5, 1e-300, 0.0, 3.0};
        const double y = i < n_points ? pts[i] : Kokkos::nan("");
        out(0, i) = ld::poisson_distrib{3.0}.logpmf(y);
        out(1, i) = ld::negbin2_distrib{2.0, 1.5}.logpmf(y);
        out(2, i) = ld::negbin1_distrib{2.0, 1.5}.logpmf(y);
        out(3, i) = ld::geometric_distrib{2.0}.logpmf(y);
      });
}

TEST_CASE("distrib poisson, negbin2, negbin1, geometric: log mass off the support") {
  Kokkos::View<double**, Kokkos::LayoutRight> out("out", 4, n_points + 1);
  discrete_domain_kernel(out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int law = 0; law < 4; ++law)
    for (int i = 0; i <= n_points; ++i) {
      INFO("law " << law << " point " << (i < n_points ? points[i] : NAN));
      if (i == 4 || i == 5) CHECK(std::isfinite(h(law, i)));
      else CHECK(h(law, i) == -INFINITY);
    }
}
