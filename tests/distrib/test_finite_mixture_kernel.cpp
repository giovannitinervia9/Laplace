// finite_mixture_distrib inside a Kokkos kernel: the value, orders 4 and 6 of the log-density and the
// cumulative functions of a two-component Gaussian mixture, against the same calls on the host.
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gaussian1.hpp>

#include <Kokkos_Core.hpp>

#include <doctest/doctest.h>

namespace {
namespace ld = laplace::distrib;
using gmix = ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>;

LAPLACE_HD double mixture_sample(int i) {
  const double y = -2.0 + 0.25 * i;
  const gmix d{.component = {ld::gaussian1_distrib{-0.5, 1.2}, ld::gaussian1_distrib{1.4, 0.7}}, .mix_alr = {0.4}};
  return d.logpdf(y) + d.logpdf_d4(y)[17] + d.logpdf_d6(y)[100] + d.log_cdf(y) + d.log_ccdf_d2(y)[5];
}
}  // namespace

// The kernel lives in a named function with external linkage, not in the body of the TEST_CASE: see the
// comment on gaussian3_kernel_case in test_gaussian3.cpp for why.
void finite_mixture_kernel_case() {
  const int n = 24;
  Kokkos::View<double*> out("out", n);
  Kokkos::parallel_for("distrib_finite_mixture", n, KOKKOS_LAMBDA(const int i) { out(i) = mixture_sample(i); });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < n; ++i) {
    INFO("i = " << i);
    CHECK(h(i) == doctest::Approx(mixture_sample(i)).epsilon(1e-12));
  }
}

TEST_CASE("finite_mixture: a Gaussian mixture inside a kernel") { finite_mixture_kernel_case(); }
