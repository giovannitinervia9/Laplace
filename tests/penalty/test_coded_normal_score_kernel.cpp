// coded_normal_score_penalty inside a kernel: value, second order in the coefficients, first order in every
// hyperparameter and the start, against the same on the host.
#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <vector>

namespace coded_normal_score_kernel_test {

namespace ld = laplace::distrib;
namespace lpd = laplace::pdmat;

using coupling = ld::mvgaussian1_distrib<lpd::ar1_pdmat>;
using coded = laplace::penalty::coded_normal_score_penalty<coupling, ld::gaussian1_distrib, ld::gamma1_distrib>;
constexpr int d = 3, n_theta = 7, n_results = 1 + 6 + n_theta + d;

// value, the lower triangle of the Hessian, the gradient in theta, the medians
LAPLACE_HD void evaluate(const coded& p, double* w, double* out) {
  const double theta[n_theta] = {2.0, 0.5, 0.3, 1.2, 1.5, 0.4, 0.6};
  const double b[d] = {1.4, -0.7, 2.2};
  const auto st = p.theta_state(theta, w);
  double* scratch = w + p.state_size();
  out[0] = p.value(st, b, scratch);
  p.value_dbeta_dk<2, 0>(st, b, nullptr, out + 1, scratch);
  for (int j = 0; j < n_theta; ++j) p.value_dbeta_dk<0, 1>(st, b, &j, out + 7 + j, scratch);
  p.start_value(theta, out + 7 + n_theta);
}

// a named function with external linkage: nvcc tags a device lambda with the address of its enclosing function
void run_kernel(const coded& p, const Kokkos::View<double*>& work, const Kokkos::View<double*>& out) {
  Kokkos::parallel_for("coded_normal_score_kernel", 1, KOKKOS_LAMBDA(int) { evaluate(p, &work(0), &out(0)); });
}

TEST_CASE("coded normal score penalty: in a kernel as on the host") {
  const coded p(coupling(lpd::ar1_pdmat(d)), {1, 0, 1});
  REQUIRE(p.theta_size() == n_theta);
  const int n = p.state_size() + p.scratch_size();
  const Kokkos::View<double*> work("work", static_cast<std::size_t>(n)), out("out", n_results);
  run_kernel(p, work, out);
  const auto got = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> w(static_cast<std::size_t>(n)), host(n_results);
  evaluate(p, w.data(), host.data());
  for (int i = 0; i < n_results; ++i) {
    CAPTURE(i);
    const double h = host[static_cast<std::size_t>(i)];
    const bool zero = i == 4;  // coordinates 0 and 2 of an AR(1) are independent given coordinate 1
    CHECK((h == 0.0) == zero);
    CHECK(std::abs(got(i) - h) <= 1e-12 * (zero ? 1.0 : std::abs(h)));
  }
}

}  // namespace coded_normal_score_kernel_test
