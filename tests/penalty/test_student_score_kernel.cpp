// coded_normal_score_penalty with student_score_coupling inside a kernel: value, (1, 0), (2, 0), (4, 0),
// and first order in every hyperparameter, against the same on the host.
#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>
#include <laplace/penalty/student_score_coupling.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace student_score_kernel_test {

namespace ld = laplace::distrib;
namespace lpen = laplace::penalty;
namespace lpd = laplace::pdmat;

using student_e = ld::mvstudent_t1_distrib<lpd::ar1_pdmat>;
using coupling = lpen::student_score_coupling<student_e>;
using coded = lpen::coded_normal_score_penalty<coupling, ld::gaussian1_distrib, ld::gamma1_distrib>;

constexpr int d = 3;
constexpr int n_theta = 8;
constexpr int n_d1 = 3;
constexpr int n_d2 = 6;
constexpr int n_d4 = 15;
constexpr int off_d1 = 1;
constexpr int off_d2 = off_d1 + n_d1;
constexpr int off_d4 = off_d2 + n_d2;
constexpr int off_th = off_d4 + n_d4;
constexpr int n_results = off_th + n_theta;

constexpr double bound_kernel = 1e-12;  // 0 on gcc

LAPLACE_HD void evaluate(const coded& p, double* w, double* out) {
  const double theta[n_theta] = {2.0, 0.5, 0.3, 1.2, 1.5, 0.4, 0.6, 5.0};
  const double b[d] = {1.4, -0.7, 2.2};
  const auto st = p.theta_state(theta, w);
  double* scratch = w + p.state_size();
  out[0] = p.value(st, b, scratch);
  p.value_dbeta_dk<1, 0>(st, b, nullptr, out + off_d1, scratch);
  p.value_dbeta_dk<2, 0>(st, b, nullptr, out + off_d2, scratch);
  p.value_dbeta_dk<4, 0>(st, b, nullptr, out + off_d4, scratch);
  for (int j = 0; j < n_theta; ++j) p.value_dbeta_dk<0, 1>(st, b, &j, out + off_th + j, scratch);
}

// A named function with external linkage: nvcc tags a device lambda with the address of its enclosing function.
void run_kernel(const coded& p, const Kokkos::View<double*>& work, const Kokkos::View<double*>& out) {
  Kokkos::parallel_for("student_score_kernel", 1, KOKKOS_LAMBDA(int) { evaluate(p, &work(0), &out(0)); });
}

TEST_CASE("student score penalty: in a kernel as on the host") {
  const coded p(coupling(student_e(lpd::ar1_pdmat(d))), {1, 0, 1});
  REQUIRE(p.theta_size() == n_theta);
  const int n = p.state_size() + p.scratch_size();
  const Kokkos::View<double*> work("work", static_cast<std::size_t>(n));
  const Kokkos::View<double*> out("out", n_results);
  run_kernel(p, work, out);
  const auto got = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  std::vector<double> w(static_cast<std::size_t>(n), 0.0);
  std::vector<double> host(n_results, 0.0);
  evaluate(p, w.data(), host.data());

  const auto check_block = [&](const std::string& name, int start, int count) {
    double max_err = 0.0, max_ref = 0.0;
    for (int i = start; i < start + count; ++i) {
      const double h = host[static_cast<std::size_t>(i)];
      max_err = std::max(max_err, std::abs(got(i) - h));
      max_ref = std::max(max_ref, std::abs(h));
    }
    const double rel = max_err / (max_ref > 0.0 ? max_ref : 1.0);
    MESSAGE((std::string("student score kernel ") + name), ": ", rel);
    CHECK(rel <= bound_kernel);
  };

  check_block(std::string("value"), 0, 1);
  check_block(std::string("(1, 0)"), off_d1, n_d1);
  check_block(std::string("(2, 0)"), off_d2, n_d2);
  check_block(std::string("(4, 0)"), off_d4, n_d4);
  check_block(std::string("(0, 1)"), off_th, n_theta);
}

}  // namespace student_score_kernel_test
