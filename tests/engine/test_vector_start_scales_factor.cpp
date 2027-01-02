// Engine vector-response fit across variable scale ratios for the multivariate Gaussian and Student t whose
// covariance has one factor.
#include "vector_start_scales.hpp"

#include <laplace/pdmat/factor_analytic.hpp>

namespace {
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using gaussian_factor = ld::mvgaussian1_distrib<lp::factor_analytic_pdmat>;
using student_factor = ld::mvstudent_t1_distrib<lp::factor_analytic_pdmat>;
}  // namespace

// Where the Hessian is not positive definite the modified step depends on the units: 5 to 8 iterations at ratio 1 and up to 12 at
// the others. The last step can end anywhere below the tolerance of the search, 1e-6: 5.0e-10 of the objective.
TEST_CASE("engine vector start scales: mvgaussian1 factor analytic") {
  start_scales_test::check_scales<gaussian_factor, false>(
      "mvgaussian1 factor analytic", [](int d) { return gaussian_factor(lp::factor_analytic_pdmat(d, 1)); }, 14, {3, 4}, 2e-9);
}

TEST_CASE("engine vector start scales: mvstudent_t1 factor analytic") {
  start_scales_test::check_scales<student_factor, true>(
      "mvstudent_t1 factor analytic", [](int d) { return student_factor(lp::factor_analytic_pdmat(d, 1)); }, 14, {3, 4}, 2e-9);
}

// The last variable has no unique variance, so that its estimate goes to 0, and its unit is 1 or 1000. Its slope starts
// at 0 and is 1000 times larger in the second unit; from a start with a unique variance near 0 that fit does not end.
TEST_CASE("engine vector start scales: one factor, a unique variance that goes to 0") {
  using namespace start_scales_test;
  using list = le::distrib_list<gaussian_factor>;
  constexpr int n = 200, d = 4;
  constexpr double unit = 1e3;
  portable_draws draws{std::mt19937_64(20261226)};
  sample data[2];
  for (int i = 0; i < n; ++i) {
    const double x = draws.normal();
    const double common = draws.normal();
    for (int k = 0; k < 2; ++k) data[k].x.push_back(x);
    for (int a = 0; a < d; ++a) {
      const double e = draws.normal(), mean = 0.4 + 0.5 * x + 0.7 * common;
      data[0].y.push_back(a == d - 1 ? mean : mean + 0.7 * e);
      data[1].y.push_back(a == d - 1 ? unit * mean : mean + 0.7 * e);
    }
  }
  double value[2];
  for (int k = 0; k < 2; ++k) {
    INFO("d=", d, " unit=", k ? unit : 1.0);
    const le::row_model m =
        make_model<gaussian_factor, false>(gaussian_factor(lp::factor_analytic_pdmat(d, 1)), data[k].y, data[k].x);
    le::row_model_objective<list> o(m, {});
    const auto r = lo::newton_optimizer<>{}.run(o, vector_fit_test::vec(le::row_model_start_value<list>(m)));
    CHECK(lo::optimizer_succeeded(r.status));
    CHECK(r.iterations <= 30);
    value[k] = r.value;
    if (print_errors()) std::printf("vanishing unique variance d %d unit %g: iterations %d\n", d, k ? unit : 1.0, r.iterations);
  }
  const double e = std::fabs(value[1] - n * std::log(unit) - value[0]) / std::fabs(value[0]);
  CHECK(e <= 2e-9);
  if (print_errors()) std::printf("vanishing unique variance d %d: objective %.2e\n", d, e);
}
