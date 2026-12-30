// The eigen route of newton_optimizer on an objective that bounds some of its coordinates: the others are in the units of
// the data, and the run does not depend on these units (compute_in_own_units() in optimizers/newton.hpp). Host code only.

#include <doctest/doctest.h>

#include <laplace/optimizers/minimize.hpp>
#include <laplace/optimizers/newton.hpp>

#include "test_problems.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace own_units_test {

namespace lo = laplace::optimizers;
namespace tp = optimizer_test_problems;
constexpr double inf = std::numeric_limits<double>::infinity();

// Minus the log-likelihood of ten Gaussian values with mean m and log standard deviation s, whose mean is 50 and variance 1;
// m is U times the coordinate 0. The Hessian is indefinite where the mean is far from 50.
struct gaussian_mean : tp::problem_base<gaussian_mean> {
  static constexpr double n = 10.0;
  double U;
  explicit gaussian_mean(double unit) : U(unit) { this->x0 = {0.0, 0.0}; }
  double max_component_step(int i) const { return i == 0 ? inf : 5.0; }
  double evaluate(const tp::point& x, const tp::vector* g, tp::matrix* H) const {
    const double r = U * x(0) - 50.0, w = std::exp(-2.0 * x(1)), square = 1.0 + r * r;
    if (g) (*g)(0) = n * w * r * U, (*g)(1) = n * (1.0 - w * square);
    if (H) (*H)(0, 0) = n * w * U * U, (*H)(1, 1) = 2.0 * n * w * square, (*H)(0, 1) = (*H)(1, 0) = -2.0 * n * w * r * U;
    return n * (x(1) + 0.5 * w * square);
  }
};
static_assert(lo::component_step_objective<gaussian_mean>);

struct run {
  lo::optimizer_report report;
  std::vector<std::vector<double>> points;
};
run minimize_in_units(double unit) {
  gaussian_mean p(unit);
  lo::newton_optimizer<> newton;
  run r;
  r.points.push_back({0.0, 0.0});
  newton.trace = [&](const lo::optimizer_trace_point& q) { r.points.push_back({q.point(0), q.point(1)}); };
  r.report = lo::minimize(newton, p, lo::optimizer_vector("x0", 2));
  return r;
}

}  // namespace own_units_test

TEST_CASE("newton: the run does not depend on the units of the coordinates without a bound") {
  using namespace own_units_test;
  const run one = minimize_in_units(1.0);
  REQUIRE(lo::optimizer_succeeded(one.report.status));
  CHECK(std::abs(one.report.point(0) - 50.0) <= 1e-3);
  MESSAGE("iterations ", one.report.iterations, ", evaluations ", one.report.value_evaluations);
  for (const double unit : {1e-4, 1e-2, 1e4}) {
    CAPTURE(unit);
    const run other = minimize_in_units(unit);
    CHECK(lo::optimizer_succeeded(other.report.status));
    CHECK(other.report.iterations == one.report.iterations);
    CHECK(other.report.value_evaluations == one.report.value_evaluations);
    REQUIRE(other.points.size() == one.points.size());
    double worst = 0.0;
    for (std::size_t k = 0; k < one.points.size(); ++k)
      worst = std::max({worst, std::abs(unit * other.points[k][0] - one.points[k][0]), std::abs(other.points[k][1] - one.points[k][1])});
    MESSAGE("largest difference of the points ", worst);
    CHECK(worst <= 1e-8);
  }
}

TEST_CASE("newton: a step of the eigen route moves a bounded coordinate by at most max_modified_step") {
  using namespace own_units_test;
  const run r = minimize_in_units(1e-4);
  gaussian_mean p(1e-4);
  int modified = 0;
  for (std::size_t k = 0; k + 1 < r.points.size(); ++k) {
    const lo::optimizer_vector x("x", 2), g("g", 2);
    x(0) = r.points[k][0], x(1) = r.points[k][1];
    tp::matrix H("H", 2, 2);
    p.evaluate(x, &g, &H);
    if (H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0) > 0.0) continue;
    ++modified;
    CHECK(std::abs(r.points[k + 1][1] - r.points[k][1]) <= 1.0 + 1e-12);
  }
  CHECK(modified >= 1);
}
