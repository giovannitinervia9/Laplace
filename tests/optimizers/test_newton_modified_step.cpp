// The bound on a direction of the eigen route of newton_optimizer: it starts at max_modified_step, grows by
// modified_step_growth after a bounded step accepted whole, and comes back after a shortened one (optimizers/newton.hpp).
// Host code only.

#include <doctest/doctest.h>

#include <laplace/optimizers/minimize.hpp>
#include <laplace/optimizers/newton.hpp>

#include "test_problems.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace modified_step_test {

namespace lo = laplace::optimizers;
namespace tp = optimizer_test_problems;

// f = -a x^2 / 2 - b x - c log(w - x), defined for x < w: concave until c / (w - x)^2 = a, then convex up to the wall at w
struct wall_problem : tp::problem_base<wall_problem> {
  static constexpr double a = 1e-3, b = 1.0, c = 1.0, w = 1000.0;
  int refused = 0;
  explicit wall_problem(double start) { this->x0 = {start}; }
  double evaluate(const tp::point& x, const tp::vector* g, tp::matrix* H) {
    const double room = w - x(0);
    if (!(room > 0.0)) {
      ++refused;
      return std::numeric_limits<double>::infinity();
    }
    if (g) (*g)(0) = -a * x(0) - b + c / room;
    if (H) (*H)(0, 0) = -a + c / (room * room);
    return -0.5 * a * x(0) * x(0) - b * x(0) - c * std::log(room);
  }
  // the root of a x + b = c / (w - x) next to the wall, in the distance v = w - x: a v^2 - (a w + b) v + c = 0
  static double minimum() {
    const double s = a * w + b;
    return w - 2.0 * c / (s + std::sqrt(s * s - 4.0 * a * c));
  }
};

// f = (x - 5000)^2 / 2: the Newton step from 0 is 5000
struct far_quadratic : tp::problem_base<far_quadratic> {
  far_quadratic() { this->x0 = {0.0}; }
  double evaluate(const tp::point& x, const tp::vector* g, tp::matrix* H) const {
    if (g) (*g)(0) = x(0) - 5000.0;
    if (H) (*H)(0, 0) = 1.0;
    return 0.5 * (x(0) - 5000.0) * (x(0) - 5000.0);
  }
};

struct run {
  lo::optimizer_report report;
  std::vector<std::vector<double>> points{};
};

template <class P>
run minimize_with(P& problem, double start_bound, double growth) {
  run r;
  lo::newton_optimizer<> newton;
  newton.max_modified_step = start_bound, newton.modified_step_growth = growth;
  const int n = problem.size();
  lo::optimizer_vector x0("x0", n);
  for (int i = 0; i < n; ++i) x0(i) = problem.x0[i];
  r.points.push_back(problem.x0);
  newton.trace = [&](const lo::optimizer_trace_point& p) {
    std::vector<double> v(n);
    for (int i = 0; i < n; ++i) v[i] = p.point(i);
    r.points.push_back(v);
  };
  r.report = newton.run(problem, x0);
  return r;
}

}  // namespace modified_step_test

TEST_CASE("optimizers: the bound of a modified Newton step grows, and comes back at a wall") {
  using namespace modified_step_test;
  SUBCASE("growth 10 from a bound of 1") {
    wall_problem p(0.0);
    const run r = minimize_with(p, 1.0, 10.0);
    REQUIRE(r.points.size() >= 7);
    // steps of 1, 10 and 100; 1000 passes the wall and is halved, so that the bound is 500 and not 10000
    const double expected[5] = {0.0, 1.0, 11.0, 111.0, 611.0};
    for (int k = 0; k < 5; ++k) CHECK(std::abs(r.points[k][0] - expected[k]) <= 1e-9);
    CHECK(r.points[5][0] - r.points[4][0] <= 500.0);
    CHECK(p.refused > 0);
    for (const auto& x : r.points) CHECK(x[0] < wall_problem::w);
    CHECK(lo::optimizer_succeeded(r.report.status));
    CHECK(std::abs(r.report.point(0) - wall_problem::minimum()) <= 1e-2);
  }
  SUBCASE("the bound starts at max_modified_step") {
    wall_problem p(0.0);
    const run r = minimize_with(p, 3.0, 2.0);
    REQUIRE(r.points.size() >= 4);
    const double expected[4] = {0.0, 3.0, 9.0, 21.0};
    for (int k = 0; k < 4; ++k) CHECK(std::abs(r.points[k][0] - expected[k]) <= 1e-9);
    CHECK(lo::optimizer_succeeded(r.report.status));
  }
  SUBCASE("growth 1 keeps the bound") {
    wall_problem p(0.0);
    const run r = minimize_with(p, 1.0, 1.0);
    CHECK(r.report.status == lo::optimizer_status::iteration_budget);
    REQUIRE(r.points.size() == 201);
    for (std::size_t k = 0; k < r.points.size(); ++k) CHECK(std::abs(r.points[k][0] - double(k)) <= 1e-9);
  }
}

TEST_CASE("optimizers: a Newton step with a Cholesky factor is not bounded by the bound of a modified step") {
  using namespace modified_step_test;
  far_quadratic p;
  const run r = minimize_with(p, 1.0, 1.0);
  CHECK(lo::optimizer_succeeded(r.report.status));
  CHECK(r.report.iterations == 1);
  CHECK(std::abs(r.report.point(0) - 5000.0) <= 1e-9);
}

TEST_CASE("optimizers: Brown badly scaled with the growing and with the fixed bound") {
  using namespace modified_step_test;
  tp::brown_badly_scaled_problem p;
  const run growing = minimize_with(p, 1.0, lo::newton_optimizer<>{}.modified_step_growth), fixed = minimize_with(p, 1.0, 1.0);
  MESSAGE("iterations: growing ", growing.report.iterations, ", fixed ", fixed.report.iterations);
  for (const run* r : {&growing, &fixed}) {
    CHECK(lo::optimizer_succeeded(r->report.status));
    CHECK(r->report.value <= 2e-6);
  }
  CHECK(growing.report.iterations <= 15);
  CHECK(fixed.report.iterations >= 100);
}
