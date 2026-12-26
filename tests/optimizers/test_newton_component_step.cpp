// The bound of single coordinates in one step of newton_optimizer (component_step_objective, optimizers/newton.hpp).
// Host code only.

#include <doctest/doctest.h>

#include <laplace/optimizers/minimize.hpp>
#include <laplace/optimizers/newton.hpp>

#include "test_problems.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace component_step_test {

namespace lo = laplace::optimizers;
namespace tp = optimizer_test_problems;
constexpr double inf = std::numeric_limits<double>::infinity();

// f = (x0 - 100)^2 / 2 + (x1 - 10)^2 / 2, whose Newton step from the origin is (100, 10)
template <class P>
struct far_minimum : tp::problem_base<P> {
  far_minimum() { this->x0 = {0.0, 0.0}, this->x_star = {100.0, 10.0}; }
  double evaluate(const tp::point& x, const tp::vector* g, tp::matrix* H) const {
    const double a = x(0) - 100.0, b = x(1) - 10.0;
    if (g) (*g)(0) = a, (*g)(1) = b;
    if (H) (*H)(0, 0) = (*H)(1, 1) = 1.0, (*H)(0, 1) = (*H)(1, 0) = 0.0;
    return 0.5 * (a * a + b * b);
  }
};
struct unbounded : far_minimum<unbounded> {};
struct bounded : far_minimum<bounded> {
  double limit[2] = {inf, inf};
  double max_component_step(int i) const { return limit[i]; }
};
static_assert(lo::component_step_objective<bounded>);
static_assert(!lo::component_step_objective<unbounded>);

struct run {
  lo::optimizer_report report;
  std::vector<double> points;  // the accepted points, two numbers each
};
template <class P>
run minimize_from_origin(P problem) {
  run r;
  lo::newton_optimizer<> newton;
  newton.trace = [&](const lo::optimizer_trace_point& p) { r.points.push_back(p.point(0)), r.points.push_back(p.point(1)); };
  r.report = lo::minimize(newton, problem, lo::optimizer_vector("x0", 2));
  return r;
}

// the point after the first step
std::vector<double> first_step(const run& r) {
  for (std::size_t k = 0; k < r.points.size(); k += 2)
    if (r.points[k] != 0.0 || r.points[k + 1] != 0.0) return {r.points[k], r.points[k + 1]};
  return {0.0, 0.0};
}

}  // namespace component_step_test

using namespace component_step_test;

TEST_CASE("newton: a bound on one coordinate shortens the whole step and keeps its direction") {
  bounded p;
  p.limit[0] = 5.0;
  const run r = minimize_from_origin(p);
  const auto x = first_step(r);
  CHECK(std::abs(x[0] - 5.0) <= 1e-14);
  CHECK(std::abs(x[1] - 0.5) <= 1e-14);
  CHECK(lo::optimizer_succeeded(r.report.status));
  CHECK(std::abs(r.report.point(0) - 100.0) <= 1e-12);
  CHECK(std::abs(r.report.point(1) - 10.0) <= 1e-12);

  p.limit[1] = 0.1;  // the tightest of the two decides
  const auto y = first_step(minimize_from_origin(p));
  CHECK(std::abs(y[0] - 1.0) <= 1e-14);
  CHECK(std::abs(y[1] - 0.1) <= 1e-14);
}

TEST_CASE("newton: without a finite bound the points are those of an objective without the member") {
  const run with = minimize_from_origin(bounded{}), without = minimize_from_origin(unbounded{});
  CHECK(with.points == without.points);
  CHECK(with.report.iterations == without.report.iterations);
}
