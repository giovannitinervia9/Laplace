// Tests for run-time optimizer selection (optimizer_choice.hpp, chosen_optimizer.hpp, run_optimizer.cpp).
// Host code only.

#include <doctest/doctest.h>

#include <laplace/optimizers/adam.hpp>
#include <laplace/optimizers/barzilai_borwein.hpp>
#include <laplace/optimizers/bfgs.hpp>
#include <laplace/optimizers/brent.hpp>
#include <laplace/optimizers/bundle.hpp>
#include <laplace/optimizers/chosen_optimizer.hpp>
#include <laplace/optimizers/compass.hpp>
#include <laplace/optimizers/conjugate_gradient.hpp>
#include <laplace/optimizers/gradient_descent.hpp>
#include <laplace/optimizers/lbfgs.hpp>
#include <laplace/optimizers/nelder_mead.hpp>
#include <laplace/optimizers/newton.hpp>
#include <laplace/optimizers/proximal_gradient.hpp>
#include <laplace/optimizers/proximal_newton.hpp>
#include <laplace/optimizers/trust_region.hpp>

#include "test_problems.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace run_optimizer_test {

namespace lo = laplace::optimizers;
namespace tp = optimizer_test_problems;

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

lo::optimizer_vector make_point(const std::vector<double>& values) {
  lo::optimizer_vector x("x0", values.size());
  for (std::size_t i = 0; i < values.size(); ++i) x(i) = values[i];
  return x;
}

bool same_double(double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

void check_same(const lo::optimizer_report& a, const lo::optimizer_report& b) {
  CHECK(a.status == b.status);
  CHECK(a.iterations == b.iterations);
  CHECK(a.value_evaluations == b.value_evaluations);
  CHECK(a.gradient_evaluations == b.gradient_evaluations);
  CHECK(a.curvature_evaluations == b.curvature_evaluations);
  CHECK(same_double(a.value, b.value));
  CHECK(same_double(a.decrement, b.decrement));
  REQUIRE(a.point.extent(0) == b.point.extent(0));
  for (std::size_t i = 0; i < a.point.extent(0); ++i) CHECK(a.point(i) == b.point(i));
}

// One-dimensional smooth objective f(x) = (x - 3)^4 + x.
struct quartic_1d {
  double value(const lo::optimizer_point& x) const {
    const double d = x(0) - 3.0;
    return d * d * d * d + x(0);
  }
  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) const {
    const double d = x(0) - 3.0;
    g(0) = 4.0 * d * d * d + 1.0;
    return d * d * d * d + x(0);
  }
};
static_assert(lo::gradient_objective<quartic_1d>);
static_assert(!lo::curvature_objective<quartic_1d>);

// Two-dimensional quadratic with a finite step bound on coordinate 0 only.
struct bounded_far_minimum : tp::problem_base<bounded_far_minimum> {
  double limit[2] = {1.0, inf};
  bounded_far_minimum() { this->x0 = {0.0, 0.0}, this->x_star = {100.0, 10.0}; }
  double evaluate(const tp::point& x, const tp::vector* g, tp::matrix* H) const {
    const double a = x(0) - 100.0, b = x(1) - 10.0;
    if (g) (*g)(0) = a, (*g)(1) = b;
    if (H) (*H)(0, 0) = (*H)(1, 1) = 1.0, (*H)(0, 1) = (*H)(1, 0) = 0.0;
    return 0.5 * (a * a + b * b);
  }
  double max_component_step(int i) const { return limit[i]; }
};
static_assert(lo::component_step_objective<bounded_far_minimum>);

// Smooth quadratic providing value and gradient only, without curvature.
struct gradient_only_quadratic {
  double value(const lo::optimizer_point& x) const {
    const double a = x(0) - 2.0, b = x(1) + 1.0;
    return 0.5 * (a * a + 4.0 * b * b);
  }
  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) const {
    const double a = x(0) - 2.0, b = x(1) + 1.0;
    g(0) = a;
    g(1) = 4.0 * b;
    return 0.5 * (a * a + 4.0 * b * b);
  }
};
static_assert(lo::gradient_objective<gradient_only_quadratic>);
static_assert(!lo::curvature_objective<gradient_only_quadratic>);

// Curvature objective whose stop_requested() turns true after `limit` evaluations.
struct stopping_rosenbrock {
  using curvature_type = lo::dense_curvature_matrix;
  tp::extended_rosenbrock_problem inner{2};
  int limit = 5;
  int evaluations = 0;
  bool stopped = false;

  bool trigger() {
    if (++evaluations > limit) stopped = true;
    return stopped;
  }
  double value(const lo::optimizer_point& x) {
    if (trigger()) return inf;
    return inner.value(x);
  }
  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) {
    if (trigger()) {
      for (std::size_t i = 0; i < g.extent(0); ++i) g(i) = nan;
      return inf;
    }
    return inner.value_gradient(x, g);
  }
  double value_gradient_curvature(const lo::optimizer_point& x, const lo::optimizer_vector& g,
                                  lo::dense_curvature_matrix& H) {
    if (trigger()) {
      for (std::size_t i = 0; i < g.extent(0); ++i) g(i) = nan;
      return inf;
    }
    return inner.value_gradient_curvature(x, g, H);
  }
  bool stop_requested() const { return stopped; }
};
static_assert(lo::curvature_objective<stopping_rosenbrock>);
static_assert(lo::stoppable_objective<stopping_rosenbrock>);

// Composite objective f(x) = sum (x_i - c_i)^2 / 2 + 0.7 sum |x_i| with c = (2, 0.3, -1.5).
struct lasso_quadratic {
  double c[3] = {2.0, 0.3, -1.5};
  double rate = 0.7;

  double value(const lo::optimizer_point& x) const {
    double s = 0.0;
    for (int i = 0; i < 3; ++i) {
      const double d = x(i) - c[i];
      s += 0.5 * d * d;
    }
    return s;
  }
  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) const {
    double s = 0.0;
    for (int i = 0; i < 3; ++i) {
      const double d = x(i) - c[i];
      g(i) = d;
      s += 0.5 * d * d;
    }
    return s;
  }
  double nonsmooth_value(const lo::optimizer_point& x) const {
    double r = 0.0;
    for (int i = 0; i < 3; ++i) r += rate * std::abs(x(i));
    return r;
  }
  void nonsmooth_prox(const lo::optimizer_point& v, double t, const lo::optimizer_vector& z) const {
    const double threshold = rate * t;
    for (int i = 0; i < 3; ++i) {
      if (v(i) > threshold) {
        z(i) = v(i) - threshold;
      } else if (v(i) < -threshold) {
        z(i) = v(i) + threshold;
      } else {
        z(i) = 0.0;
      }
    }
  }
  int nonsmooth_block_count() const { return 3; }
  double weak_convexity_constant(int) const { return 0.0; }
};
static_assert(lo::composite_objective<lasso_quadratic>);

template <class Problem>
void check_all_11_on_problem(Problem& problem) {
  const auto x0 = make_point(problem.x0);
  lo::smooth_objective_view<Problem> view(problem);

  {
    lo::newton_settings s;
    s.tolerance = 1e-6;
    lo::newton_optimizer<> direct;
    direct.stop_rule.tolerance = 1e-6;
    const auto expected = direct.run(problem, x0);
    check_same(lo::run_optimizer(s, view, x0), expected);
    lo::chosen_optimizer chosen;
    chosen.choice = s;
    check_same(chosen.run(problem, x0), expected);
  }
  {
    lo::trust_region_settings s;
    s.tolerance = 1e-6;
    lo::trust_region_optimizer<> direct;
    direct.stop_rule.tolerance = 1e-6;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::bfgs_settings s;
    s.tolerance = 1e-6;
    lo::bfgs_optimizer<> direct;
    direct.stop_rule.tolerance = 1e-6;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::lbfgs_settings s;
    s.tolerance = 1e-6;
    lo::lbfgs_optimizer<> direct;
    direct.stop_rule.tolerance = 1e-6;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::conjugate_gradient_settings s;
    s.tolerance = 1e-6;
    lo::conjugate_gradient_optimizer<> direct;
    direct.stop_rule.tolerance = 1e-6;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::barzilai_borwein_settings s;
    s.tolerance = 1e-6;
    lo::barzilai_borwein_optimizer<> direct;
    direct.stop_rule.tolerance = 1e-6;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::gradient_descent_settings s;
    s.tolerance = 1e-6;
    s.max_iterations = 500;
    lo::gradient_descent_optimizer<> direct;
    direct.stop_rule.tolerance = 1e-6;
    direct.max_iterations = 500;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::adam_settings s;
    s.tolerance = 1e-6;
    s.max_iterations = 2000;
    lo::adam_optimizer<> direct;
    direct.stop_rule.tolerance = 1e-6;
    direct.max_iterations = 2000;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::bundle_settings s;
    s.tolerance = 1e-6;
    lo::bundle_optimizer<> direct;
    direct.stop_rule.tolerance = 1e-6;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::nelder_mead_settings s;
    s.tolerance = 1e-6;
    lo::nelder_mead_optimizer<> direct;
    direct.stop_rule.absolute_tolerance = 1e-6;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::compass_settings s;
    s.tolerance = 1e-6;
    s.max_iterations = 500;
    lo::compass_optimizer<> direct;
    direct.stop_rule.absolute_tolerance = 1e-6;
    direct.max_iterations = 500;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
}

}  // namespace run_optimizer_test

using namespace run_optimizer_test;

TEST_CASE("chosen optimizer: every kind gives the run of the direct call") {
  tp::beale_problem beale;
  check_all_11_on_problem(beale);

  tp::extended_rosenbrock_problem rosenbrock(2);
  check_all_11_on_problem(rosenbrock);

  quartic_1d q;
  lo::smooth_objective_view<quartic_1d> view(q);
  const auto x0 = make_point({0.0});
  lo::brent_settings s;
  s.tolerance = 1e-6;
  lo::brent_optimizer<> direct;
  direct.stop_rule.absolute_tolerance = 1e-6;
  check_same(lo::run_optimizer(s, view, x0), direct.run(q, x0));
}

TEST_CASE("chosen optimizer: every setting arrives") {
  tp::extended_rosenbrock_problem problem(2);
  const auto x0 = make_point(problem.x0);
  lo::smooth_objective_view<tp::extended_rosenbrock_problem> view(problem);

  {
    lo::newton_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.max_step = 2.0;
    s.eigen_floor = 2e-8;
    s.max_modified_step = 2.0;
    s.modified_step_growth = 2.0;
    s.sufficient_decrease = 2e-4;
    lo::newton_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.max_step = 2.0;
    direct.eigen_floor = 2e-8;
    direct.max_modified_step = 2.0;
    direct.modified_step_growth = 2.0;
    direct.line_search.sufficient_decrease = 2e-4;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::trust_region_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.initial_radius = 2.0;
    s.max_radius = 20.0;
    s.acceptance = 2e-4;
    lo::trust_region_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.initial_radius = 2.0;
    direct.max_radius = 20.0;
    direct.acceptance = 2e-4;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::bfgs_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.sufficient_decrease = 2e-4;
    s.curvature = 0.45;
    s.max_skipped_updates = 2;
    lo::bfgs_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.line_search.sufficient_decrease = 2e-4;
    direct.line_search.curvature = 0.45;
    direct.max_skipped_updates = 2;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::lbfgs_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.memory = 5;
    s.sufficient_decrease = 2e-4;
    s.curvature = 0.45;
    lo::lbfgs_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.memory = 5;
    direct.line_search.sufficient_decrease = 2e-4;
    direct.line_search.curvature = 0.45;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::conjugate_gradient_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.beta = lo::conjugate_gradient_beta::fletcher_reeves;
    s.restart_interval = 4;
    s.powell_restart = 0.4;
    s.sufficient_decrease = 2e-4;
    s.curvature = 0.2;
    lo::conjugate_gradient_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.beta = lo::conjugate_gradient_beta::fletcher_reeves;
    direct.restart_interval = 4;
    direct.powell_restart = 0.4;
    direct.line_search.sufficient_decrease = 2e-4;
    direct.line_search.curvature = 0.2;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::barzilai_borwein_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.step = lo::barzilai_borwein_step::long_step;
    s.min_step = 2e-10;
    s.max_step = 2e10;
    lo::barzilai_borwein_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.step = lo::barzilai_borwein_step::long_step;
    direct.alpha_min = 2e-10;
    direct.alpha_max = 2e10;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::gradient_descent_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.sufficient_decrease = 2e-4;
    lo::gradient_descent_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.line_search.sufficient_decrease = 2e-4;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::adam_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.learning_rate = 2e-3;
    s.beta1 = 0.45;
    s.beta2 = 0.5;
    s.epsilon = 2e-8;
    lo::adam_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.learning_rate = 2e-3;
    direct.beta1 = 0.45;
    direct.beta2 = 0.5;
    direct.epsilon = 2e-8;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::bundle_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.initial_step = 2.0;
    s.max_bundle_size = 6;
    s.serious_fraction = 0.2;
    lo::bundle_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.initial_step = 2.0;
    direct.max_bundle_size = 6;
    direct.serious_fraction = 0.2;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::nelder_mead_settings s;
    s.tolerance = 2e-3;
    s.max_iterations = 7;
    s.initial_step = 0.2;
    s.adaptive_coefficients = false;
    s.max_restarts = 6;
    lo::nelder_mead_optimizer<> direct;
    direct.stop_rule.absolute_tolerance = 2e-3;
    direct.max_iterations = 7;
    direct.initial_step = 0.2;
    direct.adaptive_coefficients = false;
    direct.max_restarts = 6;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    lo::compass_settings s;
    s.tolerance = 2e-3;
    s.max_iterations = 7;
    s.initial_step = 0.2;
    s.expansion = 4.0;
    s.contraction = 0.25;
    lo::compass_optimizer<> direct;
    direct.stop_rule.absolute_tolerance = 2e-3;
    direct.max_iterations = 7;
    direct.initial_step = 0.2;
    direct.expansion = 4.0;
    direct.contraction = 0.25;
    check_same(lo::run_optimizer(s, view, x0), direct.run(problem, x0));
  }
  {
    quartic_1d q;
    lo::smooth_objective_view<quartic_1d> qview(q);
    const auto x1 = make_point({0.0});
    lo::brent_settings s;
    s.tolerance = 2e-3;
    s.max_iterations = 7;
    s.initial_step = 2.0;
    s.max_expansions = 25;
    lo::brent_optimizer<> direct;
    direct.stop_rule.absolute_tolerance = 2e-3;
    direct.max_iterations = 7;
    direct.initial_step = 2.0;
    direct.max_expansions = 25;
    check_same(lo::run_optimizer(s, qview, x1), direct.run(q, x1));
  }
  {
    lasso_quadratic lasso;
    lo::kinked_objective_view<lasso_quadratic> kview(lasso);
    const auto xk = make_point({0.0, 0.0, 0.0});
    lo::proximal_gradient_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.shrink = 0.25;
    s.max_backtracks = 50;
    lo::proximal_gradient_optimizer<> direct;
    direct.stop_rule.tolerance = 2e-6;
    direct.max_iterations = 7;
    direct.shrink = 0.25;
    direct.max_backtracks = 50;
    check_same(lo::run_optimizer(s, kview, xk), direct.run(lasso, xk));
  }
  {
    lo::proximal_newton_settings s;
    s.tolerance = 2e-6;
    s.max_iterations = 7;
    s.max_inner_sweeps = 500;
    s.inner_fraction = 0.02;
    s.max_backtracks = 30;
    const auto opt = lo::make_optimizer(s, lo::optimizer_limits{1e-9, 99});
    CHECK(opt.stop_rule.tolerance == 2e-6);
    CHECK(opt.max_iterations == 7);
    CHECK(opt.max_inner_sweeps == 500);
    CHECK(opt.inner_fraction == 0.02);
    CHECK(opt.max_backtracks == 30);

    const auto from_limits = lo::make_optimizer(lo::proximal_newton_settings{}, lo::optimizer_limits{3e-5, 19});
    CHECK(from_limits.stop_rule.tolerance == 3e-5);
    CHECK(from_limits.max_iterations == 19);
  }
}

TEST_CASE("chosen optimizer: limits hold where the settings say nothing") {
  tp::extended_rosenbrock_problem problem(2);
  const auto x0 = make_point(problem.x0);
  lo::smooth_objective_view<tp::extended_rosenbrock_problem> view(problem);

  const lo::optimizer_limits limits{1e-3, 4};
  const auto r4 = lo::run_optimizer(lo::bfgs_settings{}, view, x0, limits);
  CHECK(r4.status == lo::optimizer_status::iteration_budget);
  CHECK(r4.iterations == 4);

  lo::bfgs_settings s6;
  s6.max_iterations = 6;
  const auto r6 = lo::run_optimizer(s6, view, x0, limits);
  CHECK(r6.status == lo::optimizer_status::iteration_budget);
  CHECK(r6.iterations == 6);

  lo::nelder_mead_settings nm_explicit;
  nm_explicit.tolerance = 1e-3;
  const auto nm_ref = lo::run_optimizer(nm_explicit, view, x0);
  check_same(lo::run_optimizer(lo::nelder_mead_settings{}, view, x0, lo::optimizer_limits{1e-12, std::nullopt}), nm_ref);
  check_same(lo::run_optimizer(lo::nelder_mead_settings{}, view, x0, lo::optimizer_limits{1e-1, std::nullopt}), nm_ref);
}

TEST_CASE("chosen optimizer: no accepted step is longer than the bound of a coordinate") {
  bounded_far_minimum problem;
  const auto x0 = make_point(problem.x0);
  lo::smooth_objective_view<bounded_far_minimum> view(problem);

  const std::vector<lo::smooth_optimizer_choice> choices = {
      lo::newton_settings{},
      lo::trust_region_settings{},
      lo::bfgs_settings{},
      lo::lbfgs_settings{},
      lo::conjugate_gradient_settings{},
      lo::barzilai_borwein_settings{},
      lo::gradient_descent_settings{},
      lo::nelder_mead_settings{},
  };

  for (const auto& choice : choices) {
    CAPTURE(std::string(lo::optimizer_name(choice)));
    double previous_x0 = 0.0;
    double largest_step = 0.0;
    const auto report = lo::run_optimizer(
        choice, view, x0, {},
        [&](const lo::optimizer_trace_point& p) {
          largest_step = std::max(largest_step, std::abs(p.point(0) - previous_x0));
          previous_x0 = p.point(0);
          return lo::optimizer_request::proceed;
        });
    CHECK(largest_step <= 1.0 + 1e-9);
    CHECK(lo::optimizer_succeeded(report.status));
    CHECK(std::abs(report.point(0) - 100.0) <= 1e-2);
    CHECK(std::abs(report.point(1) - 10.0) <= 1e-2);
  }

  // the Wolfe search and Newton read the bounds themselves: the direct calls give the same runs, bounds of infinity included
  for (const double limit : {1.0, inf}) {
    problem.limit[0] = limit;
    check_same(lo::run_optimizer(lo::newton_settings{}, view, x0), lo::newton_optimizer<>{}.run(problem, x0));
    check_same(lo::run_optimizer(lo::bfgs_settings{}, view, x0), lo::bfgs_optimizer<>{}.run(problem, x0));
    check_same(lo::run_optimizer(lo::lbfgs_settings{}, view, x0), lo::lbfgs_optimizer<>{}.run(problem, x0));
    check_same(lo::run_optimizer(lo::conjugate_gradient_settings{}, view, x0),
               lo::conjugate_gradient_optimizer<>{}.run(problem, x0));
  }
}

TEST_CASE("chosen optimizer: a kind that cannot run is refused") {
  gradient_only_quadratic problem;
  lo::smooth_objective_view<gradient_only_quadratic> view(problem);
  const auto x0 = make_point({0.0, 0.0});

  CHECK_THROWS_AS(lo::run_optimizer(lo::trust_region_settings{}, view, x0), std::invalid_argument);
  CHECK_THROWS_AS(lo::run_optimizer(lo::newton_settings{}, view, x0), std::invalid_argument);
  const auto report = lo::run_optimizer(lo::bfgs_settings{}, view, x0);
  CHECK(lo::optimizer_succeeded(report.status));
  CHECK(std::abs(report.point(0) - 2.0) <= 1e-4);
  CHECK(std::abs(report.point(1) + 1.0) <= 1e-4);

  CHECK_THROWS_AS(lo::run_optimizer(lo::brent_settings{}, view, x0), std::invalid_argument);
}

TEST_CASE("chosen optimizer: the trace and a stop request pass through") {
  tp::extended_rosenbrock_problem problem(2);
  const auto x0 = make_point(problem.x0);
  lo::smooth_objective_view<tp::extended_rosenbrock_problem> view(problem);

  for (const lo::smooth_optimizer_choice& choice : {lo::smooth_optimizer_choice{lo::bfgs_settings{}},
                                                    lo::smooth_optimizer_choice{lo::newton_settings{}}}) {
    int calls = 0;
    const auto report = lo::run_optimizer(
        choice, view, x0, {},
        [&](const lo::optimizer_trace_point&) {
          return ++calls >= 3 ? lo::optimizer_request::stop : lo::optimizer_request::proceed;
        });
    CHECK(calls == 3);
    CHECK(report.status == lo::optimizer_status::stopped_by_request);
  }

  for (const lo::smooth_optimizer_choice& choice : {lo::smooth_optimizer_choice{lo::bfgs_settings{}},
                                                    lo::smooth_optimizer_choice{lo::newton_settings{}}}) {
    stopping_rosenbrock stop_problem;
    lo::smooth_objective_view<stopping_rosenbrock> stop_view(stop_problem);
    const auto report = lo::run_optimizer(choice, stop_view, x0);
    CHECK(stop_problem.stop_requested());
    CHECK(report.status == lo::optimizer_status::stopped_by_request);
  }
}

TEST_CASE("chosen optimizer: proximal gradient on an objective with kinks") {
  lasso_quadratic problem;
  lo::kinked_objective_view<lasso_quadratic> view(problem);
  const auto x0 = make_point({0.0, 0.0, 0.0});

  const auto report = lo::run_optimizer(lo::proximal_gradient_settings{}, view, x0);
  lo::proximal_gradient_optimizer<> direct;
  check_same(report, direct.run(problem, x0));
  CHECK(lo::optimizer_succeeded(report.status));
  CHECK(std::abs(report.point(0) - 1.3) <= 1e-4);
  CHECK(report.point(1) == 0.0);
  CHECK(std::abs(report.point(2) + 0.8) <= 1e-4);
}

TEST_CASE("chosen optimizer: names") {
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::newton_settings{}}) == "newton");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::trust_region_settings{}}) == "trust_region");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::bfgs_settings{}}) == "bfgs");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::lbfgs_settings{}}) == "lbfgs");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::conjugate_gradient_settings{}}) == "conjugate_gradient");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::barzilai_borwein_settings{}}) == "barzilai_borwein");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::gradient_descent_settings{}}) == "gradient_descent");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::adam_settings{}}) == "adam");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::bundle_settings{}}) == "bundle");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::nelder_mead_settings{}}) == "nelder_mead");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::compass_settings{}}) == "compass");
  CHECK(lo::optimizer_name(lo::smooth_optimizer_choice{lo::brent_settings{}}) == "brent");
  CHECK(lo::optimizer_name(lo::kinked_optimizer_choice{lo::proximal_newton_settings{}}) == "proximal_newton");
  CHECK(lo::optimizer_name(lo::kinked_optimizer_choice{lo::proximal_gradient_settings{}}) == "proximal_gradient");
}
