// The stop request (include/laplace/optimizers/report.hpp, stop_request.hpp).
//
// - by the trace callback: every optimizer, stopped at the first three calls
//   and at the last one, reports the point, the value and the decrement of that
//   call with the status stopped_by_request, does not call the trace again, and
//   ends where the same optimizer ends with its iterations capped there;
// - callbacks that return nothing or always proceed leave the run as it is
//   without a callback, to the last digit; one that returns a bool is refused;
// - from inside the objective: an objective that stops at its m-th evaluation,
//   for m over the whole run, ends every optimizer at once, at a point that was
//   evaluated, with its value and its gradient;
// - several starts: no start runs after the stopped one, and starts of
//   different lengths are refused;
// - block alternation: stopped inside a sub-run, the other blocks do not run.
//
// Host code only.

#include <doctest/doctest.h>

#include "extra_problems.hpp"
#include "test_problems.hpp"

#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/optimizers/adam.hpp>
#include <laplace/optimizers/barzilai_borwein.hpp>
#include <laplace/optimizers/bfgs.hpp>
#include <laplace/optimizers/block_coordinate.hpp>
#include <laplace/optimizers/brent.hpp>
#include <laplace/optimizers/bundle.hpp>
#include <laplace/optimizers/compass.hpp>
#include <laplace/optimizers/conjugate_gradient.hpp>
#include <laplace/optimizers/gradient_descent.hpp>
#include <laplace/optimizers/lbfgs.hpp>
#include <laplace/optimizers/minimize.hpp>
#include <laplace/optimizers/multistart.hpp>
#include <laplace/optimizers/nelder_mead.hpp>
#include <laplace/optimizers/newton.hpp>
#include <laplace/optimizers/penalized_objective.hpp>
#include <laplace/optimizers/primal_dual.hpp>
#include <laplace/optimizers/proximal_gradient.hpp>
#include <laplace/optimizers/proximal_newton.hpp>
#include <laplace/optimizers/stop_request.hpp>
#include <laplace/optimizers/trust_region.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace stop_request_test {

namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lpen = laplace::penalty;
namespace tp = optimizer_test_problems;
constexpr auto stopped_by_request = lo::optimizer_status::stopped_by_request;

// ---- the type of the callback

using trace_point = lo::optimizer_trace_point;
struct returns_nothing { void operator()(const trace_point&) const {} };
struct returns_request { lo::optimizer_request operator()(const trace_point&) const { return lo::optimizer_request::stop; } };
struct returns_bool { bool operator()(const trace_point&) const { return true; } };
struct returns_int { int operator()(const trace_point&) const { return 1; } };
static_assert(std::is_constructible_v<lo::optimizer_trace, returns_nothing>);
static_assert(std::is_constructible_v<lo::optimizer_trace, returns_request>);
static_assert(!std::is_constructible_v<lo::optimizer_trace, returns_bool>);
static_assert(!std::is_constructible_v<lo::optimizer_trace, returns_int>);

// ---- objectives

// P, asked to stop at its m-th evaluation: that one and every later one give no
// finite value. It keeps the points it evaluated.
template <class P>
struct interrupted_objective {
  using curvature_type = tp::matrix;
  P inner;
  long limit = std::numeric_limits<long>::max();
  long evaluations = 0, late_evaluations = 0;
  std::set<std::vector<double>> evaluated;

  bool stop_requested() const { return evaluations >= limit; }
  bool refuse(const tp::point& x) {
    if (stop_requested()) ++late_evaluations;
    if (++evaluations >= limit) return true;
    evaluated.insert(std::vector<double>(x.data(), x.data() + x.extent(0)));
    return false;
  }
  static double no_value() { return std::numeric_limits<double>::infinity(); }
  static void no_gradient(const tp::vector& g) { Kokkos::deep_copy(g, std::numeric_limits<double>::quiet_NaN()); }

  double value(const tp::point& x) { return refuse(x) ? no_value() : inner.value(x); }
  double value_gradient(const tp::point& x, const tp::vector& g)
    requires lo::gradient_objective<P>
  {
    if (!refuse(x)) return inner.value_gradient(x, g);
    no_gradient(g);
    return no_value();
  }
  double value_gradient_curvature(const tp::point& x, const tp::vector& g, tp::matrix& H)
    requires lo::curvature_objective<P>
  {
    if (!refuse(x)) return inner.value_gradient_curvature(x, g, H);
    no_gradient(g);
    Kokkos::deep_copy(H, std::numeric_limits<double>::quiet_NaN());
    return no_value();
  }
};
static_assert(lo::stoppable_objective<interrupted_objective<tp::abs_sum_problem>>);
static_assert(!lo::stoppable_objective<tp::abs_sum_problem>);

using lasso_penalty =
    lpen::distrib_penalty<ld::independent_product_distrib<ld::univariate_as_multivariate<ld::laplace2_distrib>>>;
lasso_penalty make_lasso(int d) {
  return lasso_penalty(ld::independent_product_distrib<ld::univariate_as_multivariate<ld::laplace2_distrib>>(
      ld::independent_product_component<ld::univariate_as_multivariate<ld::laplace2_distrib>>{{}, d, 1, nullptr}));
}

// The objective as each optimizer takes it: the problem itself, the lasso on
// it, the lasso on its first differences. f(x) is the value a report holds.
struct plain_form {
  template <class S>
  static auto make(S& smooth, int) { return std::ref(smooth); }
  template <class O>
  static double added(O&, const tp::point&) { return 0.0; }
};
struct lasso_form {
  template <class S>
  static auto make(S& smooth, int n) {
    return lo::penalized_objective<S, lasso_penalty>(smooth, n, lo::attach_penalty(make_lasso(n), 0, {0.5}));
  }
  template <class O>
  static double added(O& objective, const tp::point& x) { return objective.nonsmooth_value(x); }
};
struct fused_form {
  template <class S>
  static auto make(S& smooth, int n) {
    using map = lpen::difference_map<1>;
    const lpen::linear_map_penalty<lasso_penalty, map> penalty(make_lasso(n - 1), map(n));
    return lo::linear_map_penalized_objective<S, lasso_penalty, map>(smooth, n, lo::attach_penalty(penalty, 0, {0.5}));
  }
  template <class O>
  static double added(O& objective, const tp::point& x) {
    tp::vector u("u", x.extent(0) - 1);
    objective.map_apply(x, u);
    return objective.map_value(u);
  }
};
template <class O> O& unwrap(O& objective) { return objective; }
template <class O> O& unwrap(std::reference_wrapper<O>& objective) { return objective.get(); }

// ---- helpers

std::vector<double> to_vector(const tp::point& x) {
  std::vector<double> v(x.extent(0));
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = x(i);
  return v;
}
tp::vector to_point(const std::vector<double>& v) {
  tp::vector x("x0", v.size());
  for (std::size_t i = 0; i < v.size(); ++i) x(i) = v[i];
  return x;
}
bool same(double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); }

void check_same_report(const lo::optimizer_report& a, const lo::optimizer_report& b) {
  CHECK(a.status == b.status);
  CHECK(to_vector(a.point) == to_vector(b.point));
  CHECK(same(a.value, b.value));
  CHECK(same(a.decrement, b.decrement));
  CHECK(same(a.search_size, b.search_size));
  CHECK(a.iterations == b.iterations);
  CHECK(a.value_evaluations == b.value_evaluations);
  CHECK(a.gradient_evaluations == b.gradient_evaluations);
  CHECK(a.curvature_evaluations == b.curvature_evaluations);
}

struct recorded_call {
  int iteration;
  std::vector<double> point;
  double value, decrement;
};

template <class Optimizer>
void cap_iterations(Optimizer& optimizer, int k) {
  if constexpr (requires { optimizer.max_sweeps; }) optimizer.max_sweeps = k;
  else optimizer.max_iterations = k;
}

// ---- the trace callback

template <class Form, class Optimizer, class P>
void check_callback(const char* name, const Optimizer& configured, const P& problem) {
  CAPTURE(name);
  const int n = static_cast<int>(problem.x0.size());
  const auto run = [&](const Optimizer& optimizer) {
    P smooth = problem;
    auto held = Form::make(smooth, n);
    return lo::minimize(optimizer, unwrap(held), to_point(problem.x0));
  };
  const lo::optimizer_report plain = run(configured);
  std::vector<recorded_call> calls;
  {
    Optimizer optimizer = configured;
    optimizer.trace = [&](const trace_point& p) { calls.push_back({p.iteration, to_vector(p.point), p.value, p.decrement}); };
    check_same_report(run(optimizer), plain);
    optimizer.trace = [](const trace_point&) { return lo::optimizer_request::proceed; };
    check_same_report(run(optimizer), plain);
    optimizer.trace = std::function<void(const trace_point&)>();  // empty: no callback
    CHECK(!optimizer.trace);
    check_same_report(run(optimizer), plain);
  }
  const int total = static_cast<int>(calls.size());
  REQUIRE(total >= 3);
  for (int j : std::set<int>{1, 2, 3, total}) {
    CAPTURE(j);
    int count = 0;
    Optimizer optimizer = configured;
    optimizer.trace = [&](const trace_point&) {
      return ++count == j ? lo::optimizer_request::stop : lo::optimizer_request::proceed;
    };
    const lo::optimizer_report r = run(optimizer);
    const recorded_call& call = calls[std::size_t(j - 1)];
    CHECK(r.status == stopped_by_request);
    CHECK(!lo::optimizer_succeeded(r.status));
    CHECK(count == j);
    CHECK(to_vector(r.point) == call.point);
    CHECK(r.value == call.value);
    CHECK(same(r.decrement, call.decrement));
    CHECK(r.iterations == call.iteration);

    Optimizer capped = configured;
    cap_iterations(capped, call.iteration);
    const lo::optimizer_report c = run(capped);
    CHECK(to_vector(r.point) == to_vector(c.point));
    CHECK(r.value == c.value);
    CHECK(r.iterations == c.iterations);
    CHECK(r.value_evaluations <= c.value_evaluations);
  }
}

// ---- the request inside the objective

template <class Form, class Optimizer, class P>
void check_interrupted(const char* name, const Optimizer& configured, const P& problem) {
  CAPTURE(name);
  const int n = static_cast<int>(problem.x0.size());
  const tp::vector x0 = to_point(problem.x0);
  using smooth_type = interrupted_objective<P>;
  long total = 0;
  double f0 = 0.0;
  {
    smooth_type smooth{problem};
    auto held = Form::make(smooth, n);
    auto& objective = unwrap(held);
    static_assert(lo::stoppable_objective<std::remove_reference_t<decltype(objective)>>);
    const lo::optimizer_report r = lo::minimize(configured, objective, x0);
    CHECK(r.status != stopped_by_request);
    total = smooth.evaluations;
    f0 = smooth.inner.value(x0) + Form::added(objective, x0);
  }
  std::set<long> limits{total / 2, total - 1, total};
  for (long m = 1; m <= std::min(total, 40L); ++m) limits.insert(m);
  for (long m : limits) {
    CAPTURE(m);
    smooth_type smooth{problem, m};
    auto held = Form::make(smooth, n);
    auto& objective = unwrap(held);
    long late_calls = 0;
    Optimizer optimizer = configured;
    optimizer.trace = [&](const trace_point&) { late_calls += smooth.stop_requested(); };
    const lo::optimizer_report r = lo::minimize(optimizer, objective, x0);
    CHECK(r.status == stopped_by_request);
    CHECK(late_calls == 0);
    // what a search still asks for after the stop: a few refused trials, never a run
    CHECK(smooth.late_evaluations <= 100);
    REQUIRE(r.point.extent(0) == std::size_t(n));
    if (m == 1) {  // no point was accepted
      CHECK(!std::isfinite(r.value));
      CHECK(to_vector(r.point) == problem.x0);
      continue;
    }
    CHECK(smooth.evaluated.count(to_vector(r.point)) == 1);
    CHECK(r.value == smooth.inner.value(r.point) + Form::added(objective, r.point));
    if (std::string(name) != "bundle" && std::string(name) != "primal dual" && std::string(name) != "proximal gradient" &&
        std::string(name) != "Barzilai-Borwein" && std::string(name) != "Adam")  // the others never go up
      CHECK(r.value <= f0);
    if constexpr (lo::gradient_objective<P>) {
      if (r.gradient.extent(0) > 0) {
        tp::vector g("g", n);
        smooth.inner.value_gradient(r.point, g);
        CHECK(to_vector(r.gradient) == to_vector(g));
      }
    }
  }
}

template <class Form, class Optimizer, class P>
void check_optimizer(const char* name, const Optimizer& optimizer, const P& problem) {
  check_callback<Form>(name, optimizer, problem);
  check_interrupted<Form>(name, optimizer, problem);
}

struct scalar_problem {
  std::vector<double> x0{0.0};
  double value(const tp::point& x) { return (x(0) - 7.0) * (x(0) - 7.0) + std::exp(-x(0)); }
};

lo::block_coordinate_optimizer<lo::newton_optimizer<>, lo::bfgs_optimizer<>> two_blocks() {
  return {{lo::newton_optimizer<>{}, lo::bfgs_optimizer<>{}}, {2, 2}};
}

// ---- several starts

void multistart_cases() {
  const std::vector<std::vector<double>> starts = {{2.5, 2.5}, {-2.0, 2.0}, {-2.5, -2.5}, {1.0, 1.0}};
  tp::styblinski_tang_problem f(2);
  const lo::optimizer_report first = lo::minimize(lo::bfgs_optimizer<>{}, f, to_point(starts[0]));
  int in_first = 0;
  lo::bfgs_optimizer<> counted;
  counted.trace = [&](const trace_point&) { ++in_first; };
  (void)lo::minimize(counted, f, to_point(starts[0]));

  int calls = 0;
  lo::multistart_optimizer<lo::bfgs_optimizer<>> optimizer;
  optimizer.starts = starts;
  optimizer.optimizer.trace = [&](const trace_point&) {
    return ++calls == in_first + 1 ? lo::optimizer_request::stop : lo::optimizer_request::proceed;
  };
  const lo::multistart_report r = optimizer.run_multistart(f, to_point(starts[0]));
  CHECK(calls == in_first + 1);
  CHECK(r.start_count == 2);
  REQUIRE(r.runs.size() == 2);
  CHECK(r.runs[0].status == first.status);
  CHECK(r.runs[1].status == stopped_by_request);
  CHECK(r.converged_count == 1);
  CHECK(r.best.status == stopped_by_request);
  CHECK(r.best.value == std::min(r.runs[0].value, r.runs[1].value));
  CHECK(r.best.iterations == r.runs[0].iterations + r.runs[1].iterations);

  // the request inside the objective, at the first evaluation of the second start
  interrupted_objective<tp::styblinski_tang_problem> g{f, first.value_evaluations + 1};
  optimizer.optimizer.trace = {};
  const lo::multistart_report s = optimizer.run_multistart(g, to_point(starts[0]));
  CHECK(s.start_count == 2);
  CHECK(s.best.status == stopped_by_request);
  CHECK(s.best.value == first.value);
  CHECK(to_vector(s.best.point) == to_vector(first.point));

  optimizer.starts = {{1.0, 2.0}, {1.0, 2.0, 3.0}};
  CHECK_THROWS_WITH_AS(optimizer.run_multistart(f, to_point(starts[0])),
                       "multistart_optimizer: start 2 has 3 coordinates and start 1 has 2", std::invalid_argument);
}

// ---- a sub-run of the alternation

void block_cases() {
  const tp::ill_conditioned_quadratic_problem problem(4, 10.0);
  auto optimizer = two_blocks();
  int second_block = 0;
  std::get<0>(optimizer.sub_optimizers).trace = [](const trace_point&) { return lo::optimizer_request::stop; };
  std::get<1>(optimizer.sub_optimizers).trace = [&](const trace_point&) { ++second_block; };
  int sweeps = 0;
  optimizer.trace = [&](const trace_point&) { ++sweeps; };
  auto f = problem;
  const lo::optimizer_report r = lo::minimize(optimizer, f, to_point(problem.x0));
  CHECK(r.status == stopped_by_request);
  CHECK(second_block == 0);
  CHECK(sweeps == 0);
  CHECK(r.iterations == 0);
  CHECK(std::isnan(r.decrement));
  // the step of the stopped sub-run is kept, the other block has not moved
  CHECK(r.value == f.value(r.point));
  CHECK(r.value < f.value(to_point(problem.x0)));
  CHECK((r.point(0) != problem.x0[0] || r.point(1) != problem.x0[1]));
  CHECK(r.point(2) == problem.x0[2]);
  CHECK(r.point(3) == problem.x0[3]);
}

}  // namespace stop_request_test

using namespace stop_request_test;

TEST_CASE("stop request: methods on the gradient") {
  const tp::ill_conditioned_quadratic_problem quadratic(4, 20.0);
  const tp::extended_rosenbrock_problem rosenbrock(2);
  check_optimizer<plain_form>("BFGS", lo::bfgs_optimizer<>{}, rosenbrock);
  check_optimizer<plain_form>("L-BFGS", lo::lbfgs_optimizer<>{}, rosenbrock);
  check_optimizer<plain_form>("conjugate gradient", lo::conjugate_gradient_optimizer<>{}, rosenbrock);
  check_optimizer<plain_form>("gradient descent", lo::gradient_descent_optimizer<>{}, quadratic);
  check_optimizer<plain_form>("Barzilai-Borwein", lo::barzilai_borwein_optimizer<>{}, quadratic);
  check_optimizer<plain_form>("Adam", lo::adam_optimizer<>{}, quadratic);
  check_optimizer<plain_form>("bundle", lo::bundle_optimizer<>{}, tp::abs_sum_problem(3));
}

TEST_CASE("stop request: methods on the curvature") {
  const tp::extended_rosenbrock_problem rosenbrock(2);
  check_optimizer<plain_form>("Newton", lo::newton_optimizer<>{}, rosenbrock);
  check_optimizer<plain_form>("trust region", lo::trust_region_optimizer<>{}, rosenbrock);
}

TEST_CASE("stop request: methods on the value") {
  const tp::extended_rosenbrock_problem rosenbrock(2);
  check_optimizer<plain_form>("Nelder-Mead", lo::nelder_mead_optimizer<>{}, rosenbrock);
  check_optimizer<plain_form>("compass", lo::compass_optimizer<>{}, tp::ill_conditioned_quadratic_problem(3, 5.0));
  check_optimizer<plain_form>("Brent", lo::brent_optimizer<>{}, scalar_problem{});
}

TEST_CASE("stop request: methods for a non-smooth part") {
  const tp::ill_conditioned_quadratic_problem quadratic(6, 30.0);
  check_optimizer<lasso_form>("proximal gradient", lo::proximal_gradient_optimizer<>{}, quadratic);
  check_optimizer<lasso_form>("proximal Newton", lo::proximal_newton_optimizer<>{}, tp::extended_rosenbrock_problem(4));
  check_optimizer<fused_form>("primal dual", lo::primal_dual_optimizer<>{}, quadratic);
}

TEST_CASE("stop request: alternation over blocks") {
  check_optimizer<plain_form>("blocks", two_blocks(), tp::ill_conditioned_quadratic_problem(4, 10.0));
  block_cases();
}

TEST_CASE("stop request: several starts") { multistart_cases(); }
