// The stop request in a marginal fit (engine/marginal_criterion.hpp): asked by the trace of the outer optimizer or by that
// of the inner fits, on a smooth model and with a lasso, the run ends at its last accepted outer point and runs no inner
// fit after the request. Host code: the kernels are launched by the library's functions.

#include <laplace/distrib/laplace1.hpp>

#include "stop_request_checks.hpp"

namespace {

namespace ld = laplace::distrib;
using namespace stop_request_test;
using criterion = le::laplace_marginal_criterion<le::distrib_list<ld::gaussian1_distrib>>;

struct group_model {
  le::row_model_spec s = gauss_spec(400, 10, 31);
  le::row_model m = le::build_row_model(s, 2, 7);
  std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  criterion make(const lo::newton_optimizer<>& inner) const {
    return criterion(m, pen, {{log_link()}}, {2}, {}, std::vector<double>(m.n_coordinates(), 0.0), inner);
  }
};

const std::vector<double> u0 = {-1.6, -0.6};

lo::newton_optimizer<> outer_newton(double tolerance) {
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = tolerance;
  return outer;
}

}  // namespace

TEST_CASE("stop request: the outer trace ends a marginal fit at its iteration") {
  const group_model gm;
  auto crit = gm.make(tight());
  auto outer = outer_newton(1e-12);
  int calls = 0;
  std::vector<double> point;
  double value = 0.0;
  outer.trace = [&](const lo::optimizer_trace_point& p) {
    ++calls;
    point.assign(p.point.data(), p.point.data() + p.point.extent(0));
    value = p.value;
    return p.iteration == 2 ? lo::optimizer_request::stop : lo::optimizer_request::proceed;
  };
  const auto r = le::fit_marginal(crit, vec(u0), outer);
  CHECK(r.optimizer.status == lo::optimizer_status::stopped_by_request);
  CHECK(calls == 2);
  CHECK(r.optimizer.iterations == 2);
  CHECK(r.optimizer.value == value);
  for (int a = 0; a < 2; ++a) CHECK(r.optimizer.point(a) == point[a]);
  CHECK(r.counts.inner_stops == 0);
  CHECK(r.outer_hessian_available);
  CHECK(r.criterion_at_optimum);
}

TEST_CASE("stop request: the trace of the inner fits ends a marginal fit") {
  const group_model gm;
  check_inner_stops("group effect", [&](const lo::newton_optimizer<>& inner) { return gm.make(inner); }, u0, outer_newton(1e-12));
}

TEST_CASE("stop request: the trace of the inner fits with a lasso") {
  const auto m = le::build_row_model(lasso_spec(300, 11), 2);
  const std::vector<le::penalty_term> pen = {
      univariate_prior(ld::laplace1_distrib{}, 1, 3, 1, {-1}, {1.0 / 25.0}),
      univariate_prior(ld::gaussian1_distrib{}, 4, 3, 1, {0}, {1.0})};
  std::vector<double> x0(9, 0.0);
  x0[0] = 1.0;
  auto make = [&](const lo::newton_optimizer<>& inner) {
    return criterion(m, pen, {{log_link()}}, {7}, {}, x0, inner);
  };
  stop_bounds bound;
  bound.optimum = 1e-4;
  check_inner_stops("lasso", make, {-1.0, 0.2}, outer_newton(1e-10), bound);
}

TEST_CASE("stop request: the criterion on its own") {
  const group_model gm;
  call_counter stop{0, 1};
  auto options = tight();
  options.trace = stop.trace();
  auto crit = gm.make(options);
  const double inf = std::numeric_limits<double>::infinity();
  CHECK(crit.value(vec(u0)) == inf);
  CHECK(crit.stop_requested());
  CHECK_FALSE(crit.has_point());
  // the same point again, with the gradient and the Hessian: no inner fit
  lo::optimizer_vector g("g", 2);
  lo::dense_curvature_matrix H("H", 2, 2);
  CHECK(crit.value_gradient_curvature(vec(u0), g, H) == inf);
  CHECK(std::isnan(g(0)));
  CHECK(std::isnan(H(1, 1)));
  CHECK(stop.calls == 1);
  CHECK(crit.counts().inner_fits == 1);
  CHECK(crit.counts().inner_stops == 1);
  CHECK(crit.counts().inner_failures == 0);
  crit.clear_stop_request();
  auto fresh = gm.make(tight());
  const double v = crit.value(vec(u0)), w = fresh.value(vec(u0));
  REQUIRE(std::isfinite(w));
  CHECK(std::abs(v - w) <= 1e-12 * std::abs(w));
}
