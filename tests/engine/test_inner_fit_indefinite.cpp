// Inner fit with observed_else_expected when the observed Hessian is indefinite:
// leaving the expected information after inner_expected_information_limit steps,
// continuing with the shifted observed information when a search converges where
// the observed Hessian has no factor, and keeping every digit when neither fires.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/optimizers/trust_region.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;

using list = le::distrib_list<ld::gamma1_distrib>;
using sparse_objective = le::row_model_objective<list, lo::sparse_curvature_matrix>;

lo::optimizer_vector point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

struct indefinite_model {
  le::row_model_spec spec;
  le::row_model model;
  std::vector<le::penalty_term> penalties;
  std::vector<double> hyper;
};

// One group of 12 gamma1 rows with correlated random intercept and slope in both predictors.
indefinite_model build_model(double sd) {
  const std::vector<double> t = {0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 21.0};
  const int n = static_cast<int>(t.size());
  std::vector<double> y(n), ones(n, 1.0);
  for (int i = 0; i < n; ++i) y[i] = std::exp(3.62 + 0.115 * t[i] - 0.0035 * t[i] * t[i]);

  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  s.n_groups = 1;
  s.group_width = 4;
  s.group.assign(n, 0);
  s.n_global = 3;

  auto add_plain = [&](int r, const std::vector<double>& v, int j) {
    le::design_entries d;
    d.predictor = r;
    d.value = v;
    d.coefficient.assign(n, j);
    s.design.push_back(std::move(d));
  };
  add_plain(0, ones, 0);
  add_plain(0, t, 1);
  add_plain(1, ones, 2);

  s.design.push_back(le::design_group_effect(s, 0, ones, 0));
  s.design.push_back(le::design_group_effect(s, 0, t, 1));
  s.design.push_back(le::design_group_effect(s, 1, ones, 2));
  s.design.push_back(le::design_group_effect(s, 1, t, 3));

  le::pointwise_node l1, l2;
  l1.kind = l2.kind = le::pointwise_node_kind::link;
  l1.input[0] = 0;
  l2.input[0] = 1;
  l1.link = l2.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::log};
  s.nodes = {l1, l2};
  s.param_value = {2, 3};

  le::row_model m = le::build_row_model(s, 2);

  using chol = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
  chol S;
  S.dim = 2;
  S.b = laplace::bijector::log_cholesky_bijector{2};
  using mvg = ld::mvgaussian1_distrib<chol>;
  std::vector<le::penalty_term> penalties;
  for (int q = 0; q < 2; ++q) {
    std::vector<std::vector<int>> reps = {{3 + 2 * q, 4 + 2 * q}};
    penalties.push_back(
        le::make_penalty_term(laplace::penalty::distrib_penalty<mvg>{mvg(S)}, reps, {3 * q, 3 * q + 1, 3 * q + 2}));
  }

  auto pair_hyper = [](double a, double b, double r) {
    return std::vector<double>{std::log(a), b * r, std::log(b * std::sqrt(1.0 - r * r))};
  };
  std::vector<double> hyper = pair_hyper(0.12, 0.03, -0.85);
  const std::vector<double> second = pair_hyper(sd, 0.4, -0.6);
  hyper.insert(hyper.end(), second.begin(), second.end());

  return indefinite_model{std::move(s), std::move(m), std::move(penalties), std::move(hyper)};
}

std::vector<double> start_point() { return {3.75, 0.085, -5.1, 0.0, 0.0, 0.0, 0.0}; }

sparse_objective make_sparse_objective(const indefinite_model& im) {
  return sparse_objective(im.model, im.penalties, im.hyper, le::row_curvature::observed_else_expected, {0, 1, 2});
}

lo::optimizer_report trust_region_mode(const indefinite_model& im, const lo::optimizer_point& x0) {
  le::row_model_objective<list, lo::dense_curvature_matrix> dense(im.model, im.penalties, im.hyper,
                                                                  le::row_curvature::observed, {0, 1, 2});
  lo::trust_region_optimizer<> tr;
  tr.stop_rule.tolerance = 1e-14;
  return lo::minimize(tr, dense, x0);
}

bool observed_has_factor(sparse_objective& objective, const lo::optimizer_point& x) {
  const int n = static_cast<int>(x.extent(0));
  lo::optimizer_vector g("g", n);
  lo::sparse_curvature_matrix H("H", n, n);
  (void)objective.observed_value_gradient_curvature(x, g, H);
  return lo::sparse_curvature_solver(n).factorize(H) == lo::curvature_factorization::positive_definite;
}

}  // namespace

TEST_CASE("engine inner fit, indefinite H: a search that creeps with the expected information leaves it") {
  const indefinite_model im = build_model(1.8);
  const lo::optimizer_vector x0 = point(start_point());
  const lo::optimizer_report ref = trust_region_mode(im, x0);
  REQUIRE(lo::optimizer_succeeded(ref.status));

  const lo::newton_optimizer<> newton;
  sparse_objective objective = make_sparse_objective(im);
  const lo::optimizer_report r_plain = lo::minimize(newton, objective, x0);
  REQUIRE(r_plain.iterations > 100);
  REQUIRE(objective.counts().expected_fallbacks > 100);

  sparse_objective objective2 = make_sparse_objective(im);
  const le::inner_fit_report r_fit = le::fit_inner(objective2, x0, newton);
  REQUIRE(lo::optimizer_succeeded(r_fit.optimizer.status));
  CHECK(r_fit.kernels.expected_fallbacks == le::inner_expected_information_limit);
  CHECK(r_fit.kernels.observed_kept > 0);
  CHECK(r_fit.optimizer.iterations <= 40);
  CHECK(observed_has_factor(objective2, r_fit.optimizer.point));

  double max_dx = 0.0;
  for (std::size_t j = 0; j < ref.point.extent(0); ++j) {
    const double dx = std::abs(r_fit.optimizer.point(j) - ref.point(j));
    max_dx = std::max(max_dx, dx);
    CHECK(dx <= 1e-6);
  }
  const double df = std::abs(r_fit.optimizer.value - ref.value);
  CHECK(df <= 1e-9);
  MESSAGE("plain iterations=", r_plain.iterations, ", fit_inner iterations=", r_fit.optimizer.iterations,
          ", max |dx|=", max_dx, ", |df|=", df);
}

TEST_CASE("engine inner fit, indefinite H: a decrement under the tolerance does not end a search where H has no factor") {
  const indefinite_model im = build_model(1.8);
  const lo::optimizer_vector x0 = point(start_point());
  const lo::optimizer_report ref = trust_region_mode(im, x0);
  REQUIRE(lo::optimizer_succeeded(ref.status));

  lo::newton_optimizer<> newton;
  newton.stop_rule.tolerance = 1e-4;

  sparse_objective objective = make_sparse_objective(im);
  const lo::optimizer_report r_plain = lo::minimize(newton, objective, x0);
  REQUIRE(lo::optimizer_succeeded(r_plain.status));
  CHECK_FALSE(observed_has_factor(objective, r_plain.point));
  CHECK(objective.counts().expected_fallbacks < le::inner_expected_information_limit);
  const double df_plain = r_plain.value - ref.value;
  CHECK(df_plain > 1e-3);

  sparse_objective objective2 = make_sparse_objective(im);
  const le::inner_fit_report r_fit = le::fit_inner(objective2, x0, newton);
  REQUIRE(lo::optimizer_succeeded(r_fit.optimizer.status));
  CHECK(observed_has_factor(objective2, r_fit.optimizer.point));
  const double df_fit = std::abs(r_fit.optimizer.value - ref.value);
  CHECK(df_fit <= 1e-6);
  CHECK(r_fit.optimizer.iterations > r_plain.iterations);
  MESSAGE("plain value above trust region=", df_plain, ", |fit_inner - trust region|=", df_fit);
}

TEST_CASE("engine inner fit, indefinite H: a search that needs neither keeps every digit") {
  const indefinite_model im = build_model(1.0);
  const lo::optimizer_vector x0 = point(start_point());

  auto make_trace = [](std::vector<double>& log) {
    return [&log](const lo::optimizer_trace_point& p) {
      log.push_back(p.value);
      log.push_back(p.decrement);
      for (std::size_t j = 0; j < p.point.extent(0); ++j) log.push_back(p.point(j));
      return lo::optimizer_request::proceed;
    };
  };

  std::vector<double> trace_plain, trace_fit;
  lo::newton_optimizer<> newton_plain, newton_fit;
  newton_plain.trace = make_trace(trace_plain);
  newton_fit.trace = make_trace(trace_fit);

  sparse_objective objective1 = make_sparse_objective(im);
  const lo::optimizer_report r_plain = lo::minimize(newton_plain, objective1, x0);
  REQUIRE(lo::optimizer_succeeded(r_plain.status));
  REQUIRE(objective1.counts().expected_fallbacks >= 1);
  REQUIRE(objective1.counts().expected_fallbacks <= 19);
  REQUIRE(observed_has_factor(objective1, r_plain.point));

  sparse_objective objective2 = make_sparse_objective(im);
  const le::inner_fit_report r_fit = le::fit_inner(objective2, x0, newton_fit);
  REQUIRE(lo::optimizer_succeeded(r_fit.optimizer.status));

  CHECK(trace_plain.size() == trace_fit.size());
  if (trace_plain.size() == trace_fit.size()) {
    for (std::size_t i = 0; i < trace_plain.size(); ++i) {
      const double a = trace_plain[i], b = trace_fit[i];
      CHECK((a == b || (std::isnan(a) && std::isnan(b))));
    }
  }
  CHECK(r_fit.kernels.observed_kept == 0);
  CHECK(r_fit.optimizer.iterations == r_plain.iterations);
  CHECK(r_fit.optimizer.value_evaluations >= r_plain.value_evaluations);
  CHECK((r_fit.optimizer.decrement == r_plain.decrement ||
         (std::isnan(r_fit.optimizer.decrement) && std::isnan(r_plain.decrement))));
}
