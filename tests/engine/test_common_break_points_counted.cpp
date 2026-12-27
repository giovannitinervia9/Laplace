// A jump whose coefficients the marginal criterion integrates: its place counts one in the determinant.
// Host code: the kernels are launched by the library's functions.

#include "common_break_point_models.hpp"

#include <laplace/distrib/laplace1.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace common_bp_test;
namespace lo = laplace::optimizers;

// residual sum of squares of the least squares of y on the columns X, by Gram-Schmidt twice
double residual_sum_of_squares(std::vector<std::vector<double>> X, std::vector<double> y) {
  auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
  };
  auto remove = [&](std::vector<double>& v, const std::vector<double>& q) {
    const double c = dot(v, q);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] -= c * q[i];
  };
  for (std::size_t a = 0; a < X.size(); ++a) {
    for (int twice = 0; twice < 2; ++twice)
      for (std::size_t b = 0; b < a; ++b) remove(X[a], X[b]);
    const double length = std::sqrt(dot(X[a], X[a]));
    for (double& v : X[a]) v /= length;
  }
  for (int twice = 0; twice < 2; ++twice)
    for (const auto& q : X) remove(y, q);
  return dot(y, y);
}

void check_variance(le::break_point_kind kind, const std::vector<double>& places, const std::vector<double>& jumps) {
  const int n = 40, K = static_cast<int>(places.size());
  engine_test::rng r(11);
  std::vector<double> z(n), y(n);
  for (int j = 0; j < n; ++j) {
    z[j] = (j + 0.5) / 4.0;
    y[j] = 1.0 + 0.3 * z[j] + 0.6 * r.norm();
    for (int k = 0; k < K; ++k)
      if (z[j] > places[k]) y[j] += jumps[k] + (kind == le::break_point_kind::slope_and_jump ? 0.8 * (z[j] - places[k]) : 0.0);
  }
  built_problem bp = make_problem(z, y, true, kind, K, {}, 0, true, true);
  bp.problem.on_criterion.push_back(bp.log_sd_coord);
  le::common_break_point_options<bp_distribs> opt;
  opt.outer.stop_rule.tolerance = 1e-14;
  const auto res = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  REQUIRE(res.status == le::common_break_point_status::converged);
  std::vector<std::vector<double>> X = {std::vector<double>(n, 1.0), z};
  for (int k = 0; k < K; ++k) {
    std::vector<double> step(n), ramp(n);
    for (int j = 0; j < n; ++j) step[j] = z[j] > res.place[0][k] ? 1.0 : 0.0, ramp[j] = step[j] * (z[j] - res.place[0][k]);
    X.push_back(step);
    if (kind == le::break_point_kind::slope_and_jump) X.push_back(ramp);
    CHECK(res.x[bp.working_coords[k]] == 0.0);
    CHECK(res.step[k] == 0.0);
  }
  const int counted = static_cast<int>(X.size()) + K;  // the coefficients and the places
  const double expected = residual_sum_of_squares(X, y) / (n - counted);
  const double found = std::exp(2.0 * res.x[bp.log_sd_coord]);
  MESSAGE("variance ", found, ", from the residuals ", expected, ", ", counted, " counted, relative error ", found / expected - 1.0);
  CHECK(std::abs(found / expected - 1.0) <= 1e-8);
}

}  // namespace

TEST_CASE("common break-points counted: the variance of a regression") {
  // REML without random effects: the residual sum of squares over n less the coefficients and the places
  check_variance(le::break_point_kind::jump, {5.0}, {1.5});
  check_variance(le::break_point_kind::jump, {3.3, 6.7}, {1.5, -1.8});
  check_variance(le::break_point_kind::slope_and_jump, {5.0}, {1.5});
}

TEST_CASE("common break-points counted: random intercept") {
  const int n = 80, G = 8;
  engine_test::rng r(5);
  std::vector<double> effect(G), z(n), y(n);
  for (double& e : effect) e = 0.5 * r.norm();
  std::vector<int> g(n);
  for (int j = 0; j < n; ++j) {
    g[j] = j % G;
    z[j] = 10.0 * r.unif();
    y[j] = 1.0 + 0.2 * z[j] + (z[j] > 5.0 ? 2.0 : 0.0) + effect[g[j]] + r.norm();
  }
  const built_problem bp = make_problem(z, y, true, le::break_point_kind::jump, 1, g, G, true, true);
  le::common_break_point_options<bp_distribs> opt;
  opt.outer.stop_rule.tolerance = 1e-14;
  const auto res = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  REQUIRE(res.status == le::common_break_point_status::converged);

  // by maximum likelihood, the coefficients on the criterion and no working column
  built_problem ml = make_problem(z, y, true, le::break_point_kind::jump, 1, g, G, true);
  for (int c : {0, 1, ml.effect_coords[0]}) ml.problem.on_criterion.push_back(c);
  const auto res_ml = le::find_common_break_points<bp_distribs>(ml.problem, opt);
  REQUIRE(res_ml.status == le::common_break_point_status::converged);
  CHECK(res.lower[0][0] == res_ml.lower[0][0]);
  CHECK(res.x[bp.log_sd_coord] > res_ml.x[ml.log_sd_coord]);

  // the criterion written by hand on the model of the result
  const le::row_model model = bp.problem.build(res.spec);
  le::laplace_marginal_criterion<bp_distribs> crit(model, bp.problem.penalties, bp.problem.hyperparameters,
                                                   {bp.log_sd_coord}, bp.working_coords, res.x, opt.inner);
  lo::optimizer_vector u("u", 2), grad("g", 2);
  u(0) = res.hyperparameter[0], u(1) = res.x[bp.log_sd_coord];
  const double uncounted = crit.value(lo::optimizer_point(u));
  crit.count_held_coordinates(bp.working_coords);
  const double v = crit.value_gradient(lo::optimizer_point(u), grad);
  MESSAGE("criterion error ", v - res.criterion, ", gradient ", grad(0), " ", grad(1));
  CHECK(std::abs(v - res.criterion) <= 1e-10 * std::abs(v));
  CHECK(std::abs(uncounted - v) > 0.1);
  CHECK(std::max(std::abs(grad(0)), std::abs(grad(1))) <= 1e-5);
}

TEST_CASE("common break-points counted: refusals") {
  const ref_data d = load_data();
  const auto refused = [&](const le::common_break_point_problem& p, const char* text) {
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p), doctest::Contains(text), std::invalid_argument);
  };
  for (auto kind : {le::break_point_kind::jump, le::break_point_kind::slope_and_jump}) {
    const built_problem good = make_problem(d.z, d.y4, true, kind, 1, d.g, 4, true, true);
    auto p = good.problem;
    p.terms[0].change[0].working_entry = -1;
    refused(p, "must have a working_entry");
    p = make_problem(d.z, d.y4, true, kind, 1, {}, 0, false, true).problem;
    refused(p, "must not have a working_entry");
    p = good.problem;
    for (int c : good.effect_coords) p.on_criterion.push_back(c);
    refused(p, "must not have a working_entry");
    p = good.problem;
    p.on_criterion.push_back(good.working_coords[0]);
    refused(p, "the working coordinate of a jump");
    p = good.problem;
    p.penalties.push_back(engine_test::univariate_prior(laplace::distrib::gaussian1_distrib{}, good.working_coords[0], 1, 1,
                                                        {-1}, {1.0}));
    refused(p, "the working coordinate of a jump");
    p = good.problem;
    p.penalties.push_back(engine_test::univariate_prior(laplace::distrib::laplace1_distrib{}, 1, 1, 1, {-1}, {1.0}));
    refused(p, "with a penalty with kinks is not in this version");
  }
  const built_problem two = make_problem(d.z, d.y4, true, le::break_point_kind::slope_and_jump, 1, d.g, 4, true, true);
  auto p = two.problem;
  p.on_criterion.push_back(two.effect_coords[0]);
  refused(p, "all on the criterion or all integrated");
}

TEST_CASE("common break-points counted: the column") {
  const std::vector<double> z = {1, 2, 2, 4, 7, 11}, y(6, 0.0);
  // place, then the middles of the intervals before and after
  const double cases[3][3] = {{3.0, 1.5, 5.5}, {1.5, 0.5, 3.0}, {9.0, 5.5, 13.0}};
  for (auto kind : {le::break_point_kind::jump, le::break_point_kind::slope_and_jump}) {
    const built_problem bp = make_problem(z, y, true, kind, 1, {}, 0, true, true);
    const bool both = kind == le::break_point_kind::slope_and_jump;
    std::vector<double> x(bp.problem.start.size(), 0.0);
    const double delta = both ? 0.7 : 0.0, gamma = -1.3;
    if (both) x[bp.effect_coords[0]] = delta;
    x[bp.effect_coords[both ? 1 : 0]] = gamma;
    const int entry = bp.problem.terms[0].change[0].working_entry;
    for (const auto& c : cases) {
      const auto spec = le::with_break_point_columns(bp.problem, {{c[0]}}, {{0.5}}, x);
      auto f = [&](double zj, double psi) { return zj > psi ? delta * (zj - psi) + gamma : 0.0; };
      for (std::size_t j = 0; j < z.size(); ++j)
        CHECK(std::abs(spec.design[entry].value[j] - (f(z[j], c[2]) - f(z[j], c[1])) / (c[2] - c[1])) <= 1e-15);
    }
    CHECK_THROWS_AS(le::with_break_point_columns(bp.problem, {{0.5}}, {{0.0}}, x), std::invalid_argument);
    CHECK_THROWS_AS(le::with_break_point_columns(bp.problem, {{11.0}}, {{0.0}}, x), std::invalid_argument);
    const auto off = le::with_break_point_columns(bp.problem, {{std::numeric_limits<double>::infinity()}}, {{0.0}}, x);
    for (double v : off.design[entry].value) CHECK(v == 0.0);
  }
}
