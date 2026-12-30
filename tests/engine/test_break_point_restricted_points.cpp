// Restricted likelihood of break-point models by weighted points: against merged histories, with three break-points, and where
// a position varies too little.
#include "break_point_slopes.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

using namespace break_point_slopes_test;

namespace {

// Subjects of 18 units, 10 / 18 apart, with a level of their own and K changes of slope of 0.7 or jumps of 1.5, whose
// positions have the standard deviation sd. Outer vector: log sd of the level and of the K positions; level, slope,
// change, the K positions, log sd of the units.
problem changes(int seed, int G, int K, le::break_point_kind kind, double sd) {
  problem p;
  le::row_model_spec& s = p.spec;
  std::mt19937_64 gen(static_cast<std::uint64_t>(seed));
  const auto normal = [&]() { return laplace::math::Phi_inv((static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53); };
  const bool jump = kind == le::break_point_kind::jump;
  const double size = jump ? 1.5 : 0.7;
  host_vector z, one;
  for (int g = 0; g < G; ++g) {
    const double level = 1.0 + 0.4 * normal();
    host_vector at;
    for (int k = 0; k < K; ++k) at.push_back(10.0 * (k + 1.0) / (K + 1.0) + sd * normal());
    for (int j = 0; j < 18; ++j) {
      z.push_back(10.0 * (j + 0.5) / 18.0);
      double eta = level + 0.05 * z.back();
      for (const double psi : at) eta += z.back() > psi ? size * (jump ? 1.0 : z.back() - psi) : 0.0;
      s.y.push_back(eta + 0.4 * normal());
      s.group.push_back(g);
      one.push_back(1.0);
    }
  }
  s.n_predictors = 2;
  s.n_global = 4 + K;
  s.n_groups = G;
  s.group_width = 1 + K;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_group_effect(s, 0, one, 0), le::design_column(1, one, 3 + K)};
  le::pointwise_node node;
  node.kind = le::pointwise_node_kind::link;
  node.input[0] = 1;
  node.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes = {node};
  s.param_value = {0, 2};
  le::break_point_term t;
  t.kind = kind;
  t.z = z;
  t.n_break_points = K;
  std::vector<int> source{0};
  p.start = {std::log(0.4)};
  for (int k = 0; k < K; ++k) {
    t.group_effect.insert(t.group_effect.end(), {-1, 1 + k});
    t.constants.push_back({2 * k, 2, {}});
    t.constants.push_back({2 * k + 1, 3 + k, {}});
    source.push_back(1 + k);
    p.start.push_back(std::log(0.5));
  }
  p.terms = {t};
  std::vector<std::vector<int>> columns(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g)
    for (int e = 0; e <= K; ++e) columns[static_cast<std::size_t>(g)].push_back(s.n_global + (1 + K) * g + e);
  p.laws = {le::make_penalty_term(lpen::distrib_penalty<law>{law(lpd::diagonal_pdmat(1 + K))}, columns, source)};
  p.n_hyperparameters = 1 + K;
  for (const double v : {1.0, 0.05, size}) p.start.push_back(v);
  for (int k = 0; k < K; ++k) p.start.push_back(10.0 * (k + 1.0) / (K + 1.0));
  p.start.push_back(std::log(0.4));
  return p;
}

le::break_point_fit_options restricted(int n) {
  le::break_point_fit_options o;
  o.criterion = le::break_point_criterion::restricted_likelihood;
  o.level_intervals = false;
  o.search_points = std::min(n, 256);
  o.first_points = o.last_points = n;
  o.max_points = 4 * n;
  return o;
}

}  // namespace

TEST_CASE("the restricted likelihood by weighted points and by merged histories" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  for (const auto kind : {le::break_point_kind::jump, le::break_point_kind::slope}) {
    const problem p = changes(1002, 24, 1, kind, 0.5);
    const fitted exact(p, histories, restricted(512)), f(p, points, restricted(512));
    MESSAGE("MEASURE points, kind " << static_cast<int>(kind) << " | " << exact.r.message << " | " << f.r.message);
    REQUIRE(exact.r.converged);
    REQUIRE(f.r.converged);
    CHECK(f.r.criterion == le::break_point_criterion::restricted_likelihood);
    CHECK(f.r.integrated == exact.r.integrated);
    CHECK(f.r.numerical_error > 0.0);
    CHECK(f.r.numerical_error <= 0.1);
    CHECK(std::isfinite(f.r.standard_error_change));
    double error = 0.0;
    for (std::size_t a = 0; a < f.r.estimate.size(); ++a)
      if (std::isfinite(exact.r.standard_error[a]))
        error = std::max(error, std::abs(f.r.standard_error[a] / exact.r.standard_error[a] - 1.0));
    const double moved = search::moved(exact.r.estimate, f.r.estimate, exact.r.standard_error);
    MESSAGE("MEASURE points, kind " << static_cast<int>(kind) << " moved " << moved << " standard errors " << error << " criterion "
                                    << f.r.criterion_value - exact.r.criterion_value << " numerical " << f.r.numerical_error
                                    << " change " << f.r.standard_error_change << " points " << f.r.n_points << " rounds " << f.r.rounds);
    CHECK(moved < 0.1);
    CHECK(error < 0.1);
    CHECK(std::abs(f.r.criterion_value - exact.r.criterion_value) < 0.2);
  }
}

TEST_CASE("the restricted likelihood by weighted points where a position varies too little" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const problem p = changes(1002, 24, 1, le::break_point_kind::jump, 0.5);
  auto o = restricted(512);
  o.max_points = 512;
  o.held = {{1, std::log(0.1)}};  // the rows are 0.56 apart
  const fitted named(p, points, o);
  MESSAGE("MEASURE narrow, by name | " << named.r.message);
  CHECK_FALSE(named.r.converged);
  CHECK(named.r.criterion == le::break_point_criterion::maximum_likelihood);
  CHECK(named.r.narrow_position == doctest::Approx(0.1).epsilon(1e-12));
  CHECK(says(named.r.message, "NOT converged."));
  CHECK(says(named.r.message, "the position of break-point 1 of term 1 has a standard deviation of 0.1"));
  o.criterion = le::break_point_criterion::maximum_likelihood;
  const fitted ml(p, points, o);
  CHECK(named.r.estimate == ml.r.estimate);
  o.criterion = le::break_point_criterion::automatic;
  const fitted chosen(p, points, o);
  CHECK(chosen.r.converged == ml.r.converged);
  CHECK(chosen.r.estimate == ml.r.estimate);
  CHECK(says(chosen.r.message, "The criterion is the maximum likelihood: the position of break-point 1"));
}

TEST_CASE("the restricted likelihood of three break-points by weighted points" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const problem p = changes(1003, 16, 3, le::break_point_kind::jump, 0.5);
  fitted f(p, points, restricted(512));
  MESSAGE("MEASURE three: " << f.r.criterion_value << " laplace_error " << f.r.laplace_error << " numerical " << f.r.numerical_error
                            << " change " << f.r.standard_error_change << " | " << f.r.message);
  CHECK(f.r.converged);
  CHECK(f.r.criterion == le::break_point_criterion::restricted_likelihood);
  REQUIRE(f.r.integrated.size() == 6);

  // The gradient and the second derivatives of the criterion, the points held, away from the estimate.
  const int H0 = f.c.n_hyperparameters();
  std::vector<int> I, O;
  for (const int q : f.r.integrated) I.push_back(H0 + q);
  for (int a = 0; a < f.c.n_outer(); ++a)
    if (std::find(I.begin(), I.end(), a) == I.end()) O.push_back(a);
  host_vector u = f.r.estimate, theta, g, other;
  for (std::size_t i = 0; i < O.size(); ++i) theta.push_back(u[static_cast<std::size_t>(O[i])] += i % 2 == 0 ? 0.1 : -0.1);
  f.c.place_points(search::view(u), false, 1);
  le::detail_break_point_restricted::restricted_likelihood<distribs> rl(f.c, I, O, 0.25);
  REQUIRE(rl.begin(u));
  REQUIRE(std::isfinite(rl.value_gradient(theta, g)));
  constexpr double h = 1e-3;
  double worst = 0.0, largest = 0.0;
  for (std::size_t i = 0; i < O.size(); ++i) {
    host_vector up = theta, down = theta;
    up[i] += h;
    down[i] -= h;
    const double d = (rl.value_gradient(up, other) - rl.value_gradient(down, other)) / (2.0 * h);
    worst = std::max(worst, std::abs(g[i] - d));
    largest = std::max(largest, std::abs(g[i]));
  }
  const double second = curvature_error(rl, theta);
  MESSAGE("MEASURE three, gradient " << worst << " of " << largest << " second derivatives " << second);
  CHECK(worst < 2e-5 * largest);
  CHECK(second < 5e-6);
}
