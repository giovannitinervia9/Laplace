// Hidden Markov chains whose first state has the stationary law of the chain (row_recursion_start::stationary_law):
// value, gradient and Hessian of 3 and 4 states against mpmath (tools/reference/engine_regime_stationary_law.py; the
// last series has one unit), the laws of the units, which leave out the units added before the series, and the refusals.
#include "regime_k_common.hpp"

#include <laplace/engine/unit_values.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
using namespace regime_k_test;

// the data of the reference: the last of the three series keeps its first unit only
regime_data short_data(int K) {
  const regime_data all = read_data("engine_regime_k" + std::to_string(K) + "_inner_data.csv");
  regime_data d;
  for (std::size_t i = 0; i < all.y.size(); ++i)
    if (all.series[i] < 2 || all.t[i] == 0.0)
      d.series.push_back(all.series[i]), d.t.push_back(all.t[i]), d.x.push_back(all.x[i]), d.y.push_back(all.y[i]);
  return d;
}

le::row_model_spec stationary_spec(int K) {
  le::row_model_spec s = regime_k_spec(K, short_data(K));
  s.reduction.recursion.start = le::row_recursion_start::stationary_law;
  return s;
}

template <class List>
void check_reference(int K, double bound) {
  for (const bool united : {false, true}) {
    le::row_model_spec s = stationary_spec(K);
    s.reduction.recursion.force_union = united;
    const le::row_model m = le::build_row_model(s, 2 * K - 1);
    const int N = m.n_coordinates();
    CHECK(m.view.n == static_cast<int>(s.y.size()) + 3);
    CHECK(m.n_data_units() == static_cast<int>(s.y.size()));
    const inner_reference r = read_inner_reference("engine_regime_stationary_law_k" + std::to_string(K) + ".csv", N);
    REQUIRE(static_cast<int>(r.x.size()) == N);
    const le::row_assembly a = run<List>(m, r.x, le::row_quantity::observed_information);
    const std::vector<double> H = regime_test::dense_information(m, a);
    double gs = 0.0, hs = 0.0, ge = 0.0, he = 0.0;
    for (int i = 0; i < N; ++i) gs = std::max(gs, std::abs(r.g[i]));
    for (double v : r.H) hs = std::max(hs, std::abs(v));
    for (int i = 0; i < N; ++i) ge = std::max(ge, std::abs(a.gradient[i] - r.g[i]) / gs);
    for (std::size_t k = 0; k < r.H.size(); ++k) he = std::max(he, std::abs(H[k] - r.H[k]) / hs);
    const double fe = std::abs(a.value - r.F) / std::abs(r.F);
    MESSAGE("MEASURE K = " << K << std::string(united ? " union" : " nested") << ": F " << fe << ", gradient " << ge << ", Hessian "
                           << he);
    CHECK(fe <= bound);
    CHECK(ge <= bound);
    CHECK(he <= bound);
    CHECK(run<List>(m, r.x, le::row_quantity::value).value == doctest::Approx(r.F).epsilon(bound));
  }
}

void refused(const le::row_model_spec& s, int P, const std::string& part) {
  std::string text;
  try {
    (void)le::build_row_model(s, P);
  } catch (const std::invalid_argument& e) {
    text = e.what();
  }
  CAPTURE(text);
  CHECK(text.find(part) != std::string::npos);
}
}  // namespace

TEST_CASE("engine regime: the stationary law at the first unit, 3 states against mpmath") {
  check_reference<regime3_distribs>(3, 2e-15);
}

TEST_CASE("engine regime: the stationary law at the first unit, 4 states against mpmath") {
  check_reference<regime4_distribs>(4, 2e-15);
}

TEST_CASE("engine regime: the stationary law of a symmetric chain of 2 states is the uniform one") {
  le::row_model_spec s = regime2_vector_spec();
  const int P = regime_test::poisson_mixture::n_params;
  const le::row_model uniform = le::build_row_model(s, P);
  s.reduction.recursion.start = le::row_recursion_start::stationary_law;
  const le::row_model law = le::build_row_model(s, P);
  const std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5, 0.1, -0.2, 0.05};
  const auto a = run<regime_test::regime_distribs>(uniform, x, le::row_quantity::observed_information);
  const auto b = run<regime_test::regime_distribs>(law, x, le::row_quantity::observed_information);
  double worst = std::abs(a.value - b.value) / std::abs(a.value), gs = 0.0, hs = 0.0;
  for (double v : a.gradient) gs = std::max(gs, std::abs(v));
  for (double v : a.information) hs = std::max(hs, std::abs(v));
  REQUIRE(a.information.size() == b.information.size());
  for (std::size_t j = 0; j < a.gradient.size(); ++j) worst = std::max(worst, std::abs(a.gradient[j] - b.gradient[j]) / gs);
  for (std::size_t j = 0; j < a.information.size(); ++j)
    worst = std::max(worst, std::abs(a.information[j] - b.information[j]) / hs);
  MESSAGE("MEASURE K = 2, stationary law against uniform: " << worst);
  CHECK(worst <= 2e-15);
}

TEST_CASE("engine regime: the laws of the units leave out the units added for the stationary law") {
  constexpr int K = 3;
  le::row_model_spec s = stationary_spec(K);
  const le::row_model m = le::build_row_model(s, 2 * K - 1);
  const inner_reference r = read_inner_reference("engine_regime_stationary_law_k3.csv", m.n_coordinates());
  const le::unit_law_values v = le::row_model_unit_law_values<regime3_distribs>(m, r.x);
  const std::size_t n = s.y.size();
  REQUIRE(v.n_units == static_cast<int>(n));
  CHECK(v.log_density.size() == n);
  CHECK(v.weight.size() == n);
  CHECK(v.parameters.size() == n * (2 * K - 1));
  CHECK(v.component_weight.size() == n * K);
  CHECK(v.component_probability.size() == n * K);
  CHECK(v.state_probability.size() == n * K);
  CHECK(v.recursion_level.size() == n * (K - 1));
  CHECK(std::accumulate(v.log_density.begin(), v.log_density.end(), 0.0) == doctest::Approx(-r.F).epsilon(1e-14));
  // the law pi of the first unit of every series solves pi = pi Gamma
  double G[K][K];
  for (int j = 0; j < K; ++j) {
    double total = 0.0;
    for (int k = 0; k < K; ++k)
      total += G[j][k] = k == j ? 1.0 : std::exp(-r.x[static_cast<std::size_t>(2 * K + j * (K - 1) + (k < j ? k : k - 1))]);
    for (int k = 0; k < K; ++k) G[j][k] /= total;
  }
  int firsts = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (s.reduction.recursion.order[i] != 0.0) continue;
    ++firsts;
    for (int k = 0; k < K; ++k) {
      double next = 0.0;
      for (int j = 0; j < K; ++j) next += v.component_weight[i * K + static_cast<std::size_t>(j)] * G[j][k];
      CHECK(std::abs(next - v.component_weight[i * K + static_cast<std::size_t>(k)]) <= 1e-15);
    }
  }
  CHECK(firsts == 3);
}

TEST_CASE("engine regime: refusals of the stationary law") {
  const int P = poisson_mixture3::n_params;
  le::row_model_spec s = stationary_spec(3);
  SUBCASE("explanatory variables of the transition probabilities") {
    auto& r = s.reduction.recursion;
    r.n_coefficient_covariates = 1;
    r.coefficient_covariates = s.y;
    r.coefficient_terms = {{0, 0, 1}};
    refused(s, P, "no single stationary law");
  }
  SUBCASE("a transition coordinate of a grouping that changes within a series") {
    s.reduction.recursion.step_slot[0] = s.n_global;  // the slot of the first grouping
    CHECK_NOTHROW(le::build_row_model(s, P));         // one group per series
    s.group[1] = 1 - s.group[1];
    refused(s, P, "groups change within a series");
  }
  SUBCASE("a given start") {
    s.reduction.recursion.start_given.assign(6, 0.0);
    refused(s, P, "start_given");
  }
  SUBCASE("regime2") {
    le::row_model_spec two = regime_test::regime_reference_spec();
    two.reduction.recursion.start = le::row_recursion_start::stationary_law;
    refused(two, regime_test::poisson_mixture::n_params, "regime2");
  }
  SUBCASE("a score-driven step") {
    s.reduction.recursion.step = static_cast<int>(le::recursion_step_kind::gas);
    refused(s, P, "hidden Markov chain");
  }
}
