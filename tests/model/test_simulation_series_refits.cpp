// Refitting a score-driven recursion and a hidden Markov chain on simulated series recovers the parameters used.
#include "fit_common.hpp"

#include <laplace/model/simulation.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

lm::data_table panel_grid(std::size_t n_series, std::size_t n_steps) {
  const std::size_t n = n_series * n_steps;
  numbers time(n);
  std::vector<int> s(n);
  labels names;
  names.reserve(n_series);
  for (std::size_t k = 0; k < n_series; ++k) names.push_back("s" + std::to_string(k));
  for (std::size_t q = 0; q < n; ++q) {
    s[q] = static_cast<int>(q / n_steps);
    time[q] = static_cast<double>(q % n_steps);
  }
  lm::data_table t;
  t.add_column("time", std::move(time));
  t.add_factor("series", std::move(s), std::move(names));
  return t;
}

lm::fit_options recursion_options() {
  return {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12};
}

}  // namespace

TEST_CASE("simulation refit: Poisson recursion" * doctest::test_suite("slow")) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::score_driven_term({.order = "time", .series = "series"});

  const std::vector<lm::start_value> truth = {
      {"mu", "intercept", "intercept", 1.0},
      {"mu.kappa[1]", "intercept", "intercept", 0.1},
      {"mu.xi[1]", "intercept", "intercept", std::atanh(0.7)}};

  lm::data_table data = panel_grid(30, 100);
  const lm::result_table drawn = lm::simulate(m, data, truth, 1, 7);
  data.add_column("y", numbers(drawn.numbers("draw[1]")));

  const lm::fitted_model f = lm::fit(m, data, recursion_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  double worst_z = 0.0;
  for (const lm::start_value& v : truth) {
    const double est = coefficient(f, v.parameter, v.label, "estimate");
    const double se = coefficient(f, v.parameter, v.label, "standard_error");
    CAPTURE(v.parameter);
    CAPTURE(est);
    CAPTURE(v.value);
    CAPTURE(se);
    REQUIRE((std::isfinite(se) && se > 0.0));
    const double z = std::fabs(est - v.value) / se;
    worst_z = std::fmax(worst_z, z);
    CHECK(z <= 4.0);
  }
  MESSAGE("Poisson recursion refit worst z=" << worst_z);
}

TEST_CASE("simulation refit: Poisson hidden states" * doctest::test_suite("slow")) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").hidden_states(
                      2, {.order = "time", .series = "series", .initial = lm::uniform_initial()}));
  m.parameter("mu").per_component() = lm::intercept_term();

  const double c_mu1 = std::log(2.0), c_mu2 = std::log(9.0);
  const double c_t12 = std::log(0.1 / 0.9), c_t21 = std::log(0.2 / 0.8);
  const std::vector<lm::start_value> truth = {
      {"mu[1]", "intercept", "intercept", c_mu1},
      {"mu[2]", "intercept", "intercept", c_mu2},
      {"transition[1, 2]", "intercept", "intercept", c_t12},
      {"transition[2, 1]", "intercept", "intercept", c_t21}};

  lm::data_table data = panel_grid(20, 150);
  const lm::result_table drawn = lm::simulate(m, data, truth, 1, 13);
  data.add_column("y", numbers(drawn.numbers("draw[1]")));

  const lm::fitted_model f = lm::fit(m, data, recursion_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const bool swapped = coefficient(f, "mu[1]", "intercept") > coefficient(f, "mu[2]", "intercept");
  const std::vector<std::pair<std::string, double>> expected = {
      {swapped ? "mu[2]" : "mu[1]", c_mu1},
      {swapped ? "mu[1]" : "mu[2]", c_mu2},
      {swapped ? "transition[2, 1]" : "transition[1, 2]", c_t12},
      {swapped ? "transition[1, 2]" : "transition[2, 1]", c_t21}};

  double worst_z = 0.0;
  for (const auto& [equation, target] : expected) {
    const double est = coefficient(f, equation, "intercept", "estimate");
    const double se = coefficient(f, equation, "intercept", "standard_error");
    CAPTURE(equation);
    CAPTURE(est);
    CAPTURE(target);
    CAPTURE(se);
    REQUIRE((std::isfinite(se) && se > 0.0));
    const double z = std::fabs(est - target) / se;
    worst_z = std::fmax(worst_z, z);
    CHECK(z <= 4.0);
  }
  MESSAGE("Poisson hidden states refit worst z=" << worst_z);
}
