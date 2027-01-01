// simulate() of a model with hidden states: moments, missing responses and agreement with a fit.
#include "fit_common.hpp"

#include <laplace/model/simulation.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

double mean_of(const numbers& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s / static_cast<double>(v.size());
}

double variance_of(const numbers& v) {
  const double m = mean_of(v);
  double s = 0.0;
  for (const double x : v) s += (x - m) * (x - m);
  return s / static_cast<double>(v.size() - 1);
}

std::pair<double, double> variance_and_se(const numbers& v) {
  const double m = mean_of(v);
  const std::size_t n = v.size();
  numbers sq(n);
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sq[i] = (v[i] - m) * (v[i] - m);
    s += sq[i];
  }
  return {s / static_cast<double>(n - 1), std::sqrt(variance_of(sq) / static_cast<double>(n))};
}

void same(const lm::result_table& a, const lm::result_table& b, double bound) {
  REQUIRE(a.columns().size() == b.columns().size());
  for (std::size_t k = 0; k < a.columns().size(); ++k) {
    const std::string& name = a.columns()[k].name;
    CHECK(name == b.columns()[k].name);
    const numbers &va = a.numbers(name), &vb = b.numbers(name);
    REQUIRE(va.size() == vb.size());
    for (std::size_t i = 0; i < va.size(); ++i) CHECK(relative(va[i], vb[i]) <= bound);
  }
}

void as_the_fit(const lm::fitted_model& f, const lm::data_table& t, double bound) {
  const std::vector<lm::start_value> values = lm::start_from(f);
  same(lm::simulate(f.description(), t, values, 3, 7), f.simulate(t, 3, 7), bound);
  const lm::simulation_request fitted{.effects = lm::simulated_effects::fitted};
  same(lm::simulate(f.description(), t, values, 3, 7, fitted), f.simulate(t, 3, 7, fitted), bound);
}

lm::model_description two_state_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").hidden_states(
                      2, {.order = "time", .series = "series", .initial = lm::uniform_initial()}));
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

// Means 2 and 9, transition matrix G = [[0.9, 0.1], [0.2, 0.8]].
std::vector<lm::start_value> two_state_values() {
  return {{"mu[1]", "intercept", "intercept", std::log(2.0)},
          {"mu[2]", "intercept", "intercept", std::log(9.0)},
          {"transition[1, 2]", "intercept", "intercept", std::log(0.1 / 0.9)},
          {"transition[2, 1]", "intercept", "intercept", std::log(0.2 / 0.8)}};
}

lm::data_table chain_grid(std::size_t n_series, std::size_t n_steps) {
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

}  // namespace

TEST_CASE("simulation: hidden states, moments") {
  constexpr std::size_t n_series = 20000, n_steps = 6;
  const std::array<double, 2> m{2.0, 9.0};
  const std::array<std::array<double, 2>, 2> G{{{0.9, 0.1}, {0.2, 0.8}}};

  const lm::data_table t = chain_grid(n_series, n_steps);
  const lm::result_table out = lm::simulate(two_state_model(), t, two_state_values(), 1, 17);
  const numbers& draw = out.numbers("draw[1]");
  REQUIRE(draw.size() == n_series * n_steps);

  std::array<numbers, n_steps> by_time;
  for (std::size_t step = 0; step < n_steps; ++step) {
    by_time[step].resize(n_series);
    for (std::size_t k = 0; k < n_series; ++k) by_time[step][k] = draw[k * n_steps + step];
  }

  std::array<std::array<double, 2>, n_steps> p{};
  p[0] = {0.5, 0.5};
  for (std::size_t step = 0; step + 1 < n_steps; ++step)
    for (std::size_t k = 0; k < 2; ++k) p[step + 1][k] = p[step][0] * G[0][k] + p[step][1] * G[1][k];

  // G^h m for h = 1, 2, 3.
  std::array<std::array<double, 2>, 4> gm{};
  gm[0] = m;
  for (std::size_t h = 1; h <= 3; ++h)
    for (std::size_t j = 0; j < 2; ++j) gm[h][j] = G[j][0] * gm[h - 1][0] + G[j][1] * gm[h - 1][1];

  double worst_mean = 0.0, worst_var = 0.0, worst_prod = 0.0;
  for (std::size_t step = 0; step < n_steps; ++step) {
    const double expected_mean = p[step][0] * m[0] + p[step][1] * m[1];
    const double expected_var =
        p[step][0] * (m[0] + m[0] * m[0]) + p[step][1] * (m[1] + m[1] * m[1]) - expected_mean * expected_mean;

    const double sample_mean = mean_of(by_time[step]);
    const double se_mean = std::sqrt(variance_of(by_time[step]) / static_cast<double>(n_series));
    const double z_mean = std::fabs(sample_mean - expected_mean) / se_mean;
    worst_mean = std::fmax(worst_mean, z_mean);
    CHECK(z_mean <= 4.5);

    const auto [sample_var, se_var] = variance_and_se(by_time[step]);
    const double z_var = std::fabs(sample_var - expected_var) / se_var;
    worst_var = std::fmax(worst_var, z_var);
    CHECK(z_var <= 4.5);

    for (std::size_t h = 1; h <= 3 && step + h < n_steps; ++h) {
      numbers prod(n_series);
      for (std::size_t k = 0; k < n_series; ++k) prod[k] = by_time[step][k] * by_time[step + h][k];
      const double expected_prod = p[step][0] * m[0] * gm[h][0] + p[step][1] * m[1] * gm[h][1];
      const double se_prod = std::sqrt(variance_of(prod) / static_cast<double>(n_series));
      const double z_prod = std::fabs(mean_of(prod) - expected_prod) / se_prod;
      worst_prod = std::fmax(worst_prod, z_prod);
      CHECK(z_prod <= 4.5);
    }
  }
  MESSAGE("hidden states moments worst z: mean=" << worst_mean << ", var=" << worst_var << ", cross=" << worst_prod);
}

TEST_CASE("simulation: hidden states, the share of a series") {
  constexpr std::size_t n_series = 5, n_steps = 10, n = n_series * n_steps;
  const lm::model_description m = two_state_model();
  const std::vector<lm::start_value> values = two_state_values();

  const lm::data_table t = chain_grid(n_series, n_steps);
  const lm::result_table out = lm::simulate(m, t, values, 3, 29);
  REQUIRE(out.columns().size() == 3);
  for (const auto& c : out.columns()) {
    const numbers& y = out.numbers(c.name);
    REQUIRE(y.size() == n);
    for (const double v : y) CHECK((std::isfinite(v) && v >= 0.0 && v == std::floor(v)));
  }

  // With NaN in the response column at two rows, those two are missing and the others are drawn.
  numbers y_gaps(n, 3.0);
  y_gaps[4] = missing;
  y_gaps[27] = missing;
  lm::data_table with_gaps = chain_grid(n_series, n_steps);
  with_gaps.add_column("y", std::move(y_gaps));
  const lm::result_table gapped = lm::simulate(m, with_gaps, values, 3, 29);
  for (const auto& c : gapped.columns()) {
    const numbers& y = gapped.numbers(c.name);
    REQUIRE(y.size() == n);
    for (std::size_t i = 0; i < n; ++i) {
      if (i == 4 || i == 27) {
        CHECK(std::isnan(y[i]));
      } else {
        CHECK((std::isfinite(y[i]) && y[i] >= 0.0 && y[i] == std::floor(y[i])));
      }
    }
  }
}

TEST_CASE("simulation: hidden states, the numbers of a fit give its draws") {
  const lm::model_description m = two_state_model();
  lm::data_table data = chain_grid(8, 15);
  const lm::result_table gen = lm::simulate(m, data, two_state_values(), 1, 37);
  data.add_column("y", numbers(gen.numbers("draw[1]")));

  const lm::fitted_model f =
      lm::fit(m, data,
              {.method = lm::fit_method::penalized_likelihood,
               .inner_tolerance = 1e-12,
               .starts = {{"mu[1]", "intercept", "intercept", 0.5}, {"mu[2]", "intercept", "intercept", 2.0}}});
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  as_the_fit(f, data, 1e-9);
}
