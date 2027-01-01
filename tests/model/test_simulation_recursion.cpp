// simulate() of a model with a score-driven recursion: exact draws by hand, moments, effects and refusals.
#include "fit_common.hpp"

#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/poisson.hpp>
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

// Sample covariance of p and q, and the standard error of that covariance from the sample products of deviations.
std::pair<double, double> covariance_and_se(const numbers& p, const numbers& q) {
  const double mp = mean_of(p), mq = mean_of(q);
  const std::size_t n = p.size();
  numbers prod(n);
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    prod[i] = (p[i] - mp) * (q[i] - mq);
    s += prod[i];
  }
  return {s / static_cast<double>(n - 1), std::sqrt(variance_of(prod) / static_cast<double>(n))};
}

numbers draws_of(const lm::result_table& t, std::size_t row) {
  numbers out;
  out.reserve(t.columns().size());
  for (const auto& c : t.columns()) out.push_back(t.numbers(c.name)[row]);
  return out;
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

lm::model_description poisson_recursion_model(bool keep_missing = true) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") =
      lm::intercept_term() +
      lm::score_driven_term({.order = "time", .series = "series", .zero_score_if_missing = keep_missing});
  return m;
}

// `n_series` series of `n_steps` rows in shuffled order when `shuffled` is true.
lm::data_table series_grid(std::size_t n_series, std::size_t n_steps, bool shuffled,
                           const std::string& factor_name = "series") {
  const std::size_t n = n_series * n_steps;
  numbers time(n);
  std::vector<int> s(n);
  labels names;
  names.reserve(n_series);
  for (std::size_t k = 0; k < n_series; ++k) names.push_back("s" + std::to_string(k));
  for (std::size_t q = 0; q < n; ++q) {
    const std::size_t p = shuffled ? (17 * q + 5) % n : q;
    s[q] = static_cast<int>(p / n_steps);
    time[q] = static_cast<double>(p % n_steps);
  }
  lm::data_table t;
  t.add_column("time", std::move(time));
  t.add_factor(factor_name, std::move(s), std::move(names));
  return t;
}

// Checks every draw of `out` against the Poisson log-link recursion stepped series by series by hand.
void check_recursion_by_hand(const lm::result_table& out, std::size_t n_series, std::size_t n_steps,
                             const std::vector<std::vector<std::size_t>>& row_at, const std::vector<char>& is_missing,
                             double constant, double kappa, double xi, std::uint64_t seed) {
  const std::size_t n = n_series * n_steps;
  const std::size_t draws = out.columns().size();
  for (std::size_t s = 0; s < draws; ++s) {
    const numbers& draw = out.numbers("draw[" + std::to_string(s + 1) + "]");
    REQUIRE(draw.size() == n);
    for (std::size_t g = 0; g < n_series; ++g) {
      double z = 0.0;
      for (std::size_t t = 0; t < n_steps; ++t) {
        const std::size_t i = row_at[g][t];
        const double mean = std::exp(constant + z);
        double score = 0.0;
        if (is_missing[i]) {
          CHECK(std::isnan(draw[i]));
        } else {
          laplace::distrib::counter_uniform_source source{seed, static_cast<std::uint64_t>(s) * n + i};
          const double u = laplace::distrib::open_unit_uniform(source);
          const double expected = laplace::distrib::distrib_quantile(laplace::distrib::poisson_distrib{mean}, u);
          CHECK(draw[i] == expected);
          score = draw[i] - mean;
        }
        z = kappa * score + xi * z;
      }
    }
  }
}

}  // namespace

TEST_CASE("simulation: a recursion of counts, by hand") {
  constexpr std::size_t n_series = 5, n_steps = 12, n = n_series * n_steps;
  constexpr double constant = 1.0, kappa = 0.15, xi = 0.6;
  constexpr std::uint64_t seed = 7;

  std::vector<std::vector<std::size_t>> row_at(n_series, std::vector<std::size_t>(n_steps, 0));
  for (std::size_t q = 0; q < n; ++q) {
    const std::size_t p = (17 * q + 5) % n;
    row_at[p / n_steps][p % n_steps] = q;
  }

  const lm::model_description m = poisson_recursion_model(true);
  const std::vector<lm::start_value> values = {
      {"mu", "intercept", "intercept", constant},
      {"mu.kappa[1]", "intercept", "intercept", kappa},
      {"mu.xi[1]", "intercept", "intercept", std::atanh(xi)}};

  // Complete response column in data: all rows are drawn and match the recursion by hand.
  lm::data_table with_y = series_grid(n_series, n_steps, true);
  with_y.add_column("y", numbers(n, 2.0));
  const lm::result_table complete = lm::simulate(m, with_y, values, 4, seed);
  check_recursion_by_hand(complete, n_series, n_steps, row_at, std::vector<char>(n, 0), constant, kappa, xi, seed);

  // Two rows with NaN in the response column: those draws are NaN and their score is 0.
  numbers y_gaps(n, 2.0);
  std::vector<char> gaps(n, 0);
  for (const std::size_t i : {row_at[0][4], row_at[2][0]}) {
    y_gaps[i] = missing;
    gaps[i] = 1;
  }
  lm::data_table with_gaps = series_grid(n_series, n_steps, true);
  with_gaps.add_column("y", std::move(y_gaps));
  const lm::result_table gapped = lm::simulate(m, with_gaps, values, 4, seed);
  check_recursion_by_hand(gapped, n_series, n_steps, row_at, gaps, constant, kappa, xi, seed);

  // Without the response column: all rows are drawn and match the complete table.
  const lm::data_table without_y = series_grid(n_series, n_steps, true);
  const lm::result_table no_y = lm::simulate(m, without_y, values, 4, seed);
  check_recursion_by_hand(no_y, n_series, n_steps, row_at, std::vector<char>(n, 0), constant, kappa, xi, seed);
  for (const auto& c : complete.columns()) CHECK(no_y.numbers(c.name) == complete.numbers(c.name));
}

TEST_CASE("simulation: a recursion that does not move") {
  const lm::data_table t = series_grid(5, 10, true);
  const lm::model_description rec = poisson_recursion_model(false);
  const std::vector<lm::start_value> rec_values = {
      {"mu", "intercept", "intercept", 1.2},
      {"mu.kappa[1]", "intercept", "intercept", 0.0},
      {"mu.xi[1]", "intercept", "intercept", std::atanh(0.6)}};
  lm::model_description plain;
  plain.response("y", lm::named_distrib("poisson"));
  plain.parameter("mu") = lm::intercept_term();

  const lm::result_table a = lm::simulate(rec, t, rec_values, 4, 11);
  const lm::result_table b = lm::simulate(plain, t, {{"mu", "intercept", "intercept", 1.2}}, 4, 11);
  REQUIRE(a.columns().size() == b.columns().size());
  for (const auto& c : a.columns()) CHECK(a.numbers(c.name) == b.numbers(c.name));
}

TEST_CASE("simulation: moments of a linear recursion of counts") {
  constexpr std::size_t n_series = 20000, n_steps = 6;
  constexpr double c = 10.0, kappa = 0.3, xi = 0.6;

  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu").link(lm::identity_map()) =
      lm::intercept_term() +
      lm::score_driven_term({.order = "time", .series = "series", .scaling = 1.0, .start = lm::stationary_start()});
  const std::vector<lm::start_value> values = {
      {"mu", "intercept", "intercept", c},
      {"mu.kappa[1]", "intercept", "intercept", kappa},
      {"mu.xi[1]", "intercept", "intercept", std::atanh(xi)}};

  const lm::data_table t = series_grid(n_series, n_steps, false);
  const lm::result_table out = lm::simulate(m, t, values, 1, 13);
  const numbers& draw = out.numbers("draw[1]");
  REQUIRE(draw.size() == n_series * n_steps);

  std::array<numbers, n_steps> by_time;
  for (std::size_t step = 0; step < n_steps; ++step) {
    by_time[step].resize(n_series);
    for (std::size_t k = 0; k < n_series; ++k) by_time[step][k] = draw[k * n_steps + step];
  }

  std::array<double, n_steps> v{};
  v[0] = 0.0;
  for (std::size_t step = 0; step + 1 < n_steps; ++step) v[step + 1] = kappa * kappa * c + xi * xi * v[step];

  double worst_mean = 0.0, worst_var = 0.0, worst_cov = 0.0;
  for (std::size_t step = 0; step < n_steps; ++step) {
    const double mean = mean_of(by_time[step]);
    const double se_mean = std::sqrt(variance_of(by_time[step]) / static_cast<double>(n_series));
    const double z_mean = std::fabs(mean - c) / se_mean;
    worst_mean = std::fmax(worst_mean, z_mean);
    CHECK(z_mean <= 4.5);

    const auto [var, se_var] = covariance_and_se(by_time[step], by_time[step]);
    const double z_var = std::fabs(var - (c + v[step])) / se_var;
    worst_var = std::fmax(worst_var, z_var);
    CHECK(z_var <= 4.5);

    for (std::size_t h = 1; h <= 3 && step + h < n_steps; ++h) {
      const auto [cov, se_cov] = covariance_and_se(by_time[step], by_time[step + h]);
      const double expected = std::pow(xi, static_cast<double>(h - 1)) * (kappa * c + xi * v[step]);
      const double z_cov = std::fabs(cov - expected) / se_cov;
      worst_cov = std::fmax(worst_cov, z_cov);
      CHECK(z_cov <= 4.5);
    }
  }
  MESSAGE("linear recursion moments worst z: mean=" << worst_mean << ", var=" << worst_var << ", cov=" << worst_cov);
}

TEST_CASE("simulation: effects in a recursion") {
  constexpr std::size_t n_series = 20, n_steps = 12;
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") =
      lm::intercept_term().role(lm::on_criterion) +
      lm::score_driven_term({.order = "time",
                             .series = "g",
                             .start = lm::free_start(lm::intercept_term().role(lm::on_criterion) + lm::random_term("g"))})
          .coefficient("kappa[1]", lm::intercept_term().role(lm::on_criterion))
          .coefficient("xi[1]", lm::intercept_term().role(lm::on_criterion));

  const std::vector<lm::start_value> truth = {
      {"mu", "intercept", "intercept", 0.2},
      {"mu.kappa[1]", "intercept", "intercept", 0.1},
      {"mu.xi[1]", "intercept", "intercept", std::atanh(0.7)},
      {"mu.start", "intercept", "intercept", 1.2},
      {"mu.start", "random(g)", "sd[1]", 0.6}};

  lm::data_table data = series_grid(n_series, n_steps, false, "g");
  const lm::result_table generated = lm::simulate(m, data, truth, 1, 23);
  data.add_column("y", numbers(generated.numbers("draw[1]")));

  const lm::fitted_model f = lm::fit(m, data, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9});
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  as_the_fit(f, data, 1e-9);

  constexpr int n_draws = 400;
  const lm::simulation_request fitted_req{.effects = lm::simulated_effects::fitted};
  const lm::result_table with_fitted = f.simulate(data, n_draws, 19, fitted_req);
  const numbers& fitted_mu = f.row_table().numbers("mu");
  double worst_z = 0.0;
  for (std::size_t k = 0; k < n_series; ++k) {
    const std::size_t first = k * n_steps;
    const numbers y = draws_of(with_fitted, first);
    const double se = std::sqrt(fitted_mu[first] / static_cast<double>(n_draws));
    const double z = std::fabs(mean_of(y) - fitted_mu[first]) / se;
    worst_z = std::fmax(worst_z, z);
    CHECK(z <= 4.5);
  }
  MESSAGE("effects in recursion first-row mean worst z=" << worst_z);

  const lm::result_table with_drawn = f.simulate(data, 1, 19);
  CHECK(with_drawn.numbers("draw[1]") != with_fitted.numbers("draw[1]"));
}

TEST_CASE("simulation: a series of a level that the fit does not have, with a positive effect") {
  constexpr std::size_t n_series = 40, n_steps = 12;
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.law(lm::named_distrib("gamma1").transformed(lm::log_map()));
  m.parameter("mu") =
      u[1] + lm::score_driven_term({.order = "time", .series = "g"})
                 .coefficient("kappa[1]", lm::intercept_term().role(lm::on_criterion))
                 .coefficient("xi[1]", lm::intercept_term().role(lm::on_criterion));

  lm::data_table data = series_grid(n_series, n_steps, false, "g");
  numbers y;
  y.reserve(n_series * n_steps);
  et::rng r(31);
  for (std::size_t g = 0; g < n_series; ++g) {
    const double e1 = -std::log(r.unif()), e2 = -std::log(r.unif());
    const double v = 3.0 * (e1 + e2) / 2.0;
    double z = 0.0;
    for (std::size_t t = 0; t < n_steps; ++t) {
      const double mean = v * std::exp(z);
      const double draw = laplace::distrib::distrib_quantile(laplace::distrib::poisson_distrib{mean}, r.unif());
      y.push_back(draw);
      z = 0.05 * (draw - mean) + 0.6 * z;
    }
  }
  data.add_column("y", std::move(y));

  const lm::fitted_model f = lm::fit(m, data, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9});
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  constexpr std::size_t new_series = 2, new_n = new_series * n_steps;
  numbers new_time(new_n);
  std::vector<int> new_g(new_n);
  std::vector<std::vector<std::size_t>> row_at(new_series, std::vector<std::size_t>(n_steps, 0));
  for (std::size_t g = 0; g < new_series; ++g) {
    for (std::size_t t = 0; t < n_steps; ++t) {
      const std::size_t i = g * n_steps + t;
      new_g[i] = static_cast<int>(g);
      new_time[i] = static_cast<double>(t);
      row_at[g][t] = i;
    }
  }
  lm::data_table rows;
  rows.add_column("time", std::move(new_time));
  rows.add_factor("g", std::move(new_g), labels{"new1", "new2"});

  const lm::result_table out =
      f.simulate(rows, 2, 11, {.effects = lm::simulated_effects::fitted, .new_levels = lm::new_level_rule::at_zero});

  const lm::result_table& h = f.hyper_table();
  const double mean = h.numbers("estimate")[row_of(h, {{"name", "mu"}})];
  const double kappa = coefficient(f, "mu.kappa[1]", "intercept");
  const double xi = std::tanh(coefficient(f, "mu.xi[1]", "intercept"));
  CHECK(std::fabs(std::log(mean)) > 0.3);
  check_recursion_by_hand(out, new_series, n_steps, row_at, std::vector<char>(new_n, 0), std::log(mean), kappa, xi, 11);

  CHECK(error_of([&] {
          (void)f.simulate(rows, 2, 11, {.effects = lm::simulated_effects::fitted});
        }).code() == code::unknown_label);
}

TEST_CASE("simulation: refusals of a series") {
  const lm::model_description m = poisson_recursion_model(false);
  const std::vector<lm::start_value> values = {
      {"mu", "intercept", "intercept", 1.0},
      {"mu.kappa[1]", "intercept", "intercept", 0.1},
      {"mu.xi[1]", "intercept", "intercept", std::atanh(0.5)}};

  // Two rows of a series with the same position.
  {
    lm::data_table t;
    t.add_column("time", numbers{1.0, 2.0, 2.0, 1.0, 2.0, 3.0});
    t.add_factor("series", std::vector<int>{0, 0, 0, 1, 1, 1}, {"s0", "s1"});
    CHECK(error_of([&] { (void)lm::simulate(m, t, values, 2, 1); }).code() == code::repeated_position);
  }

  // A row in the middle of a series dropped for a missing explanatory variable.
  {
    lm::model_description with_x;
    with_x.response("y", lm::named_distrib("poisson"));
    with_x.parameter("mu") =
        lm::intercept_term() + lm::linear_term("x") + lm::score_driven_term({.order = "time", .series = "series"});
    lm::data_table t;
    t.add_column("time", numbers{1.0, 2.0, 3.0, 1.0, 2.0, 3.0});
    t.add_column("x", numbers{0.1, missing, 0.3, 0.2, 0.4, 0.5});
    t.add_factor("series", std::vector<int>{0, 0, 0, 1, 1, 1}, {"s0", "s1"});
    const std::vector<lm::start_value> x_values = {
        {"mu", "intercept", "intercept", 1.0},
        {"mu", "linear(x)", "x", 0.2},
        {"mu.kappa[1]", "intercept", "intercept", 0.1},
        {"mu.xi[1]", "intercept", "intercept", std::atanh(0.5)}};
    CHECK(error_of([&] {
            (void)lm::simulate(with_x, t, x_values, 2, 1, {.missing = lm::missing_rule::drop_rows});
          }).code() == code::missing_value);
  }

  // A censored response with a recursion, without a fit.
  {
    lm::model_description censored;
    censored.response(lm::right_censored_response("y", "event"), lm::named_distrib("poisson"));
    censored.parameter("mu") = lm::intercept_term() + lm::score_driven_term({.order = "time", .series = "series"});
    const lm::data_table t = series_grid(2, 4, false);
    const lm::model_error e = error_of([&] { (void)lm::simulate(censored, t, values, 2, 1); });
    CHECK(e.code() == code::unsupported_combination);
    CHECK(std::string(e.what()).find("depends on what was observed") != std::string::npos);
  }

  // A series whose level the fit does not have, without effects: accepted.
  {
    lm::data_table fit_data = series_grid(4, 15, false);
    const lm::result_table gen = lm::simulate(m, fit_data, values, 1, 31);
    fit_data.add_column("y", numbers(gen.numbers("draw[1]")));
    const lm::fitted_model f =
        lm::fit(m, fit_data, {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    lm::data_table unseen;
    unseen.add_column("time", numbers{0.0, 1.0, 2.0, 3.0});
    unseen.add_factor("series", std::vector<int>{0, 0, 0, 0}, {"unseen"});
    const lm::result_table out = f.simulate(unseen, 2, 5);
    REQUIRE(out.row_count() == 4);
    for (const auto& c : out.columns())
      for (const double v : out.numbers(c.name)) CHECK(std::isfinite(v));
  }
}
