// Fits of a Gaussian copula whose responses are censored, each in its own way: the log-likelihood against integrals written
// here, the fits apart when the correlations are zero, the exact form, and what follows a fit.
#include "copula_reference.hpp"

#include <laplace/distrib/generic_rng.hpp>
#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/save_fit.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <string>
#include <variant>
#include <vector>

using namespace copula_reference_test;

namespace {

constexpr double value_bound = 2e-14;
constexpr double estimate_bound = 1e-9;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// g is right censored at 1.5, p is known by an interval, above or below in some rows, q is a count; the second columns of g
// and p; without some of the values where `gaps`
struct censored_data {
  numbers x, g, died, low, high, q;
  lm::data_table table;
  censored_data(int n, std::uint64_t seed, bool gaps) {
    const count_data d(n, seed);
    x = d.x, q = d.q;
    for (std::size_t i = 0; i < d.x.size(); ++i) {
      g.push_back(std::fmin(d.g[i], 1.5)), died.push_back(d.g[i] < 1.5 ? 1.0 : 0.0);
      const double p = d.p[i];
      low.push_back(i % 5 == 1 ? std::fmax(p - 1.0, 0.0) : i % 5 == 2 ? -inf : p);
      high.push_back(i % 5 == 1 ? p + 1.0 : i % 5 == 3 ? inf : p);
      if (!gaps) continue;
      if (i % 7 == 3) g[i] = died[i] = nan;
      if (i % 11 == 5) low[i] = high[i] = nan;
      if (i % 13 == 6) q[i] = nan;
    }
    table.add_column("x", numbers(x)), table.add_column("g", numbers(g)), table.add_column("died", numbers(died));
    table.add_column("low", numbers(low)), table.add_column("high", numbers(high)), table.add_column("q", numbers(q));
  }
};

lm::distrib_description three_laws() {
  return lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("poisson"), lm::named_distrib("poisson")},
                            lm::unstructured_correlation());
}

lm::model_description three_responses(const lm::distrib_description& law = three_laws()) {
  lm::model_description m;
  m.response(lm::joint_response({lm::right_censored_response("g", "died"), lm::interval_response("low", "high"), "q"}), law);
  m.parameter("g.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("low.mu") = lm::intercept_term() + lm::linear_term("x");
  return m;
}

double log_phi(double z) { return -0.5 * z * z - 0.5 * std::log(2.0 * std::numbers::pi); }

ends moved(ends e, double r, double z) {
  const double s = std::sqrt(1.0 - r * r);
  return {(e.lower - r * z) / s, (e.upper - r * z) / s};
}

// the probability of the events of a row, at most three; r is the correlation of i and j of `who`
double probability(const std::vector<ends>& e, const std::vector<std::size_t>& who, const double (&r)[3][3]) {
  if (e.empty()) return 1.0;
  if (e.size() == 1) return between(e[0].lower, e[0].upper);
  if (e.size() == 2) return two_events(e[0], e[1], r[who[0]][who[1]]);
  return three_events({e[0], e[1], e[2]}, r[0][1], r[0][2], r[1][2]);
}

double log_likelihood(const lm::fitted_model& f, const censored_data& d) {
  const lm::result_table table = f.correlation_table();
  double r[3][3] = {};
  const std::string names[3] = {"g", "low", "q"};
  for (std::size_t a = 0; a < 3; ++a)
    for (std::size_t b = 0; b < 3; ++b)
      for (std::int64_t i = 0; i < 3; ++i)
        if ((table.text("first")[i] == names[a] && table.text("second")[i] == names[b]) ||
            (table.text("first")[i] == names[b] && table.text("second")[i] == names[a]))
          r[a][b] = table.numbers("estimate")[i];
  const double a = coefficient(f, "g.mu", "intercept"), b = coefficient(f, "g.mu", "x");
  const double sigma = std::exp(coefficient(f, "g.sigma", "intercept"));
  const double c = coefficient(f, "low.mu", "intercept"), slope = coefficient(f, "low.mu", "x");
  const double mu_q = std::exp(coefficient(f, "q.mu", "intercept"));
  double sum = 0.0;
  for (std::size_t i = 0; i < d.x.size(); ++i) {
    const double z = (d.g[i] - a - b * d.x[i]) / sigma, mu_p = std::exp(c + slope * d.x[i]);
    std::vector<ends> e;
    std::vector<std::size_t> who;
    const bool exact = d.died[i] == 1.0;
    if (d.died[i] == 0.0) e.push_back({z, inf}), who.push_back(0);
    if (!std::isnan(d.low[i])) {
      const double lower = d.low[i] == -inf ? -inf : poisson_ends(d.low[i], mu_p).lower;
      e.push_back({lower, d.high[i] == inf ? inf : poisson_ends(d.high[i], mu_p).upper}), who.push_back(1);
    }
    if (!std::isnan(d.q[i])) e.push_back(poisson_ends(d.q[i], mu_q)), who.push_back(2);
    double rest[3][3] = {{r[0][0], r[0][1], r[0][2]}, {r[1][0], r[1][1], r[1][2]}, {r[2][0], r[2][1], r[2][2]}};
    if (exact) {  // the others given this one
      sum += log_phi(z) - std::log(sigma);
      for (std::size_t k = 0; k < e.size(); ++k) e[k] = moved(e[k], r[0][who[k]], z);
      rest[1][2] = (r[1][2] - r[0][1] * r[0][2]) / std::sqrt((1.0 - r[0][1] * r[0][1]) * (1.0 - r[0][2] * r[0][2]));
    }
    sum += std::log(probability(e, who, rest));
  }
  return sum;
}

}  // namespace

TEST_CASE("fit: a copula of responses censored in different ways") {
  const censored_data d(150, 21, false);
  const lm::fitted_model f = fitted_columns(three_responses(), d.table);
  check_close("log-likelihood", f.conditional_log_likelihood(), log_likelihood(f, d), value_bound);
}

TEST_CASE("fit: a copula of censored responses, some of them missing") {
  const censored_data d(150, 22, true);
  const lm::fitted_model f = fitted_columns(three_responses(), d.table, lm::missing_rule::keep_observed);
  check_close("log-likelihood", f.conditional_log_likelihood(), log_likelihood(f, d), value_bound);
}

TEST_CASE("fit: a censored copula with its correlations at zero is the fits apart") {
  const censored_data d(150, 23, false);
  lm::distrib_description law = three_laws();
  law.hold("correlation", 0.0);
  const lm::fitted_model f = fitted_columns(three_responses(law), d.table);
  const auto one = [&](lm::response_description r, const std::string& name, bool slope) {
    lm::model_description m;
    m.response(std::move(r), lm::named_distrib(name));
    if (slope) m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    return fitted_columns(m, d.table);
  };
  const lm::fitted_model g = one(lm::right_censored_response("g", "died"), "gaussian1", true);
  const lm::fitted_model p = one(lm::interval_response("low", "high"), "poisson", true);
  const lm::fitted_model q = one("q", "poisson", false);
  for (const std::string column : {"estimate", "standard_error"}) {
    for (const std::string label : {"intercept", "x"}) {
      check_close("g.mu", coefficient(f, "g.mu", label, column), coefficient(g, "mu", label, column), estimate_bound);
      check_close("low.mu", coefficient(f, "low.mu", label, column), coefficient(p, "mu", label, column), estimate_bound);
    }
    check_close("g.sigma", coefficient(f, "g.sigma", "intercept", column), coefficient(g, "sigma", "intercept", column),
                estimate_bound);
    check_close("q.mu", coefficient(f, "q.mu", "intercept", column), coefficient(q, "mu", "intercept", column), estimate_bound);
  }
  check_close("log-likelihood", f.conditional_log_likelihood(),
              g.conditional_log_likelihood() + p.conditional_log_likelihood() + q.conditional_log_likelihood(), value_bound);
}

// exact values as intervals with equal ends: the censored form against the plain one, with an effect of each group
TEST_CASE("fit: the censored form of a copula with exact values is the plain one") {
  const count_data d(120, 24);
  lm::data_table t = d.table;
  std::vector<int> group;
  labels names;
  for (int i = 0; i < 120; ++i) group.push_back(i % 12);
  for (int j = 0; j < 12; ++j) names.push_back("s" + std::to_string(j));
  t.add_factor("subject", group, names);
  const lm::distrib_description law =
      lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("poisson")}, lm::unstructured_correlation());
  const auto fit_of = [&](lm::response_description r) {
    lm::model_description m;
    m.response(std::move(r), law);
    m.parameter("g.mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("subject");
    return lm::fit(m, t);
  };
  const lm::fitted_model plain = fit_of({"g", "p"});
  const lm::fitted_model censored = fit_of(lm::joint_response({lm::interval_response("g", "g"), "p"}));
  CHECK(plain.plan().law.form.find("windowed") == std::string::npos);
  CHECK(censored.plan().law.form.find("windowed") != std::string::npos);
  check_close("criterion", censored.criterion().value, plain.criterion().value, value_bound);
  check_close("g.mu", coefficient(censored, "g.mu", "x"), coefficient(plain, "g.mu", "x"), estimate_bound);
  check_close("error", coefficient(censored, "g.mu", "x", "standard_error"),
              coefficient(plain, "g.mu", "x", "standard_error"), estimate_bound);
}

// no unit has the plain form with a geometric margin
TEST_CASE("fit: the censored form of a copula serves exact responses when theirs is not compiled") {
  const count_data d(150, 26);
  const lm::distrib_description law =
      lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("geometric")}, lm::unstructured_correlation());
  CHECK(lm::find_compiled_form(law).cost ==
        "the form `gaussian(unstructured_correlation) of gaussian1, geometric, windowed` in place of "
        "`gaussian(unstructured_correlation) of gaussian1, geometric` is slower");
  const auto fit_of = [&](lm::response_description r) {
    lm::model_description m;
    m.response(std::move(r), law);
    m.parameter("g.mu") = lm::intercept_term() + lm::linear_term("x");
    return fitted_columns(m, d.table);
  };
  const lm::fitted_model exact = fit_of({"g", "p"});
  const lm::fitted_model ends = fit_of(lm::joint_response({lm::interval_response("g", "g"), "p"}));
  CHECK(exact.conditional_log_likelihood() == ends.conditional_log_likelihood());
  CHECK(coefficient(exact, "g.mu", "x") == coefficient(ends, "g.mu", "x"));
  CHECK(std::isfinite(exact.conditional_log_likelihood()));
}

TEST_CASE("fit: what follows a fit of a censored copula") {
  const censored_data d(150, 25, false);
  const lm::fitted_model f = fitted_columns(three_responses(), d.table);
  const double a = coefficient(f, "low.mu", "intercept"), b = coefficient(f, "low.mu", "x");
  lm::data_table grid;
  grid.add_column("x", numbers{-0.5, 0.8});
  const lm::prediction_request request{.quantities = {lm::predicted_parameters(), lm::predicted_mean()}, .standard_errors = true};
  const lm::result_table p = f.predict(grid, request);
  for (std::size_t i = 0; i < 2; ++i)
    check_close("mean(low)", p.numbers("mean(low)")[i], std::exp(a + b * (i == 0 ? -0.5 : 0.8)), value_bound);

  // the draws are responses before censoring: g goes beyond 1.5, where no value was observed
  const lm::result_table drawn = f.simulate(grid, 2000, 5, {.effects = lm::simulated_effects::fitted});
  REQUIRE(drawn.columns().size() == 6000);
  double above = 0.0, mean = 0.0;
  for (std::size_t s = 0; s < 2000; ++s) {
    above += std::get<numbers>(drawn.columns()[3 * s].values)[1] > 1.5;
    mean += std::get<numbers>(drawn.columns()[3 * s + 1].values)[1] / 2000.0;
  }
  CHECK(above > 200.0);
  const double mu = std::exp(a + 0.8 * b);
  CHECK(std::fabs(mean - mu) < 5.0 * std::sqrt(mu / 2000.0));

  const std::string file = "test_fit_copula_censored.fit";
  lm::save_fitted_model(f, file);
  const lm::fitted_model loaded = lm::load_fitted_model(file);
  std::remove(file.c_str());
  CHECK(loaded.description() == f.description());
  const lm::result_table again = loaded.predict(grid, request);
  CHECK(again.numbers("mean(low)") == p.numbers("mean(low)"));
  CHECK(loaded.simulate(grid, 1, 5, {.effects = lm::simulated_effects::fitted}).numbers(drawn.columns()[0].name) ==
        std::get<numbers>(drawn.columns()[0].values));
}

// each component between the probabilities of its two ends, by the uniform number of its own in the stream of the row
TEST_CASE("residuals: a copula of censored responses, some of them missing") {
  const censored_data d(150, 27, true);
  const lm::fitted_model f = fitted_columns(three_responses(), d.table, lm::missing_rule::keep_observed);
  const double a = coefficient(f, "g.mu", "intercept"), b = coefficient(f, "g.mu", "x");
  const double sigma = std::exp(coefficient(f, "g.sigma", "intercept"));
  const double c = coefficient(f, "low.mu", "intercept"), slope = coefficient(f, "low.mu", "x");
  const double mu_q = std::exp(coefficient(f, "q.mu", "intercept"));
  const lm::result_table quantile = f.residual_table(lm::residual_kind::quantile, 77);
  const lm::result_table response = f.residual_table(lm::residual_kind::response);
  const lm::result_table pearson = f.residual_table(lm::residual_kind::pearson);
  const std::string names[3] = {"g", "low", "q"};
  int joint = 0;
  for (std::size_t i = 0; i < d.x.size(); ++i) {
    CAPTURE(i);
    laplace::distrib::counter_uniform_source source{77, i};
    const double mu_g = a + b * d.x[i], mu_p = std::exp(c + slope * d.x[i]), z = (d.g[i] - mu_g) / sigma;
    const double y[3] = {d.g[i], d.low[i], d.q[i]}, mean[3] = {mu_g, mu_p, mu_q};
    const bool missing[3] = {std::isnan(d.g[i]), std::isnan(d.low[i]), std::isnan(d.q[i])};
    const bool censored[3] = {d.died[i] == 0.0, !missing[1] && d.low[i] != d.high[i], false};
    std::string reason = missing[0] && missing[1] && missing[2] ? "the row has no response" : "";
    for (std::size_t k = 0; k < 3; ++k) {
      const double v = laplace::distrib::open_unit_uniform(source);
      const std::string name = "residual(" + names[k] + ")";
      const double r = quantile.numbers(name)[i];
      CHECK(std::isnan(r) == missing[k]);
      CHECK(std::isnan(response.numbers(name)[i]) == (missing[k] || censored[k]));
      CHECK(std::isnan(pearson.numbers(name)[i]) == (missing[k] || censored[k]));
      if (missing[k]) continue;
      if (reason.empty() && (censored[k] || k > 0))
        reason = "the response `" + names[k] + "` of the row is " + (censored[k] ? "censored" : "discrete");
      ends e{z, censored[0] ? inf : z};
      if (k == 1)
        e = {y[1] == -inf ? -inf : poisson_ends(y[1], mu_p).lower,
             d.high[i] == inf ? inf : poisson_ends(d.high[i], mu_p).upper};
      if (k == 2) e = poisson_ends(y[2], mu_q);
      check_close("residual", r,
                  e.lower == e.upper ? z
                                     : score((1.0 - v) * Phi(e.lower) + v * Phi(e.upper),
                                             (1.0 - v) * Phi(-e.lower) + v * Phi(-e.upper)),
                  value_bound);
      if (!censored[k]) check_close("response", response.numbers(name)[i], y[k] - mean[k], value_bound);
    }
    CHECK(quantile.text("no_joint_because")[i] == reason);
    CHECK(std::isnan(quantile.numbers("joint")[i]) == !reason.empty());
    joint += reason.empty();
  }
  CHECK(joint == 1);  // row 71 has g alone
}
