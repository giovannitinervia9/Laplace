// Every kind of response of the default law set against the four predicted quantities, the three residuals and simulate().
#include "fit_common.hpp"

#include <laplace/math/normal.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace fit_test;

namespace {

using enum lm::residual_kind;
using laplace::math::Phi;
using laplace::math::Phi_inv;

constexpr int draws_count = 4000;
constexpr double bound = 1e-12;

double mean_of(const numbers& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s / static_cast<double>(v.size());
}

double covariance_of(const numbers& a, const numbers& b) {
  const double ma = mean_of(a), mb = mean_of(b);
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) s += (a[i] - ma) * (b[i] - mb);
  return s / static_cast<double>(a.size() - 1);
}

// The draws of one row, walking the columns of `t` once.
numbers draws_of(const lm::result_table& t, std::size_t row, const std::string& suffix = {}) {
  numbers out;
  out.reserve(draws_count);
  for (const auto& c : t.columns())
    if (suffix.empty() || c.name.ends_with(suffix)) out.push_back(std::get<numbers>(c.values)[row]);
  return out;
}

template <class F>
void check_refusal(F&& call, const std::string& word, code expected = code::not_applicable) {
  const lm::model_error e = error_of(std::forward<F>(call));
  CAPTURE(std::string(e.what()));
  CHECK(e.code() == expected);
  CHECK(std::string(e.what()).find(word) != std::string::npos);
}

double binomial_pmf(double k, double n, double p) {
  return std::exp(std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0) +
                  k * std::log(p) + (n - k) * std::log1p(-p));
}

double binomial_cdf(double y, double n, double p) {
  if (y < 0.0) return 0.0;
  double sum = 0.0;
  const double hi = std::fmin(std::floor(y), n);
  for (double k = 0.0; k <= hi; ++k) sum += binomial_pmf(k, n, p);
  return sum;
}

double poisson_cdf(double y, double mu) {
  if (y < 0.0) return 0.0;
  double sum = 0.0, term = std::exp(-mu);
  const double hi = std::floor(y);
  for (double k = 0.0; k <= hi; ++k) {
    sum += term;
    term *= mu / (k + 1.0);
  }
  return sum;
}

}  // namespace

TEST_CASE("kinds of response: counts with trials") {
  constexpr int N = 60;
  et::rng r(101);
  numbers x, n, y;
  x.reserve(N), n.reserve(N), y.reserve(N);
  for (int i = 0; i < N; ++i) {
    const double xi = static_cast<double>(i % 12) / 12.0;
    const int ni = 1 + i % 5;
    const double p = 1.0 / (1.0 + std::exp(-(-0.4 + 0.9 * xi)));
    int count = 0;
    for (int t = 0; t < ni; ++t) count += r.unif() < p ? 1 : 0;
    x.push_back(xi);
    n.push_back(static_cast<double>(ni));
    y.push_back(static_cast<double>(count));
  }
  lm::data_table table;
  table.add_column("x", x);
  table.add_column("n", n);
  table.add_column("y", y);

  lm::model_description m;
  m.response(lm::column_response("y").field("size", "n"), lm::named_distrib("binomial"));
  m.parameter("mu").link(lm::logit_map()) = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, table);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(),
                                                   lm::predicted_variance(), lm::predicted_quantile(0.75),
                                                   lm::predicted_probability_at_most(2.0)});
  const lm::result_table r_resp = f.residual_table(response);
  const lm::result_table r_pear = f.residual_table(pearson);
  const lm::result_table r_quant = f.residual_table(quantile, 1);

  int zeros = 0;
  for (std::size_t i = 0; i < N; ++i) {
    const double mu = q.numbers("mu")[i], ni = n[i];
    const double mean = ni * mu, var = ni * mu * (1.0 - mu);
    check_close("mean", q.numbers("mean")[i], mean, bound);
    check_close("variance", q.numbers("variance")[i], var, bound);
    check_close("probability(<=2)", q.numbers("probability(<=2)")[i], binomial_cdf(2.0, ni, mu), 1e-11);
    double k = 0.0;
    while (k < ni && binomial_cdf(k, ni, mu) < 0.75) ++k;
    CHECK(q.numbers("quantile(0.75)")[i] == k);

    check_close("response residual", r_resp.numbers("residual")[i], y[i] - mean, bound);
    check_close("pearson residual", r_pear.numbers("residual")[i], (y[i] - mean) / std::sqrt(var), bound);
    check_close("quantile probability_at_most", r_quant.numbers("probability_at_most")[i],
                binomial_cdf(y[i], ni, mu), 1e-11);
    if (y[i] == 0.0) {
      ++zeros;
      CHECK(r_quant.numbers("probability_below")[i] == 0.0);
    } else {
      check_close("quantile probability_below", r_quant.numbers("probability_below")[i],
                  binomial_cdf(y[i] - 1.0, ni, mu), 1e-11);
    }
    CHECK(std::isfinite(r_quant.numbers("residual")[i]));
  }
  CHECK(zeros > 0);

  const lm::result_table s = f.simulate(table, draws_count, 17, {.effects = lm::simulated_effects::fitted});
  REQUIRE(s.columns().size() == draws_count);
  for (const std::size_t row : {0u, 7u}) {
    const numbers drawn = draws_of(s, row);
    bool whole_in_range = true;
    for (const double v : drawn)
      whole_in_range = whole_in_range && std::floor(v) == v && v >= 0.0 && v <= n[row];
    CHECK(whole_in_range);
    const double mu = q.numbers("mu")[row];
    const double mean = n[row] * mu, var = n[row] * mu * (1.0 - mu);
    CHECK(std::fabs(mean_of(drawn) - mean) <= 5.0 * std::sqrt(var / draws_count));
  }

  lm::data_table no_n;
  no_n.add_column("x", numbers{0.2, 0.6});
  CHECK_THROWS_AS((void)f.simulate(no_n, 10, 1, {.effects = lm::simulated_effects::fitted}), lm::model_error);
}

TEST_CASE("kinds of response: zeros in excess") {
  constexpr int N = 60;
  et::rng r(103);
  numbers x, y;
  x.reserve(N), y.reserve(N);
  for (int i = 0; i < N; ++i) {
    const double xi = static_cast<double>(i % 12) / 12.0;
    x.push_back(xi);
    y.push_back(i % 4 == 0 ? 0.0 : std::floor(3.0 + 2.0 * xi + 2.5 * r.unif()));
  }
  lm::data_table table;
  table.add_column("x", x);
  table.add_column("y", y);

  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").inflated_at(0));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, table);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(),
                                                   lm::predicted_variance(), lm::predicted_quantile(0.9),
                                                   lm::predicted_probability_at_most(3.0)});
  const lm::result_table r_resp = f.residual_table(response);
  const lm::result_table r_pear = f.residual_table(pearson);
  const lm::result_table r_quant = f.residual_table(quantile, 1);

  for (std::size_t i = 0; i < N; ++i) {
    const double mu = q.numbers("mu")[i], pi = q.numbers("mass_at_0")[i];
    const double mean = (1.0 - pi) * mu, var = (1.0 - pi) * mu * (1.0 + pi * mu);
    check_close("mean", q.numbers("mean")[i], mean, bound);
    check_close("variance", q.numbers("variance")[i], var, bound);
    check_close("probability(<=3)", q.numbers("probability(<=3)")[i], pi + (1.0 - pi) * poisson_cdf(3.0, mu), bound);
    double k = 0.0;
    while (pi + (1.0 - pi) * poisson_cdf(k, mu) < 0.9) ++k;
    CHECK(q.numbers("quantile(0.9)")[i] == k);

    check_close("response residual", r_resp.numbers("residual")[i], y[i] - mean, bound);
    check_close("pearson residual", r_pear.numbers("residual")[i], (y[i] - mean) / std::sqrt(var), bound);
    check_close("quantile probability_at_most", r_quant.numbers("probability_at_most")[i],
                pi + (1.0 - pi) * poisson_cdf(y[i], mu), bound);
    CHECK(std::isfinite(r_quant.numbers("residual")[i]));
  }

  const lm::result_table s = f.simulate(table, draws_count, 19, {.effects = lm::simulated_effects::fitted});
  REQUIRE(s.columns().size() == draws_count);
  for (const std::size_t row : {0u, 7u}) {
    const numbers drawn = draws_of(s, row);
    const double mu = q.numbers("mu")[row], pi = q.numbers("mass_at_0")[row];
    const double mean = (1.0 - pi) * mu, var = (1.0 - pi) * mu * (1.0 + pi * mu);
    CHECK(std::fabs(mean_of(drawn) - mean) <= 5.0 * std::sqrt(var / draws_count));
    int zero_count = 0;
    for (const double v : drawn) zero_count += v == 0.0 ? 1 : 0;
    const double q0 = pi + (1.0 - pi) * std::exp(-mu);
    CHECK(std::fabs(static_cast<double>(zero_count) / draws_count - q0) <=
          5.0 * std::sqrt(q0 * (1.0 - q0) / draws_count));
  }
}

TEST_CASE("kinds of response: a positive law with zeros") {
  constexpr int N = 60;
  et::rng r(107);
  numbers x, y;
  x.reserve(N), y.reserve(N);
  for (int i = 0; i < N; ++i) {
    const double xi = static_cast<double>(i % 12) / 12.0;
    x.push_back(xi);
    y.push_back(i % 3 == 0 ? 0.0 : std::exp(0.5 + 0.4 * xi + 0.35 * r.norm()));
  }
  lm::data_table table;
  table.add_column("x", x);
  table.add_column("y", y);

  lm::model_description m;
  m.response("y", lm::named_distrib("gamma1").adjusted_at(0));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, table);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(),
                                                   lm::predicted_variance(), lm::predicted_quantile(0.1),
                                                   lm::predicted_quantile(0.8),
                                                   lm::predicted_probability_at_most(0.0)});
  const lm::result_table r_resp = f.residual_table(response);
  const lm::result_table r_pear = f.residual_table(pearson);
  const lm::result_table r_quant = f.residual_table(quantile, 1);

  for (std::size_t i = 0; i < N; ++i) {
    const double mu = q.numbers("mu")[i], phi = q.numbers("phi")[i], pi = q.numbers("mass_at_0")[i];
    const double mean = (1.0 - pi) * mu;
    const double var = (1.0 - pi) * mu * mu * (phi + pi);
    check_close("mean", q.numbers("mean")[i], mean, bound);
    check_close("variance", q.numbers("variance")[i], var, bound);
    check_close("probability(<=0)", q.numbers("probability(<=0)")[i], pi, bound);
    CHECK(q.numbers("quantile(0.1)")[i] == 0.0);
    CHECK(std::isfinite(q.numbers("quantile(0.8)")[i]));
    CHECK(q.numbers("quantile(0.8)")[i] > 0.0);

    check_close("response residual", r_resp.numbers("residual")[i], y[i] - mean, bound);
    check_close("pearson residual", r_pear.numbers("residual")[i], (y[i] - mean) / std::sqrt(var), bound);
    CHECK(std::isfinite(r_quant.numbers("residual")[i]));
    if (y[i] == 0.0) {
      CHECK(r_quant.numbers("probability_below")[i] == 0.0);
      check_close("zero probability_at_most", r_quant.numbers("probability_at_most")[i], pi, bound);
    }
  }

  const lm::result_table s = f.simulate(table, draws_count, 23, {.effects = lm::simulated_effects::fitted});
  REQUIRE(s.columns().size() == draws_count);
  for (const std::size_t row : {0u, 7u}) {
    const numbers drawn = draws_of(s, row);
    const double mu = q.numbers("mu")[row], phi = q.numbers("phi")[row], pi = q.numbers("mass_at_0")[row];
    const double mean = (1.0 - pi) * mu, var = (1.0 - pi) * mu * mu * (phi + pi);
    CHECK(std::fabs(mean_of(drawn) - mean) <= 5.0 * std::sqrt(var / draws_count));
    int zero_count = 0;
    for (const double v : drawn) zero_count += v == 0.0 ? 1 : 0;
    CHECK(std::fabs(static_cast<double>(zero_count) / draws_count - pi) <=
          5.0 * std::sqrt(pi * (1.0 - pi) / draws_count));
  }
}

TEST_CASE("kinds of response: a vector") {
  constexpr int N = 60;
  et::rng r(109);
  numbers x, y1, y2;
  x.reserve(N), y1.reserve(N), y2.reserve(N);
  for (int i = 0; i < N; ++i) {
    const double xi = static_cast<double>(i % 12) / 12.0;
    const double z1 = r.norm(), z2 = r.norm();
    x.push_back(xi);
    y1.push_back(1.0 + 0.6 * xi + 0.8 * z1);
    y2.push_back(-0.5 - 0.4 * xi + 1.1 * (0.6 * z1 + 0.8 * z2));
  }
  lm::data_table table;
  table.add_column("x", x);
  table.add_column("y1", y1);
  table.add_column("y2", y2);

  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}), lm::mvgaussian_distrib());
  m.parameter("y1.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("y2.mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, table);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_correlations(),
                                                   lm::predicted_mean(), lm::predicted_variance()});
  const lm::result_table r_resp = f.residual_table(response);
  const lm::result_table r_pear = f.residual_table(pearson);

  for (std::size_t i = 0; i < N; ++i) {
    for (const auto& [name, obs] : {std::pair{std::string("y1"), &y1}, std::pair{std::string("y2"), &y2}}) {
      const double mu = q.numbers(name + ".mu")[i], sd = q.numbers("sd[" + name + "]")[i];
      check_close("mean(" + name + ")", q.numbers("mean(" + name + ")")[i], mu, bound);
      check_close("variance(" + name + ")", q.numbers("variance(" + name + ")")[i], sd * sd, bound);
      check_close("response(" + name + ")", r_resp.numbers("residual(" + name + ")")[i], (*obs)[i] - mu, bound);
      check_close("pearson(" + name + ")", r_pear.numbers("residual(" + name + ")")[i], ((*obs)[i] - mu) / sd, bound);
    }
  }
  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_quantile(0.5)}); }, "several numbers");
  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_probability_at_most(0.0)}); }, "several numbers");
  const lm::result_table r_quantile = f.residual_table(quantile);  // that of a component is its Pearson residual
  for (const char* name : {"residual(y1)", "residual(y2)"})
    for (std::size_t i = 0; i < N; ++i) check_close(name, r_quantile.numbers(name)[i], r_pear.numbers(name)[i], bound);

  const lm::result_table s = f.simulate(table, draws_count, 29, {.effects = lm::simulated_effects::fitted});
  REQUIRE(s.columns().size() == 2 * draws_count);
  for (const std::size_t row : {0u, 7u}) {
    const numbers d1 = draws_of(s, row, "(y1)"), d2 = draws_of(s, row, "(y2)");
    const double mu1 = q.numbers("y1.mu")[row], mu2 = q.numbers("y2.mu")[row];
    const double s1 = q.numbers("sd[y1]")[row], s2 = q.numbers("sd[y2]")[row];
    CHECK(std::fabs(mean_of(d1) - mu1) <= 5.0 * s1 / std::sqrt(draws_count));
    CHECK(std::fabs(mean_of(d2) - mu2) <= 5.0 * s2 / std::sqrt(draws_count));
    if (row == 0u) {
      const double rho = q.numbers("correlation(y1, y2)")[0];
      const double v1 = s1 * s1, v2 = s2 * s2, c = s1 * s2 * rho;
      CHECK(std::fabs(covariance_of(d1, d2) - c) <= 5.0 * std::sqrt((v1 * v2 + c * c) / draws_count));
    }
  }
}

TEST_CASE("kinds of response: a censored response") {
  constexpr int N = 60;
  et::rng r(113);
  numbers x, t_obs, event;
  x.reserve(N), t_obs.reserve(N), event.reserve(N);
  for (int i = 0; i < N; ++i) {
    const double xi = static_cast<double>(i % 12) / 12.0;
    x.push_back(xi);
    t_obs.push_back(1.0 + 0.7 * xi + 0.6 * r.norm());
    event.push_back(i % 3 == 0 ? 0.0 : 1.0);
  }
  lm::data_table table;
  table.add_column("x", x);
  table.add_column("t", t_obs);
  table.add_column("event", event);

  lm::model_description m;
  m.response(lm::right_censored_response("t", "event"), lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, table);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(),
                                                   lm::predicted_variance(), lm::predicted_quantile(0.9),
                                                   lm::predicted_probability_at_most(1.0)});
  const lm::result_table r_resp = f.residual_table(response);
  const lm::result_table r_pear = f.residual_table(pearson);
  const lm::result_table r_quant = f.residual_table(quantile, 1);

  for (std::size_t i = 0; i < N; ++i) {
    const double mu = q.numbers("mu")[i], sigma = q.numbers("sigma")[i];
    check_close("mean", q.numbers("mean")[i], mu, bound);
    check_close("variance", q.numbers("variance")[i], sigma * sigma, bound);
    check_close("quantile(0.9)", q.numbers("quantile(0.9)")[i], mu + sigma * Phi_inv(0.9), bound);
    check_close("probability(<=1)", q.numbers("probability(<=1)")[i], Phi((1.0 - mu) / sigma), bound);

    const double p_t = Phi((t_obs[i] - mu) / sigma);
    check_close("quantile probability_below", r_quant.numbers("probability_below")[i], p_t, bound);
    check_close("quantile probability_at_most", r_quant.numbers("probability_at_most")[i],
                event[i] == 1.0 ? p_t : 1.0, bound);
    CHECK(std::isfinite(r_quant.numbers("residual")[i]));
    if (event[i] == 0.0) {
      CHECK(std::isnan(r_resp.numbers("residual")[i]));
      CHECK(std::isnan(r_pear.numbers("residual")[i]));
    } else {
      check_close("response residual", r_resp.numbers("residual")[i], t_obs[i] - mu, bound);
      check_close("pearson residual", r_pear.numbers("residual")[i], (t_obs[i] - mu) / sigma, bound);
    }
  }

  const lm::result_table s = f.simulate(table, draws_count, 31, {.effects = lm::simulated_effects::fitted});
  REQUIRE(s.columns().size() == draws_count);
  for (const std::size_t row : {0u, 7u}) {
    const numbers drawn = draws_of(s, row);
    const double mu = q.numbers("mu")[row], sigma = q.numbers("sigma")[row];
    CHECK(std::fabs(mean_of(drawn) - mu) <= 5.0 * sigma / std::sqrt(draws_count));
  }
}

TEST_CASE("kinds of response: a mixture") {
  constexpr int N = 90;
  et::rng r(127);
  numbers y;
  y.reserve(N);
  for (int i = 0; i < N; ++i)
    y.push_back(i % 3 == 0 ? std::floor(12.0 + 5.0 * r.unif()) : std::floor(4.0 * r.unif()));
  lm::data_table table;
  table.add_column("y", y);

  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").mixture(2));
  m.parameter("mu").per_component() = lm::intercept_term();
  const lm::fitted_model f =
      lm::fit(m, table, {.starts = {{"mu[1]", "intercept", "intercept", 0.7}, {"mu[2]", "intercept", "intercept", 2.6}}});
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(),
                                                   lm::predicted_variance(), lm::predicted_quantile(0.9),
                                                   lm::predicted_probability_at_most(5.0)});
  std::string weight_col;
  for (const auto& c : q.columns())
    if (c.name.starts_with("component_weight")) {
      weight_col = c.name;
      break;
    }
  REQUIRE(!weight_col.empty());

  const lm::result_table r_resp = f.residual_table(response);
  const lm::result_table r_pear = f.residual_table(pearson);
  const lm::result_table r_quant = f.residual_table(quantile, 1);

  const double w = q.numbers(weight_col)[0], a = q.numbers("mu[1]")[0], b = q.numbers("mu[2]")[0];
  const double mean = w * a + (1.0 - w) * b;
  const double var = w * (a + a * a) + (1.0 - w) * (b + b * b) - mean * mean;
  const auto mix_cdf = [&](double v) { return w * poisson_cdf(v, a) + (1.0 - w) * poisson_cdf(v, b); };

  check_close("mean", q.numbers("mean")[0], mean, bound);
  check_close("variance", q.numbers("variance")[0], var, 1e-11);
  check_close("probability(<=5)", q.numbers("probability(<=5)")[0], mix_cdf(5.0), bound);
  double k90 = 0.0;
  while (mix_cdf(k90) < 0.9) ++k90;
  CHECK(q.numbers("quantile(0.9)")[0] == k90);

  for (std::size_t i = 0; i < N; ++i) {
    check_close("response residual", r_resp.numbers("residual")[i], y[i] - mean, bound);
    check_close("pearson residual", r_pear.numbers("residual")[i], (y[i] - mean) / std::sqrt(var), 1e-11);
    check_close("quantile probability_at_most", r_quant.numbers("probability_at_most")[i], mix_cdf(y[i]), bound);
    CHECK(std::isfinite(r_quant.numbers("residual")[i]));
  }

  const lm::result_table s = f.simulate(table, draws_count, 37, {.effects = lm::simulated_effects::fitted});
  REQUIRE(s.columns().size() == draws_count);
  for (const std::size_t row : {0u, 7u}) {
    const numbers drawn = draws_of(s, row);
    CHECK(std::fabs(mean_of(drawn) - mean) <= 5.0 * std::sqrt(var / draws_count));
  }
}
