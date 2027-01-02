// fit() on Gaussian copulas with discrete margins against independent log-likelihoods, central differences and draws.
#include "copula_reference.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <variant>

using namespace copula_reference_test;

namespace {

constexpr double value_bound = 1e-13;
constexpr double gradient_bound = 1e-3;

double log_phi(double z) { return -0.5 * z * z - 0.5 * std::log(2.0 * std::numbers::pi); }

double log_poisson_pmf(double y, double mu) { return y * std::log(mu) - mu - std::lgamma(y + 1.0); }

double logistic(double eta) { return 1.0 / (1.0 + std::exp(-eta)); }

}  // namespace

TEST_CASE("fit: a count beside a continuous response") {
  const count_data d(150, 11);
  lm::model_description m;
  m.response({"g", "p"},
             lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("poisson")},
                                lm::unstructured_correlation()));
  m.parameter("g.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("p.mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = fitted_columns(m, d.table);

  const std::array<double, 6> est = {
      fit_test::coefficient(f, "g.mu", "intercept"), fit_test::coefficient(f, "g.mu", "x"),
      fit_test::coefficient(f, "g.sigma", "intercept"), fit_test::coefficient(f, "p.mu", "intercept"),
      fit_test::coefficient(f, "p.mu", "x"), f.correlation_table().numbers("estimate")[0]};
  const auto log_lik = [&](const std::array<double, 6>& a) {
    const double sigma = std::exp(a[2]);
    const double r = a[5];
    const double s = std::sqrt(1.0 - r * r);
    double sum = 0.0;
    for (std::size_t i = 0; i < d.g.size(); ++i) {
      const double z1 = (d.g[i] - (a[0] + a[1] * d.x[i])) / sigma;
      const ends e = poisson_ends(d.p[i], std::exp(a[3] + a[4] * d.x[i]));
      sum += log_phi(z1) - a[2] + std::log(between((e.lower - r * z1) / s, (e.upper - r * z1) / s));
    }
    return sum;
  };
  check_close("log-likelihood", f.conditional_log_likelihood(), log_lik(est), value_bound);

  constexpr double h = 1e-5;
  for (std::size_t k = 0; k < est.size(); ++k) {
    std::array<double, 6> plus = est, minus = est;
    plus[k] += h;
    minus[k] -= h;
    const double grad = (log_lik(plus) - log_lik(minus)) / (2.0 * h);
    CAPTURE(k);
    check_close("derivative", grad, 0.0, gradient_bound);
  }
}

TEST_CASE("fit: a count beside a continuous response, with missing values") {
  const count_data d(150, 11);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  numbers g = d.g, p = d.p;
  for (std::size_t i = 0; i < g.size(); ++i) {
    if (i % 7 == 3) p[i] = nan;
    if (i % 11 == 5) g[i] = nan;
  }
  lm::data_table t;
  t.add_column("x", numbers(d.x));
  t.add_column("g", numbers(g));
  t.add_column("p", numbers(p));

  lm::model_description m;
  m.response({"g", "p"},
             lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("poisson")},
                                lm::unstructured_correlation()));
  m.parameter("g.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("p.mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = fitted_columns(m, t, lm::missing_rule::keep_observed);

  const double b0 = fit_test::coefficient(f, "g.mu", "intercept");
  const double b1 = fit_test::coefficient(f, "g.mu", "x");
  const double log_sigma = fit_test::coefficient(f, "g.sigma", "intercept");
  const double sigma = std::exp(log_sigma);
  const double a0 = fit_test::coefficient(f, "p.mu", "intercept");
  const double a1 = fit_test::coefficient(f, "p.mu", "x");
  const double r = f.correlation_table().numbers("estimate")[0];
  const double s = std::sqrt(1.0 - r * r);
  double sum = 0.0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    const bool miss_g = std::isnan(g[i]), miss_p = std::isnan(p[i]);
    if (miss_g && miss_p) continue;
    const double mu_p = std::exp(a0 + a1 * d.x[i]);
    if (miss_g) {
      sum += log_poisson_pmf(p[i], mu_p);
      continue;
    }
    const double z1 = (g[i] - (b0 + b1 * d.x[i])) / sigma;
    if (miss_p) {
      sum += log_phi(z1) - log_sigma;
      continue;
    }
    const ends e = poisson_ends(p[i], mu_p);
    sum += log_phi(z1) - log_sigma + std::log(between((e.lower - r * z1) / s, (e.upper - r * z1) / s));
  }
  check_close("missing log-likelihood", f.conditional_log_likelihood(), sum, value_bound);
}

TEST_CASE("fit: two discrete responses and a continuous one") {
  const count_data d(150, 12);
  lm::model_description m;
  m.response({"p", "b", "g"},
             lm::copula_distrib({lm::named_distrib("poisson"), lm::named_distrib("bernoulli"),
                                 lm::named_distrib("gaussian1")},
                                lm::unstructured_correlation()));
  const lm::fitted_model f = fitted_columns(m, d.table);

  const double mu_p = std::exp(fit_test::coefficient(f, "p.mu", "intercept"));
  const double prob_b = logistic(fit_test::coefficient(f, "b.mu", "intercept"));
  const double mu_g = fit_test::coefficient(f, "g.mu", "intercept");
  const double log_sigma = fit_test::coefficient(f, "g.sigma", "intercept");
  const double sigma = std::exp(log_sigma);
  const numbers corr = f.correlation_table().numbers("estimate");
  REQUIRE(corr.size() == 3);
  const double r_pb = corr[0], r_pg = corr[1], r_bg = corr[2];
  const double s_pg = std::sqrt(1.0 - r_pg * r_pg);
  const double s_bg = std::sqrt(1.0 - r_bg * r_bg);
  const double r_pb_g = (r_pb - r_pg * r_bg) / (s_pg * s_bg);
  double sum = 0.0;
  for (std::size_t i = 0; i < d.g.size(); ++i) {
    const double zg = (d.g[i] - mu_g) / sigma;
    const ends ep = poisson_ends(d.p[i], mu_p);
    const ends eb = bernoulli_ends(d.b[i], prob_b);
    const ends ep_g{(ep.lower - r_pg * zg) / s_pg, (ep.upper - r_pg * zg) / s_pg};
    const ends eb_g{(eb.lower - r_bg * zg) / s_bg, (eb.upper - r_bg * zg) / s_bg};
    sum += log_phi(zg) - log_sigma + std::log(two_events(ep_g, eb_g, r_pb_g));
  }
  check_close("two discrete and continuous", f.conditional_log_likelihood(), sum, value_bound);
}

TEST_CASE("fit: three discrete responses") {
  const count_data d(60, 13);
  lm::model_description m;
  m.response({"p", "q", "b"},
             lm::copula_distrib({lm::named_distrib("poisson"), lm::named_distrib("poisson"),
                                 lm::named_distrib("bernoulli")},
                                lm::unstructured_correlation()));
  const lm::fitted_model f = fitted_columns(m, d.table);

  const double mu_p = std::exp(fit_test::coefficient(f, "p.mu", "intercept"));
  const double mu_q = std::exp(fit_test::coefficient(f, "q.mu", "intercept"));
  const double prob_b = logistic(fit_test::coefficient(f, "b.mu", "intercept"));
  const numbers corr = f.correlation_table().numbers("estimate");
  REQUIRE(corr.size() == 3);
  double sum = 0.0;
  for (std::size_t i = 0; i < d.p.size(); ++i) {
    const ends e[3] = {poisson_ends(d.p[i], mu_p), poisson_ends(d.q[i], mu_q), bernoulli_ends(d.b[i], prob_b)};
    sum += std::log(three_events(e, corr[0], corr[1], corr[2]));
  }
  check_close("three discrete", f.conditional_log_likelihood(), sum, value_bound);

  const lm::result_table sim = f.simulate(d.table, 20, 5);
  REQUIRE(sim.columns().size() == 3 * 20);
  for (const auto& c : sim.columns()) {
    const numbers& values = std::get<numbers>(c.values);
    REQUIRE(values.size() == 60);
    if (c.name.ends_with("(p)") || c.name.ends_with("(q)")) {
      for (const double v : values) {
        CHECK(v >= 0.0);
        CHECK(v == std::floor(v));
      }
    } else if (c.name.ends_with("(b)")) {
      for (const double v : values) CHECK((v == 0.0 || v == 1.0));
    } else {
      FAIL_CHECK("unexpected simulated column: " << c.name);
    }
  }
}

TEST_CASE("fit: four discrete responses, three of them in each row") {
  const count_data d(80, 15), other(80, 16);
  numbers y[4] = {d.p, d.q, d.b, other.p};
  lm::data_table t;
  for (int k = 0; k < 4; ++k) {
    for (std::size_t i = static_cast<std::size_t>(k); i < 80; i += 4) y[k][i] = std::numeric_limits<double>::quiet_NaN();
    t.add_column("y" + std::to_string(k + 1), numbers(y[k]));
  }
  lm::model_description m;
  m.response({"y1", "y2", "y3", "y4"},
             lm::copula_distrib({lm::named_distrib("poisson"), lm::named_distrib("poisson"),
                                 lm::named_distrib("bernoulli"), lm::named_distrib("poisson")},
                                lm::unstructured_correlation()));
  const lm::fitted_model f = fitted_columns(m, t, lm::missing_rule::keep_observed);

  const lm::result_table table = f.correlation_table();
  REQUIRE(table.row_count() == 6);
  const auto correlation = [&](int a, int b) {
    const std::string first = "y" + std::to_string(a + 1), second = "y" + std::to_string(b + 1);
    for (std::int64_t i = 0; i < 6; ++i) {
      const std::string& u = table.text("first")[i];
      const std::string& v = table.text("second")[i];
      if ((u == first && v == second) || (u == second && v == first)) return table.numbers("estimate")[i];
    }
    FAIL("no correlation of " << first << " and " << second);
    return 0.0;
  };
  double eta[4];
  for (int k = 0; k < 4; ++k) eta[k] = fit_test::coefficient(f, "y" + std::to_string(k + 1) + ".mu", "intercept");
  double sum = 0.0;
  for (std::size_t i = 0; i < 80; ++i) {
    int there[3];
    for (int k = 0, n = 0; k < 4; ++k)
      if (static_cast<std::size_t>(k) != i % 4) there[n++] = k;
    ends e[3];
    for (int n = 0; n < 3; ++n) {
      const int k = there[n];
      e[n] = k == 2 ? bernoulli_ends(y[k][i], logistic(eta[k])) : poisson_ends(y[k][i], std::exp(eta[k]));
    }
    sum += std::log(three_events(e, correlation(there[0], there[1]), correlation(there[0], there[2]),
                                 correlation(there[1], there[2])));
  }
  check_close("three of four discrete", f.conditional_log_likelihood(), sum, value_bound);
}

TEST_CASE("fit: a count in a compiled copula takes the margins in any order") {
  const count_data d(150, 11);
  lm::model_description m1;
  m1.response({"p", "g"},
              lm::copula_distrib({lm::named_distrib("poisson"), lm::named_distrib("gaussian1")},
                                 lm::unstructured_correlation()));
  lm::model_description m2;
  m2.response({"g", "p"},
              lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("poisson")},
                                 lm::unstructured_correlation()));
  const lm::fitted_model f1 = fitted_columns(m1, d.table);
  const lm::fitted_model f2 = fitted_columns(m2, d.table);
  check_close("margin order", f1.conditional_log_likelihood(), f2.conditional_log_likelihood(), 1e-10);
}
