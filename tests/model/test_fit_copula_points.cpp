// Fits of a Gaussian copula whose margins have points of mass: the log-likelihood against integrals written here, the fits
// apart when the correlations are zero, censored responses, and what follows a fit.
#include "copula_reference.hpp"

#include <laplace/distrib/generic_rng.hpp>
#include <laplace/math/incomplete_gamma.hpp>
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

constexpr double value_bound = 1e-12;
constexpr double estimate_bound = 1e-7;
constexpr double inf = std::numeric_limits<double>::infinity();

double logistic(double eta) { return 1.0 / (1.0 + std::exp(-eta)); }
double log_phi(double z) { return -0.5 * z * z - 0.5 * std::log(2.0 * std::numbers::pi); }

ends moved(ends e, double r, double z) {
  const double s = std::sqrt(1.0 - r * r);
  return {(e.lower - r * z) / s, (e.upper - r * z) / s};
}

// a gamma law with mean mu and dispersion phi, and the mass p at 0
struct gamma_with_zero {
  double mu, phi, p;
  double below(double y) const { return y < 0.0 ? 0.0 : p + (1.0 - p) * std::exp(log_part(y, false)); }
  double above(double y) const { return y < 0.0 ? 1.0 : (1.0 - p) * std::exp(log_part(y, true)); }
  double at(double y) const { return score(below(y), above(y)); }
  double log_density(double y) const {
    const double k = 1.0 / phi, scale = mu * phi;
    return std::log1p(-p) + (k - 1.0) * std::log(y) - y / scale - k * std::log(scale) - std::lgamma(k);
  }

 private:
  double log_part(double y, bool upper) const {
    if (y == 0.0) return upper ? 0.0 : -inf;
    return upper ? laplace::math::log_gamma_q(1.0 / phi, y / (mu * phi)) : laplace::math::log_gamma_p(1.0 / phi, y / (mu * phi));
  }
};

// a Gaussian law with the masses p0 at 0 and p1 at 1
struct gaussian_with_points {
  double mu, sigma, p0, p1;
  double at(double y, bool before = false) const {
    const double z = (y - mu) / sigma, rest = 1.0 - p0 - p1;
    const bool zero = before ? y > 0.0 : y >= 0.0, one = before ? y > 1.0 : y >= 1.0;
    return score(rest * Phi(z) + (zero ? p0 : 0.0) + (one ? p1 : 0.0), rest * Phi(-z) + (zero ? 0.0 : p0) + (one ? 0.0 : p1));
  }
  double log_density(double y) const { return std::log(1.0 - p0 - p1) + log_phi((y - mu) / sigma) - std::log(sigma); }
};

// g is Gaussian, e is a cost, zero for some, and h has the values 0 and 1 in many rows
struct mixed_data {
  numbers x, g, e, h;
  lm::data_table table;
  mixed_data(int n, std::uint64_t seed) {
    et::rng r(seed);
    for (int i = 0; i < n; ++i) {
      const double xi = 2.0 * r.unif() - 1.0, z0 = r.norm(), z1 = 0.5 * z0 + std::sqrt(0.75) * r.norm();
      const double z2 = -0.4 * z0 + std::sqrt(0.84) * r.norm(), p = logistic(-0.8 + 0.6 * xi), u = Phi(z1);
      x.push_back(xi), g.push_back(1.0 + 0.5 * xi + 0.8 * z0);
      e.push_back(u <= p ? 0.0 : -std::exp(0.7 + 0.3 * xi) * std::log1p(-(u - p) / (1.0 - p)));
      h.push_back(z2 < -0.9 ? z2 : z2 < -0.2 ? 0.0 : z2 < 0.5 ? z2 + 0.3 : z2 < 1.1 ? 1.0 : z2 + 0.2);
    }
    table.add_column("x", numbers(x)), table.add_column("g", numbers(g));
    table.add_column("e", numbers(e)), table.add_column("h", numbers(h));
  }
};

lm::distrib_description cost() { return lm::named_distrib("gamma1").adjusted_at(0); }
lm::distrib_description two_laws() {
  return lm::copula_distrib({lm::named_distrib("gaussian1"), cost()}, lm::unstructured_correlation());
}

lm::model_description three_responses() {
  lm::model_description m;
  m.response({"g", "e", "h"},
             lm::copula_distrib({lm::named_distrib("gaussian1"), cost(),
                                 lm::named_distrib("gaussian1").adjusted_at(0).adjusted_at(1)},
                                lm::unstructured_correlation()));
  m.parameter("g.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("e.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("e.mass_at_0") = lm::intercept_term() + lm::linear_term("x");
  return m;
}

// the laws of e and h in a row
gamma_with_zero law_of_e(const lm::fitted_model& f, double x) {
  return {std::exp(coefficient(f, "e.mu", "intercept") + coefficient(f, "e.mu", "x") * x),
          std::exp(coefficient(f, "e.phi", "intercept")),
          logistic(coefficient(f, "e.mass_at_0", "intercept") + coefficient(f, "e.mass_at_0", "x") * x)};
}
gaussian_with_points law_of_h(const lm::fitted_model& f) {
  const double a = std::exp(coefficient(f, "h.mass_at_0", "intercept")), b = std::exp(coefficient(f, "h.mass_at_1", "intercept"));
  return {coefficient(f, "h.mu", "intercept"), std::exp(coefficient(f, "h.sigma", "intercept")), a / (1.0 + a + b),
          b / (1.0 + a + b)};
}

}  // namespace

TEST_CASE("fit: a copula with points of mass in two margins") {
  const mixed_data d(200, 31);
  const lm::fitted_model f = fitted_columns(three_responses(), d.table);
  const numbers r = f.correlation_table().numbers("estimate");  // (g, e), (g, h), (e, h)
  REQUIRE(r.size() == 3);
  const double a = coefficient(f, "g.mu", "intercept"), b = coefficient(f, "g.mu", "x");
  const double sigma = std::exp(coefficient(f, "g.sigma", "intercept"));
  const double given_g = (r[2] - r[0] * r[1]) / std::sqrt((1.0 - r[0] * r[0]) * (1.0 - r[1] * r[1]));
  const gaussian_with_points h = law_of_h(f);
  double sum = 0.0;
  int both = 0;
  for (std::size_t i = 0; i < d.x.size(); ++i) {
    const gamma_with_zero e = law_of_e(f, d.x[i]);
    const double zg = (d.g[i] - a - b * d.x[i]) / sigma;
    sum += log_phi(zg) - std::log(sigma);
    const bool e_point = d.e[i] == 0.0, h_point = d.h[i] == 0.0 || d.h[i] == 1.0;
    // the scores given that of g; one that is observed gives its density and moves the other
    const ends ze = moved({e_point ? -inf : e.at(d.e[i]), e.at(d.e[i])}, r[0], zg);
    const ends zh = moved({h.at(d.h[i], h_point), h.at(d.h[i])}, r[1], zg);
    const auto seen = [](double z, double before, double log_density, double rho) {
      return log_density - log_phi(before) + log_phi(z) - 0.5 * std::log1p(-rho * rho);
    };
    if (!e_point) sum += seen(ze.upper, e.at(d.e[i]), e.log_density(d.e[i]), r[0]);
    if (!h_point) sum += seen(zh.upper, h.at(d.h[i]), h.log_density(d.h[i]), r[1]);
    if (e_point && h_point) sum += std::log(two_events(ze, zh, given_g)), ++both;
    if (e_point && !h_point) { const ends m = moved(ze, given_g, zh.upper); sum += std::log(between(m.lower, m.upper)); }
    if (!e_point && h_point) { const ends m = moved(zh, given_g, ze.upper); sum += std::log(between(m.lower, m.upper)); }
    if (!e_point && !h_point)
      sum += log_phi((zh.upper - given_g * ze.upper) / std::sqrt(1.0 - given_g * given_g)) -
             0.5 * std::log1p(-given_g * given_g) - log_phi(zh.upper);
  }
  CHECK(both > 5);
  check_close("log-likelihood", f.conditional_log_likelihood(), sum, value_bound);

  // the probabilities of the points, each set over its own margin, and the means
  const lm::result_table p = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_variance()});
  for (std::size_t i = 0; i < 5; ++i) {
    const gamma_with_zero e = law_of_e(f, d.x[i]);
    check_close("e.mass_at_0", p.numbers("e.mass_at_0")[i], e.p, value_bound);
    check_close("h.mass_at_0", p.numbers("h.mass_at_0")[i], h.p0, value_bound);
    check_close("h.mass_at_1", p.numbers("h.mass_at_1")[i], h.p1, value_bound);
    check_close("mean(e)", p.numbers("mean(e)")[i], (1.0 - e.p) * e.mu, value_bound);
    check_close("mean(h)", p.numbers("mean(h)")[i], (1.0 - h.p0 - h.p1) * h.mu + h.p1, value_bound);
    check_close("variance(e)", p.numbers("variance(e)")[i], (1.0 - e.p) * e.mu * e.mu * (e.phi + e.p), value_bound);
  }
}

TEST_CASE("residuals: a copula with points of mass") {
  const mixed_data d(200, 32);
  const lm::fitted_model f = fitted_columns(three_responses(), d.table);
  const lm::result_table t = f.residual_table(lm::residual_kind::quantile, 78);
  const gaussian_with_points h = law_of_h(f);
  for (std::size_t i = 0; i < d.x.size(); ++i) {
    CAPTURE(i);
    laplace::distrib::counter_uniform_source source{78, i};
    laplace::distrib::open_unit_uniform(source);  // that of g
    const double v = laplace::distrib::open_unit_uniform(source), w = laplace::distrib::open_unit_uniform(source);
    const gamma_with_zero e = law_of_e(f, d.x[i]);
    const bool e_point = d.e[i] == 0.0, h_point = d.h[i] == 0.0 || d.h[i] == 1.0;
    check_close("e", t.numbers("residual(e)")[i], e_point ? score(v * e.p, 1.0 - v * e.p) : e.at(d.e[i]), 1e-11);
    const double lower = h.at(d.h[i], h_point), upper = h.at(d.h[i]);
    check_close("h", t.numbers("residual(h)")[i],
                h_point ? score((1.0 - w) * Phi(lower) + w * Phi(upper), (1.0 - w) * Phi(-lower) + w * Phi(-upper)) : upper, 1e-11);
    CHECK(t.text("no_joint_because")[i] == (e_point   ? "the response `e` of the row is at a point of mass"
                                            : h_point ? "the response `h` of the row is at a point of mass"
                                                      : ""));
    CHECK(std::isnan(t.numbers("joint")[i]) == (e_point || h_point));
  }
}

TEST_CASE("fit: a copula with points of mass and its correlations at zero is the fits apart") {
  const mixed_data d(200, 33);
  lm::distrib_description law = two_laws();
  law.hold("correlation", 0.0);
  const auto fit_of = [&](const lm::map_description& link) {
    lm::model_description m;
    m.response({"g", "e"}, law);
    m.parameter("e.mass_at_0").link(link) = lm::intercept_term() + lm::linear_term("x");
    return fitted_columns(m, d.table);
  };
  const auto apart = [&](const lm::map_description& link) {
    lm::model_description m;
    m.response("e", cost());
    m.parameter("mass_at_0").link(link) = lm::intercept_term() + lm::linear_term("x");
    return fitted_columns(m, d.table);
  };
  for (const lm::map_description& link : {lm::logit_map(), lm::probit_map()}) {
    CAPTURE(link.name);
    const lm::fitted_model f = fit_of(link), one = apart(link);
    for (const std::string column : {"estimate", "standard_error"}) {
      for (const std::string label : {"intercept", "x"})
        check_close("mass", coefficient(f, "e.mass_at_0", label, column), coefficient(one, "mass_at_0", label, column),
                    estimate_bound);
      check_close("phi", coefficient(f, "e.phi", "intercept", column), coefficient(one, "phi", "intercept", column), estimate_bound);
    }
    const lm::result_table p = f.fitted_value_table({lm::predicted_parameters()}), q = one.fitted_value_table({lm::predicted_parameters()});
    for (std::size_t i = 0; i < 5; ++i)
      check_close("probability", p.numbers("e.mass_at_0")[i], q.numbers("mass_at_0")[i], estimate_bound);
  }
}

// a cost seen up to 3 only: a zero, a value and a time of censoring in the same column
TEST_CASE("fit: a censored response with a point of mass in a copula") {
  const mixed_data d(200, 34);
  numbers e = d.e, event;
  for (double& v : e) event.push_back(v < 3.0 ? 1.0 : 0.0), v = std::fmin(v, 3.0);
  lm::data_table t = d.table;
  t.add_column("seen", numbers(e)), t.add_column("event", numbers(event));
  lm::model_description m;
  m.response(lm::joint_response({"g", lm::right_censored_response("seen", "event")}), two_laws());
  const lm::fitted_model f = fitted_columns(m, t);
  const double rho = f.correlation_table().numbers("estimate")[0];
  const double mu = coefficient(f, "g.mu", "intercept"), sigma = std::exp(coefficient(f, "g.sigma", "intercept"));
  const gamma_with_zero law{std::exp(coefficient(f, "seen.mu", "intercept")), std::exp(coefficient(f, "seen.phi", "intercept")),
                            logistic(coefficient(f, "seen.mass_at_0", "intercept"))};
  double sum = 0.0;
  int censored = 0;
  for (std::size_t i = 0; i < e.size(); ++i) {
    const double zg = (d.g[i] - mu) / sigma, z = law.at(e[i]);
    sum += log_phi(zg) - std::log(sigma);
    if (event[i] == 1.0 && e[i] > 0.0) {
      sum += law.log_density(e[i]) - log_phi(z) + log_phi((z - rho * zg) / std::sqrt(1.0 - rho * rho)) - 0.5 * std::log1p(-rho * rho);
      continue;
    }
    const ends s = moved(event[i] == 1.0 ? ends{-inf, z} : ends{z, inf}, rho, zg);
    sum += std::log(between(s.lower, s.upper)), censored += event[i] == 0.0;
  }
  CHECK(censored > 10);
  check_close("log-likelihood", f.conditional_log_likelihood(), sum, value_bound);
}

TEST_CASE("fit: what follows a fit of a copula with points of mass") {
  const mixed_data d(200, 35);
  const lm::fitted_model f = fitted_columns(three_responses(), d.table);
  lm::data_table grid;
  grid.add_column("x", numbers{-0.5, 0.8});
  const lm::prediction_request request{.quantities = {lm::predicted_parameters(), lm::predicted_mean()}, .standard_errors = true};
  const lm::result_table p = f.predict(grid, request);
  const lm::result_table drawn = f.simulate(grid, 4000, 5, {.effects = lm::simulated_effects::fitted});
  const gaussian_with_points h = law_of_h(f);
  const double mass = law_of_e(f, 0.8).p;
  double zeros = 0.0, ones = 0.0;
  for (std::size_t s = 0; s < 4000; ++s) {
    zeros += std::get<numbers>(drawn.columns()[3 * s + 1].values)[1] == 0.0;
    ones += std::get<numbers>(drawn.columns()[3 * s + 2].values)[1] == 1.0;
  }
  CHECK(std::fabs(zeros / 4000.0 - mass) < 5.0 * std::sqrt(mass * (1.0 - mass) / 4000.0));
  CHECK(std::fabs(ones / 4000.0 - h.p1) < 5.0 * std::sqrt(h.p1 * (1.0 - h.p1) / 4000.0));

  const std::string file = "test_fit_copula_points.fit";
  lm::save_fitted_model(f, file);
  const lm::fitted_model loaded = lm::load_fitted_model(file);
  std::remove(file.c_str());
  const lm::result_table again = loaded.predict(grid, request);
  for (const char* name : {"mean(e)", "mean(h)", "e.mass_at_0", "h.mass_at_1"}) CHECK(again.numbers(name) == p.numbers(name));
}
