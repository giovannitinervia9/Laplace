// fit() with gamma effects in equations whose link is not the logarithm, in a shared value and in a curve: against the Laplace criterion by hand.
#include "coupled_effects_common.hpp"
#include "without_formula.hpp"

#include <laplace/distrib/log_gamma1.hpp>
#include <laplace/math/normal.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace coupled_effects_test;

namespace {

// The exponential of the effect is a gamma variable of mean 1.
lm::distrib_description gamma_effect() { return lm::named_distrib("gamma1").hold("mu", 1.0).transformed(lm::log_map()); }

double log_prior(double b, double phi) {
  const double s = 1.0 / phi;
  return s * std::log(s) - std::lgamma(s) + s * (b - std::exp(b));
}

double draw_effect(et::rng& r, double phi) {
  return laplace::distrib::log_gamma1_distrib{0.0, phi}.quantile(r.unif());
}

double expit(double x) {
  if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
  const double e = std::exp(x);
  return e / (1.0 + e);
}

double minus_log_gaussian(double y, double mu, double sigma) {
  const double z = (y - mu) / sigma;
  return 0.5 * z * z + std::log(sigma) + 0.5 * std::log(2.0 * std::numbers::pi);
}

struct level_data {
  numbers y, x;
  std::vector<int> g;
  labels groups;
  lm::data_table table;
};

template <class Response>
level_data draw(int seed, int n_groups, int per_group, double phi, const Response& response, bool with_effect = true) {
  level_data d;
  et::rng r(seed);
  for (int k = 0; k < n_groups; ++k) {
    d.groups.push_back("g" + std::to_string(k));
    const double b = with_effect ? draw_effect(r, phi) : 0.0;
    for (int m = 0; m < per_group; ++m) {
      const double xi = 2.0 * r.unif() - 1.0;
      d.x.push_back(xi);
      d.g.push_back(k);
      d.y.push_back(response(r, b, xi));
    }
  }
  d.table.add_column("y", numbers(d.y));
  d.table.add_column("x", numbers(d.x));
  d.table.add_factor("g", std::vector<int>(d.g), d.groups);
  return d;
}

template <class H>
double laplace_of_levels(const level_data& d, const lm::fitted_model& f, double phi, const H& minus_log_row,
                         bool check_modes = true) {
  const std::size_t n_groups = d.groups.size();
  std::vector<std::vector<std::size_t>> rows_of(n_groups);
  for (std::size_t i = 0; i < d.g.size(); ++i) rows_of[static_cast<std::size_t>(d.g[i])].push_back(i);

  const lm::result_table eff = f.effect_table();
  REQUIRE(eff.row_count() == n_groups);

  double total = 0.0;
  double max_diff = 0.0;
  for (std::size_t k = 0; k < n_groups; ++k) {
    const auto h_at = [&](double b) {
      double h = -log_prior(b, phi);
      for (const std::size_t i : rows_of[k]) h += minus_log_row(i, b);
      return h;
    };

    const double b_fit = eff.numbers("estimate")[row_of(eff, {{"level", d.groups[k]}})];
    double b = b_fit;
    double h0 = 0.0, h1 = 0.0, h2 = 0.0;
    const auto eval = [&](double val) {
      constexpr double e = 1e-2;
      h0 = h_at(val);
      const double hp1 = h_at(val + e), hm1 = h_at(val - e);
      const double hp2 = h_at(val + 2.0 * e), hm2 = h_at(val - 2.0 * e);
      h1 = (-hp2 + 8.0 * hp1 - 8.0 * hm1 + hm2) / (12.0 * e);
      h2 = (-hp2 + 16.0 * hp1 - 30.0 * h0 + 16.0 * hm1 - hm2) / (12.0 * e * e);
    };
    eval(b);
    for (int iter = 0; iter < 30; ++iter) {
      REQUIRE(h2 > 0.0);
      const double step = h1 / h2;
      b -= step;
      eval(b);
      if (std::fabs(step) <= 1e-10) break;
    }
    REQUIRE(h2 > 0.0);

    max_diff = std::fmax(max_diff, std::fabs(b - b_fit));
    total += h0 + 0.5 * std::log(h2) - 0.5 * std::log(2.0 * std::numbers::pi);
  }
  if (check_modes) check_close("largest effect difference", max_diff, 0.0, 1e-6);
  return total;
}

lm::model_description gaussian_gamma(lm::distrib_description law) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      lm::random_term("g", {.law = std::move(law)});
  m.parameter("sigma") = lm::intercept_term().role(lm::on_criterion);
  return m;
}

lm::model_description bernoulli_gamma(lm::distrib_description law) {
  lm::model_description m;
  m.response("y", lm::named_distrib("bernoulli"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      lm::random_term("g", {.law = std::move(law)});
  return m;
}

double curve_intercept(const lm::fitted_model& f, const std::string& param) {
  const auto& t = f.coefficient_table();
  const auto& eqs = t.text("equation");
  const auto& lbls = t.text("label");
  const std::string suffix = "." + param;
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    if (lbls[i] != "intercept") continue;
    if (eqs[i] == param || eqs[i].ends_with(suffix)) return t.numbers("estimate")[i];
  }
  std::string list;
  for (std::size_t i = 0; i < eqs.size(); ++i) list += (list.empty() ? "" : ", ") + eqs[i];
  FAIL(("no intercept for curve parameter " + param + "; equations: " + list));
  return 0.0;
}

template <class InvLink>
double averaged_exact(double eta0, double phi, const InvLink& inv_link) {
  const laplace::distrib::log_gamma1_distrib law{0.0, phi};
  constexpr double dz = 0.01;
  const double norm = dz / std::sqrt(2.0 * std::numbers::pi);
  double total = 0.0;
  for (int k = -800; k <= 800; ++k) {
    const double z = dz * static_cast<double>(k);
    const double b = law.quantile(laplace::math::Phi(z));
    total += norm * std::exp(-0.5 * z * z) * inv_link(eta0 + b);
  }
  return total;
}

}  // namespace

TEST_CASE("fit: a gamma effect with the identity link") {
  const level_data d = draw(301, 60, 6, 0.5, [](et::rng& r, double b, double x) {
    return 1.0 + 0.5 * x + b + 0.4 * r.norm();
  });
  const lm::fitted_model f = lm::fit(gaussian_gamma(gamma_effect()), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const double log_sigma = coefficient(f, "sigma", "intercept");
  const double phi = hyper(f, "phi");
  const double log_phi = std::log(phi);

  const auto crit = [&](double a0, double a1, double ls, double lp, bool check_modes) {
    const double sigma = std::exp(ls);
    return laplace_of_levels(
        d, f, std::exp(lp),
        [&](std::size_t i, double b) { return minus_log_gaussian(d.y[i], a0 + a1 * d.x[i] + b, sigma); }, check_modes);
  };

  check_close("identity link criterion by hand", f.criterion().value, crit(b0, b1, log_sigma, log_phi, true), 1e-10);

  const double step = 1e-4;
  check_close("identity diff in b0",
              (crit(b0 + step, b1, log_sigma, log_phi, false) - crit(b0 - step, b1, log_sigma, log_phi, false)) /
                  (2.0 * step),
              0.0, 1e-4);
  check_close("identity diff in b1",
              (crit(b0, b1 + step, log_sigma, log_phi, false) - crit(b0, b1 - step, log_sigma, log_phi, false)) /
                  (2.0 * step),
              0.0, 1e-4);
  check_close("identity diff in log(sigma)",
              (crit(b0, b1, log_sigma + step, log_phi, false) - crit(b0, b1, log_sigma - step, log_phi, false)) /
                  (2.0 * step),
              0.0, 1e-4);
  check_close("identity diff in log(phi)",
              (crit(b0, b1, log_sigma, log_phi + step, false) - crit(b0, b1, log_sigma, log_phi - step, false)) /
                  (2.0 * step),
              0.0, 1e-4);

  CHECK(std::fabs(phi - 0.5) < 0.25);
}

TEST_CASE("fit: a gamma effect with the logit link") {
  const level_data d = draw(302, 80, 12, 0.7, [](et::rng& r, double b, double x) {
    return r.unif() < expit(0.4 + 0.8 * x + b) ? 1.0 : 0.0;
  });
  const lm::fitted_model f = lm::fit(bernoulli_gamma(gamma_effect()), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const double phi = hyper(f, "phi");
  const double hand = laplace_of_levels(d, f, phi, [&](std::size_t i, double b) {
    const double eta = b0 + b1 * d.x[i] + b;
    return std::fmax(eta, 0.0) + std::log1p(std::exp(-std::fabs(eta))) - d.y[i] * eta;
  });
  check_close("logit link criterion by hand", f.criterion().value, hand, 1e-10);
}

TEST_CASE("fit: a gamma effect in a shared value") {
  const level_data d = draw(303, 60, 8, 0.3, [](et::rng& r, double b, double x) {
    const double v = 0.5 * x + b;
    return 1.0 + v + std::exp(-0.5 + v) * r.norm();
  });

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  const auto v = m.value("v", lm::linear_term("x").role(lm::on_criterion) + lm::random_term("g", {.law = gamma_effect()}));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + v;
  m.parameter("sigma") = lm::intercept_term().role(lm::on_criterion) + v;

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0_mu = coefficient(f, "mu", "intercept");
  const double b0_sigma = coefficient(f, "sigma", "intercept");
  const double b1 = coefficient(f, "v", "x");
  const double phi = hyper(f, "phi");
  const double hand = laplace_of_levels(d, f, phi, [&](std::size_t i, double b) {
    const double vi = b1 * d.x[i] + b;
    return minus_log_gaussian(d.y[i], b0_mu + vi, std::exp(b0_sigma + vi));
  });
  check_close("shared value criterion by hand", f.criterion().value, hand, 1e-7);
}

TEST_CASE("fit: a gamma effect in a parameter of a curve" * doctest::skip(without_formula)) {
  const level_data d = draw(304, 40, 12, 0.1, [](et::rng& r, double b, double x) {
    const double mu = (3.0 + b) / (1.0 + std::exp(-(x - 0.1) / 0.3));
    return mu + 0.1 * r.norm();
  });

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::curve_term(
      "logistic3", "x",
      {{"A", lm::intercept_term().role(lm::on_criterion) + lm::random_term("g", {.law = gamma_effect()})},
       {"xm", lm::intercept_term().role(lm::on_criterion)},
       {"s", lm::intercept_term().role(lm::on_criterion)}});
  m.parameter("sigma") = lm::intercept_term().role(lm::on_criterion);

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double a0 = curve_intercept(f, "A");
  const double xm = curve_intercept(f, "xm");
  const double s = std::exp(curve_intercept(f, "s"));
  const double sigma = std::exp(coefficient(f, "sigma", "intercept"));
  const double phi = hyper(f, "phi");
  const double hand = laplace_of_levels(d, f, phi, [&](std::size_t i, double b) {
    const double mu = (a0 + b) / (1.0 + std::exp(-(d.x[i] - xm) / s));
    return minus_log_gaussian(d.y[i], mu, sigma);
  });
  check_close("curve parameter criterion by hand", f.criterion().value, hand, 1e-10);
}

TEST_CASE("averaged gamma effects: an identity and a logit link") {
  const numbers xs{-0.7, 0.2, 0.9};
  lm::data_table more;
  more.add_column("x", numbers(xs));
  more.add_factor("g", std::vector<int>{0, 0, 0}, labels{"new"});

  const lm::prediction_request req{.quantities = {lm::predicted_parameters()},
                                   .effects = lm::effect_reading::averaged_over_law,
                                   .standard_errors = true};

  {
    const level_data d = draw(301, 60, 6, 0.5, [](et::rng& r, double b, double x) {
      return 1.0 + 0.5 * x + b + 0.4 * r.norm();
    });
    const lm::fitted_model f = lm::fit(gaussian_gamma(gamma_effect().hold("phi", 0.5)), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const double b0 = coefficient(f, "mu", "intercept");
    const double b1 = coefficient(f, "mu", "x");
    const lm::result_table p = f.predict(more, req);
    for (std::size_t i = 0; i < xs.size(); ++i) {
      const double exact = averaged_exact(b0 + b1 * xs[i], 0.5, [](double eta) { return eta; });
      const double mu = p.numbers("mu")[i];
      const double se = p.numbers("mu.simulation_error")[i];
      CHECK(std::isfinite(se));
      CHECK(se > 0.0);
      check_close("averaged identity mu row " + std::to_string(i), (mu - exact) / se, 0.0, 4.5);
    }
  }

  {
    const level_data d = draw(302, 80, 12, 0.7, [](et::rng& r, double b, double x) {
      return r.unif() < expit(0.4 + 0.8 * x + b) ? 1.0 : 0.0;
    });
    const lm::fitted_model f = lm::fit(bernoulli_gamma(gamma_effect().hold("phi", 0.7)), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const double b0 = coefficient(f, "mu", "intercept");
    const double b1 = coefficient(f, "mu", "x");
    const lm::result_table p = f.predict(more, req);
    for (std::size_t i = 0; i < xs.size(); ++i) {
      const double exact = averaged_exact(b0 + b1 * xs[i], 0.7, expit);
      const double mu = p.numbers("mu")[i];
      const double se = p.numbers("mu.simulation_error")[i];
      CHECK(std::isfinite(se));
      CHECK(se > 0.0);
      check_close("averaged logit mu row " + std::to_string(i), (mu - exact) / se, 0.0, 4.5);
    }
  }
}

TEST_CASE("simulation: new gamma effects with the identity link") {
  const level_data d = draw(301, 60, 6, 0.5, [](et::rng& r, double b, double x) {
    return 1.0 + 0.5 * x + b + 0.4 * r.norm();
  });
  const lm::fitted_model f = lm::fit(gaussian_gamma(gamma_effect().hold("phi", 0.5)), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  constexpr int n_draws = 4000;
  const lm::result_table sim = f.simulate(d.table, n_draws, 5);

  const std::vector<std::size_t> rows{0, 100, 359};
  std::vector<numbers> draws(rows.size(), numbers(static_cast<std::size_t>(n_draws), 0.0));
  for (int j = 1; j <= n_draws; ++j) {
    const auto& col = sim.numbers("draw[" + std::to_string(j) + "]");
    for (std::size_t r = 0; r < rows.size(); ++r) draws[r][static_cast<std::size_t>(j - 1)] = col[rows[r]];
  }
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const std::size_t row = rows[r];
    double mean = 0.0;
    for (const double v : draws[r]) mean += v;
    mean /= static_cast<double>(n_draws);
    double var = 0.0;
    for (const double v : draws[r]) var += (v - mean) * (v - mean);
    var /= static_cast<double>(n_draws - 1);
    const double se = std::sqrt(var / static_cast<double>(n_draws));
    const double exact = averaged_exact(b0 + b1 * d.x[row], 0.5, [](double eta) { return eta; });
    CHECK(std::isfinite(se));
    CHECK(se > 0.0);
    check_close("simulated mean row " + std::to_string(row), (mean - exact) / se, 0.0, 5.0);
  }
}

TEST_CASE("fit: no variation between the groups with the identity link") {
  const level_data d = draw(
      301, 60, 6, 0.5, [](et::rng& r, double b, double x) { return 1.0 + 0.5 * x + b + 0.4 * r.norm(); }, false);
  const lm::fitted_model f = lm::fit(gaussian_gamma(gamma_effect()), d.table, tight);
  const lm::certificate_state state = f.certificate().state;
  const double phi = hyper(f, "phi");
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
    std::printf("%-60s state=%d phi=%.3g reason=%s\n", "no variation between the groups (identity)",
                static_cast<int>(state), phi, f.certificate().reason.c_str());

  REQUIRE(state != lm::certificate_state::not_converged);
  CHECK((state == lm::certificate_state::converged || state == lm::certificate_state::boundary));
  CHECK(phi < 0.05);
}
