// fit() and predict() with gamma random effects: against the negative binomial Laplace criterion, shifting the mean to
// the constant, zero variation between groups, a coupling with a Gaussian effect, and averaged prediction.
#include "coupled_effects_common.hpp"

#include <laplace/distrib/log_gamma1.hpp>
#include <laplace/math/normal.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace coupled_effects_test;

namespace {

lm::distrib_description gamma_effect() { return lm::named_distrib("gamma1").transformed(lm::log_map()); }

// 60 groups of 5 Poisson counts with a gamma multiplicative effect of mean 1 and dispersion 0.5.
struct count_data {
  static constexpr int n_groups = 60;
  static constexpr int per_group = 5;
  numbers y, x;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  explicit count_data(bool with_effect = true) {
    et::rng r(101);
    for (int k = 0; k < n_groups; ++k) {
      groups.push_back("g" + std::to_string(k));
      const double u1 = r.unif(), u2 = r.unif();
      const double u = with_effect ? -0.5 * (std::log(u1) + std::log(u2)) : 1.0;
      for (int m = 0; m < per_group; ++m) {
        const double xi = 2.0 * r.unif() - 1.0;
        const double mean = std::exp(0.7 + 0.5 * xi) * u;
        double count = 0.0;
        for (double t = -std::log(r.unif()); t < mean; t -= std::log(r.unif())) ++count;
        x.push_back(xi);
        g.push_back(k);
        y.push_back(count);
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("g", g, groups);
  }
};

lm::model_description poisson_gamma(lm::distrib_description law) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      lm::random_term("g", {.law = std::move(law)});
  return m;
}

double stirling_error(double a) {
  return std::lgamma(a) - (a - 0.5) * std::log(a) + a - 0.5 * std::log(2.0 * std::numbers::pi);
}

// Minus the logarithm of the Laplace-approximated marginal likelihood of the Poisson-gamma model.
double by_hand(const count_data& d, double b0, double b1, double phi) {
  const double s = 1.0 / phi;
  double total = 0.0;
  for (int k = 0; k < count_data::n_groups; ++k) {
    const std::size_t begin = static_cast<std::size_t>(k * count_data::per_group);
    const std::size_t end = begin + static_cast<std::size_t>(count_data::per_group);
    double sum_obs = 0.0, Y = 0.0, M = 0.0;
    for (std::size_t i = begin; i < end; ++i) {
      const double eta = b0 + b1 * d.x[i];
      sum_obs += d.y[i] * eta - std::lgamma(d.y[i] + 1.0);
      Y += d.y[i];
      M += std::exp(eta);
    }
    const double a = s + Y;
    total -= sum_obs + std::lgamma(a) - std::lgamma(s) + s * std::log(s) - a * std::log(s + M) - stirling_error(a);
  }
  return total;
}

}  // namespace

TEST_CASE("fit: Poisson counts with a gamma effect, against the negative binomial") {
  const count_data d;
  const lm::fitted_model f = lm::fit(poisson_gamma(gamma_effect()), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const double phi = hyper(f, "phi");
  check_close("criterion against negative binomial", f.criterion().value, by_hand(d, b0, b1, phi), 1e-10);

  const double step = 1e-5;
  const double g_b0 = (by_hand(d, b0 + step, b1, phi) - by_hand(d, b0 - step, b1, phi)) / (2.0 * step);
  const double g_b1 = (by_hand(d, b0, b1 + step, phi) - by_hand(d, b0, b1 - step, phi)) / (2.0 * step);
  const double log_phi = std::log(phi);
  const double g_log_phi =
      (by_hand(d, b0, b1, std::exp(log_phi + step)) - by_hand(d, b0, b1, std::exp(log_phi - step))) / (2.0 * step);
  check_close("central difference in b0", g_b0, 0.0, 3e-4);
  check_close("central difference in b1", g_b1, 0.0, 3e-4);
  check_close("central difference in log(phi)", g_log_phi, 0.0, 3e-4);

  const double s = 1.0 / phi;
  const lm::result_table eff = f.effect_table();
  REQUIRE(eff.row_count() == static_cast<std::size_t>(count_data::n_groups));
  for (int k = 0; k < count_data::n_groups; ++k) {
    const std::size_t begin = static_cast<std::size_t>(k * count_data::per_group);
    const std::size_t end = begin + static_cast<std::size_t>(count_data::per_group);
    double Y = 0.0, M = 0.0;
    for (std::size_t i = begin; i < end; ++i) {
      Y += d.y[i];
      M += std::exp(b0 + b1 * d.x[i]);
    }
    const std::size_t row = row_of(eff, {{"level", d.groups[static_cast<std::size_t>(k)]}});
    const double expected = (s + Y) / (s + M);
    check_close("effect " + d.groups[static_cast<std::size_t>(k)], std::exp(eff.numbers("estimate")[row]) / expected, 1.0,
                1e-7);
  }
}

TEST_CASE("fit: the mean of the gamma variable moves to the constant") {
  const count_data d;
  const lm::fitted_model f1 = lm::fit(poisson_gamma(gamma_effect()), d.table, tight);
  const lm::fitted_model f2 = lm::fit(poisson_gamma(gamma_effect().hold("mu", 2.0)), d.table, tight);
  REQUIRE(f1.certificate().state == lm::certificate_state::converged);
  REQUIRE(f2.certificate().state == lm::certificate_state::converged);

  check_close("criterion with mu = 2", f2.criterion().value, f1.criterion().value, 1e-9);
  check_close("phi with mu = 2", hyper(f2, "phi"), hyper(f1, "phi"), 1e-6);
  check_close("slope with mu = 2", coefficient(f2, "mu", "x"), coefficient(f1, "mu", "x"), 1e-6);
  check_close("intercept with mu = 2", coefficient(f2, "mu", "intercept"),
              coefficient(f1, "mu", "intercept") - std::log(2.0), 1e-6);

  const auto has_default_mu = [](const lm::fitted_model& f) {
    return std::ranges::any_of(f.lowering_decisions(), [](const lm::lowering_decision& dec) {
      return dec.text.find("`mu` is not given and is held at 1") != std::string::npos;
    });
  };
  CHECK(has_default_mu(f1));
  CHECK_FALSE(has_default_mu(f2));
}

TEST_CASE("fit: no variation between the groups") {
  const count_data d(false);
  const lm::fitted_model f = lm::fit(poisson_gamma(gamma_effect()), d.table, tight);
  const lm::certificate_state state = f.certificate().state;
  const double phi = hyper(f, "phi");
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
    std::printf("%-60s state=%d phi=%.3g\n", "no variation between the groups", static_cast<int>(state), phi);

  REQUIRE(state != lm::certificate_state::not_converged);
  CHECK((state == lm::certificate_state::converged || state == lm::certificate_state::boundary));
  CHECK(phi < 0.05);
}

TEST_CASE("fit: a gamma effect joined with a Gaussian one") {
  const count_data d;
  const auto build = [](std::optional<double> correlation) {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("a", gamma_effect().hold("phi", 0.5));
    u.coordinate("b", lm::named_distrib("gaussian1").hold("sigma", 0.3));
    if (correlation) {
      u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
      u.hyper("correlation") = lm::hold_value(*correlation);
    }
    m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                        u["a"] + u["b"] * lm::column("x");
    return m;
  };

  {
    const lm::fitted_model f_held = lm::fit(build(0.0), d.table, tight);
    const lm::fitted_model f_sep = lm::fit(build(std::nullopt), d.table, tight);
    REQUIRE(f_held.certificate().state == lm::certificate_state::converged);
    REQUIRE(f_sep.certificate().state == lm::certificate_state::converged);

    check_close("joined correlation 0 criterion", f_held.criterion().value, f_sep.criterion().value, 1e-10);
    for (const std::string& label : {"intercept", "x"})
      check_close("joined correlation 0 " + label, coefficient(f_held, "mu", label), coefficient(f_sep, "mu", label),
                  1e-6);
  }

  {
    const lm::fitted_model f = lm::fit(build(0.4), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const double intercept = coefficient(f, "mu", "intercept");
    const double slope = coefficient(f, "mu", "x");
    const double s = 1.0 / 0.5;
    const double sigma = 0.3;
    const double r = 0.4;
    const double pi = std::numbers::pi;
    const double one_minus_r2 = 1.0 - r * r;
    const double half_log_one_minus_r2 = 0.5 * std::log(one_minus_r2);
    const double fd_step = 1e-3;

    // Negative log joint density of a log-gamma(shape 2) effect and a Gaussian effect joined by a Gaussian coupling.
    const auto neg_log_prior = [&](double a, double b) {
      const double ea = std::exp(a);
      const double neg_log_fa = -(s * std::log(s) - std::lgamma(s) + s * (a - ea));
      const double t = 2.0 * ea;
      const double Fa = t < 1e-3 ? t * t * (0.5 - t / 3.0 + t * t / 8.0) : 1.0 - (1.0 + t) * std::exp(-t);
      const double z1 = laplace::math::Phi_inv(Fa);
      const double z2 = b / sigma;
      const double neg_log_fb = 0.5 * z2 * z2 + std::log(sigma) + 0.5 * std::log(2.0 * pi);
      const double coupling =
          half_log_one_minus_r2 + (r * r * (z1 * z1 + z2 * z2) - 2.0 * r * z1 * z2) / (2.0 * one_minus_r2);
      return coupling + neg_log_fa + neg_log_fb;
    };

    double criterion_by_hand = 0.0;
    for (int k = 0; k < count_data::n_groups; ++k) {
      const std::size_t begin = static_cast<std::size_t>(k * count_data::per_group);
      const std::size_t end = begin + static_cast<std::size_t>(count_data::per_group);

      const auto h_at = [&](double a, double b) {
        double h = neg_log_prior(a, b);
        for (std::size_t i = begin; i < end; ++i) {
          const double eta = intercept + slope * d.x[i] + a + b * d.x[i];
          h += std::exp(eta) - d.y[i] * eta + std::lgamma(d.y[i] + 1.0);
        }
        return h;
      };

      const auto eval = [&](double a, double b, double& g1, double& g2, double& h11, double& h12, double& h22) {
        const double e = fd_step;
        const double h0 = h_at(a, b);
        const double hp1 = h_at(a + e, b), hm1 = h_at(a - e, b);
        const double hp2 = h_at(a + 2.0 * e, b), hm2 = h_at(a - 2.0 * e, b);
        const double vp1 = h_at(a, b + e), vm1 = h_at(a, b - e);
        const double vp2 = h_at(a, b + 2.0 * e), vm2 = h_at(a, b - 2.0 * e);
        g1 = (-hp2 + 8.0 * hp1 - 8.0 * hm1 + hm2) / (12.0 * e);
        g2 = (-vp2 + 8.0 * vp1 - 8.0 * vm1 + vm2) / (12.0 * e);
        h11 = (-hp2 + 16.0 * hp1 - 30.0 * h0 + 16.0 * hm1 - hm2) / (12.0 * e * e);
        h22 = (-vp2 + 16.0 * vp1 - 30.0 * h0 + 16.0 * vm1 - vm2) / (12.0 * e * e);
        const auto mixed = [&](double step) {
          return (h_at(a + step, b + step) - h_at(a + step, b - step) - h_at(a - step, b + step) +
                  h_at(a - step, b - step)) /
                 (4.0 * step * step);
        };
        h12 = (4.0 * mixed(e) - mixed(2.0 * e)) / 3.0;
        return h0;
      };

      double a = 0.0, b = 0.0;
      double g1 = 0.0, g2 = 0.0, h11 = 0.0, h12 = 0.0, h22 = 0.0;
      double h = eval(a, b, g1, g2, h11, h12, h22);
      for (int iter = 0; iter < 50; ++iter) {
        if (std::hypot(g1, g2) <= 1e-11) break;
        const double det = h11 * h22 - h12 * h12;
        double d1 = g1, d2 = g2;
        if (h11 > 0.0 && det > 0.0) {
          d1 = (h22 * g1 - h12 * g2) / det;
          d2 = (-h12 * g1 + h11 * g2) / det;
        }
        if (g1 * d1 + g2 * d2 <= 0.0) {
          d1 = g1;
          d2 = g2;
        }
        double step = 1.0;
        for (int ls = 0; ls < 40; ++ls) {
          const double next_h = h_at(a - step * d1, b - step * d2);
          if (next_h <= h + 1e-13 * std::fabs(h)) break;
          step *= 0.5;
        }
        a -= step * d1;
        b -= step * d2;
        h = eval(a, b, g1, g2, h11, h12, h22);
        if (std::hypot(step * d1, step * d2) <= 1e-12 && std::hypot(g1, g2) <= 1e-9) break;
      }
      const double det_h = h11 * h22 - h12 * h12;
      REQUIRE(std::hypot(g1, g2) <= 1e-9);
      REQUIRE(det_h > 0.0);
      criterion_by_hand += h + 0.5 * std::log(det_h) - std::log(2.0 * pi);
    }

    check_close("joined correlation 0.4 Laplace criterion", criterion_by_hand, f.criterion().value, 1e-6);
  }
}

TEST_CASE("averaged gamma effects: the mean is exact") {
  const count_data d;
  const lm::fitted_model f = lm::fit(poisson_gamma(gamma_effect().hold("phi", 0.5)), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const numbers xs{-0.7, 0.2, 0.9};
  lm::data_table more;
  more.add_column("x", numbers(xs));
  more.add_factor("g", std::vector<int>{0, 0, 0}, labels{"new"});

  const lm::result_table p = f.predict(more, {.quantities = {lm::predicted_parameters()},
                                              .effects = lm::effect_reading::averaged_over_law,
                                              .standard_errors = true});
  for (std::size_t i = 0; i < xs.size(); ++i) {
    const double exact = std::exp(b0 + b1 * xs[i]);
    const double mu = p.numbers("mu")[i];
    const double se = p.numbers("mu.simulation_error")[i];
    const double se_exact = exact * std::sqrt(0.5 / 4000.0);
    CHECK(std::isfinite(se));
    CHECK(se > 0.0);
    check_close("averaged mu row " + std::to_string(i), (mu - exact) / se, 0.0, 4.5);
    const double ratio = se / se_exact;
    CAPTURE(ratio);
    CHECK(ratio >= 0.8);
    CHECK(ratio <= 1.25);
  }
}

TEST_CASE("fit: a gamma effect on the mean joined with a Gaussian effect on the dispersion") {
  // 80 groups of 10 gamma rows; the normal scores of the two effects have correlation 0.6
  et::rng r(909);
  numbers y, x;
  std::vector<int> g;
  labels groups;
  for (int k = 0; k < 80; ++k) {
    groups.push_back("g" + std::to_string(k));
    const double z1 = r.norm(), z2 = 0.6 * z1 + 0.8 * r.norm();
    const double a = laplace::distrib::log_gamma1_distrib{0.0, 0.3}.quantile(laplace::math::Phi(z1));
    const double phi = std::exp(-1.2 + 0.5 * z2);
    for (int m = 0; m < 10; ++m) {
      x.push_back(2.0 * r.unif() - 1.0), g.push_back(k);
      y.push_back(std::exp(laplace::distrib::log_gamma1_distrib{1.0 + 0.4 * x.back() + a, phi}.quantile(r.unif())));
    }
  }
  lm::data_table table;
  table.add_column("y", y), table.add_column("x", x), table.add_factor("g", g, groups);

  const auto fitted = [&](std::optional<double> correlation) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gamma1"));
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("mean", gamma_effect());
    u.coordinate("dispersion", lm::named_distrib("gaussian1"));
    u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
    if (correlation) u.hyper("correlation") = lm::hold_value(*correlation);
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u["mean"];
    m.parameter("phi") = lm::intercept_term() + u["dispersion"];
    return lm::fit(m, table, tight);
  };
  const lm::fitted_model f = fitted({});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const double correlation = hyper(f, "correlation"), found = f.criterion().value;
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
    std::printf("joined: phi %.4f, sigma %.4f, correlation %.4f, criterion %.6f\n", hyper(f, "mean.phi"),
                hyper(f, "dispersion.sigma"), correlation, found);
  CHECK(std::fabs(hyper(f, "mean.phi") - 0.3) < 0.15);
  CHECK(std::fabs(hyper(f, "dispersion.sigma") - 0.5) < 0.2);
  CHECK(std::fabs(correlation - 0.6) < 0.3);
  // the estimate is a minimum in the correlation
  check_close("held at the estimate", fitted(correlation).criterion().value, found, 1e-9);
  CHECK(fitted(correlation - 0.1).criterion().value > found);
  CHECK(fitted(correlation + 0.1).criterion().value > found);
}
