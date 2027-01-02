// fit() with one point of mass whose probability has the link probit, cauchit, cloglog or loglog:
// the likelihood written by hand, the link logit, estimates at infinity.
#include "fit_common.hpp"
#include "save_common.hpp"
#include "without_formula.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

double hyper(const lm::fitted_model& f, const std::string& name, const std::string& column = "estimate") {
  const auto& t = f.hyper_table();
  return t.numbers(column)[row_of(t, {{"name", name}})];
}

std::string state_of(const lm::fitted_model& f, const std::string& label, const std::string& equation) {
  const auto& t = f.coefficient_table();
  return t.text("state")[row_of(t, {{"equation", equation}, {"label", label}})];
}

double expit(double x) {
  if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
  const double e = std::exp(x);
  return e / (1.0 + e);
}

double probit_inverse(double e) { return 0.5 * std::erfc(-e / std::numbers::sqrt2); }

double cauchit_inverse(double e) {
  return e >= 0.0 ? 0.5 + std::atan(e) / std::numbers::pi : std::atan(-1.0 / e) / std::numbers::pi;
}

double cloglog_inverse(double e) { return -std::expm1(-std::exp(e)); }

double loglog_inverse(double e) { return std::exp(-std::exp(-e)); }

struct mass_link {
  const char* name;
  lm::map_description map;
  double (*inverse)(double);
};

std::vector<mass_link> all_mass_links() {
  return {{"logit", lm::logit_map(), expit},
          {"probit", lm::probit_map(), probit_inverse},
          {"cauchit", lm::cauchit_map(), cauchit_inverse},
          {"cloglog", lm::cloglog_map(), cloglog_inverse},
          {"loglog", lm::loglog_map(), loglog_inverse}};
}

double log_poisson(double y, double mu) { return y * std::log(mu) - mu - std::lgamma(y + 1.0); }

double log_inflated_poisson(double y, double mu, double pi) {
  if (y == 0.0) return std::log(pi + (1.0 - pi) * std::exp(-mu));
  return std::log1p(-pi) + log_poisson(y, mu);
}

double draw_poisson(et::rng& r, double mean) {
  double count = 0.0;
  for (double t = -std::log(r.unif()); t < mean; t -= std::log(r.unif())) ++count;
  return count;
}

template <class Fn>
void check_central_differences(const std::string& label, const Fn& fn, const numbers& theta, std::size_t count,
                               double step, double bound) {
  for (std::size_t j = 0; j < count; ++j) {
    numbers plus = theta, minus = theta;
    plus[j] += step;
    minus[j] -= step;
    const double diff = (fn(plus) - fn(minus)) / (2.0 * step);
    check_close(label + " diff[" + std::to_string(j) + "]", diff, 0.0, bound);
  }
}

// 400 Poisson counts inflated at 0.
struct counts_with_zeros {
  static constexpr int n = 400;
  numbers y, x;
  lm::data_table table;

  counts_with_zeros() {
    et::rng r(221);
    for (int i = 0; i < n; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      const double mu = std::exp(1.2 + 0.4 * xi);
      const double pi = expit(-0.8 + 0.9 * xi);
      const double yi = r.unif() < pi ? 0.0 : draw_poisson(r, mu);
      x.push_back(xi);
      y.push_back(yi);
    }
    table.add_column("y", y);
    table.add_column("x", x);
  }
};

// 300 gamma observations adjusted at 0.
struct amounts_with_zeros {
  static constexpr int n = 300;
  numbers y;
  lm::data_table table;

  amounts_with_zeros() {
    et::rng r(222);
    const double mu = 2.0, s = 2.5;
    for (int i = 0; i < n; ++i) {
      const double yi = r.unif() < 0.2 ? 0.0 : mu * r.gamma(s) / s;
      y.push_back(yi);
    }
    table.add_column("y", y);
  }
};

// 60 groups of 10 Poisson counts with a cloglog random intercept in the probability of zero.
struct grouped_zeros {
  static constexpr int n_groups = 60;
  static constexpr int per_group = 10;
  numbers y, x;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  grouped_zeros() {
    et::rng r(223);
    for (int k = 0; k < n_groups; ++k) {
      groups.push_back("g" + std::to_string(k));
      const double b = 0.7 * r.norm();
      const double pi = cloglog_inverse(-0.9 + b);
      for (int m = 0; m < per_group; ++m) {
        const double xi = 2.0 * r.unif() - 1.0;
        const double mu = std::exp(1.2 + 0.4 * xi);
        const double yi = r.unif() < pi ? 0.0 : draw_poisson(r, mu);
        x.push_back(xi);
        g.push_back(k);
        y.push_back(yi);
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("g", g, groups);
  }
};

}  // namespace

TEST_CASE("fit: the links of the probability of a point of mass") {
  const counts_with_zeros d;
  for (const mass_link& l : all_mass_links()) {
    CAPTURE(l.name);
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson").inflated_at(0.0));
    m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
    m.parameter("mass_at_0").link(l.map) =
        lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);

    const lm::fitted_model f = lm::fit(m, d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const numbers theta{coefficient(f, "mu", "intercept"), coefficient(f, "mu", "x"),
                        coefficient(f, "mass_at_0", "intercept"), coefficient(f, "mass_at_0", "x")};
    const auto fn = [&](const numbers& t) {
      double total = 0.0;
      for (std::size_t i = 0; i < d.y.size(); ++i) {
        const double mu = std::exp(t[0] + t[1] * d.x[i]);
        const double pi = l.inverse(t[2] + t[3] * d.x[i]);
        total -= log_inflated_poisson(d.y[i], mu, pi);
      }
      return total;
    };
    const std::string tag(l.name);
    check_close(tag + " criterion by hand", f.criterion().value, fn(theta), 1e-10);
    check_central_differences(tag, fn, theta, theta.size(), 1e-5, 3e-4);

    const lm::result_table p =
        f.fitted_value_table({lm::predicted_parameters(), lm::predicted_link_values(), lm::predicted_mean()});
    REQUIRE(p.row_count() == d.y.size());
    for (std::size_t i = 0; i < d.y.size(); ++i) {
      const double mu = std::exp(theta[0] + theta[1] * d.x[i]);
      const double eta = theta[2] + theta[3] * d.x[i];
      const double pi = l.inverse(eta);
      check_close(tag + " mass_at_0 row " + std::to_string(i), p.numbers("mass_at_0")[i], pi, 1e-12);
      if (l.map != lm::logit_map())
        check_close(tag + " link(mass_at_0) row " + std::to_string(i), p.numbers("link(mass_at_0)")[i], eta, 1e-12);
      check_close(tag + " mean row " + std::to_string(i), p.numbers("mean")[i], (1.0 - pi) * mu, 1e-12);
    }
  }
}

TEST_CASE("fit: a constant probability is the same with every link") {
  const amounts_with_zeros d;
  std::size_t zeros = 0;
  for (const double yi : d.y)
    if (yi == 0.0) ++zeros;
  const double freq = static_cast<double>(zeros) / static_cast<double>(d.y.size());
  const double freq_se = std::sqrt(freq * (1.0 - freq) / static_cast<double>(d.y.size()));

  const lm::prediction_request req{
      .quantities = {lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_predictive_quantile(0.9)},
      .standard_errors = true};
  double logit_mass_se = 0.0, logit_mean_se = 0.0, logit_q90 = 0.0;
  for (const mass_link& l : all_mass_links()) {
    CAPTURE(l.name);
    lm::model_description m;
    m.response("y", lm::named_distrib("gamma1").adjusted_at(0.0));
    m.parameter("mu") = lm::intercept_term().role(lm::on_criterion);
    m.parameter("phi") = lm::intercept_term().role(lm::on_criterion);
    m.parameter("mass_at_0").link(l.map) = lm::intercept_term().role(lm::on_criterion);

    const lm::fitted_model f = lm::fit(m, d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const std::string tag(l.name);
    check_close(tag + " constant mass_at_0", constant(f, "mass_at_0"), freq, 1e-12);
    check_close(tag + " constant mass_at_0 se", constant(f, "mass_at_0", "standard_error"), freq_se, 1e-12);

    const lm::result_table p = f.predict(d.table, req);
    if (l.map == lm::logit_map()) {
      logit_mass_se = p.numbers("mass_at_0.standard_error")[0];
      logit_mean_se = p.numbers("mean.standard_error")[0];
      logit_q90 = p.numbers("predictive_quantile(0.9)")[0];
    } else {
      check_close(tag + " predicted mass_at_0 se", p.numbers("mass_at_0.standard_error")[0], logit_mass_se, 1e-12);
      check_close(tag + " predicted mean se", p.numbers("mean.standard_error")[0], logit_mean_se, 1e-12);
      check_close(tag + " predictive_quantile(0.9)", p.numbers("predictive_quantile(0.9)")[0], logit_q90, 0.002);
    }
  }
}

TEST_CASE("fit: an equation that reads the probability of a point of mass" * doctest::skip(without_formula)) {
  const counts_with_zeros d;
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").inflated_at(0.0));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      m.parameter("mass_at_0").value();
  m.parameter("mass_at_0").link(lm::probit_map()) =
      lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const numbers theta{coefficient(f, "mu", "intercept"), coefficient(f, "mu", "x"),
                      coefficient(f, "mass_at_0", "intercept"), coefficient(f, "mass_at_0", "x")};
  const auto fn = [&](const numbers& t) {
    double total = 0.0;
    for (std::size_t i = 0; i < d.y.size(); ++i) {
      const double pi = probit_inverse(t[2] + t[3] * d.x[i]);
      const double mu = std::exp(t[0] + t[1] * d.x[i] + pi);
      total -= log_inflated_poisson(d.y[i], mu, pi);
    }
    return total;
  };
  check_close("probit read by mu criterion by hand", f.criterion().value, fn(theta), 1e-10);
  check_central_differences("probit read by mu", fn, theta, theta.size(), 1e-5, 3e-4);
}

TEST_CASE("fit: random effects in the probability of a point of mass") {
  const grouped_zeros d;
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").inflated_at(0.0));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  m.parameter("mass_at_0").link(lm::cloglog_map()) =
      lm::intercept_term().role(lm::on_criterion) + lm::random_term("g");

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const double a0 = coefficient(f, "mass_at_0", "intercept");
  const double sigma = hyper(f, "sd[1]");
  const lm::result_table eff = f.effect_table();
  REQUIRE(eff.row_count() == static_cast<std::size_t>(grouped_zeros::n_groups));

  double criterion_by_hand = 0.0;
  for (int k = 0; k < grouped_zeros::n_groups; ++k) {
    const std::size_t begin = static_cast<std::size_t>(k * grouped_zeros::per_group);
    const std::size_t end = begin + static_cast<std::size_t>(grouped_zeros::per_group);
    const auto h_at = [&](double b) {
      double h = 0.5 * (b * b) / (sigma * sigma);
      const double pi = cloglog_inverse(a0 + b);
      for (std::size_t i = begin; i < end; ++i) {
        const double mu = std::exp(b0 + b1 * d.x[i]);
        h -= log_inflated_poisson(d.y[i], mu, pi);
      }
      return h;
    };

    double b = eff.numbers("estimate")[row_of(eff, {{"level", d.groups[static_cast<std::size_t>(k)]}})];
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
      if (std::fabs(h1) <= 1e-11) break;
      REQUIRE(h2 > 0.0);
      const double step = h1 / h2;
      b -= step;
      eval(b);
      if (std::fabs(step) <= 1e-12) break;
    }
    REQUIRE(h2 > 0.0);
    criterion_by_hand += h0 + 0.5 * std::log(h2);
  }
  criterion_by_hand += static_cast<double>(grouped_zeros::n_groups) * std::log(sigma);
  check_close("random effects in mass_at_0 Laplace criterion by hand", f.criterion().value, criterion_by_hand, 1e-10);
}

TEST_CASE("fit: a level without zeros with every link") {
  et::rng r(224);
  const double mu = 2.0, s = 2.5;
  numbers y, z;
  for (int i = 0; i < 200; ++i) {
    const double zi = i < 100 ? 0.0 : 1.0;
    const double yi = (zi == 0.0 && r.unif() < 0.3) ? 0.0 : mu * r.gamma(s) / s;
    y.push_back(yi);
    z.push_back(zi);
  }
  lm::data_table table;
  table.add_column("y", std::move(y));
  table.add_column("z", std::move(z));

  lm::certificate_state logit_state{};
  double logit_criterion = 0.0;
  for (const mass_link& l : all_mass_links()) {
    CAPTURE(l.name);
    lm::model_description m;
    m.response("y", lm::named_distrib("gamma1").adjusted_at(0.0));
    m.parameter("mu") = lm::intercept_term().role(lm::on_criterion);
    m.parameter("phi") = lm::intercept_term().role(lm::on_criterion);
    m.parameter("mass_at_0").link(l.map) =
        lm::intercept_term().role(lm::on_criterion) + lm::linear_term("z").role(lm::on_criterion);

    const lm::fitted_model f = lm::fit(m, table, tight);
    if (l.map == lm::logit_map()) {
      logit_state = f.certificate().state;
      logit_criterion = f.criterion().value;
    }
    CHECK(f.certificate().state == logit_state);
    CHECK(state_of(f, "z", "mass_at_0") == "to_minus_infinity");
    check_close(std::string(l.name) + " criterion against logit", f.criterion().value, logit_criterion, 1e-10);
  }
}

TEST_CASE("saved: a fit whose point of mass has another link") {
  const counts_with_zeros d;
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").inflated_at(0.0));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  m.parameter("mass_at_0").link(lm::loglog_map()) =
      lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  save_test::check_saved(f, &d.table);
}
