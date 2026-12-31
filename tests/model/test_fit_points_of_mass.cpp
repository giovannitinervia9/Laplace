// fit() with laws that have two or more points of mass: the likelihood written by hand,
// the frequencies of the points, random effects, and what the tables say of the link.
#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

double hyper(const lm::fitted_model& f, const std::string& name, const std::string& column = "estimate") {
  const auto& t = f.hyper_table();
  return t.numbers(column)[row_of(t, {{"name", name}})];
}

double expit(double x) {
  if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
  const double e = std::exp(x);
  return e / (1.0 + e);
}

double log_sum_exp(double a, double b) {
  const double m = std::fmax(a, b);
  return m + std::log1p(std::exp(std::fmin(a, b) - m));
}

double log_mass(const numbers& u, double y, const numbers& points, bool inflated, double log_p_y,
                const numbers& p_points) {
  double m = 0.0;
  for (const double uj : u) m = std::fmax(m, uj);
  double sum_exp = std::exp(-m);
  for (const double uj : u) sum_exp += std::exp(uj - m);
  const double log_d = m + std::log(sum_exp);
  const double log_pi_law = -log_d;

  for (std::size_t j = 0; j < points.size(); ++j) {
    if (y == points[j]) {
      const double log_pi_j = u[j] - log_d;
      return inflated ? log_sum_exp(log_pi_law + log_p_y, log_pi_j) : log_pi_j;
    }
  }
  if (inflated) return log_pi_law + log_p_y;
  double sum_p = 0.0;
  for (const double pj : p_points) sum_p += pj;
  return log_pi_law + log_p_y - std::log(1.0 - sum_p);
}

double log_poisson(double y, double mu) { return y * std::log(mu) - mu - std::lgamma(y + 1.0); }

double log_gamma1(double y, double mu, double phi) {
  const double s = 1.0 / phi;
  return s * std::log(s / mu) - std::lgamma(s) + (s - 1.0) * std::log(y) - s * y / mu;
}

double log_beta(double y, double mu, double phi) {
  const double a = mu * phi, b = (1.0 - mu) * phi;
  return std::lgamma(phi) - std::lgamma(a) - std::lgamma(b) + (a - 1.0) * std::log(y) + (b - 1.0) * std::log1p(-y);
}

double draw_poisson(et::rng& r, double mean) {
  double count = 0.0;
  for (double t = -std::log(r.unif()); t < mean; t -= std::log(r.unif())) ++count;
  return count;
}

// 400 Poisson counts with points of mass at 0 and 3 (inflated or adjusted).
struct poisson_points {
  static constexpr int n = 400;
  numbers y, x;
  lm::data_table table;

  explicit poisson_points(bool inflated) {
    et::rng r(211);
    for (int i = 0; i < n; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      const double mu = std::exp(1.2 + 0.4 * xi);
      const double u1 = -1.0 + 0.8 * xi, u2 = -1.2;
      const double d = 1.0 + std::exp(u1) + std::exp(u2);
      const double pi1 = std::exp(u1) / d, pi2 = std::exp(u2) / d;
      const double v = r.unif();
      double yi = 0.0;
      if (v < pi1) {
        yi = 0.0;
      } else if (v < pi1 + pi2) {
        yi = 3.0;
      } else if (inflated) {
        yi = draw_poisson(r, mu);
      } else {
        do yi = draw_poisson(r, mu);
        while (yi == 0.0 || yi == 3.0);
      }
      x.push_back(xi);
      y.push_back(yi);
    }
    table.add_column("y", y);
    table.add_column("x", x);
  }
};

// 300 proportions from a beta law with adjusted masses at 0 and 1.
struct proportions {
  static constexpr int n = 300;
  numbers y, x;
  lm::data_table table;

  proportions() {
    et::rng r(212);
    for (int i = 0; i < n; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      const double mu = expit(0.3 + 0.6 * xi);
      const double phi = 6.0;
      const double v = r.unif();
      double yi = 0.0;
      if (v < 0.15) {
        yi = 0.0;
      } else if (v < 0.25) {
        yi = 1.0;
      } else {
        const double gx = r.gamma(mu * phi);
        const double gy = r.gamma((1.0 - mu) * phi);
        yi = gx / (gx + gy);
      }
      x.push_back(xi);
      y.push_back(yi);
    }
    table.add_column("y", y);
    table.add_column("x", x);
  }
};

// 500 gamma observations with adjusted masses at 0, 1, 2, 3, 4 and 5.
struct six_points {
  static constexpr int n = 500;
  numbers y, x;
  lm::data_table table;

  six_points() {
    et::rng r(213);
    const double phi = 0.4, s = 1.0 / phi;
    for (int i = 0; i < n; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      const double mu = std::exp(0.5 + 0.3 * xi);
      const double v = r.unif();
      double yi = 0.0;
      bool at_point = false;
      double cum = 0.0;
      for (int j = 0; j < 6; ++j) {
        cum += 0.05;
        if (v < cum) {
          yi = static_cast<double>(j);
          at_point = true;
          break;
        }
      }
      if (!at_point) yi = mu * r.gamma(s) / s;
      x.push_back(xi);
      y.push_back(yi);
    }
    table.add_column("y", y);
    table.add_column("x", x);
  }
};

// 50 groups of 8 Poisson counts with a Gaussian random intercept and inflated masses at 0 and 3.
struct grouped_counts {
  static constexpr int n_groups = 50;
  static constexpr int per_group = 8;
  numbers y, x;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  grouped_counts() {
    et::rng r(214);
    for (int k = 0; k < n_groups; ++k) {
      groups.push_back("g" + std::to_string(k));
      const double b = 0.6 * r.norm();
      for (int m = 0; m < per_group; ++m) {
        const double xi = 2.0 * r.unif() - 1.0;
        const double mu = std::exp(1.0 + 0.4 * xi + b);
        const double v = r.unif();
        double yi = 0.0;
        if (v < 0.15) {
          yi = 0.0;
        } else if (v < 0.25) {
          yi = 3.0;
        } else {
          yi = draw_poisson(r, mu);
        }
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

lm::model_description poisson_two_points_model(bool inflated) {
  lm::distrib_description law = lm::named_distrib("poisson");
  if (inflated)
    law.inflated_at(0.0).inflated_at(3.0);
  else
    law.adjusted_at(0.0).adjusted_at(3.0);
  lm::model_description m;
  m.response("y", std::move(law));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  m.parameter("mass_at_0") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  m.parameter("mass_at_3") = lm::intercept_term().role(lm::on_criterion);
  return m;
}

double poisson_neg_ll(const poisson_points& d, bool inflated, const numbers& theta) {
  const numbers points{0.0, 3.0};
  double total = 0.0;
  for (std::size_t i = 0; i < d.y.size(); ++i) {
    const double mu = std::exp(theta[0] + theta[1] * d.x[i]);
    const numbers u{theta[2] + theta[3] * d.x[i], theta[4]};
    const double lp = log_poisson(d.y[i], mu);
    const numbers p_points = inflated ? numbers{} : numbers{std::exp(log_poisson(0.0, mu)), std::exp(log_poisson(3.0, mu))};
    total -= log_mass(u, d.y[i], points, inflated, lp, p_points);
  }
  return total;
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

double point_frequency(const numbers& y, double point) {
  std::size_t hits = 0;
  for (const double yi : y)
    if (yi == point) ++hits;
  return static_cast<double>(hits) / static_cast<double>(y.size());
}

}  // namespace

TEST_CASE("fit: counts with probability added at two points") {
  const poisson_points d(true);
  const lm::fitted_model f = lm::fit(poisson_two_points_model(true), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const numbers theta{coefficient(f, "mu", "intercept"), coefficient(f, "mu", "x"),
                      coefficient(f, "mass_at_0", "intercept"), coefficient(f, "mass_at_0", "x"),
                      coefficient(f, "mass_at_3", "intercept")};
  const auto fn = [&](const numbers& t) { return poisson_neg_ll(d, true, t); };
  check_close("inflated Poisson criterion by hand", f.criterion().value, fn(theta), 1e-10);
  check_central_differences("inflated Poisson", fn, theta, theta.size(), 1e-5, 3e-4);
}

TEST_CASE("fit: counts with two points that have a probability of their own") {
  const poisson_points d(false);
  const lm::fitted_model f = lm::fit(poisson_two_points_model(false), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const numbers theta{coefficient(f, "mu", "intercept"), coefficient(f, "mu", "x"),
                      coefficient(f, "mass_at_0", "intercept"), coefficient(f, "mass_at_0", "x"),
                      coefficient(f, "mass_at_3", "intercept")};
  const auto fn = [&](const numbers& t) { return poisson_neg_ll(d, false, t); };
  check_close("adjusted Poisson criterion by hand", f.criterion().value, fn(theta), 1e-10);
  check_central_differences("adjusted Poisson", fn, theta, theta.size(), 1e-5, 3e-4);
}

TEST_CASE("fit: a proportion with zeros and ones") {
  const proportions d;
  lm::model_description m;
  m.response("y", lm::named_distrib("beta").adjusted_at(0.0).adjusted_at(1.0));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  m.parameter("phi") = lm::intercept_term().role(lm::on_criterion);
  m.parameter("mass_at_0") = lm::intercept_term().role(lm::on_criterion);
  m.parameter("mass_at_1") = lm::intercept_term().role(lm::on_criterion);

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const numbers theta{coefficient(f, "mu", "intercept"), coefficient(f, "mu", "x"),
                      coefficient(f, "phi", "intercept"), coefficient(f, "mass_at_0", "intercept"),
                      coefficient(f, "mass_at_1", "intercept")};
  const numbers points{0.0, 1.0};
  const numbers p_points{0.0, 0.0};
  const auto fn = [&](const numbers& t) {
    const double phi = std::exp(t[2]);
    const numbers u{t[3], t[4]};
    double total = 0.0;
    for (std::size_t i = 0; i < d.y.size(); ++i) {
      const double yi = d.y[i];
      const double lp = (yi == 0.0 || yi == 1.0) ? 0.0 : log_beta(yi, expit(t[0] + t[1] * d.x[i]), phi);
      total -= log_mass(u, yi, points, false, lp, p_points);
    }
    return total;
  };
  check_close("beta criterion by hand", f.criterion().value, fn(theta), 1e-10);
  check_central_differences("beta", fn, theta, theta.size(), 1e-5, 3e-4);

  const double denom = 1.0 + std::exp(theta[3]) + std::exp(theta[4]);
  check_close("frequency at 0", std::exp(theta[3]) / denom, point_frequency(d.y, 0.0), 1e-7);
  check_close("frequency at 1", std::exp(theta[4]) / denom, point_frequency(d.y, 1.0), 1e-7);
}

TEST_CASE("fit: six points of mass") {
  const six_points d;
  lm::distrib_description law = lm::named_distrib("gamma1");
  for (int j = 0; j < 6; ++j) law.adjusted_at(static_cast<double>(j));
  lm::model_description m;
  m.response("y", std::move(law));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  m.parameter("phi") = lm::intercept_term().role(lm::on_criterion);
  for (int j = 0; j < 6; ++j) m.parameter("mass_at_" + std::to_string(j)) = lm::intercept_term().role(lm::on_criterion);

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  numbers theta{coefficient(f, "mu", "intercept"), coefficient(f, "mu", "x"), coefficient(f, "phi", "intercept")};
  for (int j = 0; j < 6; ++j) theta.push_back(coefficient(f, "mass_at_" + std::to_string(j), "intercept"));
  const numbers points{0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
  const numbers p_points(6, 0.0);
  const auto fn = [&](const numbers& t) {
    const double phi = std::exp(t[2]);
    const numbers u(t.begin() + 3, t.end());
    double total = 0.0;
    for (std::size_t i = 0; i < d.y.size(); ++i) {
      const double yi = d.y[i];
      const bool at_point = std::ranges::find(points, yi) != points.end();
      const double lp = at_point ? 0.0 : log_gamma1(yi, std::exp(t[0] + t[1] * d.x[i]), phi);
      total -= log_mass(u, yi, points, false, lp, p_points);
    }
    return total;
  };
  check_close("six-point gamma criterion by hand", f.criterion().value, fn(theta), 1e-10);
  check_central_differences("six-point gamma", fn, theta, 3, 1e-5, 3e-4);

  double denom = 1.0;
  for (int j = 0; j < 6; ++j) denom += std::exp(theta[3 + static_cast<std::size_t>(j)]);
  for (int j = 0; j < 6; ++j)
    check_close("frequency at " + std::to_string(j), std::exp(theta[3 + static_cast<std::size_t>(j)]) / denom,
                point_frequency(d.y, static_cast<double>(j)), 1e-7);
}

TEST_CASE("fit: two points of mass beside random effects") {
  const grouped_counts d;
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").inflated_at(0.0).inflated_at(3.0));
  m.parameter("mu") =
      lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) + lm::random_term("g");
  m.parameter("mass_at_0") = lm::intercept_term().role(lm::on_criterion);
  m.parameter("mass_at_3") = lm::intercept_term().role(lm::on_criterion);

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const numbers u{coefficient(f, "mass_at_0", "intercept"), coefficient(f, "mass_at_3", "intercept")};
  const double sigma = hyper(f, "sd[1]");
  const lm::result_table eff = f.effect_table();
  REQUIRE(eff.row_count() == static_cast<std::size_t>(grouped_counts::n_groups));

  const numbers points{0.0, 3.0};
  const numbers no_p_points;
  double criterion_by_hand = 0.0;
  for (int k = 0; k < grouped_counts::n_groups; ++k) {
    const std::size_t begin = static_cast<std::size_t>(k * grouped_counts::per_group);
    const std::size_t end = begin + static_cast<std::size_t>(grouped_counts::per_group);
    const auto h_at = [&](double b) {
      double h = 0.5 * (b * b) / (sigma * sigma);
      for (std::size_t i = begin; i < end; ++i) {
        const double mu = std::exp(b0 + b1 * d.x[i] + b);
        h -= log_mass(u, d.y[i], points, true, log_poisson(d.y[i], mu), no_p_points);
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
  criterion_by_hand += static_cast<double>(grouped_counts::n_groups) * std::log(sigma);
  check_close("random effects Laplace criterion by hand", f.criterion().value, criterion_by_hand, 1e-6);
}

TEST_CASE("fit: the link of several points of mass is stated") {
  const poisson_points d(true);
  const lm::fitted_model f = lm::fit(poisson_two_points_model(true), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const auto has_text = [](const lm::fitted_model& fit, const std::string& needle) {
    return std::ranges::any_of(fit.lowering_decisions(), [&](const lm::lowering_decision& dec) {
      return dec.text.find(needle) != std::string::npos;
    });
  };
  CHECK(has_text(f, "the equations of `mass_at_0`, `mass_at_3` have the link `alr`"));
  const lm::model_plan plan = lm::check(poisson_two_points_model(true), d.table);
  labels links;
  for (const lm::planned_link& l : plan.links) links.push_back(l.parameter + ": " + l.link.name);
  CHECK(links == labels{"mu: log", "mass_at_0: alr", "mass_at_3: alr"});

  lm::model_description one;
  one.response("y", lm::named_distrib("poisson").inflated_at(0.0));
  one.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  one.parameter("mass_at_0") =
      lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  const lm::fitted_model f_one = lm::fit(one, d.table, tight);
  REQUIRE(f_one.certificate().state == lm::certificate_state::converged);
  CHECK_FALSE(has_text(f_one, "link `alr`"));
}

TEST_CASE("after the fit: probabilities and draws with two points of mass") {
  const poisson_points d(true);
  const lm::fitted_model f = lm::fit(poisson_two_points_model(true), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const double a0 = coefficient(f, "mass_at_0", "intercept");
  const double a1 = coefficient(f, "mass_at_0", "x");
  const double c0 = coefficient(f, "mass_at_3", "intercept");

  const lm::result_table p = f.fitted_value_table(
      {lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_probability_at_most(3.0)});
  REQUIRE(p.row_count() == d.y.size());
  for (std::size_t i = 0; i < d.y.size(); ++i) {
    const double mu = std::exp(b0 + b1 * d.x[i]);
    const double u1 = a0 + a1 * d.x[i], u2 = c0;
    const double denom = 1.0 + std::exp(u1) + std::exp(u2);
    const double pi1 = std::exp(u1) / denom, pi2 = std::exp(u2) / denom, pi_law = 1.0 / denom;
    const double poisson_cdf3 = std::exp(-mu) * (1.0 + mu + mu * mu / 2.0 + mu * mu * mu / 6.0);
    check_close("mass_at_0 row " + std::to_string(i), p.numbers("mass_at_0")[i], pi1, 1e-12);
    check_close("mass_at_3 row " + std::to_string(i), p.numbers("mass_at_3")[i], pi2, 1e-12);
    check_close("mean row " + std::to_string(i), p.numbers("mean")[i], pi_law * mu + 3.0 * pi2, 1e-12);
    check_close("probability(<=3) row " + std::to_string(i), p.numbers("probability(<=3)")[i],
                pi1 + pi2 + pi_law * poisson_cdf3, 1e-12);
  }

  constexpr int draws = 4000;
  const lm::result_table sim = f.simulate(d.table, draws, 7);
  REQUIRE(sim.columns().size() == static_cast<std::size_t>(draws));
  const numbers points{0.0, 3.0};
  const numbers no_p_points;
  for (const std::size_t row : {std::size_t{0}, std::size_t{100}, std::size_t{399}}) {
    const double mu = std::exp(b0 + b1 * d.x[row]);
    const numbers u{a0 + a1 * d.x[row], c0};
    const double p0 = std::exp(log_mass(u, 0.0, points, true, log_poisson(0.0, mu), no_p_points));
    const double p3 = std::exp(log_mass(u, 3.0, points, true, log_poisson(3.0, mu), no_p_points));
    int count0 = 0, count3 = 0;
    for (const auto& col : sim.columns()) {
      const double drawn = std::get<numbers>(col.values)[row];
      if (drawn == 0.0) ++count0;
      if (drawn == 3.0) ++count3;
    }
    const double share0 = static_cast<double>(count0) / static_cast<double>(draws);
    const double share3 = static_cast<double>(count3) / static_cast<double>(draws);
    CAPTURE(row);
    CHECK(std::fabs(share0 - p0) <= 5.0 * std::sqrt(p0 * (1.0 - p0) / static_cast<double>(draws)));
    CHECK(std::fabs(share3 - p3) <= 5.0 * std::sqrt(p3 * (1.0 - p3) / static_cast<double>(draws)));
  }
}
