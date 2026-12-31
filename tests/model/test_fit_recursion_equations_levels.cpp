// fit() on two-level Gaussian score-driven recursions whose coefficients have equations or random effects.
#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

// Relative bounds, with the largest error measured on 1 and 4 threads.
constexpr double criterion_bound = 2e-14;  // 2.0e-15
constexpr double row_bound = 1e-14;        // 1.3e-15
constexpr double laplace_bound = 1e-10;    // 7.3e-12, with the second derivative by differences

constexpr double half_log_2pi = 0.91893853320467274178032973640562;

lm::model_term one() { return lm::intercept_term().role(lm::on_criterion); }
lm::model_term lin(const std::string& col) { return lm::linear_term(col).role(lm::on_criterion); }

struct two_level_data {
  static constexpr std::size_t n_series = 30, n_steps = 40;
  numbers y, day, w, u;
  std::vector<int> g;
  lm::data_table table;

  two_level_data() {
    et::rng r(211);
    const std::size_t n = n_series * n_steps;
    y.reserve(n), day.reserve(n), w.reserve(n), u.reserve(n), g.reserve(n);
    const double xi_mu = std::tanh(0.8);
    for (std::size_t k = 0; k < n_series; ++k) {
      const double b = 0.1 * r.norm();
      double f_mu = 0.0, f_sigma = 0.0;
      for (std::size_t t = 0; t < n_steps; ++t) {
        const double wt = 2.0 * r.unif() - 1.0;
        const double ut = 2.0 + wt;
        const double mu = 1.0 + f_mu;
        const double log_sig = -0.3 + f_sigma;
        const double sig = std::exp(log_sig);
        const double yt = mu + sig * r.norm();
        const double diff = yt - mu;
        const double u_mu = diff / (sig * sig);
        const double u_sig = (diff / sig) * (diff / sig) - 1.0;
        y.push_back(yt);
        day.push_back(static_cast<double>(t + 1));
        w.push_back(wt);
        u.push_back(ut);
        g.push_back(static_cast<int>(k));
        f_mu = (0.3 + 0.1 * wt + b) * u_mu + xi_mu * f_mu;
        f_sigma = 0.1 * u_sig + std::tanh(1.0 + 0.3 * wt) * f_sigma;
      }
    }
    labels g_labels;
    g_labels.reserve(n_series);
    for (std::size_t k = 0; k < n_series; ++k) g_labels.push_back("s" + std::to_string(k));
    table.add_column("y", y);
    table.add_column("day", day);
    table.add_column("w", w);
    table.add_column("u", u);
    table.add_factor("g", g, g_labels);
  }
  two_level_data(const two_level_data&) = delete;
  two_level_data& operator=(const two_level_data&) = delete;
};

struct two_level_recursion {
  double omega_mu = 0.0, omega_sigma = 0.0;
  numbers kappa_mu, xi_mu, kappa_mu_sigma;
  numbers kappa_sigma, xi_sigma;
};

struct two_level_eval {
  double ll = 0.0;
  numbers mu, sigma;
};

two_level_eval evaluate(const two_level_data& d, const two_level_recursion& rec) {
  const std::size_t n = d.y.size();
  two_level_eval out;
  out.mu.resize(n), out.sigma.resize(n);
  for (std::size_t s = 0; s < two_level_data::n_series; ++s) {
    const std::size_t first = s * two_level_data::n_steps;
    double f_mu = 0.0, f_sigma = 0.0;
    for (std::size_t t = 0; t < two_level_data::n_steps; ++t) {
      const std::size_t row = first + t;
      const double mu = rec.omega_mu + f_mu;
      const double log_sig = rec.omega_sigma + f_sigma;
      const double sig = std::exp(log_sig);
      out.mu[row] = mu;
      out.sigma[row] = sig;
      const double diff = d.y[row] - mu;
      const double z = diff / sig;
      out.ll += -half_log_2pi - log_sig - 0.5 * z * z;
      const double u_mu = diff / (sig * sig);
      const double u_sig = z * z - 1.0;
      double next_mu = rec.kappa_mu[row] * u_mu + rec.xi_mu[row] * f_mu;
      if (!rec.kappa_mu_sigma.empty()) next_mu += rec.kappa_mu_sigma[row] * u_sig;
      const double next_sigma = rec.kappa_sigma[row] * u_sig + rec.xi_sigma[row] * f_sigma;
      f_mu = next_mu;
      f_sigma = next_sigma;
    }
  }
  return out;
}

numbers linear_col(double a, double b, const numbers& x) {
  numbers out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) out[i] = a + b * x[i];
  return out;
}

numbers tanh_col(const numbers& eta) {
  numbers out(eta.size());
  for (std::size_t i = 0; i < eta.size(); ++i) out[i] = std::tanh(eta[i]);
  return out;
}

void check_derivatives(const std::string& label, const numbers& theta, const std::function<double(const numbers&)>& ll) {
  constexpr double h = 1e-5;
  double worst = 0.0;
  for (std::size_t j = 0; j < theta.size(); ++j) {
    numbers plus = theta, minus = theta;
    plus[j] += h, minus[j] -= h;
    const double d = std::fabs((ll(plus) - ll(minus)) / (2.0 * h));
    worst = std::max(worst, d);
    CAPTURE(label);
    CAPTURE(j);
    CAPTURE(d);
    CHECK(d < 1e-2);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("%-60s %.3g\n", (label + ": max |d ll|").c_str(), worst);
}

void check_vector_close(const std::string& what, const numbers& got, const numbers& ref, double bound) {
  REQUIRE(got.size() == ref.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) worst = std::max(worst, relative(got[i], ref[i]));
  CAPTURE(what);
  CAPTURE(worst);
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("%-60s %.3g\n", what.c_str(), worst);
  CHECK(worst <= bound);
}

lm::model_description two_level_model(const std::function<void(lm::recursion_handle&)>& say) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto r = m.score_driven("f", {.order = "day", .series = "g"});
  r.level("mu");
  r.level("sigma");
  say(r);
  m.parameter("mu") = one() + r["mu"];
  m.parameter("sigma") = one() + r["sigma"];
  return m;
}

}  // namespace

TEST_CASE("fit: two Gaussian levels with equations on kappa[1] of mu and xi[1] of sigma") {
  const two_level_data d;
  const lm::model_description m = two_level_model([](auto& r) {
    r.level("mu").coefficient("kappa[1]", one() + lin("w")).coefficient("xi[1]", one());
    r.level("sigma").coefficient("kappa[1]", one()).coefficient("xi[1]", one() + lin("w"));
  });
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::size_t n = d.y.size();
  const numbers theta{
      coefficient(f, "mu", "intercept"),
      coefficient(f, "sigma", "intercept"),
      coefficient(f, "mu.kappa[1]", "intercept"),
      coefficient(f, "mu.kappa[1]", "w"),
      coefficient(f, "mu.xi[1]", "intercept"),
      coefficient(f, "sigma.kappa[1]", "intercept"),
      coefficient(f, "sigma.xi[1]", "intercept"),
      coefficient(f, "sigma.xi[1]", "w"),
  };
  const auto make_rec = [&](const numbers& p) {
    two_level_recursion rec;
    rec.omega_mu = p[0];
    rec.omega_sigma = p[1];
    rec.kappa_mu = linear_col(p[2], p[3], d.w);
    rec.xi_mu = numbers(n, std::tanh(p[4]));
    rec.kappa_sigma = numbers(n, p[5]);
    rec.xi_sigma = tanh_col(linear_col(p[6], p[7], d.w));
    return rec;
  };
  const two_level_recursion rec = make_rec(theta);
  const two_level_eval ev = evaluate(d, rec);
  check_close("two levels: criterion", f.criterion().value, -ev.ll, criterion_bound);
  check_derivatives("two levels", theta, [&](const numbers& p) { return evaluate(d, make_rec(p)).ll; });

  const lm::result_table& rows = f.row_table();
  check_vector_close("two levels: row mu", rows.numbers("mu"), ev.mu, row_bound);
  check_vector_close("two levels: row sigma", rows.numbers("sigma"), ev.sigma, row_bound);
  check_vector_close("two levels: row mu.kappa[1]", rows.numbers("mu.kappa[1]"), rec.kappa_mu, row_bound);
  check_vector_close("two levels: row sigma.xi[1]", rows.numbers("sigma.xi[1]"), rec.xi_sigma, row_bound);
}

TEST_CASE("fit: two Gaussian levels with an equation on a cross coefficient") {
  const two_level_data d;
  const lm::model_description m = two_level_model([](auto& r) {
    r.level("mu")
        .score_of("sigma", {1})
        .coefficient("kappa[1]", one())
        .coefficient("xi[1]", one())
        .coefficient("kappa[sigma, 1]", one() + lin("w"));
    r.level("sigma").coefficient("kappa[1]", one()).coefficient("xi[1]", one());
  });
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::size_t n = d.y.size();
  const numbers theta{
      coefficient(f, "mu", "intercept"),
      coefficient(f, "sigma", "intercept"),
      coefficient(f, "mu.kappa[1]", "intercept"),
      coefficient(f, "mu.xi[1]", "intercept"),
      coefficient(f, "mu.kappa[sigma, 1]", "intercept"),
      coefficient(f, "mu.kappa[sigma, 1]", "w"),
      coefficient(f, "sigma.kappa[1]", "intercept"),
      coefficient(f, "sigma.xi[1]", "intercept"),
  };
  const auto make_rec = [&](const numbers& p) {
    two_level_recursion rec;
    rec.omega_mu = p[0];
    rec.omega_sigma = p[1];
    rec.kappa_mu = numbers(n, p[2]);
    rec.xi_mu = numbers(n, std::tanh(p[3]));
    rec.kappa_mu_sigma = linear_col(p[4], p[5], d.w);
    rec.kappa_sigma = numbers(n, p[6]);
    rec.xi_sigma = numbers(n, std::tanh(p[7]));
    return rec;
  };
  const two_level_recursion rec = make_rec(theta);
  const two_level_eval ev = evaluate(d, rec);
  check_close("cross coefficient: criterion", f.criterion().value, -ev.ll, criterion_bound);
  check_derivatives("cross coefficient", theta, [&](const numbers& p) { return evaluate(d, make_rec(p)).ll; });

  const lm::result_table& rows = f.row_table();
  check_vector_close("cross coefficient: row mu", rows.numbers("mu"), ev.mu, row_bound);
  check_vector_close("cross coefficient: row sigma", rows.numbers("sigma"), ev.sigma, row_bound);
  check_vector_close("cross coefficient: row mu.kappa[sigma, 1]", rows.numbers("mu.kappa[sigma, 1]"), rec.kappa_mu_sigma,
                     row_bound);
}

TEST_CASE("fit: two Gaussian levels with a random effect on kappa[1] of mu") {
  const two_level_data d;
  const lm::model_description m = two_level_model([](auto& r) {
    r.level("mu").coefficient("kappa[1]", one() + lm::random_term("g")).coefficient("xi[1]", one());
    r.level("sigma").coefficient("kappa[1]", one()).coefficient("xi[1]", one());
  });
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  REQUIRE(f.hyper_table().row_count() == 1);

  const double omega_mu = coefficient(f, "mu", "intercept");
  const double omega_sigma = coefficient(f, "sigma", "intercept");
  const double k_mu0 = coefficient(f, "mu.kappa[1]", "intercept");
  const double xi_mu = std::tanh(coefficient(f, "mu.xi[1]", "intercept"));
  const double k_sig = coefficient(f, "sigma.kappa[1]", "intercept");
  const double xi_sig = std::tanh(coefficient(f, "sigma.xi[1]", "intercept"));
  const double sd = f.hyper_table().numbers("estimate")[0];
  const lm::result_table eff = f.effect_table();

  auto series_ll = [&](std::size_t s, double b) {
    const std::size_t first = s * two_level_data::n_steps;
    double f_mu = 0.0, f_sigma = 0.0, ll = 0.0;
    for (std::size_t t = 0; t < two_level_data::n_steps; ++t) {
      const double mu = omega_mu + f_mu;
      const double log_sig = omega_sigma + f_sigma;
      const double sig = std::exp(log_sig);
      const double diff = d.y[first + t] - mu;
      const double z = diff / sig;
      ll += -half_log_2pi - log_sig - 0.5 * z * z;
      const double u_mu = diff / (sig * sig);
      const double u_sig = z * z - 1.0;
      f_mu = (k_mu0 + b) * u_mu + xi_mu * f_mu;
      f_sigma = k_sig * u_sig + xi_sig * f_sigma;
    }
    return ll;
  };

  constexpr double h = 1e-3;
  double V = 0.0;
  for (std::size_t s = 0; s < two_level_data::n_series; ++s) {
    double b = eff.numbers("estimate")[row_of(eff, {{"level", "s" + std::to_string(s)}})];
    auto obj = [&](double x) { return series_ll(s, x) - 0.5 * x * x / (sd * sd); };
    double d2 = 0.0;
    for (int it = 0; it < 20; ++it) {
      const double fm2 = obj(b - 2.0 * h), fm1 = obj(b - h), f0 = obj(b), fp1 = obj(b + h), fp2 = obj(b + 2.0 * h);
      const double d1 = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
      d2 = (-fm2 + 16.0 * fm1 - 30.0 * f0 + 16.0 * fp1 - fp2) / (12.0 * h * h);
      b -= d1 / d2;
      if (std::fabs(d1) < 1e-11) break;
    }
    REQUIRE(d2 < 0.0);
    V -= obj(b) - std::log(sd) - 0.5 * std::log(-d2);
  }
  check_close("two levels random effect: criterion against Laplace", f.criterion().value, V, laplace_bound);
}

TEST_CASE("fit: two Gaussian levels with xi[1] of sigma without a constant") {
  const two_level_data d;
  const lm::model_description m = two_level_model([](auto& r) {
    r.level("mu").coefficient("kappa[1]", one()).coefficient("xi[1]", one());
    r.level("sigma").coefficient("kappa[1]", one()).coefficient("xi[1]", lin("u"));
  });
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::size_t n = d.y.size();
  two_level_recursion rec;
  rec.omega_mu = coefficient(f, "mu", "intercept");
  rec.omega_sigma = coefficient(f, "sigma", "intercept");
  rec.kappa_mu = numbers(n, coefficient(f, "mu.kappa[1]", "intercept"));
  rec.xi_mu = numbers(n, std::tanh(coefficient(f, "mu.xi[1]", "intercept")));
  rec.kappa_sigma = numbers(n, coefficient(f, "sigma.kappa[1]", "intercept"));
  rec.xi_sigma = tanh_col(linear_col(0.0, coefficient(f, "sigma.xi[1]", "u"), d.u));
  const two_level_eval ev = evaluate(d, rec);
  check_close("xi[1] without constant: criterion", f.criterion().value, -ev.ll, criterion_bound);
}
