// working_residuals(): against the closed-form score and information of Gaussian, Poisson, censored, vector and common
// break-point models, and the refusals.
#include "common_break_point_data.hpp"

#include <laplace/math/normal.hpp>
#include <laplace/model/working_residuals.hpp>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

using namespace common_break_point_test;

namespace {

using laplace::math::Phi;

double poisson_draw(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

double std_normal_density(double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::numbers::pi); }

}  // namespace

TEST_CASE("working residuals: the mean and the standard deviation of a Gaussian") {
  constexpr std::size_t n = 60;
  constexpr double bound = 1e-12;
  et::rng r(101);
  numbers x, y, w;
  x.reserve(n), y.reserve(n), w.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double xi = static_cast<double>(i % 12) / 12.0;
    x.push_back(xi);
    w.push_back(i % 3 == 0 ? 1.0 : (i % 3 == 1 ? 2.0 : 0.0));
    y.push_back(1.5 + 0.8 * xi + std::exp(-0.3 + 0.4 * xi) * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  t.add_column("w", w);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("sigma") = lm::intercept_term() + lm::linear_term("x");
  m.weights("w");
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const numbers& mu = f.row_table().numbers("mu");
  const numbers& sigma = f.row_table().numbers("sigma");
  const lm::result_table links = f.fitted_value_table({lm::predicted_link_values()});
  check_close("sigma default link is log", links.numbers("link(sigma)")[0], std::log(sigma[0]), bound);

  const lm::result_table wr_mu = lm::working_residuals(f, t, "mu");
  const lm::result_table wr_sigma = lm::working_residuals(f, t, "sigma");
  REQUIRE(wr_mu.row_count() == n);
  REQUIRE(wr_sigma.row_count() == n);

  for (std::size_t i = 0; i < n; ++i) {
    CHECK(wr_mu.text("information")[i] == "expected");
    CHECK(wr_sigma.text("information")[i] == "expected");
    if (w[i] == 0.0) {
      CHECK(std::isnan(wr_mu.numbers("residual")[i]));
      CHECK(wr_mu.numbers("weight")[i] == 0.0);
      CHECK(wr_mu.text("no_residual_because")[i] == "the row says nothing about the equation");
      CHECK(std::isnan(wr_sigma.numbers("residual")[i]));
      CHECK(wr_sigma.numbers("weight")[i] == 0.0);
      CHECK(wr_sigma.text("no_residual_because")[i] == "the row says nothing about the equation");
      continue;
    }
    const double e = y[i] - mu[i];
    const double s2 = sigma[i] * sigma[i];
    check_close("mu residual", wr_mu.numbers("residual")[i], e, bound);
    check_close("mu weight", wr_mu.numbers("weight")[i], w[i] / s2, bound);
    CHECK(wr_mu.text("no_residual_because")[i].empty());
    check_close("sigma residual", wr_sigma.numbers("residual")[i], (e * e / s2 - 1.0) / 2.0, bound);
    check_close("sigma weight", wr_sigma.numbers("weight")[i], 2.0 * w[i], bound);
    CHECK(wr_sigma.text("no_residual_because")[i].empty());
  }
}

TEST_CASE("working residuals: a count, with random effects") {
  constexpr std::size_t n = 120;
  constexpr int n_levels = 12;
  constexpr double bound = 1e-12;
  et::rng r(102);
  numbers b(n_levels);
  labels level_names;
  for (int g = 0; g < n_levels; ++g) {
    b[static_cast<std::size_t>(g)] = 0.4 * r.norm();
    level_names.push_back("g" + std::to_string(g));
  }
  numbers x, y;
  std::vector<int> group;
  x.reserve(n), y.reserve(n), group.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const int g = static_cast<int>(i % n_levels);
    const double xi = static_cast<double>(i % 10) / 10.0 - 0.45;
    x.push_back(xi);
    group.push_back(g);
    y.push_back(poisson_draw(r, std::exp(0.8 + 0.5 * xi + b[static_cast<std::size_t>(g)])));
  }
  y[7] = std::nan("");
  y[83] = std::nan("");

  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  t.add_factor("g", group, level_names);

  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1"});
  const lm::fitted_model f = lm::fit(m, t, {.missing = lm::missing_rule::drop_rows});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table wr = lm::working_residuals(f, t, "mu");
  REQUIRE(wr.row_count() == n);
  const numbers& mu = f.row_table().numbers("mu");  // of the rows in the fit
  REQUIRE(mu.size() == n - 2);

  std::size_t k = 0;
  for (std::size_t i = 0; i < n; ++i) {
    CHECK(wr.text("information")[i] == "expected");
    if (i == 7 || i == 83) {
      CHECK(std::isnan(wr.numbers("residual")[i]));
      CHECK(std::isnan(wr.numbers("weight")[i]));
      CHECK(wr.text("no_residual_because")[i] == "the row is not in the fit");
      continue;
    }
    check_close("poisson residual", wr.numbers("residual")[i], (y[i] - mu[k]) / mu[k], bound);
    check_close("poisson weight", wr.numbers("weight")[i], mu[k], bound);
    ++k;
    CHECK(wr.text("no_residual_because")[i].empty());
  }
}

TEST_CASE("working residuals: right-censored rows") {
  constexpr std::size_t n = 60;
  constexpr double bound = 1e-10;
  et::rng r(103);
  numbers x, y, event;
  x.reserve(n), y.reserve(n), event.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double xi = static_cast<double>(i % 12) / 12.0;
    x.push_back(xi);
    y.push_back(2.0 + xi + r.norm());
    event.push_back(i % 5 == 0 ? 0.0 : 1.0);
  }
  y[0] = 2.0 + x[0] - 0.35;  // censored row with z near -0.35, where observed curvature in log(sigma) is negative

  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  t.add_column("event", event);

  lm::model_description m;
  m.response(lm::right_censored_response("y", "event"), lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table wr_mu = lm::working_residuals(f, t, "mu");
  const lm::result_table wr_sigma = lm::working_residuals(f, t, "sigma");
  REQUIRE(wr_mu.row_count() == n);
  REQUIRE(wr_sigma.row_count() == n);
  const numbers& mu = f.row_table().numbers("mu");
  const numbers& sigma = f.row_table().numbers("sigma");

  int negative_sigma_w = 0;
  for (std::size_t i = 0; i < n; ++i) {
    CHECK(wr_mu.text("information")[i] == "observed");
    CHECK(wr_sigma.text("information")[i] == "observed");
    const double z = (y[i] - mu[i]) / sigma[i];
    double s_mu = 0.0, w_mu = 0.0, s_sig = 0.0, w_sig = 0.0;
    if (event[i] == 1.0) {
      s_mu = z / sigma[i];
      w_mu = 1.0 / (sigma[i] * sigma[i]);
      s_sig = z * z - 1.0;
      w_sig = 2.0 * z * z;
    } else {
      const double h = std_normal_density(z) / Phi(-z);
      s_mu = h / sigma[i];
      w_mu = h * (h - z) / (sigma[i] * sigma[i]);
      s_sig = h * z;
      w_sig = h * z + h * (h - z) * z * z;
      if (z > -0.6 && z < -0.1 && w_sig < 0.0) ++negative_sigma_w;
    }

    const auto check_row = [&](const std::string& label, const lm::result_table& wr, double s, double w) {
      check_close(label + " weight", wr.numbers("weight")[i], w, bound);
      if (w > 0.0) {
        check_close(label + " residual", wr.numbers("residual")[i], s / w, bound);
        CHECK(wr.text("no_residual_because")[i].empty());
      } else {
        CHECK(std::isnan(wr.numbers("residual")[i]));
        CHECK(wr.text("no_residual_because")[i] == "the observed information of the row is not positive");
      }
    };
    check_row("mu", wr_mu, s_mu, w_mu);
    check_row("sigma", wr_sigma, s_sig, w_sig);
  }
  REQUIRE(negative_sigma_w >= 1);
}

TEST_CASE("working residuals: a vector response") {
  constexpr std::size_t n = 60;
  constexpr double bound = 1e-12;
  et::rng r(104);
  numbers x, y1, y2;
  x.reserve(n), y1.reserve(n), y2.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double xi = static_cast<double>(i % 12) / 12.0;
    const double z1 = r.norm(), z2 = r.norm();
    x.push_back(xi);
    y1.push_back(1.0 + 0.7 * xi + 1.1 * z1);
    y2.push_back(-0.4 - 0.5 * xi + 0.9 * (0.6 * z1 + 0.8 * z2));
  }
  lm::data_table t;
  t.add_column("x", x);
  t.add_column("y1", y1);
  t.add_column("y2", y2);

  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}), lm::mvgaussian_distrib());
  m.parameter("y1.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("y2.mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table fv = f.fitted_value_table({lm::predicted_variance()});
  const double v1 = fv.numbers("variance(y1)")[0];
  const double v2 = fv.numbers("variance(y2)")[0];
  const double rho = f.correlation_table().numbers("estimate")[0];
  const double denom = 1.0 - rho * rho;
  const double p00 = 1.0 / (v1 * denom);
  const double p11 = 1.0 / (v2 * denom);
  const double p01 = -rho / (std::sqrt(v1 * v2) * denom);

  const numbers& mu1 = f.row_table().numbers("y1.mu");
  const numbers& mu2 = f.row_table().numbers("y2.mu");
  const lm::result_table wr1 = lm::working_residuals(f, t, "y1.mu");
  const lm::result_table wr2 = lm::working_residuals(f, t, "y2.mu");
  REQUIRE(wr1.row_count() == n);
  REQUIRE(wr2.row_count() == n);

  for (std::size_t i = 0; i < n; ++i) {
    const double e1 = y1[i] - mu1[i];
    const double e2 = y2[i] - mu2[i];
    CHECK(wr1.text("information")[i] == "expected");
    CHECK(wr2.text("information")[i] == "expected");
    check_close("y1.mu residual", wr1.numbers("residual")[i], (p00 * e1 + p01 * e2) / p00, bound);
    check_close("y1.mu weight", wr1.numbers("weight")[i], p00, bound);
    CHECK(wr1.text("no_residual_because")[i].empty());
    check_close("y2.mu residual", wr2.numbers("residual")[i], (p01 * e1 + p11 * e2) / p11, bound);
    check_close("y2.mu weight", wr2.numbers("weight")[i], p11, bound);
    CHECK(wr2.text("no_residual_because")[i].empty());
  }
}

TEST_CASE("working residuals: a place common to all the rows") {
  constexpr double bound = 1e-12;
  slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change)), d.table, likelihood_options());
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table wr = lm::working_residuals(f, d.table, "mu");
  REQUIRE(wr.row_count() == d.y.size());
  const numbers& mu = f.row_table().numbers("mu");
  const numbers& sigma = f.row_table().numbers("sigma");

  for (std::size_t i = 0; i < d.y.size(); ++i) {
    CHECK(wr.text("information")[i] == "expected");
    check_close("jump mu residual", wr.numbers("residual")[i], d.y[i] - mu[i], bound);
    check_close("jump mu weight", wr.numbers("weight")[i], 1.0 / (sigma[i] * sigma[i]), bound);
    CHECK(wr.text("no_residual_because")[i].empty());
  }

  CHECK(error_of([&] { (void)lm::working_residuals(f, d.table, "mu.change[1]"); }).code() == code::not_applicable);
}

TEST_CASE("working residuals: what is refused") {
  et::rng r(106);
  numbers x, y;
  for (int i = 0; i < 40; ++i) {
    const double xi = static_cast<double>(i % 10) / 10.0;
    x.push_back(xi);
    y.push_back(1.0 + 0.5 * xi + 0.4 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  CHECK(error_of([&] { (void)lm::working_residuals(f, t, "no_such_equation"); }).code() == code::unknown_name);

  numbers y_changed = y;
  y_changed[0] += 1.0;
  lm::data_table other;
  other.add_column("y", y_changed);
  other.add_column("x", x);
  CHECK(error_of([&] { (void)lm::working_residuals(f, other, "mu"); }).code() == code::not_applicable);

  numbers count;
  std::vector<int> level;
  for (int i = 0; i < 60; ++i) {
    level.push_back(i / 5);
    count.push_back(std::floor((i / 5 % 2 ? 9.0 : 2.0) + 3.0 * r.unif()));
  }
  lm::data_table lc_data;
  lc_data.add_column("y", count);
  lc_data.add_factor("g", level, {"a", "b", "c", "d", "e", "f", "h", "i", "j", "k", "l", "m"});
  lm::model_description classes;
  classes.response("y", lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
  classes.parameter("mu").per_component() = lm::intercept_term();
  const lm::fitted_model lc_fit = lm::fit(
      classes, lc_data, {.starts = {{"mu[1]", "intercept", "intercept", 1.0}, {"mu[2]", "intercept", "intercept", 2.3}}});
  REQUIRE(lc_fit.certificate().state == lm::certificate_state::converged);
  CHECK(error_of([&] { (void)lm::working_residuals(lc_fit, lc_data, "mu[1]"); }).code() == code::not_applicable);

  numbers series_y, time;
  int state = 0;
  for (int i = 0; i < 200; ++i) {
    if (r.unif() < (state == 0 ? 0.1 : 0.3)) state = 1 - state;
    series_y.push_back(poisson_draw(r, state == 0 ? 1.0 : 7.0));
    time.push_back(static_cast<double>(i));
  }
  lm::data_table hmm_data;
  hmm_data.add_column("y", series_y);
  hmm_data.add_column("time", time);
  lm::model_description hidden;
  hidden.response("y", lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
  hidden.parameter("mu").per_component() = lm::intercept_term();
  const lm::fitted_model hmm_fit = lm::fit(
      hidden, hmm_data, {.starts = {{"mu[1]", "intercept", "intercept", 0.0}, {"mu[2]", "intercept", "intercept", 2.0}}});
  REQUIRE(hmm_fit.certificate().state == lm::certificate_state::converged);
  CHECK(error_of([&] { (void)lm::working_residuals(hmm_fit, hmm_data, "mu[1]"); }).code() == code::not_applicable);
}
