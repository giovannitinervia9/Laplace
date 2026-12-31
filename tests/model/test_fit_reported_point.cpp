// After every kind of ending the criterion of a fit is the one computed again, by formulas written here, at the coefficients
// and hyperparameters that the fit reports. A search can end with a trial that it refuses, whose effects can be in another
// mode.
#ifdef LAPLACE_TEST_HAS_FORMULA
#include "recursion_equation_data.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

constexpr double point_bound = 1e-8;  // 8.2e-10, with the second derivative by differences, where it is almost 0
constexpr double slope_bound = 2e-8;  // 1.5e-9

lm::model_term one() { return lm::intercept_term().role(lm::on_criterion); }

lm::score_driven_model_term state(lm::score_driven_options o = {}) {
  o.order = "day", o.series = "g";
  return lm::score_driven_term(std::move(o));
}

lm::model_description poisson(lm::term_sum mu) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = std::move(mu);
  return m;
}

lm::model_description effect_model(int state_lags) {
  auto s = state({.state_lags = state_lags})
               .coefficient("kappa[1]", one())
               .coefficient("xi[1]", one() + lm::random_term("g"));
  if (state_lags == 2) s = std::move(s).coefficient("xi[2]", one());
  return poisson(one() + std::move(s));
}

struct effect_counts {
  numbers y, day;  // the table reads these arrays, it does not copy them
  std::vector<int> g;
  lm::data_table table;
  effect_counts(int seed, double spread) {
    et::rng r(seed);
    labels names;
    for (std::size_t s = 0; s < count_series::n_series; ++s) {
      names.push_back("s" + std::to_string(s));
      const double xi2 = std::tanh(0.3), xi1 = std::tanh(0.5 + spread * r.norm()) * (1.0 - xi2);
      double last = 0.0, before = 0.0, score = 0.0;
      for (std::size_t t = 0; t < count_series::n_steps; ++t) {
        const double now = t == 0 ? 0.0 : 0.12 * score + xi1 * last + xi2 * before;
        const double mean = std::exp(0.8 + now);
        y.push_back(fit_test::detail::poisson_draw(r, mean));
        score = y.back() - mean;
        before = last, last = now;
        day.push_back(static_cast<double>(t + 1));
        g.push_back(static_cast<int>(s));
      }
    }
    table.add_column("y", y);
    table.add_column("day", day);
    table.add_factor("g", g, names);
  }
  effect_counts(const effect_counts&) = delete;
  effect_counts& operator=(const effect_counts&) = delete;
};

// Asks to stop at the first step for which `when` is true, and keeps what it saw.
struct stopper {
  std::function<bool(const lm::fit_progress&)> when;
  bool stopped = false;
  int calls_after = 0;                                             // calls after the stop
  double criterion = std::numeric_limits<double>::quiet_NaN();     // the last value of the search over the criterion
  double coefficients = std::numeric_limits<double>::quiet_NaN();  // the last value of a search over the coefficients
  lm::fit_request operator()(const lm::fit_progress& p) {
    if (stopped) ++calls_after;
    (p.phase == lm::fit_phase::criterion_search ? criterion : coefficients) = p.value;
    if (!when(p)) return lm::fit_request::proceed;
    stopped = true;
    return lm::fit_request::stop;
  }
};

double laplace_at(const lm::fitted_model& f, const numbers& y, int state_lags, double* slope = nullptr) {
  REQUIRE(f.hyper_table().row_count() == 1);
  const double omega = coefficient(f, "mu", "intercept");
  const double kappa1 = coefficient(f, "mu.kappa[1]", "intercept");
  const double a10 = coefficient(f, "mu.xi[1]", "intercept");
  const double r2 = state_lags == 2 ? std::tanh(coefficient(f, "mu.xi[2]", "intercept")) : 0.0;
  const double sd = f.hyper_table().numbers("estimate")[0];
  const lm::result_table eff = f.effect_table();

  auto series_ll = [&](std::size_t s, double b) {
    const std::size_t first = s * count_series::n_steps;
    const double r1 = std::tanh(a10 + b);
    const double xi1 = r1 * (1.0 - r2);
    numbers st(count_series::n_steps, 0.0), sc(count_series::n_steps, 0.0);
    double ll = 0.0;
    for (std::size_t t = 0; t < count_series::n_steps; ++t) {
      const double lm = omega + st[t];
      const double mean = std::exp(lm);
      const double yt = y[first + t];
      ll += yt * lm - mean - std::lgamma(yt + 1.0);
      sc[t] = yt - mean;
      if (t + 1 < count_series::n_steps) {
        st[t + 1] = kappa1 * sc[t] + xi1 * st[t] + (t >= 1 ? r2 * st[t - 1] : 0.0);
      }
    }
    return ll;
  };

  constexpr double h = 1e-3;
  double V = 0.0;
  double max_slope = 0.0;
  for (std::size_t s = 0; s < count_series::n_series; ++s) {
    const double b = eff.numbers("estimate")[row_of(eff, {{"level", "s" + std::to_string(s)}})];
    auto obj = [&](double x) { return series_ll(s, x) - 0.5 * x * x / (sd * sd); };
    const double fm2 = obj(b - 2.0 * h), fm1 = obj(b - h), f0 = obj(b), fp1 = obj(b + h), fp2 = obj(b + 2.0 * h);
    const double d1 = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
    const double d2 = (-fm2 + 16.0 * fm1 - 30.0 * f0 + 16.0 * fp1 - fp2) / (12.0 * h * h);
    if (!(d2 < 0.0)) {
      if (slope != nullptr) *slope = std::numeric_limits<double>::quiet_NaN();
      return std::numeric_limits<double>::quiet_NaN();
    }
    max_slope = std::max(max_slope, std::fabs(d1) / std::sqrt(-d2));
    V -= f0 - std::log(sd) - 0.5 * std::log(-d2);
  }
  if (slope != nullptr) *slope = max_slope;
  return V;
}

void check_point(const std::string& label, const lm::fitted_model& f, const numbers& y, int state_lags) {
  CAPTURE(label);
  CAPTURE(f.certificate().reason);
  double slope = std::numeric_limits<double>::quiet_NaN();
  const double V = laplace_at(f, y, state_lags, &slope);
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    const std::string status =
        f.certificate().criterion_search ? f.certificate().criterion_search->status : std::string("none");
    std::printf("%-60s slope=%.3g status=%s\n", label.c_str(), slope, status.c_str());
  }
  check_close(label + ": criterion", f.criterion().value, V, point_bound);
  CAPTURE(slope);
  CHECK(slope < slope_bound);
  if (f.certificate().criterion_search) CHECK(f.certificate().criterion_search->value == f.criterion().value);
  double log_density_sum = 0.0;
  for (const double v : f.row_table().numbers("log_density")) log_density_sum += v;
  check_close(label + ": conditional log-likelihood", log_density_sum, f.conditional_log_likelihood(), 1e-12);
}

}  // namespace

TEST_CASE("fit: the reported numbers are of one point when the search converges") {
  const effect_counts d(11, 0.3);
  const lm::fitted_model f = lm::fit(effect_model(2), d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  check_point("converged", f, d.y, 2);
}

TEST_CASE("fit: the reported numbers are of one point when the iterations end" * doctest::test_suite("slow")) {
  const effect_counts d_eff(11, 0.3);
  const count_series d_cnt;
  int finite = 0;
  const auto run = [&](const std::string& sample, const numbers& y, const lm::data_table& table) {
    for (const int lags : {1, 2}) {
      const lm::model_description m = effect_model(lags);
      for (const int k : {6, 8, 10, 12}) {
        lm::fit_options opt = tight;
        opt.iteration_budget = k;
        const lm::fitted_model f = lm::fit(m, table, opt);
        if (std::isfinite(f.criterion().value)) {
          ++finite;
          check_point(sample + " lags=" + std::to_string(lags) + " budget=" + std::to_string(k), f, y, lags);
        }
      }
    }
  };
  run("effect", d_eff.y, d_eff.table);
  run("count", d_cnt.y, d_cnt.table);
  CHECK(finite >= 4);
}

TEST_CASE("fit: the reported numbers are of one point when the user stops it") {
  const count_series d;
  for (const int lags : {1, 2}) {
    const lm::model_description m = effect_model(lags);
    for (const int k : {1, 3, 5}) {
      stopper s{[k](const lm::fit_progress& p) {
        return p.phase == lm::fit_phase::criterion_search && p.iteration == k;
      }};
      const lm::fitted_model f = lm::fit(m, d.table, tight, std::ref(s));
      CAPTURE(f.certificate().reason);
      REQUIRE(f.certificate().stopped_by_request);
      check_point("stop crit lags=" + std::to_string(lags) + " k=" + std::to_string(k), f, d.y, lags);
    }

    bool reached = false;
    stopper s{[&](const lm::fit_progress& p) {
      if (p.phase == lm::fit_phase::criterion_search && p.iteration >= 3) reached = true;
      return reached && p.phase == lm::fit_phase::coefficient_search;
    }};
    const lm::fitted_model f = lm::fit(m, d.table, tight, std::ref(s));
    CAPTURE(f.certificate().reason);
    REQUIRE(f.certificate().stopped_by_request);
    check_point("stop coef lags=" + std::to_string(lags), f, d.y, lags);
  }
}

TEST_CASE("fit: the reported numbers are of one point when the search stalls" * doctest::test_suite("slow")) {
  const count_series d;
  const lm::fitted_model f = lm::fit(effect_model(1), d.table, tight);
  CAPTURE(f.certificate().reason);
  CHECK_FALSE(f.certificate().state == lm::certificate_state::converged);
  check_point("stalled", f, d.y, 1);
}
#endif
