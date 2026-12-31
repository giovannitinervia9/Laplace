// fit() on Poisson score-driven recursions whose coefficients have explanatory variables or random effects.
#include "recursion_equation_data.hpp"

#include <laplace/model/fit_comparison.hpp>
#include <laplace/model/save_fit.hpp>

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
constexpr double criterion_bound = 1e-14;    // 0
constexpr double row_bound = 1e-14;          // 5.3e-16
constexpr double laplace_bound = 1e-11;      // 9.0e-13, with the second derivative by differences
constexpr double equivalence_bound = 1e-12;  // 7.5e-14, criteria at two searches of the same optimum
constexpr double estimate_bound = 2e-5;      // 2.0e-6, estimates of those searches: the criterion is flat there
constexpr double lrt_bound = 1e-13;          // 0

lm::model_term one() { return lm::intercept_term().role(lm::on_criterion); }
lm::model_term lin(const std::string& col) { return lm::linear_term(col).role(lm::on_criterion); }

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

bool has_column(const lm::result_table& t, const std::string& name) {
  for (const auto& c : t.columns())
    if (c.name == name) return true;
  return false;
}

double total_ll(const count_series& d, const count_recursion& rec, numbers* log_mean = nullptr) {
  numbers by_s;
  numbers lm = states(d, rec, &by_s);
  if (log_mean != nullptr) *log_mean = std::move(lm);
  return std::accumulate(by_s.begin(), by_s.end(), 0.0);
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

numbers linear_col(double a, double b, const numbers& x) {
  numbers out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) out[i] = a + b * x[i];
  return out;
}

#ifdef LAPLACE_TEST_HAS_FORMULA
void check_two_state_lag_variable(const count_series& d, int which) {
  const std::string coef = which == 1 ? "xi[1]" : "xi[2]";
  const std::string other = which == 1 ? "xi[2]" : "xi[1]";
  const lm::model_description m = poisson(
      one() + state({.state_lags = 2})
                  .coefficient("kappa[1]", one())
                  .coefficient(coef, one() + lin("w"))
                  .coefficient(other, one()));
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::size_t n = d.y.size();
  const numbers theta{
      coefficient(f, "mu", "intercept"),
      coefficient(f, "mu.kappa[1]", "intercept"),
      coefficient(f, "mu.xi[1]", "intercept"),
      coefficient(f, "mu.xi[2]", "intercept"),
      coefficient(f, "mu." + coef, "w"),
  };
  const auto make_rec = [&](const numbers& p) {
    count_recursion rec;
    rec.omega = p[0];
    rec.kappa = {numbers(n, p[1])};
    const numbers eta1 = which == 1 ? linear_col(p[2], p[4], d.w) : numbers(n, p[2]);
    const numbers eta2 = which == 2 ? linear_col(p[3], p[4], d.w) : numbers(n, p[3]);
    rec.xi = from_partial({eta1, eta2});
    return rec;
  };
  const auto eval_ll = [&](const numbers& p) { return total_ll(d, make_rec(p)); };

  const count_recursion rec = make_rec(theta);
  numbers log_mean;
  const double ll = total_ll(d, rec, &log_mean);
  check_close(coef + ": criterion", f.criterion().value, -ll, criterion_bound);
  check_derivatives(coef, theta, eval_ll);

  const lm::result_table& rows = f.row_table();
  numbers expected_mu(n);
  for (std::size_t i = 0; i < n; ++i) expected_mu[i] = std::exp(log_mean[i]);
  check_vector_close(coef + ": row mu", rows.numbers("mu"), expected_mu, row_bound);
  check_vector_close(coef + ": row mu.xi[1]", rows.numbers("mu.xi[1]"), rec.xi[0], row_bound);
  check_vector_close(coef + ": row mu.xi[2]", rows.numbers("mu.xi[2]"), rec.xi[1], row_bound);
  CHECK_FALSE(has_column(rows, "mu.kappa[1]"));

  const lm::fitted_model loaded = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  CHECK(loaded.row_table().columns() == rows.columns());
}
#endif

}  // namespace

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("fit: a variable on the first of two past states") {
  const count_series d;
  check_two_state_lag_variable(d, 1);
}

TEST_CASE("fit: a variable on the second of two past states") {
  const count_series d;
  check_two_state_lag_variable(d, 2);
}
#endif

TEST_CASE("fit: a variable on the first of two past scores") {
  const count_series d;
  const lm::model_description m = poisson(
      one() + state({.score_lags = 2})
                  .coefficient("kappa[1]", one() + lin("w"))
                  .coefficient("kappa[2]", one())
                  .coefficient("xi[1]", one()));
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::size_t n = d.y.size();
  const numbers theta{
      coefficient(f, "mu", "intercept"),
      coefficient(f, "mu.kappa[1]", "intercept"),
      coefficient(f, "mu.kappa[1]", "w"),
      coefficient(f, "mu.kappa[2]", "intercept"),
      coefficient(f, "mu.xi[1]", "intercept"),
  };
  const auto make_rec = [&](const numbers& p) {
    count_recursion rec;
    rec.omega = p[0];
    rec.kappa = {linear_col(p[1], p[2], d.w), numbers(n, p[3])};
    rec.xi = {numbers(n, std::tanh(p[4]))};
    return rec;
  };
  const auto eval_ll = [&](const numbers& p) { return total_ll(d, make_rec(p)); };

  const count_recursion rec = make_rec(theta);
  numbers log_mean;
  const double ll = total_ll(d, rec, &log_mean);
  check_close("kappa[1]: criterion", f.criterion().value, -ll, criterion_bound);
  check_derivatives("kappa[1]", theta, eval_ll);

  const lm::result_table& rows = f.row_table();
  numbers expected_mu(n);
  for (std::size_t i = 0; i < n; ++i) expected_mu[i] = std::exp(log_mean[i]);
  check_vector_close("kappa[1]: row mu", rows.numbers("mu"), expected_mu, row_bound);
  check_vector_close("kappa[1]: row mu.kappa[1]", rows.numbers("mu.kappa[1]"), rec.kappa[0], row_bound);
  CHECK_FALSE(has_column(rows, "mu.kappa[2]"));
  CHECK_FALSE(has_column(rows, "mu.xi[1]"));

  const lm::fitted_model loaded = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  CHECK(loaded.row_table().columns() == rows.columns());
}

#ifdef LAPLACE_TEST_HAS_FORMULA
namespace {

// Counts with xi[1] by series and no variable. With a larger spread of the effects some series have two modes in their
// effect, the criterion has jumps, and the search over it does not converge.
struct effect_series {
  numbers y, day;  // the table reads these arrays, it does not copy them
  std::vector<int> g;
  lm::data_table table;
  effect_series() {
    et::rng r(11);
    labels names;
    for (std::size_t s = 0; s < count_series::n_series; ++s) {
      names.push_back("s" + std::to_string(s));
      const double xi2 = std::tanh(0.3), xi1 = std::tanh(0.5 + 0.3 * r.norm()) * (1.0 - xi2);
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
  effect_series(const effect_series&) = delete;
  effect_series& operator=(const effect_series&) = delete;
};

}  // namespace

TEST_CASE("fit: a random effect on a past-state coefficient") {
  const effect_series d;
  const lm::model_description m = poisson(
      one() +
      state({.state_lags = 2})
          .coefficient("kappa[1]", one())
          .coefficient("xi[1]", one() + lm::random_term("g"))
          .coefficient("xi[2]", one()));
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  REQUIRE(f.hyper_table().row_count() == 1);

  const double omega = coefficient(f, "mu", "intercept");
  const double kappa1 = coefficient(f, "mu.kappa[1]", "intercept");
  const double a10 = coefficient(f, "mu.xi[1]", "intercept");
  const double a20 = coefficient(f, "mu.xi[2]", "intercept");
  const double sd = f.hyper_table().numbers("estimate")[0];
  const lm::result_table eff = f.effect_table();

  const double r2 = std::tanh(a20);
  auto series_ll = [&](std::size_t s, double b) {
    const std::size_t first = s * count_series::n_steps;
    const double r1 = std::tanh(a10 + b);
    const double xi1 = r1 * (1.0 - r2);
    numbers st(count_series::n_steps, 0.0), sc(count_series::n_steps, 0.0);
    double ll = 0.0;
    for (std::size_t t = 0; t < count_series::n_steps; ++t) {
      const double lm = omega + st[t];
      const double mean = std::exp(lm);
      const double yt = d.y[first + t];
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
  for (std::size_t s = 0; s < count_series::n_series; ++s) {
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
  check_close("random effect: criterion against Laplace", f.criterion().value, V, laplace_bound);
}

TEST_CASE("fit: a slope held at zero is the constant model") {
  const count_series d;
  const lm::model_description held = poisson(
      one() +
      state({.state_lags = 2})
          .coefficient("kappa[1]", one())
          .coefficient("xi[1]", one())
          .coefficient("xi[2]", one() + lm::linear_term("w").hold(0.0)));
  const lm::model_description plain = poisson(
      one() + state({.state_lags = 2})
                  .coefficient("kappa[1]", one())
                  .coefficient("xi[1]", one())
                  .coefficient("xi[2]", one()));
  const lm::fitted_model f_held = lm::fit(held, d.table, tight);
  const lm::fitted_model f_plain = lm::fit(plain, d.table, tight);
  CAPTURE(f_held.certificate().reason);
  CAPTURE(f_plain.certificate().reason);
  REQUIRE(f_held.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_plain.certificate().state == lm::certificate_state::converged);
  check_close("held slope: criterion", f_held.criterion().value, f_plain.criterion().value, equivalence_bound);
  check_vector_close("held slope: row mu", f_held.row_table().numbers("mu"), f_plain.row_table().numbers("mu"),
                     equivalence_bound);
}

TEST_CASE("fit: one predictor in place of two") {
  const count_series d;
  const lm::model_description with_formula = poisson(
      one() + state().coefficient("kappa[1]", one() + lin("w")).coefficient("xi[1]", one()) +
      lm::formula_term("a * z + b * z2", {{"a", one()}, {"b", one()}}));
  const lm::model_description linear =
      poisson(one() + lin("z") + lin("z2") + state().coefficient("kappa[1]", one() + lin("w")).coefficient("xi[1]", one()));
  const lm::fitted_model f_a = lm::fit(with_formula, d.table, tight);
  const lm::fitted_model f_b = lm::fit(linear, d.table, tight);
  CAPTURE(f_a.certificate().reason);
  CAPTURE(f_b.certificate().reason);
  REQUIRE(f_a.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_b.certificate().state == lm::certificate_state::converged);
  CHECK(f_a.plan().step == lm::recursion_step_choice::several_lags);
  CHECK(f_b.plan().step == lm::recursion_step_choice::one_lag);

  check_close("one predictor: criterion", f_a.criterion().value, f_b.criterion().value, equivalence_bound);
  for (const auto& [eq, lab] : std::vector<std::pair<std::string, std::string>>{
           {"mu.kappa[1]", "intercept"}, {"mu.kappa[1]", "w"}, {"mu.xi[1]", "intercept"}}) {
    check_close("one predictor: " + eq + " " + lab, coefficient(f_a, eq, lab), coefficient(f_b, eq, lab),
                estimate_bound);
    check_close("one predictor: se " + eq + " " + lab, coefficient(f_a, eq, lab, "standard_error"),
                coefficient(f_b, eq, lab, "standard_error"), estimate_bound);
  }
}
#endif

TEST_CASE("fit: terms inside the step") {
  const count_series d;
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  auto r = m.score_driven("f", {.order = "day", .series = "g"});
  r.level("mu").inside(lin("z")).coefficient("kappa[1]", one() + lin("w")).coefficient("xi[1]", one());
  m.parameter("mu") = one() + r["mu"];
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.plan().step == lm::recursion_step_choice::joint_levels);

  const std::size_t n = d.y.size();
  count_recursion rec;
  rec.omega = coefficient(f, "mu", "intercept");
  rec.kappa = {linear_col(coefficient(f, "mu.kappa[1]", "intercept"), coefficient(f, "mu.kappa[1]", "w"), d.w)};
  rec.xi = {numbers(n, std::tanh(coefficient(f, "mu.xi[1]", "intercept")))};
  const double bz = coefficient(f, "mu.step", "z");
  rec.inside.resize(n);
  for (std::size_t i = 0; i < n; ++i) rec.inside[i] = bz * d.z[i];
  const double ll = total_ll(d, rec);
  check_close("inside step: criterion", f.criterion().value, -ll, criterion_bound);
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("fit: likelihood ratio of a variable on a coefficient") {
  const count_series d;
  const auto check_lrt = [&](const std::string& label, const lm::model_description& small_m,
                             const lm::model_description& large_m) {
    CAPTURE(label);
    const lm::fitted_model small = lm::fit(small_m, d.table, tight);
    const lm::fitted_model large = lm::fit(large_m, d.table, tight);
    CAPTURE(small.certificate().reason);
    CAPTURE(large.certificate().reason);
    REQUIRE(small.certificate().state == lm::certificate_state::converged);
    REQUIRE(large.certificate().state == lm::certificate_state::converged);
    const lm::result_table t = lm::likelihood_ratio_test(small, large);
    REQUIRE(t.row_count() == 1);
    check_close(label + ": statistic", t.numbers("statistic")[0],
                2.0 * (small.criterion().value - large.criterion().value), lrt_bound);
    CHECK(t.text("reference")[0] == "chi-squared(1)");
  };

  check_lrt(
      "term",
      poisson(one() + state({.state_lags = 2})
                          .coefficient("kappa[1]", one())
                          .coefficient("xi[1]", one())
                          .coefficient("xi[2]", one())),
      poisson(one() + state({.state_lags = 2})
                          .coefficient("kappa[1]", one())
                          .coefficient("xi[1]", one() + lin("w"))
                          .coefficient("xi[2]", one())));

  auto declared = [&](const lm::term_sum& xi1_eq) {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    auto r = m.score_driven("f", {.order = "day", .series = "g"});
    r.level("mu")
        .level_of("mu", {1, 2})
        .coefficient("kappa[1]", one())
        .coefficient("xi[1]", xi1_eq)
        .coefficient("xi[2]", one());
    m.parameter("mu") = one() + r["mu"];
    return m;
  };
  check_lrt("declared", declared(one()), declared(one() + lin("w")));

  // an offset has no coefficient to count: a fit with one does not contain a fit without it
  const auto term_form = [&](const lm::term_sum& xi1_eq) {
    return poisson(one() + state({.state_lags = 2})
                               .coefficient("kappa[1]", one())
                               .coefficient("xi[1]", xi1_eq)
                               .coefficient("xi[2]", one()));
  };
  const lm::term_sum with_offset = one() + lin("w") + lm::offset_term("w");
  const auto check_offset = [&](const lm::model_description& small_m, const lm::model_description& large_m) {
    const lm::fitted_model small = lm::fit(small_m, d.table, tight);
    const lm::fitted_model large = lm::fit(large_m, d.table, tight);
    REQUIRE(small.certificate().state == lm::certificate_state::converged);
    REQUIRE(large.certificate().state == lm::certificate_state::converged);
    std::string said;
    try {
      (void)lm::likelihood_ratio_test(small, large);
    } catch (const lm::model_error& e) {
      said = e.what();
    }
    CAPTURE(said);
    CHECK(said.find("offset") != std::string::npos);
    CHECK(said.find("mu.xi[1]") != std::string::npos);
  };
  check_offset(term_form(one()), term_form(with_offset));
  check_offset(declared(one()), declared(with_offset));
}
#endif
