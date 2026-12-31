// fit() on Poisson score-driven recursions whose coefficient equations have no constant.
#include "recursion_equation_data.hpp"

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
constexpr double criterion_bound = 1e-14;    // 4.8e-16
constexpr double equivalence_bound = 1e-14;  // 8.0e-16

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

double total_ll(const count_series& d, const count_recursion& rec) {
  numbers by_s;
  (void)states(d, rec, &by_s);
  return std::accumulate(by_s.begin(), by_s.end(), 0.0);
}

numbers scaled(double b, const numbers& x) {
  numbers out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) out[i] = b * x[i];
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

void check_kappa_or_xi_no_const(const count_series& d, bool on_xi, int step_kind) {
  const std::string coef = on_xi ? "xi[1]" : "kappa[1]";
  const std::string label = coef + " step " + std::to_string(step_kind);
  lm::model_description m;
  if (step_kind == 0) {
    m = poisson(one() + state()
                            .coefficient("kappa[1]", on_xi ? one() : lin("u"))
                            .coefficient("xi[1]", on_xi ? lin("u") : one()));
  } else if (step_kind == 1) {
    m = poisson(one() + state({.state_lags = 2})
                            .coefficient("kappa[1]", on_xi ? one() : lin("u"))
                            .coefficient("xi[1]", on_xi ? lin("u") : one())
                            .coefficient("xi[2]", one()));
  } else {
    m.response("y", lm::named_distrib("poisson"));
    auto r = m.score_driven("f", {.order = "day", .series = "g"});
    r.level("mu")
        .inside(lin("z"))
        .coefficient("kappa[1]", on_xi ? one() : lin("u"))
        .coefficient("xi[1]", on_xi ? lin("u") : one());
    m.parameter("mu") = one() + r["mu"];
  }

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(label);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  if (step_kind == 0) CHECK(f.plan().step == lm::recursion_step_choice::one_lag);
  if (step_kind == 1) CHECK(f.plan().step == lm::recursion_step_choice::several_lags);
  if (step_kind == 2) CHECK(f.plan().step == lm::recursion_step_choice::joint_levels);

  const std::size_t n = d.y.size();
  numbers theta{
      coefficient(f, "mu", "intercept"),
      coefficient(f, "mu.kappa[1]", on_xi ? "intercept" : "u"),
      coefficient(f, "mu.xi[1]", on_xi ? "u" : "intercept"),
  };
  if (step_kind == 1) theta.push_back(coefficient(f, "mu.xi[2]", "intercept"));
  if (step_kind == 2) theta.push_back(coefficient(f, "mu.step", "z"));

  const auto eval_ll = [&](const numbers& p) {
    count_recursion rec;
    rec.omega = p[0];
    rec.kappa = {on_xi ? numbers(n, p[1]) : scaled(p[1], d.u)};
    const numbers eta1 = on_xi ? scaled(p[2], d.u) : numbers(n, p[2]);
    if (step_kind == 1) {
      rec.xi = from_partial({eta1, numbers(n, p[3])});
    } else {
      rec.xi = from_partial({eta1});
    }
    if (step_kind == 2) rec.inside = scaled(p[3], d.z);
    return total_ll(d, rec);
  };
  check_close(label + ": criterion", f.criterion().value, -eval_ll(theta), criterion_bound);
  check_derivatives(label, theta, eval_ll);
}

}  // namespace

TEST_CASE("fit: an equation without a constant") {
  const count_series d;
  check_kappa_or_xi_no_const(d, false, 0);
  check_kappa_or_xi_no_const(d, false, 1);
  check_kappa_or_xi_no_const(d, false, 2);

  check_kappa_or_xi_no_const(d, true, 0);
#ifdef LAPLACE_TEST_HAS_FORMULA
  check_kappa_or_xi_no_const(d, true, 1);
#endif
  check_kappa_or_xi_no_const(d, true, 2);

  const lm::model_description zero_start =
      poisson(one() + state().coefficient("kappa[1]", one()).coefficient("xi[1]", lin("w")));
  const lm::fitted_model f_zero = lm::fit(zero_start, d.table, tight);
  CAPTURE(f_zero.certificate().reason);
  REQUIRE(f_zero.certificate().state == lm::certificate_state::converged);

  const lm::model_description full = poisson(
      one() +
      state()
          .coefficient("kappa[1]", one())
          .coefficient("xi[1]", lm::linear_term("arm", {.coding = lm::factor_coding::full}).role(lm::on_criterion)));
  const lm::model_description ref =
      poisson(one() + state().coefficient("kappa[1]", one()).coefficient("xi[1]", one() + lin("arm")));
  const lm::fitted_model f_full = lm::fit(full, d.table, tight);
  const lm::fitted_model f_ref = lm::fit(ref, d.table, tight);
  CAPTURE(f_full.certificate().reason);
  CAPTURE(f_ref.certificate().reason);
  REQUIRE(f_full.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_ref.certificate().state == lm::certificate_state::converged);
  check_close("full factor against reference: criterion", f_full.criterion().value, f_ref.criterion().value,
              equivalence_bound);
}
