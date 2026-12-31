// fit() with adaptive_quadrature: against lme4 for Bernoulli and Poisson models, exactness for a Gaussian response,
// non-Gaussian effect laws, counts with a gamma effect against the negative binomial, too few points, model comparison,
// and after-fit operations.
#include "fit_common.hpp"
#include "save_common.hpp"

#include <laplace/model/fit_comparison.hpp>
#include <laplace/model/profile.hpp>
#include <laplace/model/save_fit.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

struct count_data {
  static constexpr int n_groups = 30;
  static constexpr int per_group = 4;
  static constexpr int n_rows = n_groups * per_group;

  numbers x{
      -0.84, 1.38,  -1.26, 0.07,  1.71,  -0.6,  -0.47, -0.64, -0.29, 0.14,
      1.23,  -0.8,  -1.08, -0.16, -1.07, -0.14, -0.6,  -2.18, 0.24,  -0.26,
      0.9,   0.94,  1.47,  0.71,  0.82,  -0.29, 1.42,  1.5,   -0.66, -0.85,
      0.32,  1.11,  2.22,  1.22,  1.48,  0.95,  -1.01, -2,    -1.76, -0.14,
      1.55,  -0.8,  -0.07, 1.9,   -0.46, 0.56,  -0.89, -0.46, -0.72, -0.07,
      1.46,  0.19,  1.02,  -0.59, -0.11, -0.92, 0.75,  -0.11, -0.06, 0.23,
      -1.14, 0.85,  -0.58, 0.5,   -0.76, -0.34, -2.1,  -0.3,  -1.27, -0.28,
      -0.2,  -0.23, 0.35,  0.03,  0.41,  -0.16, 0.97,  0.12,  0.19,  -0.56,
      0.5,   -1.74, 0.98,  -0.02, 0.68,  -0.71, 2.39,  -0.47, -0.08, -0.52,
      0.93,  -1.06, 0.56,  0.9,   0.99,  0.38,  -0.35, -0.54, -0.18, -0.06,
      -2,    1.14,  0.68,  0.21,  -0.06, 0.89,  -0.23, -1.97, -0.75, 1.28,
      -0.95, 1.62,  2.6,   0.14,  -1.35, 0.8,   -1.55, 0.46,  0.05,  -0.2};
  numbers yb{
      0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1,
      1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0,
      1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1,
      1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1,
      1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0,
      0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1};
  numbers yp{
      5, 6, 3, 2, 7, 1, 1, 3, 1, 0, 0, 0,  0, 0, 1, 1, 3, 2, 5, 2,
      3, 3, 3, 1, 4, 0, 1, 0, 1, 0, 4, 10, 0, 0, 0, 0, 0, 0, 0, 0,
      7, 0, 6, 11, 0, 2, 0, 0, 0, 2, 3, 2,  4, 2, 0, 1, 3, 2, 4, 4,
      1, 0, 1, 4,  1, 1, 2, 2, 0, 0, 0, 0,  3, 4, 2, 2, 1, 4, 2, 1,
      0, 0, 1, 1,  2, 0, 3, 1, 3, 10, 6, 4, 2, 3, 6, 1, 1, 0, 0, 1,
      0, 2, 2, 1,  1, 1, 1, 1, 3, 4,  1, 2, 0, 0, 0, 1, 0, 1, 0, 0};
  std::vector<int> g, row;
  labels groups, rows;
  lm::data_table table;

  count_data() {
    for (int k = 0; k < n_groups; ++k) groups.push_back("g" + std::to_string(k));
    for (int i = 0; i < n_rows; ++i) {
      g.push_back(i / per_group);
      row.push_back(i);
      rows.push_back("r" + std::to_string(i));
    }
    table.add_column("x", x);
    table.add_column("yb", yb);
    table.add_column("yp", yp);
    table.add_factor("g", g, groups);
    table.add_factor("row", row, rows);
  }
  count_data(const count_data&) = delete;
  count_data& operator=(const count_data&) = delete;
};

lm::model_description with_effect(const std::string& response, const std::string& law,
                                  std::optional<lm::distrib_description> effect_law = std::nullopt) {
  lm::model_description m;
  m.response(response, lm::named_distrib(law));
  lm::random_term_options opts{};
  if (effect_law) opts.law = std::move(*effect_law);
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      lm::random_term("g", std::move(opts));
  return m;
}

lm::fit_options quad_options(int points) {
  return {.integral = lm::adaptive_quadrature{.points = points}, .inner_tolerance = 1e-12, .outer_tolerance = 1e-9};
}

double hyper(const lm::fitted_model& f, const std::string& name, const std::string& column = "estimate") {
  const auto& t = f.hyper_table();
  return t.numbers(column)[row_of(t, {{"name", name}})];
}

bool has_event(const lm::fitted_model& f, const std::string& name) {
  return std::ranges::any_of(f.certificate().events, [&](const lm::certificate_event& e) { return e.name == name; });
}

double poisson_saturated_loglik(const numbers& y) {
  double total = 0.0;
  for (const double v : y) {
    if (v > 0.0) total += v * std::log(v) - v - std::lgamma(v + 1.0);
  }
  return total;
}

}  // namespace

TEST_CASE("fit quadrature: against lme4") {
  const count_data d;
  const double pois_const = poisson_saturated_loglik(d.yp);

  struct reference {
    std::string response, law;
    int k;
    double intercept, slope, sd, loglik;
  };
  const reference cases[] = {
      {"yb", "bernoulli", 9, -0.0679128976, 1.1136982346, 1.3873088309, -72.6553971919},
      {"yb", "bernoulli", 15, -0.0679086931, 1.1136964118, 1.3873031621, -72.6554008443},
      {"yb", "bernoulli", 25, -0.0679087057, 1.1136963592, 1.3873031164, -72.6554008150},
      {"yp", "poisson", 9, 0.1778412198, 0.4414691602, 0.8986702472, -88.3160407081 + pois_const},
      {"yp", "poisson", 15, 0.1778370289, 0.4414693316, 0.8986805796, -88.3159108294 + pois_const},
      {"yp", "poisson", 25, 0.1778371512, 0.4414693267, 0.8986802100, -88.3159118185 + pois_const},
  };

  for (const reference& ref : cases) {
    const std::string tag = ref.law + " K=" + std::to_string(ref.k);
    CAPTURE(tag);
    const lm::fitted_model f = lm::fit(with_effect(ref.response, ref.law), d.table, quad_options(ref.k));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    CHECK(f.log_likelihood().kind == lm::likelihood_kind::marginal_numerical);
    CHECK(f.plan().options.integral_points == ref.k);
    REQUIRE(f.certificate().integral.has_value());
    CHECK(f.certificate().integral->points == ref.k);
    CHECK(f.certificate().integral->check_points == 2 * ref.k + 1);
    CHECK(std::abs(f.certificate().integral->change) < 1e-3);
    CHECK_FALSE(has_event(f, "too_few_points"));

    check_close(tag + " intercept", coefficient(f, "mu", "intercept"), ref.intercept, 2e-5);
    check_close(tag + " x", coefficient(f, "mu", "x"), ref.slope, 2e-5);
    check_close(tag + " sd", hyper(f, "sd[1]"), ref.sd, 2e-5);
    check_close(tag + " log-likelihood", f.log_likelihood().value, ref.loglik, 1e-7);
  }
}

TEST_CASE("fit quadrature: a Gaussian response is exact") {
  const count_data d;
  et::rng r(11);
  numbers y;
  y.reserve(count_data::n_rows);
  for (int k = 0; k < count_data::n_groups; ++k) {
    const double bg = r.norm();
    for (int m = 0; m < count_data::per_group; ++m) {
      const std::size_t i = static_cast<std::size_t>(k * count_data::per_group + m);
      y.push_back(1.0 + 0.5 * d.x[i] + 0.8 * bg + 0.6 * r.norm());
    }
  }
  lm::data_table table;
  table.add_column("x", d.x);
  table.add_column("y", y);
  table.add_factor("g", d.g, d.groups);

  const lm::model_description m = with_effect("y", "gaussian1");
  const lm::fitted_model f_quad = lm::fit(m, table, quad_options(3));
  const lm::fitted_model f_lap = lm::fit(m, table, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9});

  REQUIRE(f_quad.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_lap.certificate().state == lm::certificate_state::converged);

  check_close("gaussian log-likelihood", f_quad.log_likelihood().value, f_lap.log_likelihood().value, 1e-10);
  for (const std::string& label : {"intercept", "x"}) {
    check_close("gaussian " + label, coefficient(f_quad, "mu", label), coefficient(f_lap, "mu", label), 1e-6);
    check_close("gaussian " + label + " se", coefficient(f_quad, "mu", label, "standard_error"),
                coefficient(f_lap, "mu", label, "standard_error"), 1e-6);
  }
  check_close("gaussian sigma", constant(f_quad, "sigma"), constant(f_lap, "sigma"), 1e-6);
  check_close("gaussian sigma se", constant(f_quad, "sigma", "standard_error"),
              constant(f_lap, "sigma", "standard_error"), 1e-6);
  check_close("gaussian sd", hyper(f_quad, "sd[1]"), hyper(f_lap, "sd[1]"), 1e-6);
}

TEST_CASE("fit quadrature: other laws of the effect") {
  const count_data d;
  const std::pair<std::string, lm::distrib_description> laws[] = {
      {"student_t1(nu=4)", lm::named_distrib("student_t1").hyper("nu", lm::hold_value(4.0))},
      {"logistic", lm::named_distrib("logistic")},
      {"gumbel", lm::named_distrib("gumbel")},
      {"log gamma1", lm::named_distrib("gamma1").transformed(lm::log_map())},
  };

  for (const auto& [name, law] : laws) {
    CAPTURE(name);
    const lm::model_description m = with_effect("yp", "poisson", law);
    const lm::fitted_model f15 = lm::fit(m, d.table, quad_options(15));
    const lm::fitted_model f31 = lm::fit(m, d.table, quad_options(31));
    REQUIRE(f15.certificate().state == lm::certificate_state::converged);
    REQUIRE(f31.certificate().state == lm::certificate_state::converged);
    REQUIRE(f15.certificate().integral.has_value());

    const double diff = f31.log_likelihood().value - f15.log_likelihood().value;
    check_close(name + " log-likelihood 15 vs 31", f15.log_likelihood().value, f31.log_likelihood().value, 1e-4);
    check_close(name + " change vs diff", f15.certificate().integral->change, diff, 1e-4);
  }
}

TEST_CASE("fit quadrature: counts with a gamma effect against the negative binomial") {
  const count_data d;

  lm::model_description m_pois;
  m_pois.response("yp", lm::named_distrib("poisson"));
  m_pois.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                           lm::random_term("row", {.law = lm::named_distrib("gamma1").transformed(lm::log_map())});
  const lm::fitted_model f_pois = lm::fit(m_pois, d.table, quad_options(40));

  lm::model_description m_nb;
  m_nb.response("yp", lm::named_distrib("negbin2"));
  m_nb.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion);
  const lm::fitted_model f_nb = lm::fit(m_nb, d.table, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9});

  REQUIRE(f_pois.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_nb.certificate().state == lm::certificate_state::converged);

  check_close("poisson-gamma vs negbin2 log-likelihood", f_pois.log_likelihood().value, f_nb.log_likelihood().value, 1e-4);
  check_close("poisson-gamma vs negbin2 intercept", coefficient(f_pois, "mu", "intercept"),
              coefficient(f_nb, "mu", "intercept"), 1e-3);
  check_close("poisson-gamma vs negbin2 x", coefficient(f_pois, "mu", "x"), coefficient(f_nb, "mu", "x"), 1e-3);
}

TEST_CASE("fit quadrature: too few points") {
  const count_data d;
  const lm::fitted_model f = lm::fit(with_effect("yb", "bernoulli", lm::named_distrib("cauchy")), d.table, quad_options(3));
  REQUIRE(f.certificate().integral.has_value());
  const double change = f.certificate().integral->change;
  MESSAGE("cauchy K=3 change: " << change);

  const bool flagged = has_event(f, "too_few_points");
  CHECK(flagged == !(std::abs(change) <= 0.1));

  if (flagged) {
    lm::model_description smaller;
    smaller.response("yb", lm::named_distrib("bernoulli"));
    smaller.parameter("mu") =
        lm::intercept_term().role(lm::on_criterion) + lm::random_term("g", {.law = lm::named_distrib("cauchy")});
    const lm::fitted_model s = lm::fit(smaller, d.table, quad_options(15));
    const lm::model_error e = error_of([&] { (void)lm::likelihood_ratio_test(s, f); });
    CHECK(e.code() == code::not_applicable);
    CHECK(std::string(e.what()).find("too few") != std::string::npos);

    const lm::result_table cmp = lm::information_criterion_comparison({{"smaller", s}, {"larger", f}});
    CHECK(cmp.text("no_marginal_because")[1].find("too few") != std::string::npos);
  }
}

TEST_CASE("fit quadrature: comparison") {
  const count_data d;
  lm::model_description smaller_desc;
  smaller_desc.response("yb", lm::named_distrib("bernoulli"));
  smaller_desc.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::random_term("g");

  const lm::fitted_model larger = lm::fit(with_effect("yb", "bernoulli"), d.table, quad_options(15));
  const lm::fitted_model smaller_15 = lm::fit(smaller_desc, d.table, quad_options(15));
  const lm::fitted_model smaller_9 = lm::fit(smaller_desc, d.table, quad_options(9));
  const lm::fitted_model smaller_lap = lm::fit(smaller_desc, d.table, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9});

  REQUIRE(larger.certificate().state == lm::certificate_state::converged);
  REQUIRE(smaller_15.certificate().state == lm::certificate_state::converged);
  REQUIRE(smaller_9.certificate().state == lm::certificate_state::converged);
  REQUIRE(smaller_lap.certificate().state == lm::certificate_state::converged);

  const lm::result_table lrt15 = lm::likelihood_ratio_test(smaller_15, larger);
  REQUIRE(lrt15.row_count() == 1);
  const double stat15 = lrt15.numbers("statistic")[0];
  CHECK(std::isfinite(stat15));
  check_close("lrt K=15 statistic", stat15, 2.0 * (larger.log_likelihood().value - smaller_15.log_likelihood().value), 1e-8);

  const lm::result_table lrt9 = lm::likelihood_ratio_test(smaller_9, larger);
  REQUIRE(lrt9.row_count() == 1);
  const double stat9 = lrt9.numbers("statistic")[0];
  CHECK(std::isfinite(stat9));
  check_close("lrt K=9 vs K=15 statistic", stat9, 2.0 * (larger.log_likelihood().value - smaller_9.log_likelihood().value),
              1e-8);

  const lm::model_error e = error_of([&] { (void)lm::likelihood_ratio_test(smaller_lap, larger); });
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()).find("by points and the other by the Laplace approximation") != std::string::npos);

  const lm::result_table ic = lm::information_criterion_comparison({{"laplace", smaller_lap}, {"points", larger}});
  CHECK(ic.text("no_marginal_because")[1].find("by points and the other by the Laplace approximation") != std::string::npos);
}

TEST_CASE("fit quadrature: after the fit") {
  const count_data d;
  const lm::fitted_model f = lm::fit(with_effect("yb", "bernoulli"), d.table, quad_options(15));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  REQUIRE(f.certificate().integral.has_value());

  save_test::check_saved(f, &d.table);
  const lm::fitted_model back = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  CHECK(back.log_likelihood().value == f.log_likelihood().value);
  REQUIRE(back.certificate().integral.has_value());
  CHECK(back.certificate().integral->change == f.certificate().integral->change);

  const lm::fitted_profile prof = lm::profile(f, d.table, {"mu", "random(g)", "sd[1]"});
  CHECK(prof.interval.text("lower_state")[0] == "found");
  CHECK(prof.interval.text("upper_state")[0] == "found");
  const double est = prof.interval.numbers("estimate")[0];
  const double lo = prof.interval.numbers("lower")[0];
  const double hi = prof.interval.numbers("upper")[0];
  CHECK(lo < est);
  CHECK(est < hi);

  lm::model_description held;
  held.response("yb", lm::named_distrib("bernoulli"));
  held.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                         lm::random_term("g", {.hyper = {{"sd[1]", lm::hold_value(lo)}}});
  const lm::fitted_model f_lo = lm::fit(held, d.table, quad_options(15));
  REQUIRE(f_lo.certificate().state == lm::certificate_state::converged);
  check_close("profile lower end log-likelihood drop", f.log_likelihood().value - f_lo.log_likelihood().value, 1.920729, 1e-3);

  CHECK_NOTHROW((void)f.predict(d.table));
  lm::result_table ic;
  CHECK_NOTHROW(ic = f.information_criterion_table());
  const std::size_t row = row_of(ic, {{"criterion", "marginal_aic"}});
  check_close("marginal_aic log-likelihood", ic.numbers("log_likelihood")[row], f.log_likelihood().value, 1e-12);
}
