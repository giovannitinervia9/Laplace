// After-fit quantities, standard errors, predictions, averaged effects, simulations and refusals for copula models.
#include "copula_reference.hpp"

#include <laplace/distrib/generic_rng.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace copula_reference_test;

namespace {

constexpr double value_bound = 1e-13;
constexpr double error_bound = 1e-12;
constexpr double averaged_bound = 1e-11;

struct three_fit {
  count_data data;
  lm::fitted_model fit;
};

three_fit fitted_three() {
  count_data d(150, 17);
  lm::model_description m;
  m.response({"g", "p", "b"},
             lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("poisson"),
                                 lm::named_distrib("bernoulli")},
                                lm::unstructured_correlation()));
  m.parameter("g.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("p.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("b.mu") = lm::intercept_term() + lm::linear_term("x");
  lm::fitted_model f = fitted_columns(m, d.table);
  return {std::move(d), std::move(f)};
}

std::vector<lm::predicted_quantity> all_quantities() {
  return {lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_variance(), lm::predicted_quantile(0.9),
          lm::predicted_probability_at_most(1.0), lm::predicted_probability_at_most(0.0)};
}

double poisson_quantile(double mu, double p) {
  double mass = std::exp(-mu);
  double sum = mass;
  int y = 0;
  while (sum < p) {
    ++y;
    mass *= mu / static_cast<double>(y);
    sum += mass;
  }
  return static_cast<double>(y);
}

void check_relative(const std::string& what, double a, double b, double bound) {
  CAPTURE(what);
  CAPTURE(a);
  CAPTURE(b);
  CHECK(std::fabs(a - b) <= bound * std::fmax(1e-15, std::fabs(b)));
}

}  // namespace

TEST_CASE("copula after the fit: each response has the quantities of its margin") {
  const three_fit fitted = fitted_three();
  const lm::result_table t = fitted.fit.fitted_value_table(all_quantities());
  const std::size_t n_params = fitted.fit.fitted_value_table({lm::predicted_parameters()}).columns().size();
  const labels expected = {"mean(g)",           "mean(p)",           "mean(b)",
                           "variance(g)",       "variance(p)",       "variance(b)",
                           "quantile(0.9)(g)",  "quantile(0.9)(p)",  "quantile(0.9)(b)",
                           "probability(<=1)(g)", "probability(<=1)(p)", "probability(<=1)(b)",
                           "probability(<=0)(g)", "probability(<=0)(p)", "probability(<=0)(b)"};
  REQUIRE(t.columns().size() == n_params + expected.size());
  for (std::size_t k = 0; k < expected.size(); ++k) CHECK(t.columns()[n_params + k].name == expected[k]);

  constexpr double z90 = 1.2815515655446004;
  const numbers& mu_g = t.numbers("g.mu");
  const numbers& s_g = t.numbers("g.sigma");
  const numbers& mu_p = t.numbers("p.mu");
  const numbers& mu_b = t.numbers("b.mu");
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    check_close("mean(g)", t.numbers("mean(g)")[i], mu_g[i], value_bound);
    check_close("variance(g)", t.numbers("variance(g)")[i], s_g[i] * s_g[i], value_bound);
    check_close("quantile(0.9)(g)", t.numbers("quantile(0.9)(g)")[i], mu_g[i] + s_g[i] * z90, value_bound);
    check_close("probability(<=1)(g)", t.numbers("probability(<=1)(g)")[i], Phi((1.0 - mu_g[i]) / s_g[i]), value_bound);
    check_close("probability(<=0)(g)", t.numbers("probability(<=0)(g)")[i], Phi(-mu_g[i] / s_g[i]), value_bound);

    check_close("mean(p)", t.numbers("mean(p)")[i], mu_p[i], value_bound);
    check_close("variance(p)", t.numbers("variance(p)")[i], mu_p[i], value_bound);
    CHECK(t.numbers("quantile(0.9)(p)")[i] == poisson_quantile(mu_p[i], 0.9));
    check_close("probability(<=1)(p)", t.numbers("probability(<=1)(p)")[i], std::exp(-mu_p[i]) * (1.0 + mu_p[i]),
                value_bound);
    check_close("probability(<=0)(p)", t.numbers("probability(<=0)(p)")[i], std::exp(-mu_p[i]), value_bound);

    check_close("mean(b)", t.numbers("mean(b)")[i], mu_b[i], value_bound);
    check_close("variance(b)", t.numbers("variance(b)")[i], mu_b[i] * (1.0 - mu_b[i]), value_bound);
    CHECK(t.numbers("quantile(0.9)(b)")[i] == (1.0 - mu_b[i] < 0.9 ? 1.0 : 0.0));
    check_close("probability(<=1)(b)", t.numbers("probability(<=1)(b)")[i], 1.0, value_bound);
    check_close("probability(<=0)(b)", t.numbers("probability(<=0)(b)")[i], 1.0 - mu_b[i], value_bound);
  }
}

TEST_CASE("copula after the fit: standard errors") {
  const three_fit fitted = fitted_three();
  const std::vector<lm::predicted_quantity> qs = all_quantities();
  const lm::result_table fv = fitted.fit.fitted_value_table(qs);
  const lm::result_table pred = fitted.fit.predict(fitted.data.table, {.quantities = qs, .standard_errors = true});
  REQUIRE(pred.row_count() == fv.row_count());

  for (const auto& c : fv.columns()) {
    const numbers& a = pred.numbers(c.name);
    const numbers& b = std::get<numbers>(c.values);
    for (std::size_t i = 0; i < fv.row_count(); ++i) check_close(c.name, a[i], b[i], value_bound);
  }

  const auto e = [&](const std::string& name) -> const numbers& { return pred.numbers(name + ".standard_error"); };
  const numbers& s_g = pred.numbers("g.sigma");
  const numbers& mu_p = pred.numbers("p.mu");
  const numbers& mu_b = pred.numbers("b.mu");
  for (std::size_t i = 0; i < pred.row_count(); ++i) {
    check_relative("se mean(g)", e("mean(g)")[i], e("g.mu")[i], error_bound);
    check_relative("se variance(g)", e("variance(g)")[i], 2.0 * s_g[i] * e("g.sigma")[i], error_bound);
    check_relative("se mean(p)", e("mean(p)")[i], e("p.mu")[i], error_bound);
    check_relative("se variance(p)", e("variance(p)")[i], e("p.mu")[i], error_bound);
    check_relative("se probability(<=1)(p)", e("probability(<=1)(p)")[i], mu_p[i] * std::exp(-mu_p[i]) * e("p.mu")[i],
                   error_bound);
    check_relative("se probability(<=0)(p)", e("probability(<=0)(p)")[i], std::exp(-mu_p[i]) * e("p.mu")[i], error_bound);
    check_relative("se mean(b)", e("mean(b)")[i], e("b.mu")[i], error_bound);
    check_relative("se variance(b)", e("variance(b)")[i], std::fabs(1.0 - 2.0 * mu_b[i]) * e("b.mu")[i], error_bound);
    check_relative("se probability(<=0)(b)", e("probability(<=0)(b)")[i], e("b.mu")[i], error_bound);

    CHECK(std::isnan(e("quantile(0.9)(p)")[i]));
    CHECK(std::isnan(e("quantile(0.9)(b)")[i]));
    CHECK(std::isfinite(e("quantile(0.9)(g)")[i]));
    CHECK(e("quantile(0.9)(g)")[i] > 0.0);
    CHECK_FALSE(pred.text("no_error_because")[i].empty());
  }
}

TEST_CASE("copula after the fit: new rows") {
  const three_fit fitted = fitted_three();
  const double a = fit_test::coefficient(fitted.fit, "p.mu", "intercept");
  const double b = fit_test::coefficient(fitted.fit, "p.mu", "x");
  const numbers x_new{-0.5, 0.0, 0.8};
  lm::data_table grid;
  grid.add_column("x", numbers(x_new));
  const lm::result_table pred = fitted.fit.predict(grid, {.quantities = {lm::predicted_mean()}});
  REQUIRE(pred.row_count() == 3);
  const numbers& mean_p = pred.numbers("mean(p)");
  for (std::size_t i = 0; i < x_new.size(); ++i)
    check_close("new row mean(p)", mean_p[i], std::exp(a + b * x_new[i]), value_bound);
}

// the rows of the fit have at most three discrete values each, and a new row none
TEST_CASE("copula after the fit: new rows of four discrete responses") {
  const count_data d(80, 15), other(80, 16);
  numbers y[4] = {d.p, d.q, d.b, other.p};
  lm::data_table t;
  labels names;
  for (std::size_t k = 0; k < 4; ++k) {
    for (std::size_t i = k; i < 80; i += 4) y[k][i] = std::numeric_limits<double>::quiet_NaN();
    names.push_back("y" + std::to_string(k + 1));
    t.add_column(names.back(), numbers(y[k]));
  }
  t.add_column("x", numbers(d.x));
  lm::model_description m;
  m.response(lm::column_response(names),
             lm::copula_distrib({lm::named_distrib("poisson"), lm::named_distrib("poisson"), lm::named_distrib("bernoulli"),
                                 lm::named_distrib("poisson")},
                                lm::unstructured_correlation()));
  m.parameter("y1.mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = fitted_columns(m, t, lm::missing_rule::keep_observed);
  lm::data_table grid;
  grid.add_column("x", numbers{-0.5, 0.8});
  const lm::result_table p = f.predict(grid, {.quantities = {lm::predicted_parameters(), lm::predicted_mean()}});
  for (std::size_t i = 0; i < 2; ++i)
    check_close("mean(y1)", p.numbers("mean(y1)")[i],
                std::exp(fit_test::coefficient(f, "y1.mu", "intercept") +
                         fit_test::coefficient(f, "y1.mu", "x") * (i == 0 ? -0.5 : 0.8)),
                value_bound);
  const lm::result_table drawn = f.simulate(grid, 3, 5, {.effects = lm::simulated_effects::fitted});
  CHECK(drawn.columns().size() == 12);
}

TEST_CASE("copula after the fit: effects averaged over their law") {
  et::rng r(19);
  constexpr int levels = 30, each = 6;
  numbers g, p;
  std::vector<int> k;
  labels names;
  for (int l = 0; l < levels; ++l) {
    names.push_back("k" + std::to_string(l));
    const double eta = 0.5 + 0.5 * r.norm();
    const double mu = std::exp(eta);
    for (int i = 0; i < each; ++i) {
      k.push_back(l);
      double count = 0.0;
      for (double t = -std::log(r.unif()); t < mu; t -= std::log(r.unif())) ++count;
      p.push_back(count);
      g.push_back(1.0 + 0.8 * r.norm());
    }
  }
  lm::data_table t;
  t.add_column("g", std::move(g));
  t.add_column("p", std::move(p));
  t.add_factor("k", std::move(k), names);

  lm::model_description m;
  m.response({"g", "p"},
             lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("poisson")},
                                lm::unstructured_correlation()));
  m.parameter("p.mu") = lm::intercept_term() + lm::random_term("k");
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  lm::data_table one;
  one.add_factor("k", std::vector<int>{0}, {"k0"});
  const lm::result_table avg = f.predict(one, {.quantities = {lm::predicted_link_values(), lm::predicted_mean()},
                                               .effects = lm::effect_reading::averaged_over_law});
  const std::vector<lm::predicted_quantity> asked{lm::predicted_parameters(), lm::predicted_link_values()};
  const lm::result_table zero = f.predict(one, {.quantities = asked, .effects = lm::effect_reading::at_zero});
  const double sd = f.hyper_table().numbers("estimate")[0];
  REQUIRE(sd > 0.0);
  const double v = sd * sd;
  check_close("averaged mean(p)", avg.numbers("mean(p)")[0], std::exp(zero.numbers("link(p.mu)")[0] + 0.5 * v),
              averaged_bound);
  check_close("averaged mean(g)", avg.numbers("mean(g)")[0], zero.numbers("g.mu")[0], averaged_bound);
}

TEST_CASE("copula after the fit: simulated responses have these probabilities") {
  const three_fit fitted = fitted_three();
  constexpr std::size_t n_rows = 5;
  constexpr int draws = 4000;
  lm::data_table first5;
  first5.add_column("x", numbers(fitted.data.x.begin(), fitted.data.x.begin() + n_rows));

  const lm::result_table sim = fitted.fit.simulate(first5, draws, 7, {.effects = lm::simulated_effects::fitted});
  REQUIRE(sim.columns().size() == 3 * draws);
  std::vector<const numbers*> dp, db;
  dp.reserve(draws), db.reserve(draws);
  for (const auto& c : sim.columns()) {
    if (c.name.ends_with("(p)")) dp.push_back(&std::get<numbers>(c.values));
    else if (c.name.ends_with("(b)")) db.push_back(&std::get<numbers>(c.values));
  }
  REQUIRE(dp.size() == draws);
  REQUIRE(db.size() == draws);

  const lm::result_table corr = fitted.fit.correlation_table();
  double r_pb = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t i = 0; i < corr.row_count(); ++i) {
    const std::string& u = corr.text("first")[i];
    const std::string& v = corr.text("second")[i];
    if ((u == "p" && v == "b") || (u == "b" && v == "p")) r_pb = corr.numbers("estimate")[i];
  }
  REQUIRE(std::isfinite(r_pb));

  const lm::result_table fv = fitted.fit.fitted_value_table(
      {lm::predicted_parameters(), lm::predicted_probability_at_most(1.0), lm::predicted_probability_at_most(0.0)});
  constexpr double inf = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < n_rows; ++i) {
    int count_p = 0, count_b = 0, count_both = 0;
    for (int d = 0; d < draws; ++d) {
      const bool ok_p = (*dp[static_cast<std::size_t>(d)])[i] <= 1.0;
      const bool ok_b = (*db[static_cast<std::size_t>(d)])[i] == 0.0;
      if (ok_p) ++count_p;
      if (ok_b) ++count_b;
      if (ok_p && ok_b) ++count_both;
    }
    const double qp = fv.numbers("probability(<=1)(p)")[i];
    const double qb = fv.numbers("probability(<=0)(b)")[i];
    const double mu_p = fv.numbers("p.mu")[i];
    const double mu_b = fv.numbers("b.mu")[i];
    const double F = std::exp(-mu_p) * (1.0 + mu_p);
    const double qboth = two_events({-inf, score(F, 1.0 - F)}, {-inf, score(1.0 - mu_b, mu_b)}, r_pb);
    const auto check_share = [](const std::string& what, int count, double q) {
      const double share = static_cast<double>(count) / static_cast<double>(draws);
      CAPTURE(what);
      CAPTURE(share);
      CAPTURE(q);
      CHECK(std::fabs(share - q) <= 5.0 * std::sqrt(q * (1.0 - q) / static_cast<double>(draws)));
    };
    check_share("p <= 1", count_p, qp);
    check_share("b = 0", count_b, qb);
    check_share("p <= 1 and b = 0", count_both, qboth);
  }
}

TEST_CASE("copula after the fit: residuals of discrete margins") {
  const three_fit fitted = fitted_three();
  const count_data& d = fitted.data;
  const lm::result_table q = fitted.fit.fitted_value_table({lm::predicted_parameters()});
  constexpr std::uint64_t seed = 9;
  const lm::result_table r = fitted.fit.residual_table(lm::residual_kind::quantile, seed);
  const lm::result_table response = fitted.fit.residual_table(lm::residual_kind::response);
  const lm::result_table pearson = fitted.fit.residual_table(lm::residual_kind::pearson);
  for (std::size_t i = 0; i < d.g.size(); ++i) {
    const double mu = q.numbers("g.mu")[i], s = q.numbers("g.sigma")[i], mp = q.numbers("p.mu")[i], mb = q.numbers("b.mu")[i];
    check_close("residual(g)", r.numbers("residual(g)")[i], (d.g[i] - mu) / s, value_bound);
    // the second and the third uniform number of the row
    laplace::distrib::counter_uniform_source source{seed, static_cast<std::uint64_t>(i)};
    (void)laplace::distrib::open_unit_uniform(source);
    const double up = laplace::distrib::open_unit_uniform(source), ub = laplace::distrib::open_unit_uniform(source);
    const ends p = poisson_ends(d.p[i], mp), b = bernoulli_ends(d.b[i], mb);
    check_close("residual(p)", Phi(r.numbers("residual(p)")[i]), (1.0 - up) * Phi(p.lower) + up * Phi(p.upper), value_bound);
    check_close("residual(b)", Phi(r.numbers("residual(b)")[i]), (1.0 - ub) * Phi(b.lower) + ub * Phi(b.upper), value_bound);
    CHECK(std::isnan(r.numbers("joint")[i]));
    CHECK(r.text("no_joint_because")[i] == "the response `p` of the row is discrete");
    check_close("response(p)", response.numbers("residual(p)")[i], d.p[i] - mp, value_bound);
    check_close("response(b)", response.numbers("residual(b)")[i], d.b[i] - mb, value_bound);
    check_close("pearson(g)", pearson.numbers("residual(g)")[i], (d.g[i] - mu) / s, value_bound);
    check_close("pearson(p)", pearson.numbers("residual(p)")[i], (d.p[i] - mp) / std::sqrt(mp), value_bound);
    check_close("pearson(b)", pearson.numbers("residual(b)")[i], (d.b[i] - mb) / std::sqrt(mb * (1.0 - mb)), value_bound);
  }
}

TEST_CASE("copula after the fit: the row has a residual where its discrete components are missing") {
  const count_data d(150, 17);
  constexpr double none = std::numeric_limits<double>::quiet_NaN();
  numbers g = d.g, p = d.p, b = d.b;
  for (std::size_t i = 0; i < 150; i += 5) p[i] = none, b[i] = none;
  for (std::size_t i = 1; i < 150; i += 5) p[i] = none, g[i] = none;
  lm::data_table t;
  t.add_column("g", numbers(g));
  t.add_column("p", numbers(p));
  t.add_column("b", numbers(b));
  lm::model_description m;
  m.response({"g", "p", "b"}, lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("poisson"),
                                                  lm::named_distrib("bernoulli")}, lm::unstructured_correlation()));
  const lm::result_table r = fitted_columns(m, t, lm::missing_rule::keep_observed).residual_table();
  for (std::size_t i = 0; i < 150; ++i) {
    const double z = r.numbers("residual(g)")[i], joint = r.numbers("joint")[i];
    CHECK(std::isnan(z) == std::isnan(g[i]));
    CHECK(std::isnan(r.numbers("residual(p)")[i]) == std::isnan(p[i]));
    if (i % 5 == 0) {  // g alone: the chi-squared law with one degree of freedom
      check_close("joint of one", Phi(-joint), 2.0 * Phi(-std::fabs(z)), value_bound);
      CHECK(r.text("no_joint_because")[i].empty());
    } else {
      CHECK(std::isnan(joint));
      CHECK(r.text("no_joint_because")[i] == (i % 5 == 1 ? "the response `b` of the row is discrete" : "the response `p` of the row is discrete"));
    }
  }
}

TEST_CASE("copula after the fit: what is refused") {
  const three_fit fitted = fitted_three();
  const lm::model_error e = error_of(
      [&] { (void)fitted.fit.predict(fitted.data.table, {.quantities = {lm::predicted_predictive_quantile(0.5)}}); });
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()) ==
        "`copula` is a law of several numbers, and has no predictive quantiles in this version. Ask for the quantiles at "
        "the estimates");
}
