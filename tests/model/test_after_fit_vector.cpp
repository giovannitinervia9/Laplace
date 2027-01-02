// correlation_table() and predicted_correlations() on a vector response, and detail_fit::response_matrix() on a copula,
// a diagonal structure and a univariate law.
#include "after_fit_common.hpp"
#include "save_common.hpp"

#include "../../src/model/after_fit/correlations.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/vonmises.hpp>
#include <laplace/model/register_copula.hpp>

#include <limits>
#include <numbers>
#include <numeric>

using namespace after_fit_test;

namespace {

// the copula of the test of a held correlation, which has no unit of its own: fit() refuses a held parameter of `mvgaussian`
using copula = laplace::distrib::elliptical_copula_distrib<
    laplace::distrib::mvgaussian1_distrib<laplace::pdmat::ar1_pdmat>, laplace::distrib::gaussian1_distrib,
    laplace::distrib::vonmises_distrib, laplace::distrib::cauchy_distrib>;
[[maybe_unused]] const bool entered = lm::enter_copula_form<copula, le::distrib_list>({"gaussian1", "vonmises", "cauchy"});

constexpr double sample_bound = 1e-6;
constexpr double fitted_bound = 1e-12;
constexpr double predict_bound = 1e-13;
constexpr double held_bound = 1e-14;

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

double sample_correlation(const numbers& a, const numbers& b) {
  const double n = static_cast<double>(a.size());
  const double ma = std::accumulate(a.begin(), a.end(), 0.0) / n;
  const double mb = std::accumulate(b.begin(), b.end(), 0.0) / n;
  double sab = 0.0, saa = 0.0, sbb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double da = a[i] - ma, db = b[i] - mb;
    sab += da * db;
    saa += da * da;
    sbb += db * db;
  }
  return sab / std::sqrt(saa * sbb);
}

}  // namespace

// The default structure takes no missing component: with `drop_rows` the fit is that of the complete rows.
TEST_CASE("vector with missing components: drop_rows with the default structure") {
  et::rng r(93);
  constexpr std::size_t n = 60;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  numbers x, y1, y2, x_complete, y1_complete, y2_complete;
  for (std::size_t i = 0; i < n; ++i) {
    const double z = r.norm();
    x.push_back(r.norm());
    y1.push_back(i % 11 == 3 ? nan : 1.0 + 0.6 * x[i] + 0.8 * z);
    y2.push_back(i % 7 == 3 ? nan : -0.5 - 0.4 * x[i] + 0.5 * z + 0.9 * r.norm());
    if (std::isnan(y1[i]) || std::isnan(y2[i])) continue;
    x_complete.push_back(x[i]), y1_complete.push_back(y1[i]), y2_complete.push_back(y2[i]);
  }
  lm::data_table t, complete;
  t.add_column("x", numbers(x));
  t.add_column("y1", numbers(y1));
  t.add_column("y2", numbers(y2));
  complete.add_column("x", std::move(x_complete));
  complete.add_column("y1", std::move(y1_complete));
  complete.add_column("y2", std::move(y2_complete));
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}), lm::mvgaussian_distrib());
  m.parameter("y1.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("y2.mu") = lm::intercept_term() + lm::linear_term("x");
  lm::fit_options dropping = tight;
  dropping.missing = lm::missing_rule::drop_rows;
  const lm::fitted_model f = lm::fit(m, t, dropping), g = lm::fit(m, complete, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  check_close("log-likelihood", f.conditional_log_likelihood(), g.conditional_log_likelihood(), fitted_bound);
  for (const char* column : {"estimate", "standard_error"}) {
    const lm::result_table a = f.coefficient_table(), b = g.coefficient_table();
    REQUIRE(a.row_count() == b.row_count());
    for (std::size_t k = 0; k < a.row_count(); ++k) check_close(column, a.numbers(column)[k], b.numbers(column)[k], 1e-10);
  }
  const lm::result_table rows = f.residual_table(lm::residual_kind::response);
  REQUIRE(rows.row_count() == n);
  for (std::size_t i = 0; i < n; ++i)
    CHECK(std::isnan(rows.numbers("residual(y1)")[i]) == (std::isnan(y1[i]) || std::isnan(y2[i])));
  save_test::check_saved(f, &complete);
}

TEST_CASE("vector correlations: three constant columns match sample correlations and exact SE") {
  et::rng r(91);
  constexpr int n = 60;
  numbers y1, y2, y3;
  for (int i = 0; i < n; ++i) {
    const double z1 = r.norm(), z2 = r.norm(), z3 = r.norm();
    y1.push_back(1.0 + 1.2 * z1);
    y2.push_back(-0.5 + 0.9 * (0.6 * z1 + 0.8 * z2));
    y3.push_back(2.0 + 1.5 * (-0.3 * z1 + 0.5 * z2 + std::sqrt(0.66) * z3));
  }
  lm::data_table t;
  t.add_column("y1", y1);
  t.add_column("y2", y2);
  t.add_column("y3", y3);
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2", "y3"}), lm::mvgaussian_distrib());
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 3);
  CHECK(c.text("equation") == labels{"", "", ""});
  CHECK(c.text("term") == labels{"", "", ""});
  CHECK(c.text("part") == labels{"", "", ""});
  CHECK(c.text("first") == labels{"y1", "y1", "y2"});
  CHECK(c.text("second") == labels{"y2", "y3", "y3"});
  CHECK(c.text("state") == labels{"estimated", "estimated", "estimated"});

  const double expected[3] = {sample_correlation(y1, y2), sample_correlation(y1, y3), sample_correlation(y2, y3)};
  for (std::size_t p = 0; p < 3; ++p) {
    const double rho = expected[p];
    check_close("sample correlation", c.numbers("estimate")[p], rho, sample_bound);
    check_close("correlation standard error", c.numbers("standard_error")[p], (1.0 - rho * rho) / std::sqrt(n - 1.0),
                sample_bound);
  }

  const lm::result_table fv = f.fitted_value_table({lm::predicted_correlations()});
  REQUIRE(fv.row_count() == n);
  const labels col_names = {"correlation(y1, y2)", "correlation(y1, y3)", "correlation(y2, y3)"};
  for (std::size_t p = 0; p < 3; ++p) {
    const numbers& col = fv.numbers(col_names[p]);
    for (std::size_t i = 0; i < n; ++i)
      check_close("fitted correlation", col[i], c.numbers("estimate")[p], fitted_bound);
  }
}

TEST_CASE("vector correlations: varying correlation has no table rows and predicts tanh(b0 + b1 x)") {
  et::rng r(92);
  constexpr int n = 200;
  numbers y1, y2, x;
  for (int i = 0; i < n; ++i) {
    const double xi = 2.0 * r.unif() - 1.0;
    const double rho = std::tanh(0.2 + 0.6 * xi);
    const double z1 = r.norm(), z2 = r.norm();
    x.push_back(xi);
    y1.push_back(z1);
    y2.push_back(rho * z1 + std::sqrt(1.0 - rho * rho) * z2);
  }
  lm::data_table t;
  t.add_column("y1", y1);
  t.add_column("y2", y2);
  t.add_column("x", x);
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}), lm::mvgaussian_distrib());
  m.parameter("correlation") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.correlation_table().row_count() == 0);

  const double b0 = coefficient(f, "correlation", "intercept");
  const double b1 = coefficient(f, "correlation", "x");
  numbers x_new = {-1.0, 0.0, 0.5, 1.2};
  lm::data_table grid;
  grid.add_column("x", x_new);
  const lm::result_table pred = f.predict(grid, {.quantities = {lm::predicted_correlations()}});
  REQUIRE(pred.row_count() == x_new.size());
  const numbers& col = pred.numbers("correlation(y1, y2)");
  for (std::size_t i = 0; i < x_new.size(); ++i)
    check_close("predicted correlation", col[i], std::tanh(b0 + b1 * x_new[i]), predict_bound);
}

TEST_CASE("vector correlations: held correlation of a copula") {
  et::rng r(93);
  numbers y1, y2;
  for (int i = 0; i < 60; ++i) {
    const double z1 = r.norm(), z2 = r.norm();
    y1.push_back(z1);
    y2.push_back(0.3 * z1 + std::sqrt(0.91) * z2);
  }
  lm::data_table t;
  t.add_column("y1", y1);
  t.add_column("y2", y2);
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}),
             lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1")}, lm::ar1_correlation())
                 .hold("correlation", 0.3));
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 1);
  check_close("held response correlation", c.numbers("estimate")[0], 0.3, held_bound);
  CHECK(std::isnan(c.numbers("standard_error")[0]));
  CHECK(c.text("state")[0] == "held");
}

TEST_CASE("vector correlations: response_matrix on a copula, a diagonal structure and a univariate law") {
  const auto cop = lm::detail_fit::response_matrix(
      lm::copula_distrib({lm::named_distrib("gamma1"), lm::named_distrib("gamma1")}, lm::ar1_correlation()), {"a", "b"});
  REQUIRE(cop.has_value());
  REQUIRE(cop->hyperparameters.size() == 1);
  CHECK(cop->hyperparameters[0].name == "correlation");

  CHECK(!lm::detail_fit::response_matrix(lm::mvgaussian_distrib(lm::diagonal_structure()), {"a", "b"}).has_value());
  CHECK(!lm::detail_fit::response_matrix(lm::named_distrib("gaussian1"), {"a"}).has_value());
}

TEST_CASE("vector response: what a copula answers") {
  et::rng r(97);
  constexpr int n = 60, draws = 4000;
  numbers y1, y2;
  y1.reserve(n), y2.reserve(n);
  for (int i = 0; i < n; ++i) {
    const double z1 = r.norm(), z2 = r.norm();
    y1.push_back(1.0 + 0.8 * z1);
    y2.push_back(-0.5 + 1.2 * (0.5 * z1 + std::sqrt(0.75) * z2));
  }
  lm::data_table t;
  t.add_column("y1", y1);
  t.add_column("y2", y2);
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}),
             lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1")}, lm::ar1_correlation()));
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const auto check_refusal = [](auto&& call, const std::string& word) {
    const lm::model_error e = error_of(std::forward<decltype(call)>(call));
    CAPTURE(std::string(e.what()));
    CHECK(e.code() == code::not_applicable);
    CHECK(std::string(e.what()).find(word) != std::string::npos);
  };
  check_refusal([&] { (void)f.predict(t, {.quantities = {lm::predicted_predictive_quantile(0.5)}}); },
                "predictive quantiles");

  const lm::result_table p = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_correlations()});
  const double mu1 = p.numbers("y1.mu")[0], s1 = p.numbers("y1.sigma")[0];
  const double mu2 = p.numbers("y2.mu")[0], s2 = p.numbers("y2.sigma")[0];
  const double rho = p.numbers("correlation(y1, y2)")[0];
  const lm::result_table residuals = f.residual_table();
  for (std::size_t i = 0; i < n; ++i) {
    const double z1 = (y1[i] - mu1) / s1, z2 = (y2[i] - mu2) / s2;
    check_close("residual(y1)", residuals.numbers("residual(y1)")[i], z1, 1e-12);
    check_close("residual(y2)", residuals.numbers("residual(y2)")[i], z2, 1e-12);
    const double q = 0.5 * (z1 * z1 - 2.0 * rho * z1 * z2 + z2 * z2) / (1.0 - rho * rho);  // exp(-q): chi-squared with 2 df
    check_close("joint", 0.5 * std::erfc(residuals.numbers("joint")[i] / std::numbers::sqrt2), std::exp(-q), 1e-12);
  }

  const lm::result_table q = f.fitted_value_table(
      {lm::predicted_mean(), lm::predicted_variance(), lm::predicted_quantile(0.9), lm::predicted_probability_at_most(0.0)});
  constexpr double z90 = 1.2815515655446004;
  const double phi0 = 0.5 * std::erfc(mu2 / (s2 * std::numbers::sqrt2));
  for (std::size_t i = 0; i < n; ++i) {
    check_close("copula mean", q.numbers("mean(y1)")[i], mu1, predict_bound);
    check_close("copula variance", q.numbers("variance(y1)")[i], s1 * s1, predict_bound);
    check_close("copula quantile", q.numbers("quantile(0.9)(y2)")[i], mu2 + s2 * z90, predict_bound);
    check_close("copula probability", q.numbers("probability(<=0)(y2)")[i], phi0, predict_bound);
  }

  const lm::result_table sim = f.simulate(t, draws, 53, {.effects = lm::simulated_effects::fitted});
  REQUIRE(sim.columns().size() == 2 * draws);
  const auto mean_of = [](const numbers& v) { return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size()); };
  const auto variance_of = [&](const numbers& v) {
    const double mv = mean_of(v);
    double acc = 0.0;
    for (const double x : v) acc += (x - mv) * (x - mv);
    return acc / static_cast<double>(v.size() - 1);
  };
  for (const std::size_t row : {0u, 7u}) {
    numbers d1, d2;
    d1.reserve(draws), d2.reserve(draws);
    for (const auto& c : sim.columns()) {
      if (c.name.ends_with("(y1)")) d1.push_back(std::get<numbers>(c.values)[row]);
      else if (c.name.ends_with("(y2)")) d2.push_back(std::get<numbers>(c.values)[row]);
    }
    CHECK(std::fabs(mean_of(d1) - mu1) <= 5.0 * s1 / std::sqrt(draws));
    CHECK(std::fabs(mean_of(d2) - mu2) <= 5.0 * s2 / std::sqrt(draws));
    CHECK(std::fabs(variance_of(d1) / (s1 * s1) - 1.0) <= 5.0 * std::sqrt(2.0 / draws));
    CHECK(std::fabs(variance_of(d2) / (s2 * s2) - 1.0) <= 5.0 * std::sqrt(2.0 / draws));
    CHECK(std::fabs(sample_correlation(d1, d2) - rho) <= 5.0 / std::sqrt(draws));
  }
}

TEST_CASE("vector response: a margin without a mean") {
  et::rng r(98);
  constexpr int n = 60;
  numbers y1, y2;
  y1.reserve(n), y2.reserve(n);
  for (int i = 0; i < n; ++i) {
    y1.push_back(1.0 + 0.8 * r.norm());
    const double a = 0.4 + 0.6 * r.norm();
    y2.push_back(std::atan2(std::sin(a), std::cos(a)));
  }
  lm::data_table t;
  t.add_column("y1", y1);
  t.add_column("y2", y2);
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}),
             lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("vonmises")}, lm::ar1_correlation()));
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::model_error e = error_of([&] { (void)f.fitted_value_table({lm::predicted_mean()}); });
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()) ==
        "`copula`: the margin of `y2`, `vonmises`, has no mean and no variance in this version. Ask for the parameters");

  const lm::result_table p = f.fitted_value_table({lm::predicted_probability_at_most(0.0)});
  const numbers& p1 = p.numbers("probability(<=0)(y1)");
  const numbers& p2 = p.numbers("probability(<=0)(y2)");
  REQUIRE(p1.size() == n);
  REQUIRE(p2.size() == n);
  for (std::size_t i = 0; i < n; ++i) {
    CHECK(p1[i] > 0.0);
    CHECK(p1[i] < 1.0);
    CHECK(p2[i] > 0.0);
    CHECK(p2[i] < 1.0);
  }
}

// a mean that does not exist is NaN, as for one response, and the other columns are given
TEST_CASE("vector response: a margin whose mean does not exist") {
  et::rng r(99);
  constexpr int n = 80;
  numbers y1, y2;
  for (int i = 0; i < n; ++i) {
    y1.push_back(1.0 + 0.8 * r.norm());
    y2.push_back(0.5 + 0.7 * std::tan(std::numbers::pi * (r.unif() - 0.5)));
  }
  lm::data_table t;
  t.add_column("y1", y1);
  t.add_column("y2", y2);
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}),
             lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("cauchy")}, lm::ar1_correlation()));
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const std::vector<lm::predicted_quantity> asked{lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_variance(),
                                                  lm::predicted_quantile(0.9)};
  const lm::result_table p = f.predict(t, {.quantities = asked, .standard_errors = true});
  const double quantile = p.numbers("y2.mu")[0] + p.numbers("y2.sigma")[0] * std::tan(0.4 * std::numbers::pi);
  for (std::size_t i = 0; i < n; ++i) {
    check_close("mean(y1)", p.numbers("mean(y1)")[i], p.numbers("y1.mu")[i], predict_bound);
    CHECK(std::isfinite(p.numbers("mean(y1).standard_error")[i]));
    CHECK(std::isnan(p.numbers("mean(y2)")[i]));
    CHECK(std::isnan(p.numbers("mean(y2).standard_error")[i]));
    CHECK(std::isnan(p.numbers("variance(y2)")[i]));
    check_close("quantile(0.9)(y2)", p.numbers("quantile(0.9)(y2)")[i], quantile, predict_bound);
  }
}
