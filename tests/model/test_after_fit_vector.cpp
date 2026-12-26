// correlation_table() and predicted_correlations() on a vector response, and detail_fit::response_matrix() on a copula,
// a diagonal structure and a univariate law.
#include "after_fit_common.hpp"

#include "../../src/model/after_fit/correlations.hpp"

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/model/register_copula.hpp>

#include <numeric>

using namespace after_fit_test;

namespace {

// the copula of the test of a held correlation, which has no unit of its own: fit() refuses a held parameter of `mvgaussian`
using copula = laplace::distrib::elliptical_copula_distrib<
    laplace::distrib::mvgaussian1_distrib<laplace::pdmat::ar1_pdmat>, laplace::distrib::gaussian1_distrib>;
[[maybe_unused]] const bool entered = lm::enter_copula_form<copula, le::distrib_list>({"gaussian1"});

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
