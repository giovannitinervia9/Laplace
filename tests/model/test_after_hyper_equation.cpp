// Tables, correlations, profiles and term tests after a fit whose hyperparameters have equations.
#include "hyper_equation_fit_common.hpp"

#include <laplace/model/confidence_intervals.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace hyper_equation_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};
constexpr double normal_975 = 1.959963984540054;
constexpr double chi2_95 = 3.841458820694124;

lm::model_description two_block_twin_model(const std::string& law) {
  lm::model_description m;
  auto a = m.effects("a", {.by = "g", .size = 1});
  auto b = m.effects("b", {.by = "g", .size = 1});
  m.response("y", lm::named_distrib(law));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + a[1] * lm::column("in_A") +
                      b[1] * lm::column("in_B");
  return m;
}

}  // namespace

TEST_CASE("after an equation of a hyperparameter: values") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  const lm::fitted_model twin = lm::fit(two_block_twin_model("gaussian1"), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  REQUIRE(twin.certificate().state == lm::certificate_state::converged);

  const lm::result_table hv = f.hyper_value_table();
  REQUIRE(hv.row_count() == 60);

  const lm::result_table& ht = twin.hyper_table();
  const std::size_t tA = row_of(ht, {{"term", "a"}});
  const std::size_t tB = row_of(ht, {{"term", "b"}});
  check_close("A estimate", hv.numbers("estimate")[0], ht.numbers("estimate")[tA], 1e-6);
  check_close("A standard_error", hv.numbers("standard_error")[0], ht.numbers("standard_error")[tA], 1e-6);
  check_close("B estimate", hv.numbers("estimate")[30], ht.numbers("estimate")[tB], 1e-6);
  check_close("B standard_error", hv.numbers("standard_error")[30], ht.numbers("standard_error")[tB], 1e-6);

  for (std::size_t i = 0; i < 60; ++i) {
    CHECK(hv.text("same_as")[i] == (i < 30 ? "s0" : "s30"));
    CHECK(hv.text("state")[i] == "estimated");
  }

  const std::size_t m = f.data().u.size();
  REQUIRE(m >= 2);
  const double u0 = f.data().u[0], u1 = f.data().u[1];
  numbers vA(m, 0.0), vB(m, 0.0);
  vA[0] = 1.0;
  vB[0] = 1.0;
  vB[1] = 1.0;
  const double sA = std::sqrt(variance_of(f, vA));
  const double sB = std::sqrt(variance_of(f, vB));
  check_close("A lower", hv.numbers("lower")[0], std::exp(u0 - normal_975 * sA), 1e-10);
  check_close("A upper", hv.numbers("upper")[0], std::exp(u0 + normal_975 * sA), 1e-10);
  check_close("B lower", hv.numbers("lower")[30], std::exp(u0 + u1 - normal_975 * sB), 1e-10);
  check_close("B upper", hv.numbers("upper")[30], std::exp(u0 + u1 + normal_975 * sB), 1e-10);
}

TEST_CASE("after an equation of a hyperparameter: new data and boundary") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  const lm::result_table hv = f.hyper_value_table();

  lm::data_table nd;
  nd.add_column("in_B", numbers{1.0, 0.0, 1.0});
  const lm::result_table hvn = f.hyper_value_table(nd);
  REQUIRE(hvn.row_count() == 3);
  CHECK(hvn.numbers("row") == numbers{1.0, 2.0, 3.0});
  const std::size_t expected[3] = {30, 0, 30};
  for (std::size_t i = 0; i < 3; ++i) {
    check_close("new estimate", hvn.numbers("estimate")[i], hv.numbers("estimate")[expected[i]], 1e-12);
    check_close("new standard_error", hvn.numbers("standard_error")[i], hv.numbers("standard_error")[expected[i]], 1e-12);
    check_close("new lower", hvn.numbers("lower")[i], hv.numbers("lower")[expected[i]], 1e-12);
    check_close("new upper", hvn.numbers("upper")[i], hv.numbers("upper")[expected[i]], 1e-12);
    CHECK(hvn.text("state")[i] == "estimated");
  }

  const grouped_subjects db(11, {0.0, 0.8}, 40, 6, 0.5);
  const lm::fitted_model fb = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), db.table, tight);
  const lm::result_table hvb = fb.hyper_value_table();
  REQUIRE(hvb.row_count() == 80);
  for (std::size_t i = 0; i < 40; ++i) {
    CHECK(hvb.text("state")[i] == "boundary");
    CHECK(std::isnan(hvb.numbers("standard_error")[i]));
    CHECK(std::isnan(hvb.numbers("lower")[i]));
    CHECK(std::isnan(hvb.numbers("upper")[i]));
  }
  for (std::size_t i = 40; i < 80; ++i) {
    CHECK(hvb.text("state")[i] == "estimated");
    CHECK(std::isfinite(hvb.numbers("standard_error")[i]));
    CHECK(hvb.numbers("standard_error")[i] > 0.0);
  }
}

TEST_CASE("after an equation of a hyperparameter: three effects a level") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  et::rng r(99);
  numbers z2(d.y.size());
  for (double& v : z2) v = r.norm();
  lm::data_table t = d.table;
  t.add_column("z2", std::move(z2));

  lm::model_description m;
  auto u = m.effects("u", {.by = "g", .size = 3});
  u.hyper("sd[1]") = lm::intercept_term() + lm::linear_term("in_B");
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::linear_term("z2") +
                      u[1] + u[2] * lm::column("x") + u[3] * lm::column("z2");

  const lm::fitted_model f = lm::fit(m, t, tight);
  CHECK(f.correlation_table().row_count() == 0);
  CHECK(f.correlation_table(lm::correlation_request{}).row_count() == 0);
}

TEST_CASE("after an equation of a hyperparameter: profile") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::interval_request request{.statistic = lm::lrt_statistic{}, .level = 0.95};
  const lm::result_table ci = lm::confidence_intervals(f, d.table, {{"", "u", "sd[1]: in_B"}}, request);
  REQUIRE(ci.row_count() == 1);
  CHECK(ci.text("lower_state")[0] == "found");
  CHECK(ci.text("upper_state")[0] == "found");

  for (const double end : {ci.numbers("lower")[0], ci.numbers("upper")[0]}) {
    const lm::fitted_model held =
        lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B").hold(end)), d.table, tight);
    REQUIRE(held.certificate().state == lm::certificate_state::converged);
    const double lrt = 2.0 * (held.criterion().value - f.criterion().value);
    check_close("profile lrt", lrt, chi2_95, 1e-3);
  }
}

TEST_CASE("after an equation of a hyperparameter: scaled variable") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  const lm::interval_request request{.statistic = lm::lrt_statistic{}, .level = 0.95};
  const lm::result_table ci = lm::confidence_intervals(f, d.table, {{"", "u", "sd[1]: in_B"}}, request);
  REQUIRE(ci.text("lower_state")[0] == "found");
  REQUIRE(ci.text("upper_state")[0] == "found");

  numbers big_B = d.indicator[1];
  for (double& v : big_B) v *= 100.0;
  lm::data_table t = d.table;
  t.add_column("big_B", std::move(big_B));
  const lm::fitted_model f_big = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("big_B")), t, tight);
  const lm::result_table ci_big = lm::confidence_intervals(f_big, t, {{"", "u", "sd[1]: big_B"}}, request);
  REQUIRE(ci_big.row_count() == 1);
  CHECK(ci_big.text("lower_state")[0] == "found");
  CHECK(ci_big.text("upper_state")[0] == "found");
  check_close("scaled lower", ci_big.numbers("lower")[0], ci.numbers("lower")[0] / 100.0, 1e-4);
  check_close("scaled upper", ci_big.numbers("upper")[0], ci.numbers("upper")[0] / 100.0, 1e-4);
}

TEST_CASE("after an equation of a hyperparameter: term tests") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table tt = f.term_test_table();
  const std::size_t r_t = row_of(tt, {{"equation", "u.sd[1]"}, {"term", "linear(in_B)"}});
  const std::size_t r_h = row_of_label(f, "in_B");
  const double ratio = f.hyper_table().numbers("estimate")[r_h] / f.hyper_table().numbers("standard_error")[r_h];
  check_close("wald statistic", tt.numbers("statistic")[r_t], ratio * ratio, 1e-6);
  CHECK(tt.numbers("reference_degrees_of_freedom")[r_t] == 1.0);
  CHECK(tt.text("method")[r_t] == "wald");

  for (std::size_t i = 0; i < tt.row_count(); ++i)
    CHECK_FALSE((tt.text("equation")[i] == "u.sd[1]" && tt.text("term")[i] == "intercept"));

  const std::size_t r_u = row_of(tt, {{"term", "u"}});
  CHECK(std::isnan(tt.numbers("statistic")[r_u]));
  CHECK(tt.text("no_test_because")[r_u].find("changes with the level") != std::string::npos);
}
