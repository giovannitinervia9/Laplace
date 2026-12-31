// lower_plain_model(), equations for the coefficients of score-driven recursions across all three steps.
#include <doctest/doctest.h>

#ifdef LAPLACE_TEST_HAS_FORMULA

#include "recursion_lowering_common.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <utility>

using namespace lower_test;

namespace {

lm::score_driven_model_term state(lm::score_driven_options o = {}) {
  o.order = "day", o.series = "g";
  return lm::score_driven_term(std::move(o));
}

lm::model_description driven_mean(lm::score_driven_model_term t) { return gaussian(lm::intercept_term() + std::move(t)); }

lm::model_description declared(const std::function<void(lm::recursion_handle&)>& say, bool only_mu = false) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto f = m.score_driven("f", {.order = "day", .series = "g"});
  f.level("mu");
  if (!only_mu) f.level("sigma");
  say(f);
  m.parameter("mu") = lm::intercept_term() + f["mu"];
  if (only_mu)
    m.parameter("sigma") = lm::intercept_term();
  else
    m.parameter("sigma") = lm::intercept_term() + f["sigma"];
  return m;
}

void check_builds(const lm::lowered_model& m) {
  CHECK_NOTHROW(le::build_row_model(m.spec, static_cast<int>(m.spec.param_value.size())));
}

int coordinate_of(const lm::lowered_model& m, const std::string& equation, const std::string& label) {
  for (std::size_t j = 0; j < m.coordinates.size(); ++j)
    if (m.coordinates[j].equation == equation && m.coordinates[j].label == label) return static_cast<int>(j);
  FAIL("no such coordinate: " << equation << " | " << label);
  return -1;
}

void check_two_state_lags(const std::string& coef_name) {
  const auto m = lowered(
      driven_mean(state({.state_lags = 2}).coefficient(coef_name, lm::intercept_term() + lm::linear_term("x"))));
  const le::row_recursion& r = m.spec.reduction.recursion;
  REQUIRE(m.recursion);
  REQUIRE(m.recursion->coefficients.size() == 3);
  const int kappa = m.recursion->coefficients[0].coordinate;
  CHECK(kappa >= 0);
  CHECK(m.spec.n_predictors == 4);
  CHECK(r.step == 1);
  CHECK(r.step_slot == codes{kappa, -1, -1});
  CHECK(m.spec.charts.empty());
  REQUIRE(m.spec.nodes.size() == 4);
  CHECK(m.spec.nodes[0].kind == le::pointwise_node_kind::link);
  CHECK(m.spec.nodes[0].input[0] == 1);
  CHECK(m.spec.nodes[0].link.map == laplace::bijector::scalar_bijector_map::log);
  CHECK(m.spec.nodes[1].kind == le::pointwise_node_kind::link);
  CHECK(m.spec.nodes[1].input[0] == 2);
  CHECK(m.spec.nodes[1].link.map == laplace::bijector::scalar_bijector_map::atanh);
  CHECK(m.spec.nodes[2].kind == le::pointwise_node_kind::link);
  CHECK(m.spec.nodes[2].input[0] == 3);
  CHECK(m.spec.nodes[2].link.map == laplace::bijector::scalar_bijector_map::atanh);
  CHECK(m.spec.nodes[3].kind == le::pointwise_node_kind::formula);
  REQUIRE(r.step_start_value.size() == 3);
  CHECK(r.step_start_value.at(0).value == -1);
  CHECK(r.step_start_value.at(1).value == 5);
  CHECK(r.step_start_value.at(2).value == -1);
  CHECK(m.recursion->coefficients[0].name == "kappa[1]");
  CHECK(m.recursion->coefficients[0].equation == "mu.kappa[1]");
  CHECK(m.recursion->coefficients[0].predictor == -1);
  CHECK(m.recursion->coefficients[1].name == "xi[1]");
  CHECK(m.recursion->coefficients[1].equation == "mu.xi[1]");
  CHECK(m.recursion->coefficients[1].predictor == 2);
  CHECK(m.recursion->coefficients[2].name == "xi[2]");
  CHECK(m.recursion->coefficients[2].equation == "mu.xi[2]");
  CHECK(m.recursion->coefficients[2].predictor == 3);
  CHECK(decided(m, "mu", "", "The equation of `xi[1]` moves `xi[1]` alone, and that of `xi[2]` moves both."));
  check_builds(m);
}

}  // namespace

TEST_CASE("recursion equations lowering: two lags of the score") {
  const auto m = lowered(
      driven_mean(state({.score_lags = 2}).coefficient("kappa[1]", lm::intercept_term() + lm::linear_term("x"))));
  const le::row_recursion& r = m.spec.reduction.recursion;
  REQUIRE(m.recursion);
  REQUIRE(m.recursion->coefficients.size() == 3);
  const int a = coordinate_of(m, "mu.kappa[2]", "intercept");
  const int b = coordinate_of(m, "mu.xi[1]", "intercept");
  CHECK(m.spec.n_predictors == 3);
  CHECK(r.step == 1);
  CHECK(r.step_value == codes{2, -1, -1});
  CHECK(r.step_slot == codes{-1, a, b});
  CHECK(chart_slots(m.spec) == std::vector<codes>{{b}});
  CHECK(r.step_start_value.empty());
  CHECK(m.recursion->coefficients[0].predictor == 2);
  CHECK(m.recursion->coefficients[1].coordinate == a);
  CHECK(m.recursion->coefficients[2].coordinate == b);
  check_builds(m);
}

TEST_CASE("recursion equations lowering: two lags of the state") { check_two_state_lags("xi[1]"); }

TEST_CASE("recursion equations lowering: the same with xi[2] that has the equation") { check_two_state_lags("xi[2]"); }

TEST_CASE("recursion equations lowering: two levels") {
  const auto m = lowered(declared([](auto& f) {
    f.level("mu").coefficient("kappa[1]", lm::intercept_term() + lm::linear_term("x"));
    f.level("sigma").coefficient("xi[1]", lm::intercept_term() + lm::random_term("g"));
  }));
  const le::row_recursion& r = m.spec.reduction.recursion;
  REQUIRE(m.recursion);
  REQUIRE(m.recursion->coefficients.size() == 4);
  CHECK(m.spec.n_predictors == 4);
  CHECK(r.step == 2);
  CHECK(r.step_value == codes{2, -1, -1, 5});
  REQUIRE(m.spec.nodes.size() == 2);
  CHECK(m.spec.nodes[0].link.map == laplace::bijector::scalar_bijector_map::log);
  CHECK(m.spec.nodes[1].link.map == laplace::bijector::scalar_bijector_map::atanh);
  const int mu_xi = m.recursion->coefficients[1].coordinate;
  CHECK(mu_xi >= 0);
  CHECK(chart_slots(m.spec) == std::vector<codes>{{mu_xi}});
  CHECK(m.recursion->coefficients[0].predictor == 2);
  CHECK(m.recursion->coefficients[1].predictor == -1);
  CHECK(m.recursion->coefficients[2].predictor == -1);
  CHECK(m.recursion->coefficients[3].predictor == 3);
  check_builds(m);
}

TEST_CASE("recursion equations lowering: a cross coefficient, a circle and a gap") {
  SUBCASE("a circle of levels") {
    const auto m = lowered(declared([](auto& f) {
      f.level("mu")
          .level_of("sigma", {1})
          .coefficient("xi[1]", lm::intercept_term() + lm::linear_term("x"))
          .coefficient("xi[sigma, 1]", lm::intercept_term() + lm::linear_term("x"));
      f.level("sigma").level_of("mu", {1});
    }));
    const le::row_recursion& r = m.spec.reduction.recursion;
    REQUIRE(m.recursion);
    CHECK(m.spec.n_predictors == 4);
    CHECK(r.step == 2);
    CHECK(m.spec.charts.empty());
    bool saw_own = false, saw_cross = false;
    for (std::size_t e = 0; e < m.recursion->coefficients.size(); ++e) {
      const auto& c = m.recursion->coefficients[e];
      if (c.equation == "mu.xi[1]" || c.equation == "mu.xi[sigma, 1]") {
        CHECK(r.step_value.at(e) >= 0);
        CHECK(r.step_value.at(e) < 4);
        CHECK(c.predictor == r.step_value.at(e));
        if (c.equation == "mu.xi[1]") saw_own = true;
        if (c.equation == "mu.xi[sigma, 1]") saw_cross = true;
      }
    }
    CHECK(saw_own);
    CHECK(saw_cross);
    check_builds(m);
  }
  SUBCASE("a gap in own state lags") {
    const auto m = lowered(declared([](auto& f) {
      f.level("mu").level_of("mu", {2, 4}).coefficient("xi[2]", lm::intercept_term() + lm::linear_term("x"));
    }, true));
    const le::row_recursion& r = m.spec.reduction.recursion;
    REQUIRE(m.recursion);
    REQUIRE(m.recursion->coefficients.size() == 3);
    CHECK(m.spec.n_predictors == 3);
    CHECK(r.step == 2);
    CHECK(m.spec.charts.empty());
    CHECK(r.step_value.at(1) >= 0);
    CHECK(r.step_value.at(1) < 3);
    CHECK(m.recursion->coefficients[1].predictor == r.step_value.at(1));
    CHECK(r.step_value.at(2) == -1);
    CHECK(r.terms.at(2).slot >= 0);
    CHECK(m.recursion->coefficients[2].coordinate == r.terms.at(2).slot);
    check_builds(m);
  }
}

TEST_CASE("recursion equations lowering: one predictor in place of two") {
  lm::model_description d;
  d.response("y", lm::named_distrib("student_t1").hold("nu", 5.0));
  d.parameter("mu") =
      lm::intercept_term() + state().coefficient("kappa[1]", lm::intercept_term() + lm::linear_term("x"));
  const auto m = lowered(d);
  const le::row_recursion& r = m.spec.reduction.recursion;
  REQUIRE(m.recursion);
  CHECK(m.spec.n_predictors == 4);
  CHECK(r.step == 1);
  CHECK(r.step_slot.at(0) == -1);
  CHECK(r.step_slot.at(1) >= 0);
  CHECK(r.step_value == codes{3, -1});
  CHECK(m.recursion->coefficients[0].predictor == 3);
  CHECK(m.recursion->coefficients[1].coordinate == r.step_slot.at(1));
  check_builds(m);
}

TEST_CASE("recursion equations lowering: equations without a constant") {
  const lm::data_table table = small_table();
  numbers x(static_cast<std::size_t>(table.rows()));
  table.read_column("x", x);
  double sx = 0.0, sx2 = 0.0;
  for (double v : x) sx += v, sx2 += v * v;
  const double expected_w = sx / sx2;

  const auto check_x = [&](const std::string& label, const lm::lowered_model& m, int step) {
    CAPTURE(label);
    const le::row_recursion& r = m.spec.reduction.recursion;
    CHECK(r.step == step);
    REQUIRE(!r.step_start_value.empty());
    const le::row_step_start_value& ssv = r.step_start_value.at(0);
    CHECK(ssv.on_coordinates);
    REQUIRE(ssv.coordinate.size() == 1);
    REQUIRE(ssv.weight.size() == 1);
    CHECK(ssv.coordinate[0] == coordinate_of(m, "mu.kappa[1]", "x"));
    const double rel = std::fabs(ssv.weight[0] - expected_w) / std::fmax(1.0, std::fabs(expected_w));
    CHECK(rel < 1e-14);
    check_builds(m);
  };
  check_x("step 0", lowered(driven_mean(state().coefficient("kappa[1]", lm::linear_term("x")))), 0);
  check_x("step 1", lowered(driven_mean(state({.score_lags = 2}).coefficient("kappa[1]", lm::linear_term("x")))), 1);
  check_x("step 2",
          lowered(declared([](auto& f) { f.level("mu").coefficient("kappa[1]", lm::linear_term("x")); })), 2);

  const auto re = lowered(driven_mean(state().coefficient("kappa[1]", lm::random_term("g"))));
  REQUIRE(!re.spec.reduction.recursion.step_start_value.empty());
  CHECK(re.spec.reduction.recursion.step_start_value.at(0).on_coordinates);
  CHECK(re.spec.reduction.recursion.step_start_value.at(0).coordinate.empty());
  CHECK(re.spec.reduction.recursion.step_start_value.at(0).weight.empty());
  check_builds(re);

  const auto full =
      lowered(driven_mean(state().coefficient("kappa[1]", lm::linear_term("g", {.coding = lm::factor_coding::full}))));
  REQUIRE(!full.spec.reduction.recursion.step_start_value.empty());
  const auto& full_ssv = full.spec.reduction.recursion.step_start_value.at(0);
  CHECK(full_ssv.on_coordinates);
  CHECK(full_ssv.coordinate.size() == 3);
  REQUIRE(full_ssv.weight.size() == 3);
  for (const double v : full_ssv.weight) CHECK(std::fabs(v - 1.0) < 1e-14);
  check_builds(full);
}

TEST_CASE("recursion equations lowering: refusals") {
  lm::model_description d;
  d.response("y", lm::named_distrib("student_t1").hold("nu", 5.0));
  d.parameter("mu") = lm::intercept_term() +
                      state({.state_lags = 2}).coefficient("xi[1]", lm::intercept_term() + lm::linear_term("x"));
  check_refused(
      d, code::capacity_exceeded,
      "the model needs 5 linear predictors and a score-driven recursion holds 4: 3 for the equations of the model "
      "and the parameters held, and 2 for the coefficients of the recursion that have an equation: `mu.xi[1]` and "
      "`mu.xi[2]`. The coefficients of the past states of a level are on one scale, and each takes one when one of "
      "them has an equation. Leave the coefficients constant");

  const lm::model_description held = driven_mean(
      state({.state_lags = 2}).coefficient("xi[1]", lm::intercept_term().hold(0.5) + lm::linear_term("x")));
  const std::vector<std::int64_t> rows = lm::validate(held, small_table());
  bool threw = false;
  try {
    (void)lm::lower_plain_model(held, small_table(), rows);
  } catch (const lm::model_error& error) {
    threw = true;
    CHECK(static_cast<int>(error.code()) == static_cast<int>(code::not_applicable));
    CHECK(std::string(error.what()).find("it cannot be held alone") != std::string::npos);
  }
  CHECK(threw);
}

#endif
