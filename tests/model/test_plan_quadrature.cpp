// check() and fit_options_text() for the option `integral` (adaptive_quadrature): refusals, defaults, and text round trip.
#include "plan_common.hpp"

using namespace plan_test;

namespace {

lm::model_description one_effect() {
  return gaussian(lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                  lm::random_term("g"));
}

template <class F>
lm::fit_options with(F&& set) {
  lm::fit_options o;
  set(o);
  return o;
}

lm::fit_options with_integral(std::optional<int> points = std::nullopt) {
  return with([&](auto& o) { o.integral = lm::adaptive_quadrature{.points = points}; });
}

void check_contains(const lm::model_description& m, const lm::fit_options& o, const std::string& piece) {
  const std::string text = accepted(m, small_table(), o);
  CAPTURE(text);
  CAPTURE(piece);
  CHECK_FALSE(text.empty());
  CHECK(text.find(piece) != std::string::npos);
}

}  // namespace

TEST_CASE("plan quadrature: refusals") {
  check_contains(one_effect(), with_integral(2), "`points` goes from 3 to 100");
  check_contains(one_effect(), with_integral(101), "`points` goes from 3 to 100");

  check_contains(gaussian(lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion)),
                 with_integral(), "the model has none");

  check_contains(gaussian(lm::intercept_term().role(lm::on_criterion) + lm::random_term("g") + lm::random_term("h")),
                 with_integral(), "the model has 2");

  check_contains(gaussian(lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                          lm::random_term("g", {"1", "x", "z"})),
                 with_integral(), "here each level has 3 effects");

  check_contains(gaussian(lm::intercept_term().role(lm::on_criterion) + lm::smooth_term("x") + lm::random_term("g")),
                 with_integral(), "have a law too, which joins the groups");

  check_contains(gaussian(lm::intercept_term() + lm::linear_term("x") + lm::random_term("g")), with_integral(),
                 "the restricted likelihood integrates also");

  check_contains(gaussian(lm::intercept_term().role(lm::on_criterion) +
                          lm::random_term("g", {.law = lm::named_distrib("laplace1").hold("sigma", 1.0)})),
                 with_integral(), "the points take effects with a smooth law of one number");

  check_contains(gaussian(lm::intercept_term().role(lm::on_criterion) +
                          lm::random_term("g", {"1", "x"}, {.law = lm::mvstudent_distrib().hold("nu", 5.0)})),
                 with_integral(), "the points take effects with a smooth law of one number");

  check_contains(one_effect(), with([](auto& o) {
                   o.integral = lm::adaptive_quadrature{};
                   o.determinant_information = lm::information_kind::observed;
                 }),
                 "the criterion has no determinant");

  check_contains(gaussian(lm::intercept_term() + lm::random_term("g", {.hyper = {{"sd", lm::hold_value(0.5)}}})),
                 with([](auto& o) {
                   o.method = lm::fit_method::penalized_likelihood;
                   o.integral = lm::adaptive_quadrature{};
                 }),
                 "the penalized likelihood has no integral");

  check_contains(gaussian(lm::intercept_term().role(lm::on_criterion) + lm::score_driven_term({.order = "x"}) +
                          lm::random_term("g")),
                 with_integral(), "a score-driven recursion");

  check_contains(one_effect(), with([](auto& o) {
                   o.integral = lm::adaptive_quadrature{};
                   o.device = lm::device_kind::gpu;
                 }),
                 "on the processor only");
}

TEST_CASE("plan quadrature: defaults") {
  CHECK(plan_of(one_effect(), small_table(), with_integral()).options.integral_points == 15);
  CHECK(plan_of(one_effect(), small_table(), with_integral(7)).options.integral_points == 7);
  CHECK(plan_of(one_effect(), small_table()).options.integral_points == 0);

  const lm::model_description two_effects =
      gaussian(lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
               lm::random_term("g", {"1", "x"}));
  CHECK(plan_of(two_effects, small_table(), with_integral()).options.integral_points == 9);
  CHECK(plan_of(two_effects, small_table(), with_integral(7)).options.integral_points == 7);
}

TEST_CASE("plan quadrature: text") {
  const lm::fit_options with_nine = with_integral(9);
  const std::string text_nine = lm::fit_options_text(with_nine);
  CAPTURE(text_nine);
  CHECK(text_nine.find("\"integral\"") != std::string::npos);
  CHECK(text_nine.find("\"points\": 9") != std::string::npos);
  CHECK(lm::fit_options_from_text(text_nine) == with_nine);

  const lm::fit_options with_default = with_integral();
  const std::string text_default = lm::fit_options_text(with_default);
  CAPTURE(text_default);
  CHECK(text_default.find("\"integral\"") != std::string::npos);
  CHECK(lm::fit_options_from_text(text_default) == with_default);
}
