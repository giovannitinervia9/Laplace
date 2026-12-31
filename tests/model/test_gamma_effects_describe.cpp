// Gamma random effects on the description and penalty side: the block table, the penalty value and gradient, a zero
// coupling, the starting value of phi, refusals of describe_block_law(), and the link check of check().
#include "block_common.hpp"
#include "plan_common.hpp"
#include "refusal_common.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

using namespace block_test;
using code = lm::model_error_code;

namespace {

lm::distrib_description gamma_effect() { return lm::named_distrib("gamma1").transformed(lm::log_map()); }

void refused(code c, const std::string& text, const lm::block_description& block, const std::string& column = {}) {
  check_refused(c, column, text, [&] { lm::describe_block_law(block); });
}

void refused(code c, const std::string& text, const lm::distrib_description& law, int d = 3) {
  refused(c, text, lm::block_description{{law}, labels(d)});
}

}  // namespace

TEST_CASE("gamma effects: the table") {
  const auto t = describe(gamma_effect(), 2);
  REQUIRE(t.laws.size() == 1);
  CHECK(t.laws[0].form == lm::block_law_form::independent);
  CHECK(t.laws[0].law == "log_gamma1");
  CHECK(t.laws[0].location.empty());
  REQUIRE(t.hyperparameters.size() == 1);
  CHECK(t.hyperparameters[0].name == "phi");
  CHECK(t.hyperparameters[0].lower == 0.0);
  CHECK(t.hyperparameters[0].default_link == lm::log_map());

  const auto held_two = describe(gamma_effect().hold("mu", 2.0), 2);
  REQUIRE(held_two.laws.size() == 1);
  CHECK(held_two.laws[0].location == std::vector<double>{std::log(2.0), std::log(2.0)});

  const auto held_one = describe(gamma_effect().hold("mu", 1.0), 2);
  REQUIRE(held_one.laws.size() == 1);
  CHECK(held_one.laws[0].location.empty());
}

TEST_CASE("gamma effects: the penalty is minus the log-density") {
  const auto t = describe(gamma_effect().hold("mu", 1.3), 3);
  const auto terms = lm::make_block_penalty_terms(t, {{0, 1, 2}}, {0}, {0.0});
  REQUIRE(terms.size() == 1);

  const double u = 0.4;
  const double phi = std::exp(u);
  const double s = 1.0 / phi;
  const double m = std::log(1.3);
  const std::vector<double> theta = engine_theta(t, terms[0], {u});
  const std::vector<double> beta = some_coefficients(3);
  const value_and_gradient got = evaluate(terms[0], theta, beta);
  REQUIRE(got.in_beta.size() == 3);

  double hand_value = 0.0;
  std::vector<double> hand_grad(3, 0.0);
  for (std::size_t k = 0; k < 3; ++k) {
    const double w = beta[k] - m;
    hand_value += -(s * std::log(s) - std::lgamma(s) + s * (w - std::exp(w)));
    hand_grad[k] = -s * (1.0 - std::exp(w));
  }

  const double value_error = difference(got.value, hand_value);
  double grad_error = 0.0;
  for (std::size_t k = 0; k < 3; ++k) grad_error = std::fmax(grad_error, difference(got.in_beta[k], hand_grad[k]));
  print_error("gamma effects penalty value", value_error);
  print_error("gamma effects penalty gradient", grad_error);
  CHECK(value_error <= 1e-13);
  CHECK(grad_error <= 1e-13);
}

TEST_CASE("gamma effects: a coupling with correlation zero is the sum of the laws") {
  lm::block_description b{.laws = {gamma_effect(), lm::named_distrib("gaussian1")}, .coordinates = labels(2)};
  b.score_correlation = lm::unstructured_correlation();
  const auto t = lm::describe_block_law(b);
  REQUIRE(t.hyperparameters.size() == 3);
  CHECK(t.hyperparameters[0].name == "a.phi");
  CHECK(t.hyperparameters[1].name == "b.sigma");
  CHECK(t.hyperparameters[2].name == "correlation");

  const auto terms = lm::make_block_penalty_terms(t, {{0, 1}}, {0, 1, 2}, {0.0, 0.0, 0.0});
  REQUIRE(terms.size() == 1);
  const std::vector<double> theta = engine_theta(t, terms[0], {0.4, -0.3, 0.0});
  const std::vector<double> beta = {-0.6, 0.5};
  const value_and_gradient got = evaluate(terms[0], theta, beta);

  const double s = 1.0 / std::exp(0.4);
  const double sigma = std::exp(-0.3);
  const double gamma_part = -(s * std::log(s) - std::lgamma(s) + s * (beta[0] - std::exp(beta[0])));
  const double gaussian_part =
      0.5 * (beta[1] / sigma) * (beta[1] / sigma) + std::log(sigma) + 0.5 * std::log(2.0 * std::numbers::pi);
  const double expected = gamma_part + gaussian_part;
  const double error = difference(got.value, expected);
  print_error("gamma effects coupling at correlation 0", error);
  CHECK(error <= 1e-12);
}

TEST_CASE("gamma effects: the start of phi") {
  const auto t = describe(gamma_effect(), 2);
  const std::vector<double> start = lm::block_start_values(t, {0.5, 0.5});
  REQUIRE(start.size() == 1);
  const double expected = std::log(std::sqrt(1.0 + 2.0 * 0.25) - 1.0);
  const double error = difference(start[0], expected);
  print_error("gamma effects start of phi", error);
  CHECK(error <= 1e-13);
}

TEST_CASE("gamma effects: what is refused by the table") {
  const std::string log_advice =
      ". On a predictor with the link `log`, give `gamma1` transformed by `log`: the exponential of the coefficient, "
      "which multiplies the parameter, has then the law `gamma1`";
  refused(code::unsupported_combination,
          "`gamma1` is a law of positive values, and a coefficient takes any value" + log_advice,
          lm::named_distrib("gamma1"));
  refused(code::unsupported_combination,
          "`gamma1` is the law of a block only when it is transformed by `log`, and here the map is `sqrt`" + log_advice,
          lm::named_distrib("gamma1").transformed(lm::sqrt_map()));
  refused(code::unsupported_combination,
          "`gamma1` transformed by `log` is the law of the coefficients themselves, and takes no weights",
          lm::block_description{{gamma_effect()}, labels(2), 0, {1.0, 2.0}});
  refused(code::unsupported_combination,
          "`gamma1` transformed by `log` is the law of the coefficients themselves, and takes no differences",
          lm::block_description{{gamma_effect()}, labels(3), 1});
  refused(code::invalid_number, "`mu` of `gamma1` is a mean of positive values and cannot be 0",
          gamma_effect().hold("mu", 0.0));
  refused(code::not_applicable,
          "`mu` of `gamma1` is the location of a block of coefficients, which can only be held. Put what is common to "
          "the coefficients in the equation",
          gamma_effect().hyper("mu", lm::estimate_value()));
}

TEST_CASE("gamma effects: the link of the predictor") {
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::random_term("g", {.law = gamma_effect()});
    const std::vector<std::string> r = plan_test::refusals(m);
    REQUIRE(r.size() == 1);
    CHECK(r[0].find("and the link of `mu` is `identity`") != std::string::npos);
  }

  {
    lm::model_description m;
    m.response("count", lm::named_distrib("poisson"));
    m.parameter("mu") = lm::intercept_term() + lm::random_term("g", {.law = gamma_effect()});
    CHECK(plan_test::refusals(m).empty());
  }

  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("a", gamma_effect());
    u.coordinate("b", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + u["a"] + u["b"] * lm::column("x");
    const std::vector<std::string> r = plan_test::refusals(m);
    REQUIRE(r.size() == 1);
    CHECK(r[0].find("coordinate `a`") != std::string::npos);
    CHECK(r[0].find("is `identity`") != std::string::npos);
  }

  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("a", gamma_effect());
    u.coordinate("b", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + u["b"];
    m.parameter("sigma") = lm::intercept_term() + u["a"];
    CHECK(plan_test::refusals(m).empty());
  }
}
