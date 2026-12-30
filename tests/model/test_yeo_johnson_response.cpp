// Tests of a Yeo-Johnson response in the model layer: description round trip, validation, plan and lowering
// agreement, lowered node kinds, and starting values.
#include <doctest/doctest.h>

#include "start_common.hpp"
#include "plan_same_common.hpp"

#include <string>

namespace {

namespace lm = laplace::model;
namespace le = laplace::engine;
using code = lm::model_error_code;

lm::distrib_description gauss() { return lm::named_distrib("gaussian1"); }
lm::term_sum line() { return lm::intercept_term() + lm::linear_term("x"); }

lm::model_description yeo_johnson_model(const std::string& column = "y", const lm::distrib_description& law = gauss()) {
  lm::model_description m = validate_test::with_law(lm::yeo_johnson_response(column), law);
  m.parameter("mu") = line();
  return m;
}

double at(const start_test::numbers& x, const lm::lowered_model& m, const std::string& equation,
          const std::string& label = "intercept") {
  return x.at(static_cast<std::size_t>(start_test::coordinate(m, equation, label)));
}

}  // namespace

TEST_CASE("yeo_johnson response: description round trip") {
  {
    lm::model_description m;
    m.response(lm::yeo_johnson_response("y"), gauss());
    const std::string text = lm::description_text(m);
    CHECK(text.find("\"kind\": \"yeo_johnson\"") != std::string::npos);
    CHECK(lm::description_from_text(text) == m);
  }
  {
    lm::model_description m;
    m.response(lm::yeo_johnson_response("y"), gauss());
    m.content().response->columns.push_back("y2");
    const std::string text = lm::description_text(m);
    CHECK(text.find("\"kind\": \"yeo_johnson\"") != std::string::npos);
    CHECK(lm::description_from_text(text) == m);
  }
}

TEST_CASE("yeo_johnson response: plan and lowering agree and refuse incompatible combinations") {
  plan_same_test::check_same("alone", yeo_johnson_model());

  lm::model_description m = yeo_johnson_model();
  m.parameter("exponent") = line();
  plan_same_test::check_same("an equation of the exponent", m);

  m = yeo_johnson_model();
  m.parameter("exponent") = lm::intercept_term().hold(0.5);
  plan_same_test::check_same("the exponent held", m);

  const std::string scale = ": the law is that of the transform, whose scale moves with `exponent`";
  plan_same_test::check_both_refuse("truncated", yeo_johnson_model("y", gauss().truncated({.above = -9.0})),
                                    code::unsupported_combination,
                                    "a Yeo-Johnson response with a truncated law" + scale);
  plan_same_test::check_both_refuse("atom", yeo_johnson_model("y", gauss().adjusted_at(1.0)),
                                    code::unsupported_combination,
                                    "a Yeo-Johnson response with a point of mass" + scale);
}

TEST_CASE("yeo_johnson response: validation and lowered nodes") {
  // discrete law is refused
  validate_test::check_error(
      validate_test::with_law(lm::yeo_johnson_response("count"), lm::named_distrib("poisson")),
      code::not_applicable,
      "response: `poisson` is a discrete law, and a Yeo-Johnson transform is continuous");

  // column z in small_table() has negative, zero and positive values
  const lm::model_description m = yeo_johnson_model("z");
  validate_test::check_valid(m);

  const lm::lowered_model low = lower_test::lowered(m);
  REQUIRE(low.spec.response_value >= low.spec.n_predictors);
  REQUIRE(low.spec.contribution_value >= low.spec.n_predictors);
  const auto response_node = static_cast<std::size_t>(low.spec.response_value - low.spec.n_predictors);
  const auto jacobian_node = static_cast<std::size_t>(low.spec.contribution_value - low.spec.n_predictors);
  REQUIRE(response_node < low.spec.nodes.size());
  REQUIRE(jacobian_node < low.spec.nodes.size());
  CHECK(low.spec.nodes[response_node].kind == le::pointwise_node_kind::yeo_johnson_of_data);
  CHECK(low.spec.nodes[jacobian_node].kind == le::pointwise_node_kind::yeo_johnson_log_jacobian);
}

TEST_CASE("yeo_johnson response: starting values") {
  const auto data = start_test::curve_table();
  {
    lm::model_description d = validate_test::with_law(lm::yeo_johnson_response("y"), gauss());
    d.parameter("mu") = lm::intercept_term() + lm::linear_term("t");
    const auto low = lower_test::lowered(d, data);
    const auto starts = start_test::starts_of(d, data);

    lm::model_description plain = validate_test::with_law("y", gauss());
    plain.parameter("mu") = lm::intercept_term() + lm::linear_term("t");
    start_test::check_equal(starts.at(0), start_test::starts_of(plain, data).at(0), 0, 3);
    CHECK(at(starts[0], low, "exponent") == 1.0);
  }
#ifdef LAPLACE_TEST_HAS_FORMULA
  {
    lm::model_description d = validate_test::with_law(lm::yeo_johnson_response("y"), gauss());
    d.parameter("mu") = lm::curve_term("logistic4", "t");
    const auto low = lower_test::lowered(d, data);
    const auto starts = start_test::starts_of(d, data);

    lm::model_description plain = validate_test::with_law("y", gauss());
    plain.parameter("mu") = lm::curve_term("logistic4", "t");
    start_test::check_equal(starts.at(0), start_test::starts_of(plain, data).at(0), 0, 5);
    CHECK(at(starts[0], low, "exponent") == 1.0);
  }
#endif
}
