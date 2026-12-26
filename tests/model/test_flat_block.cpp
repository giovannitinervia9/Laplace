// flat_law(): lowering, identifiability, held values, refusals and roles of a block without a penalty.
#include "lower_common.hpp"
#include "plan_same_common.hpp"

using namespace plan_same_test;
using namespace lm;

namespace {

namespace le = laplace::engine;
using map = laplace::bijector::scalar_bijector_map;

model_description two_equation_model(bool flat = true) {
  model_description m = with_law("y", named_distrib("gaussian1"));
  auto beta = m.coefficients("beta", {.size = 1});
  if (flat) beta.law(flat_law());
  m.parameter("mu") = intercept_term() + column("x") * beta[1];
  m.parameter("sigma") = intercept_term() + column("z") * beta[1];
  return m;
}

}  // namespace

TEST_CASE("flat block: one coefficient on two columns") {
  const model_description m = two_equation_model();
  const lowered_model low = lower_test::lowered(m);

  const numbers one(6, 1.0);
  const numbers x{1, 2, 3, 4, 5, 6};
  const numbers z{0.5, -1.0, 2.0, 0.0, 1.0, -0.5};
  le::pointwise_node log_link;
  log_link.kind = le::pointwise_node_kind::link;
  log_link.input[0] = 1;
  log_link.link = laplace::bijector::scalar_bijector{map::log};

  le::row_model_spec s;
  s.y = numbers{1.5, 2.0, 0.5, 3.0, 2.5, 1.0};
  s.n_predictors = 2;
  s.n_global = 3;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, z, 1)};
  s.nodes = {log_link};
  s.param_value = {0, 2};

  lower_test::check_same_spec(low.spec, s);
  lower_test::check_coordinates(low, {"mu | intercept | intercept", " | beta | 1", "sigma | intercept | intercept"});
  CHECK(low.coordinates[1].parameters == std::vector<int>{0, 1});

  const lowered_penalties pen = lower_penalties(m, small_table(), low);
  CHECK(pen.blocks.empty());
  CHECK(pen.coordinates.empty());
  check_same("flat", m);
}

TEST_CASE("flat block: the coefficient is told apart, or refused") {
  const std::string same_x =
      "block `beta`: its coefficient `1` has no penalty, and the data cannot tell it from the other coefficients of `x`. "
      "Take `x` out of the other terms";

  {
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto beta = m.coefficients("beta", {.size = 1});
    beta.law(flat_law());
    m.parameter("mu") = intercept_term() + linear_term("x") + column("x") * beta[1];
    validate_test::check_error(m, code::not_identified, same_x);

    m.parameter("sigma") = intercept_term() + column("x") * beta[1];
    validate_test::check_valid(m);

    m.parameter("sigma") = intercept_term() + linear_term("x") + column("x") * beta[1];
    validate_test::check_error(m, code::not_identified, same_x);
  }

  {
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto beta = m.coefficients("beta", {.size = 1});
    beta.law(flat_law());
    m.parameter("mu") = intercept_term() + beta[1];
    validate_test::check_error(
        m, code::not_identified,
        "block `beta`: its coefficient `1` has no penalty, and the data cannot tell it from the other coefficients of the "
        "constant. Take the constant out of the other terms");
  }

  {
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto beta = m.coefficients("beta", {.size = 1});
    beta.law(flat_law());
    auto gamma = m.coefficients("gamma", {.size = 1});
    gamma.law(flat_law());
    m.parameter("mu") = intercept_term() + column("x") * beta[1] + column("x") * gamma[1];
    m.parameter("sigma") = intercept_term() + column("z") * beta[1] + column("z") * gamma[1];
    validate_test::check_error(
        m, code::not_identified,
        "block `gamma`: its coefficient `1` has no penalty, and the data cannot tell it from the other coefficients of `x`, "
        "`z`. Take `x`, `z` out of the other terms");

    m.parameter("sigma") = intercept_term() + column("z") * beta[1] - column("z") * gamma[1];
    validate_test::check_valid(m);
  }
}

TEST_CASE("flat block: held values and refusals") {
  {
    model_description base = two_equation_model();
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto beta = m.coefficients("beta", {.size = 1});
    beta.law(flat_law()).hold("1", 0.5);
    m.parameter("mu") = intercept_term() + column("x") * beta[1];
    m.parameter("sigma") = intercept_term() + column("z") * beta[1];
    const lowered_model low = lower_test::lowered(m);
    CHECK(low.held == std::vector<held_coordinate>{{1, 0.5}});
    lower_test::check_same_spec(low.spec, lower_test::lowered(base).spec);
  }

  {
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto beta = m.coefficients("beta", {.size = 1});
    beta.law(flat_law()).hold("2", 0.5);
    m.parameter("mu") = intercept_term() + column("x") * beta[1];
    validate_test::check_error(m, code::unknown_name, "block `beta`: it has no coefficient `2`; its coefficients are `1`");
  }

  {
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto beta = m.coefficients("beta", {.size = 1});
    beta.hold("1", 0.5);
    m.parameter("mu") = intercept_term() + column("x") * beta[1];
    validate_test::check_error(m, code::not_applicable, "block `beta`: its coefficients have a law and take no held value");
  }

  {
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto u = m.effects("u", {.by = "g", .size = 1});
    u.law(flat_law());
    m.parameter("mu") = intercept_term() + column("x") * u[1];
    validate_test::check_error(m, code::not_applicable,
                               "block `u`: its law is flat, and the effects of the levels of a grouping need a law. Give "
                               "it another law, or put the factor in a linear term");
  }

  {
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto beta = m.coefficients("beta", {.size = 1});
    beta.law(flat_law());
    beta.hyper("sd") = hold_value(1.0);
    m.parameter("mu") = intercept_term() + column("x") * beta[1];
    validate_test::check_error(m, code::not_applicable, "block `beta`: its law is flat and has no hyperparameters");
  }

  {
    validate_test::check_error(
        gaussian(intercept_term() + penalized_term("X", flat_law())), code::not_applicable,
        "parameter `mu`, term `penalized(X)`: `flat` is the law of a whole block without a grouping. Columns "
        "without a penalty go in a linear term");
  }
}

TEST_CASE("flat block: a block with a law in two equations is still refused") {
  const model_description m = two_equation_model(false);
  check_refusal(m, code::unsupported_combination,
                "block `beta`: it has no grouping and is in the equations of 2 parameters: not verified in this version");
}

TEST_CASE("flat block: the roles") {
  const auto role_of_beta = [](const model_plan& p) -> std::optional<coordinate_role> {
    const auto at = std::ranges::find(p.terms, "beta", &planned_term::term);
    REQUIRE(at != p.terms.end());
    return at->role;
  };

  CHECK(role_of_beta(plan_of(two_equation_model())) == integrated);

  model_description m = with_law("y", named_distrib("gaussian1"));
  auto beta = m.coefficients("beta", {.size = 1});
  beta.law(flat_law());
  m.parameter("mu") = intercept_term();
  m.parameter("sigma") = intercept_term() + column("z") * beta[1];
  CHECK(role_of_beta(plan_of(m)) == on_criterion);

  beta.role(integrated);
  CHECK(role_of_beta(plan_of(m)) == integrated);
}
