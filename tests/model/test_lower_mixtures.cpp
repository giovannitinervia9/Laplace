// Mixtures and latent classes: the models that the engine's tests write by hand, rebuilt from a description, then the names,
// the equations that the components share, and what is refused.
#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include <doctest/doctest.h>

#include "../engine/mixture_common.hpp"
#include "latent_lowering_common.hpp"

#include <laplace/model/penalty_lowering.hpp>

using namespace lower_test;

namespace {

lm::distrib_description law(const std::string& name) { return lm::named_distrib(name); }

const std::vector<int> shared_sigma = {0, 2, 1, 3};  // the predictors when sigma stands before the second mean

}  // namespace

TEST_CASE("lowering: mixtures written by hand for the engine") {
  const le::row_model_spec poisson = mixture_test::poisson_mixture_spec(60, 5, 11);
  check_same_model(lowered(shared_effects(law("poisson").mixture(2)), table_of(poisson, 1)), poisson);

  le::row_model_spec s = mixture_test::gaussian_mixture_spec(60, 5, 12);
  lm::data_table t = table_of(s, 1);
  t.add_column("w", s.design[5].value);
  lm::model_description m;
  m.response("y", law("gaussian1").mixture(2));
  auto u = m.effects("u", {.by = "g", .size = 1});
  m.parameter("mu").component(1) = lm::intercept_term() + lm::linear_term("x") + u[1];
  m.parameter("mu").component(2) = lm::intercept_term() + u[1];
  m.component_weight() = lm::intercept_term() + lm::linear_term("w");
  reorder(s, shared_sigma, {0, 1, 3, 2, 4, 5});
  check_same_model(lowered(m, t), s);
}

TEST_CASE("lowering: latent classes written by hand for the engine") {
  const le::row_model_spec p2 = latent_class_test::latent_reference_spec("p2");
  check_same_model(lowered(shared_effects(law("poisson").latent_classes(2, {.by = "g"})), table_of(p2, 1)), p2);

  le::row_model_spec g2 = latent_class_test::latent_reference_spec("g2");
  const lm::data_table t = table_of(g2, 1);
  reorder(g2, shared_sigma, {0, 1, 3, 4, 2, 5});
  check_same_model(lowered(shared_effects(law("gaussian1").latent_classes(2, {.by = "g"})), t), g2);

  // the second and the third class read one value, through two links
  const le::row_model_spec p3 = latent_class_test::latent_reference_spec("p3");
  lm::model_description m;
  m.response("y", law("poisson").latent_classes(3, {.by = "g"}));
  const lm::term_sum u = m.value("u", lm::random_term("g"));
  const lm::term_sum second = m.value("second", lm::intercept_term() + lm::linear_term("x") + u);
  m.parameter("mu").component(1) = lm::intercept_term() + lm::linear_term("x") + u;
  m.parameter("mu").component(2) = second;
  m.parameter("mu").component(3).link(lm::identity_map()) = second;
  const auto l = lowered(m, table_of(p3, 1));
  check_same_model(l, p3);
  CHECK(l.coordinates[2].parameters == std::vector<int>{1, 2});
}

TEST_CASE("lowering: the names of the equations of a mixture, and what each coordinate feeds") {
  lm::model_description m;
  m.response("y", law("gaussian1").mixture(3));
  m.parameter("mu").per_component() = lm::intercept_term();
  m.parameter("mu").component(2) = lm::intercept_term() + lm::linear_term("x");
  m.component_weight() = lm::intercept_term() + lm::linear_term("z");
  m.component_weight(2) = lm::intercept_term();
  const auto l = lowered(m);
  check_coordinates(l, {"mu[1] | intercept | intercept", "sigma | intercept | intercept", "mu[2] | intercept | intercept",
                        "mu[2] | linear(x) | x", "mu[3] | intercept | intercept",
                        "component_weight[1] | intercept | intercept", "component_weight[1] | linear(z) | z",
                        "component_weight[2] | intercept | intercept"});
  CHECK(parameter_lines(l) == labels{"mu 1 0", "sigma 1 0", "mu 2 0", "sigma 2 0", "mu 3 0", "sigma 3 0",
                                     "component_weight 1 0", "component_weight 2 0"});
  CHECK(l.coordinates[1].parameters == std::vector<int>{1, 3, 5});
  CHECK(l.coordinates[7].parameters == std::vector<int>{7});
  CHECK(l.spec.param_value == std::vector<int>{0, 6, 2, 6, 3, 6, 4, 5});
  CHECK(static_cast<int>(l.spec.reduction.kind) == static_cast<int>(le::row_reduction_kind::sum));
}

#ifdef LAPLACE_TEST_HAS_FORMULA  // a sum with the value of a parameter is a formula
TEST_CASE("lowering: a parameter held in a mixture is one predictor, and a component reads its own parameters") {
  lm::model_description m;
  m.response("y", law("student_t1").hold("nu", 5.0).mixture(2));
  m.parameter("mu").per_component() = lm::intercept_term();
  m.parameter("sigma").per_component() = lm::intercept_term() + m.parameter("mu").value();
  const auto l = lowered(m);
  CHECK(l.spec.n_predictors == 6);  // two means, two constants of sigma, nu, the weight
  CHECK(l.spec.param_value[2] == l.spec.param_value[5]);
  CHECK(l.parameters[5].held == 5.0);
  CHECK(l.parameters[5].component == 2);
  CHECK(l.coordinates[0].parameters == std::vector<int>{0, 1});  // the first mean feeds the first sigma
  CHECK(l.coordinates[2].parameters == std::vector<int>{3, 4});

  m.parameter("sigma").per_component() = lm::intercept_term() + m.parameter("mu").component(1).value();
  CHECK(lowered(m).coordinates[0].parameters == std::vector<int>{0, 1, 4});
}
#endif

TEST_CASE("lowering: latent classes without effects of their grouping") {
  lm::model_description m;
  m.response("count", law("poisson").latent_classes(2, {.by = "g"}));
  m.parameter("mu").per_component() = lm::intercept_term();
  const auto l = lowered(m);
  CHECK(l.spec.latent_classes == 2);
  CHECK(l.spec.group == std::vector<int>{0, 0, 1, 1, 2, 2});
  CHECK(l.spec.group_width == 1);
  CHECK(l.held == std::vector<lm::held_coordinate>{{3, 0.0}, {4, 0.0}, {5, 0.0}});
  check_coordinates(l, {"mu[1] | intercept | intercept", "mu[2] | intercept | intercept",
                        "component_weight[1] | intercept | intercept", " |  | ", " |  | ", " |  | "});
  CHECK(decided(l, "", "", "No term has effects of `g`, the grouping of the latent classes: the engine needs one coordinate for "
                           "each of its levels, which is held at 0 and is not a parameter of the model."));
  // what a user sees: three coefficients, their terms, and no effect or penalty of `g`
  labels seen;
  for (const lm::lowered_coordinate& c : l.coordinates)
    if (!c.placeholder) seen.push_back(c.equation);
  CHECK(seen == labels{"mu[1]", "mu[2]", "component_weight[1]"});
  CHECK(l.terms.size() == 3);
  for (const lm::lowered_term& t : l.terms) CHECK(t.grouping == -1);
  for (std::size_t k = 3; k < 6; ++k) CHECK(l.coordinates[k] == lm::lowered_coordinate{.placeholder = true});
  CHECK(lm::lower_penalties(m, small_table(), l).blocks.empty());

  // with effects of the grouping there is nothing to add
  m.parameter("mu").per_component() = lm::intercept_term() + m.value("u", lm::random_term("g"));
  for (const lm::lowered_coordinate& c : lowered(m).coordinates) CHECK(!c.placeholder);
  CHECK_NOTHROW(le::build_row_model(l.spec, 3));
}

TEST_CASE("lowering: what mixtures and latent classes do not hold is refused") {
  const auto classes = [](const std::string& name, int count) {
    lm::model_description m;
    m.response(name == "poisson" ? "count" : "y", law(name).latent_classes(count, {.by = "g"}));
    m.parameter("mu").per_component() = lm::intercept_term();
    return m;
  };
  check_refused(classes("poisson", 3), code::capacity_exceeded,
                "the model needs 5 linear predictors, 2 of them for the probabilities of the classes, and with 3 latent classes "
                "the engine holds 4 in this version. Share a parameter between the components, or use fewer of them");
  check_refused(classes("gaussian1", 4), code::capacity_exceeded,
                "the law has 11 parameters, 3 of them for the probabilities of the classes, and with 4 latent classes the engine "
                "holds 8 in this version. Use fewer components, or a law with fewer parameters");

  lm::model_description m = classes("poisson", 2);
  // a value alone is refused as the sum is, which needs the component for formulas
  m.component_weight() = m.parameter("mu").component(1).value();
  const std::string of_weight = "equation of `component_weight[1]`: the weight of a latent class is a sum of terms linear in their "
                                "coefficients, without formulas, curves, smooths of a value and values of parameters";
  check_refused(m, code::unsupported_combination, of_weight);
  m.component_weight() = lm::intercept_term() + m.parameter("mu").component(1).value();
  check_refused(m, code::unsupported_combination, of_weight);

  lm::model_description shared;
  shared.response("y", law("gaussian1").mixture(2));
  shared.parameter("mu").per_component() = lm::intercept_term();
  shared.parameter("sigma") = lm::intercept_term() + shared.parameter("mu").value();
  check_refused(shared, code::unsupported_combination,
                "equation of `sigma`, term `value(mu)`: `mu` differs between the components, and an equation that they share "
                "reads it. Say which component is read, as in `component(1).value()`, or give each component an equation of its "
                "own");

  lm::model_description driven;
  driven.response("y", law("gaussian1").mixture(2));
  driven.parameter("mu").per_component() = lm::intercept_term();
  driven.parameter("sigma") = lm::intercept_term() + lm::score_driven_term({.order = "x"}).named("state");
  check_refused(driven, code::unsupported_combination,
                "equation of `sigma`, term `state`: a recursion driven by scores does not go with a mixture in this version");
}
