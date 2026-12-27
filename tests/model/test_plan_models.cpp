// check() on the models of description_models.hpp, each against a plan counted by hand.
#include "plan_common.hpp"

using namespace plan_test;

namespace {

struct expected_plan {
  std::string model;
  std::string form;
  std::int64_t predictors, nodes, parameters, on_criterion;
  std::size_t hyperparameters;
};

lm::model_description model_of(const std::string& name) {
  for (const auto& [other, make] : model_description_test::all_models())
    if (other == name) {
      lm::model_description m = make();
      model_tables::add_response(name, m);
      return m;
    }
  FAIL("no model " << name);
  return {};
}

}  // namespace

TEST_CASE("plan: the models that are fitted, with what they use") {
  // The numbers on the criterion are the coefficients of the parameters that are not locations, those of points of mass
  // and of recursions, and the hyperparameters that are estimated.
  const std::vector<expected_plan> plans = {
      {"linear_regression", "plain", 2, 1, 2, 1, 0},
      {"additive", "plain", 2, 2, 2, 3, 2},
      {"crossed_effects", "plain", 2, 1, 2, 3, 2},
      {"lasso_held", "plain", 2, 1, 2, 1, 1},
      {"nonlinear_curve", "plain", 4, 3, 2, 2, 1},
      {"interval_censored", "windowed", 2, 2, 2, 2, 0},
      {"zero_inflated", "inflated", 3, 2, 3, 3, 0},
      {"copula", "", 9, 5, 9, 9, 0},
      {"smooth_of_predictor", "plain", 2, 3, 2, 2, 1},
      {"box_cox_shared_effects", "plain", 3, 3, 2, 5, 3},
      {"bradley_terry", "plain", 1, 1, 1, 1, 1},
      {"correlation_of_mean", "", 10, 6, 9, 7, 0}};
  for (const expected_plan& e : plans) {
    CAPTURE(e.model);
    const lm::model_description m = model_of(e.model);
    const std::string why = accepted(m, model_tables::table_of(e.model));
    CHECK(why == "");
    if (!why.empty()) continue;
    const lm::model_plan p = plan_of(m, model_tables::table_of(e.model));
    CHECK(p.route == lm::fit_route::marginal_criterion);
    if (!e.form.empty()) CHECK(p.law.form == e.form);
    CHECK(p.law.windowed == (e.form == "windowed"));
    CHECK(p.step == lm::recursion_step_choice::none);
    CHECK(count_of(p, "linear predictors") == e.predictors);
    CHECK(count_of(p, "nodes") == e.nodes);
    CHECK(count_of(p, "parameters of the law") == e.parameters);
    CHECK(count_of(p, "numbers on the criterion") == e.on_criterion);
    CHECK(p.hyperparameters.size() == e.hyperparameters);
    CHECK(p.rows.size() == 8);
    CHECK(p == plan_of(m, model_tables::table_of(e.model)));  // a second call decides the same
  }
}

TEST_CASE("plan: the models that this version does not fit, each with its reasons") {
  const auto check_model = [](const char* name, const std::vector<std::string>& expected) {
    CAPTURE(name);
    CHECK(refusals(model_of(name), model_tables::table_of(name)) == expected);
  };
  check_model("lasso_candidates", {"102: option `selection`: `lambda` of `penalized(X)` has candidate values, and no rule "
                                   "chooses among them. Set it to `marginal_criterion_rule()`, `cross_validation()` or "
                                   "`information_criterion()`"});
  check_model("hidden_states", {"107: the model needs 5 linear predictors and a chain of 2 states holds 4: 2 for `mu`, 2 for "
                                "`sigma`, 1 for the states. Share a parameter between the components, or use fewer of them"});
  check_model("latent_classes", {"107: the model needs 5 linear predictors and latent classes hold 4: 3 for `mu`, 2 for the "
                                 "weights. Share a parameter between the components, or use fewer of them"});
  for (const char* name : {"score_driven_scale", "joint_recursion"})
    check_model(name, {"108: response: `student_t1`: the parameter `nu` held in the form `plain` for a score-driven recursion: "
                       "not verified in this version. Give the parameter an equation, or hold it in a model of plain rows"});
  // the rest of the text names the laws of the build that have a unit
  const std::vector<std::string> no_unit = refusals(model_of("break_points"), model_tables::table_of("break_points"));
  REQUIRE(no_unit.size() == 1);
  CHECK(no_unit[0].starts_with("112: no compiled unit fits break-points with the law `gaussian1`"));
  check_model("coupled_effects", {"108: block `hospital`: its coordinates are joined by a coupling, which has no compiled "
                                  "penalty in this version"});
  check_model("random_walk_levels",
              {"108: block `year`: effects that depend on each other across the levels are not verified on the marginal "
               "criterion in this version. Hold every hyperparameter and use `method = penalized_likelihood`"});
  check_model("joint_selection",
              {"108: terms joined as `selection`: the law `group_lasso` is not on the marginal criterion in this version: its "
               "kink is radial. Use `method = penalized_likelihood`, with every hyperparameter held"});
}

TEST_CASE("plan: an invalid description gives the errors of validate() and no other") {
  const lm::model_description m = gaussian(lm::intercept_term() + lm::linear_term("w") + lm::random_term("x"));
  std::string valid, planned;
  try {
    lm::validate(m, small_table());
  } catch (const lm::model_validation_error& e) {
    valid = e.what();
  }
  try {
    lm::check(m, small_table());
  } catch (const lm::model_validation_error& e) {
    planned = e.what();
  }
  CHECK(!valid.empty());
  CHECK(planned == valid);
}
