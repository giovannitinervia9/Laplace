// The counts of check() against the engine's model that lower_plain_model() builds, for the models that both take.
#include "plan_same_common.hpp"

using namespace plan_same_test;

namespace {

void check_counts(const lm::model_description& m, const lm::data_table& data = small_table()) {
  const lm::model_plan p = plan_of(m, data);
  check_same_counts(p, lm::lower_plain_model(m, data, p.rows).spec);
}

}  // namespace

TEST_CASE("plan counts: those of the engine's model, for the models of the descriptions") {
  // refused by one of the two, and why: a new disagreement has no line here
  const std::map<std::string, std::string> refused = {
      {"lasso_candidates", "check: the default rule, an information criterion, is not in this version"},
      {"score_driven_scale", "check: `nu` held beside a recursion is not verified"},
      {"joint_recursion", "check: `nu` held beside a recursion is not verified"},
      {"random_walk_levels", "check: a law across the levels is not verified on the marginal criterion"},
      {"joint_selection", "check: a radial kink is not on the marginal criterion"},
      {"smooth_of_predictor", "lowering: without `range`, which lower_model_with_ranges() finds"},
      {"hidden_states", "both"}, {"latent_classes", "both"}, {"break_points", "check: no unit fits a break-point term"}, {"coupled_effects", "both"}};
  for (const auto& [name, make] : model_description_test::all_models()) {
    CAPTURE(std::string(name));
    lm::model_description m = make();
    model_tables::add_response(name, m);
    const lm::data_table data = model_tables::table_of(name);
    const std::string by_check = accepted(m, data);
    std::string by_lowering;
    try {
      lm::lower_penalties(m, data, lm::lower_plain_model(m, data, lm::validate(m, data)));
    } catch (const lm::model_error& error) {
      if (lacks_formulas(error)) continue;
      by_lowering = error.what();
    }
    const auto known = refused.find(std::string(name));
    const std::string who = known == refused.end() ? "" : known->second;
    CHECK(by_check.empty() == (who.empty() || who.starts_with("lowering")));
    CHECK(by_lowering.empty() == (who.empty() || who.starts_with("check")));
    if (who.empty() && by_check.empty() && by_lowering.empty()) check_counts(m, data);
  }
}

TEST_CASE("plan counts: those of the engine's model, for candidate values with a rule") {
  lm::fit_options o;
  o.selection = lm::marginal_criterion_rule();
  check_same("lasso_candidates", model_description_test::lasso_candidates(), model_tables::table_of("lasso_candidates"), o);
}

TEST_CASE("plan counts: those of the engine's model, for held parameters, links, blocks and factors") {
  using namespace lm;
  model_description m = with_law("y", named_distrib("student_t1").hold("nu", 5.0));
  m.parameter("mu") = intercept_term() + linear_term({"x", "h", "X"});
  m.parameter("sigma").link(softplus_map(1.0)) = intercept_term() + linear_term("z");
  check_counts(m);
  check_counts(gaussian(intercept_term() + smooth_term("x", {.dimension = 5})));
  check_counts(gaussian(intercept_term() + tensor_smooth_term({"x", "z"})));
  m = with_law({"y", "y2"}, mvgaussian_distrib());
  m.parameter("mu") = intercept_term() + linear_term("x");
  check_counts(m);
}

TEST_CASE("plan counts: those of the engine's model, for recursions") {
  using namespace lm;
  check_counts(gaussian(intercept_term() + score_driven_term({.order = "x"})));
  check_counts(gaussian(intercept_term() + score_driven_term({.order = "x", .score_lags = 3, .state_lags = 2})));
  check_counts(gaussian(intercept_term() +
                        score_driven_term({.order = "x"}).coefficient("kappa[1]", intercept_term() + linear_term("z"))));
  model_description m = gaussian(intercept_term());
  auto g = m.score_driven("f", {.order = "x"});
  g.level("mu").inside(linear_term("z"));
  g.level("sigma").score_of("mu", {1, 2});
  m.parameter("mu") = intercept_term() + g["mu"];
  m.parameter("sigma") = intercept_term() + g["sigma"];
  check_counts(m);
}
