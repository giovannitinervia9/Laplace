// check(): the compiled form of the law, what it must be able to do, and what no form can do.
#include "plan_common.hpp"

#include <laplace/model/plain_lowering.hpp>

#include <cmath>

using namespace plan_test;

namespace {

lm::distrib_description gaussian_law() { return lm::named_distrib("gaussian1"); }

lm::model_description lasso() {
  return gaussian(lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(0.1)})));
}

// a form of the Gaussian law with the lasso's third cumulant or without it
lm::model_plan plan_with(bool third_cumulant, const lm::fit_options& options = {}) {
  const catalogue_guard guard;
  laplace::engine::law_capabilities c = everything(gaussian_law());
  c.third_cumulant = third_cumulant;
  enter_form(gaussian_law(), false, c);
  return lm::check(lasso(), small_table(), options);
}

bool remarked(const lm::model_plan& p, const std::string& part) {
  return std::ranges::any_of(p.remarks, [&](const std::string& r) { return r.find(part) != std::string::npos; });
}

}  // namespace

TEST_CASE("plan law: a law without a compiled form is refused with the text of find_compiled_form()") {
  const catalogue_guard guard;
  enter_form(lm::named_distrib("poisson"), false, everything(lm::named_distrib("poisson")));
  std::string expected;
  try {
    lm::find_compiled_form(gaussian_law());
  } catch (const lm::model_error& e) {
    expected = std::string("response: ") + e.what();
  }
  try {
    lm::check(gaussian(lm::intercept_term()), small_table());
    FAIL("a plan without a form");
  } catch (const lm::model_validation_error& e) {
    CHECK(e.errors().size() == 1);
    CHECK(static_cast<int>(e.code()) == static_cast<int>(code::not_compiled));
    CHECK(std::string(e.what()) == expected);
  }
}

TEST_CASE("plan law: what the law must be able to do comes from the model") {
  const auto needed = [](const lm::model_description& m) { return plan_of(m).law.needed; };
  const auto nothing = needed(gaussian(lm::intercept_term()));
  CHECK(nothing.rows);
  CHECK(!nothing.smooth_of_value);
  CHECK(!nothing.response_through_node);
  CHECK(!nothing.score_recursion);
  CHECK(nothing.hidden_states == 0);
  CHECK(nothing.latent_classes == 0);
  CHECK(!nothing.vector_response);
  CHECK(!nothing.third_cumulant);

  lm::model_description smooth = gaussian(lm::intercept_term());
  smooth.parameter("sigma") = lm::intercept_term() + lm::smooth_of_term(lm::linear_term("x"), {.dimension = 6});
  CHECK(needed(smooth).smooth_of_value);
  CHECK(needed(with_law(lm::box_cox_response("y"), gaussian_law())).response_through_node);
  CHECK(needed(gaussian(lm::intercept_term() + lm::score_driven_term({.order = "x"}))).score_recursion);
  CHECK(needed(with_law("count", lm::named_distrib("poisson").hidden_states(2, {.order = "x"}))).hidden_states == 2);
  CHECK(needed(with_law("count", lm::named_distrib("poisson").latent_classes(3, {.by = "g"}))).latent_classes == 3);
  CHECK(needed(with_law({"y", "y2"}, lm::mvgaussian_distrib())).vector_response);
  CHECK(needed(lasso()).third_cumulant);
}

TEST_CASE("plan law: the third cumulant is asked for by the cubic correction alone") {
  const lm::model_plan with = plan_with(true);
  CHECK(with.law.needed.third_cumulant);
  CHECK(!with.options.kink_correction);
  CHECK(with.remarks.empty());

  // the library's own choice gives way, and says so
  const lm::model_plan without = plan_with(false);
  CHECK(!without.law.needed.third_cumulant);
  CHECK(without.options.kink_correction == lm::kink_correction_kind::none);
  CHECK(remarked(without, "The criterion has no cubic correction for the penalty with kinks: the law `gaussian1` is not "
                          "compiled for it."));

  lm::fit_options none;
  none.kink_correction = lm::kink_correction_kind::none;
  CHECK(!plan_with(true, none).law.needed.third_cumulant);

  // the user's choice does not
  lm::fit_options cubic;
  cubic.kink_correction = lm::kink_correction_kind::cubic;
  CHECK(plan_with(true, cubic).law.needed.third_cumulant);
  CHECK_THROWS_AS(plan_with(false, cubic), lm::model_validation_error);
}

TEST_CASE("plan law: a windowed response asks for the windowed form") {
  const lm::model_plan p = plan_of(with_law(lm::right_censored_response("y", "one"), gaussian_law()));
  CHECK(p.law.windowed);
  CHECK(p.law.form == "windowed");
  CHECK(!p.law.expected_information);
  CHECK(plan_of(gaussian(lm::intercept_term())).law.expected_information);
}

TEST_CASE("plan law: a held parameter has a predictor and no link, role or start") {
  lm::model_description m = with_law("y", lm::named_distrib("student_t1").hold("nu", 5.0));
  m.parameter("mu") = lm::intercept_term();
  const lm::model_plan p = plan_of(m);
  CHECK(p.links.size() == 2);
  CHECK(count_of(p, "linear predictors") == 3);
  CHECK(count_of(p, "nodes") == 1);
  CHECK(roles(p) == std::vector<std::string>{"mu: intercept -> integrated", "sigma: intercept -> criterion"});
  CHECK(p.starts.size() == 2);
}

TEST_CASE("plan law: parts that nothing has shown to work together") {
  const auto chain = [] { return with_law("count", lm::named_distrib("poisson").hidden_states(2, {.order = "x"})); };
  const auto classes = [] { return with_law("count", lm::named_distrib("poisson").latent_classes(2, {.by = "g"})); };
  const auto formula = lm::formula_term("a + b * x", {{"a", lm::intercept_term()}, {"b", lm::intercept_term()}});
  lm::model_description m = chain();
  m.parameter("mu").component(1).link(lm::log_map()) = formula;
  m.parameter("mu").component(2) = lm::intercept_term();
  check_refusal(m, code::unsupported_combination,
                "a formula or curve and hidden states in one model: not verified in this version");
  m = classes();
  m.parameter("mu").component(1).link(lm::log_map()) = formula;
  m.parameter("mu").component(2) = lm::intercept_term();
  check_refusal(m, code::unsupported_combination,
                "a formula or curve and latent classes in one model: not verified in this version");
  m = classes();
  m.parameter("mu").per_component() = lm::intercept_term();
  m.weights("size");
  check_refusal(m, code::unsupported_combination,
                "weights of the rows and latent classes in one model: not verified in this version");
  m = with_law(lm::box_cox_response("y"), gaussian_law());
  m.weights("size");
  check_refusal(m, code::unsupported_combination,
                "weights of the rows and a Box-Cox response in one model: not verified in this version");
  const auto held = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(0.1)}));
  m = chain();
  m.parameter("mu").component(1) = held;
  m.parameter("mu").component(2) = lm::intercept_term();
  check_refusal(m, code::unsupported_combination,
                "a penalty with kinks and hidden states in one model: not verified in this version");
  m = classes();
  m.parameter("mu").component(1) = held;
  m.parameter("mu").component(2) = lm::intercept_term();
  check_refusal(m, code::unsupported_combination,
                "a penalty with kinks and latent classes in one model: not verified in this version");
  m = with_law(lm::right_censored_response("y", "one"), gaussian_law());
  m.parameter("mu") = lm::intercept_term() + lm::score_driven_term({.order = "x"});
  check_refusal(m, code::unsupported_combination,
                "a censored response, or one with limits by row, and a score-driven recursion in one model: not verified in "
                "this version");
}

TEST_CASE("plan law: crossed groupings, and nested ones") {
  const auto effects = [](const char* a, const char* b) {
    lm::model_description m = with_law(lm::box_cox_response("y"), gaussian_law());
    m.parameter("mu") = lm::intercept_term() + lm::random_term(a) + lm::random_term(b);
    return m;
  };
  check_refusal(effects("g", "h"), code::unsupported_combination,
                "effects of the crossed groupings `g` and `h` and a Box-Cox response in one model: not verified in this version");
  lm::data_table t = small_table();
  t.add_factor("coarse", codes{0, 0, 0, 0, 1, 1}, labels{"p", "q"});
  CHECK(accepted(effects("g", "coarse"), t) == "");
}

TEST_CASE("plan law: a block of coefficients in the equations of two parameters") {
  lm::model_description m = gaussian(lm::intercept_term());
  auto b = m.coefficients("b", {.size = 2});
  m.parameter("mu") = lm::intercept_term() + b[1] * lm::column("x") + b[2] * lm::column("z");
  CHECK(accepted(m) == "");
  m.parameter("mu") = lm::intercept_term() + b[1] * lm::column("x");
  m.parameter("sigma") = lm::intercept_term() + b[2] * lm::column("x");
  check_refusal(m, code::unsupported_combination,
                "block `b`: it has no grouping and is in the equations of 2 parameters: not verified in this version");
}

TEST_CASE("plan law: the request that the plan holds gives the same form again") {
  const catalogue_guard guard;
  const std::vector<lm::distrib_description> laws = {gaussian_law(), gaussian_law().hold("sigma", 1.0),
                                                     gaussian_law().truncated({.from = 0.0})};
  enter_form(gaussian_law(), false, everything(gaussian_law()));
  enter_form(gaussian_law(), true, everything(gaussian_law()));
  for (const lm::distrib_description& law : laws)
    for (const bool censored : {false, true}) {
      const lm::model_description m =
          with_law(censored ? lm::right_censored_response("y", "one") : lm::response_description("y"), law);
      const lm::planned_law p = lm::check(m, small_table()).law;
      const lm::compiled_form_choice again =
          lm::find_compiled_form(law, {.capabilities = p.needed, .windowed = p.windowed});
      CHECK(lm::form_text(again.form.form) == p.form);
      CHECK(again.held_by_offset == p.held_by_offset);
      CHECK(again.cost == p.cost);
    }
}

TEST_CASE("plan law: a Student t copula counts its degrees of freedom") {
  using namespace lm;
  const auto law = copula_distrib({named_distrib("gaussian1"), named_distrib("gamma1")},
                                  student_coupling(unstructured_correlation()));
  auto held = law;
  held.hold("nu", 5.0);
  for (const bool hold : {false, true}) {
    CAPTURE(hold);
    const model_description m = with_law({"y", "y2"}, hold ? held : law);
    const model_plan p = plan_of(m);
    CHECK(p.law.form == "student(unstructured_correlation) of gaussian1, gamma1");
    CHECK(p.law.held_by_offset == (hold ? labels{"nu"} : labels{}));
    CHECK_FALSE(p.law.expected_information);
    CHECK(count_of(p, "parameters of the law") == 6);
    CHECK(count_of(p, "linear predictors") == 6);
    CHECK(count_of(p, "nodes") == (hold ? 3 : 4));
    CHECK(count_of(p, "numbers on the criterion") == (hold ? 3 : 4));  // sigma, phi, the correlation, nu
    CHECK(p.starts.size() == (hold ? 5 : 6));
    if (!hold) CHECK(p.starts.back() == planned_start{"nu", start_origin::margins});
    // the plan counts what the lowering writes
    const auto s = lower_plain_model(m, small_table(), small_table().complete_rows({"y", "y2"})).spec;
    CHECK(s.n_predictors == count_of(p, "linear predictors"));
    CHECK(static_cast<std::int64_t>(s.nodes.size()) == count_of(p, "nodes"));
    CHECK(static_cast<std::int64_t>(s.param_value.size()) == count_of(p, "parameters of the law"));
  }

  // a form compiled for more margins serves the law as it is: there is nothing to remark
  const catalogue_guard guard;
  const auto wider = copula_distrib({named_distrib("gamma1"), named_distrib("gaussian1"), named_distrib("weibull")},
                                    student_coupling(unstructured_correlation()));
  enter_form(wider, false, everything(wider));
  const model_plan p = check(with_law({"y", "y2"}, law), small_table());
  CHECK(p.law.form == "student(unstructured_correlation) of gamma1, gaussian1, weibull");
  CHECK_FALSE(remarked(p, "is fitted in the form"));
}

TEST_CASE("plan law: a missing value of a vector with a structure other than the unstructured one") {
  lm::data_table t = small_table();
  t.add_column("hole", numbers{0.5, 1.0, std::nan(""), 2.0, 1.5, 3.0});
  check_refusal(with_law({"y", "hole"}, lm::mvgaussian_distrib(lm::diagonal_structure())), code::unsupported_combination,
                "response: row 3 has a missing value in `hole`, and `mvgaussian` takes one only with the structure "
                "`unstructured`. Use that structure, or drop the incomplete rows from the data",
                {}, t);
  CHECK(accepted(with_law({"y", "hole"}, lm::mvgaussian_distrib(lm::unstructured_structure())), t) == "");
}

TEST_CASE("plan law: a share is not held at a value") {
  const auto law = lm::named_distrib("poisson").inflated_at(0).inflated_at(1);
  const auto refused = [](const lm::distrib_description& of) {
    std::string all;
    for (const std::string& r : refusals(with_law("count", of), small_table())) all += r;
    return all;
  };
  const std::string sentence = "`mass_at_0` of `poisson` is a share, which the law reads together with the others, and it "
                               "cannot be held at a value. Leave it free";
  CHECK(refused(lm::distrib_description(law).hold("mass_at_0", 0.2)).find(sentence) != std::string::npos);
  CHECK(refused(law).find("is a share") == std::string::npos);
}
