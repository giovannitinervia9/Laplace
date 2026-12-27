// check() on laws with components: what is maximized, and how many automatic starts.
#include "plan_common.hpp"

using namespace plan_test;
using lines = std::vector<std::string>;

namespace {

lm::fit_options by(lm::fit_method method) {
  lm::fit_options o;
  o.method = method;
  return o;
}
const lm::fit_options marginal = by(lm::fit_method::marginal_laplace);

lm::distrib_description poisson() { return lm::named_distrib("poisson"); }

lm::model_description components(lm::distrib_description law) {
  lm::model_description m = with_law("count", std::move(law));
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

bool has_remark(const lm::model_plan& p, const std::string& part) {
  return std::ranges::any_of(p.remarks, [&](const std::string& r) { return r.find(part) != std::string::npos; });
}

}  // namespace

TEST_CASE("plan components: without an estimated hyperparameter the likelihood is maximized") {
  using namespace lm;
  const std::vector<std::pair<distrib_description, int>> cases = {
      {poisson().mixture(2), 5},
      {poisson().mixture(3), 5},
      {poisson().latent_classes(2, {.by = "g"}), 5},
      {poisson().hidden_states(2, {.order = "x"}), 5},
      {poisson().hidden_states(3, {.order = "x"}), 10},
      {poisson().hidden_states(4, {.order = "x"}), 10},
  };
  for (const auto& [law, starts] : cases) {
    const model_plan p = plan_of(components(law));
    CHECK(p.route == fit_route::penalized_likelihood);
    CHECK(p.route_reason == "the law has components and no hyperparameter is estimated");
    for (const planned_term& t : p.terms)
      if (t.role) CHECK(*t.role == integrated);
    CHECK(has_remark(p, "fitted by maximum likelihood"));
    CHECK(p.options.restarts == starts);
    CHECK(has_remark(p, "The search runs from " + std::to_string(starts) + " automatic starts"));
  }
}

TEST_CASE("plan components: the number of starts that the user gives, and one from the user's own") {
  using namespace lm;
  const model_description mix2 = components(poisson().mixture(2));
  const model_description chain3 = components(poisson().hidden_states(3, {.order = "x"}));
  CHECK(plan_of(mix2, small_table(), {.restarts = 2}).options.restarts == 2);
  CHECK(plan_of(chain3, small_table(), {.restarts = 2}).options.restarts == 2);

  const model_plan one = plan_of(mix2, small_table(), {.restarts = 1});
  CHECK(one.options.restarts == 1);
  CHECK(!has_remark(one, "automatic starts"));

  CHECK(plan_of(mix2, small_table(), {.starts = {{"mu[1]", "intercept", "intercept", 0.1}}}).options.restarts == 1);
  CHECK(plan_of(mix2, small_table(), marginal).options.restarts == 1);

  model_description plain = with_law("count", poisson());
  plain.parameter("mu") = intercept_term();
  const model_plan p = plan_of(plain);
  CHECK(p.options.restarts == 1);
  CHECK(!has_remark(p, "components"));
}

TEST_CASE("plan components: the steps of a mixture of a continuous law take the observed information") {
  using namespace lm;
  model_description m = with_law("y", named_distrib("gaussian1").mixture(2));
  m.parameter("mu").per_component() = intercept_term();
  m.parameter("sigma") = intercept_term();
  CHECK(plan_of(m).options.inner_curvature == curvature_kind::observed);
  CHECK(plan_of(m, small_table(), marginal).options.inner_curvature == curvature_kind::observed_else_expected);
  CHECK(plan_of(m, small_table(), {.inner_curvature = curvature_kind::expected}).options.inner_curvature ==
        curvature_kind::expected);
  CHECK(plan_of(components(poisson().mixture(2))).options.inner_curvature == curvature_kind::observed_else_expected);
}

TEST_CASE("plan components: the roles of the user and the marginal criterion stay") {
  using namespace lm;
  model_plan p = plan_of(components(poisson().mixture(2)), small_table(), marginal);
  CHECK(p.route == fit_route::marginal_criterion);
  CHECK(count_of(p, "numbers on the criterion") == 1);
  CHECK(has_remark(p, "has no minimum"));

  model_description m = components(poisson().mixture(2));
  m.component_weight(1) = intercept_term().role(on_criterion);
  p = plan_of(m);
  CHECK(p.route == fit_route::marginal_criterion);
  CHECK(has_remark(p, "has no minimum"));

  m = with_law("count", poisson().mixture(2));
  m.parameter("mu").per_component() = intercept_term() + random_term("g");
  CHECK(plan_of(m).route == fit_route::marginal_criterion);
}

TEST_CASE("plan components: a chain with constant transitions holds 4 numbers on the criterion") {
  using namespace lm;
  check_refusal(components(poisson().hidden_states(3, {.order = "x"})), code::capacity_exceeded,
                "a chain of hidden states with constant transitions holds 4 numbers on the criterion in this version, and here "
                "0 estimated hyperparameters and 6 coefficients on the criterion. Leave `method` and the roles out: the model "
                "is then fitted by maximum likelihood",
                marginal);

  model_description linear = with_law("count", poisson().hidden_states(3, {.order = "x"}));
  linear.parameter("mu").per_component() = intercept_term() + linear_term("x");
  CHECK(accepted(linear) == "");

  model_description with_random = components(poisson().hidden_states(3, {.order = "x"}));
  with_random.parameter("mu").component(1) = intercept_term() + random_term("g");
  const lines found = refusals(with_random);
  REQUIRE(found.size() == 1);
  CHECK(found[0].starts_with(std::to_string(static_cast<int>(code::capacity_exceeded)) + ": "));
  CHECK(found[0].find("Hold the hyperparameters") != std::string::npos);

  CHECK(accepted(components(poisson().hidden_states(2, {.order = "x"})), small_table(), marginal) == "");
}
