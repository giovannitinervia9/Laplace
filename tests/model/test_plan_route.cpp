// check(): the role of every coefficient, the hyperparameters, and what the fit maximizes.
#include "plan_common.hpp"

using namespace plan_test;
using lines = std::vector<std::string>;

namespace {

lm::fit_options by(lm::fit_method method) {
  lm::fit_options o;
  o.method = method;
  return o;
}
const lm::fit_options likelihood = by(lm::fit_method::penalized_likelihood);
const lm::fit_options marginal = by(lm::fit_method::marginal_laplace);

// "term part name: state", one line for each hyperparameter
lines hyperparameters(const lm::model_plan& p) {
  lines all;
  for (const lm::planned_hyperparameter& h : p.hyperparameters)
    all.push_back(h.term + (h.part.empty() ? "" : " " + h.part) + " " + h.name + ": " +
                  (h.state == lm::hyper_state::estimate ? "estimated" : "held"));
  return all;
}

lm::model_description held_sigma(lm::term_sum mean) {
  lm::model_description m = with_law("y", lm::named_distrib("gaussian1").hold("sigma", 1.0));
  m.parameter("mu") = std::move(mean);
  return m;
}

}  // namespace

TEST_CASE("plan route: the default roles") {
  using namespace lm;
  model_description m = gaussian(intercept_term() + linear_term("x") + random_term("g"));
  m.parameter("sigma") = intercept_term() + linear_term("z") + smooth_term("x", {.dimension = 5});
  const model_plan p = plan_of(m);
  CHECK(roles(p) == lines{"mu: intercept -> integrated", "mu: linear(x) -> integrated", "mu: random(g) -> integrated",
                          "sigma: intercept -> criterion", "sigma: linear(z) -> criterion",
                          "sigma: smooth(x) -> integrated"});
  CHECK(p.terms[0].reason == "it feeds a location");
  CHECK(p.terms[2].reason == "its coefficients have a law");
  CHECK(p.terms[4].reason == "it feeds `sigma`, which is not a location");
  CHECK(p.route_reason == "2 estimated hyperparameters and 2 coefficients on the criterion");
}

TEST_CASE("plan route: a value has one role for all that read it") {
  using namespace lm;
  model_description m = gaussian(intercept_term());
  const auto eta = m.value("eta", linear_term("x"));
  m.parameter("sigma") = intercept_term() + eta;
  CHECK(roles(plan_of(m)).back() == "eta: linear(x) -> criterion");
  m.parameter("mu") = intercept_term() + eta;
  const lines both = roles(plan_of(m));
  CHECK(std::ranges::count(both, "eta: linear(x) -> integrated") == 1);
  CHECK(std::ranges::count(both, "eta: linear(x) -> criterion") == 0);
  // the scale of the first margin comes before the location of the second
  m = with_law({"y", "y2"}, copula_distrib({named_distrib("gaussian1"), named_distrib("gaussian1")}, unstructured_correlation()));
  const auto shared = m.value("eta", linear_term("x"));
  m.parameter("y.sigma") = intercept_term() + shared;
  m.parameter("y2.mu") = intercept_term() + shared;
  CHECK(std::ranges::count(roles(plan_of(m)), "eta: linear(x) -> integrated") == 1);
}

TEST_CASE("plan route: roles given by the user, and held coefficients") {
  using namespace lm;
  model_description m = gaussian(intercept_term() + linear_term({"x", "z"}).role("x", on_criterion));
  m.parameter("sigma") = intercept_term().role(integrated);
  model_plan p = plan_of(m);
  CHECK(roles(p) == lines{"mu: intercept -> integrated", "mu: linear(x, z) [x] -> criterion",
                          "mu: linear(x, z) -> integrated", "sigma: intercept -> integrated"});
  CHECK(p.terms[1].reason == "chosen by the user");
  CHECK(p.route == fit_route::marginal_criterion);
  check_refusal(m, code::contradictory_statement,
                "equation of `mu`, term `linear(x, z)`: its coefficients are put on the criterion, and the options ask for the "
                "penalized likelihood, which has none",
                likelihood);
}

TEST_CASE("plan route: without anything on the criterion the penalized likelihood is maximized") {
  using namespace lm;
  const model_description m = held_sigma(intercept_term() + linear_term("x"));
  const model_plan p = plan_of(m);
  CHECK(p.route == fit_route::penalized_likelihood);
  CHECK(p.route_reason == "no hyperparameter is estimated and no coefficient is on the criterion");
  CHECK(count_of(p, "numbers on the criterion") == -1);
  check_refusal(m, code::not_applicable,
                "the options ask for the marginal criterion, and nothing is on it: no hyperparameter is estimated and no "
                "coefficient is on the criterion. Leave `method` out",
                marginal);
}

TEST_CASE("plan route: the penalized likelihood integrates every coefficient and estimates no hyperparameter") {
  using namespace lm;
  const model_plan p = plan_of(gaussian(intercept_term()), small_table(), likelihood);
  CHECK(roles(p) == lines{"mu: intercept -> integrated", "sigma: intercept -> integrated"});
  CHECK(p.route_reason == "chosen by the user");
  check_refusal(gaussian(intercept_term() + random_term("g")), code::missing_statement,
                "`sd[1]` of `random(g)` is estimated, and the penalized likelihood has no criterion for it. Hold it, or use "
                "`marginal_laplace`",
                likelihood);
  CHECK(accepted(gaussian(intercept_term() + random_term("g", {.hyper = {{"sd", hold_value(1.0)}}})), small_table(),
                 likelihood) == "");
}

TEST_CASE("plan route: the hyperparameters by name") {
  using namespace lm;
  CHECK(hyperparameters(plan_of(gaussian(intercept_term() + random_term("g", {"1", "x"})))) ==
        lines{"random(g: 1, x) sd[1]: estimated", "random(g: 1, x) sd[x]: estimated",
              "random(g: 1, x) correlation: estimated"});
  // one curve for each level of a factor
  CHECK(plan_of(gaussian(intercept_term() + smooth_term("x", {.dimension = 5, .by = "h"}))).hyperparameters.size() == 2);
  CHECK(plan_of(gaussian(intercept_term() + tensor_smooth_term({"x", "z"}))).hyperparameters.size() == 2);
}

TEST_CASE("plan route: a shared hyperparameter is one number on the criterion") {
  using namespace lm;
  const auto two = [](const char* second) {
    return held_sigma(intercept_term() + random_term("g", {.hyper = {{"sd", shared("s")}}}) +
                      random_term("h", {.hyper = {{"sd", shared(second)}}}));
  };
  CHECK(count_of(plan_of(two("s")), "numbers on the criterion") == 1);
  CHECK(count_of(plan_of(two("other")), "numbers on the criterion") == 2);
}

TEST_CASE("plan route: laws with kinks on the marginal criterion") {
  using namespace lm;
  const auto with = [](distrib_description law) { return gaussian(intercept_term() + penalized_term("X", std::move(law))); };
  const std::string advice = " Use `method = penalized_likelihood`, with every hyperparameter held";
  const std::string where = "equation of `mu`, term `penalized(X)`: the law ";
  const std::string not_there = " is not on the marginal criterion in this version: ";
  const auto scad = with(scad_law({.lambda = hold_value(0.1), .a = hold_value(3.7)}));
  check_refusal(scad, code::unsupported_combination, where + "`scad`" + not_there + "it has no normalizing constant." + advice);
  CHECK(accepted(scad, small_table(), likelihood) == "");
  check_refusal(with(mcp_law({.lambda = hold_value(0.1), .gamma = hold_value(3.0)})), code::unsupported_combination,
                where + "`mcp`" + not_there + "it has no normalizing constant." + advice);
  check_refusal(with(group_lasso_law({.sigma = hold_value(1.0)})), code::unsupported_combination,
                where + "`group_lasso`" + not_there + "its kink is radial." + advice);
  CHECK(accepted(with(elastic_net_law({.lambda = hold_value(0.1), .alpha = hold_value(0.5)}))) == "");
}

TEST_CASE("plan route: blocks whose hyperparameters this version does not read") {
  using namespace lm;
  model_description m = gaussian(intercept_term());
  auto u = m.effects("u", {.by = "g", .size = 1});
  m.parameter("mu") = intercept_term() + u[1];
  CHECK(hyperparameters(plan_of(m)) == lines{"u sd[1]: estimated"});
  u.hyper("sd") = intercept_term() + linear_term("of_g");
  check_refusal(m, code::unsupported_combination,
                "block `u`: its hyperparameter `sd` has an equation, which this version does not read. Estimate it, hold it or "
                "give it candidates");
}

TEST_CASE("plan route: a block with a law for each coordinate, and one whose levels depend on each other") {
  using namespace lm;
  model_description m = gaussian(intercept_term());
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("level", named_distrib("gaussian1").hold("mu", 0.0));
  u.coordinate("slope", named_distrib("laplace1").hold("mu", 0.0).hold("sigma", 1.0));
  m.parameter("mu") = intercept_term() + u["level"] + u["slope"] * column("x");
  CHECK(hyperparameters(plan_of(m)) == lines{"u level.sigma: estimated", "u slope.sigma: held"});
  u.hyper("level.sigma") = hold_value(2.0);
  CHECK(hyperparameters(plan_of(m)) == lines{"u level.sigma: held", "u slope.sigma: held"});
  u.hyper("sigma") = hold_value(2.0);
  check_refusal(m, code::unknown_name,
                "block `u`: it has no hyperparameter `sigma`: each coordinate has a law, and its hyperparameters have the name "
                "of the coordinate in front, as in `level.sigma`");

  model_description walk = gaussian(intercept_term());
  auto v = walk.effects("v", {.by = "g", .size = 1});
  v.across_levels(random_walk_structure(1), {.order = "of_g"});
  v.hyper("sd") = hold_value(1.0);
  walk.parameter("mu") = intercept_term() + v[1];
  CHECK(hyperparameters(plan_of(walk, small_table(), likelihood)) == lines{"v sd: held"});
}

TEST_CASE("plan route: latent classes hold 8 numbers on the criterion") {
  using namespace lm;
  const auto of = [](int covariates) {
    model_description m = with_law("count", named_distrib("negbin2").latent_classes(2, {.by = "g"}));
    m.parameter("mu").per_component() = intercept_term();
    term_sum sum = intercept_term() + linear_term({"x", "z", "y", "y2", "X"});  // 1 + 6
    if (covariates > 6) sum = sum + linear_term("day");
    m.parameter("theta") = sum;
    return m;
  };
  CHECK(count_of(plan_of(of(6)), "numbers on the criterion") == 8);
  check_refusal(of(7), code::capacity_exceeded,
                "latent classes hold 8 numbers on the criterion, and here 0 estimated hyperparameters and 9 coefficients "
                "on the criterion");
}
