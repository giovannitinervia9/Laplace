// check(): the choice among candidate values. Every rule against the models that it cannot judge.
#include "plan_common.hpp"

using namespace plan_test;

namespace {

const lm::hyper_setting two = lm::candidate_values({1.0, 0.1});

lm::model_description with(lm::distrib_description law) {
  return gaussian(lm::intercept_term() + lm::penalized_term("X", std::move(law)));
}
lm::model_description lasso() { return with(lm::lasso_law({.lambda = two})); }

lm::fit_options by_rule(lm::selection_rule rule, std::optional<lm::fit_method> method = {}) {
  lm::fit_options o;
  o.selection = std::move(rule);
  o.method = method;
  return o;
}
constexpr auto likelihood = lm::fit_method::penalized_likelihood;

const std::string option = "option `selection`: ";

void refused(const lm::model_description& m, code expected, const std::string& text, const lm::fit_options& o) {
  check_refusal(m, expected, option + text, o);
}
// the rule can judge the model: the plan counts the candidates and the fits
void judged(const lm::model_description& m, const lm::fit_options& o, std::int64_t candidates, std::int64_t fits) {
  const lm::model_plan p = plan_of(m, small_table(), o);
  CHECK(p.candidate_count == candidates);
  CHECK(p.fit_count == fits);
}

}  // namespace

TEST_CASE("plan selection: the rule when the options name none") {
  const auto method = [](std::optional<lm::fit_method> m) { lm::fit_options o; o.method = m; return o; };
  const lm::model_description scad = with(lm::scad_law({.lambda = two, .a = lm::hold_value(3.7)}));
  for (const lm::model_plan& p : {plan_of(lasso(), small_table(), {}), plan_of(scad, small_table(), method(likelihood))}) {
    CHECK(p.options.selection == lm::information_criterion("conditional_bic"));
    CHECK(p.fit_count == 3);
    CHECK(std::ranges::find(p.remarks, "The options name no rule for the candidate values, and the default is "
                                       "the information criterion `conditional_bic`.") != p.remarks.end());
  }
  // a held law with a kink beside the candidates of a smooth one, whose rule is the marginal criterion
  const lm::model_description smooth =
      gaussian(lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(1.0)})) +
               lm::random_term("g", {.hyper = {{"sd", two}}}));
  const lm::model_plan p = plan_of(smooth, small_table(), {});
  CHECK(p.options.selection == lm::marginal_criterion_rule());
  CHECK(std::ranges::find(p.remarks, "The options name no rule for the candidate values, and the default is "
                                     "the marginal criterion.") != p.remarks.end());
  // degrees of freedom that are not computed
  const lm::model_plan group = plan_of(with(lm::group_lasso_law({.sigma = two})), small_table(), method(likelihood));
  CHECK(group.options.selection == lm::cross_validation({.folds = 6}));  // the table has six rows
  CHECK(group.fit_count == 2 * (1 + 6) + 1);
  // a rule that is named stays, without a remark
  const lm::model_plan named = plan_of(lasso(), small_table(), by_rule(lm::marginal_criterion_rule()));
  CHECK(named.options.selection == lm::marginal_criterion_rule());
  CHECK(std::ranges::none_of(named.remarks, [](const std::string& r) { return r.find("the default is") != std::string::npos; }));
  CHECK(!plan_of(gaussian(lm::intercept_term()), small_table(), {}).options.selection);
}

TEST_CASE("plan selection: a rule needs candidates") {
  refused(with(lm::lasso_law({.lambda = lm::hold_value(1.0)})), code::not_applicable,
          "no hyperparameter has candidate values. Leave it out", by_rule(lm::marginal_criterion_rule()));
}

TEST_CASE("plan selection: the rules that can judge a lasso") {
  judged(lasso(), by_rule(lm::marginal_criterion_rule()), 2, 3);
  judged(lasso(), by_rule(lm::information_criterion("conditional_aic")), 2, 3);
  judged(lasso(), by_rule(lm::information_criterion("conditional_bic", 3.0), likelihood), 2, 3);
  judged(lasso(), by_rule(lm::cross_validation({.folds = 6})), 2, 15);
  judged(lasso(), by_rule(lm::cross_validation({.folds = 3, .by = "g", .one_standard_error = true})), 2, 9);
  judged(with(lm::lasso_law({.lambda = lm::candidate_values(lm::grid_from_data())})), by_rule(lm::marginal_criterion_rule()), 50, 52);
  judged(with(lm::elastic_net_law({.lambda = two, .alpha = lm::candidate_values({0.2, 0.5, 0.8})})),
         by_rule(lm::marginal_criterion_rule()), 6, 7);
}

TEST_CASE("plan selection: many fits, and groups divided by the parts") {
  const auto has = [](const lm::model_plan& p, const std::string& text) {
    return std::ranges::any_of(p.remarks, [&](const std::string& r) { return r.find(text) != std::string::npos; });
  };
  const auto plan = [](const lm::model_description& m, lm::selection_rule rule) {
    return plan_of(m, small_table(), by_rule(std::move(rule)));
  };
  const auto grid = [](int count) { return with(lm::lasso_law({.lambda = lm::candidate_values(lm::log_grid(0.1, 10.0, count))})); };
  CHECK(has(plan(grid(500), lm::cross_validation({.folds = 2})), "The choice among 500 candidates takes 1501 fits."));
  CHECK(!has(plan(grid(333), lm::cross_validation({.folds = 2})), "The choice among"));  // 1000 fits
  refused(with(lm::elastic_net_law({.lambda = lm::candidate_values(lm::log_grid(0.1, 10.0, 2000)),
                                    .alpha = lm::candidate_values(lm::log_grid(0.1, 0.9, 501))})),
          code::capacity_exceeded,
          "every combination of the candidates of 2 hyperparameters is fitted, and there are more than a million. Give fewer "
          "candidates, or the same name to hyperparameters that can be one",
          by_rule(lm::marginal_criterion_rule()));
  const lm::model_description grouped =
      gaussian(lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = two})) + lm::random_term("g"));
  const std::string divided = "the parts of the cross-validation divide the rows of a group";
  CHECK(has(plan(grouped, lm::cross_validation({.folds = 2})), divided));
  CHECK(!has(plan(grouped, lm::cross_validation({.folds = 2, .by = "g"})), divided));
  CHECK(!has(plan(grouped, lm::marginal_criterion_rule()), divided));
  CHECK(!has(plan(lasso(), lm::cross_validation({.folds = 2})), divided));
}

TEST_CASE("plan selection: the marginal criterion") {
  const auto marginal = lm::marginal_criterion_rule();
  const std::string advice = ". Choose by cross-validation or by an information criterion";
  refused(lasso(), code::unsupported_combination,
          "the options ask for the penalized likelihood, which has no marginal criterion" + advice, by_rule(marginal, likelihood));
  lm::model_description alone = lasso();
  alone.parameter("sigma") = lm::offset_term("one");
  const lm::model_plan p = plan_of(alone, small_table(), by_rule(marginal));  // the candidates alone are on it
  CHECK(p.route == lm::fit_route::marginal_criterion);
  CHECK(p.candidate_count == 2);
  CHECK(p.fit_count == 3);
  CHECK(plan_of(alone, small_table(), by_rule(marginal, lm::fit_method::marginal_laplace)).route ==
        lm::fit_route::marginal_criterion);
  CHECK(plan_of(alone, small_table(), by_rule(lm::cross_validation({.folds = 6}))).route ==
        lm::fit_route::penalized_likelihood);
  const auto off = [&](lm::distrib_description law, const std::string& name, const std::string& why) {
    refused(with(law), code::unsupported_combination,
            "the law `" + name + "` of `penalized(X)` is not on the marginal criterion: " + why +
                ". Choose by cross-validation",
            by_rule(marginal, likelihood));
    // on the marginal route the law itself is refused, once
    check_refusal(with(law), code::unsupported_combination,
                  "equation of `mu`, term `penalized(X)`: the law `" + name +
                      "` is not on the marginal criterion in this version: " + why +
                      ". Use `method = penalized_likelihood`, with every hyperparameter held",
                  by_rule(marginal));
  };
  const lm::hyper_setting three = lm::hold_value(3.0);
  off(lm::scad_law({.lambda = two, .a = three}), "scad", "it has no normalizing constant");
  off(lm::mcp_law({.lambda = two, .gamma = three}), "mcp", "it has no normalizing constant");
  off(lm::group_lasso_law({.sigma = two}), "group_lasso", "its kink is radial");
  off(lm::named_distrib("powerexp").hyper("sigma", two).hyper("p", three), "powerexp",
      "the slope of its kink may be infinite");
}

TEST_CASE("plan selection: information criteria") {
  using lm::information_criterion;
  refused(lasso(), code::unknown_name,
          "there is no information criterion `conditional_bik`; the criteria are `conditional_bic`, `conditional_aic`",
          by_rule(information_criterion("conditional_bik")));
  for (const char* name : {"marginal_aic", "marginal_bic"})
    refused(lasso(), code::not_applicable,
            "`" + std::string(name) + "` counts the same parameters for every candidate, and orders them as the marginal "
                                      "criterion does. Choose by the marginal criterion",
            by_rule(information_criterion(name)));
  const auto uncounted = [&](lm::distrib_description law, const std::string& name, const std::string& why) {
    refused(with(std::move(law)), code::unsupported_combination,
            "the degrees of freedom of the law `" + name + "` of `penalized(X)` are not computed in this version: " + why +
                ". Choose by cross-validation",
            by_rule(information_criterion("conditional_aic"), likelihood));
  };
  uncounted(lm::group_lasso_law({.sigma = two}), "group_lasso", "its kink is radial");
  uncounted(lm::named_distrib("powerexp").hyper("sigma", two).hold("p", 3.0), "powerexp",
            "the slope of its kink may be infinite");
  judged(with(lm::scad_law({.lambda = two, .a = lm::hold_value(3.7)})),
         by_rule(information_criterion("conditional_aic"), likelihood), 2, 3);
  for (const double m : {0.0, -5.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    for (const char* name : {"conditional_aic", "conditional_bic"})
      refused(lasso(), code::invalid_number, "the number of observations is positive", by_rule(information_criterion(name, m)));
}

TEST_CASE("plan selection: the parts of a cross-validation") {
  using lm::cross_validation;
  refused(lasso(), code::invalid_number, "cross-validation needs at least 2 parts of the data",
          by_rule(cross_validation({.folds = 1})));
  refused(lasso(), code::invalid_number, "cross-validation in 7 parts needs as many rows, and there are 6",
          by_rule(cross_validation({.folds = 7})));
  refused(lasso(), code::invalid_number, "cross-validation in 4 parts needs as many levels of `g`, and there are 3",
          by_rule(cross_validation({.folds = 4, .by = "g"})));
  refused(lasso(), code::invalid_number, "cross-validation in 2 parts needs as many levels of `single`, and there is 1",
          by_rule(cross_validation({.folds = 2, .by = "single"})));
  refused(with(lm::elastic_net_law({.lambda = two, .alpha = lm::candidate_values({0.2, 0.8})})), code::not_applicable,
          "`one_standard_error` takes the strongest of the values close to the best, and with 2 hyperparameters among "
          "candidates none is the strongest. Leave it out, or give candidates to one hyperparameter",
          by_rule(cross_validation({.folds = 2, .one_standard_error = true})));
}

TEST_CASE("plan selection: the column whose levels stay together") {
  const auto by = [](const char* column) { return by_rule(lm::cross_validation({.folds = 2, .by = column})); };
  const std::vector<std::string> unknown = refusals(lasso(), small_table(), by("grup"));
  REQUIRE(unknown.size() == 1);
  CHECK(unknown[0].starts_with("3: option `selection`: "));
  CHECK(refusals(lasso(), small_table(), by("x")) ==
        std::vector<std::string>{"5: option `selection`: column `x` is a numeric column, not a factor"});
  lm::data_table t = small_table();
  t.add_factor("holes", codes{0, 0, 1, 1, -1, 2}, labels{"a", "b", "c"});
  const std::vector<std::string> missing = refusals(lasso(), t, by("holes"));
  REQUIRE(missing.size() == 1);
  CHECK(missing[0].starts_with("12: "));
  // a row without a level is dropped with those that miss a value of the model
  lm::fit_options drop = by_rule(lm::cross_validation({.folds = 4, .by = "holes"}));
  drop.missing = lm::missing_rule::drop_rows;
  check_refusal(lasso(), code::invalid_number,
                option + "cross-validation in 4 parts needs as many levels of `holes`, and there are 3", drop, t);
}

TEST_CASE("plan selection: models whose rows cannot be left out") {
  using namespace lm;
  const auto refused_with = [&](const model_description& m, const std::string& part) {
    const auto found = refusals(m, small_table(), by_rule(cross_validation({.folds = 2})));
    const std::string wanted = "108: " + option + "cross-validation leaves rows out by their weights, which this version does "
                                                  "not take with " + part;
    CAPTURE(found);
    CHECK(std::ranges::count(found, wanted) == 1);
    CHECK(std::ranges::none_of(found, [](const std::string& r) { return r.find("the choice among") != std::string::npos; }));
  };
  const term_sum sparse = intercept_term() + penalized_term("X", lasso_law({.lambda = two}));
  refused_with(gaussian(sparse + score_driven_term({.order = "x"})), "a score-driven recursion");
  const auto counts = [&](distrib_description law) {
    model_description m = with_law("count", std::move(law));
    m.parameter("mu").per_component() = sparse;
    return m;
  };
  refused_with(counts(named_distrib("poisson").hidden_states(2, {.order = "x"})), "hidden states");
  refused_with(counts(named_distrib("poisson").latent_classes(2, {.by = "g"})), "latent classes");
  model_description box_cox = with_law(box_cox_response("y"), named_distrib("gaussian1"));
  box_cox.parameter("mu") = sparse;
  refused_with(box_cox, "a Box-Cox response");
}
