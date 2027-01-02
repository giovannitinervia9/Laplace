// check(): the options of the fit against the model, and where the starting values come from.
#include "plan_common.hpp"

using namespace plan_test;

namespace {

lm::model_description plain() { return gaussian(lm::intercept_term() + lm::linear_term("x")); }
lm::model_description lasso() {
  return gaussian(lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(0.1)})));
}
lm::model_description recursion() {
  return gaussian(lm::intercept_term() + lm::score_driven_term({.order = "x"}));
}

template <class F>
lm::fit_options with(F&& set) {
  lm::fit_options o;
  set(o);
  return o;
}

std::string origin(const lm::model_plan& p, const std::string& parameter) {
  for (const lm::planned_start& s : p.starts)
    if (s.parameter == parameter)
      switch (s.origin) {
        case lm::start_origin::user: return "user";
        case lm::start_origin::law: return "law";
        case lm::start_origin::margins: return "margins";
        case lm::start_origin::curve: return "curve";
        case lm::start_origin::components: return "components";
      }
  return "";
}

}  // namespace

TEST_CASE("plan options: numbers out of their range") {
  const auto refused = [](const char* option, const char* why, const lm::fit_options& o) {
    check_refusal(lasso(), code::invalid_number, "option `" + std::string(option) + "`: " + why, o);
  };
  refused("kink_orthant_limit", "it goes from 0 to 4", with([](auto& o) { o.kink_orthant_limit = 5; }));
  refused("inner_tolerance", "it must be a number above 0", with([](auto& o) { o.inner_tolerance = 0.0; }));
  refused("outer_tolerance", "it must be a number above 0", with([](auto& o) { o.outer_tolerance = -1.0; }));
  refused("iteration_budget", "it must be at least 1", with([](auto& o) { o.iteration_budget = 0; }));
  refused("threads", "it must be at least 1", with([](auto& o) { o.threads = 0; }));
  CHECK(accepted(lasso(), small_table(), with([](auto& o) { o.kink_orthant_limit = 4; })) == "");
}

TEST_CASE("plan options: options without effect") {
  const auto refused = [](const lm::model_description& m, const char* option, const std::string& why,
                          const lm::fit_options& o) {
    check_refusal(m, code::not_applicable, "option `" + std::string(option) + "`: " + why + ". Leave it out", o);
  };
  const auto likelihood = [](auto& o) { o.method = lm::fit_method::penalized_likelihood; };
  refused(plain(), "least_distinct_values_per_segment", "the model has no break-point at places common to all the rows",
          with([](auto& o) { o.least_distinct_values_per_segment = 5; }));
  refused(plain(), "determinant_information", "the penalized likelihood has no determinant", with([&](auto& o) {
            likelihood(o), o.determinant_information = lm::information_kind::observed;
          }));
  refused(plain(), "kink_correction", "no penalty of the model has kinks",
          with([](auto& o) { o.kink_correction = lm::kink_correction_kind::none; }));
  refused(lasso(), "kink_integral", "the penalized likelihood has no integral of a penalty", with([&](auto& o) {
            likelihood(o), o.kink_integral = lm::kink_integral_kind::orthant_sum;
          }));
  refused(plain(), "restarts", "the model has no recursion and no components, and starts from one point",
          with([](auto& o) { o.restarts = 3; }));
  CHECK(accepted(recursion(), small_table(), with([](auto& o) { o.restarts = 3; })) == "");
  refused(plain(), "selection", "no hyperparameter has candidate values",
          with([](auto& o) { o.selection = lm::cross_validation(); }));
}

TEST_CASE("plan options: the expected information") {
  const auto expected = with([](auto& o) {
    o.method = lm::fit_method::marginal_laplace;
    o.determinant_information = lm::information_kind::expected;
  });
  const auto refused = [&](const lm::model_description& m, const std::string& part) {
    check_refusal(m, code::unsupported_combination,
                  "option `determinant_information = expected`: it is not available with " + part + ". Leave it out", expected);
  };
  CHECK(plan_of(plain(), small_table(), expected).options.determinant_information == lm::information_kind::expected);
  refused(recursion(), "a score-driven recursion");
  refused(lasso(), "a penalty with kinks");
  refused(with_law({"y", "y2"}, lm::mvgaussian_distrib()), "the law of a vector");
  refused(with_law("count", lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), "latent classes");
  refused(with_law("count", lm::named_distrib("poisson").hidden_states(2, {.order = "x"})), "hidden states");
  refused(with_law(lm::box_cox_response("y"), lm::named_distrib("gaussian1")), "a Box-Cox response");
}

TEST_CASE("plan options: a Box-Cox response has no expected information") {
  const auto m = with_law(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
  CHECK_FALSE(plan_of(m).law.expected_information);
  check_refusal(m, code::unsupported_combination,
                "option `inner_curvature = expected`: it is not available with a Box-Cox response. Leave it out",
                with([](auto& o) {
                  o.method = lm::fit_method::penalized_likelihood;
                  o.inner_curvature = lm::curvature_kind::expected;
                }));
}

TEST_CASE("plan options: the curvature of the inner fit is chosen on both routes") {
  const auto p = plan_of(plain(), small_table(), with([](auto& o) { o.inner_curvature = lm::curvature_kind::expected; }));
  CHECK(p.options.inner_curvature == lm::curvature_kind::expected);
  CHECK(plan_of(plain()).options.inner_curvature == lm::curvature_kind::observed_else_expected);
  CHECK(accepted(plain(), small_table(), with([](auto& o) {
                   o.method = lm::fit_method::penalized_likelihood;
                   o.inner_curvature = lm::curvature_kind::expected;
                 })) == "");
}

TEST_CASE("plan options: the correction for a penalty with kinks") {
  const auto cubic = with([](auto& o) { o.kink_correction = lm::kink_correction_kind::cubic; });
  lm::model_description m = recursion();
  m.parameter("mu") = lm::intercept_term() + lm::score_driven_term({.order = "x"}) +
                      lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(0.1)}));
  check_refusal(m, code::unsupported_combination,
                "option `kink_correction = cubic`: it is not available with a score-driven recursion. Leave it out", cubic);
  const lm::model_plan p = plan_of(m);
  CHECK(p.options.kink_correction == lm::kink_correction_kind::none);
  CHECK(!p.law.needed.third_cumulant);
  CHECK(p.remarks == labels{"The criterion has no cubic correction for the penalty with kinks: it is not available with a "
                            "score-driven recursion."});
  CHECK(plan_of(lasso(), small_table(), cubic).options.kink_correction == lm::kink_correction_kind::cubic);
  CHECK(plan_of(lasso(), small_table(), with([](auto& o) {
                  o.kink_integral = lm::kink_integral_kind::expectation_propagation;
                })).options.kink_correction == lm::kink_correction_kind::none);
}

TEST_CASE("plan options: where the starting values come from") {
  using namespace lm;
  CHECK(origin(plan_of(plain()), "mu") == "law");
  CHECK(origin(plan_of(with_law("count", named_distrib("poisson").mixture(2))), "mu") == "components");
  CHECK(origin(plan_of(with_law({"y", "y2"}, copula_distrib({named_distrib("gaussian1"), named_distrib("gamma1")},
                                                           unstructured_correlation()))),
               "y.mu") == "margins");
  const model_plan p = plan_of(gaussian(
      formula_term("a * exp(-b * x)", {{"a", intercept_term()}, {.name = "b", .equation = intercept_term(), .start = 0.5}})));
  CHECK(origin(p, "mu") == "");
  CHECK(origin(p, "mu.a") == "curve");
  CHECK(origin(p, "mu.b") == "user");
  CHECK(origin(plan_of(plain(), small_table(), with([](auto& o) { o.starts = {{"mu", "intercept", "", 1.0}}; })), "mu") ==
        "user");
}

TEST_CASE("plan options: starts that the model has no place for") {
  const auto refused = [](code c, const std::string& text, const std::vector<lm::start_value>& starts) {
    check_refusal(plain(), c, text, with([&](auto& o) { o.starts = starts; }));
  };
  refused(code::unknown_name,
          "start of `m`, `intercept`: the model has no equation `m`; its equations are `mu`, `sigma`",
          {{"m", "intercept", "", 1.0}});
  refused(code::unknown_name, "start of `mu`, `linear(z)`: the equation has no term `linear(z)`; there are `linear(x)`, `intercept`",
          {{"mu", "linear(z)", "", 1.0}});
  refused(code::contradictory_statement, "start of `mu`, `intercept`: it is given twice",
          {{"mu", "intercept", "", 1.0}, {"mu", "intercept", "", 2.0}});
}
