// The models whose descriptions are compared with the texts of tests/data/model: one function per model.
#pragma once

#include <doctest/doctest.h>

#include <laplace/model/description.hpp>

#include <string>
#include <utility>
#include <vector>

namespace model_description_test {

namespace lm = laplace::model;

// The code of the model_error that `call` throws; fails the test when it throws none.
template <class F>
lm::model_error_code refusal(F&& call) {
  try {
    std::forward<F>(call)();
  } catch (const lm::model_error& error) {
    return error.code();
  }
  FAIL("nothing was refused");
  return {};
}

inline lm::model_description linear_regression() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"});
  return m;
}

inline lm::model_description additive() {
  lm::model_description m;
  m.response("accel", lm::named_distrib("gamma1"));
  m.parameter("mu") = lm::intercept_term() + lm::smooth_term("times", {.dimension = 20});
  m.parameter("phi") = lm::intercept_term() + lm::smooth_term("times", {.dimension = 10});
  return m;
}

inline lm::model_description crossed_effects() {
  lm::model_description m;
  m.response("diameter", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("plate") + lm::random_term("sample");
  return m;
}

inline lm::model_description lasso_held() {
  lm::model_description m;
  m.response("lrate", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(0.1)}));
  return m;
}

inline lm::model_description lasso_candidates() {
  lm::model_description m;
  m.response("lrate", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term()
                    + lm::penalized_term("X", lm::lasso_law({.lambda = lm::candidate_values(lm::log_grid(1e-3, 1.0, 50))}));
  return m;
}

inline lm::model_description nonlinear_curve() {
  lm::model_description m;
  m.response("circumference", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::formula_term("Asym / (1 + exp((xmid - age) / scal))",
      {{"Asym", lm::intercept_term() + lm::random_term("Tree")},
       {"xmid", lm::intercept_term()},
       {"scal", lm::intercept_term(), lm::log_map()}});
  return m;
}

inline lm::model_description interval_censored() {
  lm::model_description m;
  m.response(lm::interval_response("time", "time_upper").entry("entry"), lm::named_distrib("weibull"));
  m.parameter("m") = lm::intercept_term() + lm::linear_term({"age", "treatment"});
  m.parameter("sigma") = lm::intercept_term() + lm::linear_term("treatment");
  return m;
}

inline lm::model_description zero_inflated() {
  lm::model_description m;
  m.response("visits", lm::named_distrib("negbin2").inflated_at(0));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("age") + lm::offset_term("log_exposure");
  m.parameter("mass_at_0") = lm::intercept_term() + lm::linear_term("insured");
  return m;
}

inline lm::model_description score_driven_scale() {
  lm::model_description m;
  m.response("r", lm::named_distrib("student_t1").hold("nu", 5.0));
  m.parameter("mu") = lm::intercept_term();
  m.parameter("sigma") = lm::intercept_term() + lm::score_driven_term({.order = "day"});
  return m;
}

inline lm::model_description hidden_states() {
  lm::model_description m;
  m.response("waiting", lm::named_distrib("gaussian1").hidden_states(2, {.order = "t"}));
  m.parameter("mu").per_component() = lm::intercept_term();
  m.parameter("sigma").per_component() = lm::intercept_term();
  return m;
}

inline lm::model_description latent_classes() {
  lm::model_description m;
  m.response("count", lm::named_distrib("poisson").latent_classes(3, {.by = "id"}));
  m.parameter("mu").per_component() = lm::intercept_term() + lm::linear_term("time");
  m.component_weight() = lm::intercept_term() + lm::linear_term("z");
  return m;
}

inline lm::model_description break_points() {
  lm::model_description m;
  auto u = m.effects("subject", {.by = "id", .size = 3});
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("t") + u[1]
                    + lm::break_point_term("t", {.kind = lm::slope_change, .count = 1})
                          .position(lm::intercept_term() + u[2])
                          .change(lm::intercept_term() + u[3]);
  return m;
}

inline lm::model_description copula() {
  lm::model_description m;
  m.response({"cost", "stay", "time"},
             lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("gamma1"), lm::named_distrib("weibull")},
                                lm::unstructured_correlation()));
  m.parameter("cost.mu") = lm::intercept_term() + lm::linear_term("age");
  m.parameter("stay.mu") = lm::intercept_term() + lm::linear_term("age");
  m.parameter("time.m") = lm::intercept_term() + lm::linear_term("age");
  m.parameter("correlation") = lm::intercept_term() + lm::linear_term("severity");
  return m;
}

inline lm::model_description coupled_effects() {
  lm::model_description m;
  auto u = m.effects("hospital", {.by = "hospital"});
  u.coordinate("level", lm::named_distrib("gamma1").hold("mu", 1.0));
  u.coordinate("spread", lm::named_distrib("gaussian1").hold("mu", 0.0));
  u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  u.hyper("correlation") = lm::intercept_term() + lm::linear_term("teaching");

  m.response("stay", lm::named_distrib("gamma1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("age") + u["level"];
  m.parameter("phi") = lm::intercept_term() + u["spread"];
  return m;
}

inline lm::model_description smooth_of_predictor() {
  lm::model_description m;
  auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("dose"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = lm::intercept_term() + lm::smooth_of_term(eta, {.dimension = 8});
  return m;
}

inline lm::model_description box_cox_shared_effects() {
  lm::model_description m;
  auto u = m.effects("subject", {.by = "Subject", .size = 2});
  m.response(lm::box_cox_response("distance"), lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("age") + u[1];
  m.parameter("sigma") = lm::intercept_term() + u[2];
  return m;
}

// effects dependent across the levels of their grouping: a random walk over the years
inline lm::model_description random_walk_levels() {
  lm::model_description m;
  auto u = m.effects("year", {.by = "year", .size = 1});
  u.across_levels(lm::random_walk_structure(1), {.order = "year"});
  m.parameter("mu") = lm::intercept_term() + u[1];
  return m;
}

// a row that reads two levels of one factor
inline lm::model_description bradley_terry() {
  lm::model_description m;
  auto a = m.effects("ability", {.by = "player", .size = 1});
  m.response("first_wins", lm::named_distrib("bernoulli"));
  m.parameter("mu") = a[1].at("first") - a[1].at("second");
  return m;
}

// a variable selected jointly in the mean and in the dispersion
inline lm::model_description joint_selection() {
  lm::model_description m;
  auto pair = lm::group_lasso_law({.sigma = lm::hold_value(1.0)});
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", pair).joined("selection");
  m.parameter("phi") = lm::intercept_term() + lm::penalized_term("X", pair).joined("selection");
  return m;
}

// one correlation of a copula read from the mean of a margin
inline lm::model_description correlation_of_mean() {
  lm::model_description m;
  m.parameter("correlation[1]") = lm::formula_term("a + b * log(m)", {{"a", lm::intercept_term()},
                                      {"b", lm::intercept_term()}, {"m", m.parameter("stay.mu").value()}});
  return m;
}

// a recursion with levels in two parameters, where the score of one moves the level of the other
inline lm::model_description joint_recursion() {
  lm::model_description m;
  m.response("r", lm::named_distrib("student_t1").hold("nu", 5.0));
  auto g = m.score_driven("volatility", {.order = "day", .series = "asset", .scaling = 0.5});
  g.level("sigma");
  g.level("mu").score_of("sigma", {1, 2})
               .level_of("sigma", {1})
               .inside(lm::linear_term("x"));
  g.start(lm::stationary_start());
  m.parameter("mu") = lm::intercept_term() + g["mu"];
  m.parameter("sigma") = lm::intercept_term() + g["sigma"];
  return m;
}

using model_function = lm::model_description (*)();

inline const std::vector<std::pair<std::string, model_function>>& all_models() {
  static const std::vector<std::pair<std::string, model_function>> models = {
      {"linear_regression", linear_regression},
      {"additive", additive},
      {"crossed_effects", crossed_effects},
      {"lasso_held", lasso_held},
      {"lasso_candidates", lasso_candidates},
      {"nonlinear_curve", nonlinear_curve},
      {"interval_censored", interval_censored},
      {"zero_inflated", zero_inflated},
      {"score_driven_scale", score_driven_scale},
      {"hidden_states", hidden_states},
      {"latent_classes", latent_classes},
      {"break_points", break_points},
      {"copula", copula},
      {"coupled_effects", coupled_effects},
      {"smooth_of_predictor", smooth_of_predictor},
      {"box_cox_shared_effects", box_cox_shared_effects},
      {"random_walk_levels", random_walk_levels},
      {"bradley_terry", bradley_terry},
      {"joint_selection", joint_selection},
      {"correlation_of_mean", correlation_of_mean},
      {"joint_recursion", joint_recursion},
  };
  return models;
}

// The models differ and so do their texts; a copy of the second has the text of the second.
inline bool texts_and_values_differ(const lm::model_description& a, const lm::model_description& b) {
  const lm::model_description copy = b;
  return a != b && copy == b && lm::description_text(a) != lm::description_text(b) &&
         lm::description_text(copy) == lm::description_text(b);
}

// A model whose parameter mu has the given equation.
inline lm::model_description with_equation(lm::term_sum equation) {
  lm::model_description m;
  m.parameter("mu") = std::move(equation);
  return m;
}

// A model whose response has the given law.
inline lm::model_description with_law(lm::distrib_description law) {
  lm::model_description m;
  m.response("y", std::move(law));
  return m;
}

// Every two of the models differ, in value and in text.
inline bool all_differ(const std::vector<lm::model_description>& models) {
  for (std::size_t i = 0; i < models.size(); ++i)
    for (std::size_t j = 0; j < models.size(); ++j)
      if (i != j && !texts_and_values_differ(models[i], models[j])) return false;
  return true;
}
inline bool equations_differ(std::vector<lm::term_sum> equations) {
  std::vector<lm::model_description> models;
  for (auto& e : equations) models.push_back(with_equation(std::move(e)));
  return all_differ(models);
}
inline bool laws_differ(std::vector<lm::distrib_description> laws) {
  std::vector<lm::model_description> models;
  for (auto& l : laws) models.push_back(with_law(std::move(l)));
  return all_differ(models);
}
inline bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

}  // namespace model_description_test
