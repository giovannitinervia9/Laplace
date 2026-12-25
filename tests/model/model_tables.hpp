// Shared by the tests of validate() and of check(): a table for each model of description_models.hpp.
#pragma once

#include "description_models.hpp"
#include "validate_common.hpp"

#include <cmath>

namespace model_tables {

using validate_test::codes;
using validate_test::labels;
using validate_test::numbers;
namespace lm = laplace::model;


// eight rows
inline const numbers positive = {1.5, 2.0, 0.5, 3.0, 2.5, 1.0, 4.0, 3.5};
inline const numbers signed_ = {0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 1.5, -2.0};
inline const numbers increasing = {1, 2, 3, 4, 5, 6, 7, 8};
inline const numbers binary = {0, 1, 1, 0, 1, 0, 0, 1};
inline const codes pairs = {0, 0, 1, 1, 2, 2, 3, 3};
inline const labels four = {"a", "b", "c", "d"};

inline lm::data_table table_of(const std::string& name) {
  lm::data_table t;
  const auto columns = [&](std::initializer_list<std::pair<const char*, numbers>> list) {
    for (const auto& [column, values] : list) t.add_column(column, numbers(values));  // a copy that the table owns
  };
  const auto matrix = [&] {
    t.add_matrix("X", numbers{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, 2, 2, 1, 0, 3}, 8, 2, lm::matrix_order::row_major);
  };
  if (name == "linear_regression") columns({{"y", signed_}, {"x1", increasing}, {"x2", positive}});
  if (name == "additive") columns({{"accel", positive}, {"times", increasing}});
  if (name == "crossed_effects") {
    columns({{"diameter", positive}});
    t.add_factor("plate", pairs, four);
    t.add_factor("sample", codes{0, 1, 0, 1, 0, 1, 0, 1}, labels{"A", "B"});
  }
  if (name == "lasso_held" || name == "lasso_candidates") columns({{"lrate", signed_}}), matrix();
  if (name == "nonlinear_curve") {
    columns({{"circumference", positive}, {"age", increasing}});
    t.add_factor("Tree", pairs, four);
  }
  if (name == "interval_censored")
    columns({{"time", {2, 3, 4, 5, 6, 7, 8, 9}},
             {"time_upper", {2, 4, INFINITY, 5, 7, 7, INFINITY, 10}},
             {"entry", {0, 1, 2, 0, 0, 3, 1, 1}},
             {"age", increasing},
             {"treatment", binary}});
  if (name == "zero_inflated")
    columns({{"visits", {0, 3, 0, 1, 2, 0, 5, 1}}, {"age", increasing}, {"log_exposure", signed_}, {"insured", binary}});
  if (name == "score_driven_scale") columns({{"r", signed_}, {"day", increasing}});
  if (name == "hidden_states") columns({{"waiting", positive}, {"t", increasing}});
  if (name == "latent_classes") {
    columns({{"count", {0, 3, 0, 1, 2, 0, 5, 1}}, {"time", increasing}, {"z", {1, 1, 0, 0, 2, 2, 1, 1}}});
    t.add_factor("id", pairs, four);
  }
  if (name == "break_points") {
    columns({{"y", signed_}, {"t", increasing}});
    t.add_factor("id", pairs, four);
  }
  if (name == "copula" || name == "correlation_of_mean")
    columns({{"cost", signed_}, {"stay", positive}, {"time", positive}, {"age", increasing}, {"severity", signed_}});
  if (name == "coupled_effects") {
    columns({{"stay", positive}, {"age", increasing}, {"teaching", {0, 0, 1, 1, 1, 1, 0, 0}}});
    t.add_factor("hospital", pairs, four);
  }
  if (name == "smooth_of_predictor") columns({{"y", signed_}, {"dose", increasing}});
  if (name == "box_cox_shared_effects") {
    columns({{"distance", positive}, {"age", increasing}});
    t.add_factor("Subject", pairs, four);
  }
  if (name == "random_walk_levels") {
    columns({{"y", signed_}});
    t.add_factor("year", pairs, labels{"2001", "2002", "2003", "2004"});
  }
  if (name == "bradley_terry") {
    columns({{"first_wins", binary}});
    t.add_factor("player", pairs, four);
    t.add_factor("first", codes{0, 1, 2, 3, 0, 1, 0, 2}, four);
    t.add_factor("second", codes{1, 2, 3, 0, 2, 3, 3, 1}, four);
  }
  if (name == "joint_selection") columns({{"y", positive}}), matrix();
  if (name == "joint_recursion") {
    columns({{"r", signed_}, {"day", {1, 2, 3, 4, 1, 2, 3, 4}}, {"x", signed_}});
    t.add_factor("asset", codes{0, 0, 0, 0, 1, 1, 1, 1}, labels{"A", "B"});
  }
  return t;
}

// Three of the models are descriptions of equations alone; a model that is fitted has a response.
inline void add_response(const std::string& name, lm::model_description& m) {
  if (name == "random_walk_levels") m.response("y", lm::named_distrib("gaussian1"));
  if (name == "joint_selection") m.response("y", lm::named_distrib("gamma1"));
  if (name == "correlation_of_mean") {
    m.response({"cost", "stay", "time"},
               lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("gamma1"), lm::named_distrib("weibull")},
                                  lm::unstructured_correlation()));
    m.parameter("stay.mu") = lm::intercept_term() + lm::linear_term("age");
  }
}

}  // namespace model_tables
