// validate() on the models of description_models.hpp, each with a small table, and the error that carries several.
#include "description_models.hpp"
#include "validate_common.hpp"

#include <cmath>
#include <map>

using validate_test::code;
using validate_test::codes;
using validate_test::labels;
using validate_test::numbers;
namespace lm = laplace::model;

namespace {

// eight rows
const numbers positive = {1.5, 2.0, 0.5, 3.0, 2.5, 1.0, 4.0, 3.5};
const numbers signed_ = {0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 1.5, -2.0};
const numbers increasing = {1, 2, 3, 4, 5, 6, 7, 8};
const numbers binary = {0, 1, 1, 0, 1, 0, 0, 1};
const codes pairs = {0, 0, 1, 1, 2, 2, 3, 3};
const labels four = {"a", "b", "c", "d"};

lm::data_table table_of(const std::string& name) {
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
void add_response(const std::string& name, lm::model_description& m) {
  if (name == "random_walk_levels") m.response("y", lm::named_distrib("gaussian1"));
  if (name == "joint_selection") m.response("y", lm::named_distrib("gamma1"));
  if (name == "correlation_of_mean") {
    m.response({"cost", "stay", "time"},
               lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("gamma1"), lm::named_distrib("weibull")},
                                  lm::unstructured_correlation()));
    m.parameter("stay.mu") = lm::intercept_term() + lm::linear_term("age");
  }
}

}  // namespace

TEST_CASE("validate: every model of the descriptions is valid for its table") {
  for (const auto& [name, make] : model_description_test::all_models()) {
    CAPTURE(name);
    lm::model_description m = make();
    add_response(name, m);
    validate_test::check_valid(m, table_of(name));
  }
}

TEST_CASE("validate: the models without a response are refused for that alone") {
  for (const char* name : {"random_walk_levels", "joint_selection", "correlation_of_mean"}) {
    CAPTURE(name);
    for (const auto& [other, make] : model_description_test::all_models())
      if (other == name)
        validate_test::check_error(make(), table_of(name), code::missing_statement,
                                   "response: the model has no response. Call `response()` with what is observed and its "
                                   "law");
  }
}

TEST_CASE("validate: all the errors are collected, in one text") {
  lm::model_description m = validate_test::gaussian(lm::intercept_term() + lm::linear_term("w") + lm::random_term("x"));
  m.parameter("shape") = lm::intercept_term();
  try {
    lm::validate(m, validate_test::small_table());
    FAIL("nothing was refused");
  } catch (const lm::model_validation_error& error) {
    REQUIRE(error.errors().size() == 3);
    CHECK(error.errors()[0].code() == code::unknown_name);
    CHECK(error.errors()[0].place().parameter == "mu");
    CHECK(error.errors()[0].place().term == "linear(w)");
    CHECK(error.errors()[0].place().column == "w");
    CHECK(error.errors()[1].code() == code::wrong_kind);
    CHECK(error.errors()[2].code() == code::unknown_name);
    CHECK(error.errors()[2].place().parameter == "shape");
    CHECK(error.code() == code::unknown_name);
    CHECK(error.sentence() == error.errors()[0].sentence());
    CHECK(std::string(error.what()) ==
          "the model has 3 errors:\n"
          "- parameter `mu`, term `linear(w)`: the table has no column `w`; its columns are `y`, `x`, `z`, `g`, `h`, `X`, "
          "`y2`, `one`, `day`, `size` and 3 more\n"
          "- parameter `mu`, term `random(x)`: column `x` is a numeric column, not a factor\n"
          "- `gaussian1` has no parameter `shape`; its parameters are `sigma`, `mu`");
  }
  // the same as a model_error, which is what a caller of the library catches
  CHECK_THROWS_AS(lm::validate(m, validate_test::small_table()), lm::model_error);
}

TEST_CASE("validate: without data the names of the columns are not checked, and the rest is") {
  CHECK_NOTHROW(lm::validate(validate_test::gaussian(lm::intercept_term() + lm::linear_term("w"))));
  try {
    lm::validate(validate_test::gaussian(lm::linear_term("w") + lm::linear_term("w")));
    FAIL("nothing was refused");
  } catch (const lm::model_validation_error& error) {
    validate_test::check_errors(error, code::not_identified,
                                "parameter `mu`: the column `w` enters twice, with a coefficient each time");
  }
}

TEST_CASE("validate: the example of the manual") {
  lm::data_table data;
  data.add_column("y", numbers{1.5, 2.0, 0.5});
  data.add_column("x", numbers{1.0, 2.0, 3.0});
  lm::model_description m;
  m.response("y", lm::named_distrib("gamma1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("z");
  m.parameter("shape") = lm::intercept_term();
  std::string text;
  try {
    lm::validate(m, data);
  } catch (const lm::model_validation_error& error) {
    text = error.what();
  }
  CHECK(text ==
        "the model has 2 errors:\n"
        "- parameter `mu`, term `linear(z)`: the table has no column `z`; its columns are `y`, `x`\n"
        "- `gamma1` has no parameter `shape`; its parameters are `phi`, `mu`");
}
