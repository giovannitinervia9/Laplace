// validate() on the models of description_models.hpp, each with a small table, and the error that carries several.
#include "model_tables.hpp"

#include <map>

using model_tables::add_response;
using model_tables::table_of;
using validate_test::code;
using validate_test::codes;
using validate_test::labels;
using validate_test::numbers;
namespace lm = laplace::model;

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
