// validate(), check() and description_text() for the smooth options: difference penalties, common smoothing parameters
// across margins and levels, and explicit basis range.
#include "plan_common.hpp"
#include "validate_common.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace validate_test;
using lm::intercept_term;
using lm::linear_term;
using lm::smooth_basis;
using lm::smooth_term;
using lm::tensor_smooth_term;

TEST_CASE("validate smooth options: range, difference penalty and common_to_levels") {
  const auto smooth = [](lm::smooth_options o) { return gaussian(intercept_term() + smooth_term("x", std::move(o))); };
  const std::string at = "parameter `mu`, term `smooth(x)`: ";

  // range
  check_error(smooth({.basis = smooth_basis::cyclic, .period = 12.0, .range = lm::value_range{0.0, 10.0}}),
              code::not_applicable, at + "a periodic basis takes no `range`. Give its `period` and `origin`");
  check_error(smooth({.basis = smooth_basis::fourier, .period = 12.0, .range = lm::value_range{0.0, 10.0}}),
              code::not_applicable, at + "a periodic basis takes no `range`. Give its `period` and `origin`");
  check_error(smooth({.range = lm::value_range{0.0, INFINITY}}), code::invalid_number,
              at + "the ends of `range` must be finite");
  check_error(smooth({.range = lm::value_range{std::nan(""), 10.0}}), code::invalid_number,
              at + "the ends of `range` must be finite");
  check_error(smooth({.range = lm::value_range{6.0, 1.0}}), code::bounds_out_of_order,
              at + "the `range` of the basis goes from 6 to 1");
  check_error(smooth({.range = lm::value_range{3.0, 3.0}}), code::bounds_out_of_order,
              at + "the `range` of the basis goes from 3 to 3");
  {
    const lm::model_error_place place = check_error(
        smooth({.range = lm::value_range{2.0, 5.0}}), code::invalid_number,
        at + "column `x` is 1 at row 1 (2 such rows), outside the `range` of the basis, from 2 to 5. "
             "Give a `range` that holds the data");
    CHECK(place.row == 1);
    CHECK(place.column == "x");
  }
  {
    const lm::model_error_place place = check_error(
        gaussian(intercept_term() +
                 tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4}, {.dimension = 5, .range = lm::value_range{0.0, 2.0}}}})),
        code::invalid_number,
        "parameter `mu`, term `tensor_smooth(x, z)`, margin 2: column `z` is -1 at row 2 (2 such rows), outside the "
        "`range` of the basis, from 0 to 2. Give a `range` that holds the data");
    CHECK(place.row == 2);
    CHECK(place.column == "z");
  }

  // difference_penalty
  check_error(smooth({.basis = smooth_basis::legendre, .penalty = lm::difference_penalty(2)}), code::not_applicable,
              at + "a penalty on differences needs a basis of B-splines. Penalize a derivative instead");
  check_error(smooth({.basis = smooth_basis::fourier, .penalty = lm::difference_penalty(2), .period = 12.0}),
              code::not_applicable,
              at + "a penalty on differences needs a basis of B-splines. Penalize a derivative instead");
  check_error(smooth({.penalty = lm::difference_penalty(0)}), code::invalid_number,
              at + "the order of the differences in the penalty must be 1, 2 or 3");
  check_error(smooth({.penalty = lm::difference_penalty(4)}), code::invalid_number,
              at + "the order of the differences in the penalty must be 1, 2 or 3");
  check_error(smooth({.dimension = 2, .penalty = lm::difference_penalty(2)}), code::invalid_number,
              at + "a penalty on the differences of order 2 leaves nothing to penalize in dimension 2");

  // common_to_levels
  check_error(smooth({.common_to_levels = true}), code::not_applicable,
              at + "`common_to_levels` is about the curves of the levels of a factor, and `by` is not one");
  check_error(smooth({.by = "z", .common_to_levels = true}), code::not_applicable,
              "parameter `mu`, term `smooth(x, by = z)`: `common_to_levels` is about the curves of the levels of a "
              "factor, and `by` is not one");
  check_error(gaussian(intercept_term() + tensor_smooth_term({"x", "z"}, {.common_to_levels = true})),
              code::not_applicable,
              "parameter `mu`, term `tensor_smooth(x, z)`: `common_to_levels` is about the curves of the levels of a "
              "factor, and `by` is not one");

  // valid models
  check_valid(smooth({.dimension = 7, .penalty = lm::difference_penalty(1)}));
  check_valid(smooth({.dimension = 7, .penalty = lm::difference_penalty(2)}));
  check_valid(smooth({.dimension = 7, .penalty = lm::difference_penalty(3)}));
  check_valid(smooth({.basis = smooth_basis::cyclic, .dimension = 6, .penalty = lm::difference_penalty(2), .period = 6.0}));
  check_valid(smooth({.dimension = 6, .range = lm::value_range{0.0, 10.0}}));
  check_valid(smooth({.dimension = 5, .by = "h", .common_to_levels = true}));
  check_valid(gaussian(intercept_term() +
                       tensor_smooth_term({"x", "z"},
                                          {.margins = {{.dimension = 4, .penalty = lm::difference_penalty(2),
                                                        .range = lm::value_range{0.0, 10.0}},
                                                       {.dimension = 5, .range = lm::value_range{-2.0, 3.0}}},
                                           .common_to_margins = true,
                                           .by = "h",
                                           .common_to_levels = true})));
}

TEST_CASE("validate smooth options: identifiability with difference penalty and common_to_levels") {
  check_error(gaussian(intercept_term() + linear_term("x") + smooth_term("x", {.penalty = lm::difference_penalty(2)})),
              code::not_identified,
              "parameter `mu`: `x` enters more than once without a penalty, in `linear(x)`, `smooth(x)`. Take `x` out "
              "of `linear(x)`, or give the smooths a penalty on the derivative of order 1, in each margin of a surface: it "
              "leaves only "
              "the constant of a curve without a penalty");
  check_valid(gaussian(intercept_term() + linear_term("x") + smooth_term("x", {.penalty = lm::difference_penalty(1)})));
  check_valid(gaussian(intercept_term() + linear_term("x") +
                       smooth_term("x", {.degree = 0, .penalty = lm::difference_penalty(2)})));
  check_error(gaussian(intercept_term() + smooth_term("x", {.by = "h"}) +
                       smooth_term("x", {.by = "h", .common_to_levels = true})),
              code::not_identified,
              "parameter `mu`: `smooth(x, by = h)` and `smooth(x, by = h)` are the same smooth: the data cannot divide "
              "the curve between them. Keep one of them");
}

TEST_CASE("plan: hyperparameters of a surface by a factor across the four common forms") {
  const auto names = [](bool common_margins, bool common_levels) {
    const auto d = gaussian(intercept_term() +
                            tensor_smooth_term({"x", "z"},
                                               {.margins = {{.dimension = 4}, {.dimension = 5}},
                                                .common_to_margins = common_margins,
                                                .by = "h",
                                                .common_to_levels = common_levels}));
    const lm::model_plan p = plan_test::plan_of(d);
    std::vector<std::string> out;
    for (const lm::planned_hyperparameter& h : p.hyperparameters)
      out.push_back((h.part.empty() ? "" : h.part + ":") + h.name);
    return out;
  };
  CHECK(names(true, true) == labels{"lambda"});
  CHECK(names(false, true) == labels{"lambda[1]", "lambda[2]"});
  CHECK(names(true, false) == labels{"h[u]:lambda", "h[v]:lambda"});
  CHECK(names(false, false) == labels{"h[u]:lambda[1]", "h[u]:lambda[2]", "h[v]:lambda[1]", "h[v]:lambda[2]"});
}

TEST_CASE("description_text: new smooth options") {
  const std::string plain_smooth = lm::description_text(gaussian(intercept_term() + smooth_term("x")));
  CHECK(plain_smooth.find("range") == std::string::npos);
  CHECK(plain_smooth.find("common_to_levels") == std::string::npos);
  CHECK(plain_smooth.find("common_to_margins") == std::string::npos);

  const std::string plain_surface = lm::description_text(gaussian(intercept_term() + tensor_smooth_term({"x", "z"})));
  CHECK(plain_surface.find("range") == std::string::npos);
  CHECK(plain_surface.find("common_to_levels") == std::string::npos);
  CHECK(plain_surface.find("common_to_margins") == std::string::npos);

  const std::string with_range =
      lm::description_text(gaussian(intercept_term() + smooth_term("x", {.range = lm::value_range{0.0, 10.0}})));
  CHECK(with_range != plain_smooth);
  CHECK(with_range.find("\"range\"") != std::string::npos);

  const std::string with_common_levels =
      lm::description_text(gaussian(intercept_term() + smooth_term("x", {.by = "h", .common_to_levels = true})));
  const std::string without_common_levels =
      lm::description_text(gaussian(intercept_term() + smooth_term("x", {.by = "h"})));
  CHECK(with_common_levels != without_common_levels);
  CHECK(with_common_levels.find("\"common_to_levels\": true") != std::string::npos);

  const std::string with_common_margins =
      lm::description_text(gaussian(intercept_term() + tensor_smooth_term({"x", "z"}, {.common_to_margins = true})));
  CHECK(with_common_margins != plain_surface);
  CHECK(with_common_margins.find("\"common_to_margins\": true") != std::string::npos);

  const std::string with_diff =
      lm::description_text(gaussian(intercept_term() + smooth_term("x", {.penalty = lm::difference_penalty(2)})));
  CHECK(with_diff.find("\"kind\": \"difference\"") != std::string::npos);
  CHECK(with_diff.find("\"order\": 2") != std::string::npos);
}
