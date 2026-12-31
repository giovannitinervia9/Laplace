// row_recursion::step_start_value: declared start values, weighted coordinates, missing intercepts and refusals.
#include "recursion_coef_models.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace recursion_coef_test;

namespace {

void refused(const char* what, const std::function<void(le::row_model_spec&)>& change, le::row_model_spec s) {
  change(s);
  std::string message;
  try {
    (void)le::build_row_model(s, 2, 16);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(std::string(what), ": ", message);
  CHECK(message.find(what) != std::string::npos);
}

}  // namespace

TEST_CASE("engine: step_start_value moves where the four starts put the natural values") {
  le::row_model_spec s = gas_reference_spec(true);
  s.reduction.recursion.step_start_value = {{.value = 3}, {.value = 2}};
  const le::row_model m = le::build_row_model(s, 2, 16);
  const auto starts = le::row_model_start_values<recursive_distribs>(m);
  REQUIRE(starts.size() == 4);
  for (std::size_t k = 0; k < 4; ++k) {
    CHECK(std::fabs(starts[k][5] - le::row_recursion_start_values[k][0]) <= 1e-15);
    CHECK(std::fabs(starts[k][4] - le::row_recursion_start_values[k][1]) <= 1e-15);
  }

  s.reduction.recursion.step_start_value = {{.value = 5}, {.value = 2}};
  const le::row_model m_link = le::build_row_model(s, 2, 16);
  const auto starts_link = le::row_model_start_values<recursive_distribs>(m_link);
  REQUIRE(starts_link.size() == 4);
  for (std::size_t k = 0; k < 4; ++k) {
    CHECK(std::fabs(starts_link[k][5] - std::atanh(le::row_recursion_start_values[k][0])) <= 1e-14);
    CHECK(std::fabs(starts_link[k][4] - le::row_recursion_start_values[k][1]) <= 1e-15);
  }
}

TEST_CASE("engine: step_start_value on_coordinates with weights and offsets") {
  le::row_model_spec s = gas_reference_spec(true);
  s.group.clear();
  s.n_groups = 0;
  s.group_width = 0;
  s.design.pop_back();
  s.n_global = 8;

  const std::size_t n = s.y.size();
  s.offset.resize(4);
  s.offset[2].resize(n);
  s.offset[3].resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    s.offset[2][i] = 0.1 + 0.02 * static_cast<double>(i);
    s.offset[3][i] = -0.3 + 0.01 * static_cast<double>(i);
  }
  const double m2 = std::accumulate(s.offset[2].begin(), s.offset[2].end(), 0.0) / static_cast<double>(n);
  const double m3 = std::accumulate(s.offset[3].begin(), s.offset[3].end(), 0.0) / static_cast<double>(n);

  s.reduction.recursion.step_start_value = {
      {.on_coordinates = true, .coordinate = {4, 6}, .weight = {0.25, -2.0}},
      {.on_coordinates = true, .coordinate = {5, 7}, .weight = {0.25, -2.0}},
  };
  const le::row_model m = le::build_row_model(s, 2, 16);
  const auto starts = le::row_model_start_values<recursive_distribs>(m);
  REQUIRE(starts.size() == 4);
  for (std::size_t k = 0; k < 4; ++k) {
    const double a_k = le::row_recursion_start_values[k][0];
    const double a_x = std::atanh(le::row_recursion_start_values[k][1]);
    CHECK(std::fabs(starts[k][4] - 0.25 * (a_k - m2)) <= 1e-14);
    CHECK(std::fabs(starts[k][6] - (-2.0) * (a_k - m2)) <= 1e-14);
    CHECK(std::fabs(starts[k][5] - 0.25 * (a_x - m3)) <= 1e-14);
    CHECK(std::fabs(starts[k][7] - (-2.0) * (a_x - m3)) <= 1e-14);
  }
}

TEST_CASE("engine: step_start_value on_coordinates without coordinates accepts a predictor without an intercept") {
  le::row_model_spec s = gas_reference_spec(true);
  const std::size_t n = s.y.size();
  std::vector<double> cov(n);
  for (std::size_t i = 0; i < n; ++i) cov[i] = static_cast<double>(i + 1) / static_cast<double>(n);
  s.design[4] = le::design_column(2, cov, 4);

  const le::row_model without = le::build_row_model(s, 2, 16);
  CHECK_THROWS_WITH_AS((void)le::row_model_start_values<recursive_distribs>(without), doctest::Contains("no intercept"),
                       std::invalid_argument);

  s.reduction.recursion.step_start_value = {{.on_coordinates = true}, {}};
  const le::row_model with = le::build_row_model(s, 2, 16);
  const auto starts = le::row_model_start_values<recursive_distribs>(with);
  REQUIRE(starts.size() == 4);
  for (std::size_t k = 0; k < 4; ++k) {
    CHECK(starts[k][4] == 0.0);
    CHECK(std::fabs(starts[k][5] - std::atanh(le::row_recursion_start_values[k][1])) <= 1e-14);
  }
}

TEST_CASE("engine: step_start_value refused by build_row_model") {
  const le::row_model_spec s = gas_reference_spec(true);
  using S = le::row_model_spec;
  refused("one entry per entry of step_value", [](S& m) { m.reduction.recursion.step_start_value = {{}}; }, s);
  refused("one entry per entry of step_value", [](S& m) { m.reduction.recursion.step_start_value = {{}, {}, {}}; }, s);
  refused("must name a value of the model",
          [](S& m) { m.reduction.recursion.step_start_value = {{.value = -2}, {}}; }, s);
  refused("must name a value of the model",
          [](S& m) { m.reduction.recursion.step_start_value = {{.value = 6}, {}}; }, s);
  refused("coordinates outside the groupings",
          [](S& m) {
            m.reduction.recursion.step_start_value = {
                {.on_coordinates = true, .coordinate = {-1}, .weight = {1.0}}, {}};
          },
          s);
  refused("coordinates outside the groupings",
          [](S& m) {
            m.reduction.recursion.step_start_value = {
                {.on_coordinates = true, .coordinate = {6}, .weight = {1.0}}, {}};
          },
          s);
  refused("on_coordinates to read them",
          [](S& m) {
            m.reduction.recursion.step_start_value = {
                {.on_coordinates = false, .coordinate = {4}, .weight = {1.0}}, {}};
          },
          s);
  refused("one weight per coordinate",
          [](S& m) {
            m.reduction.recursion.step_start_value = {
                {.on_coordinates = true, .coordinate = {4}, .weight = {1.0, 2.0}}, {}};
          },
          s);
  refused("weights of a step start value must be finite",
          [](S& m) {
            m.reduction.recursion.step_start_value = {
                {.on_coordinates = true, .coordinate = {4}, .weight = {std::numeric_limits<double>::infinity()}}, {}};
          },
          s);
}
