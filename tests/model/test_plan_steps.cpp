// check(): remarks about unequal steps in an order column of a series.
#include "plan_common.hpp"

#include <string>
#include <utility>
#include <vector>

using namespace plan_test;

namespace {

std::vector<std::string> step_remarks(const lm::model_description& m, const lm::data_table& t) {
  std::vector<std::string> found;
  for (const std::string& r : plan_of(m, t).remarks)
    if (r.find("taken as neighbours") != std::string::npos) found.push_back(r);
  return found;
}

lm::data_table series_table(numbers times, codes series = {}, labels names = {}) {
  numbers y(times.size());
  for (std::size_t i = 0; i < times.size(); ++i) y[i] = 1.0 + static_cast<double>(i);
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("time", std::move(times));
  if (!series.empty()) t.add_factor("s", std::move(series), std::move(names));
  return t;
}

}  // namespace

TEST_CASE("plan steps: one series") {
  const lm::model_description m = gaussian(lm::intercept_term() + lm::score_driven_term({.order = "time"}));
  CHECK(step_remarks(m, series_table({1, 2, 3, 4, 5, 6})).empty());
  CHECK(step_remarks(m, series_table({10, 20, 30, 40, 50, 60})).empty());
  const std::vector<std::string> expected{
      "The steps of `time` are unequal, first from 2 to 4: rows are taken as neighbours in their order, whatever the "
      "time between them."};
  CHECK(step_remarks(m, series_table({1, 2, 4, 5, 6, 7})) == expected);
  CHECK(step_remarks(m, series_table({7, 2, 5, 1, 6, 4})) == expected);
  CHECK(step_remarks(m, series_table({0.5, 1, 2.5, 3, 4, 5})).empty());
}

TEST_CASE("plan steps: several series") {
  const lm::model_description m =
      gaussian(lm::intercept_term() + lm::score_driven_term({.order = "time", .series = "s"}));
  const labels abc{"a", "b", "c"};
  CHECK(step_remarks(m, series_table({1, 2, 3, 5, 7, 9}, {0, 0, 0, 1, 1, 1}, abc)).empty());
  CHECK(step_remarks(m, series_table({1, 2, 4, 5, 1, 3, 4, 1, 2, 3}, {0, 0, 0, 0, 1, 1, 1, 2, 2, 2}, abc)) ==
        std::vector<std::string>{
            "2 series ordered by `time` have unequal steps, first `a` from 2 to 4: rows are taken as neighbours in "
            "their order, whatever the time between them."});
}
