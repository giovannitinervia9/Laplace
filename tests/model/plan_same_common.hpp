// Shared by the tests that give one model to check() and to the lowering with its penalties: both take it, and the counts of
// the plan are those of the engine's model, or both refuse it for one reason.
#pragma once

#include "plan_common.hpp"

#include <laplace/engine/row_model.hpp>
#include <laplace/model/penalty_lowering.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <map>
#include <optional>
#include <string>

namespace plan_same_test {

using namespace plan_test;

// The small table with what the responses of these tests read, and two factors that name the levels of `g`.
inline lm::data_table same_table() {
  lm::data_table t = small_table();
  t.add_column("event", numbers{1, 0, 1, 1, 0, 1});
  t.add_column("entry", numbers{0.1, 0.2, 0.1, 0.5, 0.0, 0.3});
  t.add_column("exit", numbers{9, 9, 9, 9, 9, 9});
  t.add_column("y3", numbers{1, 2, 1.5, 0.7, 0.3, 2.2});
  t.add_column("others", numbers{5, 2, 4, 3, 0, 1});
  t.add_factor("first", codes{0, 1, 2, 0, 1, 2}, labels{"a", "b", "c"});
  t.add_factor("second", codes{1, 2, 0, 2, 0, 1}, labels{"a", "b", "c"});
  return t;
}

// A library without the component for formulas refuses the models that need it, sums with a smooth of a value among them.
inline bool lacks_formulas([[maybe_unused]] const lm::model_error& error) {
#ifdef LAPLACE_TEST_HAS_FORMULA
  return false;
#else
  return std::string(error.what()).find("it needs the component for formulas") != std::string::npos;
#endif
}

// The numbers on which the engine's model is built, and the coordinates of its largest dense block.
inline void check_same_counts(const lm::model_plan& p, const laplace::engine::row_model_spec& s) {
  int block = s.n_global + s.group_width;
  for (const laplace::engine::row_grouping& g : s.crossed) block += g.width;
  CHECK(count_of(p, "linear predictors") == s.n_predictors);
  CHECK(count_of(p, "nodes") == static_cast<std::int64_t>(s.nodes.size()));
  CHECK(count_of(p, "coefficients outside groupings") == s.n_global);
  CHECK(count_of(p, "parameters of the law") == static_cast<std::int64_t>(s.param_value.size()));
  CHECK(count_of(p, "groupings") == static_cast<std::int64_t>((s.group_width > 0) + s.crossed.size()));
  CHECK(count_of(p, "bytes of the dense block of a thread") == 8 * (2 * block + block * (block + 1) / 2));
}

inline void check_same(const std::string& name, const lm::model_description& m, const lm::data_table& data = same_table(),
                       const lm::fit_options& options = {}) {
  CAPTURE(name);
  lm::lowered_model low;
  try {
    low = lm::lower_plain_model(m, data, lm::validate(m, data));
  } catch (const lm::model_error& error) {
    if (lacks_formulas(error)) return;
    throw;
  }
  lm::lower_penalties(m, data, low);
  const std::string refused = accepted(m, data, options);
  CHECK(refused == "");
  if (refused.empty()) check_same_counts(plan_of(m, data, options), low.spec);
}

// The one refusal of check() has the code of that of the lowering, and holds `text` as it does.
inline void check_both_refuse(const std::string& name, const lm::model_description& m, code expected, const std::string& text,
                              const lm::data_table& data = same_table()) {
  CAPTURE(name);
  const std::vector<std::int64_t> rows = lm::validate(m, data);
  std::optional<lm::model_error> of_lowering;
  try {
    lm::lower_penalties(m, data, lm::lower_plain_model(m, data, rows));
  } catch (const lm::model_error& e) {
    if (lacks_formulas(e)) return;
    of_lowering = e;
  }
  REQUIRE(of_lowering);
  CHECK(static_cast<int>(of_lowering->code()) == static_cast<int>(expected));
  CHECK(std::string(of_lowering->what()).find(text) != std::string::npos);
  const std::vector<std::string> of_check = refusals(m, data);
  CHECK(of_check.size() == 1);
  if (of_check.empty()) return;
  CHECK(of_check.front().starts_with(std::to_string(static_cast<int>(expected)) + ": "));
  CHECK(of_check.front().find(text) != std::string::npos);
}

}  // namespace plan_same_test
