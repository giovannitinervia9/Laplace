// Shared by the tests of the lowering of recursions: the comparison of a recursion and of its charts field by field, and
// what changes in a specification written by hand when a description says the same model.
#pragma once

#include "lower_common.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace lower_test {

inline void check_same_recursion(const le::row_model_spec& a, const le::row_model_spec& b) {
  const le::row_recursion &p = a.reduction.recursion, &q = b.reduction.recursion;
  CHECK(p.series == q.series);
  CHECK(p.order == q.order);
  CHECK(p.lag == q.lag);
  CHECK(p.step == q.step);
  CHECK(p.state_predictor == q.state_predictor);
  CHECK(p.step_value == q.step_value);
  CHECK(p.score_power == q.score_power);
  CHECK(static_cast<int>(p.start) == static_cast<int>(q.start));
  CHECK(static_cast<int>(p.expected) == static_cast<int>(q.expected));
  CHECK(p.force_union == q.force_union);
  CHECK(p.start_slot == q.start_slot);
  CHECK(p.start_given == q.start_given);
  CHECK(p.level_slot == q.level_slot);
  CHECK(p.score_lags == q.score_lags);
  CHECK(p.state_lags == q.state_lags);
  CHECK(p.step_slot == q.step_slot);
  CHECK(p.filtered_predictors == q.filtered_predictors);
  CHECK(p.driver_predictors == q.driver_predictors);
  REQUIRE(p.terms.size() == q.terms.size());
  for (std::size_t e = 0; e < p.terms.size(); ++e) {
    CAPTURE(e);
    CHECK(p.terms[e].target == q.terms[e].target);
    CHECK(static_cast<int>(p.terms[e].source_kind) == static_cast<int>(q.terms[e].source_kind));
    CHECK(p.terms[e].source_index == q.terms[e].source_index);
    CHECK(p.terms[e].lag == q.terms[e].lag);
    CHECK(p.terms[e].slot == q.terms[e].slot);
  }
  CHECK(p.level_slots == q.level_slots);
  CHECK(p.start_slots == q.start_slots);
  CHECK(p.n_start_covariates == q.n_start_covariates);
  CHECK(p.start_covariates == q.start_covariates);
  REQUIRE(p.start_terms.size() == q.start_terms.size());
  for (std::size_t e = 0; e < p.start_terms.size(); ++e) {
    CHECK(p.start_terms[e].level == q.start_terms[e].level);
    CHECK(p.start_terms[e].covariate == q.start_terms[e].covariate);
    CHECK(p.start_terms[e].slot == q.start_terms[e].slot);
  }
  CHECK(p.n_exog == q.n_exog);
  CHECK(p.exog == q.exog);
  REQUIRE(p.exog_terms.size() == q.exog_terms.size());
  for (std::size_t e = 0; e < p.exog_terms.size(); ++e) {
    CHECK(p.exog_terms[e].level == q.exog_terms[e].level);
    CHECK(p.exog_terms[e].covariate == q.exog_terms[e].covariate);
    CHECK(p.exog_terms[e].slot == q.exog_terms[e].slot);
  }
}

inline std::vector<std::vector<int>> chart_slots(const le::row_model_spec& s) {
  std::vector<std::vector<int>> slots;
  for (const le::row_coordinate_chart& c : s.charts) slots.push_back(c.slots);
  return slots;
}

// A parameter held at a value: the engine's tests take it out of the law, a description gives it a predictor with an
// offset alone, after the others. The values of the nodes move by one.
inline void add_held_parameter(le::row_model_spec& s, double value) {
  const int before = s.n_predictors++;
  for (int& v : s.param_value) v += v >= before ? 1 : 0;
  s.param_value.push_back(before);
  s.offset.assign(static_cast<std::size_t>(s.n_predictors), {});
  s.offset.back().assign(s.y.size(), value);
  s.distrib_instance = {};
}

// The constant of level `k`, a column of ones of its predictor, taken from the design and added inside the step.
inline void move_constant_inside(le::row_model_spec& s, std::size_t k) {
  le::row_recursion& r = s.reduction.recursion;
  const int predictor = r.step == 2 ? r.filtered_predictors.at(k) : r.state_predictor;
  const auto at = std::ranges::find_if(s.design, [&](const le::design_entries& d) {
    return d.predictor == predictor && std::ranges::all_of(d.value, [](double v) { return v == 1.0; }) &&
           d.coefficient.front() < s.n_global;
  });
  REQUIRE(at != s.design.end());
  if (r.step == 2) {
    r.level_slots.resize(r.filtered_predictors.size(), -1);
    r.level_slots[k] = at->coefficient.front();
  } else {
    r.level_slot = at->coefficient.front();
  }
  s.design.erase(at);
}

// Coordinate `j` without a grouping becomes `place[j]`; the design keeps its order.
inline void renumber(le::row_model_spec& s, const std::vector<int>& place) {
  REQUIRE(static_cast<int>(place.size()) == s.n_global);
  const auto move = [&](int& c) {
    if (c >= 0 && c < s.n_global) c = place[static_cast<std::size_t>(c)];
  };
  for (le::design_entries& d : s.design)
    for (int& c : d.coefficient) move(c);
  le::row_recursion& r = s.reduction.recursion;
  move(r.start_slot), move(r.level_slot);
  for (std::vector<int>* slots : {&r.step_slot, &r.level_slots, &r.start_slots})
    for (int& c : *slots) move(c);
  for (auto& t : r.terms) move(t.slot);
  for (auto& t : r.exog_terms) move(t.slot);
  for (auto& t : r.start_terms) move(t.slot);
}

}  // namespace lower_test
