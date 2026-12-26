// Shared parts across components and equations: a parameter held in one component, and a smooth and a random term in a shared value.
#include <doctest/doctest.h>

#include "../engine/engine_models.hpp"
#include "penalty_common.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace penalty_test;

namespace {

numbers design_matrix(const lm::lowered_model& l, int p) {
  const std::size_t rows = 6, cols = l.coordinates.size();
  numbers out(rows * cols, 0.0);
  for (const le::design_entries& d : l.spec.design) {
    if (d.predictor != p) continue;
    for (std::size_t i = 0; i < rows; ++i)
      for (int e = 0; e < d.width; ++e) {
        const std::size_t at = i * static_cast<std::size_t>(d.width) + static_cast<std::size_t>(e);
        if (d.coefficient[at] >= 0) out[i * cols + static_cast<std::size_t>(d.coefficient[at])] += d.value[at];
      }
  }
  return out;
}

}  // namespace

TEST_CASE("shared parts: a parameter held in one component") {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").mixture(2));
  m.parameter("mu").per_component() = lm::intercept_term();
  m.parameter("sigma").component(1) = lm::intercept_term().hold(0.25);
  m.parameter("sigma").component(2) = lm::intercept_term();
  const auto l = lowered(m);
  check_coordinates(l, {"mu[1] | intercept | intercept", "sigma[1] | intercept | intercept",
                        "mu[2] | intercept | intercept", "sigma[2] | intercept | intercept",
                        "component_weight[1] | intercept | intercept"});
  CHECK(l.held == std::vector<lm::held_coordinate>{{1, 0.25}});

  lm::model_description free = m;
  free.parameter("sigma").component(1) = lm::intercept_term();
  const auto l_free = lowered(free);
  CHECK(l_free.held.empty());
  check_same_spec(l.spec, l_free.spec);
  CHECK_NOTHROW(le::build_row_model(l.spec, static_cast<int>(l.spec.param_value.size())));
}

TEST_CASE("shared parts: a smooth and a random term in a value that two equations read") {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  const lm::term_sum v = m.value("v", lm::smooth_term("x", {.dimension = 5}) + lm::random_term("g"));
  m.parameter("mu") = lm::intercept_term() + v;
  m.parameter("sigma") = lm::intercept_term() + v;
  const auto l = lowered(m);
  REQUIRE(l.smooths.size() == 1);
  REQUIRE(l.coordinates.size() == 9);

  const lm::lowered_smooth& s = l.smooths[0];
  const auto single = lowered(gaussian(lm::intercept_term() + lm::smooth_term("x", {.dimension = 5})));
  REQUIRE(single.smooths.size() == 1);
  const numbers single_design = design_matrix(single, 0);
  const std::size_t single_cols = single.coordinates.size();
  const int single_first = single.smooths[0].first;

  const auto intercept_col = [&](const std::string& equation) {
    for (std::size_t j = 0; j < l.coordinates.size(); ++j)
      if (l.coordinates[j].equation == equation && l.coordinates[j].label == "intercept") return j;
    FAIL("no intercept coordinate for " << equation);
    return std::size_t{0};
  };
  const std::size_t mu_col = intercept_col("mu"), sigma_col = intercept_col("sigma");
  const codes levels{0, 0, 1, 1, 2, 2};
  const std::size_t rows = 6, cols = l.coordinates.size();

  for (int pred = 0; pred < 2; ++pred) {
    numbers expected(rows * cols, 0.0);
    const std::size_t own = pred == 0 ? mu_col : sigma_col;
    for (std::size_t i = 0; i < rows; ++i) {
      expected[i * cols + own] = 1.0;
      for (int k = 0; k < 4; ++k)
        expected[i * cols + static_cast<std::size_t>(s.first + k)] =
            single_design[i * single_cols + static_cast<std::size_t>(single_first + k)];
      expected[i * cols + static_cast<std::size_t>(l.spec.n_global + levels[i])] = 1.0;
    }
    CHECK(design_matrix(l, pred) == expected);
  }

  int shared_count = 0;
  for (std::size_t j = 0; j < cols; ++j) {
    if (j == mu_col || j == sigma_col) continue;
    ++shared_count;
    CHECK(l.coordinates[j].parameters == std::vector<int>{0, 1});
  }
  CHECK(shared_count == 7);

  const lm::lowered_penalties p = lm::lower_penalties(m, small_table(), l);
  REQUIRE(p.blocks.size() == 2);
  REQUIRE(p.coordinates.size() == 2);
  numbers natural(2);
  for (std::size_t k = 0; k < 2; ++k) natural[k] = p.coordinates[k].name == "lambda" ? 2.5 : 0.7;
  const std::vector<le::penalty_term> smooth_terms{
      engine_test::smooth_prior(s.first, 4, s.penalty.at(0), -1, std::log(2.5))};
  check_same_penalty("shared value smooth and random", terms_at(p, natural), cols, [&](const numbers& x) {
    penalty_sum e = sum_of(smooth_terms, x);
    for (int level = 0; level < 3; ++level) add_gaussian(e, x, {l.spec.n_global + level}, {1.0 / 0.49});
    return e;
  });

  CHECK_NOTHROW(le::build_row_model(l.spec, 2));
}
