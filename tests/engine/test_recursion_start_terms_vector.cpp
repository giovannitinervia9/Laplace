// Explanatory variables on the free start of gas_pq and gas_joint recursions (row_recursion::start_terms), against
// models with one free start per series.
#include "recursion_start_terms_common.hpp"
#include "recursion_value_models.hpp"

#include <algorithm>
#include <cstddef>
#include <string>

using namespace start_terms_test;

constexpr double start_bound = 1e-12;

TEST_CASE("engine: gas_pq with explanatory variables of the start, against one start for each series") {
  for (const double d : {0.0, 1.0}) {
    for (const int variant : {0, 1}) {
      const std::string label =
          "gas_pq d=" + std::to_string(static_cast<int>(d)) + " variant " + std::to_string(variant);
      check_start_twin<recursive_distribs>(label, gaspq_reference_spec("p2q1_free", d), variant, 2, start_bound);
    }
  }
}

TEST_CASE("engine: gas_joint with explanatory variables of the starts, against one start for each series") {
  const le::row_model_spec a = joint_reference_spec("j2_lags_free_level");
  for (const int variant : {0, 1}) {
    const std::string label = "gas_joint variant " + std::to_string(variant);
    check_start_twin<recursive_distribs>(label, a, variant, 2, start_bound);
  }

  start_twin tw = with_start_terms(a, 0);
  auto& terms = tw.b.reduction.recursion.start_terms;
  terms.erase(
      std::remove_if(terms.begin(), terms.end(), [](const le::row_recursion_start_term& t) { return t.level == 1; }),
      terms.end());
  const int N0 = a.n_global;
  const int K = a.group_width;
  for (int s = 0; s < a.n_groups; ++s) {
    const int row = N0 + s * K + 1;
    tw.J[static_cast<std::size_t>(row) * static_cast<std::size_t>(tw.Nb) + static_cast<std::size_t>(N0 + K + 1)] = 0.0;
  }
  start_terms_test::detail::check_start_twin_pair<recursive_distribs>("gas_joint variant 0 level 1 without term", a, tw, 2, start_bound);
}

TEST_CASE("engine: explanatory variables of the start beside coefficients read from values") {
  le::row_model_spec joint = recursion_value_test::joint_value_spec(false);
  joint.group = joint.reduction.recursion.series;
  joint.n_groups = 2;
  joint.group_width = 2;
  joint.reduction.recursion.start = le::row_recursion_start::free;
  joint.reduction.recursion.start_slots = {joint.n_global, joint.n_global + 1};
  for (const int variant : {0, 1}) {
    const std::string label = " with values, variant " + std::to_string(variant);
    for (const double d : {0.0, 1.0})
      check_start_twin<recursive_distribs>("gas_pq d=" + std::to_string(static_cast<int>(d)) + label,
                                           recursion_value_test::pq_value_spec(d, false), variant, 2, start_bound);
    check_start_twin<recursive_distribs>("gas_joint" + label, joint, variant, 2, start_bound);
  }
}
