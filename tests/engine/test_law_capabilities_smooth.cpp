// One law registered for a smooth of a value and for a score-driven recursion through one object: the smooth gives the
// numbers of its own list. The recursion is in test_law_capabilities_recursion.cpp.
#include "law_table_common.hpp"
#include "multi_smooth_models.hpp"
#include "recursion_models.hpp"

#include <laplace/engine/law_operations_union.hpp>

template const laplace::engine::law_operations&
laplace::engine::law_operations_on<laplace::engine::smooth_distrib_list<engine_test::held_student>>();

namespace law_capabilities_test {
const laplace::engine::law_operations& smooth_and_recursion();  // in test_law_capabilities_recursion.cpp
}

namespace {
using namespace law_table_test;
using engine_test::held_student;

// the model "one" of multi_smooth_models.hpp with the Student t law of the recursion
law_case smooth_case() {
  auto mm = multi_smooth_test::make_model("one", 300, 8, 21u);
  mm.spec.distrib = 0;
  mm.spec.distrib_instance = engine_test::gas_simulated_spec(6, 40, true, 41u, nullptr).distrib_instance;
  constexpr int J = multi_smooth_test::smooth_dimension;
  std::vector<double> P(J * J, 0.0);
  for (int j = 0; j < J; ++j) P[j + J * j] = 1.0;
  law_case c;
  c.name = "smooth through the union";
  c.model = le::build_row_model(mm.spec, held_student::n_params);
  le::attach_law(c.model, law_capabilities_test::smooth_and_recursion());
  c.u0 = {-1.0, 0.5};
  c.penalties = {engine_test::group_gaussian_prior(mm.spec, 0, 0, 1.0),
                 engine_test::smooth_prior(mm.spec.smooths[0].coefficient_first, J, P, 1, c.u0[1])};
  c.hyperparameters = {{engine_test::log_link()}, {}};
  c.fixed = {0, 1};
  c.x0 = padded(mm.x0, c.model);
  return c;
}
}  // namespace

TEST_CASE("engine law capabilities: one law for a smooth of a value and for a recursion, the smooth") {
  const law_case c = smooth_case();
  compare_rows<le::smooth_distrib_list<held_student>>(c);
  compare_criterion<le::smooth_distrib_list<held_student>>(c);
}
