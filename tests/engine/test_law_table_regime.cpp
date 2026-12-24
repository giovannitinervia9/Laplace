// The table of operations against its list on a hidden Markov chain of two states, which has no start from the data.
#include "law_table_common.hpp"
#include "regime_common.hpp"

// read by test_law_capabilities_recursion.cpp too
template const laplace::engine::law_operations& laplace::engine::law_operations_on<regime_test::regime_distribs>();

namespace {
using namespace law_table_test;
using regime_test::poisson_mixture;
using regime_test::regime_distribs;

law_case regime_case() {
  const auto s = regime_test::regime_reference_spec();
  law_case c;
  c.name = "regime2";
  c.model = le::build_row_model(s, poisson_mixture::n_params);
  le::attach_law(c.model, le::law_operations_on<regime_distribs>());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.x0 = {0.1, 0.25, 1.4, 0.35, 1.5, 0.0, 0.0, 0.0};
  c.u0 = {std::log(0.4)};
  return c;
}
}  // namespace

TEST_CASE("engine law table: regime2, the table equals the list") {
  const law_case c = regime_case();
  compare_rows<regime_distribs>(c, 3);
  compare_inner_fit<regime_distribs>(c);
  compare_criterion<regime_distribs>(c);
  check_same_refusal("start", start<regime_distribs>(c), start<le::law_table>(c), "give x0");
}
