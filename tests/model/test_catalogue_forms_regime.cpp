// poisson with a hidden chain of two states against its list.
// Its kernels are those of laplace_recursion_instances (tests/CMakeLists.txt).
#undef LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../engine/regime_common.hpp"
#include "catalogue_form_common.hpp"

namespace {
using namespace catalogue_form_test;
using D = regime_test::poisson_mixture;
}  // namespace

TEST_CASE("compiled forms: poisson with two hidden states") {
  const small_model a =
      with_group_prior(regime_test::regime_reference_spec(), {0.1, 0.25, 1.4, 0.35, 1.5, 0.0, 0.0, 0.0});
  compare_form<le::hidden_chain_distrib_list<D>>(
      list_case(D{}, a), catalogue_case(lm::named_distrib("poisson").hidden_states(2, {.order = "t"}), {}, a));
}
