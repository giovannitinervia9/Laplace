// poisson with a hidden chain of two states against its list.
// The passes are those of the unit of the library, declared here and not compiled again.
#include "../engine/regime_common.hpp"
#include "catalogue_form_common.hpp"

#include <laplace/engine/detail/recursion_instances.hpp>

namespace {
using namespace catalogue_form_test;
using D = regime_test::poisson_mixture;
using passes_law = le::detail_recursion::chain_law<D>;
}  // namespace

LAPLACE_RECURSION_INNER_S(extern, passes_law, 2)
LAPLACE_RECURSION_INNER_S(extern, passes_law, 3)
LAPLACE_RECURSION_INNER_S(extern, passes_law, 4)
LAPLACE_RECURSION_INNER_V(extern, passes_law, 2)
LAPLACE_RECURSION_INNER_V(extern, passes_law, 3)
LAPLACE_RECURSION_INNER_V(extern, passes_law, 4)
LAPLACE_RECURSION_OUTER_S(extern, passes_law, 2)
LAPLACE_RECURSION_OUTER_S(extern, passes_law, 3)
LAPLACE_RECURSION_OUTER_S(extern, passes_law, 4)
LAPLACE_RECURSION_OUTER_V(extern, passes_law, 2)
LAPLACE_RECURSION_OUTER_V(extern, passes_law, 3)
LAPLACE_RECURSION_OUTER_V(extern, passes_law, 4)

TEST_CASE("compiled forms: poisson with two hidden states") {
  const small_model a =
      with_group_prior(regime_test::regime_reference_spec(), {0.1, 0.25, 1.4, 0.35, 1.5, 0.0, 0.0, 0.0});
  compare_form<le::hidden_chain_distrib_list<D>>(
      list_case(D{}, a), catalogue_case(lm::named_distrib("poisson").hidden_states(2, {.order = "t"}), {}, a));
}
