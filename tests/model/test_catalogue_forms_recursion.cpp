// poisson with a score-driven recursion against its list.
// The passes are those of the unit of the library, declared here and not compiled again.
#include "../engine/recursion_models.hpp"
#include "catalogue_form_common.hpp"

#include <laplace/engine/detail/recursion_instances.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::poisson_distrib;
using passes_law = D;
}  // namespace

LAPLACE_RECURSION_INNER_S(extern, passes_law, 1)
LAPLACE_RECURSION_INNER_S(extern, passes_law, 2)
LAPLACE_RECURSION_INNER_S(extern, passes_law, 3)
LAPLACE_RECURSION_INNER_S(extern, passes_law, 4)
LAPLACE_RECURSION_INNER_V(extern, passes_law, 1)
LAPLACE_RECURSION_INNER_V(extern, passes_law, 2)
LAPLACE_RECURSION_INNER_V(extern, passes_law, 3)
LAPLACE_RECURSION_INNER_V(extern, passes_law, 4)
LAPLACE_RECURSION_OUTER_S(extern, passes_law, 1)
LAPLACE_RECURSION_OUTER_S(extern, passes_law, 2)
LAPLACE_RECURSION_OUTER_S(extern, passes_law, 3)
LAPLACE_RECURSION_OUTER_S(extern, passes_law, 4)
LAPLACE_RECURSION_OUTER_V(extern, passes_law, 1)
LAPLACE_RECURSION_OUTER_V(extern, passes_law, 2)
LAPLACE_RECURSION_OUTER_V(extern, passes_law, 3)
LAPLACE_RECURSION_OUTER_V(extern, passes_law, 4)

TEST_CASE("compiled forms: poisson with a recursion") {
  small_model a;
  a.spec = engine_test::score_simulated_spec("poisson", 6, 40, 0.0, 31, &a.x0);
  a.penalties = {engine_test::univariate_prior(ld::gaussian1_distrib{}, 1, 1, 1, {0}, {1.0})};
  compare_form<le::recursive_distrib_list<D>>(
      list_case(D{}, a),
      catalogue_case(lm::named_distrib("poisson"), {.capabilities = {.rows = true, .score_recursion = true}}, a));
}
