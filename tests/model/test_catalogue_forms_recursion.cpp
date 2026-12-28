// poisson with a score-driven recursion against its list.
// Its kernels are those of laplace_recursion_instances (tests/CMakeLists.txt).
#undef LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../engine/recursion_models.hpp"
#include "catalogue_form_common.hpp"

namespace {
using namespace catalogue_form_test;
using D = ld::poisson_distrib;
}  // namespace

TEST_CASE("compiled forms: poisson with a recursion") {
  small_model a;
  a.spec = engine_test::score_simulated_spec("poisson", 6, 40, 0.0, 31, &a.x0);
  a.penalties = {engine_test::univariate_prior(ld::gaussian1_distrib{}, 1, 1, 1, {0}, {1.0})};
  compare_form<le::recursive_distrib_list<D>>(
      list_case(D{}, a),
      catalogue_case(lm::named_distrib("poisson"), {.capabilities = {.rows = true, .score_recursion = true}}, a));
}
