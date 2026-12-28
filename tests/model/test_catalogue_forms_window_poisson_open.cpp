// The windowed form of poisson without a window against the law itself.
#include "catalogue_form_window.hpp"

#include <laplace/distrib/poisson.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::poisson_distrib;
}  // namespace

TEST_CASE("compiled forms: poisson without a window equals the law itself") {
  const small_model a = bounded_response(log_mean_model(200, 10, 43, poisson_draw), 1.0, 6.0);
  compare_laws<le::distrib_list<D>>(
      list_case(D{}, a), catalogue_case(lm::named_distrib("poisson"), {.windowed = true}, in_window(a, {})));
}
