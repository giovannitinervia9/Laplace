// The plain forms of poisson and negbin2 in the catalogue against their lists.
#include "catalogue_form_common.hpp"

#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>

namespace {
using namespace catalogue_form_test;
}  // namespace

TEST_CASE("compiled forms: poisson and negbin2, plain") {
  check_plain<ld::poisson_distrib>("poisson", log_mean_model(200, 10, 43, poisson_draw));
  check_plain<ld::negbin2_distrib>("negbin2", log_mean_model(200, 10, 44, [](auto& r, double mu) {
    return poisson_draw(r, mu * r.gamma(2.0) / 2.0);
  }, {0.7}));
}
