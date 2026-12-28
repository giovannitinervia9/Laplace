// Wide latent-class models (g3: K = 3 Gaussian with 8 predictors; k5: K = 5 Poisson with 9 predictors):
// inner value, gradient, observed information and complete-data information against mpmath
// (tools/reference/engine_latent_class_outer.py), and unit law values for k5.
#include "latent_class_wide.hpp"

#include <laplace/engine/unit_values.hpp>

#include <cmath>

namespace {
using namespace latent_class_test;
}

TEST_CASE("latent class wide: inner passes against mpmath (g3)") {
  const le::row_model m = le::build_row_model(wide_spec("g3"), g3_mixture::n_params);
  for (const std::string& pt : {"ordinary", "close", "rare"})
    check_reference<g3_mixture>(m, "g3", pt, inner_bound, outer_bound, false);
}

TEST_CASE("latent class wide: inner passes and unit values against mpmath (k5)") {
  const le::row_model m = le::build_row_model(wide_spec("k5"), k5_mixture::n_params);
  for (const std::string& pt : {"ordinary", "close", "rare"}) {
    check_reference<k5_mixture>(m, "k5", pt, inner_bound, outer_bound, false);
    const outer_reference r = read_outer_reference("k5", pt);
    const auto uv = le::row_model_unit_law_values<latent_list<k5_mixture>>(m, r.x);
    double sum = 0.0;
    for (double gl : uv.group_log_density) sum += gl;
    const double err = std::abs(-sum - r.F) / std::max(1.0, std::abs(r.F));
    MESSAGE("k5 [" << pt << "] unit values F error: " << err);
    CHECK(err <= 1e-13);
  }
}
