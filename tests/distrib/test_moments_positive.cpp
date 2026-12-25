// mean_and_variance() of laws on the positive half-line and on (0, 1), against
// distrib_moments.csv (tools/reference/distrib_moments.py). The bounds are the measured errors with a margin.
#include <laplace/distrib/beta.hpp>
#include <laplace/distrib/chisq.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gamma2.hpp>
#include <laplace/distrib/invgauss.hpp>
#include <laplace/distrib/lognormal1.hpp>
#include <laplace/distrib/lognormal2.hpp>
#include <laplace/distrib/weibull.hpp>

#include "moments_common.hpp"

using namespace moments_test;

TEST_CASE("distrib moments: laws on the positive half-line and on (0, 1)") {
  check_law<ld::beta_distrib>("beta", 2.0, 2.0);
  check_law<ld::chisq_distrib>("chisq", 2.0, 2.0);
  check_law<ld::exponential_distrib>("exponential", 2.0, 2.0);
  check_law<ld::gamma1_distrib>("gamma1", 2.0, 2.0);
  check_law<ld::gamma2_distrib>("gamma2", 2.0, 2.0);
  check_law<ld::invgauss_distrib>("invgauss", 2.0, 2.0);
  check_law<ld::lognormal1_distrib>("lognormal1", 5.0, 3.0);
  check_law<ld::lognormal2_distrib>("lognormal2", 2.0, 2.0);
  check_law<ld::weibull_distrib>("weibull", 2.0, 31.0);
}

TEST_CASE("distrib moments: finite moments above the largest double are infinite") {
  const auto l = ld::lognormal1_distrib{400.0, 2.0}.mean_and_variance();
  CHECK(std::isfinite(l.mean));
  CHECK(l.variance == ld::distrib_infinity);
  // e^(mu + v/2) underflows while e^v overflows: 0, not 0 times infinity
  CHECK(ld::lognormal1_distrib{-1e4, 1e3}.mean_and_variance().variance == 0.0);
  const auto w = ld::weibull_distrib{2.0, 1e-3}.mean_and_variance();
  CHECK(w.mean == 2.0);
  CHECK(w.variance == ld::distrib_infinity);
}
