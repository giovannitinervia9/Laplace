// mean_and_variance() of laws on the whole line, against
// distrib_moments.csv (tools/reference/distrib_moments.py). The bounds are the measured errors with a margin.
#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/enet.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/powerexp.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewnormal.hpp>

#include "moments_common.hpp"

using namespace moments_test;

TEST_CASE("distrib moments: laws on the whole line") {
  check_law<ld::enet_distrib>("enet", 2.0, 4.0);
  check_law<ld::gaussian1_distrib>("gaussian1", 2.0, 2.0);
  check_law<ld::gaussian2_distrib>("gaussian2", 2.0, 2.0);
  check_law<ld::gaussian3_distrib>("gaussian3", 2.0, 2.0);
  check_law<ld::gumbel_distrib>("gumbel", 2.0, 2.0);
  check_law<ld::laplace1_distrib>("laplace1", 2.0, 2.0);
  check_law<ld::laplace2_distrib>("laplace2", 2.0, 2.0);
  check_law<ld::logistic_distrib>("logistic", 2.0, 2.0);
  check_law<ld::powerexp_distrib>("powerexp", 2.0, 2.0);
  check_law<ld::pseudohuber_distrib>("pseudohuber", 2.0, 2.0);
  check_law<ld::skewnormal_distrib>("skewnormal", 2.0, 2.0);
}

TEST_CASE("distrib moments: a Cauchy variable has neither moment") {
  const auto m = ld::cauchy_distrib{0.3, 1.7}.mean_and_variance();
  CHECK(std::isnan(m.mean));
  CHECK(std::isnan(m.variance));
}
