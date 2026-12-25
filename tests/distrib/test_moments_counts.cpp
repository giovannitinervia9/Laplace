// mean_and_variance() of counts, against
// distrib_moments.csv (tools/reference/distrib_moments.py). The bounds are the measured errors with a margin.
#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/geometric.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/poisson.hpp>

#include "moments_common.hpp"

using namespace moments_test;

TEST_CASE("distrib moments: counts") {
  check_law<ld::bernoulli_distrib>("bernoulli", 2.0, 2.0);
  check_law<ld::betabinom_distrib>("betabinom", 2.0, 2.0);
  check_law<ld::binomial_distrib>("binomial", 2.0, 2.0);
  check_law<ld::geometric_distrib>("geometric", 2.0, 2.0);
  check_law<ld::negbin1_distrib>("negbin1", 2.0, 2.0);
  check_law<ld::negbin2_distrib>("negbin2", 2.0, 2.0);
  check_law<ld::pig_distrib>("pig", 2.0, 2.0);
  check_law<ld::poisson_distrib>("poisson", 2.0, 2.0);
}
