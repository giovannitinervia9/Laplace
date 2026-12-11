// The derivatives of log F and log(1 - F) of negbin2 in (mu, theta), orders 1 and 2, as the library
// returns them, against mpmath from the definition (poisson_mixture_cdf_common.hpp). Set
// LAPLACE_PRINT_ERRORS=1 to print the worst errors.
// Orders 3 to 6 are measured by benchmarks/distrib_poisson_mixture_cdf.cpp (mode err).
#include "poisson_mixture_cdf_common.hpp"

#include <laplace/distrib/negbin2.hpp>

struct pmc_negbin2 {
  static LAPLACE_HD laplace::distrib::negbin2_distrib make(double mu, double q) { return {mu, q}; }
};

TEST_CASE("distrib negbin2: derivatives of log F and log(1 - F), quadrature over the mixing law and generic sum, against mpmath") {
  // about 1.5 times the worse of the gcc and CUDA errors, in eps of each order's largest component
  const double bound_m[2] = {320.0, 350.0};
  const double bound_g[2] = {97.0, 95.0};
  pmc::check_law<pmc_negbin2, 2>(0, "negbin2", 184, bound_m, bound_g, [](const pmc::cell&) { return false; });
  pmc::check_guard<pmc_negbin2>(1e-3, 5000.0, 0.0);
}
