// The derivatives of log F and log(1 - F) of pig in (mu, alpha), orders 1 and 2, as the library
// returns them, against mpmath from the definition (poisson_mixture_cdf_common.hpp). Set
// LAPLACE_PRINT_ERRORS=1 to print the worst errors.
// Orders 3 to 6 are measured by benchmarks/distrib_poisson_mixture_cdf.cpp (mode err).
#include "poisson_mixture_cdf_common.hpp"

#include <laplace/distrib/pig.hpp>

struct pmc_pig {
  static LAPLACE_HD laplace::distrib::pig_distrib make(double mu, double q) { return {mu, q}; }
};

TEST_CASE("distrib pig: derivatives of log F and log(1 - F), quadrature over the mixing law and generic sum, against mpmath") {
  // about 1.5 times the worse of the gcc and CUDA errors, in eps of each order's largest component
  const double bound_m[2] = {610.0, 1.9e3};
  const double bound_g[2] = {2.6e3, 2.7e3};
  pmc::check_law<pmc_pig, 2>(3, "pig", 218, bound_m, bound_g, [](const pmc::cell& z) { return z.upper == 0 && z.q <= 0.5; });
  pmc::check_guard<pmc_pig>(0.05, 1000.0, 1.0);
}
