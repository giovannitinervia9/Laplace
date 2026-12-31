// Accuracy of the mass a beta-binomial parent keeps off two adjusted points ({0, 1}) and its derivatives in (mu, sigma) to
// order 6: the references and the reason of the bounds are those of test_atom_tail_betabinom.cpp.

#include "atom_tail_common.hpp"

#include <laplace/distrib/betabinom.hpp>

TEST_CASE("atom_mixture: the mass a beta-binomial keeps off two adjusted points") {
  namespace ld = laplace::distrib;
  const double mean_bound[7] = {1.2, 410, 810, 1300, 1700, 2100, 2400};
  const double other_bound[7] = {0, 3.9e9, 4.8e9, 3.9e9, 7.4e9, 1.1e10, 1.3e10};
  const auto make = [](double a, double b, double size) {
    return ld::zero_one_adjusted(ld::betabinom_distrib{a, b, size}, 0.0, 0.0);
  };
  atom_tail_test::check("betabinom", "two", make, mean_bound, other_bound);
}
