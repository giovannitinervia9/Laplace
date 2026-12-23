// Fourth and fifth directional derivatives along weighted triples of directions
// for multinomial_distrib and dirichlet_distrib.
#include "mv_unit_triples_common.hpp"

namespace {

using Multinomial = laplace::distrib::multinomial_distrib;
using Dirichlet = laplace::distrib::dirichlet_distrib;

constexpr double bound_multinomial_d4 = 4.0;
constexpr double bound_multinomial_d5 = 13.0;
constexpr double bound_dirichlet_d4 = 30.0;
constexpr double bound_dirichlet_d5 = 370.0;

}  // namespace

TEST_CASE("mv_unit_triples multinomial: against mpmath") {
  mv_unit_triples_test::run_triples_check<Multinomial>(
      "multinomial", "mean", "multinomial", bound_multinomial_d4, bound_multinomial_d5,
      [](int c, int size) { return Multinomial(c, double(size)); });
}

TEST_CASE("mv_unit_triples dirichlet: against mpmath") {
  mv_unit_triples_test::run_triples_check<Dirichlet>(
      "dirichlet", "mean", "dirichlet", bound_dirichlet_d4, bound_dirichlet_d5,
      [](int c, int) { return Dirichlet(c); });
}
