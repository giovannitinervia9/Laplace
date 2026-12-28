// mean_and_variance() of the laws built from others: finite mixtures and atoms against distrib_moments.csv
// (tools/reference/distrib_moments.py, from the masses and densities of the whole law), held parameters against the
// parent, and which laws have no such member. The bounds are the measured errors with a margin.
#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/lognormal1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/distrib/vonmises.hpp>

#include "moments_common.hpp"

using namespace moments_test;

TEST_CASE("distrib moments: finite mixtures") {
  check_law<ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>>("mix_gaussian2", 2.0, 2.0);
  check_law<ld::finite_mixture_distrib<ld::poisson_distrib, 3>>("mix_poisson3", 2.0, 3.1);
}

TEST_CASE("distrib moments: atoms") {
  check_law("adj_gamma1", 2.0, 2.0, ld::zero_adjusted(ld::gamma1_distrib{1.0, 1.0}, 0.0));
  check_law("adj_poisson", 2.0, 16.0, ld::zero_adjusted(ld::poisson_distrib{1.0}, 0.0));
  check_law("adj_negbin2", 2.0, 4.0, ld::zero_adjusted(ld::negbin2_distrib{1.0, 1.0}, 0.0));
  check_law("adj01_betabinom", 2.0, 2.0, ld::zero_one_adjusted(ld::betabinom_distrib{0.5, 1.0, 10.0}, 0.0, 0.0));
  check_law("inf_poisson", 2.0, 2.0,
            ld::atom_mixture_distrib<ld::poisson_distrib, ld::inflated>{{}, ld::poisson_distrib{1.0}, {0.0}, {0.0}});
}

TEST_CASE("distrib moments: a component with an infinite variance, without a mean, or with a weight of 0") {
  ld::finite_mixture_distrib<ld::student_t1_distrib, 2> d{};
  d.component[0] = ld::student_t1_distrib{0.0, 1.0, 1.5};
  d.component[1] = ld::student_t1_distrib{4.0, 1.0, 5.0};
  auto m = d.mean_and_variance();
  CHECK(m.mean == 2.0);
  CHECK(m.variance == ld::distrib_infinity);
  d.mix_alr[0] = -800.0;  // e^-800 is 0: the second component alone
  m = d.mean_and_variance();
  CHECK(m.mean == 4.0);
  CHECK(m.variance == d.component[1].mean_and_variance().variance);
  d.component[0].nu = 1.0;
  CHECK(d.mean_and_variance().mean == 4.0);
  d.mix_alr[0] = 0.0;
  CHECK(std::isnan(d.mean_and_variance().mean));
  CHECK(std::isnan(d.mean_and_variance().variance));
}

TEST_CASE("distrib moments: atoms over a parent with an infinite variance, or with a mass of 0") {
  auto m = ld::zero_adjusted(ld::student_t1_distrib{4.0, 1.0, 1.5}, 0.0).mean_and_variance();
  CHECK(m.mean == 2.0);
  CHECK(m.variance == ld::distrib_infinity);
  m = ld::zero_adjusted(ld::student_t1_distrib{4.0, 1.0, 1.5}, 800.0).mean_and_variance();  // the atom alone
  CHECK(m.mean == 0.0);
  CHECK(m.variance == 0.0);
}

TEST_CASE("distrib moments: moments above the largest double are infinite, not NaN") {
  const double inf = ld::distrib_infinity;
  ld::finite_mixture_distrib<ld::lognormal1_distrib, 2> d{};
  d.component[0] = ld::lognormal1_distrib{800.0, 1.0};
  d.component[1] = ld::lognormal1_distrib{900.0, 1.0};
  CHECK(d.mean_and_variance().mean == inf);
  CHECK(d.mean_and_variance().variance == inf);
  // no mass of the parent at 0, and the square of its mean overflows
  const auto m = ld::zero_adjusted(ld::poisson_distrib{1e200}, 0.0).mean_and_variance();
  CHECK(m.mean == 5e199);
  CHECK(m.variance == inf);
}

TEST_CASE("distrib moments: a held parameter changes nothing") {
  const ld::gamma1_distrib g{2.0, 0.5};
  const auto d = ld::fixed<ld::coord_of<ld::gamma1_distrib>("phi")>(ld::gamma1_distrib{2.0, 9.0}, 0.5);
  CHECK(d.mean_and_variance().mean == g.mean_and_variance().mean);
  CHECK(d.mean_and_variance().variance == g.mean_and_variance().variance);
}

TEST_CASE("distrib moments: laws without the member") {
  CHECK(!ld::declares_mean_and_variance<ld::vonmises_distrib>);
  CHECK(!ld::declares_mean_and_variance<ld::truncated_distrib<ld::gaussian1_distrib>>);
  CHECK(!ld::declares_mean_and_variance<ld::censored_distrib<ld::gaussian1_distrib>>);
  CHECK(!ld::declares_mean_and_variance<ld::finite_mixture_distrib<ld::vonmises_distrib, 2>>);
  CHECK(!ld::declares_mean_and_variance<ld::atom_mixture_distrib<ld::vonmises_distrib, ld::adjusted>>);
}
