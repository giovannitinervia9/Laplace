// mean_and_variance() of Student t and skew t, against
// distrib_moments.csv (tools/reference/distrib_moments.py). The bounds are the measured errors with a margin.
#include <laplace/distrib/skewt.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>

#include "moments_common.hpp"

using namespace moments_test;

TEST_CASE("distrib moments: Student t and skew t") {
  check_law<ld::skewt_distrib>("skewt", 4.0, 13.0);
  check_law<ld::student_t1_distrib>("student_t1", 2.0, 2.0);
  check_law<ld::student_t2_distrib>("student_t2", 2.0, 2.0);
}

// the mean exists for nu > 1; the variance is +infinity for 1 < nu <= 2 and does not exist (NaN) below
template <class D>
void check_nu(D d, double nu, bool has_mean, bool finite_variance) {
  d.nu = nu;
  INFO("nu = " << nu);
  const auto m = d.mean_and_variance();
  CHECK(std::isfinite(m.mean) == has_mean);
  CHECK(std::isnan(m.mean) == !has_mean);
  CHECK(std::isfinite(m.variance) == finite_variance);
  CHECK(std::isnan(m.variance) == !has_mean);
  if (has_mean && !finite_variance) CHECK(m.variance == ld::distrib_infinity);
}

TEST_CASE("distrib moments: where the moments of the Student t and of the skew t exist") {
  const double inf = ld::distrib_infinity;
  for (const double nu : {0.3, 1.0, std::nextafter(1.0, inf), 2.0, std::nextafter(2.0, inf), 1e300}) {
    check_nu(ld::student_t1_distrib{0.3, 1.7, 1.0}, nu, nu > 1.0, nu > 2.0);
    check_nu(ld::skewt_distrib{0.3, 1.7, -2.0, 1.0}, nu, nu > 1.0, nu > 2.0);
    check_nu(ld::student_t2_distrib{0.3, 1.7, 1.0}, nu, nu > 2.0, nu > 2.0);
  }
}

TEST_CASE("distrib moments: skew t with a very large shape, and its mirror") {
  const auto a = ld::skewt_distrib{0.0, 1.7, 1e200, 5.0}.mean_and_variance();
  const auto b = ld::skewt_distrib{0.0, 1.7, -1e200, 5.0}.mean_and_variance();
  CHECK(std::isfinite(a.mean));
  CHECK(a.mean == -b.mean);
  CHECK(a.variance == b.variance);
}
