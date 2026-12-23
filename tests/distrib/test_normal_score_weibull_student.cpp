// Normal score z = Phi^-1(F(y; theta)) and its derivatives for weibull and student_t1
// against mpmath references (tests/data/reference/distrib_normal_score.csv).
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>

#include "normal_score_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

TEST_CASE("normal score: weibull against mpmath") {
  const double bound_theta[5] = {4, 5.4, 6.8, 20, 47};
  const double bound_y[2][6] = {{49, 210, 750, 4400, 26000, 150000},
                                {48, 380, 5500, 80000, 1.2e+06, 1.8e+07}};
  normal_score_reference_case<ld::weibull_distrib>("weibull", bound_theta, bound_y);
}

TEST_CASE("normal score: student_t1 against mpmath") {
  const double bound_theta[5] = {4, 4, 4, 16, 44};
  const double bound_y[2][6] = {{65, 470, 3200, 21000, 140000, 830000},
                                {310, 5000, 77000, 900000, 5.6e+06, 2.7e+07}};
  normal_score_reference_case<ld::student_t1_distrib>("student_t1", bound_theta, bound_y);
}
