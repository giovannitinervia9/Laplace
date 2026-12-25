// Student score z = T_nu^-1(F(y; theta)): weibull and student_t1 against mpmath.
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>

#include "student_score_reference.hpp"

namespace ld = laplace::distrib;

TEST_CASE("student score: weibull against mpmath") {
  const double bound[5] = {6, 12, 17, 25, 48};
  student_score_reference_case<ld::weibull_distrib>("weibull", bound);
}

TEST_CASE("student score: student_t1 against mpmath") {
  const double bound[5] = {7, 11, 11, 13, 21};
  student_score_reference_case<ld::student_t1_distrib>("student_t1", bound);
}
