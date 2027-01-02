// Consistency checks of the built-in Student t, skew t and power exponential distributions.
#include "check_law_common.hpp"

#include <laplace/distrib/powerexp.hpp>
#include <laplace/distrib/skewt.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>

TEST_CASE("check law: student_t1") { check_right<ld::student_t1_distrib>("the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: student_t2") { check_right<ld::student_t2_distrib>("the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: powerexp") { check_right<ld::powerexp_distrib>("the derivatives of the expected information; the draws"); }
TEST_CASE("check law: skewt") { check_right<ld::skewt_distrib>("the expected information; the derivatives of the expected information; the cumulative function; the derivatives of the cumulative function; the quantiles; the first derivatives of the cumulative function; the first derivatives of the quantiles"); }
