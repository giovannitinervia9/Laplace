// Consistency checks of the built-in shaped, skewed, circular, and atom-mixture distributions.
#include "check_law_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/powerexp.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/skewt.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>
#include <laplace/distrib/vonmises.hpp>

TEST_CASE("check law: student_t1") { check_right<ld::student_t1_distrib>("the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: student_t2") { check_right<ld::student_t2_distrib>("the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: powerexp") { check_right<ld::powerexp_distrib>("the derivatives of the expected information; the derivatives of the cumulative function; the draws"); }
TEST_CASE("check law: pseudohuber") { check_right<ld::pseudohuber_distrib>("the expected information; the derivatives of the expected information; the cumulative function; the derivatives of the cumulative function; the quantiles; the first derivatives of the cumulative function; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: skewnormal") { check_right<ld::skewnormal_distrib>("the expected information; the derivatives of the expected information; the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: skewt") { check_right<ld::skewt_distrib>("the expected information; the derivatives of the expected information; the cumulative function; the derivatives of the cumulative function; the quantiles; the first derivatives of the cumulative function; the first derivatives of the quantiles"); }
TEST_CASE("check law: vonmises") { check_right<ld::vonmises_distrib>("the derivatives of the cumulative function; the quantiles; the mean and the variance; the first derivatives of the quantiles; the first derivatives of the mean and the variance; the draws"); }

TEST_CASE("check law: a point of mass at zero") {
  using law_type = ld::atom_mixture_distrib<ld::gamma1_distrib, ld::atom_mode::adjusted>;
  law_type law{.parent = ld::gamma1_distrib{1.0, 1.0}, .atom_alr = {}, .point = {0.0}};
  check_right<law_type>("the derivatives of the cumulative function; the draws", law);
}
