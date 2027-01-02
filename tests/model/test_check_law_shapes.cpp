// Consistency checks of the built-in shaped, skewed, circular, and atom-mixture distributions; the Student t, skew t and power exponential ones
// are in test_check_law_student.cpp, because nvcc takes minutes for each law.
#include "check_law_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/vonmises.hpp>

TEST_CASE("check law: pseudohuber") { check_right<ld::pseudohuber_distrib>("the expected information; the derivatives of the expected information; the cumulative function; the derivatives of the cumulative function; the quantiles; the first derivatives of the cumulative function; the first derivatives of the quantiles"); }
TEST_CASE("check law: skewnormal") { check_right<ld::skewnormal_distrib>("the expected information; the derivatives of the expected information; the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: vonmises") { check_right<ld::vonmises_distrib>("the derivatives of the cumulative function; the quantiles; the mean and the variance; the first derivatives of the quantiles; the first derivatives of the mean and the variance"); }

TEST_CASE("check law: a point of mass at zero") {
  using law_type = ld::atom_mixture_distrib<ld::gamma1_distrib, ld::atom_mode::adjusted>;
  law_type law{.parent = ld::gamma1_distrib{1.0, 1.0}, .atom_alr = {}, .point = {0.0}};
  check_right<law_type>("the derivatives of the cumulative function", law);
}
