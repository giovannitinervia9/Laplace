// Consistency checks of the built-in distributions on the real line.
#include "check_law_common.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/logistic.hpp>

TEST_CASE("check law: gaussian1") { check_right<ld::gaussian1_distrib>("the draws"); }
TEST_CASE("check law: gaussian2") { check_right<ld::gaussian2_distrib>("the draws"); }
TEST_CASE("check law: gaussian3") { check_right<ld::gaussian3_distrib>("the draws"); }
TEST_CASE("check law: cauchy") { check_right<ld::cauchy_distrib>("the mean and the variance; the first derivatives of the mean and the variance; the draws"); }
TEST_CASE("check law: laplace1") { check_right<ld::laplace1_distrib>("the draws"); }
TEST_CASE("check law: laplace2") { check_right<ld::laplace2_distrib>("the draws"); }
TEST_CASE("check law: logistic") { check_right<ld::logistic_distrib>("the draws"); }
TEST_CASE("check law: gumbel") { check_right<ld::gumbel_distrib>("the draws"); }
