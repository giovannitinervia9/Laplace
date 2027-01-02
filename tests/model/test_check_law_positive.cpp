// Consistency checks of the built-in positive distributions; the lognormal, inverse Gaussian and beta ones are in
// test_check_law_lognormal.cpp, because nvcc takes minutes for each law.
#include "check_law_common.hpp"

#include <laplace/distrib/chisq.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gamma2.hpp>
#include <laplace/distrib/weibull.hpp>

TEST_CASE("check law: exponential") { check_right<ld::exponential_distrib>("the draws"); }
TEST_CASE("check law: chisq") { check_right<ld::chisq_distrib>("the draws"); }
TEST_CASE("check law: gamma1") { check_right<ld::gamma1_distrib>("the draws"); }
TEST_CASE("check law: gamma2") { check_right<ld::gamma2_distrib>("the derivatives of the cumulative function; the draws"); }
TEST_CASE("check law: weibull") { check_right<ld::weibull_distrib>("the draws"); }
