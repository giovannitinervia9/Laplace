// Consistency checks of the built-in positive and unit-interval distributions.
#include "check_law_common.hpp"

#include <laplace/distrib/beta.hpp>
#include <laplace/distrib/chisq.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gamma2.hpp>
#include <laplace/distrib/invgauss.hpp>
#include <laplace/distrib/lognormal1.hpp>
#include <laplace/distrib/lognormal2.hpp>
#include <laplace/distrib/weibull.hpp>

TEST_CASE("check law: exponential") { check_right<ld::exponential_distrib>("the draws"); }
TEST_CASE("check law: chisq") { check_right<ld::chisq_distrib>("the draws"); }
TEST_CASE("check law: gamma1") { check_right<ld::gamma1_distrib>("the draws"); }
TEST_CASE("check law: gamma2") { check_right<ld::gamma2_distrib>("the derivatives of the cumulative function; the draws"); }
TEST_CASE("check law: invgauss") { check_right<ld::invgauss_distrib>("the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: lognormal1") { check_right<ld::lognormal1_distrib>("the draws"); }
TEST_CASE("check law: lognormal2") { check_right<ld::lognormal2_distrib>("the draws"); }
TEST_CASE("check law: weibull") { check_right<ld::weibull_distrib>("the draws"); }
TEST_CASE("check law: beta") { check_right<ld::beta_distrib>("the draws"); }
