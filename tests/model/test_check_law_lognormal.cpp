// Consistency checks of the built-in lognormal, inverse Gaussian and beta distributions.
#include "check_law_common.hpp"

#include <laplace/distrib/beta.hpp>
#include <laplace/distrib/invgauss.hpp>
#include <laplace/distrib/lognormal1.hpp>
#include <laplace/distrib/lognormal2.hpp>

TEST_CASE("check law: invgauss") { check_right<ld::invgauss_distrib>("the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: lognormal1") { check_right<ld::lognormal1_distrib>("the draws"); }
TEST_CASE("check law: lognormal2") { check_right<ld::lognormal2_distrib>("the draws"); }
TEST_CASE("check law: beta") { check_right<ld::beta_distrib>("the draws"); }
