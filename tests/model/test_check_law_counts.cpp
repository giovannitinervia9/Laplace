// Consistency checks of the built-in discrete count distributions.
#include "check_law_common.hpp"

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/geometric.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/poisson.hpp>

TEST_CASE("check law: bernoulli") { check_right<ld::bernoulli_distrib>("the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: binomial") { check_right<ld::binomial_distrib>("the derivatives of the cumulative function; the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: geometric") { check_right<ld::geometric_distrib>("the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: poisson") { check_right<ld::poisson_distrib>("the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: negbin1") { check_right<ld::negbin1_distrib>("the derivatives of the cumulative function; the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: negbin2") { check_right<ld::negbin2_distrib>("the derivatives of the cumulative function; the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: pig") { check_right<ld::pig_distrib>("the derivatives of the cumulative function; the quantiles; the first derivatives of the quantiles; the draws"); }
TEST_CASE("check law: betabinom") { check_right<ld::betabinom_distrib>("the cumulative function; the derivatives of the cumulative function; the quantiles; the first derivatives of the cumulative function; the first derivatives of the quantiles; the draws"); }
