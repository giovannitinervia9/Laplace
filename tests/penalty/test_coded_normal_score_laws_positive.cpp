// Every order of coded_normal_score_penalty for the laws of a positive variable or of a share, by the checks of coded_normal_score_laws.hpp.
#include "coded_normal_score_laws.hpp"

#include <laplace/distrib/beta.hpp>
#include <laplace/distrib/chisq.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gamma2.hpp>
#include <laplace/distrib/invgauss.hpp>
#include <laplace/distrib/lognormal1.hpp>
#include <laplace/distrib/lognormal2.hpp>
#include <laplace/distrib/weibull.hpp>

namespace ld = laplace::distrib;
using coded_normal_score_laws_test::check_law;

// Twice the largest errors measured with gcc; they are errors of the differences more than of the penalty.
constexpr coded_normal_score_laws_test::law_bounds bounds = {5e-13, {1.4e-10, 3.8e-10, 8.8e-10, 1.8e-9, 3.2e-9, 3.2e-9}, {3.4e-11, 1.4e-10}};

TEST_CASE("coded normal score penalty: every order of beta") {
  check_law<ld::beta_distrib>("beta", {0.4, 5.0}, bounds);
}

TEST_CASE("coded normal score penalty: every order of chisq") {
  check_law<ld::chisq_distrib>("chisq", {3.0}, bounds);
}

TEST_CASE("coded normal score penalty: every order of exponential") {
  check_law<ld::exponential_distrib>("exponential", {1.4}, bounds);
}

TEST_CASE("coded normal score penalty: every order of gamma1") {
  check_law<ld::gamma1_distrib>("gamma1", {2.0, 0.5}, bounds);
}

TEST_CASE("coded normal score penalty: every order of gamma2") {
  check_law<ld::gamma2_distrib>("gamma2", {2.0, 1.1}, bounds);
}

TEST_CASE("coded normal score penalty: every order of invgauss") {
  check_law<ld::invgauss_distrib>("invgauss", {1.5, 0.4}, bounds);
}

TEST_CASE("coded normal score penalty: every order of lognormal1") {
  check_law<ld::lognormal1_distrib>("lognormal1", {0.2, 0.5}, bounds);
}

TEST_CASE("coded normal score penalty: every order of lognormal2") {
  check_law<ld::lognormal2_distrib>("lognormal2", {1.5, 0.6}, bounds);
}

TEST_CASE("coded normal score penalty: every order of weibull") {
  check_law<ld::weibull_distrib>("weibull", {1.5, 0.6}, bounds);
}
