// Every order of coded_normal_score_penalty for the laws with a location, by the checks of coded_normal_score_laws.hpp.
#include "coded_normal_score_laws.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/vonmises.hpp>

namespace ld = laplace::distrib;
using coded_normal_score_laws_test::check_law;

// Twice the largest errors measured with gcc; they are errors of the differences more than of the penalty.
constexpr coded_normal_score_laws_test::law_bounds bounds = {1.6e-15, {2.2e-11, 7.2e-11, 5.6e-11, 9.2e-11, 4e-10, 5.4e-10}, {5.8e-12, 2.6e-11}};
constexpr coded_normal_score_laws_test::law_bounds cauchy_bounds = {6e-14, {3.8e-10, 1.1e-9, 5e-9, 1.2e-8, 1.3e-8, 2.1e-8}, {8.4e-10, 1.5e-9}};

TEST_CASE("coded normal score penalty: every order of cauchy") {
  check_law<ld::cauchy_distrib>("cauchy", {0.3, 1.2}, cauchy_bounds);
}

TEST_CASE("coded normal score penalty: every order of gaussian1") {
  check_law<ld::gaussian1_distrib>("gaussian1", {0.3, 1.2}, bounds);
}

TEST_CASE("coded normal score penalty: every order of gaussian2") {
  check_law<ld::gaussian2_distrib>("gaussian2", {0.3, 1.5}, bounds);
}

TEST_CASE("coded normal score penalty: every order of gaussian3") {
  check_law<ld::gaussian3_distrib>("gaussian3", {0.3, 0.8}, bounds);
}

TEST_CASE("coded normal score penalty: every order of gumbel") {
  check_law<ld::gumbel_distrib>("gumbel", {0.3, 1.2}, bounds);
}

TEST_CASE("coded normal score penalty: every order of logistic") {
  check_law<ld::logistic_distrib>("logistic", {0.3, 1.2}, bounds);
}

TEST_CASE("coded normal score penalty: every order of vonmises") {
  check_law<ld::vonmises_distrib>("vonmises", {0.3, 0.8}, bounds);
}
