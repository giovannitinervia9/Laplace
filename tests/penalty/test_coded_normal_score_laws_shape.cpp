// Every order of coded_normal_score_penalty for the laws with parameters of shape, by the checks of coded_normal_score_laws.hpp.
#include "coded_normal_score_laws.hpp"

#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/skewt.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>

namespace ld = laplace::distrib;
using coded_normal_score_laws_test::check_law;

// Twice the largest errors measured with gcc; they are errors of the differences more than of the penalty.
constexpr coded_normal_score_laws_test::law_bounds bounds = {1.6e-15, {2.6e-11, 6.4e-11, 9.2e-11, 1.3e-10, 3.6e-10, 4.4e-10}, {4.2e-12, 3.8e-11}};
constexpr coded_normal_score_laws_test::law_bounds pseudohuber_bounds = {3e-15, {1.6e-11, 3.4e-11, 2.4e-10, 7.6e-10, 3.4e-9, 5.8e-9}, {5.2e-11, 2.8e-10}};

TEST_CASE("coded normal score penalty: every order of pseudohuber") {
  check_law<ld::pseudohuber_distrib>("pseudohuber", {0.3, 1.2, 2.0}, pseudohuber_bounds);
}

TEST_CASE("coded normal score penalty: every order of skewnormal") {
  check_law<ld::skewnormal_distrib>("skewnormal", {0.3, 1.2, 0.4}, bounds);
}

TEST_CASE("coded normal score penalty: every order of skewt") {
  check_law<ld::skewt_distrib>("skewt", {0.3, 1.2, 0.8, 6.0}, bounds);
}

TEST_CASE("coded normal score penalty: every order of student_t1") {
  check_law<ld::student_t1_distrib>("student_t1", {0.3, 1.2, 5.0}, bounds);
}

TEST_CASE("coded normal score penalty: every order of student_t2") {
  check_law<ld::student_t2_distrib>("student_t2", {0.3, 1.2, 6.0}, bounds);
}
