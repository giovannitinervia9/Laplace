// The laws of the unit tests of the Gaussian copula and the evaluation kernel of each (evaluate_cases of
// mv_unit_common.hpp), compiled once: declared extern here, instantiated in test_copula_unit_inst_<...>.cpp. nvcc
// takes minutes on each, and several units check the same law.
#pragma once

#include "copula_unit_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unstructured.hpp>

namespace copula_unit_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

using corr = lp::unstructured_corr_pdmat;
using ar1_inverse = lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>;
template <class... Components>
using by_correlation = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, Components...>;

// continuous components
using cov_two = by_correlation<ld::gaussian1_distrib, ld::gamma1_distrib>;
using cov_three = by_correlation<ld::weibull_distrib, ld::student_t1_distrib, ld::gamma1_distrib>;
using cov_same = by_correlation<ld::gamma1_distrib, ld::student_t1_distrib, ld::gaussian1_distrib>;
using prec_three = ld::elliptical_copula_distrib<ld::mvgaussian2_distrib<ar1_inverse>, ld::gamma1_distrib,
                                                 ld::student_t1_distrib, ld::gaussian1_distrib>;
// binary components and counts
using bin_one = by_correlation<ld::gaussian1_distrib, ld::bernoulli_distrib, ld::gamma1_distrib>;
using bin_two = by_correlation<ld::bernoulli_distrib, ld::gamma1_distrib>;
using count_one = by_correlation<ld::gaussian1_distrib, ld::poisson_distrib>;
using count_two = by_correlation<ld::poisson_distrib, ld::gamma1_distrib, ld::negbin2_distrib>;
using count_three = by_correlation<ld::poisson_distrib>;
// continuous components with points of mass
using gamma_point = ld::atom_mixture_distrib<ld::gamma1_distrib, ld::adjusted>;
using gamma_two_points = ld::atom_mixture_distrib<ld::gamma1_distrib, ld::adjusted, ld::adjusted>;
using gaussian_point = ld::atom_mixture_distrib<ld::gaussian1_distrib, ld::adjusted>;
using mixed_two = by_correlation<ld::gaussian1_distrib, gamma_point>;
using mixed_points = by_correlation<gamma_two_points, gaussian_point, ld::poisson_distrib>;

}  // namespace copula_unit_test

#define LAPLACE_TEST_COPULA_UNIT(EXT, Law)                                                                \
  EXT template void mv_unit_test::evaluate_cases<laplace::distrib::mv_unit_kernel<Law>>(                 \
      const laplace::distrib::mv_unit_kernel<Law>&, const std::vector<mv_unit_test::Case>&, int, int,     \
      mv_unit_test::Outputs&, bool&);
#define LAPLACE_TEST_COPULA_UNIT_CENSORED(EXT, Law) \
  LAPLACE_TEST_COPULA_UNIT(EXT, laplace::distrib::mv_censored_distrib<Law>)

LAPLACE_TEST_COPULA_UNIT(extern, copula_unit_test::cov_three)
LAPLACE_TEST_COPULA_UNIT(extern, copula_unit_test::prec_three)
LAPLACE_TEST_COPULA_UNIT(extern, copula_unit_test::bin_one)
LAPLACE_TEST_COPULA_UNIT(extern, copula_unit_test::bin_two)
LAPLACE_TEST_COPULA_UNIT(extern, copula_unit_test::count_one)
LAPLACE_TEST_COPULA_UNIT(extern, copula_unit_test::count_three)
LAPLACE_TEST_COPULA_UNIT(extern, copula_unit_test::mixed_two)
LAPLACE_TEST_COPULA_UNIT(extern, copula_unit_test::mixed_points)
LAPLACE_TEST_COPULA_UNIT_CENSORED(extern, copula_unit_test::cov_two)
LAPLACE_TEST_COPULA_UNIT_CENSORED(extern, copula_unit_test::cov_three)
LAPLACE_TEST_COPULA_UNIT_CENSORED(extern, copula_unit_test::cov_same)
LAPLACE_TEST_COPULA_UNIT_CENSORED(extern, copula_unit_test::prec_three)
LAPLACE_TEST_COPULA_UNIT_CENSORED(extern, copula_unit_test::bin_one)
LAPLACE_TEST_COPULA_UNIT_CENSORED(extern, copula_unit_test::bin_two)
LAPLACE_TEST_COPULA_UNIT_CENSORED(extern, copula_unit_test::count_two)
LAPLACE_TEST_COPULA_UNIT_CENSORED(extern, copula_unit_test::mixed_two)
