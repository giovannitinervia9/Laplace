// The row kernels of each distrib of the engine tests, compiled once.
//
// The per-distrib kernels of the engine (assemble_rows for the value, the gradient and the two
// informations, assemble_outer_rows for the outer passes of orders 3, 4 and 5) are the heaviest part of
// every engine test unit, and each unit whose distrib list names D used to compile them for D again. Here
// they are declared extern for the distribs of the engine tests' lists (engine_distribs and
// engine_smooth_distribs here, wide_distribs and wide_smooth_distribs in wide_models.hpp, the lists of
// test_discrete.cpp, test_unit_record.cpp and test_outer_order5.cpp); each set is explicitly instantiated
// in two units, test_engine_inst_<distrib>[_smooth].cpp (rows, outer order 3) and
// test_engine_inst_<distrib>[_smooth]_outer45.cpp (outer orders 4 and 5; ztnb's and the wide smooth sets' in several). A test that
// names another distrib compiles its kernels itself, as before.
#pragma once

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/transformed.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>

// the wrappers whose type has a comma, named for the macros below
namespace engine_test_inst {
using held_mean_gamma = laplace::distrib::fixed_distrib<laplace::distrib::gamma1_distrib,
                                                        laplace::distrib::coord_of<laplace::distrib::gamma1_distrib>("mu")>;
using zero_gamma = laplace::distrib::atom_mixture_distrib<laplace::distrib::gamma1_distrib, laplace::distrib::adjusted>;
}  // namespace engine_test_inst

// one quantity Q of the row kernels of D, S: whether the model has a smooth_of_value node
#define LAPLACE_TEST_ENGINE_ROWS_Q(EXT, D, Q, S)                                                                \
  EXT template void laplace::engine::assemble_rows<D, laplace::engine::row_quantity::Q, S, false>( \
      const laplace::engine::row_model_view&, const D&,                                                        \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                                 \
      const laplace::engine::row_model_view::dview&);

// the value, the gradient, the observed and the expected information
#define LAPLACE_TEST_ENGINE_ROWS(EXT, D, S)                       \
  LAPLACE_TEST_ENGINE_ROWS_Q(EXT, D, value, S)                    \
  LAPLACE_TEST_ENGINE_ROWS_Q(EXT, D, gradient, S)                 \
  LAPLACE_TEST_ENGINE_ROWS_Q(EXT, D, observed_information, S)     \
  LAPLACE_TEST_ENGINE_ROWS_Q(EXT, D, expected_information, S)

// one outer pass of order O of D with information I (observed or expected)
#define LAPLACE_TEST_ENGINE_OUTER_AT(EXT, D, O, I, S)                                                            \
  EXT template void laplace::engine::assemble_outer_rows<D, O, laplace::engine::marginal_determinant_information::I, \
                                                         S, false>(                                              \
      const laplace::engine::row_model_view&, const D&,                                                          \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                                   \
      const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int,             \
      const laplace::engine::row_model_view::dview&, int,                                                         \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&);

// the outer passes that assemble_outer_row_model compiles: orders 3 and 4 with either information, order 5
// with the observed one
#define LAPLACE_TEST_ENGINE_OUTER3(EXT, D, S) \
  LAPLACE_TEST_ENGINE_OUTER_AT(EXT, D, 3, observed, S) LAPLACE_TEST_ENGINE_OUTER_AT(EXT, D, 3, expected, S)
#define LAPLACE_TEST_ENGINE_OUTER4(EXT, D, S) \
  LAPLACE_TEST_ENGINE_OUTER_AT(EXT, D, 4, observed, S) LAPLACE_TEST_ENGINE_OUTER_AT(EXT, D, 4, expected, S)
#define LAPLACE_TEST_ENGINE_OUTER5(EXT, D, S) LAPLACE_TEST_ENGINE_OUTER_AT(EXT, D, 5, observed, S)

// every kernel of D
#define LAPLACE_TEST_ENGINE_ALL(EXT, D, S) \
  LAPLACE_TEST_ENGINE_ROWS(EXT, D, S)      \
  LAPLACE_TEST_ENGINE_OUTER3(EXT, D, S)    \
  LAPLACE_TEST_ENGINE_OUTER4(EXT, D, S)    \
  LAPLACE_TEST_ENGINE_OUTER5(EXT, D, S)

// engine_distribs, and the order-5 list of test_outer_order5.cpp, without and with a smooth_of_value node
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::gaussian1_distrib, false)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::gamma1_distrib, false)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::student_t1_distrib, false)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::poisson_distrib, false)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::gaussian1_distrib, true)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::gamma1_distrib, true)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::student_t1_distrib, true)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::poisson_distrib, true)
// the discrete list of test_discrete.cpp (poisson above) and its zero-truncated negbin2
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::bernoulli_distrib, false)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::negbin2_distrib, false)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::binomial_distrib, false)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::betabinom_distrib, false)
// (without order 5: no test runs it)
LAPLACE_TEST_ENGINE_ROWS(extern, laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>, false)
LAPLACE_TEST_ENGINE_OUTER3(extern, laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>, false)
LAPLACE_TEST_ENGINE_OUTER4(extern, laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>, false)
// the wrappers of test_unit_record.cpp
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::truncated_distrib<laplace::distrib::gaussian1_distrib>, false)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::truncated_distrib<laplace::distrib::binomial_distrib>, false)
LAPLACE_TEST_ENGINE_ALL(extern, laplace::distrib::transformed_distrib<laplace::distrib::gamma1_distrib>, false)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test_inst::held_mean_gamma, false)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test_inst::zero_gamma, false)
