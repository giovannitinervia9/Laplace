// The recursion passes of each distrib of the recursion tests, compiled once.
//
// The passes of a recursive model are the heaviest kernels of the engine (the inner passes of
// detail/recursion_passes.hpp and recursion_vector_passes.hpp, the outer passes of detail/recursion_outer.hpp
// and recursion_vector_outer.hpp), and every test unit whose distrib list names D used to compile them for D
// again. Here they are declared extern for every distrib the tests name; each set is explicitly instantiated
// in one unit, test_recursion_inst_<distrib>_<inner|outer>.cpp. The kernels of the two lists the criterion
// tests use (recursive_distribs and the DAX list) are declared the same way and instantiated in
// test_recursion_inst_list_<distrib>_<inner|outer4|outer5>.cpp. A test that names a new distrib in a
// recursive_distrib_list compiles its passes itself, as before, unless it is added here and gets its units.
#pragma once

#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>

#include <vector>

// student_t1_distrib compiles the vector route up to 6 linear predictors for the wide recursion tests.
template <>
inline constexpr int laplace::engine::recursion_max_predictors<laplace::distrib::student_t1_distrib> = 6;

// The kernels of a whole list L that the criterion calls: the inner rows of every distrib of L (the
// recursion's passes through the declarations below), the starts and the path.
#define LAPLACE_TEST_RECURSION_LIST(EXT, L)                                                                       \
  EXT template void laplace::engine::detail_rows::assemble_row_model_x<L>(                                      \
      const laplace::engine::row_model&, const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&, \
      laplace::engine::row_quantity, laplace::engine::row_assembly&);                                           \
  EXT template void laplace::engine::assemble_row_model<L>(                                                     \
      const laplace::engine::row_model&, const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&, \
      laplace::engine::row_quantity, laplace::engine::row_assembly&);                                           \
  EXT template std::vector<double> laplace::engine::row_model_start_value<L>(const laplace::engine::row_model&); \
  EXT template std::vector<std::vector<double>> laplace::engine::row_model_start_values<L>(                     \
      const laplace::engine::row_model&);                                                                       \
  EXT template std::vector<double> laplace::engine::recursion_path<L>(const laplace::engine::row_model&,         \
                                                                      const std::vector<double>&);

// The outer passes of a whole list L up to order O (4, or 5 for the criterion's cubic kink correction).
#define LAPLACE_TEST_RECURSION_LIST_OUTER(EXT, L, O)                                                              \
  EXT template void laplace::engine::assemble_outer_row_model<L, O>(                                            \
      const laplace::engine::row_model&, int, const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&, \
      const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int,           \
      std::vector<double>&, laplace::engine::marginal_determinant_information, int,                             \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                                  \
      const Kokkos::View<const int*, laplace::engine::row_model_view::mem>&);

// The inner passes and the paths of distrib D (value, gradient, observed and expected information).
#define LAPLACE_TEST_RECURSION_INNER(EXT, D)                                                                      \
  EXT template void laplace::engine::detail_recursion::assemble_recursive<D>(                                    \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&,              \
      laplace::engine::row_quantity, const laplace::engine::row_model_view::dview&);                            \
  EXT template std::vector<double> laplace::engine::detail_recursion::recursive_path<D>(                         \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&);             \
  EXT template std::vector<double> laplace::engine::detail_recursion::recursive_vector_path<D>(                  \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&);             \
  EXT template std::vector<std::vector<double>>                                                                 \
  laplace::engine::detail_recursion::recursive_vector_level_paths<D>(                                            \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&);

// The outer passes of orders 3 and 4 of distrib D (tau, T[v_a], q_ab).
#define LAPLACE_TEST_RECURSION_OUTER(EXT, D)                                                                      \
  EXT template void laplace::engine::detail_recursion::outer_recursive<D>(                                       \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&,              \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                                 \
      const laplace::engine::outer_matrix_view&, int, const laplace::engine::row_model_view::dview&);

// The passes of distrib D at E linear predictors, scalar route (assemble_recursive_at, outer_recursive_at)
// and vector route of gas_pq and gas_joint (assemble_recursive_vector_at, vector_outer_recursive_at). The
// dispatchers above call them. Each pair of E values of each route is instantiated in a unit of its own,
// test_recursion_inst_<distrib>_<inner|outer>[_s34|_v12|_v34].cpp, and the vector outer route one E per
// unit (_outer_v1 to _v4), since one unit holding all of them took 10 to 24 minutes of nvcc.
// inner, scalar route
#define LAPLACE_TEST_RECURSION_INNER_AT(EXT, D, E)                                                  \
  EXT template void laplace::engine::detail_recursion::assemble_recursive_at<D, E>(                 \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&, \
      laplace::engine::row_quantity, const laplace::engine::row_model_view::dview&);

// inner, vector route
#define LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(EXT, D, E)                                           \
  EXT template void laplace::engine::detail_recursion::assemble_recursive_vector_at<D, E>(          \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&, \
      laplace::engine::row_quantity, const laplace::engine::row_model_view::dview&);

// outer, scalar route
#define LAPLACE_TEST_RECURSION_OUTER_AT(EXT, D, E)                                                  \
  EXT template void laplace::engine::detail_recursion::outer_recursive_at<D, E>(                    \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&, \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                     \
      const laplace::engine::outer_matrix_view&, int, const laplace::engine::row_model_view::dview&);

// outer, vector route
#define LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(EXT, D, E)                                           \
  EXT template void laplace::engine::detail_recursion::vector_outer_recursive_at<D, E>(             \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&, \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                     \
      const laplace::engine::outer_matrix_view&, int, const laplace::engine::row_model_view::dview&);

#define LAPLACE_TEST_RECURSION_EACH_E(M, EXT, D) M(EXT, D, 1) M(EXT, D, 2) M(EXT, D, 3) M(EXT, D, 4)

LAPLACE_TEST_RECURSION_INNER(extern, engine_test::held_student)
LAPLACE_TEST_RECURSION_INNER(extern, engine_test::held_skewnormal)
LAPLACE_TEST_RECURSION_INNER(extern, laplace::distrib::gamma1_distrib)
LAPLACE_TEST_RECURSION_INNER(extern, laplace::distrib::poisson_distrib)
LAPLACE_TEST_RECURSION_INNER(extern, laplace::distrib::negbin2_distrib)
LAPLACE_TEST_RECURSION_INNER(extern, laplace::distrib::student_t1_distrib)

LAPLACE_TEST_RECURSION_OUTER(extern, engine_test::held_student)
LAPLACE_TEST_RECURSION_OUTER(extern, laplace::distrib::gamma1_distrib)
LAPLACE_TEST_RECURSION_OUTER(extern, laplace::distrib::poisson_distrib)
LAPLACE_TEST_RECURSION_OUTER(extern, laplace::distrib::student_t1_distrib)

LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_AT, extern, engine_test::held_student)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_VECTOR_AT, extern, engine_test::held_student)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_AT, extern, engine_test::held_skewnormal)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_VECTOR_AT, extern, engine_test::held_skewnormal)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_AT, extern, laplace::distrib::gamma1_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_VECTOR_AT, extern, laplace::distrib::gamma1_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_AT, extern, laplace::distrib::poisson_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_VECTOR_AT, extern, laplace::distrib::poisson_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_AT, extern, laplace::distrib::negbin2_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_VECTOR_AT, extern, laplace::distrib::negbin2_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_AT, extern, laplace::distrib::student_t1_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_VECTOR_AT, extern, laplace::distrib::student_t1_distrib)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, laplace::distrib::student_t1_distrib, 5)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(extern, laplace::distrib::student_t1_distrib, 6)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_OUTER_AT, extern, engine_test::held_student)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT, extern, engine_test::held_student)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_OUTER_AT, extern, laplace::distrib::gamma1_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT, extern, laplace::distrib::gamma1_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_OUTER_AT, extern, laplace::distrib::poisson_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT, extern, laplace::distrib::poisson_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_OUTER_AT, extern, laplace::distrib::student_t1_distrib)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT, extern, laplace::distrib::student_t1_distrib)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, laplace::distrib::student_t1_distrib, 5)
LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(extern, laplace::distrib::student_t1_distrib, 6)

LAPLACE_TEST_RECURSION_LIST(extern, engine_test::recursive_distribs)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, engine_test::recursive_distribs, 4)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, engine_test::recursive_distribs, 5)
LAPLACE_TEST_RECURSION_LIST(extern, engine_test::only_distrib<laplace::distrib::student_t1_distrib>)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, engine_test::only_distrib<laplace::distrib::student_t1_distrib>, 4)
LAPLACE_TEST_RECURSION_LIST_OUTER(extern, engine_test::only_distrib<laplace::distrib::student_t1_distrib>, 5)
