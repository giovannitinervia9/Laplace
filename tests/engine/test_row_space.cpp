// Tests of the one-thread execution-space route for small row models (laplace::engine,
// engine/row_space.hpp): the law-cost and pass-work estimates, the concurrency choice below and
// above the threshold, exact agreement with a forced one-thread pass for small models, numerical
// agreement for large models, infinite work for models with non-link nodes, and an inner fit.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/truncated.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/row_space.hpp>

#include "engine_models.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

struct restore_threshold {
  double saved = le::detail_row_space::one_thread_below;
  restore_threshold() = default;
  restore_threshold(const restore_threshold&) = delete;
  restore_threshold& operator=(const restore_threshold&) = delete;
  ~restore_threshold() { le::detail_row_space::one_thread_below = saved; }
};

le::row_assembly pass(const le::row_model& m, double x = 0.1) {
  const int N = m.n_coordinates();
  Kokkos::View<double*, le::row_model_view::mem> xd("row_space::x", N);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = x;
  Kokkos::deep_copy(xd, hx);
  le::row_assembly a;
  le::assemble_row_model<engine_distribs>(m, xd, le::row_quantity::observed_information, a);
  return a;
}

}  // namespace

TEST_CASE("one-thread rows: the choice") {
  namespace rs = le::detail_row_space;
  CHECK(rs::law_cost<ld::gaussian1_distrib>() == 25.0);
  CHECK(rs::law_cost<ld::truncated_distrib<ld::gaussian1_distrib>>() == std::numeric_limits<double>::infinity());

  const auto m = le::build_row_model(gauss_spec(200, 5, 3), ld::gaussian1_distrib::n_params);
  const double L = m.view.n_local();
  CHECK(rs::pass_work<ld::gaussian1_distrib>(m.view) == m.view.n * (25.0 + 40.0 + 1.5 * L * (L + 1.0)));

  const int def = Kokkos::DefaultExecutionSpace().concurrency();
  const double thr = rs::one_thread_below;
#if LAPLACE_ONE_THREAD_ROWS
  CHECK(rs::row_space(0.5 * thr).concurrency() == 1);
#else
  CHECK(rs::row_space(0.5 * thr).concurrency() == def);
#endif
  CHECK(rs::row_space(2.0 * thr).concurrency() == def);
  CHECK(rs::row_space(std::numeric_limits<double>::infinity()).concurrency() == def);
}

#if LAPLACE_ONE_THREAD_ROWS  // on a device both passes take the same route, and its sums change in the last digits
TEST_CASE("one-thread rows: a small model has the sums of one thread") {
  namespace rs = le::detail_row_space;
  const restore_threshold guard;
  const auto m = le::build_row_model(gauss_spec(100, 5, 3), ld::gaussian1_distrib::n_params);
  REQUIRE(rs::pass_work<ld::gaussian1_distrib>(m.view) < rs::one_thread_below);

  const auto a_default = pass(m, 0.1);
  rs::one_thread_below = 1e300;
  const auto a_one = pass(m, 0.1);

  CHECK(a_default.value == a_one.value);
  REQUIRE(a_default.gradient.size() == a_one.gradient.size());
  for (std::size_t j = 0; j < a_default.gradient.size(); ++j) CHECK(a_default.gradient[j] == a_one.gradient[j]);
  REQUIRE(a_default.information.size() == a_one.information.size());
  for (std::size_t j = 0; j < a_default.information.size(); ++j)
    CHECK(a_default.information[j] == a_one.information[j]);
}
#endif

TEST_CASE("one-thread rows: a large model keeps its threads") {
  namespace rs = le::detail_row_space;
  const restore_threshold guard;
  const auto m = le::build_row_model(gauss_spec(5000, 50, 3), ld::gaussian1_distrib::n_params);
  REQUIRE(rs::pass_work<ld::gaussian1_distrib>(m.view) > rs::one_thread_below);

  const auto a_default = pass(m, 0.1);
  rs::one_thread_below = 1e300;
  const auto a_one = pass(m, 0.1);

  CHECK(std::abs(a_default.value - a_one.value) <= 1e-12 * (1.0 + std::abs(a_one.value)));
  REQUIRE(a_default.gradient.size() == a_one.gradient.size());
  for (std::size_t j = 0; j < a_default.gradient.size(); ++j)
    CHECK(std::abs(a_default.gradient[j] - a_one.gradient[j]) <= 1e-12 * (1.0 + std::abs(a_one.gradient[j])));
  REQUIRE(a_default.information.size() == a_one.information.size());
  for (std::size_t j = 0; j < a_default.information.size(); ++j)
    CHECK(std::abs(a_default.information[j] - a_one.information[j]) <= 1e-12 * (1.0 + std::abs(a_one.information[j])));
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("one-thread rows: a node with a cost not known keeps the threads") {
  namespace rs = le::detail_row_space;
  const auto m = le::build_row_model(gamma_spec(60, 5, 3), ld::gamma1_distrib::n_params);
  const double work = rs::pass_work<ld::gamma1_distrib>(m.view);
  CHECK(work == std::numeric_limits<double>::infinity());
  CHECK(rs::row_space(work).concurrency() == Kokkos::DefaultExecutionSpace().concurrency());
}
#endif

#if LAPLACE_ONE_THREAD_ROWS
TEST_CASE("one-thread rows: a fit") {
  namespace rs = le::detail_row_space;
  const restore_threshold guard;
  const auto m = le::build_row_model(student_spec(50, 11), ld::student_t1_distrib::n_params);
  REQUIRE(rs::pass_work<ld::student_t1_distrib>(m.view) < rs::one_thread_below);

  le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> obj_default(m, {});
  const auto r_default = le::fit_inner(obj_default);
  REQUIRE(lo::optimizer_succeeded(r_default.optimizer.status));

  rs::one_thread_below = 1e300;
  le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> obj_one(m, {});
  const auto r_one = le::fit_inner(obj_one);
  REQUIRE(lo::optimizer_succeeded(r_one.optimizer.status));

  CHECK(r_default.optimizer.iterations == r_one.optimizer.iterations);
  REQUIRE(r_default.optimizer.point.extent(0) == r_one.optimizer.point.extent(0));
  for (std::size_t j = 0; j < r_default.optimizer.point.extent(0); ++j)
    CHECK(r_default.optimizer.point(j) == r_one.optimizer.point(j));
}
#endif
