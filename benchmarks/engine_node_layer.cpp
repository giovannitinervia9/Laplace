// Timing and scratch-memory benchmark of the engine's run-time node layer against the
// compile-time forms for E = 2, 4 and 8 linear predictors, and for smooth_of_value models
// at E = 4, 5 and 6, and for models with one, two and three smooths (the one-smooth model also in
// the form of a model with several, label one_as_list):
//
//   engine_node_layer [reps]
//
// Runs each quantity (row gradient, row observed information, outer orders 3 to 5 observed, outer orders 3 and 4
// expected) reps times (default 20), reporting best and median in ms, prints the per-thread scratch bytes of the
// run-time form for each model, and times whole fits of a model with one smooth (at most 5 repetitions).
#include <laplace/basis/bspline.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>

#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/engine_models.hpp"
#include "../tests/engine/multi_smooth_models.hpp"
#include "../tests/engine/wide_models.hpp"
#include "../tests/engine/wide_test_distrib.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace le = laplace::engine;
namespace lb = laplace::basis;
using mem = le::row_model_view::mem;

namespace {

le::row_model_spec smooth_student_spec(int n, std::uint64_t seed, const lb::bspline_basis_owner& owner) {
  le::row_model_spec s = engine_test::student_spec(n, seed);
  s.n_global = 5 + owner.host().dimension();
  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 1;
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 5;
  s.smooths[0].basis = le::smooth_basis_kind::bspline;
  s.smooths[0].spline = owner.host();
  s.nodes = {sm, engine_test::link_node(3), engine_test::link_node(2)};
  s.param_value = {0, 4, 5};
  return s;
}

template <class Fn>
void time_and_print(const char* label, const char* quantity, const char* form, int reps, Fn&& fn) {
  std::vector<double> ms(reps);
  for (int k = 0; k < reps; ++k) {
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    Kokkos::fence();
    ms[k] = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::sort(ms.begin(), ms.end());
  const double best = ms[0];
  const double median = (reps % 2 == 1) ? ms[reps / 2] : 0.5 * (ms[reps / 2 - 1] + ms[reps / 2]);
  std::printf("%s %s %s best %.3f median %.3f\n", label, quantity, form, best, median);
}

template <class List>
void bench_model(const le::row_model& m, int reps, bool run_ct, const char* label,
                 const std::vector<double>& start = {}) {
  const int N = m.n_coordinates(), I = m.view.information_size;
  const int A = 2, J = 3;
  std::vector<double> x0(N, 0.0);
  if (!start.empty()) {
    std::copy(start.begin(), start.end(), x0.begin());
  } else {
    try {
      x0 = le::row_model_start_value<List>(m);
    } catch (const std::exception&) {
    }
  }
  Kokkos::View<double*, mem> x("x", N), Hi("Hi", I), kappa("kappa", static_cast<std::size_t>(J) * J * J);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, A + 1 + J);
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = x0[j] + 0.05 * std::sin(0.7 * (j + 1));
  Kokkos::deep_copy(x, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < I; ++q)
    hh(q) = m.information_row[q] == m.information_column[q] ? 1e-2 : 1e-3 * std::cos(0.37 * q);
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int c = 0; c < A + 1 + J; ++c)
    for (int j = 0; j < N; ++j) hv(j, c) = 0.1 * std::sin(0.11 * (j + 1) * (c + 1) + 0.3);
  Kokkos::deep_copy(V, hv);
  auto hk = Kokkos::create_mirror_view(kappa);
  for (int a = 0; a < J; ++a)
    for (int b = 0; b < J; ++b)
      for (int d = 0; d < J; ++d) hk((a * J + b) * J + d) = 0.3 / (1.0 + a + b + d);
  Kokkos::deep_copy(kappa, hk);

  le::row_assembly a;
  std::vector<double> out;
  auto run_all = [&](bool rt) {
    engine_test::force_runtime_guard g(rt);
    const char* form = rt ? "rt" : "ct";
    time_and_print(label, "row_gradient", form, reps,
                   [&]() { le::assemble_row_model<List>(m, x, le::row_quantity::gradient, a); });
    time_and_print(label, "row_observed", form, reps,
                   [&]() { le::assemble_row_model<List>(m, x, le::row_quantity::observed_information, a); });
    time_and_print(label, "outer_order3", form, reps, [&]() {
      le::assemble_outer_row_model<List, 5>(m, 3, x, Hi, V, 0, out, le::marginal_determinant_information::observed);
    });
    for (int order : {3, 4})
      time_and_print(label, order == 3 ? "expected_order3" : "expected_order4", form, reps, [&]() {
        le::assemble_outer_row_model<List, 5>(m, order, x, Hi, V, order == 3 ? 0 : A, out,
                                              le::marginal_determinant_information::expected);
      });
    time_and_print(label, "outer_order4", form, reps, [&]() {
      le::assemble_outer_row_model<List, 5>(m, 4, x, Hi, V, A, out,
                                            le::marginal_determinant_information::observed);
    });
    time_and_print(label, "outer_order5", form, reps, [&]() {
      le::assemble_outer_row_model<List, 5>(m, 5, x, Hi, V, A, out,
                                            le::marginal_determinant_information::observed, J, kappa);
    });
  };
  if (run_ct) run_all(false);
  run_all(true);
}

void print_scratch(const le::row_model& m) {
  engine_test::force_runtime_guard g(true);
  const std::size_t row_b = le::row_block_scratch_bytes(m.view, le::row_quantity::observed_information);
  const std::size_t out4_b = le::detail_outer::outer_runtime_ws_bytes(m.view, 4, true);
  const std::size_t out5_b = le::detail_outer::outer_runtime_ws_bytes(m.view, 5, true);
  std::printf("E=%d scratch_bytes row_observed %zu outer_ws_order4 %zu outer_ws_order5 %zu\n", m.view.R, row_b, out4_b,
              out5_b);
}

void print_smooth_scratch(const le::row_model& m, const char* label) {
  engine_test::force_runtime_guard g(true);
  const std::size_t row_b = le::row_block_scratch_bytes(m.view, le::row_quantity::observed_information);
  auto outer_b = [&](int order) {
    return le::detail_outer::outer_runtime_ws_bytes(le::detail_outer::outer_pass_view(m, order, true), order, true);
  };
  const std::size_t out4_b = outer_b(4), out5_b = outer_b(5);
  std::printf("%s scratch_bytes row_observed %zu outer_ws_order4 %zu outer_ws_order5 %zu\n", label, row_b, out4_b,
              out5_b);
}

// gaussian1 with one, two or two nested smooths and student_t1 with three (multi_smooth_models.hpp), 2000 rows
void bench_several_smooths(int reps) {
  for (const char* name : {"one", "one_as_list", "two", "nested", "three"}) {
    const bool as_list = std::string(name) == "one_as_list";
    const auto mm = multi_smooth_test::make_model(as_list ? "one" : name, 2000, 10, 41u);
    le::detail_scratch::force_smooth_list = as_list;
    const le::row_model m = le::build_row_model(mm.spec, static_cast<int>(mm.spec.param_value.size()));
    le::detail_scratch::force_smooth_list = false;
    bench_model<engine_test::engine_smooth_distribs>(m, reps, std::string(name) == "one", name, mm.x0);
  }
}

// Whole fits by the marginal criterion: the model "one" with a prior on the group effects and one on the coefficients of
// the smooth, two hyperparameters; then the same with a lasso on a coefficient, whose correction reads order 5
void bench_fits(int reps) {
  namespace lo = laplace::optimizers;
  using criterion = le::laplace_marginal_criterion<engine_test::engine_smooth_distribs>;
  const int J = multi_smooth_test::smooth_dimension;
  std::vector<double> P(J * J, 0.0);
  for (int j = 0; j < J; ++j) P[j + J * j] = 0.05;
  for (int j = 0; j + 2 < J; ++j) {
    const double d[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) P[(j + a) + J * (j + b)] += d[a] * d[b];
  }
  for (int n : {500, 2000})
    for (bool lasso : {false, true}) {
      const auto mm = multi_smooth_test::make_model("one", n, std::max(10, n / 50), 41u);
      const le::row_model m = le::build_row_model(mm.spec, 2);
      std::vector<le::penalty_term> pen = {
          engine_test::group_gaussian_prior(mm.spec, 0, 0, 0.3),
          engine_test::smooth_prior(mm.spec.smooths[0].coefficient_first, J, P, 1, 0.5)};
      // the lasso, of fixed rate, on the coefficient of z_1 in the predictor of log sigma
      if (lasso) pen.push_back(engine_test::univariate_prior(laplace::distrib::laplace1_distrib{}, 2, 1, 1, {-1}, {0.2}));
      std::vector<double> x0(m.n_coordinates(), 0.0);
      std::copy(mm.x0.begin(), mm.x0.end(), x0.begin());
      std::vector<double> ms;
      long iterations = 0;
      double value = 0.0;
      bool ok = true;
      for (int k = 0; k < reps; ++k) {
        criterion c(m, pen, {{engine_test::log_link()}, {}}, {}, {0}, x0);
        lo::optimizer_vector u0("u0", 2);
        u0(0) = -1.0, u0(1) = 0.5;
        const auto t0 = std::chrono::steady_clock::now();
        const auto r = le::fit_marginal(c, u0);
        ms.push_back(1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        iterations = r.optimizer.iterations, value = r.optimizer.value, ok = ok && lo::optimizer_succeeded(r.optimizer.status);
      }
      std::sort(ms.begin(), ms.end());
      std::printf("fit n=%d%s best %.2f median %.2f ms, %ld iterations, V %.10f%s\n", n, lasso ? " lasso" : "",
                  ms[0], ms[ms.size() / 2], iterations, value, ok ? "" : ", NOT CONVERGED");
      std::fflush(stdout);
    }
}

int run(int argc, char** argv) {
  const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 20;
  std::printf("exec %s, reps %d\n", Kokkos::DefaultExecutionSpace::name(), reps);

  const le::row_model m2 = le::build_row_model(engine_test::gauss2_spec(2000, 10, 22), 2);
  const le::row_model m4 = le::build_row_model(engine_test::wide_spec(4, 2000, 31), 4);
  const le::row_model m8 = le::build_row_model(engine_test::wide_spec(8, 2000, 32), 8);

  bench_model<engine_test::engine_distribs>(m2, reps, true, "E=2");
  bench_model<engine_test::wide_distribs>(m4, reps, true, "E=4");
  bench_model<engine_test::wide_distribs>(m8, reps, false, "E=8");

  print_scratch(m2);
  print_scratch(m4);
  print_scratch(m8);

  const int n_smooth = 2000;
  const auto owner = lb::bspline_basis_owner::uniform_clamped(-2.0, 2.0, 7, 3);
  const int J = owner.host().dimension();
  const le::row_model ms4 = le::build_row_model(smooth_student_spec(n_smooth, 31u, owner), 3);
  const le::row_model ms5 = le::build_row_model(engine_test::wide_smooth_spec(5, n_smooth, 55u, owner, J), 5);
  const le::row_model ms6 = le::build_row_model(engine_test::wide_smooth_spec(6, n_smooth, 56u, owner, J), 6);

  bench_model<engine_test::engine_smooth_distribs>(ms4, reps, true, "smooth_E=4");
  bench_model<engine_test::wide_smooth_distribs>(ms5, reps, false, "smooth_E=5");
  bench_model<engine_test::wide_smooth_distribs>(ms6, reps, false, "smooth_E=6");

  bench_several_smooths(reps);
  bench_fits(std::min(reps, 5));

  print_smooth_scratch(ms4, "smooth_E=4");
  print_smooth_scratch(ms5, "smooth_E=5");
  print_smooth_scratch(ms6, "smooth_E=6");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_node_layer: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
