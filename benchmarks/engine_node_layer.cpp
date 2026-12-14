// Timing and scratch-memory benchmark of the engine's run-time node layer against the
// compile-time forms for E = 2, 4 and 8 linear predictors:
//
//   engine_node_layer [reps]
//
// Runs each quantity (row gradient, row observed information, outer order 4 observed, outer
// order 5 observed) reps times (default 20), reporting best and median in ms, and prints the
// per-thread scratch bytes of the run-time form for each model.
#include <laplace/engine/outer_rows.hpp>

#include "../tests/engine/engine_models.hpp"
#include "../tests/engine/wide_models.hpp"
#include "../tests/engine/wide_test_distrib.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace le = laplace::engine;
using mem = le::row_model_view::mem;

namespace {

template <class Fn>
void time_and_print(int E, const char* quantity, const char* form, int reps, Fn&& fn) {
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
  std::printf("E=%d %s %s best %.3f median %.3f\n", E, quantity, form, best, median);
}

template <class List>
void bench_model(const le::row_model& m, int reps, bool run_ct) {
  const int N = m.n_coordinates(), I = m.view.information_size;
  const int A = 2, J = 3;
  std::vector<double> x0(N, 0.0);
  try {
    x0 = le::row_model_start_value<List>(m);
  } catch (const std::exception&) {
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
    time_and_print(m.view.R, "row_gradient", form, reps,
                   [&]() { le::assemble_row_model<List>(m, x, le::row_quantity::gradient, a); });
    time_and_print(m.view.R, "row_observed", form, reps,
                   [&]() { le::assemble_row_model<List>(m, x, le::row_quantity::observed_information, a); });
    time_and_print(m.view.R, "outer_order4", form, reps, [&]() {
      le::assemble_outer_row_model<List, 5>(m, 4, x, Hi, V, A, out,
                                            le::marginal_determinant_information::observed);
    });
    time_and_print(m.view.R, "outer_order5", form, reps, [&]() {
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

int run(int argc, char** argv) {
  const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 20;
  std::printf("exec %s, reps %d\n", Kokkos::DefaultExecutionSpace::name(), reps);

  const le::row_model m2 = le::build_row_model(engine_test::gauss2_spec(2000, 10, 22), 2);
  const le::row_model m4 = le::build_row_model(engine_test::wide_spec(4, 2000, 31), 4);
  const le::row_model m8 = le::build_row_model(engine_test::wide_spec(8, 2000, 32), 8);

  bench_model<engine_test::engine_distribs>(m2, reps, true);
  bench_model<engine_test::wide_distribs>(m4, reps, true);
  bench_model<engine_test::wide_distribs>(m8, reps, false);

  print_scratch(m2);
  print_scratch(m4);
  print_scratch(m8);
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
