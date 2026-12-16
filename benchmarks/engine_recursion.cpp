// Timing benchmark of the row kernels of a recursive row model (score-driven filter
// gas(1, 1), row_reduction_kind::recursion) against the same model without the recursion
// (row_reduction_kind::sum), on two shapes of 1e5 units (100 series of 1000 units and
// one series of 1e5 units):
//
//   engine_recursion [reps]
//
// Runs each quantity (value, gradient, observed_information, expected_information) once
// untimed and then reps times timed (default 10), reporting best and median in ms,
// recursive ns/unit from the median, and the median ratio (recursive / sum).
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#ifndef LAPLACE_REFERENCE_DIR
#define LAPLACE_REFERENCE_DIR ""
#endif
#include "../tests/engine/recursion_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace le = laplace::engine;
using mem = le::row_model_view::mem;

namespace {

struct timing {
  double best_ms = 0.0;
  double median_ms = 0.0;
};

template <class Fn>
timing measure(int reps, Fn&& fn) {
  fn();
  Kokkos::fence();
  std::vector<double> ms(static_cast<std::size_t>(reps));
  for (int k = 0; k < reps; ++k) {
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    Kokkos::fence();
    ms[static_cast<std::size_t>(k)] =
        1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::sort(ms.begin(), ms.end());
  const double best = ms[0];
  const double median =
      (reps % 2 == 1)
          ? ms[static_cast<std::size_t>(reps / 2)]
          : 0.5 * (ms[static_cast<std::size_t>(reps / 2 - 1)] + ms[static_cast<std::size_t>(reps / 2)]);
  return {best, median};
}

void bench_shape(const char* shape, int n_series, int T, std::uint64_t seed, int reps) {
  std::vector<double> truth;
  le::row_model_spec spec_rec = engine_test::gas_simulated_spec(n_series, T, false, seed, &truth);
  le::row_model_spec spec_sum = spec_rec;
  spec_sum.reduction.kind = le::row_reduction_kind::sum;

  const le::row_model m_rec = le::build_row_model(spec_rec, 2, 16);
  const le::row_model m_sum = le::build_row_model(spec_sum, 2, 16);

  const int N = m_rec.n_coordinates();
  Kokkos::View<double*, mem> x("x", static_cast<std::size_t>(N));
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = truth[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(x, hx);

  const double n_units = static_cast<double>(n_series) * static_cast<double>(T);
  struct quantity_entry {
    const char* name;
    le::row_quantity q;
  };
  const quantity_entry quantities[] = {
      {"value", le::row_quantity::value},
      {"gradient", le::row_quantity::gradient},
      {"observed_information", le::row_quantity::observed_information},
      {"expected_information", le::row_quantity::expected_information},
  };

  le::row_assembly a_sum;
  le::row_assembly a_rec;
  for (const auto& qe : quantities) {
    const timing t_sum = measure(reps, [&]() {
      le::assemble_row_model<engine_test::recursive_distribs>(m_sum, x, qe.q, a_sum);
    });
    const timing t_rec = measure(reps, [&]() {
      le::assemble_row_model<engine_test::recursive_distribs>(m_rec, x, qe.q, a_rec);
    });
    const double rec_ns_per_unit = (t_rec.median_ms * 1e6) / n_units;
    const double ratio = t_rec.median_ms / t_sum.median_ms;
    std::printf("%-6s %-22s %11.3f %13.3f %17.3f %19.3f %17.3f %10.3f\n",
                shape, qe.name, t_sum.best_ms, t_sum.median_ms, t_rec.best_ms, t_rec.median_ms,
                rec_ns_per_unit, ratio);
  }
}

int run(int argc, char** argv) {
  const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 10;
  std::printf("exec %s, concurrency %d, reps %d\n", Kokkos::DefaultExecutionSpace::name(),
              Kokkos::DefaultExecutionSpace().concurrency(), reps);
  std::printf("%-6s %-22s %11s %13s %17s %19s %17s %10s\n",
              "shape", "quantity", "sum_best_ms", "sum_median_ms", "recursive_best_ms",
              "recursive_median_ms", "recursive_ns/unit", "ratio");
  bench_shape("many", 100, 1000, 21, reps);
  bench_shape("one", 1, 100000, 22, reps);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_recursion: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
