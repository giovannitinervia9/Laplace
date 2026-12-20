// Timing benchmark of the row kernels of a recursive row model (score-driven filter
// gas(1, 1), row_reduction_kind::recursion) against the same model without the recursion
// (row_reduction_kind::sum), on four shapes (100 series of 1000 units, one series of
// 1e5 units, a crossed panel of 100 firms over 80 years, and 100 nested series of 40 units):
//
//   engine_recursion [reps] [gaspq|start|joint]
//
// Runs each quantity (value, gradient, observed_information, expected_information) once
// untimed and then reps times timed (default 10), reporting best and median in ms,
// recursive ns/unit from the median, and the median ratio (recursive / sum).
// With a second argument gaspq, only the gas(p, q) shapes run: 100 series of 40 units
// and 100 series of 1000 units with a free start per series and a level, for gas(1, 1)
// as gas_step_type and as gas_pq (p, q) = (1, 1), (2, 2), (4, 4).
// With a second argument start, only the start rows run: for 100 series of 1000 units,
// one series of 1e5 units and 100 series of 40 units, the stationary start, a free start
// per series with a level, and a given start (gas(1, 1) Student t, no group effect).
// With a second argument joint, only the joint filter shapes run: 100 series of 40 units
// on the nested route, for two levels of order (1, 1) with both cross loadings, the same
// with three exogenous terms and free starts, one level with a score driver, and the
// DAX-shaped model with two scores (sigma and nu filtered) at score power d = 0, 0.5 and 1.
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#ifndef LAPLACE_REFERENCE_DIR
#define LAPLACE_REFERENCE_DIR ""
#endif
#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/recursion_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <set>
#include <stdexcept>
#include <string>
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

std::uint64_t crossed_hessian_madds(const le::row_model_spec& spec, int n_series) {
  std::vector<std::set<int>> firm_years(static_cast<std::size_t>(n_series));
  std::vector<std::uint64_t> firm_units(static_cast<std::size_t>(n_series), 0);
  for (std::size_t i = 0; i < spec.y.size(); ++i) {
    const std::size_t f = static_cast<std::size_t>(spec.reduction.recursion.series[i]);
    firm_years[f].insert(spec.group[i]);
    ++firm_units[f];
  }
  constexpr std::uint64_t E_plus_1 = 5;
  std::uint64_t total = 0;
  for (int f = 0; f < n_series; ++f) {
    const std::uint64_t m_s = 6 + static_cast<std::uint64_t>(firm_years[static_cast<std::size_t>(f)].size()) + 1;
    total += firm_units[static_cast<std::size_t>(f)] * E_plus_1 * m_s * (m_s + 1) / 2;
  }
  return total;
}

template <class Distribs = engine_test::recursive_distribs>
void bench_shape(const char* shape, const le::row_model_spec& spec_rec, const std::vector<double>& truth, int reps,
                 int P = 2) {
  le::row_model_spec spec_sum = spec_rec;
  spec_sum.reduction.kind = le::row_reduction_kind::sum;

  const le::row_model m_rec = le::build_row_model(spec_rec, P, 16);
  const le::row_model m_sum = le::build_row_model(spec_sum, P, 16);

  const int N = m_rec.n_coordinates();
  Kokkos::View<double*, mem> x("x", static_cast<std::size_t>(N));
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = truth[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(x, hx);

  const double n_units = static_cast<double>(spec_rec.y.size());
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
      le::assemble_row_model<Distribs>(m_sum, x, qe.q, a_sum);
    });
    const timing t_rec = measure(reps, [&]() {
      le::assemble_row_model<Distribs>(m_rec, x, qe.q, a_rec);
    });
    const double rec_ns_per_unit = (t_rec.median_ms * 1e6) / n_units;
    const double ratio = t_rec.median_ms / t_sum.median_ms;
    std::printf("%-8s %-22s %11.3f %13.3f %17.3f %19.3f %17.3f %10.3f\n",
                shape, qe.name, t_sum.best_ms, t_sum.median_ms, t_rec.best_ms, t_rec.median_ms,
                rec_ns_per_unit, ratio);
  }
}

int run(int argc, char** argv) {
  const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 10;
  const bool only_gaspq = argc > 2 && std::string(argv[2]) == "gaspq";
  const bool only_start = argc > 2 && std::string(argv[2]) == "start";
  const bool only_joint = argc > 2 && std::string(argv[2]) == "joint";
  std::printf("exec %s, concurrency %d, reps %d\n", Kokkos::DefaultExecutionSpace::name(),
              Kokkos::DefaultExecutionSpace().concurrency(), reps);

  std::vector<double> truth_crossed;
  le::row_model_spec spec_crossed;
  std::vector<double> truth_nested40;
  le::row_model_spec spec_nested40;
  if (!only_gaspq && !only_start && !only_joint) {
    spec_crossed = engine_test::gas_crossed_spec(100, 80, 20, 60, true, 23, &truth_crossed);
    const le::row_model m_crossed = le::build_row_model(spec_crossed, 2, 16);
    const std::uint64_t M_crossed = crossed_hessian_madds(spec_crossed, m_crossed.rec.n_series);
    std::printf("info shape crossed units %zu series %d max_slots %d hessian_madds %llu\n",
                spec_crossed.y.size(), m_crossed.rec.n_series, m_crossed.rec.max_slots,
                static_cast<unsigned long long>(M_crossed));

    spec_nested40 = engine_test::gas_simulated_spec(100, 40, true, 24, &truth_nested40);
    constexpr std::uint64_t m_nested = 7;
    const std::uint64_t M_nested =
        static_cast<std::uint64_t>(spec_nested40.y.size()) * 5 * m_nested * (m_nested + 1) / 2;
    std::printf("info shape nested40 units %zu series %d hessian_madds %llu\n",
                spec_nested40.y.size(), 100, static_cast<unsigned long long>(M_nested));
  }

  std::printf("%-8s %-22s %11s %13s %17s %19s %17s %10s\n",
              "shape", "quantity", "sum_best_ms", "sum_median_ms", "recursive_best_ms",
              "recursive_median_ms", "recursive_ns/unit", "ratio");
  if (!only_gaspq && !only_start && !only_joint) {
    {
      std::vector<double> truth;
      const le::row_model_spec spec = engine_test::gas_simulated_spec(100, 1000, false, 21, &truth);
      bench_shape("many", spec, truth, reps);
    }
    {
      std::vector<double> truth;
      const le::row_model_spec spec = engine_test::gas_simulated_spec(1, 100000, false, 22, &truth);
      bench_shape("one", spec, truth, reps);
    }
    bench_shape("crossed", spec_crossed, truth_crossed, reps);
    bench_shape("nested40", spec_nested40, truth_nested40, reps);
    {
      le::row_model_spec spec = spec_nested40;
      spec.reduction.recursion.score_power = 1.0;
      bench_shape("nested40_d1", spec, truth_nested40, reps);
    }
    {
      le::row_model_spec spec = spec_nested40;
      spec.reduction.recursion.score_power = 0.37;
      bench_shape("nested40_d037", spec, truth_nested40, reps);
    }
  }

  if (!only_start && !only_joint) {
    const int gaspq_lengths[] = {40, 1000};
    const int gaspq_orders[] = {1, 2, 4};
    for (const int T : gaspq_lengths) {
      const std::string suffix = "_" + std::to_string(T);
      {
        std::vector<double> truth;
        const le::row_model_spec spec = engine_test::start_simulated_spec(100, T, 1, true, 31, &truth);
        const std::string name = "gas11" + suffix;
        bench_shape(name.c_str(), spec, truth, reps);
      }
      for (const int pq : gaspq_orders) {
        std::vector<double> truth;
        const le::row_model_spec spec = engine_test::gaspq_simulated_spec(100, T, pq, pq, 1, true, 31, &truth);
        const std::string name = "pq" + std::to_string(pq) + std::to_string(pq) + suffix;
        bench_shape(name.c_str(), spec, truth, reps);
      }
    }
  }

  if (only_start) {
    struct start_shape {
      const char* prefix;
      int n_series;
      int T;
      std::uint64_t seed;
    };
    struct start_variant {
      const char* suffix;
      int start;
      bool level;
    };
    const start_shape shapes[] = {
        {"many", 100, 1000, 41},
        {"one", 1, 100000, 42},
        {"nested40", 100, 40, 43},
    };
    const start_variant variants[] = {
        {"_stat", 0, false},
        {"_free_lv", 1, true},
        {"_given", 2, false},
    };
    for (const auto& sh : shapes) {
      for (const auto& v : variants) {
        std::vector<double> truth;
        const le::row_model_spec spec =
            engine_test::start_simulated_spec(sh.n_series, sh.T, v.start, v.level, sh.seed, &truth);
        const std::string name = std::string(sh.prefix) + v.suffix;
        bench_shape(name.c_str(), spec, truth, reps);
      }
    }
  }

  if (only_joint) {
    struct joint_shape {
      const char* name;
      int shape;
    };
    const joint_shape shapes[] = {
        {"j2_cross", 0},
        {"j2_exog", 1},
        {"j1_driver", 2},
    };
    for (const auto& sh : shapes) {
      std::vector<double> truth;
      const le::row_model_spec spec = engine_test::joint_simulated_spec(100, 40, sh.shape, 31, &truth);
      bench_shape<engine_test::joint_distribs>(sh.name, spec, truth, reps);
    }
    // the DAX-shaped model (two scores, Student t with sigma and nu filtered) at score power d = 0, 0.5, 1:
    // 17 copies of the 6 x 40 panel of engine_recursive_joint_scaled_data.csv, 102 series of 40 units
    const std::vector<double> x_dax = {0.3, -0.4, -0.2, 0.25, 1.8, 0.1, 0.5, 0.1, 0.4, 0.05, 0.03};
    const std::pair<const char*, double> dax_rows[] = {{"dax_d0", 0.0}, {"dax_d05", 0.5}, {"dax_d1", 1.0}};
    for (const auto& [name, d] : dax_rows) {
      const le::row_model_spec spec =
          engine_test::dax_reference_spec(d, false, false, "engine_recursive_joint_scaled_data.csv", 17);
      bench_shape<engine_test::joint_distribs>(name, spec, x_dax, reps, 3);
    }
  }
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
