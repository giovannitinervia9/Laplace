// Timing benchmark of the order-3 and order-4 outer passes and the Laplace marginal criterion
// of a recursive row model (score-driven filter gas(1, 1) or gas_pq, row_reduction_kind::recursion)
// against the same model without the recursion (row_reduction_kind::sum):
//
//   engine_recursion_outer [reps] [gaspq|joint]
//
// Runs each measurement once untimed and then reps times timed (default 10), reporting best
// and median in ms, recursive ns/unit from the median, the median ratio (recursive / sum),
// and the outer store size in bytes. Without the second argument, runs the gas(1, 1) shapes
// and the criterion; with gaspq as the second argument, runs only the gas_pq shapes (and no
// criterion line); with joint, only the gas_joint shapes of engine_recursion joint (no criterion line).
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>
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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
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

Kokkos::View<double*, mem> make_hi(int info_size) {
  Kokkos::View<double*, mem> hi("Hi", static_cast<std::size_t>(info_size));
  auto h = Kokkos::create_mirror_view(hi);
  for (int q = 0; q < info_size; ++q) h(q) = 0.01 / static_cast<double>(1 + q);
  Kokkos::deep_copy(hi, h);
  return hi;
}

Kokkos::View<double**, Kokkos::LayoutLeft, mem> make_directions(int N, int A) {
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, std::max(A, 1));
  auto hV = Kokkos::create_mirror_view(V);
  for (int a = 0; a < A; ++a)
    for (int c = 0; c < N; ++c) hV(c, a) = 0.1 + 0.05 * static_cast<double>(c) + 0.01 * static_cast<double>(a);
  Kokkos::deep_copy(V, hV);
  return V;
}

std::uint64_t crossed_zr_doubles(const le::row_model& m) {
  if (!m.rec.crossed) return 0;
  auto h_sb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.series_begin);
  auto h_slb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.slot_begin);
  std::uint64_t total = 0;
  for (int s = 0; s < m.rec.n_series; ++s) {
    const std::uint64_t ts = static_cast<std::uint64_t>(h_sb(s + 1) - h_sb(s));
    const std::uint64_t ms = static_cast<std::uint64_t>(h_slb(s + 1) - h_slb(s));
    total += ts * ms * static_cast<std::uint64_t>(m.rec.n_states);
  }
  return total;
}

template <class Ds = engine_test::recursive_distribs>
void bench_outer_shape(const char* shape, const le::row_model_spec& spec_rec, const std::vector<double>& truth,
                       int reps) {
  le::row_model_spec spec_sum = spec_rec;
  spec_sum.reduction.kind = le::row_reduction_kind::sum;

  const le::row_model m_rec = le::build_row_model(spec_rec, 2, 16);
  const le::row_model m_sum = le::build_row_model(spec_sum, 2, 16);

  const int N = m_rec.n_coordinates();
  Kokkos::View<double*, mem> x("x", static_cast<std::size_t>(N));
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = (j < spec_rec.n_global) ? truth[static_cast<std::size_t>(j)] : 0.0;
  Kokkos::deep_copy(x, hx);

  const auto Hi_sum = make_hi(m_sum.view.information_size);
  const auto Hi_rec = make_hi(m_rec.view.information_size);

  const std::uint64_t n_units = static_cast<std::uint64_t>(spec_rec.y.size());
  const std::uint64_t zr_bytes = 8ULL * crossed_zr_doubles(m_rec);
  const int width = m_rec.rec.crossed ? m_rec.rec.max_slots : m_rec.view.n_local();

  struct pass_case {
    int order;
    int A;
  };
  const pass_case cases[] = {{3, 0}, {4, 1}, {4, 2}, {4, 4}};

  std::vector<double> out_sum;
  std::vector<double> out_rec;
  for (const auto& pc : cases) {
    const auto V = make_directions(N, pc.A);
    const timing t_sum = measure(reps, [&]() {
      le::assemble_outer_row_model<Ds>(m_sum, pc.order, x, Hi_sum, V, pc.A, out_sum);
    });
    const timing t_rec = measure(reps, [&]() {
      le::assemble_outer_row_model<Ds>(m_rec, pc.order, x, Hi_rec, V, pc.A, out_rec);
    });
    const double rec_ns_per_unit = (t_rec.median_ms * 1e6) / static_cast<double>(n_units);
    const double ratio = t_rec.median_ms / t_sum.median_ms;
    const int cols = m_rec.rec.step == 1
                         ? le::detail_recursion::recursion_vector_outer_columns(
                               m_rec.view.R, m_rec.rec.n_states, m_rec.rec.n_step_slots, width, pc.A)
                               .total
                         : le::detail_recursion::recursion_outer_columns(m_rec.view.R, width, pc.A).total;
    const std::uint64_t store_bytes = 8ULL * n_units * static_cast<std::uint64_t>(cols) + zr_bytes;
    if (m_rec.rec.crossed) {
      std::printf("%-10s %5d %2d %11.3f %13.3f %11.3f %13.3f %15.3f %10.3f %14llu +zr\n",
                  shape, pc.order, pc.A, t_sum.best_ms, t_sum.median_ms, t_rec.best_ms, t_rec.median_ms,
                  rec_ns_per_unit, ratio, static_cast<unsigned long long>(store_bytes));
    } else {
      std::printf("%-10s %5d %2d %11.3f %13.3f %11.3f %13.3f %15.3f %10.3f %14llu\n",
                  shape, pc.order, pc.A, t_sum.best_ms, t_sum.median_ms, t_rec.best_ms, t_rec.median_ms,
                  rec_ns_per_unit, ratio, static_cast<unsigned long long>(store_bytes));
    }
    std::printf("# %s order %d A %d route %s\n", shape, pc.order, pc.A,
                m_rec.view.outer_route_taken == le::row_accumulator_route::stack ? "stack" : "scratch");
  }
}

void bench_criterion(const char* shape, const le::row_model_spec& spec_rec, const std::vector<double>& truth,
                     int reps) {
  le::row_model_spec spec_sum = spec_rec;
  spec_sum.reduction.kind = le::row_reduction_kind::sum;

  const le::row_model m_rec = le::build_row_model(spec_rec, 2, 16);
  const le::row_model m_sum = le::build_row_model(spec_sum, 2, 16);

  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(spec_rec, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<int> psi = {};
  const std::vector<int> fixed_rec = {};
  // On the sum model, the two recursion step coordinates (kappa, xi) do not enter the likelihood.
  const std::vector<int> fixed_sum = {4, 5};

  lo::newton_optimizer<> inner_opt;
  inner_opt.stop_rule.tolerance = 1e-12;

  le::laplace_marginal_criterion<engine_test::recursive_distribs> crit_sum(
      m_sum, pen, hyper, psi, fixed_sum, truth, inner_opt);
  le::laplace_marginal_criterion<engine_test::recursive_distribs> crit_rec(
      m_rec, pen, hyper, psi, fixed_rec, truth, inner_opt);

  lo::optimizer_vector u0("u0", 1);
  u0(0) = std::log(0.5);
  lo::optimizer_vector u1("u1", 1);
  u1(0) = std::log(0.5) + 1e-9;

  lo::optimizer_vector g("g", 1);
  lo::dense_curvature_matrix H("H", 1, 1);

  (void)crit_sum.value_gradient_curvature(u0, g, H);
  (void)crit_rec.value_gradient_curvature(u0, g, H);

  int step_sum = 0;
  int step_rec = 0;
  const timing t_sum_vg = measure(reps, [&]() {
    const auto& u = (step_sum++ & 1) ? u0 : u1;
    (void)crit_sum.value_gradient(u, g);
  });
  const timing t_rec_vg = measure(reps, [&]() {
    const auto& u = (step_rec++ & 1) ? u0 : u1;
    (void)crit_rec.value_gradient(u, g);
  });

  const timing t_sum_vgc = measure(reps, [&]() {
    const auto& u = (step_sum++ & 1) ? u0 : u1;
    (void)crit_sum.value_gradient_curvature(u, g, H);
  });
  const timing t_rec_vgc = measure(reps, [&]() {
    const auto& u = (step_rec++ & 1) ? u0 : u1;
    (void)crit_rec.value_gradient_curvature(u, g, H);
  });

  std::printf("%-9s %-10s %-25s %13s %13s %10s\n",
              "criterion", "shape", "call", "sum_median_ms", "rec_median_ms", "ratio");
  std::printf("%-9s %-10s %-25s %13.3f %13.3f %10.3f\n",
              "criterion", shape, "value_gradient", t_sum_vg.median_ms, t_rec_vg.median_ms,
              t_rec_vg.median_ms / t_sum_vg.median_ms);
  std::printf("%-9s %-10s %-25s %13.3f %13.3f %10.3f\n",
              "criterion", shape, "value_gradient_curvature", t_sum_vgc.median_ms, t_rec_vgc.median_ms,
              t_rec_vgc.median_ms / t_sum_vgc.median_ms);
}

int run(int argc, char** argv) {
  const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 10;
  std::printf("# threads %d\n", Kokkos::DefaultHostExecutionSpace().concurrency());

  if (argc > 2 && std::string(argv[2]) == "gaspq") {
    std::printf("%-10s %5s %2s %11s %13s %11s %13s %15s %10s %14s\n",
                "shape", "order", "A", "sum_best_ms", "sum_median_ms", "rec_best_ms", "rec_median_ms",
                "rec_ns_per_unit", "ratio", "store_bytes");
    {
      std::vector<double> truth;
      const le::row_model_spec spec = engine_test::gaspq_simulated_spec(100, 40, 1, 1, 1, false, 51, &truth);
      bench_outer_shape("pq11", spec, truth, reps);
    }
    {
      std::vector<double> truth;
      const le::row_model_spec spec = engine_test::gaspq_simulated_spec(100, 40, 2, 2, 1, false, 52, &truth);
      bench_outer_shape("pq22", spec, truth, reps);
    }
    {
      std::vector<double> truth;
      const le::row_model_spec spec = engine_test::gaspq_simulated_spec(100, 40, 4, 4, 1, false, 53, &truth);
      bench_outer_shape("pq44", spec, truth, reps);
    }
    {
      std::vector<double> truth;
      le::row_model_spec spec = engine_test::gaspq_simulated_spec(100, 40, 2, 2, 1, false, 52, &truth);
      const int p = spec.reduction.recursion.score_lags;
      const int q = spec.reduction.recursion.state_lags;
      std::vector<int> slots(static_cast<std::size_t>(q));
      for (int j = 0; j < q; ++j)
        slots[static_cast<std::size_t>(j)] = spec.reduction.recursion.step_slot[static_cast<std::size_t>(p + j)];
      spec.charts.push_back({le::row_chart_kind::pacf_ar, std::move(slots)});
      const le::row_model model = le::build_row_model(spec, 2, 16);
      bench_outer_shape("pq22c", spec, le::row_model_chart_free(model, truth), reps);
    }
    {
      std::vector<double> truth;
      le::row_model_spec spec = engine_test::gaspq_simulated_spec(100, 40, 4, 4, 1, false, 53, &truth);
      const int p = spec.reduction.recursion.score_lags;
      const int q = spec.reduction.recursion.state_lags;
      std::vector<int> slots(static_cast<std::size_t>(q));
      for (int j = 0; j < q; ++j)
        slots[static_cast<std::size_t>(j)] = spec.reduction.recursion.step_slot[static_cast<std::size_t>(p + j)];
      spec.charts.push_back({le::row_chart_kind::pacf_ar, std::move(slots)});
      const le::row_model model = le::build_row_model(spec, 2, 16);
      bench_outer_shape("pq44c", spec, le::row_model_chart_free(model, truth), reps);
    }
    return 0;
  }

  if (argc > 2 && std::string(argv[2]) == "joint") {
    std::printf("%-10s %5s %2s %11s %13s %11s %13s %15s %10s %14s\n",
                "shape", "order", "A", "sum_best_ms", "sum_median_ms", "rec_best_ms", "rec_median_ms",
                "rec_ns_per_unit", "ratio", "store_bytes");
    const char* names[3] = {"j2_cross", "j2_exog", "j1_driver"};
    for (int shape = 0; shape < 3; ++shape) {
      std::vector<double> truth;
      const le::row_model_spec spec = engine_test::joint_simulated_spec(100, 40, shape, 31, &truth);
      bench_outer_shape<engine_test::joint_distribs>(names[shape], spec, truth, reps);
    }
    return 0;
  }

  std::vector<double> truth_nested40;
  const le::row_model_spec spec_nested40 = engine_test::gas_simulated_spec(100, 40, true, 24, &truth_nested40);

  std::printf("%-10s %5s %2s %11s %13s %11s %13s %15s %10s %14s\n",
              "shape", "order", "A", "sum_best_ms", "sum_median_ms", "rec_best_ms", "rec_median_ms",
              "rec_ns_per_unit", "ratio", "store_bytes");
  bench_outer_shape("nested40", spec_nested40, truth_nested40, reps);
  {
    std::vector<double> truth;
    const le::row_model_spec spec = engine_test::gas_simulated_spec(100, 1000, false, 21, &truth);
    bench_outer_shape("many", spec, truth, reps);
  }
  {
    std::vector<double> truth;
    const le::row_model_spec spec = engine_test::gas_simulated_spec(1, 100000, false, 22, &truth);
    bench_outer_shape("one", spec, truth, reps);
  }
  {
    std::vector<double> truth;
    const le::row_model_spec spec = engine_test::gas_crossed_spec(200, 80, 10, 24, true, 23, &truth);
    bench_outer_shape("crossed", spec, truth, reps);
  }

  bench_criterion("nested40", spec_nested40, truth_nested40, reps);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_recursion_outer: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
