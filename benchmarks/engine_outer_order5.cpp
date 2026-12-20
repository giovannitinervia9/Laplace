// The cost of the order-5 outer pass (include/laplace/engine/outer_rows.hpp) against the order-4 pass on the
// models of two prototypes (tests/engine/engine_models.hpp), at the prototypes' inner starts:
//
//   engine_outer_order5 lk|lk3 <data.csv> [reps] [J] [rows per block]
//
// lk is the Gaussian model of engine_reml_fit (four outer coordinates, so A = 4 directions), lk3 the gamma with
// a logistic curve (A = 2). H^-1 on the information layout, the directions, m and the J vectors of the third
// cumulant (default 3) are fixed numbers, not a fit's: the cost of a pass does not depend on them. Prints the
// best of the repetitions of
//   - the order-4 and the order-5 pass (assemble_outer_row_model, the copy of the output to the host included);
//   - the per-row derivatives alone, in one kernel over the units: the walk of the nodes, the log-density's
//     derivatives and the chain rule through the distrib's parameters, to order 4 (chain_rule_d1, _d3, _d4, as
//     the order-4 pass does) and to order 5 (the same and chain_rule_d5), so that the difference is the cost of
//     the fifth derivatives per row and the rest of the order-5 pass's extra time is its contractions.
#include <laplace/engine/outer_rows.hpp>

#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/engine_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace le = laplace::engine;
using mem = le::row_model_view::mem;
using exec = le::row_model_view::exec;

// the derivatives of every unit, summed into one number so that nothing is optimized away. Variant 0: to order 4
// (the walk of the nodes at order 4, the log-density to order 4, chain_rule_d1, _d3, _d4); 3: also the
// log-density's fifth derivatives; 2: also the walk of the nodes at order 5; 1: also chain_rule_d5 through the
// distrib's parameters, which is the per-row work of the order-5 pass
// the order-5 part of one unit's work, in a named function: nvcc refuses an if constexpr in the device lambda
// that first-captures a variable
template <int R, int P, int K, int Variant, class D, class Val, class L1, class L2, class L3, class L4>
LAPLACE_HD double order5_extra(const D& d, double y, const Val* const* pin, const L1& l1, const L2& l2, const L3& l3,
                               const L4& l4, const Val& last, Val& o) {
  double sum = 0.0;
  if constexpr (K == 5) sum += last.d5[0];  // the nodes' fifth derivatives, kept
  if constexpr (Variant >= 1) {
    const auto l5 = le::detail_rows::log_density_d5(d, y);
    sum += l5.v[0];
    if constexpr (Variant == 1) {
      le::chain_rule_d5<R, P>(pin, l1.v, l2.v, l3.v, l4.v, l5.v, o);
      sum += o.d5[0];
    }
  }
  return sum;
}

template <class D, int R, int Variant>
double row_derivatives(const le::row_model& m, const Kokkos::View<const double*, mem>& x) {
  constexpr int K = Variant == 1 || Variant == 2 ? 5 : 4;
  using Val = le::predictor_value<R, K>;
  constexpr int P = D::n_params;
  const le::row_model_view M = m.view;
  const D instance = le::detail_rows::model_instance<D>(m);
  double total = 0.0;
  Kokkos::parallel_reduce(
      "engine_outer_order5::rows", Kokkos::RangePolicy<exec>(0, M.n_blocks), KOKKOS_LAMBDA(const int b, double& acc) {
       for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
        double eta[R];
        for (int r = 0; r < R; ++r) eta[r] = M.has_offset ? M.offset(i, r) : 0.0;
        for (int e = 0; e < M.width; ++e) {
          const int s = M.design_slot(i, e);
          if (s >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e) * x(M.global_index(s, b));
        }
        const double* rec = &M.unit_record(i, 0);
        Val val[le::row_value_capacity];
        for (int r = 0; r < R; ++r) val[r] = le::linear_predictor_value<R, K>(r, eta[r]);
        le::detail_rows::walk_nodes<R, K>(M, i, val);
        const Val* pin[P];
        double th[P];
        for (int j = 0; j < P; ++j) {
          pin[j] = &val[M.param_value[j]];
          th[j] = pin[j]->v;
        }
        const D d = laplace::distrib::distrib_at_unit(instance, th, rec + 1);
        const auto l1 = le::detail_rows::log_density_d1(d, rec[0]);
        const auto l2 = le::detail_rows::log_density_d2(d, rec[0]);
        const auto l3 = le::detail_rows::log_density_d3(d, rec[0]);
        const auto l4 = le::detail_rows::log_density_d4(d, rec[0]);
        Val o;
        le::chain_rule_d1<R, P>(pin, l1.v, o);
        le::chain_rule_d3<R, P>(pin, l1.v, l2.v, l3.v, o);
        le::chain_rule_d4<R, P>(pin, l1.v, l2.v, l3.v, l4.v, o);
        acc += o.d3[0] + o.d4[0] + val[M.R + M.n_nodes - 1].d4[0] +
               order5_extra<R, P, K, Variant>(d, rec[0], pin, l1, l2, l3, l4, val[M.R + M.n_nodes - 1], o);
       }
      },
      total);
  return total;
}

namespace {

template <class D>
double time_rows(const le::row_model& m, const Kokkos::View<const double*, mem>& x, int K, int reps) {
  // K: the variant of row_derivatives
  double best = 1e300, sink = 0.0;
  for (int k = 0; k < reps; ++k) {
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    switch (m.view.R * 10 + K) {
      case 10: sink += row_derivatives<D, 1, 0>(m, x); break;
      case 11: sink += row_derivatives<D, 1, 1>(m, x); break;
      case 12: sink += row_derivatives<D, 1, 2>(m, x); break;
      case 13: sink += row_derivatives<D, 1, 3>(m, x); break;
      case 20: sink += row_derivatives<D, 2, 0>(m, x); break;
      case 21: sink += row_derivatives<D, 2, 1>(m, x); break;
      case 22: sink += row_derivatives<D, 2, 2>(m, x); break;
      case 23: sink += row_derivatives<D, 2, 3>(m, x); break;
      case 30: sink += row_derivatives<D, 3, 0>(m, x); break;
      case 31: sink += row_derivatives<D, 3, 1>(m, x); break;
      case 32: sink += row_derivatives<D, 3, 2>(m, x); break;
      case 33: sink += row_derivatives<D, 3, 3>(m, x); break;
      case 40: sink += row_derivatives<D, 4, 0>(m, x); break;
      case 41: sink += row_derivatives<D, 4, 1>(m, x); break;
      case 42: sink += row_derivatives<D, 4, 2>(m, x); break;
      case 43: sink += row_derivatives<D, 4, 3>(m, x); break;
      default: throw std::invalid_argument("engine_outer_order5: R must be 1 to 4");
    }
    Kokkos::fence();
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  if (!std::isfinite(sink)) std::printf("(a derivative is not finite)\n");
  return best;
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: engine_outer_order5 lk|lk3 data.csv [reps] [J] [rows per block]\n");
    return 1;
  }
  const std::string model = argv[1];
  const bool lk = model == "lk";
  const auto pf = lk ? engine_test::kokkos_fit_model(argv[2], 0.0, 0.0, 0.0, 0.0)
                     : engine_test::lk3_gamma_model(argv[2], 0.0, -2.0);
  const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
  const int J = argc > 4 ? std::atoi(argv[4]) : 3;
  const int block = argc > 5 ? std::atoi(argv[5]) : 16;
  const int A = lk ? 4 : 2;
  const auto m = le::build_row_model(pf.spec, 2, block);
  const int N = m.n_coordinates(), I = m.view.information_size;
  Kokkos::View<double*, mem> x("x", N), Hi("Hi", I), kappa("kappa", static_cast<std::size_t>(J) * J * J);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, A + 1 + J);
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = j < static_cast<int>(pf.x0.size()) ? pf.x0[j] : 0.0;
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

  std::vector<double> out;
  double best[2] = {1e300, 1e300};
  for (int k = 0; k < reps; ++k)
    for (int o = 4; o <= 5; ++o) {
      Kokkos::fence();
      const auto t0 = std::chrono::steady_clock::now();
      le::assemble_outer_row_model<engine_test::engine_distribs, 5>(
          m, o, x, Hi, V, A, out, le::marginal_determinant_information::observed, o == 5 ? J : 0, kappa);
      best[o - 4] = std::min(best[o - 4], std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
  double rows[4];
  for (int v = 0; v < 4; ++v)
    rows[v] = lk ? time_rows<laplace::distrib::gaussian1_distrib>(m, x, v, reps)
                 : time_rows<laplace::distrib::gamma1_distrib>(m, x, v, reps);
  std::printf("exec %s, model %s, n %d, coordinates %d, R %d, nodes %d, A %d, J %d, rows per block %d, best of %d\n",
              Kokkos::DefaultExecutionSpace::name(), model.c_str(), m.view.n, N, m.view.R, m.view.n_nodes, A, J, block,
              reps);
  std::printf("PASS order 4 %.6f s, order 5 %.6f s, ratio %.3f\n", best[0], best[1], best[1] / best[0]);
  const double ns = 1e9 / m.view.n;
  std::printf("ROWS derivatives to order 4 %.1f ns per row, to order 5 %.1f ns per row, ratio %.3f\n", ns * rows[0],
              ns * rows[1], rows[1] / rows[0]);
  std::printf("SPLIT per row: the log-density's fifth derivatives %.1f ns, the walk of the nodes at order 5 %.1f ns, "
              "chain_rule_d5 through the distrib %.1f ns\n",
              ns * (rows[3] - rows[0]), ns * (rows[2] - rows[3]), ns * (rows[1] - rows[2]));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_outer_order5: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
