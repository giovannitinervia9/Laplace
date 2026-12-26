// Benchmark comparing the compilation cost and per-pass runtime of the compiled unit log-density
// program (unit_program_mode = 2) against the node-layer chain rule (unit_program_mode = 1)
// across growing numbers of rows, to estimate how many rows repay compilation in one outer pass.
//
// Usage: engine_unit_program_rows [largest rows 100000] [repeats 3]

#include <laplace/basis/bspline.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/engine_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lb = laplace::basis;
using mem = le::row_model_view::mem;

using plain_list = le::distrib_list<ld::gaussian1_distrib>;
using smooth_list = le::smooth_distrib_list<ld::gaussian1_distrib>;

struct unit_program_mode_guard {
  int prev;
  explicit unit_program_mode_guard(int mode) : prev(le::detail_formula_node::unit_program_mode) {
    le::detail_formula_node::unit_program_mode = mode;
  }
  ~unit_program_mode_guard() { le::detail_formula_node::unit_program_mode = prev; }
  unit_program_mode_guard(const unit_program_mode_guard&) = delete;
  unit_program_mode_guard& operator=(const unit_program_mode_guard&) = delete;
};

le::row_model_spec make_model(bool logistic, bool smooth, int n, const lb::bspline_basis_owner& owner) {
  engine_test::rng r(61);
  std::vector<double> t(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double ti = 10.0 * r.unif();
    const double mean = logistic ? (1.0 + 3.0 / (1.0 + std::exp(-(ti - 5.0) / 0.8))) : (4.0 * std::exp(-0.14 * ti));
    t[static_cast<std::size_t>(i)] = ti;
    y[static_cast<std::size_t>(i)] = mean + std::exp(-1.5 + std::sin(2.0 * mean)) * r.norm();
  }

  const int R = logistic ? 5 : 3;
  const int J = owner.host().dimension();
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

  le::row_model_spec s;
  s.n_predictors = R;
  s.distrib = 0;
  s.n_global = R + (smooth ? J : 0);
  s.y = std::move(y);
  s.data_column = {std::move(t)};
  for (int p = 0; p < R; ++p) s.design.push_back(le::design_column(p, one, p));

  const int v_curve =
      logistic ? le::add_formula_node(s, "L * plogis((xm - t) / exp(s)) + A * plogis((t - xm) / exp(s))",
                                      {{"L", 0}, {"A", 1}, {"xm", 2}, {"s", 3}}, {{"t", 0}})
               : le::add_formula_node(s, "c * exp(-b * t)", {{"c", 0}, {"b", 1}}, {{"t", 0}});

  int v_smooth = -1;
  if (smooth) {
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = v_curve;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = R;
    s.smooths[0].basis = le::smooth_basis_kind::bspline;
    s.smooths[0].spline = owner.host();
    s.nodes.push_back(sm);
    v_smooth = R + static_cast<int>(s.nodes.size()) - 1;
  }

  const int v_sigma = smooth ? le::add_formula_node(s, "exp(a + f)", {{"a", R - 1}, {"f", v_smooth}})
                             : le::add_formula_node(s, "exp(a)", {{"a", R - 1}});

  s.param_value = {v_curve, v_sigma};
  return s;
}

std::vector<double> model_point(bool logistic, bool smooth) {
  std::vector<double> x =
      logistic ? std::vector<double>{1.0, 4.0, 5.0, std::log(0.8), -1.5} : std::vector<double>{4.0, 0.14, -1.5};
  if (smooth) {
    for (int j = 0; j < 6; ++j) x.push_back(0.3 * std::sin(static_cast<double>(j) + 1.0));
  }
  return x;
}

double relative_diff(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::logic_error("outer outputs have different sizes");
  double max_abs_a = 0.0;
  double max_err = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double aa = std::abs(a[i]);
    const double err = std::abs(a[i] - b[i]);
    if (std::isnan(aa) || std::isnan(err)) return err;
    if (aa > max_abs_a) max_abs_a = aa;
    if (err > max_err) max_err = err;
  }
  return max_err / std::max(1.0, max_abs_a);
}

template <class List>
void bench_case(const char* name, bool logistic, bool smooth, std::vector<int> orders, long largest, int repeats,
                const lb::bspline_basis_owner& owner) {
  const std::vector<double> x = model_point(logistic, smooth);
  const int threads = Kokkos::DefaultHostExecutionSpace().concurrency();
  const int row_counts[] = {200, 1000, 10000, 100000, 1000000};

  for (int order : orders) {
    for (int rows : row_counts) {
      if (static_cast<long>(rows) > largest) continue;

      const le::row_model_spec spec = make_model(logistic, smooth, rows, owner);
      const le::row_model m = le::build_row_model(spec, 2, 16);
      const int N = m.n_coordinates();
      const int I = m.view.information_size;

      Kokkos::View<double*, mem> xd("xd", N), Hi("Hi", I), kappa("kappa", 27);
      Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, 6);
      auto hx = Kokkos::create_mirror_view(xd);
      for (int j = 0; j < N; ++j) hx(j) = x[static_cast<std::size_t>(j)];
      Kokkos::deep_copy(xd, hx);
      auto hh = Kokkos::create_mirror_view(Hi);
      for (int q = 0; q < I; ++q)
        hh(q) = m.information_row[static_cast<std::size_t>(q)] == m.information_column[static_cast<std::size_t>(q)]
                    ? 1e-2
                    : 1e-3 * std::cos(0.37 * q);
      Kokkos::deep_copy(Hi, hh);
      auto hv = Kokkos::create_mirror_view(V);
      for (int c = 0; c < 6; ++c)
        for (int j = 0; j < N; ++j) hv(j, c) = 0.1 * std::sin(0.11 * (j + 1) * (c + 1) + 0.3);
      Kokkos::deep_copy(V, hv);
      auto hk = Kokkos::create_mirror_view(kappa);
      for (int a = 0; a < 27; ++a)
        hk(a) = 0.3 / (1.0 + a / 9 + (a / 3) % 3 + a % 3) + 0.05 * (a / 9) * ((a / 3) % 3) * (a % 3);
      Kokkos::deep_copy(kappa, hk);

      double compile_s = 0.0;
      std::size_t n_ins = 0;
      {
        unit_program_mode_guard ug(2);
        const auto t0 = std::chrono::steady_clock::now();
        le::detail_formula_node::prepare_formula_programs(m, order, true);
        compile_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (m.view.unit_formula >= 0 && m.formula_storage) {
          n_ins = m.formula_storage->specs[static_cast<std::size_t>(m.view.unit_formula)]
                      .program[static_cast<std::size_t>(order)]
                      .instructions.size();
        }
      }

      std::vector<double> out;
      auto call = [&](int mode) {
        unit_program_mode_guard ug(mode);
        le::assemble_outer_row_model<List, 5>(m, order, xd, Hi, V, 2, out,
                                              le::marginal_determinant_information::observed, order == 5 ? 3 : 0,
                                              kappa);
      };

      if (rows <= 10000) {
        call(1);
        call(2);
      }

      double best_chain_s = 1e300;
      double best_prog_s = 1e300;
      std::vector<double> out_chain;
      std::vector<double> out_prog;
      int repeats_done = 0;
      for (int rep = 0; rep < repeats; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        call(1);
        const double chain_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rep == 0) out_chain = out;
        best_chain_s = std::min(best_chain_s, chain_s);

        const auto t1 = std::chrono::steady_clock::now();
        call(2);
        const double prog_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        if (rep == 0) out_prog = out;
        best_prog_s = std::min(best_prog_s, prog_s);

        ++repeats_done;
        if (chain_s + prog_s > 3.0) break;
      }

      const char* form = le::row_runtime_layer(m.view) ? "rt" : "ct";
      const double repaid =
          best_chain_s <= best_prog_s ? -1.0 : compile_s / ((best_chain_s - best_prog_s) / static_cast<double>(rows));
      const double diff = relative_diff(out_chain, out_prog);

      std::printf(
          "%-18s order %d threads %2d rows %8d form %s compile %.4f s ins %6zu chain %.6f s prog %.6f s repeats %d "
          "rows_repaid_by_one_pass %.0f diff %.1e\n",
          name, order, threads, rows, form, compile_s, n_ins, best_chain_s, best_prog_s, repeats_done, repaid, diff);
      std::fflush(stdout);
    }
  }
}

int run(int argc, char** argv) {
  const long largest = argc > 1 ? std::atol(argv[1]) : 100000L;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 3;
  const int threads = Kokkos::DefaultHostExecutionSpace().concurrency();

  std::printf("exec %s, threads %d, largest rows %ld, repeats %d\n", Kokkos::DefaultExecutionSpace::name(), threads,
              largest, repeats);
  std::fflush(stdout);

  const auto owner = lb::bspline_basis_owner::uniform_clamped(0.5, 4.5, 6, 3);
  if (owner.host().dimension() != 6) {
    throw std::logic_error("expected B-spline basis dimension 6");
  }

  bench_case<smooth_list>("logistic_smooth", true, true, {3, 4}, largest, repeats, owner);
  bench_case<smooth_list>("exponential_smooth", false, true, {3, 4}, largest, repeats, owner);
  bench_case<plain_list>("exponential", false, false, {5}, largest, repeats, owner);

  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
