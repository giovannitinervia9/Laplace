// Complete REML fit of a Gaussian nonlinear mixed model with a logistic growth curve,
// comparing the built-in logistic_curve node against a compiled formula node, plus
// formula compilation timings and per-kernel timings at the optimum.
//
// Usage: engine_formula_fit [rows 100000] [groups 1000] [reps 3]

#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/formula/compile_formula.hpp>

#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/engine_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lf = laplace::formula;
namespace lo = laplace::optimizers;

using gauss_list = le::distrib_list<laplace::distrib::gaussian1_distrib>;
using mem = le::row_model_view::mem;

template <class Fn>
double median_of_5(Fn&& fn) {
  std::array<double, 5> t{};
  for (int k = 0; k < 5; ++k) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    t[static_cast<std::size_t>(k)] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::sort(t.begin(), t.end());
  return t[2];
}

template <class Fn>
double best_of_5(Fn&& fn) {
  double best = 1e300;
  for (int k = 0; k < 5; ++k) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  return best;
}

void report_compile_timings(const char* label, const std::string& expr, const std::vector<std::string>& params,
                            const std::vector<std::string>& data) {
  std::vector<std::pair<std::string, int>> p_pairs;
  p_pairs.reserve(params.size());
  for (std::size_t j = 0; j < params.size(); ++j) p_pairs.emplace_back(params[j], static_cast<int>(j));
  std::vector<std::pair<std::string, int>> d_pairs;
  d_pairs.reserve(data.size());
  for (std::size_t j = 0; j < data.size(); ++j) d_pairs.emplace_back(data[j], static_cast<int>(j));

  const double t_add = median_of_5([&]() {
    le::row_model_spec s;
    s.n_predictors = static_cast<int>(params.size());
    (void)le::add_formula_node(s, expr, p_pairs, d_pairs);
  });
  std::printf("BUILD %s add_formula_node median_of_5 %.6f s\n", label, t_add);

  for (int K = 0; K <= 5; ++K) {
    lf::formula_program prog;
    const double t_k = median_of_5([&]() { prog = lf::compile_formula(expr, params, data, K); });
    std::printf("BUILD %s compile_formula K=%d median_of_5 %.6f s, instructions %zu, slots %d\n", label, K, t_k,
                prog.instructions.size(), prog.n_slots);
  }
}

void time_kernels_at_optimum(const char* label, const le::row_model& m, const std::vector<double>& xhat) {
  const int N = m.n_coordinates();
  const int I = m.view.information_size;

  Kokkos::View<double*, mem> xd("xd", N), Hi("Hi", I);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, 2);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = xhat[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(xd, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < I; ++q)
    hh(q) = m.information_row[q] == m.information_column[q] ? 1e-2 : 1e-3 * std::cos(0.37 * q);
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int c = 0; c < 2; ++c)
    for (int j = 0; j < N; ++j) hv(j, c) = 0.1 * std::sin(0.11 * (j + 1) * (c + 1) + 0.3);
  Kokkos::deep_copy(V, hv);

  const std::pair<const char*, le::row_quantity> row_cases[] = {
      {"value", le::row_quantity::value},
      {"gradient", le::row_quantity::gradient},
      {"observed", le::row_quantity::observed_information},
      {"expected", le::row_quantity::expected_information},
  };
  for (const auto& [qname, q] : row_cases) {
    le::row_assembly a;
    const double dt = best_of_5([&]() { le::assemble_row_model<gauss_list>(m, xd, q, a); });
    std::printf("KERNEL %s %s best_of_5 %.6f s\n", label, qname, dt);
  }
  for (int ord : {3, 4}) {
    std::vector<double> out;
    const double dt = best_of_5([&]() {
      le::assemble_outer_row_model<gauss_list, 4>(m, ord, xd, Hi, V, 2, out,
                                                  le::marginal_determinant_information::observed);
    });
    std::printf("KERNEL %s outer%d best_of_5 %.6f s\n", label, ord, dt);
  }
}

int run(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 100000;
  const int G = argc > 2 ? std::atoi(argv[2]) : 1000;
  const int reps = argc > 3 ? std::atoi(argv[3]) : 3;

  std::printf("exec %s, rows %d, groups %d, reps %d\n", Kokkos::DefaultExecutionSpace::name(), n, G, reps);

  // Program compilation timings, separate from the fit.
  report_compile_timings("logistic", "A * plogis((t - xm) / s)", {"A", "xm", "s"}, {"t"});
  report_compile_timings("richards", "D + (A - D) * (1 + nu * exp(-(t - xm) / s))^(-1 / nu)",
                         {"A", "D", "xm", "s", "nu"}, {"t"});

  // Simulate data: t ~ U[100, 1600], A_g = 200 + 30 z, xm = 700, s = 350, sigma = 8.
  engine_test::rng r(20261222u);
  std::vector<double> Ag(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) Ag[static_cast<std::size_t>(g)] = 200.0 + 30.0 * r.norm();

  std::vector<int> group(static_cast<std::size_t>(n));
  std::vector<double> t(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const int g = static_cast<int>(r.next() % static_cast<std::uint64_t>(G));
    const double ti = 100.0 + 1500.0 * r.unif();
    const double mu = Ag[static_cast<std::size_t>(g)] / (1.0 + std::exp((700.0 - ti) / 350.0));
    group[static_cast<std::size_t>(i)] = g;
    t[static_cast<std::size_t>(i)] = ti;
    y[static_cast<std::size_t>(i)] = mu + 8.0 * r.norm();
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec base;
  base.n_predictors = 4;
  base.distrib = 0;
  base.y = y;
  base.n_global = 4;
  base.n_groups = G;
  base.group_width = 1;
  base.group = group;
  for (int p = 0; p < 4; ++p) base.design.push_back(le::design_column(p, one, p));
  base.design.push_back(le::design_group_effect(base, 0, one, 0));
  base.data_column = {t};

  le::row_model_spec s_curve = base;
  {
    le::pointwise_node curve;
    curve.kind = le::pointwise_node_kind::logistic_curve;
    curve.input[0] = 0;
    curve.input[1] = 1;
    curve.input[2] = 2;
    curve.data_column = 0;
    s_curve.nodes = {curve, engine_test::link_node(3)};
    s_curve.param_value = {4, 5};
  }

  le::row_model_spec s_formula = base;
  {
    const int v = le::add_formula_node(s_formula, "A * plogis((t - xm) / s)", {{"A", 0}, {"xm", 1}, {"s", 2}},
                                       {{"t", 0}});
    s_formula.nodes.push_back(engine_test::link_node(3));
    s_formula.param_value = {v, v + 1};
  }

  const le::row_model m_curve = le::build_row_model(s_curve, 2, 16);
  const le::row_model m_formula = le::build_row_model(s_formula, 2, 16);

  std::vector<le::penalty_term> pen_curve = {engine_test::group_gaussian_prior(s_curve, 0, 0, 15.0)};
  std::vector<le::penalty_term> pen_formula = {engine_test::group_gaussian_prior(s_formula, 0, 0, 15.0)};
  pen_curve[0].theta_source = {0};
  pen_formula[0].theta_source = {0};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<int> held = {3};

  std::vector<double> x0(static_cast<std::size_t>(4 + G), 0.0);
  x0[0] = 150.0;
  x0[1] = 600.0;
  x0[2] = 300.0;
  x0[3] = 0.0;

  lo::optimizer_vector u0("u0", 2);
  u0(0) = std::log(15.0);
  u0(1) = std::log(20.0);

  lo::newton_optimizer<> inner;
  inner.stop_rule.tolerance = 1e-15;
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-12;

  using criterion = le::laplace_marginal_criterion<gauss_list>;
  double best_curve = 1e300;
  double best_formula = 1e300;
  le::marginal_fit_report rep_curve;
  le::marginal_fit_report rep_formula;
  std::vector<double> xhat_curve;
  std::vector<double> xhat_formula;

  for (int rep = 0; rep < reps; ++rep) {
    {
      criterion crit(m_curve, pen_curve, hyper, held, {}, x0, inner);
      const auto t0 = std::chrono::steady_clock::now();
      rep_curve = le::fit_marginal(crit, u0, outer);
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      best_curve = std::min(best_curve, dt);
      xhat_curve = crit.inner_point();
      std::printf("REP %d curve %.6f s\n", rep, dt);
    }
    {
      criterion crit(m_formula, pen_formula, hyper, held, {}, x0, inner);
      const auto t0 = std::chrono::steady_clock::now();
      rep_formula = le::fit_marginal(crit, u0, outer);
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      best_formula = std::min(best_formula, dt);
      xhat_formula = crit.inner_point();
      std::printf("REP %d formula %.6f s\n", rep, dt);
    }
  }

  auto print_summary = [&](const char* label, double best, const le::marginal_fit_report& r) {
    const auto& c = r.counts;
    std::printf(
        "FIT %s best %.6f s of %d, kernels %.6f s, outer passes %.6f s, outer iterations %d, status %d, "
        "criterion %.17g, estimates %.17g %.17g\n",
        label, best, reps, c.inner_kernels.seconds, c.seconds_passes, r.optimizer.iterations,
        static_cast<int>(r.optimizer.status), r.optimizer.value, r.optimizer.point(0), r.optimizer.point(1));
  };
  print_summary("curve", best_curve, rep_curve);
  print_summary("formula", best_formula, rep_formula);
  std::printf("RATIO formula/curve %.4f\n", best_formula / best_curve);

  time_kernels_at_optimum("curve", m_curve, xhat_curve);
  time_kernels_at_optimum("formula", m_formula, xhat_formula);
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
