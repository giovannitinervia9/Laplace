// Benchmark comparing the observed outer passes (orders 3 to 5) through the node-layer chain
// rule (unit_program_mode = 1) against the compiled unit log-density program (unit_program_mode = 2)
// across nested, smooth, standard, and wide formula models.
//
// Usage: engine_formula_routes [units 2000] [reps 7]

#include <laplace/basis/bspline.hpp>
#include <laplace/basis/legendre.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/engine_models.hpp"
#include "../tests/engine/formula_nested_models.hpp"
#include "../tests/engine/wide_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lb = laplace::basis;
using mem = le::row_model_view::mem;

using gauss_list = le::distrib_list<ld::gaussian1_distrib>;
using gamma_list = le::distrib_list<ld::gamma1_distrib>;
using student_list = le::distrib_list<ld::student_t1_distrib>;
using smooth_gauss_list = le::smooth_distrib_list<ld::gaussian1_distrib>;
using smooth_gamma_list = le::smooth_distrib_list<ld::gamma1_distrib>;
using wide6_list = le::distrib_list<engine_test::location_sum_distrib<6>>;
using wide_smooth5_list = le::smooth_distrib_list<engine_test::location_sum_distrib<5>>;
using wide_smooth6_list = le::smooth_distrib_list<engine_test::location_sum_distrib<6>>;

struct unit_program_mode_guard {
  int prev;
  explicit unit_program_mode_guard(int mode) : prev(le::detail_formula_node::unit_program_mode) {
    le::detail_formula_node::unit_program_mode = mode;
  }
  ~unit_program_mode_guard() { le::detail_formula_node::unit_program_mode = prev; }
  unit_program_mode_guard(const unit_program_mode_guard&) = delete;
  unit_program_mode_guard& operator=(const unit_program_mode_guard&) = delete;
};

le::row_model_spec formula_twin(le::row_model_spec s) {
  auto nodes = std::move(s.nodes);
  s.nodes.clear();
  bool replaced = false;
  for (const auto& nd : nodes) {
    if (nd.kind == le::pointwise_node_kind::link && !nd.link.inverted &&
        nd.link.map == laplace::bijector::scalar_bijector_map::log) {
      le::add_formula_node(s, "exp(a)", {{"a", nd.input[0]}});
      replaced = true;
    } else if (nd.kind == le::pointwise_node_kind::logistic_curve) {
      le::add_formula_node(s, "A * plogis((t - xm) / s)",
                           {{"A", nd.input[0]}, {"xm", nd.input[1]}, {"s", nd.input[2]}}, {{"t", nd.data_column}});
      replaced = true;
    } else {
      s.nodes.push_back(nd);
    }
  }
  if (!replaced) throw std::logic_error("formula_twin: no node was replaced");
  return s;
}

double plogis(double z) { return 1.0 / (1.0 + std::exp(-z)); }

std::array<double, 6> smooth_beta() {
  std::array<double, 6> beta{};
  for (int m = 0; m < 6; ++m) beta[static_cast<std::size_t>(m)] = -0.5 + 0.2 * std::sin(static_cast<double>(m + 1));
  return beta;
}

double eval_legendre_smooth(double u, const std::array<double, 6>& beta) {
  const auto basis = lb::make_legendre_basis(-1.5, 2.5, 5);
  double row[6] = {};
  basis.row(u, row);
  double s = 0.0;
  for (int m = 0; m < 6; ++m) s += beta[static_cast<std::size_t>(m)] * row[m];
  return s;
}

le::row_model_spec draw_nested_model(const std::string& name, int n, std::uint64_t seed,
                                     const std::array<double, 6>& beta) {
  engine_test::rng r(seed);
  const bool smooth = name == "smooth_gaussian" || name == "smooth_gamma";
  std::vector<std::array<double, 4>> e(static_cast<std::size_t>(n));
  std::vector<double> t(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double e0 = 0.3 + 1.2 * r.unif();
    const double e1 = 0.1 + 0.8 * r.unif();
    const double e2 = -0.6 + 1.4 * r.unif();
    const double e3 = smooth ? 0.0 : (-0.7 + 1.2 * r.unif());
    const double ti = 0.2 + 1.8 * r.unif();
    double mu = 0.0;
    if (!smooth) {
      const double A = std::exp(e0);
      const double s = std::exp(e2 / 2.0) + 0.1;
      const double c = A * plogis((ti - e1) / s);
      mu = name == "nested_gaussian" ? (c + A / (1.0 + c * c)) : (c + 0.2 * A);
    } else {
      const double u = e0 * std::exp(-e1 * ti);
      const double f = eval_legendre_smooth(u, beta);
      mu = name == "smooth_gaussian" ? (f + 0.1 * std::exp(e2) * std::exp(f / 2.0)) : std::exp(f + e0 / 4.0);
    }
    e[static_cast<std::size_t>(i)] = {e0, e1, e2, e3};
    t[static_cast<std::size_t>(i)] = ti;
    y[static_cast<std::size_t>(i)] = mu * (1.0 + (-0.3 + 0.6 * r.unif()));
  }
  le::row_model_spec sp = formula_nested_test::nested_spec(name, e, t, y);
  sp.distrib = 0;
  return sp;
}

std::vector<double> perturbed(std::vector<double> x) {
  for (std::size_t j = 0; j < x.size(); ++j) x[j] += 0.05 * std::sin(0.7 * static_cast<double>(j + 1));
  return x;
}

std::vector<double> gauss_point(int G) {
  std::vector<double> x(static_cast<std::size_t>(4 + G), 0.0);
  x[0] = 1.0;
  x[1] = 0.5;
  x[2] = -0.3;
  x[3] = 0.8;
  return perturbed(std::move(x));
}

std::vector<double> gamma_point(int G) {
  std::vector<double> x(static_cast<std::size_t>(4 + G), 0.0);
  x[0] = 3.0;
  x[1] = 5.0;
  x[2] = std::log(1.5);
  x[3] = -2.0;
  return perturbed(std::move(x));
}

std::vector<double> student_point() { return perturbed({1.0, 0.5, -0.3, 0.8, std::log(5.0)}); }

template <class List>
std::vector<double> start_point(const le::row_model& m) {
  std::vector<double> x(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  try {
    x = le::row_model_start_value<List>(m);
  } catch (const std::exception&) {
  }
  return perturbed(std::move(x));
}

template <class List>
void bench_model(const char* name, const le::row_model_spec& spec, int P, const std::vector<double>& x_in, int reps) {
  const le::row_model m_probe = le::build_row_model(spec, P, 16);
  const std::vector<double> x = x_in.empty() ? start_point<List>(m_probe) : x_in;
  const int N = m_probe.n_coordinates();
  const int I = m_probe.view.information_size;

  Kokkos::View<double*, mem> xd("xd", N), Hi("Hi", I), kappa("kappa", 27);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, 6);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = x[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(xd, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < I; ++q)
    hh(q) = m_probe.information_row[static_cast<std::size_t>(q)] ==
                    m_probe.information_column[static_cast<std::size_t>(q)]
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

  const bool picked_rt = le::row_runtime_layer(m_probe.view);
  std::vector<bool> forms;
  forms.push_back(picked_rt);
  if (!picked_rt) forms.push_back(true);

  std::vector<double> out;
  for (int ord : {3, 4, 5}) {
    const le::row_model m = le::build_row_model(spec, P, 16);
    double prep_s = 0.0;
    std::size_t n_ins = 0;
    {
      unit_program_mode_guard ug(2);
      const auto t0 = std::chrono::steady_clock::now();
      le::detail_formula_node::prepare_formula_programs(m, ord, true);
      prep_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (m.view.unit_formula >= 0 && m.formula_storage) {
        n_ins = m.formula_storage->specs[static_cast<std::size_t>(m.view.unit_formula)]
                    .program[static_cast<std::size_t>(ord)]
                    .instructions.size();
      }
    }

    auto call_outer = [&](int mode) {
      unit_program_mode_guard ug(mode);
      le::assemble_outer_row_model<List, 5>(m, ord, xd, Hi, V, 2, out,
                                            le::marginal_determinant_information::observed, ord == 5 ? 3 : 0, kappa);
    };

    for (bool rt : forms) {
      engine_test::force_runtime_guard fg(rt);
      call_outer(1);
      call_outer(2);

      double best_chain_ms = 1e300;
      double best_prog_ms = 1e300;
      for (int rep = 0; rep < reps; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        call_outer(1);
        const double ms_chain =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        best_chain_ms = std::min(best_chain_ms, ms_chain);

        const auto t1 = std::chrono::steady_clock::now();
        call_outer(2);
        const double ms_prog =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        best_prog_ms = std::min(best_prog_ms, ms_prog);
      }

      const char* form_tag = rt ? "rt" : "ct";
      std::printf("%-16s %-2s order %d chain %8.3f ms prog %8.3f ms ratio %6.3f ins %6zu prep %.4f s\n", name,
                  form_tag, ord, best_chain_ms, best_prog_ms, best_prog_ms / best_chain_ms, n_ins, prep_s);
      std::fflush(stdout);
    }
  }
}

int run(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 2000;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 7;
  const int G = std::max(1, n / 25);

  std::printf("exec %s, units %d, reps %d\n", Kokkos::DefaultExecutionSpace::name(), n, reps);
  std::fflush(stdout);

  const auto beta = smooth_beta();

  bench_model<gauss_list>("nested_gaussian", draw_nested_model("nested_gaussian", n, 20261223u, beta), 2,
                          formula_nested_test::nested_point("nested_gaussian", beta), reps);
  bench_model<gamma_list>("nested_gamma", draw_nested_model("nested_gamma", n, 20261224u, beta), 2,
                          formula_nested_test::nested_point("nested_gamma", beta), reps);
  bench_model<smooth_gauss_list>("smooth_gaussian", draw_nested_model("smooth_gaussian", n, 20261225u, beta), 2,
                                 formula_nested_test::nested_point("smooth_gaussian", beta), reps);
  bench_model<smooth_gamma_list>("smooth_gamma", draw_nested_model("smooth_gamma", n, 20261226u, beta), 2,
                                 formula_nested_test::nested_point("smooth_gamma", beta), reps);

  {
    le::row_model_spec sp = formula_twin(engine_test::gauss_spec(n, G, 3u));
    sp.distrib = 0;
    bench_model<gauss_list>("gauss", sp, 2, gauss_point(G), reps);
  }
  {
    le::row_model_spec sp = formula_twin(engine_test::gamma_spec(n, G, 12u));
    sp.distrib = 0;
    bench_model<gamma_list>("gamma", sp, 2, gamma_point(G), reps);
  }
  {
    le::row_model_spec sp = formula_twin(engine_test::student_spec(n, 31u));
    sp.distrib = 0;
    bench_model<student_list>("student", sp, 3, student_point(), reps);
  }
  {
    le::row_model_spec sp = formula_twin(engine_test::wide_spec(6, n, 5u));
    sp.distrib = 0;
    bench_model<wide6_list>("wide6", sp, 6, {}, reps);
  }

  const auto owner = lb::bspline_basis_owner::uniform_clamped(-2.0, 2.0, 7, 3);
  const int J = owner.host().dimension();
  {
    le::row_model_spec sp = formula_twin(engine_test::wide_smooth_spec(5, n, 5u, owner, J));
    sp.distrib = 0;
    bench_model<wide_smooth5_list>("wide_smooth5", sp, 5, {}, reps);
  }
  {
    le::row_model_spec sp = formula_twin(engine_test::wide_smooth_spec(6, n, 5u, owner, J));
    sp.distrib = 0;
    bench_model<wide_smooth6_list>("wide_smooth6", sp, 6, {}, reps);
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
    std::fprintf(stderr, "%s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
