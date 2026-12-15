// Tests of the run-time node layer of the engine (row_model.hpp, row_kernels.hpp, outer_rows.hpp,
// marginal_criterion.hpp):
//   - the run-time form forced on the engine's models (E = 2 to 4) against the compile-time forms;
//   - models with E = 5, 6, 7, 8 and 12 linear predictors (location_sum_distrib<P>) against the
//     equivalent E = 3 student_t1 rewrite;
//   - the Laplace marginal criterion's gradient and Hessian with six linear predictors against
//     central differences, for both observed and expected information;
//   - refusals (forced smooth models run the run-time form; 33 linear predictors refused).
// Host code: every kernel is launched by the library's host functions.

#include <doctest/doctest.h>

#include <laplace/basis/bspline.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"
#include "wide_models.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace node_layer_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lb = laplace::basis;
using mem = le::row_model_view::mem;
using namespace engine_test;

constexpr bool on_device = !std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
// CUDA bounds (2026-12-15): the worst over 10 runs of the CUDA build of d3ca6b2, times 1.5; the order of the
// atomic accumulation changes from run to run there
constexpr double bound_forced = on_device ? 1.1e-15 : 5e-16;   // worst 2.86e-16, gcc 1 to 16 threads; 6.79e-16 CUDA
constexpr double bound_rewrite = on_device ? 1.1e-15 : 5e-16;  // worst 1.74e-16, gcc 1 to 16 threads; 6.96e-16 CUDA
constexpr double bound_fd_grad = 3e-8;    // worst 1.25e-8, gcc 1 to 16 threads
constexpr double bound_fd_hess = 1.5e-10; // worst 5.02e-11, gcc 1 to 16 threads

double relative_diff(const std::vector<double>& u, const std::vector<double>& v) {
  REQUIRE(u.size() == v.size());
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < u.size(); ++i) {
    num = std::max(num, std::abs(u[i] - v[i]));
    den = std::max(den, std::abs(v[i]));
  }
  return num / std::max(1.0, den);
}

template <class List>
std::vector<double> kernel_outputs(const le::row_model& m, int max_order = 5) {
  const int N = m.n_coordinates(), I = m.view.information_size;
  std::vector<double> x0(N, 0.0);
  try {
    x0 = le::row_model_start_value<List>(m);
  } catch (const std::exception&) {
  }
  Kokkos::View<double*, mem> x("x", N), Hi("Hi", I), kappa("kappa", 27);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, 6);
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = x0[j] + 0.05 * std::sin(0.7 * (j + 1));
  Kokkos::deep_copy(x, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < I; ++q)
    hh(q) = m.information_row[q] == m.information_column[q] ? 1e-2 : 1e-3 * std::cos(0.37 * q);
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int c = 0; c < 6; ++c)
    for (int j = 0; j < N; ++j) hv(j, c) = 0.1 * std::sin(0.11 * (j + 1) * (c + 1) + 0.3);
  Kokkos::deep_copy(V, hv);
  auto hk = Kokkos::create_mirror_view(kappa);
  for (int a = 0; a < 27; ++a)
    hk(a) = 0.3 / (1.0 + a / 9 + (a / 3) % 3 + a % 3) + 0.05 * (a / 9) * ((a / 3) % 3) * (a % 3);
  Kokkos::deep_copy(kappa, hk);

  std::vector<double> all;
  for (int q = 0; q < 4; ++q) {
    le::row_assembly a;
    le::assemble_row_model<List>(m, x, static_cast<le::row_quantity>(q), a);
    all.push_back(a.value);
    all.insert(all.end(), a.gradient.begin(), a.gradient.end());
    all.insert(all.end(), a.information.begin(), a.information.end());
  }
  std::vector<double> out;
  for (int o = 3; o <= max_order; ++o) {
    if (max_order >= 5) {
      le::assemble_outer_row_model<List, 5>(m, o, x, Hi, V, 2, out,
                                            le::marginal_determinant_information::observed, o == 5 ? 3 : 0, kappa);
    } else {
      le::assemble_outer_row_model<List, 4>(m, o, x, Hi, V, 2, out,
                                            le::marginal_determinant_information::observed);
    }
    all.insert(all.end(), out.begin(), out.end());
  }
  for (int o = 3; o <= std::min(max_order, 4); ++o) {
    le::assemble_outer_row_model<List, 4>(m, o, x, Hi, V, 2, out,
                                          le::marginal_determinant_information::expected);
    all.insert(all.end(), out.begin(), out.end());
  }
  return all;
}

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

le::row_model_spec smooth_student_spec(const lb::bspline_basis_owner& owner) {
  le::row_model_spec s = engine_test::student_spec(200, 31u);
  s.n_global = 5 + 7;
  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 1;
  s.smooth.coefficient_first = 5;
  s.smooth.basis = le::smooth_basis_kind::bspline;
  s.smooth.spline = owner.host();
  s.nodes = {sm, link_node(3), link_node(2)};
  s.param_value = {0, 4, 5};
  return s;
}

// On CUDA the driver reserves each kernel's per-thread stack frame for every resident thread and never shrinks the
// reservation by itself. The outer passes of this file's wide test distribs have frames of up to 293 KB (cuobjdump,
// 2026-12-15), which kept 11.7 GB of a 12.3 GB card for the rest of the run. Each case below puts the stack limit
// back to CUDA's default of 1 KB at its end, which releases that reservation. The reservation itself is a library
// issue of the outer kernels' frames, not repaired here.
struct release_cuda_stack {
  ~release_cuda_stack() {
#if defined(KOKKOS_ENABLE_CUDA)
    Kokkos::fence();
    cudaDeviceSetLimit(cudaLimitStackSize, 1024);
#endif
  }
};

TEST_CASE("engine node layer: the run-time form against the compile-time forms on the engine's models") {
  const release_cuda_stack release_at_end;
  auto check_model = [](const char* name, const le::row_model_spec& spec, int P, auto tag) {
    using List = decltype(tag);
    INFO(name);
    const le::row_model m = le::build_row_model(spec, P, 7);
    std::vector<double> ct, rt;
    {
      force_runtime_guard g(false);
      CHECK_FALSE(le::row_runtime_layer(m.view));
      ct = kernel_outputs<List>(m, 5);
    }
    {
      force_runtime_guard g(true);
      CHECK(le::row_runtime_layer(m.view));
      rt = kernel_outputs<List>(m, 5);
    }
    const double err = relative_diff(rt, ct);
    std::printf("MEASURE forced %s %.3e\n", name, err);
    CHECK(err <= bound_forced);
  };

  check_model("gauss", gauss_spec(500, 10, 21), 2, engine_distribs{});
  check_model("gauss2", gauss2_spec(500, 10, 22), 2, engine_distribs{});
  check_model("crossed", crossed_spec(500, 8, 6, 23), 2, engine_distribs{});
  check_model("lasso", lasso_spec(500, 41), 2, engine_distribs{});
  check_model("gamma", gamma_spec(600, 12, 23), 2, engine_distribs{});
  check_model("student", student_spec(500, 24), 3, engine_distribs{});
  check_model("wide4", wide_spec(4, 400, 31), 4, wide_distribs{});
}

TEST_CASE("engine node layer: more linear predictors than the compile-time forms, against the rewritten model") {
  const release_cuda_stack release_at_end;
  const auto t0 = std::chrono::steady_clock::now();
  const int ps[5] = {5, 6, 7, 8, 12};
  for (int P : ps) {
    const std::string label = "P = " + std::to_string(P);
    INFO(label);
    const std::uint64_t seed = 40u + static_cast<std::uint64_t>(P);
    const le::row_model mw = le::build_row_model(wide_spec(P, 400, seed), P, 7);
    const le::row_model mr = le::build_row_model(rewrite_spec(P, 400, seed), 3, 7);
    CHECK(le::row_runtime_layer(mw.view));
    CHECK_FALSE(le::row_runtime_layer(mr.view));
    const int max_order = P == 12 ? 4 : 5;
    const auto ow = kernel_outputs<wide_distribs>(mw, max_order);
    const auto orw = kernel_outputs<wide_distribs>(mr, max_order);
    const double err = relative_diff(ow, orw);
    std::printf("MEASURE rewrite \"%s\" %.3e\n", label.c_str(), err);
    CHECK(err <= bound_rewrite);
  }
  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("MEASURE rewrite duration_s %.3e\n", elapsed);
}

TEST_CASE("engine node layer: the criterion with six linear predictors against differences") {
  const release_cuda_stack release_at_end;
  const le::row_model_spec spec = wide_spec(6, 400, 33);
  const le::row_model m = le::build_row_model(spec, 6, 7);
  CHECK(le::row_runtime_layer(m.view));

  const std::vector<double> x0 = le::row_model_start_value<wide_distribs>(m);
  const std::vector<double> u0 = {-0.2, 0.1, 0.4};
  std::vector<le::penalty_term> pen;
  std::vector<le::penalty_hyperparameter> hyper;
  for (int k = 0; k < 3; ++k) {
    pen.push_back(univariate_prior(ld::gaussian1_distrib{}, 5 + k, 1, 1, {k}, {std::exp(u0[k])}));
    hyper.push_back({log_link()});
  }

  auto check_info = [&](const char* tag, le::marginal_determinant_information info) {
    INFO(tag);
    le::laplace_marginal_criterion<wide_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
    crit.set_determinant_information(info);
    REQUIRE(crit.n_outer() == 3);
    lo::optimizer_vector g("g", 3);
    lo::dense_curvature_matrix H("H", 3, 3);
    const double v0 = crit.value_gradient_curvature(vec(u0), g, H);
    REQUIRE(std::isfinite(v0));
    std::vector<double> g0(3), H0(9);
    for (int a = 0; a < 3; ++a) {
      g0[a] = g(a);
      for (int b = 0; b < 3; ++b) H0[a * 3 + b] = H(a, b);
    }
    const std::vector<double> xhat0 = crit.inner_point();

    const double h = 1e-5;
    std::vector<double> fd_g(3, 0.0), fd_H(9, 0.0);
    for (int a = 0; a < 3; ++a) {
      std::vector<double> up = u0, um = u0;
      up[a] += h;
      um[a] -= h;
      le::laplace_marginal_criterion<wide_distribs> cp(m, pen, hyper, {}, {}, xhat0, tight());
      cp.set_determinant_information(info);
      le::laplace_marginal_criterion<wide_distribs> cm(m, pen, hyper, {}, {}, xhat0, tight());
      cm.set_determinant_information(info);
      lo::optimizer_vector gp("gp", 3), gm("gm", 3);
      const double vp = cp.value_gradient(vec(up), gp);
      const double vm = cm.value_gradient(vec(um), gm);
      REQUIRE(std::isfinite(vp));
      REQUIRE(std::isfinite(vm));
      fd_g[a] = (vp - vm) / (2.0 * h);
      for (int b = 0; b < 3; ++b) fd_H[a * 3 + b] = (gp(b) - gm(b)) / (2.0 * h);
    }

    const double err_g = relative_diff(g0, fd_g);
    const double err_H = relative_diff(H0, fd_H);
    std::printf("MEASURE %s grad %.3e\n", tag, err_g);
    std::printf("MEASURE %s hess %.3e\n", tag, err_H);
    CHECK(err_g <= bound_fd_grad);
    CHECK(err_H <= bound_fd_hess);
  };

  check_info("criterion_observed", le::marginal_determinant_information::observed);
  check_info("criterion_expected", le::marginal_determinant_information::expected);
}

TEST_CASE("engine node layer: refusals") {
  {
    const auto owner = lb::bspline_basis_owner::uniform_clamped(-2.0, 2.0, 7, 3);
    const le::row_model_spec s = smooth_student_spec(owner);
    const le::row_model m = le::build_row_model(s, 3);
    force_runtime_guard g(true);
    CHECK(le::row_runtime_layer(m.view));
  }
  {
    le::row_model_spec bad;
    bad.n_predictors = 33;
    bad.y = {0.0};
    bad.param_value = {0};
    CHECK_THROWS_AS(le::build_row_model(bad, 1), std::invalid_argument);
  }
}

}  // namespace node_layer_test
