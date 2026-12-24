// Tests of smooth_of_value models on the run-time node layer of the engine (row_model.hpp,
// row_kernels.hpp, outer_rows.hpp, marginal_criterion.hpp):
//   - the run-time form forced on smooth models (SG, SL, GB, student3) against the compile-time forms,
//     and the same models in the form of a model with several smooths (the observed outer passes run over the list of
//     entries in all of these; test_smooth_of_value.cpp and test_outer_order5.cpp check them against differences);
//   - smooth models with padded linear predictors (k = 1, 2, 4) against the unpadded compile-time model;
//   - the Laplace marginal criterion's gradient and Hessian with a smooth node and four or five linear
//     predictors (P = 5, 6) against central differences, for both observed and expected information;
//   - row gradient and observed information of a smooth model with five linear predictors against
//     central differences.
// Host code: every kernel is launched by the library's host functions.

#include <doctest/doctest.h>

#include <laplace/basis/bspline.hpp>
#include <laplace/basis/legendre.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"
#include "wide_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace smooth_runtime_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lb = laplace::basis;
using mem = le::row_model_view::mem;
using namespace engine_test;

constexpr bool on_device = !std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
// CUDA bounds (2026-12-15): the worst over 10 runs of the CUDA build of d3ca6b2, times 1.5
constexpr double bound_forced = on_device ? 4.7e-16 : 2.5e-16;  // worst 1.54e-16, gcc 1 to 16 threads; 3.07e-16 CUDA
constexpr double bound_pad = on_device ? 4.7e-16 : 2.5e-16;     // worst 1.54e-16, gcc 1 to 16 threads; 3.07e-16 CUDA
constexpr double bound_list = 1e-14;
constexpr double bound_fd_grad = 2.3e-8;   // worst 1.54e-8, gcc 1 to 16 threads
constexpr double bound_fd_hess = 6.3e-10;  // worst 4.19e-10, gcc 1 to 16 threads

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

std::vector<std::string> split(const std::string& line, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string f;
  while (std::getline(ss, f, sep)) out.push_back(f);
  return out;
}

struct model_data {
  std::vector<double> x;
  std::vector<double> y;
};

std::map<std::string, model_data> read_data() {
  std::map<std::string, model_data> data;
  std::ifstream fd(std::string(LAPLACE_REFERENCE_DIR) + "/engine_smooth_of_value_data.csv");
  REQUIRE(fd.is_open());
  std::string line;
  while (std::getline(fd, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    REQUIRE(f.size() == 4);
    auto& d = data[f[0]];
    d.x.push_back(std::strtod(f[2].c_str(), nullptr));
    d.y.push_back(std::strtod(f[3].c_str(), nullptr));
  }
  return data;
}

struct model_case {
  le::row_model_spec spec;
  std::unique_ptr<lb::bspline_basis_owner> owner;
  std::vector<double> point;
  int J = 0;
};

model_case build_case(const std::string& model, const model_data& d) {
  const int n = static_cast<int>(d.x.size());
  REQUIRE(n == 24);
  REQUIRE(static_cast<int>(d.y.size()) == n);
  const std::vector<double> one(n, 1.0);

  model_case mc;
  le::row_model_spec& s = mc.spec;
  s.n_predictors = 1;
  s.y = d.y;
  s.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1)};

  if (model == "SG") {
    mc.J = 8;
    s.distrib = GAUSS;
    s.n_global = 2 + mc.J;
    mc.owner = std::make_unique<lb::bspline_basis_owner>(lb::bspline_basis_owner::uniform_clamped(-1.5, 2.5, 8, 3));
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = 0;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 2;
    s.smooths[0].basis = le::smooth_basis_kind::bspline;
    s.smooths[0].spline = mc.owner->host();
    s.nodes = {sm, link_node(1)};
    s.param_value = {0, 2};
    mc.point = {0.35, 0.8};
    for (int j = 0; j < mc.J; ++j) mc.point.push_back(-0.5 + 0.2 * std::sin(static_cast<double>(j + 1)));
  } else if (model == "SL") {
    mc.J = 6;
    s.distrib = GAUSS;
    s.n_global = 2 + mc.J;
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = 0;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 2;
    s.smooths[0].basis = le::smooth_basis_kind::legendre;
    s.smooths[0].legendre = lb::make_legendre_basis(-1.5, 2.5, 5);
    s.nodes = {sm, link_node(1)};
    s.param_value = {0, 2};
    mc.point = {0.35, 0.8};
    for (int j = 0; j < mc.J; ++j) mc.point.push_back(-0.5 + 0.2 * std::sin(static_cast<double>(j + 1)));
  } else if (model == "GB") {
    mc.J = 7;
    s.distrib = GAMMA;
    s.n_global = 2 + mc.J;
    mc.owner = std::make_unique<lb::bspline_basis_owner>(lb::bspline_basis_owner::uniform_clamped(0.2, 4.0, 7, 3));
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = 1;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 2;
    s.smooths[0].basis = le::smooth_basis_kind::bspline;
    s.smooths[0].spline = mc.owner->host();
    s.nodes = {link_node(0), sm, link_node(2)};
    s.param_value = {1, 3};
    mc.point = {0.3, 0.5};
    for (int j = 0; j < mc.J; ++j) mc.point.push_back(-1.0 + 0.15 * std::cos(static_cast<double>(j + 1)));
  } else {
    throw std::invalid_argument("unknown model: " + model);
  }
  return mc;
}

le::row_model_spec smooth_student_spec(const lb::bspline_basis_owner& owner) {
  le::row_model_spec s = engine_test::student_spec(200, 31u);
  s.n_global = 5 + 7;
  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 1;
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 5;
  s.smooths[0].basis = le::smooth_basis_kind::bspline;
  s.smooths[0].spline = owner.host();
  s.nodes = {sm, link_node(3), link_node(2)};
  s.param_value = {0, 4, 5};
  return s;
}

TEST_CASE("engine smooth runtime: the run-time form forced against the compile-time form on smooth models") {
  using List = engine_smooth_distribs;
  auto check_model = [](const char* name, const le::row_model_spec& spec) {
    INFO(name);
    const int P = static_cast<int>(spec.param_value.size());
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
    // the form of a model with several smooths: the sums over the entries that can differ from zero
    le::detail_scratch::force_smooth_list = true;
    const le::row_model ml = le::build_row_model(spec, P, 7);
    le::detail_scratch::force_smooth_list = false;
    CHECK(le::row_runtime_layer(ml.view));
    const double err_list = relative_diff(kernel_outputs<List>(ml, 5), ct);
    std::printf("MEASURE list %s %.3e\n", name, err_list);
    CHECK(err_list <= bound_list);
  };

  const auto data = read_data();
  for (const std::string& name : {std::string("SG"), std::string("SL"), std::string("GB")}) {
    const auto mc = build_case(name, data.at(name));
    check_model(name.c_str(), mc.spec);
  }
  const auto owner = lb::bspline_basis_owner::uniform_clamped(-2.0, 2.0, 7, 3);
  check_model("student3", smooth_student_spec(owner));
}

TEST_CASE("engine smooth runtime: padded linear predictors against the compile-time model") {
  using List = engine_smooth_distribs;
  auto check_padded = [](const char* name, const le::row_model_spec& spec) {
    const int R = spec.n_predictors;
    const int P = static_cast<int>(spec.param_value.size());
    const le::row_model m_ct = le::build_row_model(spec, P, 7);
    std::vector<double> ct;
    {
      force_runtime_guard g(false);
      CHECK_FALSE(le::row_runtime_layer(m_ct.view));
      ct = kernel_outputs<List>(m_ct, 5);
    }
    const int ks[3] = {1, 2, 4};
    for (int k : ks) {
      INFO(name, " k=", k);
      const le::row_model m_pad = le::build_row_model(pad_predictors(spec, k), P, 7);
      if (R + k + 1 > 4) {
        CHECK(le::row_runtime_layer(m_pad.view));
        const auto pd = kernel_outputs<List>(m_pad, 5);
        const double err = relative_diff(pd, ct);
        std::printf("MEASURE pad %s k=%d %.3e\n", name, k, err);
        CHECK(err <= bound_pad);
      } else {
        CHECK_FALSE(le::row_runtime_layer(m_pad.view));
        const auto pd = kernel_outputs<List>(m_pad, 5);
        const double err = relative_diff(pd, ct);
        std::printf("MEASURE pad %s k=%d %.3e\n", name, k, err);
        CHECK(err <= bound_pad);

        force_runtime_guard g(true);
        CHECK(le::row_runtime_layer(m_pad.view));
        const auto pd_rt = kernel_outputs<List>(m_pad, 5);
        const double err_rt = relative_diff(pd_rt, ct);
        std::printf("MEASURE pad %s k=%d forced %.3e\n", name, k, err_rt);
        CHECK(err_rt <= bound_pad);
      }
    }
  };

  const auto data = read_data();
  for (const std::string& name : {std::string("SG"), std::string("GB")}) {
    const auto mc = build_case(name, data.at(name));
    check_padded(name.c_str(), mc.spec);
  }
  const auto owner = lb::bspline_basis_owner::uniform_clamped(-2.0, 2.0, 7, 3);
  check_padded("student3", smooth_student_spec(owner));
}

TEST_CASE("engine smooth runtime: the criterion with a smooth node and four or five linear predictors against differences"
          * doctest::test_suite("slow")) {
  const auto owner = lb::bspline_basis_owner::uniform_clamped(-2.0, 2.0, 7, 3);
  const int J = owner.host().dimension();

  std::vector<double> S(J * J, 0.0);
  for (int j = 0; j + 2 < J; ++j) {
    const double d[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) S[(j + a) + J * (j + b)] += d[a] * d[b];
  }

  const double base_u[3] = {-0.2, 0.1, 0.4};
  const int ps[2] = {5, 6};
  for (int P : ps) {
    const le::row_model_spec spec = wide_smooth_spec(P, 400, 50u + static_cast<std::uint64_t>(P), owner, J);
    const le::row_model m = le::build_row_model(spec, P, 7);
    CHECK(le::row_runtime_layer(m.view));

    std::vector<double> x0(m.n_coordinates(), 0.0);
    x0[0] = 1.0;
    x0[1] = 0.5;
    x0[2] = -0.3;
    x0[3] = 0.5;
    x0[4] = 1.6;

    const int n_extra = std::min(3, P - 4);
    std::vector<double> u0;
    std::vector<le::penalty_term> pen;
    std::vector<le::penalty_hyperparameter> hyper;
    for (int k = 0; k < n_extra; ++k) {
      u0.push_back(base_u[k]);
      pen.push_back(univariate_prior(ld::gaussian1_distrib{}, 5 + k, 1, 1, {k}, {std::exp(base_u[k])}));
      hyper.push_back({log_link()});
    }
    const int first = 5 + (P - 4);
    const int smooth_source = n_extra;
    u0.push_back(0.0);
    pen.push_back(smooth_prior(first, J, S, smooth_source, 0.0));
    hyper.push_back({});

    // b0 (coordinate 0) is confounded with the constant mode of the B-spline (sum_j B_j(u) = 1),
    // which lies in the null space of the second-difference penalty S; hold b0 to identify the inner fit.
    const std::vector<int> fixed = {0};

    const int A = static_cast<int>(u0.size());
    auto check_info = [&](const std::string& tag, le::marginal_determinant_information info) {
      INFO(tag);
      le::laplace_marginal_criterion<wide_smooth_distribs> crit(m, pen, hyper, {}, fixed, x0, tight());
      crit.set_determinant_information(info);
      REQUIRE(crit.n_outer() == A);
      lo::optimizer_vector g("g", A);
      lo::dense_curvature_matrix H("H", A, A);
      const double v0 = crit.value_gradient_curvature(vec(u0), g, H);
      REQUIRE(std::isfinite(v0));
      std::vector<double> g0(A), H0(A * A);
      for (int a = 0; a < A; ++a) {
        g0[a] = g(a);
        for (int b = 0; b < A; ++b) H0[a * A + b] = H(a, b);
      }
      const std::vector<double> xhat0 = crit.inner_point();

      const double h = 1e-5;
      std::vector<double> fd_g(A, 0.0), fd_H(A * A, 0.0);
      for (int a = 0; a < A; ++a) {
        std::vector<double> up = u0, um = u0;
        up[a] += h;
        um[a] -= h;
        le::laplace_marginal_criterion<wide_smooth_distribs> cp(m, pen, hyper, {}, fixed, xhat0, tight());
        cp.set_determinant_information(info);
        le::laplace_marginal_criterion<wide_smooth_distribs> cm(m, pen, hyper, {}, fixed, xhat0, tight());
        cm.set_determinant_information(info);
        lo::optimizer_vector gp("gp", A), gm("gm", A);
        const double vp = cp.value_gradient(vec(up), gp);
        const double vm = cm.value_gradient(vec(um), gm);
        REQUIRE(std::isfinite(vp));
        REQUIRE(std::isfinite(vm));
        fd_g[a] = (vp - vm) / (2.0 * h);
        for (int b = 0; b < A; ++b) fd_H[a * A + b] = (gp(b) - gm(b)) / (2.0 * h);
      }

      const double err_g = relative_diff(g0, fd_g);
      const double err_H = relative_diff(H0, fd_H);
      std::printf("MEASURE %s grad %.3e\n", tag.c_str(), err_g);
      std::printf("MEASURE %s hess %.3e\n", tag.c_str(), err_H);
      CHECK(err_g <= bound_fd_grad);
      CHECK(err_H <= bound_fd_hess);
    };

    const std::string prefix = "P" + std::to_string(P) + "_";
    check_info(prefix + "observed", le::marginal_determinant_information::observed);
    check_info(prefix + "expected", le::marginal_determinant_information::expected);
  }
}

TEST_CASE("engine smooth runtime: rows of a smooth model with five linear predictors against differences") {
  const auto owner = lb::bspline_basis_owner::uniform_clamped(-2.0, 2.0, 7, 3);
  const int J = owner.host().dimension();
  const le::row_model m = le::build_row_model(wide_smooth_spec(6, 300, 61u, owner, J), 6, 7);
  CHECK(le::row_runtime_layer(m.view));

  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  std::vector<double> x0(N, 0.0);
  try {
    x0 = le::row_model_start_value<wide_smooth_distribs>(m);
  } catch (const std::exception&) {
  }
  std::vector<double> x(N);
  for (int j = 0; j < N; ++j) x[j] = x0[j] + 0.05 * std::sin(0.7 * (j + 1));

  auto to_dev = [](const std::vector<double>& v) {
    Kokkos::View<double*, mem> d("x", v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (std::size_t j = 0; j < v.size(); ++j) h(j) = v[j];
    Kokkos::deep_copy(d, h);
    return d;
  };

  const auto xd = to_dev(x);
  le::row_assembly ag, ao;
  le::assemble_row_model<wide_smooth_distribs>(m, xd, le::row_quantity::gradient, ag);
  le::assemble_row_model<wide_smooth_distribs>(m, xd, le::row_quantity::observed_information, ao);

  const double h = 1e-6;
  std::vector<double> fd_g(N, 0.0);
  std::vector<double> fd_H(static_cast<std::size_t>(N) * N, 0.0);
  for (int j = 0; j < N; ++j) {
    std::vector<double> xp = x, xm = x;
    xp[j] += h;
    xm[j] -= h;
    const auto xpd = to_dev(xp);
    const auto xmd = to_dev(xm);

    le::row_assembly vp, vm, gp, gm;
    le::assemble_row_model<wide_smooth_distribs>(m, xpd, le::row_quantity::value, vp);
    le::assemble_row_model<wide_smooth_distribs>(m, xmd, le::row_quantity::value, vm);
    le::assemble_row_model<wide_smooth_distribs>(m, xpd, le::row_quantity::gradient, gp);
    le::assemble_row_model<wide_smooth_distribs>(m, xmd, le::row_quantity::gradient, gm);

    fd_g[j] = (vp.value - vm.value) / (2.0 * h);
    for (int r = 0; r < N; ++r) fd_H[static_cast<std::size_t>(r) * N + j] = (gp.gradient[r] - gm.gradient[r]) / (2.0 * h);
  }

  REQUIRE(static_cast<int>(ao.information.size()) == I);
  std::vector<double> fd_info(I, 0.0);
  for (int q = 0; q < I; ++q) {
    const int r = m.information_row[q];
    const int c = m.information_column[q];
    fd_info[q] = fd_H[static_cast<std::size_t>(r) * N + c];
  }

  const double err_g = relative_diff(ag.gradient, fd_g);
  const double err_i = relative_diff(ao.information, fd_info);
  std::printf("MEASURE rows grad %.3e\n", err_g);
  std::printf("MEASURE rows info %.3e\n", err_i);
  CHECK(err_g <= bound_fd_grad);
  CHECK(err_i <= bound_fd_grad);
}

}  // namespace smooth_runtime_test
