// Tests of a response through a pointwise node using the Box-Cox transform
// (row_model.hpp, row_kernels.hpp, outer_rows.hpp, marginal_criterion.hpp, inner_fit.hpp):
//   - BC model value, gradient, and observed information against mpmath references at
//     points A (closed-form branch) and B (series branch);
//   - the run-time node layer forced against the compile-time form on BC and BCG for row
//     kernels and outer passes of orders 3, 4, and 5;
//   - the Laplace marginal criterion's gradient and Hessian on BCG against central
//     differences with lambda as an inner coordinate and as an outer coordinate;
//   - the order-5 outer pass on BCG against central differences of order 4 and polarization;
//   - the cubic kink correction with a lasso penalty on BCG against central differences;
//   - refusals and n_inputs() / has_response / has_contribution checks;
//   - BC without the log-Jacobian contribution against BC.
// Host code: every kernel is launched by the library's host functions.

#include <doctest/doctest.h>

#include <laplace/basis/legendre.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"
#include "wide_models.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace box_cox_response_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lb = laplace::basis;
using mem = le::row_model_view::mem;
using dvec = Kokkos::View<double*, mem>;
using dmat = Kokkos::View<double**, Kokkos::LayoutLeft, mem>;
using namespace engine_test;

using bc_distribs = le::response_distrib_list<ld::gaussian1_distrib>;
using plain_distribs = le::distrib_list<ld::gaussian1_distrib>;
using poisson_resp_distribs = le::response_distrib_list<ld::poisson_distrib>;

constexpr double bound_rows = 2.4e-16;     // measured 1.57e-16, gcc 1 to 16 threads
constexpr double bound_forced = 1.2e-16;   // measured 7.83e-17
constexpr double bound_fd_grad = 1.8e-10;  // measured 1.18e-10
constexpr double bound_fd_hess = 3.2e-10;  // measured 2.08e-10
constexpr double bound_order5 = 5.7e-10;   // measured 3.78e-10
constexpr double bound_lasso_grad = 5.5e-8;  // measured 3.69e-8 (continuity, V_B side)
constexpr double bound_lasso_hess = 1.3e-8;  // measured 8.31e-9 (continuity, V_B side)

double relative_error(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    num = std::max(num, std::abs(a[i] - b[i]));
    den = std::max(den, std::abs(b[i]));
  }
  return num / std::max(den, 1e-300);
}

double relative_error_scalar(double a, double b) {
  return std::abs(a - b) / std::max(std::abs(b), 1e-300);
}

std::vector<std::string> split(const std::string& line, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string f;
  while (std::getline(ss, f, sep)) out.push_back(f);
  return out;
}

struct bc_data {
  std::vector<double> x;
  std::vector<double> y;
};

bc_data make_bc_data(int n) {
  bc_data d;
  d.x.resize(n);
  d.y.resize(n);
  for (int i = 0; i < n; ++i) {
    d.x[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    d.y[i] = std::exp(0.4 + 0.3 * d.x[i] + 0.25 * std::sin(3.0 * static_cast<double>(i) + 1.0));
  }
  return d;
}

struct reference_values {
  double F = 0.0;
  std::map<int, double> g;
  std::map<std::pair<int, int>, double> H;
};

std::map<std::string, reference_values> read_references() {
  std::map<std::string, reference_values> refs;
  std::ifstream fc(std::string(LAPLACE_REFERENCE_DIR) + "/engine_box_cox_model.csv");
  REQUIRE(fc.is_open());
  std::string line;
  while (std::getline(fc, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    REQUIRE(f.size() == 5);
    auto& r = refs[f[0]];
    const std::string& q = f[1];
    const int a = std::stoi(f[2]);
    const int b = std::stoi(f[3]);
    const double val = std::strtod(f[4].c_str(), nullptr);
    if (q == "F") r.F = val;
    else if (q == "g") r.g[a] = val;
    else if (q == "H") r.H[{a, b}] = val;
  }
  return refs;
}

bc_data read_data() {
  bc_data d;
  std::ifstream fd(std::string(LAPLACE_REFERENCE_DIR) + "/engine_box_cox_model_data.csv");
  REQUIRE(fd.is_open());
  std::string line;
  while (std::getline(fd, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    REQUIRE(f.size() == 4);
    d.x.push_back(std::strtod(f[2].c_str(), nullptr));
    d.y.push_back(std::strtod(f[3].c_str(), nullptr));
  }
  return d;
}

le::pointwise_node box_cox_node(int input, int col) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::box_cox_of_data;
  nd.input[0] = input;
  nd.data_column = col;
  return nd;
}

le::pointwise_node box_cox_jacobian_node(int input, int col) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::box_cox_log_jacobian;
  nd.input[0] = input;
  nd.data_column = col;
  return nd;
}

le::row_model_spec bc_spec(const bc_data& d, bool with_contribution = true) {
  const int n = static_cast<int>(d.x.size());
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 3;
  s.distrib = 0;
  s.n_global = 4;
  s.y = d.y;
  s.data_column = {d.y};
  s.design = {
      le::design_column(0, one, 0),
      le::design_column(0, d.x, 1),
      le::design_column(1, one, 2),
      le::design_column(2, one, 3),
  };
  s.nodes = {link_node(1), box_cox_node(2, 0), box_cox_jacobian_node(2, 0)};
  s.param_value = {0, 3};
  s.response_value = 4;
  s.contribution_value = with_contribution ? 5 : -1;
  return s;
}

le::row_model_spec bcg_spec(int n = 120, int G = 12) {
  const bc_data d = make_bc_data(n);
  le::row_model_spec s = bc_spec(d, true);
  s.n_groups = G;
  s.group_width = 1;
  s.group.resize(n);
  for (int i = 0; i < n; ++i) s.group[i] = i % G;
  const std::vector<double> one(n, 1.0);
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  return s;
}

Kokkos::View<const double*, mem> device_point(const std::vector<double>& x) {
  Kokkos::View<double*, Kokkos::HostSpace> h("bc_x_host", x.size());
  for (std::size_t j = 0; j < x.size(); ++j) h(j) = x[j];
  return Kokkos::create_mirror_view_and_copy(mem(), h);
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

template <class List>
std::vector<double> forced_kernel_outputs(const le::row_model& m, const std::vector<double>& pt) {
  const int N = m.n_coordinates(), I = m.view.information_size;
  REQUIRE(static_cast<int>(pt.size()) == N);
  const auto x = device_point(pt);
  dvec Hi("Hi", I), kappa("kappa", 27);
  dmat V("V", N, 6);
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
  for (le::row_quantity q : {le::row_quantity::gradient, le::row_quantity::observed_information}) {
    le::row_assembly a;
    le::assemble_row_model<List>(m, x, q, a);
    all.push_back(a.value);
    all.insert(all.end(), a.gradient.begin(), a.gradient.end());
    all.insert(all.end(), a.information.begin(), a.information.end());
  }
  std::vector<double> out;
  for (int o = 3; o <= 5; ++o) {
    le::assemble_outer_row_model<List, 5>(m, o, x, Hi, V, 2, out,
                                          le::marginal_determinant_information::observed, o == 5 ? 3 : 0, kappa);
    all.insert(all.end(), out.begin(), out.end());
  }
  return all;
}

struct pass_case {
  le::row_model m;
  int N = 0, I = 0, A = 2;
  std::vector<double> x, hi, v, mvec, w;
};

pass_case make_pass_case(const le::row_model_spec& s, const std::vector<double>& x0, int J) {
  pass_case c;
  c.m = le::build_row_model(s, static_cast<int>(s.param_value.size()));
  c.N = c.m.n_coordinates();
  c.I = c.m.view.information_size;
  c.x.assign(c.N, 0.0);
  for (std::size_t j = 0; j < x0.size(); ++j) c.x[j] = x0[j];
  c.hi.resize(c.I);
  for (int q = 0; q < c.I; ++q)
    c.hi[q] = c.m.information_row[q] == c.m.information_column[q] ? 2e-2 : 3e-3 * std::cos(0.37 * q);
  c.v.resize(static_cast<std::size_t>(c.N) * c.A);
  for (int a = 0; a < c.A; ++a)
    for (int j = 0; j < c.N; ++j) c.v[a * c.N + j] = std::sin(0.11 * (j + 1) * (a + 1) + 0.3);
  c.mvec.resize(c.N);
  for (int j = 0; j < c.N; ++j) c.mvec[j] = 0.05 * std::cos(0.7 * j + 0.2);
  c.w.resize(static_cast<std::size_t>(c.N) * J);
  for (int k = 0; k < J; ++k)
    for (int j = 0; j < c.N; ++j) c.w[k * c.N + j] = 0.1 * std::sin(0.53 * (j + 1) + 1.1 * k);
  return c;
}

std::vector<double> run_pass(const pass_case& c, int order, const std::vector<double>& x,
                             const std::vector<std::vector<double>>& ws, const std::vector<double>& kappa,
                             const std::vector<double>& mvec) {
  const int J = static_cast<int>(ws.size());
  dvec xd("x", c.N), Hi("Hi", c.I), kd("kappa", kappa.size());
  dmat V("V", c.N, c.A + 1 + J);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < c.N; ++j) hx(j) = x[j];
  Kokkos::deep_copy(xd, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < c.I; ++q) hh(q) = c.hi[q];
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int j = 0; j < c.N; ++j) {
    for (int a = 0; a < c.A; ++a) hv(j, a) = c.v[a * c.N + j];
    hv(j, c.A) = mvec[j];
    for (int k = 0; k < J; ++k) hv(j, c.A + 1 + k) = ws[k][j];
  }
  Kokkos::deep_copy(V, hv);
  auto hk = Kokkos::create_mirror_view(kd);
  for (std::size_t q = 0; q < kappa.size(); ++q) hk(q) = kappa[q];
  Kokkos::deep_copy(kd, hk);
  std::vector<double> out;
  le::assemble_outer_row_model<bc_distribs, 5>(c.m, order, xd, Hi, V, c.A, out,
                                               le::marginal_determinant_information::observed, order >= 4 ? J : 0, kd);
  return out;
}

TEST_CASE("engine box_cox response: rows against mpmath") {
  const auto refs = read_references();
  const bc_data data = read_data();
  REQUIRE(data.x.size() == 30);
  const le::row_model m = le::build_row_model(bc_spec(data, true), 2);
  const int N = m.n_coordinates();
  REQUIRE(N == 4);

  const std::pair<std::string, std::vector<double>> points[2] = {
      {"A", {0.6, 0.35, -0.9, 0.3}},
      {"B", {0.6, 0.35, -0.9, 1e-7}},
  };
  for (const auto& [name, pt] : points) {
    INFO(name);
    const auto& ref = refs.at(name);
    const auto xd = device_point(pt);

    le::row_assembly av, ag, ao;
    le::assemble_row_model<bc_distribs>(m, xd, le::row_quantity::value, av);
    le::assemble_row_model<bc_distribs>(m, xd, le::row_quantity::gradient, ag);
    le::assemble_row_model<bc_distribs>(m, xd, le::row_quantity::observed_information, ao);

    const double err_v = std::max({relative_error_scalar(av.value, ref.F), relative_error_scalar(ag.value, ref.F),
                                   relative_error_scalar(ao.value, ref.F)});

    std::vector<double> g_ref(N);
    for (int a = 0; a < N; ++a) g_ref[a] = ref.g.at(a);
    const double err_g = std::max(relative_error(ag.gradient, g_ref), relative_error(ao.gradient, g_ref));

    REQUIRE(static_cast<int>(ao.information.size()) == m.view.information_size);
    std::vector<double> h_ref(m.view.information_size);
    for (int q = 0; q < m.view.information_size; ++q) {
      h_ref[q] = ref.H.at({m.information_row[q], m.information_column[q]});
    }
    const double err_h = relative_error(ao.information, h_ref);

    std::printf("MEASURE rows_%s_value %.3e\n", name.c_str(), err_v);
    std::printf("MEASURE rows_%s_gradient %.3e\n", name.c_str(), err_g);
    std::printf("MEASURE rows_%s_observed %.3e\n", name.c_str(), err_h);
    CHECK(err_v <= bound_rows);
    CHECK(err_g <= bound_rows);
    CHECK(err_h <= bound_rows);
  }
}

TEST_CASE("engine box_cox response: the run-time form forced against the compile-time form") {
  auto check_model = [](const char* name, const le::row_model_spec& spec, const std::vector<double>& pt) {
    INFO(name);
    const le::row_model m = le::build_row_model(spec, 2, 7);
    std::vector<double> ct, rt;
    {
      force_runtime_guard g(false);
      CHECK_FALSE(le::row_runtime_layer(m.view));
      ct = forced_kernel_outputs<bc_distribs>(m, pt);
    }
    {
      force_runtime_guard g(true);
      CHECK(le::row_runtime_layer(m.view));
      rt = forced_kernel_outputs<bc_distribs>(m, pt);
    }
    const double err = relative_error(rt, ct);
    std::printf("MEASURE forced_%s %.3e\n", name, err);
    CHECK(err <= bound_forced);
  };

  check_model("BC", bc_spec(make_bc_data(30), true), {0.6, 0.35, -0.9, 0.3});

  std::vector<double> pt_bcg = {0.6, 0.35, -0.9, 0.3};
  for (int g = 0; g < 12; ++g) pt_bcg.push_back(0.1 * std::sin(static_cast<double>(g)));
  check_model("BCG", bcg_spec(120, 12), pt_bcg);
}

TEST_CASE("engine box_cox response: the criterion against differences") {
  const le::row_model_spec spec = bcg_spec(120, 12);
  const le::row_model m = le::build_row_model(spec, 2);

  std::vector<double> x0(m.n_coordinates(), 0.0);
  x0[0] = 0.6;
  x0[1] = 0.35;
  x0[2] = -0.9;
  x0[3] = 0.3;

  const double tau0 = std::log(0.2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(spec, 0, 0, std::exp(tau0))};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  auto check_case = [&](const char* tag, const std::vector<int>& outer_coords, const std::vector<double>& u0) {
    INFO(tag);
    const int A = static_cast<int>(u0.size());
    le::laplace_marginal_criterion<bc_distribs> crit(m, pen, hyper, outer_coords, {}, x0, tight());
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
      le::laplace_marginal_criterion<bc_distribs> cp(m, pen, hyper, outer_coords, {}, xhat0, tight());
      le::laplace_marginal_criterion<bc_distribs> cm(m, pen, hyper, outer_coords, {}, xhat0, tight());
      lo::optimizer_vector gp("gp", A), gm("gm", A);
      const double vp = cp.value_gradient(vec(up), gp);
      const double vm = cm.value_gradient(vec(um), gm);
      REQUIRE(std::isfinite(vp));
      REQUIRE(std::isfinite(vm));
      fd_g[a] = (vp - vm) / (2.0 * h);
      for (int b = 0; b < A; ++b) fd_H[a * A + b] = (gp(b) - gm(b)) / (2.0 * h);
    }

    const double err_g = relative_error(g0, fd_g);
    const double err_H = relative_error(H0, fd_H);
    std::printf("MEASURE criterion_%s_grad %.3e\n", tag, err_g);
    std::printf("MEASURE criterion_%s_hess %.3e\n", tag, err_H);
    CHECK(err_g <= bound_fd_grad);
    CHECK(err_H <= bound_fd_hess);
  };

  check_case("inner_lambda", {}, {tau0});
  check_case("outer_lambda", {3}, {tau0, 0.3});
}

TEST_CASE("engine box_cox response: the order-5 pass against differences of order 4") {
  const int J = 3;
  std::vector<double> x0 = {0.6, 0.35, -0.9, 0.3};
  for (int g = 0; g < 12; ++g) x0.push_back(0.1 * std::sin(static_cast<double>(g)));
  const pass_case c = make_pass_case(bcg_spec(120, 12), x0, J);

  std::vector<std::vector<double>> ws(J, std::vector<double>(c.N));
  for (int k = 0; k < J; ++k)
    for (int j = 0; j < c.N; ++j) ws[k][j] = c.w[k * c.N + j];

  std::vector<double> kappa(J * J * J);
  for (int a = 0; a < J; ++a)
    for (int b = 0; b < J; ++b)
      for (int d = 0; d < J; ++d) {
        int t[3] = {a, b, d};
        std::sort(t, t + 3);
        kappa[(a * J + b) * J + d] = 0.3 + 0.7 * t[0] - 0.4 * t[1] * t[2] + 0.2 * (t[0] == t[2]);
      }

  const le::outer_pass_layout lo{c.N, c.A, c.I};
  const std::vector<double> o5 = run_pass(c, 5, c.x, ws, kappa, c.mvec);
  const std::vector<double> o4 = run_pass(c, 4, c.x, {}, {}, c.mvec);
  const std::vector<double> o4_prefix(o4.begin(), o4.begin() + lo.size(4));
  const std::vector<double> o5_prefix(o5.begin(), o5.begin() + lo.size(4));
  const double err_prefix = relative_error(o5_prefix, o4_prefix);

  // h_ab against central differences of order-4 q_ab along m
  const double eps = 1e-5;
  std::vector<double> xp = c.x, xm = c.x;
  for (int j = 0; j < c.N; ++j) xp[j] += eps * c.mvec[j], xm[j] -= eps * c.mvec[j];
  const std::vector<double> op = run_pass(c, 4, xp, {}, {}, c.mvec);
  const std::vector<double> om = run_pass(c, 4, xm, {}, {}, c.mvec);
  std::vector<double> h_got(lo.n_pairs()), h_fd(lo.n_pairs());
  for (int ab = 0; ab < lo.n_pairs(); ++ab) {
    h_got[ab] = o5[lo.fifth_mean_pair(ab)];
    h_fd[ab] = (op[lo.fourth_pair(ab)] - om[lo.fourth_pair(ab)]) / (2.0 * eps);
  }
  const double err_h = relative_error(h_got, h_fd);

  // k_ab by polarization of J = 1 calls
  std::map<std::vector<int>, std::vector<double>> memo;
  auto F = [&](std::vector<int> n) {
    auto it = memo.find(n);
    if (it != memo.end()) return it->second;
    std::vector<double> u(c.N, 0.0);
    for (int k = 0; k < J; ++k)
      for (int j = 0; j < c.N; ++j) u[j] += n[k] * ws[k][j];
    const std::vector<double> o = run_pass(c, 5, c.x, {u}, {1.0}, c.mvec);
    std::vector<double> r(lo.n_pairs());
    for (int ab = 0; ab < lo.n_pairs(); ++ab) r[ab] = o[lo.fifth_cumulant_pair(ab)];
    return memo[n] = r;
  };
  auto unit = [&](int a, int b, int d) {
    std::vector<int> n(J, 0);
    if (a >= 0) ++n[a];
    if (b >= 0) ++n[b];
    if (d >= 0) ++n[d];
    return n;
  };
  std::vector<double> k_got(lo.n_pairs()), k_want(lo.n_pairs());
  for (int ab = 0; ab < lo.n_pairs(); ++ab) {
    double want = 0.0;
    for (int a = 0; a < J; ++a)
      for (int b = 0; b < J; ++b)
        for (int d = 0; d < J; ++d) {
          const double Q =
              (F(unit(a, b, d))[ab] - F(unit(a, b, -1))[ab] - F(unit(a, d, -1))[ab] - F(unit(b, d, -1))[ab] +
               F(unit(a, -1, -1))[ab] + F(unit(b, -1, -1))[ab] + F(unit(d, -1, -1))[ab]) /
              6.0;
          want += kappa[(a * J + b) * J + d] * Q;
        }
    k_got[ab] = o5[lo.fifth_cumulant_pair(ab)];
    k_want[ab] = want;
  }
  const double err_k = relative_error(k_got, k_want);

  // phi = Q4[., E] against central differences of G(x) = T(x)[E]
  const std::vector<double> o4_phi = run_pass(c, 4, c.x, ws, kappa, c.mvec);
  REQUIRE(static_cast<int>(o4_phi.size()) == lo.fourth_third_moment(4) + c.N);
  REQUIRE(static_cast<int>(o5.size()) == lo.fourth_third_moment(5) + c.N);
  pass_case cw = c;
  cw.A = J;
  cw.v = c.w;
  const le::outer_pass_layout lw{c.N, J, c.I};
  auto G = [&](const std::vector<double>& x) {
    const std::vector<double> o = run_pass(cw, 4, x, {}, {}, c.mvec);
    double g = 0.0;
    for (int r = 0; r < c.N; ++r) g += 3.0 * c.mvec[r] * o[lw.tau() + r];
    for (int a = 0; a < J; ++a)
      for (int b = 0; b < J; ++b) {
        const int i = std::min(a, b), k = std::max(a, b), ab = i * J - i * (i - 1) / 2 + (k - i);
        for (int d = 0; d < J; ++d)
          for (int r = 0; r < c.N; ++r) g += kappa[(a * J + b) * J + d] * o[lw.third_pair(ab) + r] * ws[d][r];
      }
    return g;
  };
  std::vector<double> phi4(c.N), phi5(c.N), phi_fd(c.N);
  for (int t = 0; t < c.N; ++t) {
    std::vector<double> xpt = c.x, xmt = c.x;
    xpt[t] += eps;
    xmt[t] -= eps;
    phi_fd[t] = (G(xpt) - G(xmt)) / (2.0 * eps);
    phi4[t] = o4_phi[lo.fourth_third_moment(4) + t];
    phi5[t] = o5[lo.fourth_third_moment(5) + t];
  }
  const double err_phi = relative_error(phi4, phi_fd);
  const double err_phi_orders = relative_error(phi5, phi4);

  std::printf("MEASURE order5_prefix %.3e\n", err_prefix);
  std::printf("MEASURE order5_h %.3e\n", err_h);
  std::printf("MEASURE order5_k %.3e\n", err_k);
  std::printf("MEASURE order5_phi %.3e\n", err_phi);
  std::printf("MEASURE order5_phi_orders %.3e\n", err_phi_orders);
  CHECK(err_prefix <= bound_order5);
  CHECK(err_h <= bound_order5);
  CHECK(err_k <= bound_order5);
  CHECK(err_phi <= bound_order5);
  CHECK(err_phi_orders <= bound_order5);
}

TEST_CASE("engine box_cox response: the cubic correction with a lasso") {
  const le::row_model_spec spec = bcg_spec(120, 12);
  const le::row_model m = le::build_row_model(spec, 2);

  std::vector<double> x0(m.n_coordinates(), 0.0);
  x0[0] = 0.6;
  x0[1] = 0.35;
  x0[2] = -0.9;
  x0[3] = 0.3;

  const double tau0 = std::log(0.2);
  const std::vector<le::penalty_term> pen = {
      group_gaussian_prior(spec, 0, 0, std::exp(tau0)),
      univariate_prior(ld::laplace1_distrib{}, 1, 1, 1, {-1}, {1.0 / 250.0}),
  };
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  // With lambda (coordinate 3) free the inner fit converges to b1 = 0 held at its kink, and the full information
  // is indefinite only through the Schur complement S of b1 (S < 0; the block of the other coordinates is
  // positive definite): the criterion takes route (ii), the integral over b1 continued to the variance 1/S. With
  // lambda held the information is positive definite and the criterion is V_B (the control).
  le::laplace_marginal_criterion<bc_distribs> crit_free(m, pen, hyper, {}, {}, x0, tight());
  le::laplace_marginal_criterion<bc_distribs> crit_held(m, pen, hyper, {}, {3}, x0, tight());
  REQUIRE(crit_free.n_outer() == 1);
  REQUIRE(crit_held.n_outer() == 1);

  auto check = [&](le::laplace_marginal_criterion<bc_distribs>& crit, const char* label,
                   le::marginal_kink_correction corr, double expected, double tol, bool indefinite) {
    INFO(label);
    crit.set_kink_correction(corr);
    const double h = 1e-5;
    lo::optimizer_vector gp("gp", 1), gm("gm", 1);
    const double vp = crit.value_gradient(vec({tau0 + h}), gp);
    const double vm = crit.value_gradient(vec({tau0 - h}), gm);
    REQUIRE(std::isfinite(vp));
    REQUIRE(std::isfinite(vm));
    const double fd = (vp - vm) / (2.0 * h);
    const double fdh = (gp(0) - gm(0)) / (2.0 * h);

    double worst_v = 0.0, worst_g = 0.0, worst_h = 0.0;
    const le::latent_inverse_route routes[3] = {le::latent_inverse_route::dense, le::latent_inverse_route::selected,
                                                le::latent_inverse_route::automatic};
    for (auto route : routes) {
      crit.set_latent_inverse_route(route);
      crit.value(vec({tau0 + 0.01}));
      const long p0 = crit.counts().kink_indefinite_points;
      lo::optimizer_vector g("g", 1);
      lo::dense_curvature_matrix H("H", 1, 1);
      const double v = crit.value_gradient_curvature(vec({tau0}), g, H);
      REQUIRE(std::isfinite(v));
      if (indefinite) CHECK(crit.counts().kink_indefinite_points > p0);
      else CHECK(crit.counts().kink_indefinite_points == p0);
      CHECK(crit.counts().kink_indefinite_refused == 0);
      worst_v = std::max(worst_v, std::abs(v - expected));
      worst_g = std::max(worst_g, relative_error_scalar(g(0), fd));
      worst_h = std::max(worst_h, relative_error_scalar(H(0, 0), fdh));
    }
    std::printf("MEASURE lasso_%s_value %.3e\n", label, worst_v);
    std::printf("MEASURE lasso_%s_grad %.3e\n", label, worst_g);
    std::printf("MEASURE lasso_%s_hess %.3e\n", label, worst_h);
    CHECK(worst_v <= tol);
    CHECK(worst_g <= bound_lasso_grad);
    CHECK(worst_h <= bound_lasso_hess);
  };

  check(crit_free, "free_none", le::marginal_kink_correction::none, 63.76675205, 5e-8, true);
  check(crit_free, "free_cubic", le::marginal_kink_correction::cubic, 64.016745, 5e-4, true);
  check(crit_held, "held_none", le::marginal_kink_correction::none, 63.14332886, 5e-8, false);
  check(crit_held, "held_cubic", le::marginal_kink_correction::cubic, 63.32501253, 5e-8, false);

  auto time_median_ms = [&](le::laplace_marginal_criterion<bc_distribs>& crit) {
    crit.set_kink_correction(le::marginal_kink_correction::cubic);
    std::vector<double> ms(5);
    lo::optimizer_vector g("g", 1);
    for (int i = 0; i < 5; ++i) {
      crit.value(vec({tau0 + 0.01}));
      const auto t0 = std::chrono::steady_clock::now();
      const double v = crit.value_gradient(vec({tau0}), g);
      const auto t1 = std::chrono::steady_clock::now();
      REQUIRE(std::isfinite(v));
      ms[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(ms.begin(), ms.end());
    return ms[2];
  };
  std::printf("MEASURE lasso_time_free_ms %.3f\n", time_median_ms(crit_free));
  std::printf("MEASURE lasso_time_held_ms %.3f\n", time_median_ms(crit_held));
}

TEST_CASE("engine box_cox response: the criterion is continuous across S = 0") {
  const le::row_model_spec spec = bcg_spec(120, 12);
  const le::row_model m = le::build_row_model(spec, 2);

  std::vector<double> x0(m.n_coordinates(), 0.0);
  x0[0] = 0.6;
  x0[1] = 0.35;
  x0[2] = -0.9;
  x0[3] = 0.3;

  const double tau0 = std::log(0.2);
  const std::vector<le::penalty_term> pen = {
      group_gaussian_prior(spec, 0, 0, std::exp(tau0)),
      univariate_prior(ld::laplace1_distrib{}, 1, 1, 1, {-1}, {1.0 / 250.0}),
      univariate_prior(ld::gaussian1_distrib{}, 3, 1, 1, {1}, {1.0}),
  };
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}, {log_link()}};
  le::laplace_marginal_criterion<bc_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
  REQUIRE(crit.n_outer() == 2);

  auto side = [&](double r) {
    crit.value(vec({tau0, r + 0.5}));
    const long p0 = crit.counts().kink_indefinite_points;
    const double v = crit.value(vec({tau0, r}));
    REQUIRE(std::isfinite(v));
    return crit.counts().kink_indefinite_points > p0;
  };

  crit.set_kink_correction(le::marginal_kink_correction::none);
  CHECK(side(-4.10) == false);
  CHECK(side(-3.95) == true);

  double lo_r = -4.10, hi_r = -3.95;
  // to 9e-9: within about 1e-13 of S = 0 the criterion is a difference of terms that go to infinity, and rounding decides it
  for (int it = 0; it < 24; ++it) {
    const double mid = 0.5 * (lo_r + hi_r);
    if (side(mid)) hi_r = mid;
    else lo_r = mid;
  }
  const double r_star = 0.5 * (lo_r + hi_r);
  MESSAGE("r_star = ", r_star);

  const std::pair<const char*, le::marginal_kink_correction> corrs[2] = {
      {"none", le::marginal_kink_correction::none},
      {"cubic", le::marginal_kink_correction::cubic},
  };
  const std::pair<const char*, double> ds[2] = {
      {"1e-3", 1e-3},
      {"1e-4", 1e-4},
  };
  for (const auto& [cname, corr] : corrs) {
    INFO(cname);
    crit.set_kink_correction(corr);
    double jump_v[2] = {}, jump_g[2] = {};
    for (int k = 0; k < 2; ++k) {
      const char* dname = ds[k].first;
      const double d = ds[k].second;
      CHECK_FALSE(side(r_star - d));
      CHECK(side(r_star + d));
      lo::optimizer_vector g_lo("g_lo", 2), g_hi("g_hi", 2);
      const double v_lo = crit.value_gradient(vec({tau0, r_star - d}), g_lo);
      const double v_hi = crit.value_gradient(vec({tau0, r_star + d}), g_hi);
      REQUIRE(std::isfinite(v_lo));
      REQUIRE(std::isfinite(v_hi));
      jump_v[k] = std::abs(v_hi - v_lo);
      jump_g[k] = std::max(std::abs(g_hi(0) - g_lo(0)), std::abs(g_hi(1) - g_lo(1)));
      std::printf("MEASURE continuity_%s_v_%s %.3e\n", cname, dname, jump_v[k]);
      std::printf("MEASURE continuity_%s_g_%s %.3e\n", cname, dname, jump_g[k]);
    }
    CHECK(jump_v[1] <= jump_v[0] / 5.0);
    CHECK(jump_g[1] <= jump_g[0] / 5.0);
    CHECK(jump_v[1] <= 1e-3);
  }

  auto check_fd = [&](const char* tag, const std::vector<double>& u0) {
    INFO(tag);
    const int A = 2;
    le::laplace_marginal_criterion<bc_distribs> c0(m, pen, hyper, {}, {}, x0, tight());
    c0.set_kink_correction(le::marginal_kink_correction::cubic);
    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    const double v0 = c0.value_gradient_curvature(vec(u0), g, H);
    REQUIRE(std::isfinite(v0));
    std::vector<double> g0(A), H0(A * A);
    for (int a = 0; a < A; ++a) {
      g0[a] = g(a);
      for (int b = 0; b < A; ++b) H0[a * A + b] = H(a, b);
    }
    const std::vector<double> xhat0 = c0.inner_point();

    const double h = 1e-5;
    std::vector<double> fd_g(A, 0.0), fd_H(A * A, 0.0);
    for (int a = 0; a < A; ++a) {
      std::vector<double> up = u0, um = u0;
      up[a] += h;
      um[a] -= h;
      le::laplace_marginal_criterion<bc_distribs> cp(m, pen, hyper, {}, {}, xhat0, tight());
      le::laplace_marginal_criterion<bc_distribs> cm(m, pen, hyper, {}, {}, xhat0, tight());
      cp.set_kink_correction(le::marginal_kink_correction::cubic);
      cm.set_kink_correction(le::marginal_kink_correction::cubic);
      lo::optimizer_vector gp("gp", A), gm("gm", A);
      const double vp = cp.value_gradient(vec(up), gp);
      const double vm = cm.value_gradient(vec(um), gm);
      REQUIRE(std::isfinite(vp));
      REQUIRE(std::isfinite(vm));
      fd_g[a] = (vp - vm) / (2.0 * h);
      for (int b = 0; b < A; ++b) fd_H[a * A + b] = (gp(b) - gm(b)) / (2.0 * h);
    }

    const double err_g = relative_error(g0, fd_g);
    const double err_H = relative_error(H0, fd_H);
    std::printf("MEASURE continuity_grad_%s %.3e\n", tag, err_g);
    std::printf("MEASURE continuity_hess_%s %.3e\n", tag, err_H);
    CHECK(err_g <= bound_lasso_grad);
    CHECK(err_H <= bound_lasso_hess);
  };

  check_fd("ii", {tau0, -3.0});
  check_fd("vb", {tau0, -4.5});
}

TEST_CASE("engine box_cox response: refusals") {
  const bc_data data = make_bc_data(30);
  const le::row_model_spec spec = bc_spec(data, true);
  const le::row_model m = le::build_row_model(spec, 2);
  const auto xd = device_point({0.6, 0.35, -0.9, 0.3});
  le::row_assembly out;

  // Expected information is refused on a transformed response.
  CHECK_THROWS_WITH_AS(le::assemble_row_model<bc_distribs>(m, xd, le::row_quantity::expected_information, out),
                       doctest::Contains("expected information with a transformed response"), std::invalid_argument);

  {
    const le::row_model_spec s_bcg = bcg_spec(120, 12);
    const le::row_model m_bcg = le::build_row_model(s_bcg, 2);
    std::vector<double> x0(m_bcg.n_coordinates(), 0.0);
    x0[0] = 0.6;
    x0[1] = 0.35;
    x0[2] = -0.9;
    x0[3] = 0.3;
    const double tau0 = std::log(0.2);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s_bcg, 0, 0, std::exp(tau0))};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    le::laplace_marginal_criterion<bc_distribs> crit(m_bcg, pen, hyper, {}, {}, x0, tight());
    crit.set_determinant_information(le::marginal_determinant_information::expected);
    lo::optimizer_vector g("g", 1);
    CHECK_THROWS_WITH_AS(crit.value_gradient(vec({tau0}), g),
                         doctest::Contains("expected information with a transformed response"), std::invalid_argument);
  }

  // Plain distrib_list refuses a response model.
  CHECK_THROWS_WITH_AS(le::assemble_row_model<plain_distribs>(m, xd, le::row_quantity::value, out),
                       doctest::Contains("response_distrib_list"), std::invalid_argument);

  // Discrete distrib in response_distrib_list refuses a response model.
  {
    le::row_model_spec sp = spec;
    sp.param_value = {0};
    const le::row_model mp = le::build_row_model(sp, 1);
    CHECK_THROWS_WITH_AS(le::assemble_row_model<poisson_resp_distribs>(mp, xd, le::row_quantity::value, out),
                         doctest::Contains("continuous distrib"), std::invalid_argument);
  }

  // Non-positive value in the Box-Cox data column.
  {
    le::row_model_spec sb = spec;
    sb.data_column[0][5] = 0.0;
    CHECK_THROWS_WITH_AS(le::build_row_model(sb, 2), doctest::Contains("not > 0"), std::invalid_argument);
  }

  // Response through a node combined with a smooth_of_value node.
  {
    le::row_model_spec ss = spec;
    ss.n_global = 4 + 4;
    ss.smooths.resize(1);
    ss.smooths[0].coefficient_first = 4;
    ss.smooths[0].basis = le::smooth_basis_kind::legendre;
    ss.smooths[0].legendre = lb::make_legendre_basis(-2.0, 2.0, 3);
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = 0;
    ss.nodes.push_back(sm);
    CHECK_THROWS_WITH_AS(le::build_row_model(ss, 2), doctest::Contains("smooth_of_value node is not in this version"),
                         std::invalid_argument);
  }

  // response_value naming a linear predictor.
  {
    le::row_model_spec sr = spec;
    sr.response_value = 1;
    CHECK_THROWS_WITH_AS(le::build_row_model(sr, 2), doctest::Contains("must name a node's output"),
                         std::invalid_argument);
  }

  // contribution_value set without response_value.
  {
    le::row_model_spec sc = spec;
    sc.response_value = -1;
    sc.contribution_value = 5;
    CHECK_THROWS_WITH_AS(le::build_row_model(sc, 2), doctest::Contains("contribution_value must name"),
                         std::invalid_argument);
  }

  // row_model_start_value refuses a response model.
  CHECK_THROWS_WITH_AS(le::row_model_start_value<bc_distribs>(m), doctest::Contains("response comes through a node"),
                       std::invalid_argument);

  // n_inputs(), has_response, and has_contribution with and without contribution_value.
  CHECK(m.view.has_response);
  CHECK(m.view.has_contribution);
  CHECK(m.view.n_inputs() == 3);

  const le::row_model m_noc = le::build_row_model(bc_spec(data, false), 2);
  CHECK(m_noc.view.has_response);
  CHECK_FALSE(m_noc.view.has_contribution);
  CHECK(m_noc.view.n_inputs() == 3);
}

TEST_CASE("engine box_cox response: without the contribution") {
  const bc_data data = make_bc_data(30);
  const le::row_model m_with = le::build_row_model(bc_spec(data, true), 2);
  const le::row_model m_without = le::build_row_model(bc_spec(data, false), 2);

  const std::vector<double> pt = {0.6, 0.35, -0.9, 0.3};
  const double lam = pt[3];
  const auto xd = device_point(pt);

  le::row_assembly a_with, a_without;
  le::assemble_row_model<bc_distribs>(m_with, xd, le::row_quantity::gradient, a_with);
  le::assemble_row_model<bc_distribs>(m_without, xd, le::row_quantity::gradient, a_without);

  double sum_log_y = 0.0;
  for (double yi : data.y) sum_log_y += std::log(yi);
  const double expected_val_diff = (lam - 1.0) * sum_log_y;
  const double expected_grad_diff = sum_log_y;

  const double got_val_diff = a_without.value - a_with.value;
  const double got_grad_diff = a_without.gradient[3] - a_with.gradient[3];

  const double err_val = relative_error_scalar(got_val_diff, expected_val_diff);
  const double err_grad = relative_error_scalar(got_grad_diff, expected_grad_diff);
  std::printf("MEASURE no_contrib_value %.3e\n", err_val);
  std::printf("MEASURE no_contrib_grad_l0 %.3e\n", err_grad);
  CHECK(err_val <= 6.3e-16);  // measured 4.19e-16
  CHECK(err_grad <= 6.3e-16);  // measured 2.94e-16
}

}  // namespace box_cox_response_test
