// Tests of a response through a pointwise node using the Yeo-Johnson transform
// (row_model.hpp, row_kernels.hpp, marginal_criterion.hpp):
//   - the Laplace marginal criterion's gradient and Hessian against central differences
//     with lambda as an inner coordinate and as an outer coordinate;
//   - equality with Box-Cox on 1 + y for a positive response column;
//   - mirroring symmetry between (y, lambda) and (-y, 2 - lambda) with negated mean.
// Host code: every kernel is launched by the library's host functions.

#include <doctest/doctest.h>

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace yeo_johnson_response_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using mem = le::row_model_view::mem;
using namespace engine_test;

using yj_distribs = le::response_distrib_list<ld::gaussian1_distrib>;

constexpr double bound_fd_grad = 2.2e-10;  // measured 1.47e-10, gcc 1 and 4 threads
constexpr double bound_fd_hess = 5.4e-11;  // measured 3.54e-11
constexpr double bound_identity = 5.1e-16;  // measured 3.36e-16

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

struct yj_data {
  std::vector<double> x;
  std::vector<double> y;
};

yj_data make_yj_data(int n) {
  yj_data d;
  d.x.resize(n);
  d.y.resize(n);
  for (int i = 0; i < n; ++i) {
    d.x[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    d.y[i] = 0.6 * d.x[i] + 0.8 * std::sin(3.0 * static_cast<double>(i) + 1.0);
  }
  return d;
}

le::pointwise_node yj_node(int input, int col) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::yeo_johnson_of_data;
  nd.input[0] = input;
  nd.data_column = col;
  return nd;
}

le::pointwise_node yj_jacobian_node(int input, int col) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::yeo_johnson_log_jacobian;
  nd.input[0] = input;
  nd.data_column = col;
  return nd;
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

le::row_model_spec yj_spec(const yj_data& d) {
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
  s.nodes = {link_node(1), yj_node(2, 0), yj_jacobian_node(2, 0)};
  s.param_value = {0, 3};
  s.response_value = 4;
  s.contribution_value = 5;
  return s;
}

le::row_model_spec bc_spec(const yj_data& d) {
  le::row_model_spec s = yj_spec(d);
  s.nodes = {link_node(1), box_cox_node(2, 0), box_cox_jacobian_node(2, 0)};
  return s;
}

le::row_model_spec yjg_spec(int n = 120, int G = 12) {
  const yj_data d = make_yj_data(n);
  le::row_model_spec s = yj_spec(d);
  s.n_groups = G;
  s.group_width = 1;
  s.group.resize(n);
  for (int i = 0; i < n; ++i) s.group[i] = i % G;
  const std::vector<double> one(n, 1.0);
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  return s;
}

Kokkos::View<const double*, mem> device_point(const std::vector<double>& x) {
  Kokkos::View<double*, Kokkos::HostSpace> h("yj_x_host", x.size());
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

TEST_CASE("engine yeo_johnson response: the criterion against differences") {
  const le::row_model_spec spec = yjg_spec(120, 12);
  const le::row_model m = le::build_row_model(spec, 2);

  std::vector<double> x0(m.n_coordinates(), 0.0);
  x0[0] = 0.0;
  x0[1] = 0.6;
  x0[2] = -0.5;
  x0[3] = 0.5;

  const double tau0 = std::log(0.2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(spec, 0, 0, std::exp(tau0))};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  auto check_case = [&](const std::string& tag, const std::vector<int>& outer_coords, const std::vector<double>& u0) {
    INFO(tag);
    const int A = static_cast<int>(u0.size());
    le::laplace_marginal_criterion<yj_distribs> crit(m, pen, hyper, outer_coords, {}, x0, tight());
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
      le::laplace_marginal_criterion<yj_distribs> cp(m, pen, hyper, outer_coords, {}, xhat0, tight());
      le::laplace_marginal_criterion<yj_distribs> cm(m, pen, hyper, outer_coords, {}, xhat0, tight());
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
    std::printf("MEASURE yj_criterion_%s_grad %.3e\n", tag.c_str(), err_g);
    std::printf("MEASURE yj_criterion_%s_hess %.3e\n", tag.c_str(), err_H);
    CHECK(err_g <= bound_fd_grad);
    CHECK(err_H <= bound_fd_hess);
  };

  check_case("inner_lambda", {}, {tau0});
  check_case("outer_lambda", {3}, {tau0, 0.5});
}

TEST_CASE("engine yeo_johnson response: a positive column is Box-Cox of one more than it") {
  constexpr int n = 30;
  yj_data d_pos, d_shifted;
  d_pos.x.resize(n);
  d_pos.y.resize(n);
  d_shifted.x.resize(n);
  d_shifted.y.resize(n);
  for (int i = 0; i < n; ++i) {
    const double xi = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    const double yi = std::exp(0.4 + 0.3 * xi + 0.25 * std::sin(3.0 * static_cast<double>(i) + 1.0));
    d_pos.x[i] = xi;
    d_pos.y[i] = yi;
    d_shifted.x[i] = xi;
    d_shifted.y[i] = 1.0 + yi;
  }

  const le::row_model m_yj = le::build_row_model(yj_spec(d_pos), 2);
  const le::row_model m_bc = le::build_row_model(bc_spec(d_shifted), 2);

  for (const double lam : {0.3, 1e-7, 1.7}) {
    const auto xd = device_point({0.6, 0.35, -0.9, lam});
    le::row_assembly a_yj, a_bc;
    le::assemble_row_model<yj_distribs>(m_yj, xd, le::row_quantity::observed_information, a_yj);
    le::assemble_row_model<yj_distribs>(m_bc, xd, le::row_quantity::observed_information, a_bc);
    const double err = std::max({relative_error_scalar(a_yj.value, a_bc.value), relative_error(a_yj.gradient, a_bc.gradient),
                                 relative_error(a_yj.information, a_bc.information)});
    std::printf("MEASURE yj_positive %.3e\n", err);
    CHECK(err <= bound_identity);
  }
}

TEST_CASE("engine yeo_johnson response: the signs of the response and the exponent mirrored") {
  const yj_data d = make_yj_data(120);
  yj_data d_neg = d;
  for (double& yi : d_neg.y) yi = -yi;

  const le::row_model m = le::build_row_model(yj_spec(d), 2);
  const le::row_model m_neg = le::build_row_model(yj_spec(d_neg), 2);

  for (const double lam : {-0.4, 0.0, 0.5, 1.3, 2.0}) {
    const auto x1 = device_point({0.6, 0.35, -0.9, lam});
    const auto x2 = device_point({-0.6, -0.35, -0.9, 2.0 - lam});
    le::row_assembly a1, a2;
    le::assemble_row_model<yj_distribs>(m, x1, le::row_quantity::value, a1);
    le::assemble_row_model<yj_distribs>(m_neg, x2, le::row_quantity::value, a2);
    const double err = relative_error_scalar(a1.value, a2.value);
    std::printf("MEASURE yj_mirrored %.3e\n", err);
    CHECK(err <= bound_identity);
  }
}

}  // namespace yeo_johnson_response_test
