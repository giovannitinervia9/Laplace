// Tests of the Laplace marginal criterion, its gradient, Hessian, and marginal fit with formula
// nodes against the built-in logistic_curve and link nodes, plus Richardson central differences.

#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"
#include "formula_models.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace formula_node_criterion_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
using namespace engine_test;
using namespace formula_node_test;

constexpr double bound_vgc = 1e-14;  // worst 1.2e-16 (gcc)
constexpr double bound_fit = 1e-12;  // worst 1.9e-14, the optimum (gcc)
constexpr double bound_fd = 5e-11;   // worst 1.1e-11 (gcc)

namespace {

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

}  // namespace

TEST_CASE("engine formula node: criterion, gradient, Hessian and fit") {
  constexpr int G = 12;
  const le::row_model_spec s0 = gamma_spec(300, G, 12u);
  const le::row_model_spec s1 = formula_twin(s0);
  const le::row_model m0 = le::build_row_model(s0, 2, 7);
  const le::row_model m1 = le::build_row_model(s1, 2, 7);

  std::vector<le::penalty_term> pen0 = {group_gaussian_prior(s0, 0, 0, 0.5)};
  pen0[0].theta_source = {0};
  std::vector<le::penalty_term> pen1 = {group_gaussian_prior(s1, 0, 0, 0.5)};
  pen1[0].theta_source = {0};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  const std::vector<int> outer_coords = {3};  // coefficient of log phi

  std::vector<double> x0(static_cast<std::size_t>(4 + G), 0.0);
  x0[0] = 3.0;
  x0[1] = 5.0;
  x0[2] = std::log(1.5);
  x0[3] = -2.0;

  const std::vector<double> u0 = {std::log(0.5), -1.8};
  const int A = static_cast<int>(u0.size());

  const std::pair<const char*, le::marginal_determinant_information> infos[] = {
      {"observed", le::marginal_determinant_information::observed},
      {"expected", le::marginal_determinant_information::expected},
  };

  for (const auto& [tag, info] : infos) {
    // 1. Value, gradient, and Hessian comparison at u0.
    le::laplace_marginal_criterion<engine_distribs> c0(m0, pen0, hyper, outer_coords, {}, x0, tight());
    le::laplace_marginal_criterion<engine_distribs> c1(m1, pen1, hyper, outer_coords, {}, x0, tight());
    c0.set_determinant_information(info);
    c1.set_determinant_information(info);

    lo::optimizer_vector g0("g0", A), g1("g1", A);
    lo::dense_curvature_matrix H0("H0", A, A), H1("H1", A, A);
    const double v0 = c0.value_gradient_curvature(vec(u0), g0, H0);
    const double v1 = c1.value_gradient_curvature(vec(u0), g1, H1);
    REQUIRE(std::isfinite(v0));
    REQUIRE(std::isfinite(v1));

    std::vector<double> gv0(A), gv1(A), hv0(A * A), hv1(A * A);
    for (int a = 0; a < A; ++a) {
      gv0[a] = g0(a);
      gv1[a] = g1(a);
      for (int b = 0; b < A; ++b) {
        hv0[a * A + b] = H0(a, b);
        hv1[a * A + b] = H1(a, b);
      }
    }

    const double err_v = relative_diff({v1}, {v0});
    const double err_g = relative_diff(gv1, gv0);
    const double err_h = relative_diff(hv1, hv0);
    std::printf("MEASURE criterion_%s value %.3e\n", tag, err_v);
    std::printf("MEASURE criterion_%s grad %.3e\n", tag, err_g);
    std::printf("MEASURE criterion_%s hess %.3e\n", tag, err_h);
    INFO(std::string(tag));
    CHECK(err_v <= bound_vgc);
    CHECK(err_g <= bound_vgc);
    CHECK(err_h <= bound_vgc);

    // 2. Richardson central differences of the twin's criterion value against its gradient.
    const std::vector<double> xhat1 = c1.inner_point();
    std::vector<double> fd_g(A, 0.0);
    constexpr double h = 1e-4;
    for (int a = 0; a < A; ++a) {
      double cd[2] = {0.0, 0.0};
      for (int r = 0; r < 2; ++r) {
        const double step = static_cast<double>(r + 1) * h;
        std::vector<double> up = u0;
        std::vector<double> um = u0;
        up[a] += step;
        um[a] -= step;
        le::laplace_marginal_criterion<engine_distribs> cp(m1, pen1, hyper, outer_coords, {}, xhat1, tight());
        le::laplace_marginal_criterion<engine_distribs> cm(m1, pen1, hyper, outer_coords, {}, xhat1, tight());
        cp.set_determinant_information(info);
        cm.set_determinant_information(info);
        const double vp = cp.value(vec(up));
        const double vm = cm.value(vec(um));
        REQUIRE(std::isfinite(vp));
        REQUIRE(std::isfinite(vm));
        cd[r] = (vp - vm) / (2.0 * step);
      }
      fd_g[a] = (4.0 * cd[0] - cd[1]) / 3.0;
    }
    const double err_fd = relative_diff(gv1, fd_g);
    std::printf("MEASURE criterion_%s fd_grad %.3e\n", tag, err_fd);
    CHECK(err_fd <= bound_fd);

    // 3. Complete marginal fit of both models from the same start.
    lo::newton_optimizer<> outer;
    outer.stop_rule.tolerance = 1e-12;
    le::laplace_marginal_criterion<engine_distribs> cf0(m0, pen0, hyper, outer_coords, {}, x0, tight());
    le::laplace_marginal_criterion<engine_distribs> cf1(m1, pen1, hyper, outer_coords, {}, x0, tight());
    cf0.set_determinant_information(info);
    cf1.set_determinant_information(info);
    const le::marginal_fit_report r0 = le::fit_marginal(cf0, vec(u0), outer);
    const le::marginal_fit_report r1 = le::fit_marginal(cf1, vec(u0), outer);
    CHECK(lo::optimizer_succeeded(r0.optimizer.status));
    CHECK(lo::optimizer_succeeded(r1.optimizer.status));

    std::vector<double> opt0(A), opt1(A);
    for (int a = 0; a < A; ++a) {
      opt0[a] = r0.optimizer.point(a);
      opt1[a] = r1.optimizer.point(a);
    }
    const double err_opt = relative_diff(opt1, opt0);
    const double err_crit = relative_diff({r1.optimizer.value}, {r0.optimizer.value});
    std::printf("MEASURE fit_%s opt %.3e\n", tag, err_opt);
    std::printf("MEASURE fit_%s crit %.3e\n", tag, err_crit);
    CHECK(err_opt <= bound_fit);
    CHECK(err_crit <= bound_fit);
  }
}

}  // namespace formula_node_criterion_test
