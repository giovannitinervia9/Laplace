// The Laplace marginal criterion of models with several smooth_of_value nodes: its gradient and Hessian against central
// differences of the value and of the gradient, with the observed and the expected information in the determinant.
#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>

#include "multi_smooth_models.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace multi_smooth_criterion_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
using namespace engine_test;
using multi_smooth_test::make_model;
using multi_smooth_test::smooth_dimension;

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

void check_criterion(const char* name, le::marginal_determinant_information info) {
  const bool observed = info == le::marginal_determinant_information::observed;
  INFO(name, observed ? " observed" : " expected");
  const auto mm = make_model(name, 300, 8, 21u);
  const le::row_model m = le::build_row_model(mm.spec, static_cast<int>(mm.spec.param_value.size()));
  const int S = static_cast<int>(mm.spec.smooths.size()), A = 1 + S, J = smooth_dimension;
  // group effects N(0, tau^2); each smooth has the prior exp(rho) (D'D + 0.05 I), D the second differences
  std::vector<double> P(J * J, 0.0);
  for (int j = 0; j < J; ++j) P[j + J * j] = 0.05;
  for (int j = 0; j + 2 < J; ++j) {
    const double d[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) P[(j + a) + J * (j + b)] += d[a] * d[b];
  }
  std::vector<double> u0 = {-1.0};
  std::vector<le::penalty_term> pen = {group_gaussian_prior(mm.spec, 0, 0, std::exp(u0[0]))};
  std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  for (int s = 0; s < S; ++s) {
    u0.push_back(0.5 + 0.4 * s);
    pen.push_back(smooth_prior(mm.spec.smooths[s].coefficient_first, J, P, 1 + s, u0.back()));
    hyper.push_back({});
  }
  // the scale of each argument is the smooth's: the coefficients of x and w_r are held at 1
  std::vector<int> fixed = {0};
  for (int r = 1; r < mm.spec.n_predictors; ++r) fixed.push_back(2 * r - 1);
  std::vector<double> x0(m.n_coordinates(), 0.0);
  std::copy(mm.x0.begin(), mm.x0.end(), x0.begin());
  lo::newton_optimizer<> tight;
  tight.stop_rule.tolerance = 1e-15;
  using criterion = le::laplace_marginal_criterion<engine_smooth_distribs>;
  criterion crit(m, pen, hyper, {}, fixed, x0, tight);
  crit.set_determinant_information(info);
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  REQUIRE(std::isfinite(crit.value_gradient_curvature(vec(u0), g, H)));
  const std::vector<double> xhat = crit.inner_point();
  const double h = 1e-5;
  double g_err = 0.0, g_scale = 1.0, h_err = 0.0, h_scale = 1.0;
  for (int a = 0; a < A; ++a) {
    lo::optimizer_vector gs[2] = {lo::optimizer_vector("gp", A), lo::optimizer_vector("gm", A)};
    double v[2];
    for (int q = 0; q < 2; ++q) {
      auto u = u0;
      u[a] += q == 0 ? h : -h;
      criterion c(m, pen, hyper, {}, fixed, xhat, tight);
      c.set_determinant_information(info);
      v[q] = c.value_gradient(vec(u), gs[q]);
      REQUIRE(std::isfinite(v[q]));
    }
    g_err = std::max(g_err, std::abs((v[0] - v[1]) / (2.0 * h) - g(a))), g_scale = std::max(g_scale, std::abs(g(a)));
    for (int b = 0; b < A; ++b) {
      h_err = std::max(h_err, std::abs((gs[0](b) - gs[1](b)) / (2.0 * h) - H(a, b)));
      h_scale = std::max(h_scale, std::abs(H(a, b)));
    }
  }
  MESSAGE(std::string(name), observed ? " observed" : " expected", ": gradient error ", g_err / g_scale,
          ", Hessian error ", h_err / h_scale);
  CHECK(g_err <= 5e-9 * g_scale);
  CHECK(h_err <= 2e-9 * h_scale);
}

}  // namespace multi_smooth_criterion_test

using namespace multi_smooth_criterion_test;

TEST_CASE("engine several smooths: the criterion against differences") {
  for (const char* name : {"two", "nested", "three"}) {
    check_criterion(name, le::marginal_determinant_information::observed);
    check_criterion(name, le::marginal_determinant_information::expected);
  }
}
