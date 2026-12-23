// The gradient and the Hessian of the marginal criterion of a vector-response model with a lasso against central
// differences (as in test_kinked_criterion.cpp), and the model they are taken on: two linear predictors with an
// intercept and two slopes each.
#pragma once

#include "vector_fit_common.hpp"

#include <laplace/distrib/laplace1.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace vector_kinked_test {

using namespace vector_fit_test;

// the coordinates 1, 2, 4, 5 (the slopes) at zero
inline int zero_slopes(const std::vector<double>& x) {
  return (x[1] == 0.0) + (x[2] == 0.0) + (x[4] == 0.0) + (x[5] == 0.0);
}

// the lasso of rate 1 / scale on the slopes, and N(0, s^2) on coordinate `ridge`, s estimated
inline std::vector<le::penalty_term> lasso_and_ridge(double scale, int ridge) {
  return {engine_test::univariate_prior(ld::laplace1_distrib{}, 1, 2, 1, {-1}, {scale}),
          engine_test::univariate_prior(ld::laplace1_distrib{}, 4, 2, 1, {-1}, {scale}),
          engine_test::univariate_prior(ld::gaussian1_distrib{}, ridge, 1, 1, {0}, {1.0})};
}

struct derivative_errors {
  double gradient = 0.0, hessian = 0.0;
  long near = 0;
};

// value_gradient_curvature at u against central differences of the value and of the gradient (step 1e-5), relative to
// max(1, |.|); the near set and the slopes at zero must not change along the differences
template <class Criterion>
derivative_errors check_derivatives(Criterion& c, const std::vector<double>& u) {
  const int A = static_cast<int>(u.size());
  const double h = 1e-5;
  auto bump = u;
  bump[0] += 0.01;
  auto eval = [&](const std::vector<double>& pt, std::vector<double>& grad, long& near, int& zeros) {
    c.value(vec(bump));  // leave the cached point, so that the counts move
    const long near0 = c.counts().kink_coordinates_near;
    lo::optimizer_vector g("g", A);
    const double v = c.value_gradient(vec(pt), g);
    REQUIRE(std::isfinite(v));
    near = c.counts().kink_coordinates_near - near0;
    zeros = zero_slopes(c.inner_point());
    grad.resize(A);
    for (int a = 0; a < A; ++a) grad[a] = g(a);
    return v;
  };
  derivative_errors out;
  std::vector<double> g0;
  int z0 = 0;
  eval(u, g0, out.near, z0);
  c.value(vec(bump));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  REQUIRE(std::isfinite(c.value_gradient_curvature(vec(u), g, H)));
  std::vector<std::vector<double>> fd(A, std::vector<double>(A));
  for (int a = 0; a < A; ++a) {
    auto up = u, dn = u;
    up[a] += h, dn[a] -= h;
    std::vector<double> gp, gm;
    long np = 0, nm = 0;
    int zp = 0, zm = 0;
    const double vp = eval(up, gp, np, zp), vm = eval(dn, gm, nm, zm);
    REQUIRE(np == out.near);
    REQUIRE(nm == out.near);
    REQUIRE(zp == z0);
    REQUIRE(zm == z0);
    const double d = (vp - vm) / (2 * h);
    out.gradient = std::max(out.gradient, std::abs(g0[a] - d) / std::max(1.0, std::abs(d)));
    for (int b = 0; b < A; ++b) fd[a][b] = (gp[b] - gm[b]) / (2 * h);
  }
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < A; ++b) {
      const double d = 0.5 * (fd[a][b] + fd[b][a]);
      out.hessian = std::max(out.hessian, std::abs(H(a, b) - d) / std::max(1.0, std::abs(d)));
    }
  return out;
}

// both integrals of the near law with the cubic correction, which must not vanish
template <class List>
void check_kinked_model(const char* name, const le::row_model& m, const std::vector<le::penalty_term>& pen,
                        const std::vector<double>& x0, const std::vector<double>& u, double bound_gradient,
                        double bound_hessian) {
  le::laplace_marginal_criterion<List> c(m, pen, {le::penalty_hyperparameter{engine_test::log_link()}}, {0}, {}, x0,
                                         tight());
  c.set_kink_orthant_limit(4);
  for (const auto route : {le::marginal_kink_integral::orthant_sum, le::marginal_kink_integral::expectation_propagation}) {
    c.set_kink_integral(route);
    c.set_kink_correction(le::marginal_kink_correction::none);
    const double v0 = c.value(vec(u));
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    const double c3 = c.value(vec(u)) - v0;
    const derivative_errors e = check_derivatives(c, u);
    MESSAGE(std::string(name), ", route ", static_cast<int>(route), ": C3 ", c3, ", near ", e.near, ", gradient error ",
            e.gradient, ", Hessian error ", e.hessian);
    CHECK(std::abs(c3) > 1e-8);
    CHECK(e.near >= 1);
    CHECK(e.gradient <= bound_gradient);
    CHECK(e.hessian <= bound_hessian);
  }
}

}  // namespace vector_kinked_test
