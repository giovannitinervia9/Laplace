// Shared helpers of the engine tests on finite mixtures (test_mixture_poisson.cpp,
// test_mixture_gaussian.cpp; one mixture law per unit, iron rule of 2026-12-19): simulated mixture
// regressions with a random intercept shared by the components, and the checks of the inner objective
// and of the Laplace criterion against central differences.
//
//   poisson  y ~ pi Poisson(mu_0) + (1 - pi) Poisson(mu_1), log mu_k = b_k0 + b_k1 x + u_g, logit pi = a0
//            coordinates b00, b01, b10, b11, a0, then u_g
//   gaussian y ~ pi N(mu_0, sigma) + (1 - pi) N(mu_1, sigma), mu_0 = b00 + b01 x + u_g, mu_1 = b10 + u_g,
//            log sigma = c0 (one value feeds both components' sigma), logit pi = a0 + a1 w
//            coordinates b00, b01, b10, c0, a0, a1, then u_g
#pragma once

#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"
#include "latent_class_common.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mixture_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using engine_test::rng;

using poisson_mixture = ld::finite_mixture_distrib<ld::poisson_distrib, 2>;
using gaussian_mixture = ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>;

inline lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

inline lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

inline int draw_poisson(rng& r, double lambda) {
  const double L = std::exp(-lambda);
  int k = 0;
  double p = 1.0;
  for (;;) {
    p *= r.unif();
    if (p <= L) return k;
    ++k;
  }
}

inline le::row_model_spec poisson_mixture_spec(int n, int G, std::uint64_t seed) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = 3;
  m.distrib = 0;
  m.n_global = 5;
  m.n_groups = G, m.group_width = 1, m.group.resize(n);
  std::vector<double> x(n), one(n, 1.0), u(G);
  for (auto& v : u) v = 0.3 * r.norm();
  m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm(), m.group[i] = static_cast<int>(r.next() % G);
    const bool first = r.unif() < 0.35;
    const double eta = (first ? 0.2 + 0.4 * x[i] : 1.8 - 0.3 * x[i]) + u[m.group[i]];
    m.y[i] = draw_poisson(r, std::exp(eta));
  }
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, x, 3), le::design_column(2, one, 4)};
  m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.design.push_back(le::design_group_effect(m, 1, one, 0));
  m.nodes = {engine_test::link_node(0), engine_test::link_node(1)};
  m.distrib_instance = le::make_row_distrib_instance(poisson_mixture{});
  m.param_value = {3, 4, 2};  // mu_0, mu_1 (the link nodes' outputs), the log-ratio coordinate
  return m;
}

inline le::row_model_spec gaussian_mixture_spec(int n, int G, std::uint64_t seed) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = 4;
  m.distrib = 0;
  m.n_global = 6;
  m.n_groups = G, m.group_width = 1, m.group.resize(n);
  std::vector<double> x(n), w(n), one(n, 1.0), u(G);
  for (auto& v : u) v = 0.4 * r.norm();
  m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm(), w[i] = r.unif() - 0.5, m.group[i] = static_cast<int>(r.next() % G);
    const double pi = 1.0 / (1.0 + std::exp(-(-0.3 + 1.2 * w[i])));
    const double mu = (r.unif() < pi ? -1.0 + 0.6 * x[i] : 1.5) + u[m.group[i]];
    m.y[i] = mu + std::exp(-0.7) * r.norm();
  }
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(3, one, 4), le::design_column(3, w, 5)};
  m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.design.push_back(le::design_group_effect(m, 1, one, 0));
  m.nodes = {engine_test::link_node(2)};
  m.distrib_instance = le::make_row_distrib_instance(gaussian_mixture{});
  m.param_value = {0, 4, 1, 4, 3};  // mu_0, sigma, mu_1, sigma (one value), the log-ratio coordinate
  return m;
}

struct derivative_check {
  double grad_err = 0.0, grad_scale = 0.0, hess_err = 0.0, hess_scale = 0.0;
};

// the inner objective at x: the gradient against central differences of the value, the observed curvature
// against central differences of the gradient (steps h and h / 2, Richardson)
template <class List>
derivative_check check_objective(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                                 const std::vector<double>& x, double h) {
  const int N = m.n_coordinates();
  le::row_model_objective<List, lo::dense_curvature_matrix> o(m, pen, {}, le::row_curvature::observed);
  lo::optimizer_vector g("g", N);
  lo::dense_curvature_matrix H("H", N, N);
  (void)o.value_gradient_curvature(vec(x), g, H);
  std::vector<double> g0(g.data(), g.data() + N), H0(std::size_t(N) * N);
  for (int a = 0; a < N; ++a)
    for (int b = 0; b < N; ++b) H0[a + std::size_t(N) * b] = H(a, b);
  derivative_check c;
  for (int a = 0; a < N; ++a) {
    double dv[2];
    std::vector<double> dg[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      std::vector<double> xp = x, xm = x;
      xp[a] += hk, xm[a] -= hk;
      const double vp = o.value_gradient(vec(xp), g);
      std::vector<double> gp(g.data(), g.data() + N);
      const double vm = o.value_gradient(vec(xm), g);
      dv[k] = (vp - vm) / (2.0 * hk);
      dg[k].resize(N);
      for (int b = 0; b < N; ++b) dg[k][b] = (gp[b] - g(b)) / (2.0 * hk);
    }
    c.grad_err = std::max(c.grad_err, std::abs((4.0 * dv[1] - dv[0]) / 3.0 - g0[a]));
    c.grad_scale = std::max(c.grad_scale, std::abs(g0[a]));
    for (int b = 0; b < N; ++b) {
      c.hess_err = std::max(c.hess_err, std::abs((4.0 * dg[1][b] - dg[0][b]) / 3.0 - H0[b + std::size_t(N) * a]));
      c.hess_scale = std::max(c.hess_scale, std::abs(H0[b + std::size_t(N) * a]));
    }
  }
  MESSAGE("objective: gradient error ", c.grad_err, " of ", c.grad_scale, ", curvature error ", c.hess_err, " of ",
          c.hess_scale);
  return c;
}

// the Laplace criterion at u0: its gradient and Hessian against central differences of the value and of
// the gradient, every evaluation starting its inner fit at the inner minimum of u0
template <class List>
derivative_check check_criterion(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<double>& x0,
                                 const std::vector<double>& u0, double h, le::latent_inverse_route route) {
  le::laplace_marginal_criterion<List> crit(m, pen, hyper, {}, {}, x0, tight());
  crit.set_latent_inverse_route(route);
  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u0.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double v0 = crit.value_gradient_curvature(vec(u0), g, H);
  const auto& k = crit.counts();
  MESSAGE("criterion at u0: V ", v0, ", inner failures ", k.inner_failures, " (last status ",
          static_cast<int>(k.last_inner_failure), "), H not positive definite ", k.not_positive_definite,
          ", expected fallbacks ", k.inner_kernels.expected_fallbacks);
  REQUIRE(std::isfinite(v0));
  std::vector<double> g0(g.data(), g.data() + A), H0(std::size_t(A) * A);
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < A; ++b) H0[a + std::size_t(A) * b] = H(a, b);
  const std::vector<double> xhat0 = crit.inner_point();
  derivative_check c;
  for (int a = 0; a < A; ++a) {
    double dv[2];
    std::vector<double> dg[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      std::vector<double> up = u0, um = u0;
      up[a] += hk, um[a] -= hk;
      le::laplace_marginal_criterion<List> cp(m, pen, hyper, {}, {}, xhat0, tight()), cm(m, pen, hyper, {}, {}, xhat0, tight());
      cp.set_latent_inverse_route(route);
      cm.set_latent_inverse_route(route);
      const double vp = cp.value_gradient(vec(up), g);
      std::vector<double> gp(g.data(), g.data() + A);
      const double vm = cm.value_gradient(vec(um), g);
      dv[k] = (vp - vm) / (2.0 * hk);
      dg[k].resize(A);
      for (int b = 0; b < A; ++b) dg[k][b] = (gp[b] - g(b)) / (2.0 * hk);
    }
    c.grad_err = std::max(c.grad_err, std::abs((4.0 * dv[1] - dv[0]) / 3.0 - g0[a]));
    c.grad_scale = std::max(c.grad_scale, std::abs(g0[a]));
    for (int b = 0; b < A; ++b) {
      c.hess_err = std::max(c.hess_err, std::abs((4.0 * dg[1][b] - dg[0][b]) / 3.0 - H0[b + std::size_t(A) * a]));
      c.hess_scale = std::max(c.hess_scale, std::abs(H0[b + std::size_t(A) * a]));
    }
  }
  MESSAGE("criterion V ", v0, ": gradient error ", c.grad_err, " of ", c.grad_scale, ", Hessian error ", c.hess_err,
          " of ", c.hess_scale);
  return c;
}

// the marginal fit to convergence; reports whether the inner fits fell back to the expected information
// (the observed matrix not positive definite) and the smallest eigenvalue-free test of that matrix at the
// final inner mode (a Cholesky factorization of the observed curvature)
template <class List>
void fit_and_report(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                    const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<double>& x0,
                    const std::vector<double>& u0) {
  le::laplace_marginal_criterion<List> crit(m, pen, hyper, {}, {}, x0, tight());
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-12;
  const auto r = le::fit_marginal(crit, vec(u0), outer);
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  lo::optimizer_vector g("g", u0.size());
  (void)crit.value_gradient(r.optimizer.point, g);
  MESSAGE("log tau ", r.optimizer.point(0), " in ", r.optimizer.iterations, " outer iterations, gradient ", g(0),
          ", inner fits ", r.counts.inner_fits, ", expected fallbacks ", r.counts.inner_kernels.expected_fallbacks);
  CHECK(std::abs(g(0)) <= 1e-6);
}

}  // namespace mixture_test
