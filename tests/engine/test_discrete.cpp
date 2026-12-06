// The engine on discrete responses (row_kernels.hpp's log-mass branch): Poisson with a log link,
// Bernoulli with a logit link, and the negative binomial negbin2 with its mean and its size theta each
// on a predictor of its own (log links), on simulated data:
//   - the inner objective's gradient and curvature against central differences of the value and of
//     the gradient, at points with zero counts, large counts and both Bernoulli outcomes;
//   - a glm of each fitted by the engine's inner Newton against an independent reference written
//     here: IRLS for Poisson and Bernoulli, and for negbin2 the log-likelihood written with lgamma,
//     whose central differences must vanish at the engine's point;
//   - glmms (a Gaussian prior on a group intercept, its log standard deviation on the criterion):
//     the Laplace criterion's gradient and Hessian against central differences of the value and of
//     the gradient away from the optimum, and a marginal fit to convergence;
//   - a Poisson model with two crossed groupings, and one with a B-spline term under a smoothing
//     prior, through the same criterion checks;
//   - the binomial and the beta-binomial, whose size is a data field fed from a data column
//     (row_model_spec::distrib_data): a binomial glm with unequal sizes against IRLS, the
//     beta-binomial with its dispersion on a predictor against its log-likelihood written with lgamma,
//     both through the objective and glmm checks, with units at y = 0 and y = size;
//   - the log-mass orders 1 to 4 of every distrib here against differences of the order below, at
//     edge units, and the refusal of a model whose data fields do not fit its distrib.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

using discrete_distribs = le::distrib_list<ld::poisson_distrib, ld::bernoulli_distrib, ld::negbin2_distrib,
                                          ld::binomial_distrib, ld::betabinom_distrib>;
enum : int { POISSON = 0, BERNOULLI = 1, NEGBIN2 = 2, BINOMIAL = 3, BETABINOM = 4 };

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

le::pointwise_node node(int input, laplace::bijector::scalar_bijector_map map) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = laplace::bijector::scalar_bijector{map};
  return nd;
}

// Knuth's product of uniforms, for the small means used here
int draw_poisson(rng& r, double lambda) {
  const double L = std::exp(-lambda);
  int k = 0;
  double p = 1.0;
  for (;;) {
    p *= r.unif();
    if (p <= L) return k;
    ++k;
  }
}

// A count or binary response on eta = b0 + b1 x (+ u_g when G > 0); coordinates b0, b1, then u_g.
// Poisson mu = exp(eta), Bernoulli mu = expit(eta).
le::row_model_spec glm_spec(int distrib, int n, int G, std::uint64_t seed) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = 1;
  m.distrib = distrib;
  m.n_global = 2;
  std::vector<double> x(n), one(n, 1.0), u(std::max(G, 1));
  for (auto& v : u) v = 0.5 * r.norm();
  if (G > 0) m.n_groups = G, m.group_width = 1, m.group.resize(n);
  m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm();
    if (G > 0) m.group[i] = static_cast<int>(r.next() % G);
    const double eta = (distrib == POISSON ? 0.3 + 0.6 * x[i] : -0.2 + 0.9 * x[i]) + (G > 0 ? u[m.group[i]] : 0.0);
    m.y[i] = distrib == POISSON ? draw_poisson(r, std::exp(eta)) : (r.unif() < 1.0 / (1.0 + std::exp(-eta)) ? 1.0 : 0.0);
  }
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  if (G > 0) m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.nodes = {node(0, distrib == POISSON ? laplace::bijector::scalar_bijector_map::log : laplace::bijector::scalar_bijector_map::logit)};
  m.param_value = {1};
  return m;
}

// negbin2: mu = exp(b0 + b1 x (+ u_g)), theta = exp(c0 + c1 w); coordinates b0, b1, c0, c1, then u_g.
// y | lambda ~ Poisson(lambda), lambda ~ Gamma(theta, mu / theta).
le::row_model_spec negbin_spec(int n, int G, std::uint64_t seed) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = 2;
  m.distrib = NEGBIN2;
  m.n_global = 4;
  std::vector<double> x(n), w(n), one(n, 1.0), u(std::max(G, 1));
  for (auto& v : u) v = 0.4 * r.norm();
  if (G > 0) m.n_groups = G, m.group_width = 1, m.group.resize(n);
  m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm(), w[i] = r.unif() - 0.5;
    if (G > 0) m.group[i] = static_cast<int>(r.next() % G);
    const double mu = std::exp(0.8 + 0.5 * x[i] + (G > 0 ? u[m.group[i]] : 0.0)), theta = std::exp(0.7 + 0.5 * w[i]);
    m.y[i] = draw_poisson(r, r.gamma(theta) * mu / theta);
  }
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3)};
  if (G > 0) m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.nodes = {node(0, laplace::bijector::scalar_bijector_map::log), node(1, laplace::bijector::scalar_bijector_map::log)};
  m.param_value = {2, 3};
  return m;
}

struct derivative_check {
  double grad_err = 0.0, grad_scale = 0.0, hess_err = 0.0, hess_scale = 0.0;
};

// the inner objective at x: its gradient against central differences of the value, its observed
// curvature against central differences of the gradient (steps h and h / 2, Richardson)
derivative_check check_objective(const le::row_model& m, const std::vector<le::penalty_term>& pen, const std::vector<double>& x,
                                 double h) {
  const int N = m.n_coordinates();
  le::row_model_objective<discrete_distribs, lo::dense_curvature_matrix> o(m, pen, {}, le::row_curvature::observed);
  lo::optimizer_vector g("g", N);
  lo::dense_curvature_matrix H("H", N, N);
  (void)o.value_gradient_curvature(vec(x), g, H);
  std::vector<double> g0(g.data(), g.data() + N);
  std::vector<double> H0(std::size_t(N) * N);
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
  return c;
}

// the Laplace criterion at u0: its gradient and Hessian against central differences of the value and
// of the gradient, every evaluation starting its inner fit at the inner minimum of u0
derivative_check check_criterion(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<int>& psi,
                                 const std::vector<double>& x0, const std::vector<double>& u0, double h,
                                 le::marginal_determinant_information info = le::marginal_determinant_information::observed) {
  le::laplace_marginal_criterion<discrete_distribs> crit(m, pen, hyper, psi, {}, x0, tight());
  crit.set_determinant_information(info);
  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u0.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double v0 = crit.value_gradient_curvature(vec(u0), g, H);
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
      le::laplace_marginal_criterion<discrete_distribs> cp(m, pen, hyper, psi, {}, xhat0, tight()),
          cm(m, pen, hyper, psi, {}, xhat0, tight());
      cp.set_determinant_information(info);
      cm.set_determinant_information(info);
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

// the inner fit of a model without penalties from x0, through the sparse inner objective (the engine's
// default curvature rule), and its largest gradient component at the fitted point
lo::optimizer_report fit_glm(const le::row_model& m, const std::vector<double>& x0, double& gmax) {
  le::row_model_objective<discrete_distribs, lo::sparse_curvature_matrix> o(m, {});
  const auto r = le::fit_inner(o, vec(x0), tight()).optimizer;
  lo::optimizer_vector g("g", x0.size());
  o.value_gradient(r.point, g);
  gmax = 0.0;
  for (std::size_t j = 0; j < x0.size(); ++j) gmax = std::max(gmax, std::abs(g(j)));
  return r;
}

// IRLS for a two-coefficient glm with the canonical link (Poisson log, Bernoulli logit)
void irls(int distrib, const le::row_model_spec& s, double& b0, double& b1) {
  const auto& x = s.design[1].value;
  const int n = static_cast<int>(s.y.size());
  b0 = 0.0, b1 = 0.0;
  for (int it = 0; it < 100; ++it) {
    double a00 = 0, a01 = 0, a11 = 0, r0 = 0, r1 = 0;
    for (int i = 0; i < n; ++i) {
      const double eta = b0 + b1 * x[i];
      const double mu = distrib == POISSON ? std::exp(eta) : 1.0 / (1.0 + std::exp(-eta));
      const double w = distrib == POISSON ? mu : mu * (1.0 - mu), e = s.y[i] - mu;
      a00 += w, a01 += w * x[i], a11 += w * x[i] * x[i], r0 += e, r1 += e * x[i];
    }
    const double det = a00 * a11 - a01 * a01, d0 = (a11 * r0 - a01 * r1) / det, d1 = (a00 * r1 - a01 * r0) / det;
    b0 += d0, b1 += d1;
    if (std::abs(d0) + std::abs(d1) < 1e-15) break;
  }
}

// minus the negbin2 log-likelihood written directly, theta the size: lgamma(y + theta) - lgamma(theta)
// - lgamma(y + 1) + theta log(theta / (theta + mu)) + y log(mu / (theta + mu))
double negbin_minus_loglik(const le::row_model_spec& s, const std::vector<double>& c) {
  const auto& x = s.design[1].value;
  const auto& w = s.design[3].value;
  double f = 0.0;
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    const double mu = std::exp(c[0] + c[1] * x[i]), th = std::exp(c[2] + c[3] * w[i]), y = s.y[i];
    f -= std::lgamma(y + th) - std::lgamma(th) - std::lgamma(y + 1.0) + th * std::log(th / (th + mu)) + y * std::log(mu / (th + mu));
  }
  return f;
}

}  // namespace

TEST_CASE("engine discrete: the inner objective's gradient and curvature against differences") {
  for (int distrib : {POISSON, BERNOULLI}) {
    auto s = glm_spec(distrib, 60, 4, 101 + distrib);
    if (distrib == POISSON) s.y[0] = 0.0, s.y[1] = 40.0;  // a zero count and a large one
    const auto m = le::build_row_model(s, 1, 7);
    const std::vector<double> x = {0.2, -0.4, 0.3, -0.5, 0.1, 0.6};
    const auto c = check_objective(m, {group_gaussian_prior(s, 0, -1, 0.7)}, x, 1e-3);
    MESSAGE(std::string(distrib == POISSON ? "poisson" : "bernoulli"), ": gradient error ", c.grad_err, " of ", c.grad_scale,
            ", curvature error ", c.hess_err, " of ", c.hess_scale);
    CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));
    CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
  }
  auto s = negbin_spec(60, 4, 103);
  s.y[0] = 0.0, s.y[1] = 60.0;
  const auto m = le::build_row_model(s, 2, 7);
  const std::vector<double> x = {0.7, 0.3, 0.5, 0.4, 0.2, -0.3, 0.1, 0.0};
  const auto c = check_objective(m, {group_gaussian_prior(s, 0, -1, 0.5)}, x, 1e-3);
  MESSAGE("negbin2: gradient error ", c.grad_err, " of ", c.grad_scale, ", curvature error ", c.hess_err, " of ",
          c.hess_scale);
  CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
}

TEST_CASE("engine discrete: Poisson and Bernoulli glms against IRLS") {
  for (int distrib : {POISSON, BERNOULLI}) {
    const auto s = glm_spec(distrib, 2000, 0, 201 + distrib);
    const auto m = le::build_row_model(s, 1, 7);
    double gmax = 0.0;
    const auto r = fit_glm(m, {0.0, 0.0}, gmax);
    double b0 = 0.0, b1 = 0.0;
    irls(distrib, s, b0, b1);
    const double e = std::max(std::abs(r.point(0) - b0), std::abs(r.point(1) - b1));
    MESSAGE(std::string(distrib == POISSON ? "poisson" : "bernoulli"), ": engine (", r.point(0), ", ", r.point(1), ") in ",
            r.iterations, " iterations, IRLS (", b0, ", ", b1, "), difference ", e, ", gradient ", gmax, ", status ", static_cast<int>(r.status), ", decrement ", r.decrement, ", f ", r.value);
    REQUIRE(lo::optimizer_succeeded(r.status));
    // at the resolution of f (the decrement at most 4 eps |f|, f about 3000, H about 3000): the point within
    // about 5e-8 and the gradient within about 1.5e-4; measured 1.7e-8 and 9.0e-5 (Poisson, 8 threads on gcc)
    CHECK(e <= 1e-7);
    CHECK(gmax <= 1e-3);
  }
}

TEST_CASE("engine discrete: negbin2 with its size modelled, against the log-likelihood written with lgamma") {
  const auto s = negbin_spec(3000, 0, 301);
  const auto m = le::build_row_model(s, 2, 7);
  double gmax = 0.0;
  const auto r = fit_glm(m, {0.0, 0.0, 0.0, 0.0}, gmax);
  REQUIRE(lo::optimizer_succeeded(r.status));
  std::vector<double> c(r.point.data(), r.point.data() + 4);
  // the engine's value against the direct form, and the direct form's central differences at the point
  le::row_model_objective<discrete_distribs, lo::dense_curvature_matrix> o(m, {});
  const double fe = o.value(r.point), fd = negbin_minus_loglik(s, c);
  double dmax = 0.0;
  for (int a = 0; a < 4; ++a) {
    const double h = 1e-5;
    std::vector<double> cp = c, cm = c;
    cp[a] += h, cm[a] -= h;
    dmax = std::max(dmax, std::abs((negbin_minus_loglik(s, cp) - negbin_minus_loglik(s, cm)) / (2.0 * h)));
  }
  MESSAGE("negbin2: (", c[0], ", ", c[1], ", ", c[2], ", ", c[3], ") in ", r.iterations, " iterations; value ", fe,
          " against the direct form ", fd, "; gradient ", gmax, ", the direct form's differences ", dmax);
  CHECK(std::abs(fe - fd) <= 1e-9 * std::abs(fd));
  CHECK(gmax <= 1e-8);
  CHECK(dmax <= 1e-4);
  // the simulation's coefficients (0.8, 0.5, 0.7, 0.5), within a few standard errors at n = 3000
  CHECK(std::abs(c[0] - 0.8) <= 0.1);
  CHECK(std::abs(c[1] - 0.5) <= 0.1);
  CHECK(std::abs(c[2] - 0.7) <= 0.4);
  CHECK(std::abs(c[3] - 0.5) <= 1.0);
}

TEST_CASE("engine discrete: Poisson, Bernoulli and negbin2 glmms, the criterion against differences and a marginal fit") {
  for (int distrib : {POISSON, BERNOULLI, NEGBIN2}) {
    const auto s = distrib == NEGBIN2 ? negbin_spec(600, 12, 401) : glm_spec(distrib, 600, 12, 401 + distrib);
    const int P = distrib == NEGBIN2 ? 2 : 1;
    const auto m = le::build_row_model(s, P, 7);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    std::vector<double> x0(m.n_coordinates(), 0.0), u0 = {std::log(0.8)};
    const auto c = check_criterion(m, pen, hyper, {}, x0, u0, 1e-3);
    CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));
    CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
    le::laplace_marginal_criterion<discrete_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
    lo::newton_optimizer<> outer;
    outer.stop_rule.tolerance = 1e-12;
    const auto r = le::fit_marginal(crit, vec(u0), outer);
    REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
    lo::optimizer_vector g("g", 1);
    (void)crit.value_gradient(r.optimizer.point, g);
    MESSAGE("distrib ", distrib, ": log tau ", r.optimizer.point(0), " (tau ", std::exp(r.optimizer.point(0)), ") in ",
            r.optimizer.iterations, " outer iterations, gradient ", g(0), ", inner fits ", r.counts.inner_fits,
            ", expected fallbacks ", r.counts.inner_kernels.expected_fallbacks);
    CHECK(std::abs(g(0)) <= 1e-6);
  }
}

TEST_CASE("engine discrete: Poisson with two crossed groupings, the criterion against differences") {
  rng r(501);
  le::row_model_spec s;
  const int n = 500, G = 8, Hn = 6;
  s.n_predictors = 1;
  s.distrib = POISSON;
  s.n_global = 2;
  s.n_groups = G, s.group_width = 1;
  s.crossed.resize(1);
  s.crossed[0].n_groups = Hn, s.crossed[0].width = 1;
  std::vector<double> x(n), one(n, 1.0), u(G), a(Hn);
  for (auto& v : u) v = 0.4 * r.norm();
  for (auto& v : a) v = 0.3 * r.norm();
  s.group.resize(n), s.crossed[0].group.resize(n), s.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm();
    s.group[i] = static_cast<int>(r.next() % G), s.crossed[0].group[i] = static_cast<int>(r.next() % Hn);
    s.y[i] = draw_poisson(r, std::exp(0.4 + 0.5 * x[i] + u[s.group[i]] + a[s.crossed[0].group[i]]));
  }
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_crossed_effect(s, 1, 0, one, 0));
  s.nodes = {node(0, laplace::bijector::scalar_bijector_map::log)};
  s.param_value = {1};
  const auto m = le::build_row_model(s, 1, 7);
  const std::vector<le::penalty_term> pen = {univariate_prior(ld::gaussian1_distrib{}, 2, G, 1, {0}, {1.0}),
                                             univariate_prior(ld::gaussian1_distrib{}, 2 + G, Hn, 1, {1}, {1.0})};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}, {log_link()}};
  const std::vector<double> x0(m.n_coordinates(), 0.0);
  const auto c = check_criterion(m, pen, hyper, {}, x0, {std::log(0.5), std::log(0.4)}, 1e-3);
  CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
}

TEST_CASE("engine discrete: Poisson with a B-spline term under a smoothing prior, the criterion against differences") {
  rng r(601);
  const int n = 400, K = 9;  // uniform_clamped(0, 1, 10, 3) keeps 9 columns against the intercept
  le::row_model_spec s;
  s.n_predictors = 1;
  s.distrib = POISSON;
  s.n_global = 1 + K;
  std::vector<double> t(n), one(n, 1.0);
  s.y.resize(n);
  for (int i = 0; i < n; ++i) {
    t[i] = r.unif();
    s.y[i] = draw_poisson(r, std::exp(0.5 + std::sin(6.0 * t[i])));
  }
  const auto owner = laplace::basis::bspline_basis_owner::uniform_clamped(0.0, 1.0, 10, 3);
  const auto basis = owner.host();
  // the penalty of second differences on the K kept columns (the kept columns)
  std::vector<double> S(K * K, 0.0);
  for (int j = 0; j + 2 < K; ++j) {
    const double d[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) S[(j + a) + K * (j + b)] += d[a] * d[b];
  }
  s.design = {le::design_column(0, one, 0), le::design_basis(0, basis, t, 1, {K})};
  s.nodes = {node(0, laplace::bijector::scalar_bijector_map::log)};
  s.param_value = {1};
  const auto m = le::build_row_model(s, 1, 7);
  const std::vector<le::penalty_term> pen = {smooth_prior(1, K, S, 0, 0.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{}};
  const std::vector<double> x0(m.n_coordinates(), 0.0);
  const auto c = check_criterion(m, pen, hyper, {}, x0, {std::log(2.0)}, 1e-3);
  CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
}

// F1: the row kernels take negbin2's expected information through distrib_expected_info<0>, which
// calls its member. On the eta scale of the log links the mean block is
// sum_i x_a x_b mu_i theta_i / (theta_i + mu_i), and the mean and the size are orthogonal.
TEST_CASE("engine discrete: negbin2's expected curvature through distrib_expected_info") {
  const auto s = negbin_spec(200, 0, 701);
  const auto m = le::build_row_model(s, 2, 7);
  const std::vector<double> c = {0.8, 0.5, 0.7, 0.5};
  le::row_model_objective<discrete_distribs, lo::dense_curvature_matrix> o(m, {}, {}, le::row_curvature::expected);
  lo::optimizer_vector g("g", 4);
  lo::dense_curvature_matrix H("H", 4, 4);
  (void)o.value_gradient_curvature(vec(c), g, H);
  const auto& x = s.design[1].value;
  const auto& w = s.design[3].value;
  double I[2][2] = {{0, 0}, {0, 0}};
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    const double mu = std::exp(c[0] + c[1] * x[i]), th = std::exp(c[2] + c[3] * w[i]), v = mu * th / (th + mu);
    const double z[2] = {1.0, x[i]};
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) I[a][b] += z[a] * z[b] * v;
  }
  double emu = 0.0, ecross = 0.0, scale = 0.0;
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b) {
      emu = std::max(emu, std::abs(H(a, b) - I[a][b]));
      ecross = std::max(ecross, std::abs(H(a, 2 + b)));
      scale = std::max(scale, std::abs(I[a][b]));
    }
  MESSAGE("negbin2 expected: mean block error ", emu, " of ", scale, ", cross block ", ecross, ", size block (", H(2, 2),
          ", ", H(2, 3), ", ", H(3, 3), ")");
  CHECK(emu <= 1e-10 * scale);
  CHECK(ecross <= 1e-10 * scale);
  CHECK(H(2, 2) > 0.0);
  CHECK(H(2, 2) * H(3, 3) - H(2, 3) * H(2, 3) > 0.0);
}

// ------------------------------------------------- distribs with a data field: binomial and betabinom
//
// The size enters through row_model_spec::distrib_data, which names a column of data_column for each
// data field the distrib declares (distrib::distrib_n_data).

namespace {

double draw_gamma(rng& r, double k) {  // any k > 0: Marsaglia and Tsang, boosted below 1
  if (k >= 1.0) return r.gamma(k);
  return r.gamma(k + 1.0) * std::pow(r.unif(), 1.0 / k);
}

int draw_binomial(rng& r, int n, double p) {
  int y = 0;
  for (int k = 0; k < n; ++k) y += r.unif() < p;
  return y;
}

double expit(double e) { return 1.0 / (1.0 + std::exp(-e)); }

// binomial: logit mu = b0 + b1 x (+ u_g), sizes 1 .. 20; coordinates b0, b1, then u_g. Units 0 and 1
// are set to y = 0 and y = size, unit 2 to a size of 1 with y = 1.
le::row_model_spec binomial_spec(int n, int G, std::uint64_t seed) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = 1;
  m.distrib = BINOMIAL;
  m.n_global = 2;
  std::vector<double> x(n), one(n, 1.0), size(n), u(std::max(G, 1));
  for (auto& v : u) v = 0.5 * r.norm();
  if (G > 0) m.n_groups = G, m.group_width = 1, m.group.resize(n);
  m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm();
    size[i] = 1.0 + static_cast<double>(r.next() % 20);
    if (G > 0) m.group[i] = static_cast<int>(r.next() % G);
    m.y[i] = draw_binomial(r, static_cast<int>(size[i]), expit(-0.3 + 0.7 * x[i] + (G > 0 ? u[m.group[i]] : 0.0)));
  }
  m.y[0] = 0.0, m.y[1] = size[1], size[2] = 1.0, m.y[2] = 1.0;
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  if (G > 0) m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.nodes = {node(0, laplace::bijector::scalar_bijector_map::logit)};
  m.param_value = {1};
  m.data_column = {size};
  m.distrib_data = {0};
  return m;
}

// betabinom: logit mu = b0 + b1 x (+ u_g), log sigma = c0 + c1 w, sizes 1 .. 30; coordinates b0, b1,
// c0, c1, then u_g. p ~ Beta(mu / sigma, (1 - mu) / sigma), y | p ~ Binomial(size, p).
le::row_model_spec betabinom_spec(int n, int G, std::uint64_t seed) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = 2;
  m.distrib = BETABINOM;
  m.n_global = 4;
  std::vector<double> x(n), w(n), one(n, 1.0), size(n), u(std::max(G, 1));
  for (auto& v : u) v = 0.4 * r.norm();
  if (G > 0) m.n_groups = G, m.group_width = 1, m.group.resize(n);
  m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm(), w[i] = r.unif() - 0.5;
    size[i] = 1.0 + static_cast<double>(r.next() % 30);
    if (G > 0) m.group[i] = static_cast<int>(r.next() % G);
    const double mu = expit(0.2 + 0.6 * x[i] + (G > 0 ? u[m.group[i]] : 0.0)), sg = std::exp(-1.5 + 0.8 * w[i]);
    const double ga = draw_gamma(r, mu / sg), gb = draw_gamma(r, (1.0 - mu) / sg);
    m.y[i] = draw_binomial(r, static_cast<int>(size[i]), ga / (ga + gb));
  }
  m.y[0] = 0.0, m.y[1] = size[1];
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3)};
  if (G > 0) m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.nodes = {node(0, laplace::bijector::scalar_bijector_map::logit), node(1, laplace::bijector::scalar_bijector_map::log)};
  m.param_value = {2, 3};
  m.data_column = {size};
  m.distrib_data = {0};
  return m;
}

// IRLS for the binomial glm with sizes n_i: weights n_i mu (1 - mu), residuals y - n_i mu
void irls_binomial(const le::row_model_spec& s, double& b0, double& b1) {
  const auto& x = s.design[1].value;
  const auto& size = s.data_column[0];
  b0 = 0.0, b1 = 0.0;
  for (int it = 0; it < 100; ++it) {
    double a00 = 0, a01 = 0, a11 = 0, r0 = 0, r1 = 0;
    for (std::size_t i = 0; i < s.y.size(); ++i) {
      const double mu = expit(b0 + b1 * x[i]), w = size[i] * mu * (1.0 - mu), e = s.y[i] - size[i] * mu;
      a00 += w, a01 += w * x[i], a11 += w * x[i] * x[i], r0 += e, r1 += e * x[i];
    }
    const double det = a00 * a11 - a01 * a01, d0 = (a11 * r0 - a01 * r1) / det, d1 = (a00 * r1 - a01 * r0) / det;
    b0 += d0, b1 += d1;
    if (std::abs(d0) + std::abs(d1) < 1e-15) break;
  }
}

double lbeta(double a, double b) { return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b); }

// minus the betabinom log-likelihood written directly:
// log C(n, y) + log B(y + a, n - y + b) - log B(a, b), a = mu / sigma, b = (1 - mu) / sigma
double betabinom_minus_loglik(const le::row_model_spec& s, const std::vector<double>& c) {
  const auto& x = s.design[1].value;
  const auto& w = s.design[3].value;
  const auto& size = s.data_column[0];
  double f = 0.0;
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    const double mu = expit(c[0] + c[1] * x[i]), sg = std::exp(c[2] + c[3] * w[i]), a = mu / sg, b = (1.0 - mu) / sg;
    const double n = size[i], y = s.y[i];
    f -= std::lgamma(n + 1.0) - std::lgamma(y + 1.0) - std::lgamma(n - y + 1.0) + lbeta(y + a, n - y + b) - lbeta(a, b);
  }
  return f;
}

// component b (the count of indices equal to 1, P <= 2) of the order-K derivative of the log-mass
template <class D>
double log_mass_component(const D& d, int K, double y, int b) {
  switch (K) {
    case 0: return d.logpmf(y);
    case 1: return d.logpmf_d1(y)[b];
    case 2: return d.logpmf_d2(y)[b];
    case 3: return d.logpmf_d3(y)[b];
    default: return d.logpmf_d4(y)[b];
  }
}

// the orders 1 to 4 of the log-mass against central differences (Richardson) of the order below, in
// every parameter, at theta and y; make(theta) builds the distrib (with its data). Largest error
// relative to 1 + |component|.
template <int P, class Make>
double log_mass_orders_error(const Make& make, const double* theta, const double* h, double y) {
  double worst = 0.0;
  for (int K = 1; K <= 4; ++K)
    for (int b = 0; b <= (P == 1 ? 0 : K - 1); ++b)  // the order K - 1 components
      for (int j = 0; j < P; ++j) {
        double dk[2];
        for (int k = 0; k < 2; ++k) {
          double tp[P], tm[P];
          for (int q = 0; q < P; ++q) tp[q] = tm[q] = theta[q];
          const double hk = k == 0 ? h[j] : 0.5 * h[j];
          tp[j] += hk, tm[j] -= hk;
          dk[k] = (log_mass_component(make(tp), K - 1, y, b) - log_mass_component(make(tm), K - 1, y, b)) / (2.0 * hk);
        }
        const double exact = log_mass_component(make(theta), K, y, P == 1 ? 0 : b + j);
        worst = std::max(worst, std::abs((4.0 * dk[1] - dk[0]) / 3.0 - exact) / (1.0 + std::abs(exact)));
      }
  return worst;
}

}  // namespace

TEST_CASE("engine discrete: the log-mass orders 1 to 4 against differences at edge units") {
  struct edge {
    std::string what;
    double worst;
  };
  std::vector<edge> out;
  {
    const double th[1] = {0.3}, h[1] = {1e-3};
    for (double sz : {1.0, 20.0, 1000.0})
      for (double y : {0.0, sz})
        out.push_back({"binomial", log_mass_orders_error<1>([&](const double* t) { return ld::binomial_distrib{t[0], sz}; }, th, h, y)});
  }
  {
    const double th[2] = {0.3, 0.2}, h[2] = {1e-3, 1e-3};
    for (double sz : {1.0, 30.0, 1000.0})
      for (double y : {0.0, sz})
        out.push_back({"betabinom", log_mass_orders_error<2>([&](const double* t) { return ld::betabinom_distrib{t[0], t[1], sz}; }, th, h, y)});
  }
  {
    const double th[1] = {150.0}, h[1] = {0.1};
    for (double y : {0.0, 200.0})
      out.push_back({"poisson", log_mass_orders_error<1>([](const double* t) { return ld::poisson_distrib{t[0]}; }, th, h, y)});
    const double tb[1] = {0.3}, hb[1] = {1e-3};
    for (double y : {0.0, 1.0})
      out.push_back({"bernoulli", log_mass_orders_error<1>([](const double* t) { return ld::bernoulli_distrib{t[0]}; }, tb, hb, y)});
    const double tn[2] = {300.0, 2.0}, hn[2] = {0.1, 1e-3};
    for (double y : {0.0, 500.0})
      out.push_back({"negbin2", log_mass_orders_error<2>([](const double* t) { return ld::negbin2_distrib{t[0], t[1]}; }, tn, hn, y)});
  }
  double worst = 0.0;
  for (const auto& e : out) {
    MESSAGE(e.what, ": orders 1-4 error ", e.worst);
    worst = std::max(worst, e.worst);
  }
  CHECK(worst <= 1e-7);  // measured 1.8e-9 (betabinom, size 1000, y = 1000)
}

TEST_CASE("engine discrete: a binomial glm with unequal sizes against IRLS") {
  const auto s = binomial_spec(2000, 0, 901);
  const auto m = le::build_row_model(s, 1, 7);
  double gmax = 0.0;
  const auto r = fit_glm(m, {0.0, 0.0}, gmax);
  REQUIRE(lo::optimizer_succeeded(r.status));
  double b0 = 0.0, b1 = 0.0;
  irls_binomial(s, b0, b1);
  const double e = std::max(std::abs(r.point(0) - b0), std::abs(r.point(1) - b1));
  MESSAGE("binomial: engine (", r.point(0), ", ", r.point(1), ") in ", r.iterations, " iterations, IRLS (", b0, ", ",
          b1, "), difference ", e, ", gradient ", gmax);
  CHECK(e <= 1e-8);
  CHECK(gmax <= 1e-6);
}

TEST_CASE("engine discrete: betabinom with its dispersion modelled, against the log-likelihood written with lgamma") {
  const auto s = betabinom_spec(3000, 0, 902);
  const auto m = le::build_row_model(s, 2, 7);
  double gmax = 0.0;
  const auto r = fit_glm(m, {0.0, 0.0, -1.0, 0.0}, gmax);
  REQUIRE(lo::optimizer_succeeded(r.status));
  std::vector<double> c(r.point.data(), r.point.data() + 4);
  le::row_model_objective<discrete_distribs, lo::dense_curvature_matrix> o(m, {});
  const double fe = o.value(r.point), fd = betabinom_minus_loglik(s, c);
  double dmax = 0.0;
  for (int a = 0; a < 4; ++a) {
    const double h = 1e-5;
    std::vector<double> cp = c, cm = c;
    cp[a] += h, cm[a] -= h;
    dmax = std::max(dmax, std::abs((betabinom_minus_loglik(s, cp) - betabinom_minus_loglik(s, cm)) / (2.0 * h)));
  }
  MESSAGE("betabinom: (", c[0], ", ", c[1], ", ", c[2], ", ", c[3], ") in ", r.iterations, " iterations; value ", fe,
          " against the direct form ", fd, "; gradient ", gmax, ", the direct form's differences ", dmax);
  CHECK(std::abs(fe - fd) <= 1e-9 * std::abs(fd));
  CHECK(gmax <= 1e-6);
  CHECK(dmax <= 1e-4);
  // the simulation's coefficients (0.2, 0.6, -1.5, 0.8)
  CHECK(std::abs(c[0] - 0.2) <= 0.1);
  CHECK(std::abs(c[1] - 0.6) <= 0.1);
  CHECK(std::abs(c[2] + 1.5) <= 0.4);
  CHECK(std::abs(c[3] - 0.8) <= 1.0);
}

TEST_CASE("engine discrete: binomial and betabinom, the inner objective and glmms") {
  for (int distrib : {BINOMIAL, BETABINOM}) {
    const auto s = distrib == BINOMIAL ? binomial_spec(600, 12, 903) : betabinom_spec(600, 12, 904);
    const int P = distrib == BINOMIAL ? 1 : 2;
    const auto m = le::build_row_model(s, P, 7);
    const std::string what = distrib == BINOMIAL ? "binomial" : "betabinom";
    {
      std::vector<double> x(m.n_coordinates(), 0.1);
      if (distrib == BETABINOM) x[2] = -1.2;
      const auto c = check_objective(m, {group_gaussian_prior(s, 0, -1, 0.6)}, x, 1e-3);
      MESSAGE(what, " objective: gradient error ", c.grad_err, " of ", c.grad_scale, ", curvature error ", c.hess_err,
              " of ", c.hess_scale);
      CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));
      CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
    }
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    std::vector<double> x0(m.n_coordinates(), 0.0), u0 = {std::log(0.8)};
    if (distrib == BETABINOM) x0[2] = -1.0;
    const auto c = check_criterion(m, pen, hyper, {}, x0, u0, 1e-3);
    CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));
    CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
    le::laplace_marginal_criterion<discrete_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
    lo::newton_optimizer<> outer;
    outer.stop_rule.tolerance = 1e-12;
    const auto r = le::fit_marginal(crit, vec(u0), outer);
    REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
    lo::optimizer_vector g("g", 1);
    (void)crit.value_gradient(r.optimizer.point, g);
    MESSAGE(what, ": tau ", std::exp(r.optimizer.point(0)), " in ", r.optimizer.iterations, " outer iterations, gradient ",
            g(0));
    CHECK(std::abs(g(0)) <= 1e-5);  // measured 1.5e-6 (betabinom): the outer Newton stops on its decrement against V
  }
}

TEST_CASE("engine discrete: a model whose data fields do not fit its distrib is refused") {
  auto refused = [](const le::row_model& m) -> std::string {
    try {
      le::row_model_objective<discrete_distribs, lo::dense_curvature_matrix> o(m, {});
    } catch (const std::invalid_argument& e) {
      return e.what();
    }
    return "";
  };
  // a binomial without its size
  auto s = binomial_spec(50, 0, 905);
  s.distrib_data.clear();
  const std::string a = refused(le::build_row_model(s, 1, 7));
  MESSAGE(a);
  CHECK(a.find("declares 1 data field (size) and the model gives 0") != std::string::npos);
  // a Poisson given a data field
  auto p = glm_spec(POISSON, 50, 0, 906);
  p.data_column = {std::vector<double>(50, 1.0)};
  p.distrib_data = {0};
  const std::string b = refused(le::build_row_model(p, 1, 7));
  MESSAGE(b);
  CHECK(b.find("declares 0 data fields and the model gives 1") != std::string::npos);
  // a data field naming a column that does not exist, and more fields than the capacity
  auto t = binomial_spec(50, 0, 907);
  t.distrib_data = {1};
  CHECK_THROWS_AS((void)le::build_row_model(t, 1, 7), std::invalid_argument);
  t.distrib_data = std::vector<int>(le::row_data_capacity + 1, 0);
  CHECK_THROWS_AS((void)le::build_row_model(t, 1, 7), std::invalid_argument);
  // assemble_row_model refuses as well
  s.distrib_data.clear();
  const auto m = le::build_row_model(s, 1, 7);
  Kokkos::View<double*, le::row_model_view::mem> x("x", m.n_coordinates());
  le::row_assembly out;
  CHECK_THROWS_AS(le::assemble_row_model<discrete_distribs>(m, x, le::row_quantity::value, out), std::invalid_argument);
}

namespace {

// A zero-truncated negbin2 (no information member of its own: the generic sum over the support) with its mean
// and its size on predictors of their own, mean intercept 5: from a start at zero the inner Newton meets points
// where that sum is given up (NaN), which the objective must not write as the curvature.
using ztnb = ld::truncated_distrib<ld::negbin2_distrib>;
using ztnb_distribs = le::distrib_list<ztnb>;

// zero_truncated false: the same data for negbin2 itself (index NEGBIN2 of discrete_distribs), zeros kept
le::row_model_spec ztnb_spec(int n, int G, std::uint64_t seed, bool zero_truncated = true) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = 2;
  m.distrib = zero_truncated ? 0 : NEGBIN2;
  m.n_global = 4;
  std::vector<double> x(n), w(n), one(n, 1.0), u(std::max(G, 1));
  for (auto& v : u) v = 0.4 * r.norm();
  if (G > 0) m.n_groups = G, m.group_width = 1, m.group.resize(n);
  m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm(), w[i] = r.unif() - 0.5;
    if (G > 0) m.group[i] = static_cast<int>(r.next() % G);
    const double mu = std::exp(5.0 + 0.5 * x[i] + (G > 0 ? u[m.group[i]] : 0.0)), theta = std::exp(0.7 + 0.5 * w[i]);
    do {  // the gamma-Poisson mixture by the normal approximation of a large Poisson count, redrawn at zero
      const double lambda = r.gamma(theta + 1.0) * mu / theta;
      m.y[i] = std::max(0.0, std::floor(lambda + std::sqrt(lambda) * r.norm() + 0.5));
    } while (zero_truncated && m.y[i] == 0.0);
  }
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3)};
  if (G > 0) m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.nodes = {node(0, laplace::bijector::scalar_bijector_map::log), node(1, laplace::bijector::scalar_bijector_map::log)};
  m.param_value = {2, 3};
  if (zero_truncated)
    m.distrib_instance = le::make_row_distrib_instance(ld::truncated(ld::negbin2_distrib{1.0, 1.0}, 0.5, ld::distrib_infinity));
  return m;
}

}  // namespace

// The inner fit when the expected information is not finite: a zero-truncated negbin2 glm and glmm from zeros
// under observed_else_expected end in bounded time with a status, and count the expected information that
// came back NaN (row_kernel_counts::expected_not_finite) without writing it. Measured: the first step, taken
// with the expected information at zero, lands at log theta near -372, where the observed H has non-finite
// entries and the run ends line_search_failed in one iteration (as before this rule; the engine's inner Newton
// has no max_step). Under the observed curvature the same fits converge, Newton taking the scaled shift where
// the observed H has no factor.
TEST_CASE("engine discrete: a non-finite expected information is not written as the curvature") {
  using clk = std::chrono::steady_clock;
  for (int G : {0, 12}) {
    const auto s = ztnb_spec(600, G, 401);
    const auto m = le::build_row_model(s, 2, 7);
    std::vector<le::penalty_term> pen;
    std::vector<double> h;
    if (G > 0) pen = {group_gaussian_prior(s, 0, 0, 1.0)}, h = {0.8};
    const std::vector<double> x0(m.n_coordinates(), 0.0);
    le::row_model_objective<ztnb_distribs, lo::sparse_curvature_matrix> oee(m, pen, h, le::row_curvature::observed_else_expected);
    const auto t0 = clk::now();
    const auto r = le::fit_inner(oee, vec(x0), tight());
    const double sec = std::chrono::duration<double>(clk::now() - t0).count();
    MESSAGE("G ", G, ", observed_else_expected: status ", static_cast<int>(r.optimizer.status), " in ", r.optimizer.iterations,
            " iterations, ", sec, " s; fallbacks ", r.kernels.expected_fallbacks, ", not finite ", r.kernels.expected_not_finite,
            ", floored ", r.optimizer.floored_iterations, ", shifted ", r.optimizer.shifted_iterations);
    CHECK(sec <= 60.0);
    CHECK(r.kernels.expected_not_finite >= 1);
    CHECK(r.kernels.expected_not_finite <= r.kernels.expected_fallbacks);
    le::row_model_objective<ztnb_distribs, lo::sparse_curvature_matrix> obs(m, pen, h, le::row_curvature::observed);
    const auto q = le::fit_inner(obs, vec(x0), tight());
    MESSAGE("G ", G, ", observed: status ", static_cast<int>(q.optimizer.status), " in ", q.optimizer.iterations,
            " iterations; floored ", q.optimizer.floored_iterations, ", shifted ", q.optimizer.shifted_iterations, ", f ",
            q.optimizer.value);
    CHECK(lo::optimizer_succeeded(q.optimizer.status));
    CHECK(q.optimizer.shifted_iterations >= 1);
    CHECK(q.kernels.expected_not_finite == 0);
  }
}

// The negbin2 glm and glmm from a start at zero, mean intercept 5 (the case in which one inner Newton iteration
// once took 1821 s, its expected information then on the generic sum at 2^26 terms a unit): each fit ends
// within a bound, with a status. Measured with negbin2's own expected information: on gcc the glm and the glmm
// end line_search_failed after 1 and 2 iterations, on CUDA the glm converges in 48 iterations and the glmm ends
// line_search_failed after 8, all within 0.5 s. The first Newton step from zero takes log theta far out, where
// the expected information is nearly zero; convergence from zero waits for the step control of the inner Newton
// (max_step), which is measured apart. Only the bound and the report are checked.
TEST_CASE("engine discrete: negbin2 fits from zero end within a bound") {
  using clk = std::chrono::steady_clock;
  for (int G : {0, 12}) {
    const auto s = ztnb_spec(600, G, 401, false);
    const auto m = le::build_row_model(s, 2, 7);
    std::vector<le::penalty_term> pen;
    std::vector<double> h;
    if (G > 0) pen = {group_gaussian_prior(s, 0, 0, 1.0)}, h = {0.8};
    const std::vector<double> x0(m.n_coordinates(), 0.0);
    le::row_model_objective<discrete_distribs, lo::sparse_curvature_matrix> o(m, pen, h);
    const auto t0 = clk::now();
    const auto q = le::fit_inner(o, vec(x0), tight());
    const double sec = std::chrono::duration<double>(clk::now() - t0).count();
    MESSAGE("negbin2 G ", G, " from zero: status ", static_cast<int>(q.optimizer.status), " in ", q.optimizer.iterations,
            " iterations, ", sec, " s, f ", q.optimizer.value, "; fallbacks ", q.kernels.expected_fallbacks,
            ", not finite ", q.kernels.expected_not_finite, ", shifted ", q.optimizer.shifted_iterations);
    CHECK(sec <= 30.0);
    CHECK(q.optimizer.iterations <= 200);
  }
}

namespace {

// theta^(0) of law D from the sample, through the distrib's own start (the reference of the engine's start)
template <class D>
std::vector<double> sample_theta(const std::vector<double>& y, const std::vector<double>& data = {}) {
  const auto a = ld::distrib_param_values(ld::distrib_start_value(D{}, y, data));
  return std::vector<double>(a.begin(), a.end());
}

std::vector<double> start_of(const le::row_model& m) { return le::row_model_start_value<discrete_distribs>(m); }

// the inner fit without penalties from the model's own start (fit_inner without x0)
lo::optimizer_report fit_from_start(const le::row_model& m) {
  le::row_model_objective<discrete_distribs, lo::sparse_curvature_matrix> o(m, {});
  return le::fit_inner(o, tight()).optimizer;
}

double logit(double p) { return std::log(p / (1.0 - p)); }

}  // namespace

// The start without x0 (row_model_start_value): theta^(0) of the distrib from the sample, through the link onto
// the intercept, every other coordinate 0; the fit from it reaches the point of the fit from zeros.
TEST_CASE("engine discrete: the glms started without x0") {
  for (int distrib : {POISSON, BERNOULLI, NEGBIN2}) {
    const auto s = distrib == NEGBIN2 ? negbin_spec(3000, 0, 301) : glm_spec(distrib, 2000, 0, 201 + distrib);
    const auto m = le::build_row_model(s, distrib == NEGBIN2 ? 2 : 1, 7);
    const int N = m.n_coordinates();
    const auto x = start_of(m);
    REQUIRE(static_cast<int>(x.size()) == N);
    std::vector<double> want(N, 0.0);
    if (distrib == POISSON) want[0] = std::log(sample_theta<ld::poisson_distrib>(s.y)[0]);
    else if (distrib == BERNOULLI) want[0] = logit(sample_theta<ld::bernoulli_distrib>(s.y)[0]);
    else {
      const auto th = sample_theta<ld::negbin2_distrib>(s.y);
      want[0] = std::log(th[0]), want[2] = std::log(th[1]);
    }
    // the units are summed in the model's order, which is not the data's: the last bits move
    for (int j = 0; j < N; ++j) CHECK(std::abs(x[j] - want[j]) <= 1e-13 * (1.0 + std::abs(want[j])));
    double gmax = 0.0;
    const auto r0 = fit_glm(m, std::vector<double>(N, 0.0), gmax);
    const auto r1 = fit_from_start(m);
    MESSAGE("distrib ", distrib, ": from zeros ", r0.iterations, " iterations, from the start ", r1.iterations);
    REQUIRE(lo::optimizer_succeeded(r0.status));
    REQUIRE(lo::optimizer_succeeded(r1.status));
    for (int j = 0; j < N; ++j) CHECK(std::abs(r1.point(j) - r0.point(j)) <= 1e-7);
    CHECK(r1.iterations <= r0.iterations);
  }
}

// The binomial start reads the units' sizes (the data field) beside the responses: the intercept is
// logit(sum y / sum size), not the mean of y over a prototype's size.
TEST_CASE("engine discrete: a binomial with unequal sizes started without x0") {
  const auto s = binomial_spec(2000, 0, 901);
  const auto m = le::build_row_model(s, 1, 7);
  double sy = 0.0, sn = 0.0;
  for (std::size_t i = 0; i < s.y.size(); ++i) sy += s.y[i], sn += s.data_column[0][i];
  const auto x = start_of(m);
  CHECK(std::abs(x[0] - logit(sy / sn)) <= 1e-13);
  CHECK(x[1] == 0.0);
  double gmax = 0.0, b0 = 0.0, b1 = 0.0;
  const auto r = fit_from_start(m);
  REQUIRE(lo::optimizer_succeeded(r.status));
  irls_binomial(s, b0, b1);
  CHECK(std::max(std::abs(r.point(0) - b0), std::abs(r.point(1) - b1)) <= 1e-8);
  (void)gmax;
}

// A Poisson glm with a large log exposure as the offset: the start's intercept is log(mean y) less the mean of
// the offset, so that the start's linear predictor has the sample's mean on average.
TEST_CASE("engine discrete: a Poisson glm with a log exposure started without x0") {
  rng r(911);
  const int n = 2000;
  le::row_model_spec s;
  s.n_predictors = 1, s.distrib = POISSON, s.n_global = 2;
  std::vector<double> x(n), one(n, 1.0), off(n);
  s.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm(), off[i] = std::log(1000.0 + 9000.0 * r.unif());
    s.y[i] = draw_poisson(r, std::exp(off[i] - 6.0 + 0.5 * x[i]));
  }
  s.offset = {off};
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  s.nodes = {node(0, laplace::bijector::scalar_bijector_map::log)};
  s.param_value = {1};
  const auto m = le::build_row_model(s, 1, 7);
  double my = 0.0, mo = 0.0;
  for (int i = 0; i < n; ++i) my += s.y[i], mo += off[i];
  my /= n, mo /= n;
  const auto x0 = start_of(m);
  CHECK(std::abs(x0[0] - (std::log(my) - mo)) <= 1e-12 * std::abs(std::log(my) - mo));
  CHECK(x0[1] == 0.0);
  double gmax = 0.0;
  const auto rt = fit_glm(m, {-6.0, 0.5}, gmax);  // from the simulation's coefficients
  const auto r1 = fit_from_start(m);
  const auto r0 = fit_glm(m, {0.0, 0.0}, gmax);
  MESSAGE("log exposure: from the start ", r1.iterations, " iterations (status ", static_cast<int>(r1.status),
          "), from zeros ", r0.iterations, " (status ", static_cast<int>(r0.status), "), from the truth ", rt.iterations);
  REQUIRE(lo::optimizer_succeeded(rt.status));
  REQUIRE(lo::optimizer_succeeded(r1.status));
  for (int j = 0; j < 2; ++j) CHECK(std::abs(r1.point(j) - rt.point(j)) <= 1e-7);
}

// The criterion without x0 (its first inner fit from the model's start) reaches the marginal fit of the
// criterion from zeros.
TEST_CASE("engine discrete: the glmms' criterion without x0") {
  for (int distrib : {POISSON, BERNOULLI, NEGBIN2}) {
    const auto s = distrib == NEGBIN2 ? negbin_spec(600, 12, 401) : glm_spec(distrib, 600, 12, 401 + distrib);
    const auto m = le::build_row_model(s, distrib == NEGBIN2 ? 2 : 1, 7);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    const std::vector<double> u0 = {std::log(0.8)};
    lo::newton_optimizer<> outer;
    outer.stop_rule.tolerance = 1e-12;
    le::laplace_marginal_criterion<discrete_distribs> c0(m, pen, hyper, {}, {}, std::vector<double>(m.n_coordinates(), 0.0), tight());
    le::laplace_marginal_criterion<discrete_distribs> c1(m, pen, hyper, {}, {}, tight());
    const auto r0 = le::fit_marginal(c0, vec(u0), outer), r1 = le::fit_marginal(c1, vec(u0), outer);
    MESSAGE("distrib ", distrib, ": outer iterations from zeros ", r0.optimizer.iterations, ", from the start ",
            r1.optimizer.iterations, "; inner fits ", r0.counts.inner_fits, " and ", r1.counts.inner_fits);
    REQUIRE(lo::optimizer_succeeded(r0.optimizer.status));
    REQUIRE(lo::optimizer_succeeded(r1.optimizer.status));
    CHECK(std::abs(r1.optimizer.value - r0.optimizer.value) <= 1e-9 * std::abs(r0.optimizer.value));
    CHECK(std::abs(r1.optimizer.point(0) - r0.optimizer.point(0)) <= 1e-6);
  }
}

// The zero-truncated negbin2 glm and glmm of the non-finite-information test (mean intercept 5), and the
// negbin2 itself on the same data with its zeros, fitted from the model's own start (fit_inner without x0)
// under the default curvature: each converges, at the optimum of the fit under the observed curvature.
TEST_CASE("engine discrete: the zero-truncated negbin2 glm and glmm started without x0") {
  using clk = std::chrono::steady_clock;
  for (bool zt : {true, false})
    for (int G : {0, 12}) {
      const auto s = ztnb_spec(600, G, 401, zt);
      const auto m = le::build_row_model(s, 2, 7);
      std::vector<le::penalty_term> pen;
      std::vector<double> h;
      if (G > 0) pen = {group_gaussian_prior(s, 0, 0, 1.0)}, h = {0.8};
      auto run = [&]<class List>(List) {
        le::row_model_objective<List, lo::sparse_curvature_matrix> o(m, pen, h);
        const auto t0 = clk::now();
        const auto r = le::fit_inner(o, tight());
        const double sec = std::chrono::duration<double>(clk::now() - t0).count();
        le::row_model_objective<List, lo::sparse_curvature_matrix> obs(m, pen, h, le::row_curvature::observed);
        const auto q = le::fit_inner(obs, tight());
        MESSAGE(std::string(zt ? "zero-truncated" : "negbin2"), " G ", G, " from the start: status ", static_cast<int>(r.optimizer.status),
                " in ", r.optimizer.iterations, " iterations, ", sec, " s, f ", r.optimizer.value, " against ", q.optimizer.value,
                " (observed curvature, ", q.optimizer.iterations, " iterations)");
        REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
        REQUIRE(lo::optimizer_succeeded(q.optimizer.status));
        CHECK(std::abs(r.optimizer.value - q.optimizer.value) <= 1e-10 * std::abs(q.optimizer.value));
      };
      if (zt) run(ztnb_distribs{});
      else run(discrete_distribs{});
    }
}

// The expected information in the determinant on the canonical links: for Poisson with the log link and
// Bernoulli with the logit, the observed information of a unit is its expected information, so V_E = V with
// the same gradient and Hessian up to rounding (the two routes compute them by different formulas, the log-mass
// derivatives against the expected information and its derivatives). negbin2 (size modelled, its expected
// information the generic sum over the support): V_E's gradient and Hessian against central differences.
TEST_CASE("engine discrete: the expected information in the determinant, canonical links and negbin2") {
  const auto ex = le::marginal_determinant_information::expected;
  for (int distrib : {POISSON, BERNOULLI}) {
    const auto s = glm_spec(distrib, 600, 12, 401 + distrib);
    const auto m = le::build_row_model(s, 1, 7);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    const std::vector<double> x0(m.n_coordinates(), 0.0);
    double V[2], G[2], H[2];
    for (int k = 0; k < 2; ++k) {
      le::laplace_marginal_criterion<discrete_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
      if (k == 1) crit.set_determinant_information(ex);
      lo::optimizer_vector g("g", 1);
      lo::dense_curvature_matrix h("h", 1, 1);
      V[k] = crit.value_gradient_curvature(vec({std::log(0.8)}), g, h);
      G[k] = g(0), H[k] = h(0, 0);
    }
    MESSAGE(std::string(distrib == POISSON ? "poisson" : "bernoulli"), ": V ", V[0], " against ", V[1], " (difference ",
            V[1] - V[0], "), gradient ", G[0], " against ", G[1], ", Hessian ", H[0], " against ", H[1]);
    CHECK(std::abs(V[1] - V[0]) <= 1e-12 * std::abs(V[0]));
    CHECK(std::abs(G[1] - G[0]) <= 1e-10 * (1.0 + std::abs(G[0])));
    CHECK(std::abs(H[1] - H[0]) <= 1e-10 * (1.0 + std::abs(H[0])));
  }
  const auto s = negbin_spec(300, 8, 411);
  const auto m = le::build_row_model(s, 2, 7);
  std::vector<double> x0(m.n_coordinates(), 0.0);
  x0[0] = 0.8, x0[2] = 0.7;
  const auto c = check_criterion(m, {group_gaussian_prior(s, 0, 0, 1.0)}, {{log_link()}}, {2}, x0, {std::log(0.6), 0.6}, 1e-3, ex);
  CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
}
