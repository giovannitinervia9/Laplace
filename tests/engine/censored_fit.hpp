// The models, the references and the cases of the test_censored_*_fit.cpp units: the engine with censored_distrib (exact, left-, right-, and interval-censored observations,
// and per-unit truncation windows through unit_truncated_distrib):
//   - censored Weibull (mean and shape, log links, data field {upper});
//   - censored unit-truncated Gaussian (location and scale, identity and log links, data fields
//     {entry, exit, upper});
//   - censored Poisson (mean, log link, data field {upper}).
// Against independent references written here without Laplace interval code:
//   - objective value at a point near the truth, and gradient and observed curvature against
//     central differences;
//   - glm fit by the engine's inner Newton, checking that central differences of the reference
//     minus log-likelihood vanish at the fitted point;
//   - Laplace marginal criterion gradient and Hessian with a Gaussian group prior against
//     central differences;
//   - start without x0 (row_model_start_value) reaching the same glm point;
//   - check_observation_rows accepting the simulated samples;
//   - refusals: expected determinant information on a censored criterion, and a censored
//     Weibull with a response through a Box-Cox node.
// Host code: the kernels are launched by the library's functions.

#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/unit_truncated.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace censored_fit_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
using engine_test::group_gaussian_prior;
using engine_test::log_link;
using engine_test::rng;

using cens_weibull = ld::censored_distrib<ld::weibull_distrib>;
using cens_gauss = ld::censored_distrib<ld::unit_truncated_distrib<ld::gaussian1_distrib>>;
using cens_poisson = ld::censored_distrib<ld::poisson_distrib>;

enum : int { WEIBULL = 0, GAUSS = 1, POISSON = 2 };
inline const char* const case_name[] = {"censored weibull", "censored unit-truncated gaussian1", "censored poisson"};
inline constexpr int case_params[] = {2, 2, 1};

inline constexpr double inf = ld::distrib_infinity;
inline constexpr double sqrt2 = 1.41421356237309504880;
inline constexpr double log_2pi = 1.83787706640934548356;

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

inline le::pointwise_node node(int input, lb::scalar_bijector_map map) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = lb::scalar_bijector{map};
  return nd;
}

inline std::vector<lb::scalar_bijector_map> links(int k) {
  using M = lb::scalar_bijector_map;
  switch (k) {
    case WEIBULL: return {M::log, M::log};
    case GAUSS: return {M::identity, M::log};
    default: return {M::log};
  }
}

template <class F>
auto with_instance(int k, F f) {
  switch (k) {
    case WEIBULL: return f(ld::censored(ld::weibull_distrib{1.0, 1.0}));
    case GAUSS: return f(ld::censored(ld::unit_truncated(ld::gaussian1_distrib{0.0, 1.0})));
    default: return f(ld::censored(ld::poisson_distrib{1.0}));
  }
}

// Each predictor r reads an intercept (coordinate 2 r) and the covariate x uniform on (-1/2, 1/2)
// (coordinate 2 r + 1); predictor 0 also reads a group intercept when G > 0.
inline le::row_model_spec censored_spec(int k, int n, int G, std::uint64_t seed) {
  rng r(seed);
  const int R = case_params[k];
  le::row_model_spec s;
  s.n_predictors = R;
  s.distrib = 0;
  s.n_global = 2 * R;
  if (G > 0) s.n_groups = G, s.group_width = 1, s.group.resize(n);
  std::vector<double> x(n), one(n, 1.0), upper(n), entry(n), exit(n), u(std::max(G, 1));
  for (auto& v : u) v = 0.3 * r.norm();
  s.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.unif() - 0.5;
    // Assign consecutive blocks of 4 units across groups so every group receives every row kind.
    const double ug = G > 0 ? u[s.group[i] = (i / 4) % G] : 0.0;
    switch (k) {
      case WEIBULL: {
        const double m = std::exp(0.5 + 0.6 * x[i] + ug);
        const double sigma = std::exp(0.3 + 0.4 * x[i]);
        const double b = std::exp(std::log(m) - std::lgamma(1.0 + 1.0 / sigma));
        const double y = b * std::pow(-std::log(r.unif()), 1.0 / sigma);
        const int kind = i % 4;
        if (kind == 0) {
          s.y[i] = y, upper[i] = y;
        } else if (kind == 1) {
          const double c = 0.7 * m;
          if (y > c) s.y[i] = c, upper[i] = inf;
          else s.y[i] = y, upper[i] = y;
        } else if (kind == 2) {
          const double c = 0.8 * m;
          if (y <= c) s.y[i] = -inf, upper[i] = c;
          else s.y[i] = y, upper[i] = y;
        } else {
          const double lo = 0.5 * std::floor(2.0 * y);
          s.y[i] = lo, upper[i] = lo + 0.5;
        }
        break;
      }
      case GAUSS: {
        const double mu = 1.0 + 0.8 * x[i] + ug;
        const double sigma = std::exp(-0.2 + 0.4 * x[i]);
        entry[i] = (i % 2 == 1) ? mu - sigma * (0.2 + r.unif()) : -inf;
        exit[i] = (i % 5 == 0) ? mu + 2.5 * sigma : inf;
        double y;
        do y = mu + sigma * r.norm();
        while (!(y > entry[i] && y <= exit[i]));
        if (i % 4 == 3) {
          s.y[i] = y - 0.3, upper[i] = y + 0.4;
        } else {
          const double c = mu + 0.6 * sigma;
          if (y > c) s.y[i] = c, upper[i] = inf;
          else s.y[i] = y, upper[i] = y;
        }
        break;
      }
      default: {
        const double mu = std::exp(1.0 + 0.5 * x[i] + ug);
        const double u0 = r.unif();
        double p = std::exp(-mu), cdf = p;
        int y = 0;
        while (u0 > cdf && p > 0.0) {
          ++y;
          p *= mu / static_cast<double>(y);
          cdf += p;
        }
        if (i % 2 == 1 && y >= 4) {
          s.y[i] = 4.0, upper[i] = inf;
        } else if (i % 4 == 2) {
          const double lo = 2.0 * std::floor(static_cast<double>(y) / 2.0);
          s.y[i] = lo, upper[i] = lo + 1.0;
        } else {
          s.y[i] = static_cast<double>(y), upper[i] = static_cast<double>(y);
        }
        break;
      }
    }
  }
  for (int p = 0; p < R; ++p)
    s.design.push_back(le::design_column(p, one, 2 * p)), s.design.push_back(le::design_column(p, x, 2 * p + 1));
  if (G > 0) s.design.push_back(le::design_group_effect(s, 0, one, 0));
  const auto lk = links(k);
  s.param_value.assign(R, 0);
  for (int p = 0; p < R; ++p) {
    if (lk[p] == lb::scalar_bijector_map::identity) s.param_value[p] = p;
    else s.param_value[p] = R + static_cast<int>(s.nodes.size()), s.nodes.push_back(node(p, lk[p]));
  }
  if (k == GAUSS) {
    s.data_column = {entry, exit, upper};
    s.distrib_data = {0, 1, 2};
  } else {
    s.data_column = {upper};
    s.distrib_data = {0};
  }
  s.distrib_instance = with_instance(k, [](const auto& d) { return le::make_row_distrib_instance(d); });
  return s;
}

inline double norm_interval_prob(double a, double b, double mu, double sigma) {
  const bool a_inf = std::isinf(a) && a < 0.0;
  const bool b_inf = std::isinf(b) && b > 0.0;
  if (a_inf && b_inf) return 1.0;
  if (a_inf) return 0.5 * std::erfc(-(b - mu) / (sigma * sqrt2));
  if (b_inf) return 0.5 * std::erfc((a - mu) / (sigma * sqrt2));
  const double za = (a - mu) / sigma, zb = (b - mu) / sigma;
  if (za > 0.0) return 0.5 * (std::erfc(za / sqrt2) - std::erfc(zb / sqrt2));
  return 0.5 * (std::erfc(-zb / sqrt2) - std::erfc(-za / sqrt2));
}

// Minus the log-likelihood of a model without groups at coefficients c, written directly
// without Laplace interval code.
inline double minus_loglik(int k, const le::row_model_spec& s, const std::vector<double>& c) {
  const double* x = s.design[1].value.data();
  double f = 0.0;
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    const double lo = s.y[i];
    auto eta = [&](int p) { return c[2 * p] + c[2 * p + 1] * x[i]; };
    switch (k) {
      case WEIBULL: {
        const double hi = s.data_column[0][i];
        const double m = std::exp(eta(0));
        const double sigma = std::exp(eta(1));
        const double b = std::exp(std::log(m) - std::lgamma(1.0 + 1.0 / sigma));
        if (lo == hi) {
          const double r = lo / b;
          f -= std::log(sigma) - std::log(b) + (sigma - 1.0) * std::log(r) - std::pow(r, sigma);
        } else if (std::isinf(hi) && hi > 0.0) {
          const double t = lo > 0.0 ? std::pow(lo / b, sigma) : 0.0;
          f -= -t;
        } else if (!(lo > 0.0)) {
          const double t = std::pow(hi / b, sigma);
          f -= std::log(-std::expm1(-t));
        } else {
          const double t_lo = std::pow(lo / b, sigma);
          const double t_hi = std::pow(hi / b, sigma);
          f -= -t_lo + std::log(-std::expm1(-(t_hi - t_lo)));
        }
        break;
      }
      case GAUSS: {
        const double entry = s.data_column[0][i];
        const double exit = s.data_column[1][i];
        const double hi = s.data_column[2][i];
        const double mu = eta(0);
        const double sigma = std::exp(eta(1));
        const double log_pw = std::log(norm_interval_prob(entry, exit, mu, sigma));
        if (lo == hi) {
          const double z = (lo - mu) / sigma;
          f -= (-0.5 * z * z - std::log(sigma) - 0.5 * log_2pi) - log_pw;
        } else {
          const double a = std::max(lo, entry);
          const double b = std::min(hi, exit);
          f -= std::log(norm_interval_prob(a, b, mu, sigma)) - log_pw;
        }
        break;
      }
      default: {
        const double hi = s.data_column[0][i];
        const double mu = std::exp(eta(0));
        const double log_mu = std::log(mu);
        if (lo == hi) {
          f -= lo * log_mu - mu - std::lgamma(lo + 1.0);
        } else if (std::isinf(hi) && hi > 0.0) {
          const int start = static_cast<int>(std::ceil(std::max(0.0, lo)));
          double sum = 0.0;
          for (int m = start;; ++m) {
            const double term = std::exp(m * log_mu - mu - std::lgamma(m + 1.0));
            sum += term;
            if (m > mu && term <= 1e-17 * sum) break;
          }
          f -= std::log(sum);
        } else {
          const int start = static_cast<int>(std::ceil(std::max(0.0, lo)));
          const int stop = static_cast<int>(std::floor(hi));
          double sum = 0.0;
          for (int m = start; m <= stop; ++m) sum += std::exp(m * log_mu - mu - std::lgamma(m + 1.0));
          f -= std::log(sum);
        }
        break;
      }
    }
  }
  return f;
}

struct derivative_check {
  double grad_err = 0.0, grad_scale = 0.0, hess_err = 0.0, hess_scale = 0.0;
};

// The inner objective at x: its gradient against central differences of the value, its observed
// curvature against central differences of the gradient (steps h and h / 2, Richardson).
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
  return c;
}

// The Laplace criterion at u0 against central differences of its value and gradient.
template <class List>
derivative_check check_criterion(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<double>& x0,
                                 const std::vector<double>& u0, double h) {
  le::laplace_marginal_criterion<List> crit(m, pen, hyper, {}, {}, x0, tight());
  const int A = crit.n_outer();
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
      le::laplace_marginal_criterion<List> cp(m, pen, hyper, {}, {}, xhat0, tight()),
          cm(m, pen, hyper, {}, {}, xhat0, tight());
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
  return c;
}

inline std::vector<double> near_truth(int k) {
  switch (k) {
    case WEIBULL: return {0.4, 0.5, 0.2, 0.3};
    case GAUSS: return {0.9, 0.7, -0.1, 0.3};
    default: return {0.9, 0.4};
  }
}

inline std::vector<double> pack_unit_data(const le::row_model_spec& s) {
  const std::size_t n = s.y.size();
  const std::size_t Q = s.distrib_data.size();
  std::vector<double> data(n * Q);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < Q; ++j) data[i * Q + j] = s.data_column[s.distrib_data[j]][i];
  return data;
}

inline le::pointwise_node box_cox_node(int input, int col) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::box_cox_of_data;
  nd.input[0] = input;
  nd.data_column = col;
  return nd;
}

inline le::pointwise_node box_cox_jacobian_node(int input, int col) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::box_cox_log_jacobian;
  nd.input[0] = input;
  nd.data_column = col;
  return nd;
}

template <class List>
void objective_case(int k) {
  const auto s = censored_spec(k, 300, 0, 1101 + k);
  const auto m = le::build_row_model(s, case_params[k], 7);
  const auto x = near_truth(k);
  le::row_model_objective<List, lo::dense_curvature_matrix> o(m, {});
  lo::optimizer_vector g("g", x.size());
  const double v = o.value_gradient(vec(x), g);
  const double ref = minus_loglik(k, s, x);
  const auto c = check_objective<List>(m, {}, x, 1e-3);
  MESSAGE(std::string(case_name[k]), ": value ", v, " against ", ref, " (relative ",
          std::abs(v - ref) / std::abs(ref), "), gradient error ", c.grad_err, " of ", c.grad_scale,
          ", curvature error ", c.hess_err, " of ", c.hess_scale);
  CHECK(std::abs(v - ref) <= 1e-14 * std::abs(ref));
  CHECK(c.grad_err <= 5e-10 * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= 4e-12 * (1.0 + c.hess_scale));
}

template <class List>
void glm_case(int k) {
  const auto s = censored_spec(k, 2000, 0, 1201 + k);
  const auto m = le::build_row_model(s, case_params[k], 16);
  le::row_model_objective<List, lo::sparse_curvature_matrix> o(m, {});
  const auto r = le::fit_inner(o, vec(near_truth(k)), tight()).optimizer;
  REQUIRE(lo::optimizer_succeeded(r.status));
  const int N = m.n_coordinates();
  std::vector<double> c(N);
  for (int j = 0; j < N; ++j) c[j] = r.point(j);
  double dmax = 0.0, f0 = minus_loglik(k, s, c);
  for (int j = 0; j < N; ++j) {
    double d[2];
    for (int t = 0; t < 2; ++t) {
      const double h = t == 0 ? 1e-4 : 5e-5;
      std::vector<double> cp = c, cm = c;
      cp[j] += h, cm[j] -= h;
      d[t] = (minus_loglik(k, s, cp) - minus_loglik(k, s, cm)) / (2.0 * h);
    }
    dmax = std::max(dmax, std::abs((4.0 * d[1] - d[0]) / 3.0));
  }
  MESSAGE(std::string(case_name[k]), ": ", r.iterations, " iterations, status ", static_cast<int>(r.status),
          ", -loglik ", f0, ", largest difference quotient at the engine's point ", dmax);
  CHECK(dmax <= 1e-8 * (1.0 + std::abs(f0)));
}

template <class List>
void criterion_case(int k) {
  const auto s = censored_spec(k, 400, 8, 1301 + k);
  const auto m = le::build_row_model(s, case_params[k], 7);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  std::vector<double> x0 = near_truth(k);
  x0.resize(m.n_coordinates(), 0.0);
  const auto c = check_criterion<List>(m, pen, hyper, x0, {std::log(0.4)}, 1e-3);
  MESSAGE(std::string(case_name[k]), ": criterion gradient error ", c.grad_err, " of ", c.grad_scale,
          ", Hessian error ", c.hess_err, " of ", c.hess_scale);
  CHECK(c.grad_err <= 3e-9 * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= 5e-11 * (1.0 + c.hess_scale));
}

template <class List>
void start_case(int k) {
  const auto s = censored_spec(k, 2000, 0, 1201 + k);
  const auto m = le::build_row_model(s, case_params[k], 16);
  const int N = m.n_coordinates();
  const auto x = le::row_model_start_value<List>(m);
  REQUIRE(static_cast<int>(x.size()) == N);
  le::row_model_objective<List, lo::sparse_curvature_matrix> o(m, {});
  const auto rt = le::fit_inner(o, vec(near_truth(k)), tight()).optimizer;
  const auto r1 = le::fit_inner(o, tight()).optimizer;
  REQUIRE(lo::optimizer_succeeded(rt.status));
  REQUIRE(lo::optimizer_succeeded(r1.status));
  double worst = 0.0;
  for (int j = 0; j < N; ++j) worst = std::max(worst, std::abs(r1.point(j) - rt.point(j)) / (1.0 + std::abs(rt.point(j))));
  MESSAGE(std::string(case_name[k]), ": start ", x[0], " ..., from the start ", r1.iterations,
          " iterations, from near the truth ", rt.iterations, ", worst relative difference ", worst);
  CHECK(worst <= 1e-6);
}

inline void rows_case(int k) {
  const auto s = censored_spec(k, 400, 8, 1301 + k);
  const auto data = pack_unit_data(s);
  with_instance(k, [&](const auto& d) { CHECK_NOTHROW(ld::check_observation_rows(d, s.y, data)); });
}

// Expected determinant information is refused on a censored criterion.
template <class List>
void expected_determinant_refused_case(int k) {
  const auto s = censored_spec(k, 400, 8, 1301 + k);
  const auto m = le::build_row_model(s, case_params[k], 7);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  std::vector<double> x0 = near_truth(k);
  x0.resize(m.n_coordinates(), 0.0);
  le::laplace_marginal_criterion<List> crit(m, pen, hyper, {}, {}, x0, tight());
  CHECK_THROWS_AS(crit.set_determinant_information(le::marginal_determinant_information::expected),
                  std::invalid_argument);
}

}  // namespace censored_fit_test

// The row kernels of the three laws, each compiled once in test_engine_inst_censored_*.cpp (engine_instances.hpp).
LAPLACE_TEST_ENGINE_ALL(extern, censored_fit_test::cens_weibull, false)
LAPLACE_TEST_ENGINE_ALL(extern, censored_fit_test::cens_gauss, false)
LAPLACE_TEST_ENGINE_ALL(extern, censored_fit_test::cens_poisson, false)
