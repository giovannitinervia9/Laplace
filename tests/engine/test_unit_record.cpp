// The engine with a distrib instance held by the model (row_model_spec::distrib_instance) and the unit's
// record (the response, then the distrib's data fields), on the four wrappers that carry more than their
// parameters:
//   - a truncated Gaussian with common bounds, and a zero-truncated binomial whose size per unit is the
//     parent's data field, forwarded by the wrapper;
//   - a gamma read through the log map (transformed), so y = log X;
//   - a gamma with its mean held (fixed_distrib holding the parameter that precedes the free one);
//   - a zero-adjusted gamma (atom_mixture_distrib), whose log-ratio coordinate is a parameter after the
//     parent's.
// For each, against references that do not go through the engine:
//   - the inner objective's value at a point against the unit's log-density written here with the
//     parent's own logpdf or logpmf and the wrapper's formula (the Gaussian normalizer with erfc, the
//     binomial's mass at zero, the log map's Jacobian, the held mean, the mixture weight);
//   - the gradient and the observed curvature against central differences of the value and of the
//     gradient;
//   - a glm fitted by the engine's inner Newton, at whose point the central differences of the
//     log-likelihood written here vanish;
//   - with a Gaussian prior on a group intercept, the Laplace criterion's gradient and Hessian against
//     central differences (the order-three and order-four passes build the unit's law the same way).
// And the refusal of an instance of another distrib, and of a wrapper given none. Host code: the kernels are
// launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/transformed.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
using namespace engine_test;

using trunc_gauss = ld::truncated_distrib<ld::gaussian1_distrib>;
using trunc_binom = ld::truncated_distrib<ld::binomial_distrib>;
using log_gamma = ld::transformed_distrib<ld::gamma1_distrib>;
using held_mean_gamma = ld::fixed_distrib<ld::gamma1_distrib, ld::coord_of<ld::gamma1_distrib>("mu")>;
using zero_gamma = ld::atom_mixture_distrib<ld::gamma1_distrib, ld::adjusted>;
using wrapper_distribs = le::distrib_list<trunc_gauss, trunc_binom, log_gamma, held_mean_gamma, zero_gamma>;
enum : int { TRUNC_GAUSS = 0, TRUNC_BINOM = 1, LOG_GAMMA = 2, HELD_MEAN = 3, ZERO_GAMMA = 4 };
const char* case_name[] = {"truncated gaussian1", "zero-truncated binomial", "gamma1 under the log map",
                           "gamma1 with its mean held", "zero-adjusted gamma1"};
const int case_params[] = {2, 1, 2, 1, 3};

constexpr double trunc_lower = -0.5, trunc_upper = 3.0, held_mu = 2.0;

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

le::pointwise_node node(int input, lb::scalar_bijector_map map) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = lb::scalar_bijector{map};
  return nd;
}

double expit(double e) { return 1.0 / (1.0 + std::exp(-e)); }

double draw_gamma(rng& r, double k) {  // any k > 0: Marsaglia and Tsang, boosted below 1
  if (k >= 1.0) return r.gamma(k);
  return r.gamma(k + 1.0) * std::pow(r.unif(), 1.0 / k);
}

// The links of each case's predictors, in order: mu / logit p / mu / phi / mu, then the scale, then the
// mixture coordinate.
std::vector<lb::scalar_bijector_map> links(int k) {
  using M = lb::scalar_bijector_map;
  switch (k) {
    case TRUNC_GAUSS: return {M::identity, M::log};
    case TRUNC_BINOM: return {M::logit};
    case LOG_GAMMA: return {M::log, M::log};
    case HELD_MEAN: return {M::log};
    default: return {M::log, M::log, M::identity};
  }
}

// f applied to case k's instance, the wrapper built by its own factory
template <class F>
auto with_instance(int k, F f) {
  switch (k) {
    case TRUNC_GAUSS: return f(ld::truncated(ld::gaussian1_distrib{0.0, 1.0}, trunc_lower, trunc_upper));
    case TRUNC_BINOM: return f(ld::truncated(ld::binomial_distrib{0.5, 10.0}, 0.5, ld::distrib_infinity));
    case LOG_GAMMA: return f(ld::transformed(ld::gamma1_distrib{1.0, 0.5}, lb::scalar_bijector{lb::scalar_bijector_map::log}));
    case HELD_MEAN: return f(ld::fixed<ld::coord_of<ld::gamma1_distrib>("mu")>(ld::gamma1_distrib{held_mu, 0.5}, held_mu));
    default: return f(zero_gamma{.parent = ld::gamma1_distrib{1.0, 0.5}, .atom_alr = {0.0}, .point = {0.0}});
  }
}

// Each predictor r reads an intercept (coordinate 2 r) and the covariate x (2 r + 1); predictor 0 also a
// group intercept when G > 0. The instance the model holds is the wrapper built by its own factory.
le::row_model_spec wrapper_spec(int k, int n, int G, std::uint64_t seed) {
  rng r(seed);
  const int R = case_params[k];
  le::row_model_spec s;
  s.n_predictors = R;
  s.distrib = k;
  s.n_global = 2 * R;
  if (G > 0) s.n_groups = G, s.group_width = 1, s.group.resize(n);
  std::vector<double> x(n), one(n, 1.0), size(n), u(std::max(G, 1));
  for (auto& v : u) v = 0.3 * r.norm();
  s.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.unif() - 0.5;
    const double ug = G > 0 ? u[s.group[i] = static_cast<int>(r.next() % G)] : 0.0;
    switch (k) {
      case TRUNC_GAUSS: {
        const double mu = 1.0 + 0.8 * x[i] + ug, sigma = std::exp(-0.2 + 0.4 * x[i]);
        double y;
        do y = mu + sigma * r.norm();
        while (y < trunc_lower || y > trunc_upper);
        s.y[i] = y;
        break;
      }
      case TRUNC_BINOM: {
        size[i] = 1.0 + static_cast<double>(r.next() % 10);
        const double p = expit(-0.5 + 1.2 * x[i] + ug);
        int y;
        do {
          y = 0;
          for (int t = 0; t < static_cast<int>(size[i]); ++t) y += r.unif() < p ? 1 : 0;
        } while (y == 0);
        s.y[i] = y;
        break;
      }
      case LOG_GAMMA: {
        const double mu = std::exp(0.5 + 0.6 * x[i] + ug), phi = std::exp(-1.0 + 0.5 * x[i]);
        s.y[i] = std::log(mu * phi * draw_gamma(r, 1.0 / phi));
        break;
      }
      case HELD_MEAN: {
        const double phi = std::exp(-1.0 + 0.8 * x[i] + ug);
        s.y[i] = held_mu * phi * draw_gamma(r, 1.0 / phi);
        break;
      }
      default: {
        const double mu = std::exp(0.3 + 0.5 * x[i] + ug), phi = std::exp(-1.0), a = -1.0 + 1.5 * x[i];
        s.y[i] = r.unif() < expit(a) ? 0.0 : mu * phi * draw_gamma(r, 1.0 / phi);
        break;
      }
    }
  }
  for (int p = 0; p < R; ++p) s.design.push_back(le::design_column(p, one, 2 * p)), s.design.push_back(le::design_column(p, x, 2 * p + 1));
  if (G > 0) s.design.push_back(le::design_group_effect(s, 0, one, 0));
  const auto lk = links(k);
  s.param_value.assign(R, 0);
  for (int p = 0; p < R; ++p) {
    if (lk[p] == lb::scalar_bijector_map::identity) s.param_value[p] = p;
    else s.param_value[p] = R + static_cast<int>(s.nodes.size()), s.nodes.push_back(node(p, lk[p]));
  }
  if (k == TRUNC_BINOM) s.data_column = {size}, s.distrib_data = {0};
  s.distrib_instance = with_instance(k, [](const auto& d) { return le::make_row_distrib_instance(d); });
  return s;
}

// minus the log-likelihood of a model without groups at the coefficients c, written here from the
// parents' own logpdf and logpmf and each wrapper's formula
double wrapper_minus_loglik(int k, const le::row_model_spec& s, const std::vector<double>& c) {
  const double* x = s.design[1].value.data();
  double f = 0.0;
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    const double y = s.y[i];
    auto eta = [&](int p) { return c[2 * p] + c[2 * p + 1] * x[i]; };
    switch (k) {
      case TRUNC_GAUSS: {
        const double mu = eta(0), sigma = std::exp(eta(1));
        const double z = std::erfc(-(trunc_upper - mu) / (sigma * std::sqrt(2.0))) / 2.0 -
                         std::erfc(-(trunc_lower - mu) / (sigma * std::sqrt(2.0))) / 2.0;
        f -= ld::gaussian1_distrib{mu, sigma}.logpdf(y) - std::log(z);
        break;
      }
      case TRUNC_BINOM: {
        const double p = expit(eta(0)), n = s.data_column[0][i];
        f -= ld::binomial_distrib{p, n}.logpmf(y) - std::log1p(-std::pow(1.0 - p, n));
        break;
      }
      case LOG_GAMMA:
        f -= ld::gamma1_distrib{std::exp(eta(0)), std::exp(eta(1))}.logpdf(std::exp(y)) + y;
        break;
      case HELD_MEAN: f -= ld::gamma1_distrib{held_mu, std::exp(eta(0))}.logpdf(y); break;
      default: {
        const double a = eta(2), l0 = a - std::log1p(std::exp(a)), l1 = -std::log1p(std::exp(a));
        f -= y == 0.0 ? l0 : l1 + ld::gamma1_distrib{std::exp(eta(0)), std::exp(eta(1))}.logpdf(y);
        break;
      }
    }
  }
  return f;
}

struct derivative_check {
  double grad_err = 0.0, grad_scale = 0.0, hess_err = 0.0, hess_scale = 0.0;
};

// the inner objective at x: its gradient against central differences of the value, its observed
// curvature against central differences of the gradient (steps h and h / 2, Richardson)
derivative_check check_objective(const le::row_model& m, const std::vector<le::penalty_term>& pen, const std::vector<double>& x,
                                 double h) {
  const int N = m.n_coordinates();
  le::row_model_objective<wrapper_distribs, lo::dense_curvature_matrix> o(m, pen, {}, le::row_curvature::observed);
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

// the Laplace criterion at u0 against central differences of its value and gradient
derivative_check check_criterion(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<double>& x0,
                                 const std::vector<double>& u0, double h) {
  le::laplace_marginal_criterion<wrapper_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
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
      le::laplace_marginal_criterion<wrapper_distribs> cp(m, pen, hyper, {}, {}, xhat0, tight()),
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

// a point near the simulation's coefficients, every predictor's intercept and slope
std::vector<double> near_truth(int k) {
  switch (k) {
    case TRUNC_GAUSS: return {0.9, 0.7, -0.1, 0.3};
    case TRUNC_BINOM: return {-0.4, 1.0};
    case LOG_GAMMA: return {0.4, 0.5, -0.9, 0.4};
    case HELD_MEAN: return {-0.9, 0.7};
    default: return {0.2, 0.4, -0.9, 0.1, -0.9, 1.3};
  }
}

}  // namespace

TEST_CASE("engine unit record: the wrappers' value against their log-density written here, gradient and curvature against differences") {
  for (int k = 0; k < 5; ++k) {
    const auto s = wrapper_spec(k, 300, 0, 1101 + k);
    const auto m = le::build_row_model(s, case_params[k], 7);
    const auto x = near_truth(k);
    le::row_model_objective<wrapper_distribs, lo::dense_curvature_matrix> o(m, {});
    lo::optimizer_vector g("g", x.size());
    const double v = o.value_gradient(vec(x), g);
    const double ref = wrapper_minus_loglik(k, s, x);
    const auto c = check_objective(m, {}, x, 1e-3);
    MESSAGE(std::string(case_name[k]), ": value ", v, " against ", ref, " (relative ", std::abs(v - ref) / std::abs(ref),
            "), gradient error ", c.grad_err, " of ", c.grad_scale, ", curvature error ", c.hess_err, " of ", c.hess_scale);
    CHECK(std::abs(v - ref) <= 1e-14 * std::abs(ref));  // largest 8.9e-16 (gcc 1, 8, 16 threads, CUDA)
    CHECK(c.grad_err <= 5e-10 * (1.0 + c.grad_scale));  // largest 2.3e-11 relative
    CHECK(c.hess_err <= 4e-12 * (1.0 + c.hess_scale));  // largest 2.0e-13 relative
  }
}

TEST_CASE("engine unit record: the wrappers' glms fitted by the engine, at a stationary point of the log-likelihood written here") {
  for (int k = 0; k < 5; ++k) {
    const auto s = wrapper_spec(k, 2000, 0, 1201 + k);
    const auto m = le::build_row_model(s, case_params[k], 16);
    le::row_model_objective<wrapper_distribs, lo::sparse_curvature_matrix> o(m, {});
    const auto r = le::fit_inner(o, vec(near_truth(k)), tight()).optimizer;
    REQUIRE(lo::optimizer_succeeded(r.status));
    const int N = m.n_coordinates();
    std::vector<double> c(N);
    for (int j = 0; j < N; ++j) c[j] = r.point(j);
    // central differences (h and h / 2, Richardson) of the log-likelihood written here, at the engine's point
    double dmax = 0.0, f0 = wrapper_minus_loglik(k, s, c);
    for (int j = 0; j < N; ++j) {
      double d[2];
      for (int t = 0; t < 2; ++t) {
        const double h = t == 0 ? 1e-4 : 5e-5;
        std::vector<double> cp = c, cm = c;
        cp[j] += h, cm[j] -= h;
        d[t] = (wrapper_minus_loglik(k, s, cp) - wrapper_minus_loglik(k, s, cm)) / (2.0 * h);
      }
      dmax = std::max(dmax, std::abs((4.0 * d[1] - d[0]) / 3.0));
    }
    MESSAGE(std::string(case_name[k]), ": ", r.iterations, " iterations, status ", static_cast<int>(r.status), ", -loglik ", f0,
            ", largest difference quotient at the engine's point ", dmax);
    CHECK(dmax <= 1e-8 * (1.0 + std::abs(f0)));  // largest 6.6e-10 relative
  }
}

TEST_CASE("engine unit record: the wrappers with a group prior, the Laplace criterion against differences") {
  for (int k = 0; k < 5; ++k) {
    const auto s = wrapper_spec(k, 400, 8, 1301 + k);
    const auto m = le::build_row_model(s, case_params[k], 7);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    std::vector<double> x0 = near_truth(k);
    x0.resize(m.n_coordinates(), 0.0);
    const auto c = check_criterion(m, pen, hyper, x0, {std::log(0.4)}, 1e-3);
    MESSAGE(std::string(case_name[k]), ": criterion gradient error ", c.grad_err, " of ", c.grad_scale, ", Hessian error ", c.hess_err,
            " of ", c.hess_scale);
    CHECK(c.grad_err <= 3e-9 * (1.0 + c.grad_scale));  // largest 1.5e-10 relative
    CHECK(c.hess_err <= 5e-11 * (1.0 + c.hess_scale));  // largest 2.7e-12 relative
  }
}

TEST_CASE("engine unit record: an instance of another distrib, or none for a wrapper, is refused") {
  auto s = wrapper_spec(TRUNC_GAUSS, 50, 0, 1401);
  s.distrib_instance = le::make_row_distrib_instance(ld::gaussian1_distrib{0.0, 1.0});
  const auto m = le::build_row_model(s, 2, 7);
  std::string what;
  try {
    le::row_model_objective<wrapper_distribs, lo::dense_curvature_matrix> o(m, {});
  } catch (const std::invalid_argument& e) {
    what = e.what();
  }
  MESSAGE(what);
  CHECK(what.find("not of the distrib the model names") != std::string::npos);
  Kokkos::View<double*, le::row_model_view::mem> x("x", m.n_coordinates());
  le::row_assembly out;
  CHECK_THROWS_AS(le::assemble_row_model<wrapper_distribs>(m, x, le::row_quantity::value, out), std::invalid_argument);
  // a wrapper given no instance: D{} would be a window of zero width, so it is refused with the reason
  s.distrib_instance = {};
  const auto m0 = le::build_row_model(s, 2, 7);
  std::string none;
  try {
    le::row_model_objective<wrapper_distribs, lo::dense_curvature_matrix> o(m0, {});
  } catch (const std::invalid_argument& e) {
    none = e.what();
  }
  MESSAGE(none);
  CHECK(none.find("the distrib at index 0 of the list holds more than its parameters and data fields: give "
                  "row_model_spec::distrib_instance") != std::string::npos);
  CHECK_THROWS_AS(le::assemble_row_model<wrapper_distribs>(m0, x, le::row_quantity::value, out), std::invalid_argument);
}

// The start without x0 (row_model_start_value) through each wrapper: theta^(0) is the wrapper's own start
// from the sample, read back with distrib_param_values (the free slot only for the held mean, the parent's
// parameters then the log-ratio for the mixture), each through its link onto its predictor's intercept, the
// slopes 0; the glm fitted from it reaches the point of the fit from near the simulation's coefficients.
TEST_CASE("engine unit record: the wrappers' glms started without x0") {
  for (int k = 0; k < 5; ++k) {
    const auto s = wrapper_spec(k, 2000, 0, 1201 + k);
    const auto m = le::build_row_model(s, case_params[k], 16);
    const int N = m.n_coordinates();
    const auto x = le::row_model_start_value<wrapper_distribs>(m);
    REQUIRE(static_cast<int>(x.size()) == N);
    const std::vector<double> data = k == TRUNC_BINOM ? s.data_column[0] : std::vector<double>{};
    const auto theta = with_instance(k, [&](const auto& d) {
      const auto a = ld::distrib_param_values(ld::distrib_start_value(d, s.y, data));
      return std::vector<double>(a.begin(), a.end());
    });
    REQUIRE(static_cast<int>(theta.size()) == case_params[k]);
    const auto lk = links(k);
    std::vector<double> want(N, 0.0);
    for (int p = 0; p < case_params[k]; ++p) want[2 * p] = lb::scalar_bijector{lk[p]}.forward(theta[p]);
    // the units are summed in the model's order, which is not the data's: the last bits move
    for (int j = 0; j < N; ++j) CHECK(std::abs(x[j] - want[j]) <= 1e-13 * (1.0 + std::abs(want[j])));
    le::row_model_objective<wrapper_distribs, lo::sparse_curvature_matrix> o(m, {});
    const auto rt = le::fit_inner(o, vec(near_truth(k)), tight()).optimizer;
    const auto r1 = le::fit_inner(o, tight()).optimizer;
    MESSAGE(std::string(case_name[k]), ": start ", x[0], " ... (theta0 ", theta[0], "), from the start ", r1.iterations,
            " iterations, from near the truth ", rt.iterations);
    REQUIRE(lo::optimizer_succeeded(rt.status));
    REQUIRE(lo::optimizer_succeeded(r1.status));
    for (int j = 0; j < N; ++j) CHECK(std::abs(r1.point(j) - rt.point(j)) <= 1e-7 * (1.0 + std::abs(rt.point(j))));
  }
}
