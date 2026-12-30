// A censored power exponential with optional per-unit truncation windows through the inner fit.
// Checks the objective value, gradient and observed curvature against independent references,
// and checks that the inner fit reaches a stationary point of the reference minus log-likelihood.
#include "censored_fit.hpp"

#include <laplace/distrib/powerexp.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace censored_fit_test;

namespace {

using cens_powerexp = ld::censored_distrib<ld::unit_truncated_distrib<ld::powerexp_distrib>>;
using powerexp_distribs = le::distrib_list<cens_powerexp>;

le::row_model_spec powerexp_spec(int n, bool windows, std::uint64_t seed) {
  rng r(seed);
  le::row_model_spec s;
  s.n_predictors = 3;
  s.distrib = 0;
  s.n_global = 4;
  std::vector<double> x(n), one(n, 1.0), entry(n), exit(n), upper(n);
  s.y.resize(n);
  const double sigma = std::exp(-0.2);
  for (int i = 0; i < n; ++i) {
    x[i] = r.unif() - 0.5;
    const double mu = 1.0 + 0.8 * x[i];
    const ld::powerexp_distrib d{mu, sigma, 2.5};
    entry[i] = (windows && i % 2 == 1) ? mu - sigma * (0.5 + r.unif()) : -inf;
    exit[i] = (windows && i % 5 == 0) ? mu + 2.0 * sigma : inf;
    double y;
    do y = d.quantile(r.unif());
    while (!(y > entry[i] && y <= exit[i]));
    const int kind = i % 4;
    if (kind == 0) {
      s.y[i] = y;
      upper[i] = y;
    } else if (kind == 1) {
      const double lim = mu + 0.4 * sigma;
      if (y > lim) s.y[i] = lim, upper[i] = inf;
      else s.y[i] = y, upper[i] = y;
    } else if (kind == 2) {
      const double lim = mu - 0.4 * sigma;
      if (y < lim && lim > entry[i]) s.y[i] = -inf, upper[i] = lim;
      else s.y[i] = y, upper[i] = y;
    } else {
      s.y[i] = std::max(y - 0.3, entry[i]);
      upper[i] = std::min(y + 0.4, exit[i]);
    }
  }
  s.design.push_back(le::design_column(0, one, 0));
  s.design.push_back(le::design_column(0, x, 1));
  s.design.push_back(le::design_column(1, one, 2));
  s.design.push_back(le::design_column(2, one, 3));
  s.param_value = {0, 3, 4};
  s.nodes.push_back(node(1, lb::scalar_bijector_map::log));
  s.nodes.push_back(node(2, lb::scalar_bijector_map::log));
  s.data_column = {entry, exit, upper};
  s.distrib_data = {0, 1, 2};
  s.distrib_instance =
      le::make_row_distrib_instance(ld::censored(ld::unit_truncated(ld::powerexp_distrib{0.0, 1.0, 2.0})));
  return s;
}

double gamma_p_series(double a, double t) {
  if (t <= 0.0) return 0.0;
  if (t > 700.0) return 1.0;
  double term = std::exp(a * std::log(t) - t - std::lgamma(a + 1.0));
  double sum = term;
  for (int n = 1; n < 500; ++n) {
    term *= t / (a + static_cast<double>(n));
    sum += term;
    if (sum == 0.0 || term < 1e-18 * sum) break;
  }
  return sum;
}

double powerexp_cdf(double y, double mu, double ss, double p) {
  if (std::isinf(y)) return y < 0.0 ? 0.0 : 1.0;
  const double z = (y - mu) / ss;
  if (z == 0.0) return 0.5;
  const double P = gamma_p_series(1.0 / p, std::pow(std::abs(z), p));
  return 0.5 + (z > 0.0 ? 0.5 * P : -0.5 * P);
}

// Minus the log-likelihood at coefficients c, written directly without Laplace distribution code.
double powerexp_minus_loglik(const le::row_model_spec& s, const std::vector<double>& c) {
  const double* x = s.design[1].value.data();
  const double sigma = std::exp(c[2]);
  const double p = std::exp(c[3]);
  const double lg1 = std::lgamma(1.0 / p);
  const double lg3 = std::lgamma(3.0 / p);
  const double ss = sigma * std::exp(0.5 * (lg1 - lg3));
  const double log_norm = std::log(p) - std::log(2.0 * ss) - lg1;
  double f = 0.0;
  for (std::size_t i = 0; i < s.y.size(); ++i) {
    const double mu = c[0] + c[1] * x[i];
    const double entry = s.data_column[0][i];
    const double exit = s.data_column[1][i];
    const double upper = s.data_column[2][i];
    const double lo = s.y[i];
    const double log_pw = std::log(powerexp_cdf(exit, mu, ss, p) - powerexp_cdf(entry, mu, ss, p));
    if (lo == upper) {
      const double z = (lo - mu) / ss;
      f -= (log_norm - std::pow(std::abs(z), p)) - log_pw;
    } else {
      const double a = std::max(lo, entry);
      const double b = std::min(upper, exit);
      f -= std::log(powerexp_cdf(b, mu, ss, p) - powerexp_cdf(a, mu, ss, p)) - log_pw;
    }
  }
  return f;
}

template <class F>
double five_point_diff(F&& f, const std::vector<double>& x, int j, double h) {
  auto at = [&](double delta) {
    std::vector<double> xt = x;
    xt[j] += delta;
    return f(xt);
  };
  return (-at(2.0 * h) + 8.0 * at(h) - 8.0 * at(-h) + at(-2.0 * h)) / (12.0 * h);
}

void powerexp_case(bool windows, std::uint64_t seed) {
  const std::string label = windows ? "with windows" : "without windows";
  const auto s = powerexp_spec(600, windows, seed);
  const auto m = le::build_row_model(s, 3, 16);
  const int N = m.n_coordinates();
  le::row_model_objective<powerexp_distribs, lo::sparse_curvature_matrix> o(m, {});

  // The derivatives are compared at a shape above 4, where the differences do not meet the kink of the density at mu.
  std::vector<double> x0 = {0.9, 0.7, -0.1, std::log(4.5)};
  lo::optimizer_vector g("g", N);
  lo::sparse_curvature_matrix H;
  const double v = o.value_gradient_curvature(vec(x0), g, H);
  const double ref = powerexp_minus_loglik(s, x0);

  std::vector<double> g0(g.data(), g.data() + N);
  std::vector<double> H0(static_cast<std::size_t>(N) * static_cast<std::size_t>(N), 0.0);
  for (int col = 0; col < N; ++col) {
    for (int q = H.col_ptr[col]; q < H.col_ptr[col + 1]; ++q) {
      const int row = H.row_idx[q];
      H0[row + static_cast<std::size_t>(N) * col] = H.values[q];
      H0[col + static_cast<std::size_t>(N) * row] = H.values[q];
    }
  }

  const double h = 1e-3;
  double grad_err = 0.0, grad_scale = 0.0, hess_err = 0.0, hess_scale = 0.0;
  auto ref_fn = [&](const std::vector<double>& c) { return powerexp_minus_loglik(s, c); };
  auto grad_at = [&](const std::vector<double>& x, int j, double delta) {
    std::vector<double> xt = x;
    xt[j] += delta;
    (void)o.value_gradient(vec(xt), g);
    return std::vector<double>(g.data(), g.data() + N);
  };
  for (int j = 0; j < N; ++j) {
    const double dg_ref = five_point_diff(ref_fn, x0, j, h);
    grad_err = std::max(grad_err, std::abs(dg_ref - g0[j]));
    grad_scale = std::max(grad_scale, std::abs(g0[j]));

    const auto gp2 = grad_at(x0, j, 2.0 * h);
    const auto gp1 = grad_at(x0, j, h);
    const auto gm1 = grad_at(x0, j, -h);
    const auto gm2 = grad_at(x0, j, -2.0 * h);
    for (int b = 0; b < N; ++b) {
      const double dH = (-gp2[b] + 8.0 * gp1[b] - 8.0 * gm1[b] + gm2[b]) / (12.0 * h);
      const double hij = H0[b + static_cast<std::size_t>(N) * j];
      hess_err = std::max(hess_err, std::abs(dH - hij));
      hess_scale = std::max(hess_scale, std::abs(hij));
    }
  }
  MESSAGE("censored powerexp (", label, "): value ", v, " against ", ref, " (relative ",
          std::abs(v - ref) / std::abs(ref), "), gradient error ", grad_err, " of ", grad_scale,
          ", curvature error ", hess_err, " of ", hess_scale);
  CHECK(std::abs(v - ref) <= 1e-11 * std::abs(ref));
  CHECK(grad_err <= 1e-7 * grad_scale);
  CHECK(hess_err <= 1e-6 * hess_scale);

  x0[3] = std::log(2.2);
  const auto r = le::fit_inner(o, vec(x0), tight()).optimizer;
  REQUIRE(lo::optimizer_succeeded(r.status));
  std::vector<double> c(N);
  for (int j = 0; j < N; ++j) c[j] = r.point(j);
  double dmax = 0.0;
  for (int j = 0; j < N; ++j) {
    const double dj = std::abs(five_point_diff(ref_fn, c, j, h));
    dmax = std::max(dmax, dj);
    CHECK(dj < 1e-5);
  }
  MESSAGE("censored powerexp (", label, "): ", r.iterations, " iterations, point (", c[0], ", ", c[1], ", ", c[2],
          ", ", c[3], "), largest five-point difference ", dmax);
}

}  // namespace

TEST_CASE("engine censored fit: powerexp with windows, derivatives and inner fit") { powerexp_case(true, 71); }

TEST_CASE("engine censored fit: powerexp without windows, derivatives and inner fit") { powerexp_case(false, 72); }
