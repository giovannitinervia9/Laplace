// Exact REML check for a 2-dimensional Gaussian linear mixed model with known Sigma:
// (1) one shared group effect across both components, and
// (2) two correlated group effects with an unstructured 2x2 covariance prior.
#include "vector_fit_common.hpp"

#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <cmath>
#include <numbers>
#include <vector>

namespace {

using namespace vector_fit_test;

constexpr double bound_reml = 1e-14;

using reml_distribs = le::distrib_list<mvg1_t>;

// Exact dense REML value:
//   V = ((2n - 4) log(2 pi) + log|W| + log|X' W^-1 X| + r' W^-1 r) / 2
// with y stacked (2n), X (2n x 4), W = I_n (x) Sigma + Z D Z' (2n x 2n).
double exact_reml(const std::vector<double>& y, const std::vector<double>& x, const std::vector<int>& group,
                  const double Sigma[4], const double S_group[4]) {
  const int n = static_cast<int>(x.size());
  const int M = 2 * n;

  std::vector<double> W(static_cast<std::size_t>(M) * M, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        W[static_cast<std::size_t>(2 * i + a) * M + (2 * i + b)] += Sigma[a * 2 + b];
    for (int j = 0; j < n; ++j) {
      if (group[static_cast<std::size_t>(i)] != group[static_cast<std::size_t>(j)]) continue;
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
          W[static_cast<std::size_t>(2 * i + a) * M + (2 * j + b)] += S_group[a * 2 + b];
    }
  }

  const std::vector<double> Lw = cholesky(W, M);
  const double logdet_W = log_det_from_chol(Lw, M);
  const std::vector<double> Wi = spd_inverse(W, M);

  // X is M x 4: row 2i has (1, x_i, 0, 0), row 2i+1 has (0, 0, 1, x_i).
  std::vector<double> X(static_cast<std::size_t>(M) * 4, 0.0);
  for (int i = 0; i < n; ++i) {
    X[static_cast<std::size_t>(2 * i) * 4 + 0] = 1.0;
    X[static_cast<std::size_t>(2 * i) * 4 + 1] = x[static_cast<std::size_t>(i)];
    X[static_cast<std::size_t>(2 * i + 1) * 4 + 2] = 1.0;
    X[static_cast<std::size_t>(2 * i + 1) * 4 + 3] = x[static_cast<std::size_t>(i)];
  }

  // WiX = W^-1 X (M x 4), Wiy = W^-1 y (M).
  std::vector<double> WiX(static_cast<std::size_t>(M) * 4, 0.0);
  std::vector<double> Wiy(static_cast<std::size_t>(M), 0.0);
  for (int r = 0; r < M; ++r) {
    double sy = 0.0;
    for (int c = 0; c < M; ++c) {
      const double wrc = Wi[static_cast<std::size_t>(r) * M + c];
      sy += wrc * y[static_cast<std::size_t>(c)];
      for (int p = 0; p < 4; ++p)
        WiX[static_cast<std::size_t>(r) * 4 + p] += wrc * X[static_cast<std::size_t>(c) * 4 + p];
    }
    Wiy[static_cast<std::size_t>(r)] = sy;
  }

  std::vector<double> XtWiX(16, 0.0);
  double XtWiy[4] = {};
  for (int p = 0; p < 4; ++p) {
    for (int r = 0; r < M; ++r) {
      const double xrp = X[static_cast<std::size_t>(r) * 4 + p];
      XtWiy[p] += xrp * Wiy[static_cast<std::size_t>(r)];
      for (int q = 0; q < 4; ++q) XtWiX[static_cast<std::size_t>(p) * 4 + q] += xrp * WiX[static_cast<std::size_t>(r) * 4 + q];
    }
  }

  const std::vector<double> Lx = cholesky(XtWiX, 4);
  const double logdet_XtWiX = log_det_from_chol(Lx, 4);
  const std::vector<double> XtWiX_inv = spd_inverse(XtWiX, 4);

  double b[4] = {};
  for (int p = 0; p < 4; ++p)
    for (int q = 0; q < 4; ++q) b[p] += XtWiX_inv[static_cast<std::size_t>(p) * 4 + q] * XtWiy[q];

  std::vector<double> res(static_cast<std::size_t>(M), 0.0);
  for (int r = 0; r < M; ++r) {
    double xb = 0.0;
    for (int p = 0; p < 4; ++p) xb += X[static_cast<std::size_t>(r) * 4 + p] * b[p];
    res[static_cast<std::size_t>(r)] = y[static_cast<std::size_t>(r)] - xb;
  }

  double quad = 0.0;
  for (int r = 0; r < M; ++r) {
    double wr = 0.0;
    for (int c = 0; c < M; ++c) wr += Wi[static_cast<std::size_t>(r) * M + c] * res[static_cast<std::size_t>(c)];
    quad += res[static_cast<std::size_t>(r)] * wr;
  }

  return 0.5 * (static_cast<double>(M - 4) * std::log(2.0 * std::numbers::pi) + logdet_W + logdet_XtWiX + quad);
}

void simulate_reml_data(int n, int G, std::uint64_t seed, std::vector<double>& y, std::vector<double>& x,
                        std::vector<int>& group) {
  engine_test::rng r(seed);
  x.resize(static_cast<std::size_t>(n));
  group.resize(static_cast<std::size_t>(n));
  y.resize(static_cast<std::size_t>(n) * 2);
  std::vector<double> u0(static_cast<std::size_t>(G)), u1(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) {
    const double a = r.norm(), b = r.norm();
    u0[static_cast<std::size_t>(g)] = 0.5 * a;
    u1[static_cast<std::size_t>(g)] = 0.2 * a + 0.4 * b;
  }
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    x[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    const double z0 = r.norm(), z1 = r.norm();
    const double e0 = 0.7 * z0;
    const double e1 = 0.3 * z0 + 0.5 * z1;
    y[static_cast<std::size_t>(i) * 2] = 0.5 + 0.8 * x[static_cast<std::size_t>(i)] + u0[static_cast<std::size_t>(g)] + e0;
    y[static_cast<std::size_t>(i) * 2 + 1] = -0.4 + 0.6 * x[static_cast<std::size_t>(i)] + u1[static_cast<std::size_t>(g)] + e1;
  }
}

}  // namespace

TEST_CASE("engine vector: exact REML with one shared group effect") {
  constexpr int n = 80;
  constexpr int G = 10;
  std::vector<double> y, x;
  std::vector<int> group;
  simulate_reml_data(n, G, 2026122221ULL, y, x, group);
  const std::vector<double> one(n, 1.0);

  // Sigma = L L' with L = [[0.7, 0], [0.3, 0.5]].
  const double Sigma[4] = {0.49, 0.21, 0.21, 0.34};

  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 4;
  s.n_groups = G;
  s.group_width = 1;
  s.group = group;
  s.offset.resize(5);
  s.offset[2].assign(n, std::log(0.7));
  s.offset[3].assign(n, 0.3);
  s.offset[4].assign(n, std::log(0.5));
  s.design = {
      le::design_column(0, one, 0), le::design_column(0, x, 1),
      le::design_column(1, one, 2), le::design_column(1, x, 3),
      le::design_group_effect(s, 0, one, 0),
      le::design_group_effect(s, 1, one, 0),
  };
  s.param_value = {0, 1, 2, 3, 4};
  s.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(2)));
  const le::row_model m = le::build_row_model(s, 5, 8);

  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<double> x0(static_cast<std::size_t>(4 + G), 0.0);
  le::laplace_marginal_criterion<reml_distribs> crit(m, pen, hyper, {}, {}, x0, tight());

  const double points[2] = {std::log(0.4), std::log(0.9)};
  for (double u : points) {
    const double tau = std::exp(u);
    const double S_group[4] = {tau * tau, tau * tau, tau * tau, tau * tau};
    const double v_eng = crit.value(vec({u}));
    const double v_ref = exact_reml(y, x, group, Sigma, S_group);
    const double rel = std::abs(v_eng - v_ref) / std::abs(v_ref);
    MESSAGE("shared effect u = ", u, ": engine ", v_eng, " against exact ", v_ref, " (relative ", rel, ")");
    CHECK(rel <= bound_reml);
  }
}

TEST_CASE("engine vector: exact REML with two correlated group effects") {
  constexpr int n = 80;
  constexpr int G = 10;
  std::vector<double> y, x;
  std::vector<int> group;
  simulate_reml_data(n, G, 2026122222ULL, y, x, group);
  const std::vector<double> one(n, 1.0);

  const double Sigma[4] = {0.49, 0.21, 0.21, 0.34};

  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 4;
  s.n_groups = G;
  s.group_width = 2;
  s.group = group;
  s.offset.resize(5);
  s.offset[2].assign(n, std::log(0.7));
  s.offset[3].assign(n, 0.3);
  s.offset[4].assign(n, std::log(0.5));
  s.design = {
      le::design_column(0, one, 0), le::design_column(0, x, 1),
      le::design_column(1, one, 2), le::design_column(1, x, 3),
      le::design_group_effect(s, 0, one, 0),
      le::design_group_effect(s, 1, one, 1),
  };
  s.param_value = {0, 1, 2, 3, 4};
  s.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(2)));
  const le::row_model m = le::build_row_model(s, 5, 8);

  log_chol S_prior;
  S_prior.dim = 2;
  S_prior.b = lb::log_cholesky_bijector{2};
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < G; ++g) reps.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
  const std::vector<le::penalty_term> pen = {
      le::make_penalty_term(lpen::distrib_penalty<mvg1_t>{mvg1_t(S_prior)}, reps, {0, 1, 2})};
  const std::vector<le::penalty_hyperparameter> hyper = {{}, {}, {}};
  const std::vector<double> x0(static_cast<std::size_t>(4 + 2 * G), 0.0);
  le::laplace_marginal_criterion<reml_distribs> crit(m, pen, hyper, {}, {}, x0, tight());

  const std::vector<std::vector<double>> points = {{-0.7, 0.1, -1.0}, {-0.3, -0.25, -0.5}};
  for (const auto& u : points) {
    const double l00 = std::exp(u[0]), l10 = u[1], l11 = std::exp(u[2]);
    const double S_group[4] = {l00 * l00, l00 * l10, l00 * l10, l10 * l10 + l11 * l11};
    const double v_eng = crit.value(vec(u));
    const double v_ref = exact_reml(y, x, group, Sigma, S_group);
    const double rel = std::abs(v_eng - v_ref) / std::abs(v_ref);
    MESSAGE("correlated effects u = (", u[0], ", ", u[1], ", ", u[2], "): engine ", v_eng, " against exact ", v_ref,
            " (relative ", rel, ")");
    CHECK(rel <= bound_reml);
  }
}
