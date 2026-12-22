// Marginal criterion comparison between mvgaussian1_distrib (d = 1 and independent d = 2)
// and scalar gaussian1_distrib models: value, gradient, and Hessian.
#include "vector_fit_common.hpp"

#include <laplace/engine/marginal_criterion.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

using namespace vector_fit_test;

constexpr double bound_scalar = 1e-14;

// one list for both models, so that the criterion is compiled once
using both_list = le::distrib_list<ld::gaussian1_distrib, mvg1_t>;

struct crit_eval {
  double value = 0.0;
  std::vector<double> gradient;
  std::vector<double> hessian;  // row-major A x A
};

template <class List>
crit_eval evaluate(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                   const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<int>& outer,
                   const std::vector<double>& x0, const std::vector<double>& u0) {
  le::laplace_marginal_criterion<List> crit(m, pen, hyper, outer, {}, x0, tight());
  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u0.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  crit_eval out;
  out.value = crit.value_gradient_curvature(vec(u0), g, H);
  REQUIRE(std::isfinite(out.value));
  out.gradient.resize(static_cast<std::size_t>(A));
  out.hessian.resize(static_cast<std::size_t>(A) * A);
  for (int a = 0; a < A; ++a) {
    out.gradient[static_cast<std::size_t>(a)] = g(a);
    for (int b = 0; b < A; ++b) out.hessian[static_cast<std::size_t>(a) * A + b] = H(a, b);
  }
  return out;
}

}  // namespace

TEST_CASE("engine vector: marginal criterion d=1 matches scalar gaussian1") {
  constexpr int n = 160;
  constexpr int G = 8;
  engine_test::rng r(2026122211ULL);

  std::vector<double> one(n, 1.0), x(n), y(n), ug(G);
  std::vector<int> group(n);
  for (int g = 0; g < G; ++g) ug[static_cast<std::size_t>(g)] = 0.4 * r.norm();
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    x[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    const double mu = 0.5 + 0.7 * x[static_cast<std::size_t>(i)] + ug[static_cast<std::size_t>(g)];
    const double sigma = std::exp(-0.2 + 0.4 * x[static_cast<std::size_t>(i)]);
    y[static_cast<std::size_t>(i)] = mu + sigma * r.norm();
  }

  // Scalar gaussian1_distrib: sigma through a log link node.
  le::row_model_spec ss;
  ss.n_predictors = 2;
  ss.distrib = 0;
  ss.y = y;
  ss.n_global = 4;
  ss.n_groups = G;
  ss.group_width = 1;
  ss.group = group;
  ss.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
               le::design_column(1, x, 3), le::design_group_effect(ss, 0, one, 0)};
  ss.nodes = {make_link_node(1, lb::scalar_bijector_map::log)};
  ss.param_value = {0, 2};
  const le::row_model ms = le::build_row_model(ss, 2, 8);

  // Vector mvg1_t with d = 1: log L_00 = log sigma directly.
  le::row_model_spec sv;
  sv.n_predictors = 2;
  sv.distrib = 1;
  sv.response_dimension = 1;
  sv.y = y;
  sv.n_global = 4;
  sv.n_groups = G;
  sv.group_width = 1;
  sv.group = group;
  sv.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
               le::design_column(1, x, 3), le::design_group_effect(sv, 0, one, 0)};
  sv.param_value = {0, 1};
  sv.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(1)));
  const le::row_model mv = le::build_row_model(sv, 2, 8);

  const std::vector<le::penalty_term> pens = {engine_test::group_gaussian_prior(ss, 0, 0, 1.0)};
  const std::vector<le::penalty_term> penv = {engine_test::group_gaussian_prior(sv, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<int> outer = {2};
  const std::vector<double> x0(static_cast<std::size_t>(4 + G), 0.0);
  const std::vector<double> u0 = {std::log(0.4), -0.2};

  const crit_eval es = evaluate<both_list>(ms, pens, hyper, outer, x0, u0);
  const crit_eval ev = evaluate<both_list>(mv, penv, hyper, outer, x0, u0);

  const double v_err = std::abs(ev.value - es.value);
  double g_err = 0.0, g_scale = 0.0, h_err = 0.0, h_scale = 0.0;
  for (std::size_t i = 0; i < es.gradient.size(); ++i) {
    g_err = std::max(g_err, std::abs(ev.gradient[i] - es.gradient[i]));
    g_scale = std::max(g_scale, std::abs(es.gradient[i]));
  }
  for (std::size_t i = 0; i < es.hessian.size(); ++i) {
    h_err = std::max(h_err, std::abs(ev.hessian[i] - es.hessian[i]));
    h_scale = std::max(h_scale, std::abs(es.hessian[i]));
  }

  MESSAGE("d=1 vs scalar: val diff ", v_err, " of ", std::abs(es.value), ", grad diff ", g_err, " of ", g_scale,
          ", hess diff ", h_err, " of ", h_scale);
  CHECK(v_err <= bound_scalar * (1.0 + std::abs(es.value)));
  CHECK(g_err <= bound_scalar * (1.0 + g_scale));
  CHECK(h_err <= bound_scalar * (1.0 + h_scale));
}

TEST_CASE("engine vector: marginal criterion independent d=2 splits into two scalar gaussian1 models") {
  constexpr int n = 160;
  constexpr int G = 8;
  engine_test::rng r(2026122212ULL);

  std::vector<double> one(n, 1.0), x(n), y0(n), y1(n), yv(static_cast<std::size_t>(n) * 2), u0g(G), u1g(G);
  std::vector<int> group(n);
  for (int g = 0; g < G; ++g) {
    u0g[static_cast<std::size_t>(g)] = 0.35 * r.norm();
    u1g[static_cast<std::size_t>(g)] = 0.45 * r.norm();
  }
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    x[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    const double mu0 = 0.4 + 0.6 * x[static_cast<std::size_t>(i)] + u0g[static_cast<std::size_t>(g)];
    const double mu1 = -0.3 + 0.5 * x[static_cast<std::size_t>(i)] + u1g[static_cast<std::size_t>(g)];
    const double s0 = std::exp(-0.2 + 0.3 * x[static_cast<std::size_t>(i)]);
    const double s1 = std::exp(0.1 - 0.35 * x[static_cast<std::size_t>(i)]);
    y0[static_cast<std::size_t>(i)] = mu0 + s0 * r.norm();
    y1[static_cast<std::size_t>(i)] = mu1 + s1 * r.norm();
    yv[static_cast<std::size_t>(i) * 2] = y0[static_cast<std::size_t>(i)];
    yv[static_cast<std::size_t>(i) * 2 + 1] = y1[static_cast<std::size_t>(i)];
  }

  auto build_scalar = [&](const std::vector<double>& y) {
    le::row_model_spec s;
    s.n_predictors = 2;
    s.distrib = 0;
    s.y = y;
    s.n_global = 4;
    s.n_groups = G;
    s.group_width = 1;
    s.group = group;
    s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
                le::design_column(1, x, 3), le::design_group_effect(s, 0, one, 0)};
    s.nodes = {make_link_node(1, lb::scalar_bijector_map::log)};
    s.param_value = {0, 2};
    return s;
  };

  const le::row_model_spec s0 = build_scalar(y0);
  const le::row_model_spec s1 = build_scalar(y1);
  const le::row_model m0 = le::build_row_model(s0, 2, 8);
  const le::row_model m1 = le::build_row_model(s1, 2, 8);

  // d = 2 vector model with L_10 (predictor 3) having no design block.
  le::row_model_spec sv;
  sv.n_predictors = 5;
  sv.distrib = 1;
  sv.response_dimension = 2;
  sv.y = yv;
  sv.n_global = 8;
  sv.n_groups = G;
  sv.group_width = 2;
  sv.group = group;
  sv.design = {
      le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_group_effect(sv, 0, one, 0),
      le::design_column(1, one, 2), le::design_column(1, x, 3), le::design_group_effect(sv, 1, one, 1),
      le::design_column(2, one, 4), le::design_column(2, x, 5),
      le::design_column(4, one, 6), le::design_column(4, x, 7),
  };
  sv.param_value = {0, 1, 2, 3, 4};
  sv.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(2)));
  const le::row_model mv = le::build_row_model(sv, 5, 8);

  const std::vector<le::penalty_term> pen0 = {engine_test::group_gaussian_prior(s0, 0, 0, 1.0)};
  const std::vector<le::penalty_term> pen1 = {engine_test::group_gaussian_prior(s1, 0, 0, 1.0)};
  const std::vector<le::penalty_term> penv = {
      engine_test::univariate_prior(ld::gaussian1_distrib{}, sv.n_global, G, 2, {0}, {1.0}),
      engine_test::univariate_prior(ld::gaussian1_distrib{}, sv.n_global + 1, G, 2, {1}, {1.0}),
  };

  const std::vector<le::penalty_hyperparameter> h1 = {{engine_test::log_link()}};
  const std::vector<le::penalty_hyperparameter> h2 = {{engine_test::log_link()}, {engine_test::log_link()}};
  const std::vector<double> u0 = {std::log(0.4), std::log(0.5)};

  const crit_eval e0 = evaluate<both_list>(m0, pen0, h1, {}, std::vector<double>(4 + G, 0.0), {u0[0]});
  const crit_eval e1 = evaluate<both_list>(m1, pen1, h1, {}, std::vector<double>(4 + G, 0.0), {u0[1]});
  const crit_eval ev = evaluate<both_list>(mv, penv, h2, {}, std::vector<double>(8 + 2 * G, 0.0), u0);

  const double ref_v = e0.value + e1.value;
  const std::vector<double> ref_g = {e0.gradient[0], e1.gradient[0]};
  const std::vector<double> ref_h = {e0.hessian[0], 0.0, 0.0, e1.hessian[0]};

  const double v_err = std::abs(ev.value - ref_v);
  double g_err = 0.0, g_scale = 0.0, h_err = 0.0, h_scale = 0.0;
  for (std::size_t i = 0; i < 2; ++i) {
    g_err = std::max(g_err, std::abs(ev.gradient[i] - ref_g[i]));
    g_scale = std::max(g_scale, std::abs(ref_g[i]));
  }
  for (std::size_t i = 0; i < 4; ++i) {
    h_err = std::max(h_err, std::abs(ev.hessian[i] - ref_h[i]));
    h_scale = std::max(h_scale, std::abs(ref_h[i]));
  }

  MESSAGE("independent d=2 vs sum of scalars: val diff ", v_err, " of ", std::abs(ref_v), ", grad diff ", g_err,
          " of ", g_scale, ", hess diff ", h_err, " of ", h_scale);
  CHECK(v_err <= bound_scalar * (1.0 + std::abs(ref_v)));
  CHECK(g_err <= bound_scalar * (1.0 + g_scale));
  CHECK(h_err <= bound_scalar * (1.0 + h_scale));
}
