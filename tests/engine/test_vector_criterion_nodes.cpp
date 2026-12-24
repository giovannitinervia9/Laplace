// Laplace marginal criterion tests with formula and smooth_of_value nodes in
// vector-response models:
//   (a) d = 1 scalar vs vector criterion value, gradient, and Hessian with mean b + lam * z;
//   (b) d = 2 shared group effect with a loading: criterion FD check and marginal fit;
//   (c) fit_inner without x0 on (b) throws std::invalid_argument naming the formula.
#include <doctest/doctest.h>

#include <laplace/basis/legendre.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "censored_fit.hpp"
#include "engine_instances.hpp"
#include "vector_fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace vector_fit_test;
namespace lbas = laplace::basis;

constexpr double bound_scalar_crit = 1e-13;
constexpr double bound_fd_grad = 1e-10;
constexpr double bound_fd_hess = 1e-10;
constexpr double bound_loading = 0.1;

using both_smooth_list = le::smooth_distrib_list<ld::gaussian1_distrib, mvg1_t>;
using vec_list = le::distrib_list<mvg1_t>;

struct crit_eval {
  double value = 0.0;
  std::vector<double> gradient;
  std::vector<double> hessian;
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
  INFO("last inner failure: ", static_cast<int>(crit.counts().last_inner_failure));
  REQUIRE(std::isfinite(out.value));
  out.gradient.resize(static_cast<std::size_t>(A));
  out.hessian.resize(static_cast<std::size_t>(A) * A);
  for (int a = 0; a < A; ++a) {
    out.gradient[static_cast<std::size_t>(a)] = g(a);
    for (int b = 0; b < A; ++b) out.hessian[static_cast<std::size_t>(a) * A + b] = H(a, b);
  }
  return out;
}

struct loading_model {
  le::row_model_spec spec;
  le::row_model model;
  std::vector<le::penalty_term> pen;
  std::vector<le::penalty_hyperparameter> hyper;
  std::vector<double> x0;
  std::vector<double> u0;
};

loading_model build_loading_model() {
  constexpr int n = 200, G = 20, d = 2, P = 5, R = 7;
  constexpr double true_loading = 0.8;
  engine_test::rng r(2026122352ULL);

  std::vector<double> one(n, 1.0), xcov(n), y(static_cast<std::size_t>(n) * d), bg(G);
  std::vector<int> group(n);
  for (int g = 0; g < G; ++g) bg[static_cast<std::size_t>(g)] = 0.7 * r.norm();
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    xcov[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    const double mu0 = 0.5 + 0.6 * xcov[static_cast<std::size_t>(i)] + bg[static_cast<std::size_t>(g)];
    const double mu1 = -0.3 + 0.4 * xcov[static_cast<std::size_t>(i)] + true_loading * bg[static_cast<std::size_t>(g)];
    const double e0 = r.norm();
    const double e1 = r.norm();
    y[static_cast<std::size_t>(i) * d] = mu0 + 0.5 * e0;
    y[static_cast<std::size_t>(i) * d + 1] = mu1 + 0.1 * e0 + 0.5 * e1;
  }

  loading_model out;
  le::row_model_spec& s = out.spec;
  s.n_predictors = R;
  s.distrib = 0;
  s.response_dimension = d;
  s.y = y;
  s.n_global = 8;
  s.n_groups = G;
  s.group_width = 1;
  s.group = group;
  // Predictor 0: m0 + b; Predictor 1: m1; Predictor 2: lam; Predictor 3: b1 (group effect only);
  // Predictors 4, 5, 6: covariance coordinates.
  s.design = {
      le::design_column(0, one, 0), le::design_column(0, xcov, 1), le::design_group_effect(s, 0, one, 0),
      le::design_column(1, one, 2), le::design_column(1, xcov, 3),
      le::design_column(2, one, 4),
      le::design_group_effect(s, 3, one, 0),
      le::design_column(4, one, 5),
      le::design_column(5, one, 6),
      le::design_column(6, one, 7),
  };
  const int vmu1 = le::add_formula_node(s, "m1 + lam * b1", {{"m1", 1}, {"lam", 2}, {"b1", 3}});
  s.param_value = {0, vmu1, 4, 5, 6};
  s.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(d)));

  out.model = le::build_row_model(s, P, 8);
  out.pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  out.hyper = {{engine_test::log_link()}};
  out.x0.assign(static_cast<std::size_t>(s.n_global + G), 0.0);
  out.x0[4] = 0.5;
  out.x0[5] = std::log(0.5);
  out.x0[7] = std::log(0.5);
  out.u0 = {std::log(0.6)};
  return out;
}

}  // namespace

TEST_CASE("vector_criterion_nodes: d=1 smooth + formula matches scalar gaussian1") {
  constexpr int n = 120, G = 8, R = 4, J = 5;
  engine_test::rng r(2026122351ULL);

  std::vector<double> one(n, 1.0), xcov(n), y(n), ug(G);
  std::vector<int> group(n);
  for (int g = 0; g < G; ++g) ug[static_cast<std::size_t>(g)] = 0.35 * r.norm();
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    xcov[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    const double u = 0.2 + 0.8 * xcov[static_cast<std::size_t>(i)] + ug[static_cast<std::size_t>(g)];
    const double mu = 0.4 + 0.7 * (0.3 * u + 0.1 * u * u);
    y[static_cast<std::size_t>(i)] = mu + 0.5 * r.norm();
  }

  // Coordinates: 0..1 for u (pred 0), 2 for b (pred 1), 3 for lam (pred 2), 4 for log sigma (pred 3),
  // 5..5+J-1 for smooth coefficients, then G group effects on pred 0.
  auto make_base = [&]() {
    le::row_model_spec s;
    s.n_predictors = R;
    s.n_global = 5 + J;
    s.n_groups = G;
    s.group_width = 1;
    s.group = group;
    s.y = y;
    s.design = {
        le::design_column(0, one, 0), le::design_column(0, xcov, 1), le::design_group_effect(s, 0, one, 0),
        le::design_column(1, one, 2),
        le::design_column(2, one, 3),
        le::design_column(3, one, 4),
    };
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = 0;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 5;
    s.smooths[0].basis = le::smooth_basis_kind::legendre;
    s.smooths[0].legendre = lbas::make_legendre_basis(-3.0, 3.0, J - 1);
    s.nodes.push_back(sm);
    const int vz = R;
    const int vmu = le::add_formula_node(s, "b + lam * z", {{"b", 1}, {"lam", 2}, {"z", vz}});
    return std::pair<le::row_model_spec, int>{std::move(s), vmu};
  };

  auto [ss, vmu_s] = make_base();
  ss.distrib = 0;
  ss.nodes.push_back(make_link_node(3, lb::scalar_bijector_map::log));
  ss.param_value = {vmu_s, R + static_cast<int>(ss.nodes.size()) - 1};
  const le::row_model ms = le::build_row_model(ss, 2, 8);

  auto [sv, vmu_v] = make_base();
  sv.distrib = 1;
  sv.response_dimension = 1;
  sv.param_value = {vmu_v, 3};
  sv.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(1)));
  const le::row_model mv = le::build_row_model(sv, 2, 8);

  auto make_penalties = [&](const le::row_model_spec& s) {
    return std::vector<le::penalty_term>{
        engine_test::group_gaussian_prior(s, 0, 0, 1.0),
        // without a prior on u the scale of u and the smooth's coefficients trade off and Newton does not converge
        engine_test::univariate_prior(ld::gaussian1_distrib{}, 0, 2, 1, {-1}, {1.0}),
        engine_test::univariate_prior(ld::gaussian1_distrib{}, 3, 1, 1, {-1}, {1.0}),  // ridge on lam
        engine_test::univariate_prior(ld::gaussian1_distrib{}, 5, J, 1, {-1}, {1.0}),  // ridge on smooth coeffs
    };
  };

  const auto pens = make_penalties(ss);
  const auto penv = make_penalties(sv);
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<int> outer = {4};
  std::vector<double> x0(static_cast<std::size_t>(5 + J + G), 0.0);
  x0[1] = 0.8;
  x0[3] = 0.6;
  x0[5] = 0.2;
  x0[6] = 0.2;
  const std::vector<double> u0 = {std::log(0.4), std::log(0.5)};

  const crit_eval es = evaluate<both_smooth_list>(ms, pens, hyper, outer, x0, u0);
  const crit_eval ev = evaluate<both_smooth_list>(mv, penv, hyper, outer, x0, u0);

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

  MESSAGE("d=1 smooth+formula vs scalar: val diff ", v_err, " of ", std::abs(es.value), ", grad diff ", g_err, " of ",
          g_scale, ", hess diff ", h_err, " of ", h_scale);
  CHECK(v_err <= bound_scalar_crit * (1.0 + std::abs(es.value)));
  CHECK(g_err <= bound_scalar_crit * (1.0 + g_scale));
  CHECK(h_err <= bound_scalar_crit * (1.0 + h_scale));
}

TEST_CASE("vector_criterion_nodes: d=2 shared effect with loading criterion FD and fit") {
  const auto lm = build_loading_model();
  const auto dc = censored_fit_test::check_criterion<vec_list>(lm.model, lm.pen, lm.hyper, lm.x0, lm.u0, 1e-3);
  MESSAGE("loading criterion FD: grad err ", dc.grad_err, " of ", dc.grad_scale, ", hess err ", dc.hess_err, " of ",
          dc.hess_scale);
  CHECK(dc.grad_err <= bound_fd_grad * (1.0 + dc.grad_scale));
  CHECK(dc.hess_err <= bound_fd_hess * (1.0 + dc.hess_scale));

  le::laplace_marginal_criterion<vec_list> crit(lm.model, lm.pen, lm.hyper, {}, {}, lm.x0, tight());
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-10;
  const auto rep = le::fit_marginal(crit, vec(lm.u0), outer);
  REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));
  const double lam_hat = crit.inner_point()[4];
  MESSAGE("fitted loading: ", lam_hat, " (true 0.8)");
  CHECK(std::abs(lam_hat - 0.8) <= bound_loading);
}

TEST_CASE("vector_criterion_nodes: fit_inner without x0 throws naming the formula") {
  const auto lm = build_loading_model();
  le::row_model_objective<vec_list, lo::sparse_curvature_matrix> obj(lm.model, lm.pen, {0.6});
  bool threw = false;
  try {
    (void)le::fit_inner(obj, tight());
  } catch (const std::invalid_argument& e) {
    threw = true;
    const std::string msg = e.what();
    INFO(msg);
    CHECK((msg.find("formula") != std::string::npos || msg.find("m1 + lam * b1") != std::string::npos));
  }
  CHECK(threw);
}
