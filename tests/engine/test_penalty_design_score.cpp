// Marginal criterion gradient and Hessian against Richardson central differences
// for a gamma1 + gaussian1 normal_score_penalty with a dispersion
// and a correlation that depend on an explanatory variable, in a Poisson model with group effects.
#include "normal_score_common.hpp"

#include <laplace/engine/penalty_design.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

using namespace normal_score_criterion_test;

using PenGG =
    lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gamma1_distrib, ld::gaussian1_distrib>;

constexpr double bound_grad = 1e-10;
constexpr double bound_hess = 1e-10;

struct derivative_check {
  double grad_err = 0.0;
  double grad_scale = 0.0;
  double hess_err = 0.0;
  double hess_scale = 0.0;
};

derivative_check check_criterion(const le::row_model& m, const std::vector<le::penalty_term>& pens,
                                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<double>& u0,
                                 double h) {
  le::laplace_marginal_criterion<poisson_list> crit(m, pens, hyper, {0}, {}, tight());
  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u0.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double v0 = crit.value_gradient_curvature(vec(u0), g, H);
  REQUIRE(std::isfinite(v0));

  std::vector<double> g0(static_cast<std::size_t>(A));
  std::vector<double> H0(static_cast<std::size_t>(A) * static_cast<std::size_t>(A));
  for (int a = 0; a < A; ++a) {
    g0[static_cast<std::size_t>(a)] = g(a);
    for (int b = 0; b < A; ++b) H0[static_cast<std::size_t>(a) + static_cast<std::size_t>(A) * b] = H(a, b);
  }
  const std::vector<double> xhat0 = crit.inner_point();

  derivative_check c;
  for (int a = 0; a < A; ++a) {
    double dv[2];
    std::vector<double> dg[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      std::vector<double> up = u0;
      std::vector<double> um = u0;
      up[static_cast<std::size_t>(a)] += hk;
      um[static_cast<std::size_t>(a)] -= hk;
      le::laplace_marginal_criterion<poisson_list> cp(m, pens, hyper, {0}, {}, xhat0, tight());
      le::laplace_marginal_criterion<poisson_list> cm(m, pens, hyper, {0}, {}, xhat0, tight());
      const double vp = cp.value_gradient(vec(up), g);
      REQUIRE(std::isfinite(vp));
      std::vector<double> gp(static_cast<std::size_t>(A));
      for (int b = 0; b < A; ++b) gp[static_cast<std::size_t>(b)] = g(b);
      const double vm = cm.value_gradient(vec(um), g);
      REQUIRE(std::isfinite(vm));
      dv[k] = (vp - vm) / (2.0 * hk);
      dg[k].resize(static_cast<std::size_t>(A));
      for (int b = 0; b < A; ++b)
        dg[k][static_cast<std::size_t>(b)] = (gp[static_cast<std::size_t>(b)] - g(b)) / (2.0 * hk);
    }
    const double g_ref = (4.0 * dv[1] - dv[0]) / 3.0;
    c.grad_err = std::max(c.grad_err, std::abs(g_ref - g0[static_cast<std::size_t>(a)]));
    c.grad_scale = std::max(c.grad_scale, std::abs(g0[static_cast<std::size_t>(a)]));
    for (int b = 0; b < A; ++b) {
      const double h_ref = (4.0 * dg[1][static_cast<std::size_t>(b)] - dg[0][static_cast<std::size_t>(b)]) / 3.0;
      const double h_val = H0[static_cast<std::size_t>(b) + static_cast<std::size_t>(A) * a];
      c.hess_err = std::max(c.hess_err, std::abs(h_ref - h_val));
      c.hess_scale = std::max(c.hess_scale, std::abs(h_val));
    }
  }
  return c;
}

}  // namespace

TEST_CASE("penalty design normal_score gamma1 + gaussian1 criterion derivatives") {
  const auto table = read_reference_csv();
  const auto& y = table.at("gaussian_gamma,centre,y");
  const auto spec = poisson_model_spec(y);
  const auto model = le::build_row_model(spec, 1, 7);
  const auto reps = group_replicates(spec);

  const std::vector<double> w = {0.0, 0.6, 1.0, -0.5};
  std::vector<double> rows_w;
  rows_w.reserve(w.size() * 2);
  for (double wg : w) {
    rows_w.push_back(1.0);
    rows_w.push_back(wg);
  }
  const std::vector<double> ones(w.size(), 1.0);

  // Hyperparameters: 0 gamma mu (fixed 1), 1 gamma phi (log: a0 + a1 w), 2 gaussian mu (fixed 0),
  // 3 gaussian sd (log: s), 4 eta (identity: c0 + c1 w).
  const PenGG pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gamma1_distrib{},
                  ld::gaussian1_distrib{});
  const std::vector<le::hyperparameter_design> design = {
      {identity_link(), {}, {}, 1.0},
      {log_link(), {0, 1}, rows_w, 0.0},
      {identity_link(), {}, {}, 0.0},
      {log_link(), {2}, ones, 0.0},
      {identity_link(), {3, 4}, rows_w, 0.0},
  };
  const auto pens = le::make_design_penalty_terms(pen, reps, design);
  const std::vector<le::penalty_hyperparameter> hyper(5);
  const std::vector<double> u0 = {-0.8, 0.4, -0.7, 0.2, 0.3, 0.8};

  const auto c = check_criterion(model, pens, hyper, u0, 1e-3);
  const double rel_grad = c.grad_err / c.grad_scale;
  const double rel_hess = c.hess_err / c.hess_scale;
  MESSAGE("gamma+gaussian normal_score design: rel_grad=", rel_grad, ", rel_hess=", rel_hess);
  CHECK(rel_grad <= bound_grad);
  CHECK(rel_hess <= bound_hess);
}
