// Engine test for a censored Gaussian copula: the marginal criterion with a censored Gaussian and a binary component
// sharing a group effect.
#include "copula_censored_common.hpp"

#include <laplace/engine/marginal_criterion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace copula_censored_test;

TEST_CASE("engine copula censored: marginal criterion with censored Gaussian and binary components") {
  using crit_list = le::distrib_list<law_t>;
  constexpr int n = 90;
  constexpr int G = 15;
  constexpr std::uint64_t seed = 2026123102ULL;

  const cop_t cop(corr(2), {0, 1});
  const std::vector<double> t = {0.4, 0.7, -0.2, 0.2, 0.6};  // mu0, slope, log sigma, logit p0, eta
  engine_test::rng r(seed);
  std::vector<double> one(n, 1.0), x(n), lower(2 * n), upper(2 * n), b(G), w(cop.rng_scratch_size());
  for (int g = 0; g < G; ++g) b[g] = 0.3 * r.norm();

  le::row_model_spec s;
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm();
    const double e = b[i % G];
    const double p = 1.0 / (1.0 + std::exp(-(t[3] + e)));
    const double par[4] = {t[0] + t[1] * x[i] + e, std::exp(t[2]), p, t[4]};
    double yi[2] = {};
    cop.rng(par, seed, static_cast<std::uint64_t>(i), yi, w.data());
    if (yi[0] > 1.2) {
      lower[2 * i] = 1.2;
      upper[2 * i] = inf;
    } else {
      lower[2 * i] = upper[2 * i] = yi[0];
    }
    lower[2 * i + 1] = upper[2 * i + 1] = yi[1];
    s.group.push_back(i % G);
  }

  // First component Gaussian with one explanatory variable slope, second component Bernoulli through a logit link,
  // with a group effect shared by mu and the logit.
  s.n_predictors = 4;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = lower;
  s.n_global = 5;
  s.n_groups = G;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(3, one, 4)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 2, one, 0));
  s.nodes = {make_link_node(1, lb::scalar_bijector_map::log), make_link_node(2, lb::scalar_bijector_map::logit)};
  s.param_value = {0, 4, 5, 3};
  attach_upper(s, upper, 2);
  s.distrib_instance = le::make_row_distrib_instance(law_t(cop));

  const le::row_model m = le::build_row_model(s, 4, 10);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  std::vector<double> x0 = t;
  x0.resize(m.n_coordinates(), 0.0);

  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-13;
  lo::optimizer_vector g("g", 1);
  lo::dense_curvature_matrix H("H", 1, 1);
  le::laplace_marginal_criterion<crit_list> crit(m, pen, hyper, {}, {}, x0, nt);
  for (const double u : {std::log(0.25), std::log(0.6)}) {
    crit.value_gradient_curvature(vec({u}), g, H);
    const double g0 = g(0), h0 = H(0, 0);
    double dv[2], dg[2];
    for (int k = 0; k < 2; ++k) {
      const double h = k == 0 ? 2e-3 : 1e-3;
      const double vp = crit.value_gradient(vec({u + h}), g), gp = g(0);
      const double vm = crit.value_gradient(vec({u - h}), g);
      dv[k] = (vp - vm) / (2.0 * h);
      dg[k] = (gp - g(0)) / (2.0 * h);
    }
    const double eg = std::fabs((4.0 * dv[1] - dv[0]) / 3.0 - g0);
    const double eh = std::fabs((4.0 * dg[1] - dg[0]) / 3.0 - h0);
    MESSAGE("gradient ", g0, " error ", eg, ", Hessian ", h0, " error ", eh);
    CHECK(eg <= 5e-11 * (1.0 + std::fabs(g0)));
    CHECK(eh <= 5e-12 * (1.0 + std::fabs(h0)));
  }
}
