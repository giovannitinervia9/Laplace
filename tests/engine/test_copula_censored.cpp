// Engine tests for a censored Gaussian copula: Gaussian components against a censored multivariate Gaussian fit,
// and the marginal criterion with a censored Gaussian and a binary component sharing a group effect.
#include "vector_fit_common.hpp"

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using namespace vector_fit_test;
using corr = lp::unstructured_corr_pdmat;
using cop_t =
    ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib, ld::bernoulli_distrib>;
using law_t = ld::mv_censored_distrib<cop_t>;
using cens_mvg_t = ld::mv_censored_distrib<mvg1_t>;

const double inf = std::numeric_limits<double>::infinity();

void attach_upper(le::row_model_spec& s, const std::vector<double>& upper, int d) {
  const int n = static_cast<int>(upper.size()) / d;
  for (int j = 0; j < d; ++j) {
    std::vector<double> col(n);
    for (int i = 0; i < n; ++i) col[i] = upper[static_cast<std::size_t>(i) * d + j];
    s.data_column.push_back(std::move(col));
    s.distrib_data.push_back(j);
  }
}

}  // namespace

TEST_CASE("engine copula censored: Gaussian components match a censored multivariate Gaussian fit") {
  using fit_list = le::distrib_list<law_t, cens_mvg_t>;
  constexpr int n = 160;
  engine_test::rng r(2026123101ULL);
  std::vector<double> lower(2 * n), upper(2 * n);
  for (int i = 0; i < n; ++i) {
    const double y1 = 0.4 + 0.8 * r.norm();
    const double y2 = -0.7 + 0.6 * y1 + 0.5 * r.norm();
    if (y1 > 1.0) {
      lower[2 * i] = 1.0;
      upper[2 * i] = inf;
    } else {
      lower[2 * i] = upper[2 * i] = y1;
    }
    if (i % 11 == 0) {
      lower[2 * i + 1] = i % 22 == 0 ? std::nan("") : -inf;
      upper[2 * i + 1] = inf;
    } else if (y2 < -1.2) {
      lower[2 * i + 1] = -inf;
      upper[2 * i + 1] = -1.2;
    } else if (y2 > 0.2) {
      lower[2 * i + 1] = 0.2;
      upper[2 * i + 1] = inf;
    } else {
      lower[2 * i + 1] = upper[2 * i + 1] = y2;
    }
  }

  const std::vector<double> one(n, 1.0);

  // Copula model: mu1, log sigma1, mu2, log sigma2, eta.
  le::row_model_spec s_cop;
  s_cop.n_predictors = 5;
  s_cop.distrib = 0;
  s_cop.response_dimension = 2;
  s_cop.y = lower;
  s_cop.n_global = 5;
  for (int k = 0; k < 5; ++k) s_cop.design.push_back(le::design_column(k, one, k));
  s_cop.nodes = {make_link_node(1, lb::scalar_bijector_map::log), make_link_node(3, lb::scalar_bijector_map::log)};
  s_cop.param_value = {0, 5, 2, 6, 4};
  attach_upper(s_cop, upper, 2);
  s_cop.distrib_instance = le::make_row_distrib_instance(law_t(cop_t(corr(2), {0, 0})));
  const le::row_model m_cop = le::build_row_model(s_cop, 5, 8);

  // Multivariate Gaussian model: mu1, mu2, log L00, L10, log L11.
  le::row_model_spec s_mvg;
  s_mvg.n_predictors = 5;
  s_mvg.distrib = 1;
  s_mvg.response_dimension = 2;
  s_mvg.y = lower;
  s_mvg.n_global = 5;
  for (int k = 0; k < 5; ++k) {
    s_mvg.design.push_back(le::design_column(k, one, k));
    s_mvg.param_value.push_back(k);
  }
  attach_upper(s_mvg, upper, 2);
  s_mvg.distrib_instance = le::make_row_distrib_instance(cens_mvg_t(mvg1_t(log_chol(2))));
  const le::row_model m_mvg = le::build_row_model(s_mvg, 5, 8);

  const std::vector<double> start_cop = le::row_model_start_value<fit_list>(m_cop);
  const std::vector<double> start_mvg = le::row_model_start_value<fit_list>(m_mvg);

  le::row_model_objective<fit_list, lo::dense_curvature_matrix> o_cop(m_cop, {});
  le::row_model_objective<fit_list, lo::dense_curvature_matrix> o_mvg(m_mvg, {});
  const auto f_cop = le::fit_inner(o_cop, vec(start_cop), tight()).optimizer;
  const auto f_mvg = le::fit_inner(o_mvg, vec(start_mvg), tight()).optimizer;
  REQUIRE(lo::optimizer_succeeded(f_cop.status));
  REQUIRE(lo::optimizer_succeeded(f_mvg.status));

  const double L00 = std::exp(f_mvg.point(2));
  const double L10 = f_mvg.point(3);
  const double L11 = std::exp(f_mvg.point(4));
  const double S11 = L00 * L00;
  const double S12 = L00 * L10;
  const double S22 = L10 * L10 + L11 * L11;
  const double sigma1 = std::sqrt(S11);
  const double sigma2 = std::sqrt(S22);
  const double rho = S12 / (sigma1 * sigma2);

  const double err_obj = std::fabs(f_cop.value - f_mvg.value) / std::fabs(f_mvg.value);
  const double err_mu1 = std::fabs(f_cop.point(0) - f_mvg.point(0));
  const double err_mu2 = std::fabs(f_cop.point(2) - f_mvg.point(1));
  const double err_s1 = std::fabs(std::exp(f_cop.point(1)) - sigma1);
  const double err_s2 = std::fabs(std::exp(f_cop.point(3)) - sigma2);
  const double err_rho = std::fabs(std::tanh(f_cop.point(4)) - rho);

  MESSAGE("objective rel error ", err_obj, "; mu1 ", err_mu1, ", mu2 ", err_mu2, ", sigma1 ", err_s1, ", sigma2 ",
          err_s2, ", rho ", err_rho);
  CHECK(err_obj <= 1e-14);
  CHECK(err_mu1 <= 1e-12);
  CHECK(err_mu2 <= 1e-12);
  CHECK(err_s1 <= 1e-12);
  CHECK(err_s2 <= 1e-12);
  CHECK(err_rho <= 1e-12);
}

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
