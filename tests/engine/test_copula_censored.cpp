// Engine test for a censored Gaussian copula: Gaussian components against a censored multivariate Gaussian fit.
#include "copula_censored_common.hpp"

#include <cmath>
#include <limits>
#include <vector>

using namespace copula_censored_test;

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
