// Reference, Gaussian-equivalence, edge and host-check tests for Gaussian copulas with interval-censored components.
#include "copula_unit_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

constexpr const char* file = "distrib_copula_interval.csv";
using corr = lp::unstructured_corr_pdmat;
using ar1_inverse = lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>;
using log_chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;

using cov_three = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::weibull_distrib,
                                                ld::student_t1_distrib, ld::gamma1_distrib>;
using prec_three = ld::elliptical_copula_distrib<ld::mvgaussian2_distrib<ar1_inverse>, ld::gamma1_distrib,
                                                 ld::student_t1_distrib, ld::gaussian1_distrib>;
using cov_gauss = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib>;
using cov_weib = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::weibull_distrib, ld::gaussian1_distrib>;

using cens_three = ld::mv_censored_distrib<cov_three>;
using cens_prec = ld::mv_censored_distrib<prec_three>;
using cens_gauss = ld::mv_censored_distrib<cov_gauss>;
using cens_weib = ld::mv_censored_distrib<cov_weib>;
using cens_mvg = ld::mv_censored_distrib<ld::mvgaussian1_distrib<log_chol>>;

const cov_three three_law(corr(3), {0, 1, 2});
const prec_three prec_law(ar1_inverse(lp::ar1_pdmat(3)), {0, 1, 2});

// bounds: twice the errors measured with gcc
constexpr double bound_interval[6] = {12, 90, 300, 1200, 700, 3000};
constexpr double bound_interval_prec[6] = {2, 5, 10, 9, 12, 13};

const double inf = std::numeric_limits<double>::infinity();
const double nan_ = std::numeric_limits<double>::quiet_NaN();

}  // namespace

TEST_CASE("copula unit interval: covariance and precision references") {
  copula_unit_test::check_copula_cases(cens_three(three_law), "interval", "cov", bound_interval, file);
  copula_unit_test::check_copula_cases(cens_prec(prec_law), "interval_prec", "prec", bound_interval_prec, file);
}

TEST_CASE("copula unit interval: Gaussian margins match mv_censored_distrib<mvgaussian1>") {
  constexpr int d = 3;
  const cov_gauss cop(corr(d), {0, 0, 0});
  const cens_gauss ccop(cop);
  const double mu[d] = {0.4, -0.7, 1.2};
  const double sd[d] = {1.3, 0.8, 1.5};
  const double eta[3] = {0.5, -0.35, 0.45};
  const double par_cop[9] = {mu[0], sd[0], mu[1], sd[1], mu[2], sd[2], eta[0], eta[1], eta[2]};

  // Map R = L_R L_R' to Sigma = D R D = (D L_R) (D L_R)' in log-Cholesky coordinates.
  const lp::log_cholesky_map<corr> map{corr(d)};
  std::vector<double> lam_r(static_cast<std::size_t>(map.table_size(0)));
  std::vector<double> mw(static_cast<std::size_t>(map.scratch_size(0)));
  map.fill(eta, 0, lam_r.data(), mw.data());
  double par_mvg[9] = {mu[0], mu[1], mu[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < i; ++j) {
      const int idx = lp::packed_index(i, j);
      par_mvg[d + idx] = sd[i] * lam_r[static_cast<std::size_t>(idx)];
    }
    const int diag = lp::packed_index(i, i);
    par_mvg[d + diag] = std::log(sd[i]) + lam_r[static_cast<std::size_t>(diag)];
  }

  // Component 0: interval [0.1, 1.6]; component 1: left-censored (-inf, -0.3]; component 2: observed 0.9.
  const double y[2 * d] = {0.1, -inf, 0.9, 1.6, -0.3, 0.9};

  const ld::mv_unit_kernel<cens_gauss> k_cop(ccop);
  std::vector<double> w_cop(static_cast<std::size_t>(k_cop.scratch_size(0, 0)));
  const double v_cop = k_cop.value(k_cop.prepare(y, par_cop, 0, 0, w_cop.data()));

  const cens_mvg cmvg(ld::mvgaussian1_distrib<log_chol>{log_chol{d}});
  const ld::mv_unit_kernel<cens_mvg> k_mvg(cmvg);
  std::vector<double> w_mvg(static_cast<std::size_t>(k_mvg.scratch_size(0, 0)));
  const double v_mvg = k_mvg.value(k_mvg.prepare(y, par_mvg, 0, 0, w_mvg.data()));

  const double rel = std::fabs(v_cop - v_mvg) / std::fmax(1.0, std::fabs(v_mvg));
  MESSAGE("copula=", v_cop, " mvg=", v_mvg, " rel=", rel);
  CHECK(rel <= 1e-13);
}

TEST_CASE("copula unit interval: wide interval and saturated ends") {
  // Wide interval: scores -9 to 9 exceed the narrow-box width limit and fall back cleanly.
  const cens_gauss law_g(cov_gauss(corr(3), {0, 0, 0}));
  const ld::mv_unit_kernel<cens_gauss> kg(law_g, true);
  const double par_g[9] = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.4, -0.3, 0.25};
  const double y_wide[6] = {-9.0, 0.3, -0.4, 9.0, 0.3, -0.4};
  const double y_miss[6] = {nan_, 0.3, -0.4, nan_, 0.3, -0.4};
  std::vector<double> wg(static_cast<std::size_t>(kg.scratch_size(1, 0)));
  std::vector<double> g_wide(9, 0.0);
  const auto ug = kg.prepare(y_wide, par_g, 1, 0, wg.data());
  const double vw = kg.value(ug);
  kg.d1(ug, g_wide.data());
  const double vm = kg.value(kg.prepare(y_miss, par_g, 0, 0, wg.data()));
  CHECK(std::isfinite(vw));
  CHECK(std::fabs(vw - vm) <= 1e-13);
  for (double gi : g_wide) CHECK(std::isfinite(gi));

  // Interval beyond both saturated ends of a Weibull component:
  // [1e-200, 1e200] saturates to (-inf, +inf) -> missing; [1e200, 2e200] saturates to (+inf, +inf) -> -inf.
  const cens_weib law_w(cov_weib(corr(2), {0, 1}));
  const ld::mv_unit_kernel<cens_weib> kw(law_w, true);
  const double par_w[5] = {1.5, 2.0, 0.2, 1.1, 0.3};
  std::vector<double> ww(static_cast<std::size_t>(kw.scratch_size(1, 0)));
  const double y_all[4] = {1e-200, 0.5, 1e200, 0.5};
  const double y_na[4] = {nan_, 0.5, nan_, 0.5};
  const double y_hi[4] = {1e200, 0.5, 2e200, 0.5};
  const double v_all = kw.value(kw.prepare(y_all, par_w, 0, 0, ww.data()));
  const double v_na = kw.value(kw.prepare(y_na, par_w, 0, 0, ww.data()));
  CHECK(v_all == v_na);

  const auto u_hi = kw.prepare(y_hi, par_w, 1, 0, ww.data());
  std::vector<double> g_hi(5, 0.0);
  kw.d1(u_hi, g_hi.data());
  CHECK(kw.value(u_hi) == -inf);
  CHECK(std::isnan(g_hi[0]));
}

TEST_CASE("copula unit interval: check_records accepts intervals and refuses four events") {
  const cens_three law3(three_law);
  const cens_gauss law4(cov_gauss(corr(4), {0, 0, 0, 0}));
  auto message = [](const auto& law, const std::vector<double>& r, int size) {
    try {
      law.check_records(static_cast<int>(r.size()) / size, size, r.data(), nullptr);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  CHECK(message(law3, {0.5, -1.0, 0.8, 1.5, 1.0, 0.8}, 6) == "");
  const std::string msg = message(law4, {0.0, -inf, 0.5, -1.0, 1.0, 0.2, 1.5, inf}, 8);
  CHECK(msg.find("has 4 components known by an interval or on one side (counts, intervals, one-sided and binary ones "
                 "together); at most 3 are admitted") != std::string::npos);
}
