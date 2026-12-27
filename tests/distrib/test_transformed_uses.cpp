// Uses of transformed_distrib when the map loses mass: normal and Student scores,
// agreement between log_cdf/log_ccdf and score_log_tail when the lost mass is negligible,
// finite mixtures, truncation, censoring, derivatives of truncated and censored log-densities,
// a Gaussian copula with a margin that loses mass, and expected information. Set LAPLACE_PRINT_ERRORS=1 to print the largest errors.
#include <doctest/doctest.h>

#include "check_common.hpp"

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_student_score.hpp>
#include <laplace/distrib/transformed.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace lb = laplace::bijector;
namespace ld = laplace::distrib;

using laplace_distrib_check::as_vec;
using laplace_distrib_check::diff5;
using laplace_distrib_check::lderiv;
using laplace_distrib_check::position_of;
using laplace_distrib_check::sorted_indices;

using tgauss = ld::transformed_distrib<ld::gaussian1_distrib>;

namespace {

constexpr double score_deriv_bound = 1e-15;    // measured 1.3e-16
constexpr double student_score_bound = 1e-15;  // measured 0
constexpr double censored_val_bound = 1e-15;   // measured 2.2e-16

double vec_rel_err(const std::vector<double>& a, const std::vector<double>& b) {
  double scale = 1.0, err = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    scale = std::fmax(scale, std::fabs(b[i]));
    err = std::fmax(err, std::fabs(a[i] - b[i]));
  }
  return err / scale;
}

template <class Build>
double check_fd_d1_d2(const Build& build, const std::vector<double>& th, double y, double bound, const char* label) {
  double worst = 0.0;
  for (int K = 1; K <= 2; ++K) {
    const auto exact = lderiv(build(th.data()), y, K);
    double scale = 0.0;
    for (double e : exact) scale = std::fmax(scale, std::fabs(e));
    if (!(scale > 0.0)) scale = 1.0;
    for (const auto& idx : sorted_indices(2, K)) {
      const int j = idx.back();
      const std::vector<int> lower(idx.begin(), idx.end() - 1);
      const double h = 1e-3 * std::fmax(1e-3, std::fabs(th[j]));
      const auto fd = diff5([&](const double* t) { return lderiv(build(t), y, K - 1); }, th, j, h);
      const double e = exact[position_of(2, idx)], a = fd[position_of(2, lower)];
      const double err = std::fabs(e - a) / scale;
      worst = std::fmax(worst, err);
      INFO(std::string(label) << " K=" << K << " comp " << position_of(2, idx) << " exact " << e << " fd " << a);
      CHECK(err <= bound);
    }
  }
  return worst;
}

}  // namespace

TEST_CASE("transformed uses: normal and Student scores") {
  const double mu = 0.5, s = 1.3;
  const ld::gaussian1_distrib p{mu, s};
  const auto d_log = ld::transformed(p, lb::scalar_bijector{lb::scalar_bijector_map::log});
  const auto d_inv = ld::transformed(p, lb::scalar_bijector{lb::scalar_bijector_map::inverse});

  double worst_z = 0.0, worst_zd = 0.0, worst_t = 0.0;
  for (double y : {-3.0, -0.5, 0.2, 1.1}) {
    const double x = std::exp(y);
    const double z_ref = (x - mu) / s;
    const double z = ld::distrib_normal_score(d_log, y);
    const double ez = std::fabs(z - z_ref) / std::fmax(std::fabs(z_ref), 1.0);
    worst_z = std::fmax(worst_z, ez);
    CHECK(ez <= score_deriv_bound);

    const auto z1 = ld::distrib_normal_score_d1(d_log, y, z);
    const auto z2 = ld::distrib_normal_score_d2(d_log, y, z, z1);
    const auto z3 = ld::distrib_normal_score_d3(d_log, y, z, z1, z2);
    const auto z4 = ld::distrib_normal_score_d4(d_log, y, z, z1, z2, z3);

    const double e1 = vec_rel_err(as_vec<2, 1>(z1), {-1.0 / s, -z_ref / s});
    const double e2 = vec_rel_err(as_vec<2, 2>(z2), {0.0, 1.0 / (s * s), 2.0 * z_ref / (s * s)});

    const double zp = ld::distrib_normal_score(p, x);
    const auto zp1 = ld::distrib_normal_score_d1(p, x, zp);
    const auto zp2 = ld::distrib_normal_score_d2(p, x, zp, zp1);
    const auto zp3 = ld::distrib_normal_score_d3(p, x, zp, zp1, zp2);
    const auto zp4 = ld::distrib_normal_score_d4(p, x, zp, zp1, zp2, zp3);
    const double e3 = vec_rel_err(as_vec<2, 3>(z3), as_vec<2, 3>(zp3));
    const double e4 = vec_rel_err(as_vec<2, 4>(z4), as_vec<2, 4>(zp4));
    worst_zd = std::fmax(worst_zd, std::fmax(std::fmax(e1, e2), std::fmax(e3, e4)));
    CHECK(e1 <= score_deriv_bound);
    CHECK(e2 <= score_deriv_bound);
    CHECK(e3 <= score_deriv_bound);
    CHECK(e4 <= score_deriv_bound);

    const double ts = ld::distrib_student_score(d_log, y, 5.0);
    const double ts_ref = ld::distrib_student_score(p, x, 5.0);
    const double et = std::fabs(ts - ts_ref) / std::fmax(std::fabs(ts_ref), 1.0);
    worst_t = std::fmax(worst_t, et);
    CHECK(et <= student_score_bound);
  }

  for (double y : {0.4, 1.0, 5.0}) {
    const double x = 1.0 / y;
    const double zp = ld::distrib_normal_score(p, x);
    const auto zp1 = ld::distrib_normal_score_d1(p, x, zp);
    const auto zp2 = ld::distrib_normal_score_d2(p, x, zp, zp1);
    const auto zp3 = ld::distrib_normal_score_d3(p, x, zp, zp1, zp2);
    const auto zp4 = ld::distrib_normal_score_d4(p, x, zp, zp1, zp2, zp3);

    const double z = ld::distrib_normal_score(d_inv, y);
    const double ez = std::fabs(z - (-zp)) / std::fmax(std::fabs(zp), 1.0);
    worst_z = std::fmax(worst_z, ez);
    CHECK(ez <= score_deriv_bound);

    const auto z1 = ld::distrib_normal_score_d1(d_inv, y, z);
    const auto z2 = ld::distrib_normal_score_d2(d_inv, y, z, z1);
    const auto z3 = ld::distrib_normal_score_d3(d_inv, y, z, z1, z2);
    const auto z4 = ld::distrib_normal_score_d4(d_inv, y, z, z1, z2, z3);
    auto neg = [](std::vector<double> v) {
      for (double& e : v) e = -e;
      return v;
    };
    const double e1 = vec_rel_err(as_vec<2, 1>(z1), neg(as_vec<2, 1>(zp1)));
    const double e2 = vec_rel_err(as_vec<2, 2>(z2), neg(as_vec<2, 2>(zp2)));
    const double e3 = vec_rel_err(as_vec<2, 3>(z3), neg(as_vec<2, 3>(zp3)));
    const double e4 = vec_rel_err(as_vec<2, 4>(z4), neg(as_vec<2, 4>(zp4)));
    worst_zd = std::fmax(worst_zd, std::fmax(std::fmax(e1, e2), std::fmax(e3, e4)));
    CHECK(e1 <= score_deriv_bound);
    CHECK(e2 <= score_deriv_bound);
    CHECK(e3 <= score_deriv_bound);
    CHECK(e4 <= score_deriv_bound);

    const double ts = ld::distrib_student_score(d_inv, y, 5.0);
    const double ts_ref = -ld::distrib_student_score(p, x, 5.0);
    const double et = std::fabs(ts - ts_ref) / std::fmax(std::fabs(ts_ref), 1.0);
    worst_t = std::fmax(worst_t, et);
    CHECK(et <= student_score_bound);
  }

  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    std::printf("transformed uses scores: normal %.3g, derivs %.3g, student %.3g\n", worst_z, worst_zd, worst_t);
}

TEST_CASE("transformed uses: log_cdf/log_ccdf against score_log_tail when lost mass is tiny") {
  const auto d = ld::transformed(ld::gaussian1_distrib{170.0, 10.0}, lb::scalar_bijector{lb::scalar_bijector_map::log});
  double worst = 0.0;
  for (double x : {140.0, 165.0, 170.0, 171.0, 200.0}) {
    const double y = std::log(x);
    const double lf = d.log_cdf(y), sf = d.score_log_tail(y, false);
    const double ls = d.log_ccdf(y), ss = d.score_log_tail(y, true);
    const double ef = std::fabs(lf - sf) / std::fmax(std::fabs(sf), 1.0);
    const double es = std::fabs(ls - ss) / std::fmax(std::fabs(ss), 1.0);
    worst = std::fmax(worst, std::fmax(ef, es));
    INFO("x = " << x << " ef = " << ef << " es = " << es);
    CHECK(ef <= 1e-13);
    CHECK(es <= 1e-13);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    std::printf("transformed uses two routes: worst rel err %.3g\n", worst);
}

TEST_CASE("transformed uses: finite mixture of transformed Gaussians") {
  const tgauss c0 =
      ld::transformed(ld::gaussian1_distrib{0.5, 1.3}, lb::scalar_bijector{lb::scalar_bijector_map::log});
  const tgauss c1 =
      ld::transformed(ld::gaussian1_distrib{3.0, 1.0}, lb::scalar_bijector{lb::scalar_bijector_map::log});
  const ld::finite_mixture_distrib<tgauss, 2> mix{.component = {c0, c1}, .mix_alr = {0.0}};

  double worst_cdf = 0.0;
  for (double y : {-2.0, 0.0, 0.7, 1.5, 3.0}) {
    const double ref_lf = std::log(0.5 * c0.cdf(y) + 0.5 * c1.cdf(y));
    const double ref_ls = std::log(0.5 * c0.ccdf(y) + 0.5 * c1.ccdf(y));
    const double ef = std::fabs(mix.log_cdf(y) - ref_lf) / std::fmax(std::fabs(ref_lf), 1.0);
    const double es = std::fabs(mix.log_ccdf(y) - ref_ls) / std::fmax(std::fabs(ref_ls), 1.0);
    worst_cdf = std::fmax(worst_cdf, std::fmax(ef, es));
    CHECK(ef <= 1e-13);
    CHECK(es <= 1e-13);
  }

  const double M = std::exp(ld::distrib_log_total_mass(mix));
  double worst_q = 0.0;
  for (double p : {0.3, 0.8 * M}) {
    const double q = ld::distrib_quantile(mix, p);
    const double eq = std::fabs(mix.cdf(q) - p);
    worst_q = std::fmax(worst_q, eq);
    CHECK(eq <= 1e-12);
  }
  CHECK(std::isnan(ld::distrib_quantile(mix, 0.5 * (1.0 + M))));

  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    std::printf("transformed uses mixture: cdf %.3g, quantile %.3g\n", worst_cdf, worst_q);
}

TEST_CASE("transformed uses: truncated transformed Gaussian") {
  const ld::gaussian1_distrib p{0.5, 1.3};
  const auto d = ld::transformed(p, lb::scalar_bijector{lb::scalar_bijector_map::log});

  const auto t_hi = ld::truncated(d, 0.0, ld::distrib_infinity);
  const double p_gt_1 = p.ccdf(1.0);
  const double e_ln1 = std::fabs(t_hi.log_norm() - std::log(p_gt_1));
  const double ref_cdf = (laplace::math::Phi((std::exp(0.9) - 0.5) / 1.3) - laplace::math::Phi(0.5 / 1.3)) / p_gt_1;
  const double e_cdf = std::fabs(t_hi.cdf(0.9) - ref_cdf);
  CHECK(e_ln1 <= 1e-13);
  CHECK(e_cdf <= 1e-13);

  const auto t_lo = ld::truncated(d, -ld::distrib_infinity, 0.4);
  const double ref_ln2 = std::log(p.cdf(std::exp(0.4)) - p.cdf(0.0));
  const double e_ln2 = std::fabs(t_lo.log_norm() - ref_ln2);
  CHECK(e_ln2 <= 1e-13);

  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    std::printf("transformed uses truncated: log_norm_hi %.3g, cdf %.3g, log_norm_lo %.3g\n", e_ln1, e_cdf, e_ln2);
}

TEST_CASE("transformed uses: censored transformed Gaussian") {
  const ld::gaussian1_distrib p{0.5, 1.3};
  const auto d = ld::transformed(p, lb::scalar_bijector{lb::scalar_bijector_map::log});

  const ld::censored_distrib<tgauss> c_right{.parent = d, .upper = ld::distrib_infinity};
  const double ref_r = p.log_ccdf(std::exp(0.4));
  const double er = std::fabs(c_right.logpdf(0.4) - ref_r);
  CHECK(er <= censored_val_bound);

  const ld::censored_distrib<tgauss> c_left{.parent = d, .upper = 0.4};
  const double ref_l = std::log(p.cdf(std::exp(0.4)) - p.cdf(0.0));
  const double el = std::fabs(c_left.logpdf(-ld::distrib_infinity) - ref_l);
  CHECK(el <= censored_val_bound);

  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    std::printf("transformed uses censored: right %.3g, left %.3g\n", er, el);
}

TEST_CASE("transformed uses: derivatives of order 1 and 2 of truncated and censored log-densities") {
  const std::vector<double> th{0.5, 1.3};
  const auto make_d = [](const double* t) {
    return ld::transformed(ld::gaussian1_distrib{t[0], t[1]}, lb::scalar_bijector{lb::scalar_bijector_map::log});
  };
  const double e_th = check_fd_d1_d2(
      [&](const double* t) { return ld::truncated(make_d(t), 0.0, ld::distrib_infinity); }, th, 0.9, 2e-10,
      "truncated [0, inf)");
  const double e_tl = check_fd_d1_d2(
      [&](const double* t) { return ld::truncated(make_d(t), -ld::distrib_infinity, 0.4); }, th, -0.2, 2e-10,
      "truncated (-inf, 0.4]");
  const double e_cr = check_fd_d1_d2(
      [&](const double* t) { return ld::censored_distrib<tgauss>{.parent = make_d(t), .upper = ld::distrib_infinity}; },
      th, 0.4, 2e-10, "right censored");
  const double e_cl = check_fd_d1_d2(
      [&](const double* t) { return ld::censored_distrib<tgauss>{.parent = make_d(t), .upper = 0.4}; }, th,
      -ld::distrib_infinity, 2e-10, "left censored");

  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    std::printf("transformed uses fd d1/d2: trunc_hi %.3g, trunc_lo %.3g, cens_r %.3g, cens_l %.3g\n", e_th, e_tl, e_cr,
                e_cl);
}

TEST_CASE("transformed uses: expected_info equals the parent's") {
  const ld::gaussian1_distrib p{0.5, 1.3};
  const auto d = ld::transformed(p, lb::scalar_bijector{lb::scalar_bijector_map::log});
  const auto id = d.expected_info();
  const auto ip = p.expected_info();
  for (int i = 0; i < id.size; ++i) CHECK(id[i] == ip[i]);
}

TEST_CASE("transformed uses: Gaussian copula with a margin that loses mass") {
  namespace lp = laplace::pdmat;
  // The law of (log X1, X2) at (y1, y2) is that of (X1, X2) at (exp(y1), y2) times exp(y1), on both sides of the median.
  using corr = ld::mvgaussian1_distrib<lp::unstructured_corr_pdmat>;
  const auto proto = ld::transformed(ld::gaussian1_distrib{0.5, 1.3}, lb::scalar_bijector{lb::scalar_bijector_map::log});
  const int codes[2] = {0, 1};
  const ld::elliptical_copula_distrib<corr, tgauss, ld::gaussian1_distrib> ly(
      lp::unstructured_corr_pdmat(2), codes, 2, proto, ld::gaussian1_distrib{0.0, 1.0});
  const ld::elliptical_copula_distrib<corr, ld::gaussian1_distrib> lx(lp::unstructured_corr_pdmat(2), {0, 0});
  const std::vector<double> par = {0.5, 1.3, -0.2, 0.8, 0.6};
  std::vector<double> wy(ly.state_size() + 1), wx(lx.state_size() + 1), sy(ly.scratch_size() + 1),
      sx(lx.scratch_size() + 1);
  const auto ty = ly.theta_state(nullptr, wy.data());
  const auto tx = lx.theta_state(nullptr, wx.data());
  double worst = 0.0;
  for (double y1 : {-3.0, -1.0, -0.6, 0.0, 1.2}) {
    const double y[2] = {y1, 0.3}, x[2] = {std::exp(y1), 0.3};
    const double ref = lx.logpdf(tx, x, par.data()) + y1;
    const double e0 = std::fabs(ly.logpdf(ty, y, par.data()) - ref) / std::fmax(1.0, std::fabs(ref));
    std::vector<double> gy(par.size()), gx(par.size());
    REQUIRE(ly.template logpdf_dk<0, 1>(ty, y, par.data(), nullptr, gy.data(), sy.data()));
    REQUIRE(lx.template logpdf_dk<0, 1>(tx, x, par.data(), nullptr, gx.data(), sx.data()));
    const double e1 = vec_rel_err(gy, gx);
    worst = std::fmax(worst, std::fmax(e0, e1));
    CHECK(e0 <= 1e-14);
    CHECK(e1 <= 1e-14);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) std::printf("transformed uses copula: value and gradient %.3g\n", worst);
}
