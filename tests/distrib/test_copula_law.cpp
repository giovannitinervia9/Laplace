// Distribution-level tests for elliptical_copula_distrib: concept check,
// logpdf and derivatives, independence limit, support boundary, simulation,
// and constructor validation.
#include <doctest/doctest.h>

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace copula_law_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

using CovCopula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::unstructured_corr_pdmat>,
                                                ld::gamma1_distrib, ld::weibull_distrib>;
using PrecCopula =
    ld::elliptical_copula_distrib<ld::mvgaussian2_distrib<lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>>,
                                  ld::gamma1_distrib, ld::student_t1_distrib>;

static_assert(ld::multivariate_distrib<CovCopula>);
static_assert(ld::multivariate_distrib<PrecCopula>);

template <class Copula>
void simulate_copula_moments(const Copula& law, const std::vector<double>& par, int n_units, std::uint64_t seed,
                             double& mean0, double& mean1, double& corr_z) {
  const int P = law.param_size(0);
  const int wsz = std::max(1, law.rng_scratch_size());

  Kokkos::View<double*, Kokkos::LayoutRight> par_v("par", P);
  Kokkos::View<double**, Kokkos::LayoutRight> y_v("y", n_units, 2);
  Kokkos::View<double**, Kokkos::LayoutRight> work("work", n_units, wsz);

  auto hpar = Kokkos::create_mirror_view(par_v);
  for (int k = 0; k < P; ++k) hpar(k) = par[k];
  Kokkos::deep_copy(par_v, hpar);

  Kokkos::parallel_for(
      "copula_rng_sim", n_units, KOKKOS_LAMBDA(int i) {
        law.rng(par_v.data(), seed, static_cast<std::uint64_t>(i), &y_v(i, 0), &work(i, 0));
      });
  Kokkos::fence();

  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y_v);
  const ld::gamma1_distrib g0{par[0], par[1]};
  const ld::weibull_distrib w1{par[2], par[3]};

  double s0 = 0.0, s1 = 0.0;
  double sz0 = 0.0, sz1 = 0.0, sz00 = 0.0, sz11 = 0.0, sz01 = 0.0;
  for (int i = 0; i < n_units; ++i) {
    const double y0 = hy(i, 0);
    const double y1 = hy(i, 1);
    s0 += y0;
    s1 += y1;
    const double z0 = ld::distrib_normal_score(g0, y0);
    const double z1 = ld::distrib_normal_score(w1, y1);
    sz0 += z0;
    sz1 += z1;
    sz00 += z0 * z0;
    sz11 += z1 * z1;
    sz01 += z0 * z1;
  }
  const double inv_n = 1.0 / static_cast<double>(n_units);
  mean0 = s0 * inv_n;
  mean1 = s1 * inv_n;
  const double mz0 = sz0 * inv_n;
  const double mz1 = sz1 * inv_n;
  const double vz0 = sz00 * inv_n - mz0 * mz0;
  const double vz1 = sz11 * inv_n - mz1 * mz1;
  const double covz = sz01 * inv_n - mz0 * mz1;
  corr_z = covz / std::sqrt(vz0 * vz1);
}

}  // namespace copula_law_test

TEST_CASE("copula law: logpdf, logpdf_dk, and gradient in y") {
  namespace ld = laplace::distrib;
  namespace lp = laplace::pdmat;

  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::unstructured_corr_pdmat>,
                                               ld::gaussian1_distrib, ld::gamma1_distrib, ld::weibull_distrib>;
  const Copula law(lp::unstructured_corr_pdmat(3), {0, 1, 2});
  const ld::mv_unit_kernel<Copula> kern(law);

  const int d = law.dim();
  const int P = law.param_size(0);
  const std::vector<double> y = {0.4, 2.3, 1.7};
  const std::vector<double> par = {0.2, 1.3, 1.8, 0.45, 2.1, 1.6, 0.35, -0.4, 0.25};

  std::vector<double> st_w(law.state_size());
  std::vector<double> sc_w(law.scratch_size());
  const auto st = law.theta_state(nullptr, st_w.data());

  std::vector<double> kern_w(kern.scratch_size(2, 0));
  const auto u = kern.prepare(y.data(), par.data(), 2, 0, kern_w.data());
  const double kv = kern.value(u);
  std::vector<double> kd1(P), kd2(std::size_t(P) * P);
  kern.d1(u, kd1.data());
  kern.d2(u, kd2.data());

  const double lv = law.logpdf(st, y.data(), par.data());
  CHECK(std::fabs(lv - kv) <= 1e-14 * std::fabs(kv));

  double out0 = 0.0;
  CHECK(law.template logpdf_dk<0, 0>(st, y.data(), par.data(), nullptr, &out0, sc_w.data()));
  CHECK(std::fabs(out0 - kv) <= 1e-14 * std::fabs(kv));

  const int idx1[1] = {0};
  CHECK(!law.template logpdf_dk<1>(st, y.data(), par.data(), idx1, &out0, sc_w.data()));

  std::vector<double> g(P);
  CHECK(law.template logpdf_dk<0, 1>(st, y.data(), par.data(), nullptr, g.data(), sc_w.data()));
  for (int i = 0; i < P; ++i) CHECK(std::fabs(g[i] - kd1[i]) <= 1e-14 * std::fmax(1.0, std::fabs(kd1[i])));

  std::vector<double> H(lp::packed_size(P));
  CHECK(law.template logpdf_dk<0, 2>(st, y.data(), par.data(), nullptr, H.data(), sc_w.data()));
  for (int i = 0; i < P; ++i) {
    for (int j = 0; j <= i; ++j) {
      const double ref = kd2[std::size_t(i) * P + j];
      CHECK(std::fabs(H[lp::packed_index(i, j)] - ref) <= 1e-14 * std::fmax(1.0, std::fabs(ref)));
    }
  }

  std::vector<double> dy(d);
  CHECK(law.template logpdf_dy_dk<1, 0>(st, y.data(), par.data(), nullptr, dy.data(), sc_w.data()));
  const double h = 1e-6;
  double max_ref = 0.0;
  double max_err = 0.0;
  for (int k = 0; k < d; ++k) {
    auto yp = y;
    auto ym = y;
    yp[k] += h;
    ym[k] -= h;
    const double fd = (law.logpdf(st, yp.data(), par.data()) - law.logpdf(st, ym.data(), par.data())) / (2.0 * h);
    max_ref = std::fmax(max_ref, std::fabs(fd));
    max_err = std::fmax(max_err, std::fabs(dy[k] - fd));
  }
  CHECK(max_err / (max_ref > 0.0 ? max_ref : 1.0) <= 1e-7);
}

TEST_CASE("copula law: independence at ar1 parameter 0") {
  namespace ld = laplace::distrib;
  namespace lp = laplace::pdmat;

  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::ar1_pdmat>, ld::gaussian1_distrib,
                                               ld::gamma1_distrib, ld::student_t1_distrib>;
  const Copula law(lp::ar1_pdmat(3), {0, 1, 2});
  std::vector<double> st_w(law.state_size());
  const auto st = law.theta_state(nullptr, st_w.data());

  const ld::gaussian1_distrib m0{0.5, 1.4};
  const ld::gamma1_distrib m1{2.2, 0.4};
  const ld::student_t1_distrib m2{-0.3, 1.1, 6.0};
  const std::vector<double> par = {m0.mu, m0.sigma, m1.mu, m1.phi, m2.mu, m2.sigma, m2.nu, 0.0};

  std::mt19937_64 rng(2026122302ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::gamma_distribution<double> gd(1.0 / m1.phi, m1.mu * m1.phi);

  double worst_rel = 0.0;
  for (int i = 0; i < 100; ++i) {
    const double y[3] = {m0.mu + m0.sigma * nd(rng), gd(rng), m2.mu + m2.sigma * nd(rng)};
    const double got = law.logpdf(st, y, par.data());
    const double ref = m0.logpdf(y[0]) + m1.logpdf(y[1]) + m2.logpdf(y[2]);
    const double scale = std::fmax(1.0, std::fabs(ref));
    worst_rel = std::fmax(worst_rel, std::fabs(got - ref) / scale);
  }
  CHECK(worst_rel <= 1e-13);
}

TEST_CASE("copula law: y outside margin support returns -infinity") {
  namespace ld = laplace::distrib;
  namespace lp = laplace::pdmat;

  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::unstructured_corr_pdmat>,
                                               ld::gaussian1_distrib, ld::gamma1_distrib>;
  const Copula law(lp::unstructured_corr_pdmat(2), {0, 1});
  std::vector<double> st_w(law.state_size());
  std::vector<double> sc_w(law.scratch_size());
  const auto st = law.theta_state(nullptr, st_w.data());

  const std::vector<double> par = {0.0, 1.0, 2.0, 0.5, 0.3};
  const double y_bad[2] = {0.5, -1.0};
  const double val = law.logpdf(st, y_bad, par.data());
  CHECK(val == -ld::distrib_infinity);

  std::vector<double> g(law.param_size(0));
  CHECK(law.template logpdf_dk<0, 1>(st, y_bad, par.data(), nullptr, g.data(), sc_w.data()));
  for (double v : g) CHECK(std::isnan(v));
}

TEST_CASE("copula law: simulation moments and normal-score correlation") {
  namespace ld = laplace::distrib;
  namespace lp = laplace::pdmat;

  using Copula = copula_law_test::CovCopula;
  const lp::unstructured_corr_pdmat s(2);
  const Copula law(s, {0, 1});

  const double mu_g = 2.5;
  const double phi_g = 0.4;
  const double m_w = 1.8;
  const double sig_w = 1.5;
  const double eta = 0.7;
  const std::vector<double> par = {mu_g, phi_g, m_w, sig_w, eta};

  // Exact R_12 = tanh(eta) for unstructured_corr_pdmat of dimension 2.
  const double R12 = std::tanh(eta);

  constexpr int n_units = 200000;
  double mean0 = 0.0, mean1 = 0.0, corr_z = 0.0;
  copula_law_test::simulate_copula_moments(law, par, n_units, 2026122303ULL, mean0, mean1, corr_z);

  const double se0 = std::sqrt(phi_g) * mu_g / std::sqrt(double(n_units));
  const double var_w = m_w * m_w * (std::exp(std::lgamma(1.0 + 2.0 / sig_w) - 2.0 * std::lgamma(1.0 + 1.0 / sig_w)) - 1.0);
  const double se1 = std::sqrt(var_w / double(n_units));

  CHECK(std::fabs(mean0 - mu_g) <= 5.0 * se0);
  CHECK(std::fabs(mean1 - m_w) <= 5.0 * se1);
  CHECK(std::fabs(corr_z - R12) <= 0.01);
}

TEST_CASE("copula law: constructors validate dimension and margin codes") {
  namespace ld = laplace::distrib;
  namespace lp = laplace::pdmat;

  using Copula = copula_law_test::CovCopula;

  // Wrong length.
  CHECK_THROWS_AS(Copula(lp::unstructured_corr_pdmat(3), {0, 1}), std::invalid_argument);
  const int codes2[2] = {0, 1};
  CHECK_THROWS_AS(Copula(lp::unstructured_corr_pdmat(3), codes2, 2, ld::gamma1_distrib{}, ld::weibull_distrib{}),
                  std::invalid_argument);

  // Wrong code (negative or >= sizeof...(D)).
  CHECK_THROWS_AS(Copula(lp::unstructured_corr_pdmat(2), {-1, 0}), std::invalid_argument);
  CHECK_THROWS_AS(Copula(lp::unstructured_corr_pdmat(2), {0, 2}), std::invalid_argument);
  const int bad_codes[2] = {0, 2};
  CHECK_THROWS_AS(Copula(lp::unstructured_corr_pdmat(2), bad_codes, 2, ld::gamma1_distrib{}, ld::weibull_distrib{}),
                  std::invalid_argument);

  // Dimension d = 1.
  CHECK_THROWS_AS(Copula(lp::unstructured_corr_pdmat(1), {0}), std::invalid_argument);
  const int codes1[1] = {0};
  CHECK_THROWS_AS(Copula(lp::unstructured_corr_pdmat(1), codes1, 1, ld::gamma1_distrib{}, ld::weibull_distrib{}),
                  std::invalid_argument);
}
