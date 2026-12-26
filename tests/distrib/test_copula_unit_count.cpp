// Reference, probability-sum, zero-inflated, large-mean and table-reuse tests for Gaussian copulas with counts.
#include "copula_unit_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

constexpr const char* file = "distrib_copula_interval.csv";
using corr = lp::unstructured_corr_pdmat;

using count_one = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib, ld::poisson_distrib>;
using count_two = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::poisson_distrib, ld::gamma1_distrib,
                                                ld::negbin2_distrib>;
using count_three = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::poisson_distrib>;
using zip_t = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated>;
using zip_cop = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib, zip_t>;

const count_one one_law(corr(2), {0, 1});
const count_two two_law(corr(3), {0, 1, 2});
const count_three three_law(corr(3), {0, 0, 0});

// bounds: twice the errors measured with gcc
constexpr double bound_one[6] = {6, 12, 40, 70, 30, 60};
constexpr double bound_two[6] = {11, 60, 30, 150, 110, 400};
constexpr double bound_three[6] = {11, 18, 40, 30, 40, 140};

const double nan_ = std::numeric_limits<double>::quiet_NaN();

}  // namespace

TEST_CASE("copula unit count: reference against mpmath") {
  copula_unit_test::check_copula_cases(one_law, "count_one", "cov", bound_one, file, true);
  copula_unit_test::check_copula_cases(ld::mv_censored_distrib<count_two>(two_law), "count_two", "cov", bound_two, file);
  copula_unit_test::check_copula_cases(three_law, "count_three", "cov", bound_three, file, true);
}

TEST_CASE("copula unit count: two Poisson counts sum to 1 with Poisson margins") {
  const count_three law(corr(2), {0, 0});
  const double mu0 = 1.5, mu1 = 2.5;
  const double par[3] = {mu0, mu1, std::atanh(0.5)};
  std::vector<double> w(static_cast<std::size_t>(law.state_size()));
  const auto st = law.theta_state(nullptr, w.data());

  double total = 0.0;
  double m0[41] = {}, m1[41] = {};
  for (int i = 0; i <= 40; ++i) {
    for (int j = 0; j <= 40; ++j) {
      const double y[2] = {static_cast<double>(i), static_cast<double>(j)};
      const double p = std::exp(law.logpdf(st, y, par));
      total += p;
      m0[i] += p;
      m1[j] += p;
    }
  }
  CHECK(std::fabs(total - 1.0) <= 1e-12);
  const ld::poisson_distrib p0{mu0}, p1{mu1};
  for (int i = 0; i <= 40; ++i) {
    CHECK(std::fabs(m0[i] - std::exp(p0.logpmf(i))) <= 1e-12);
    CHECK(std::fabs(m1[i] - std::exp(p1.logpmf(i))) <= 1e-12);
  }
}

TEST_CASE("copula unit count: one count beside a missing component equals its own log-mass") {
  const ld::mv_unit_kernel<count_one> kern(one_law, true);
  const double par[4] = {0.5, 1.3, 3.2, 0.4};
  const double y[2] = {nan_, 4.0};
  std::vector<double> w(static_cast<std::size_t>(kern.scratch_size(0, 0)));
  const double got = kern.value(kern.prepare(y, par, 0, 0, w.data()));
  const double ref = ld::poisson_distrib{3.2}.logpmf(4.0);
  CHECK(std::fabs(got - ref) <= 1e-13);
}

TEST_CASE("copula unit count: zero-inflated Poisson beside Gaussian") {
  const int codes[2] = {0, 1};
  const zip_t proto{.parent = ld::poisson_distrib{2.0}, .atom_alr = {-1.0}, .point = {0.0}};
  const zip_cop law(corr(2), codes, 2, ld::gaussian1_distrib{}, proto);
  const ld::mv_unit_kernel<zip_cop> kern(law, true);
  const double par[5] = {0.3, 1.2, 2.5, -0.8, 0.45};
  std::vector<double> w(static_cast<std::size_t>(kern.scratch_size(1, 0)));

  // Summing over the count margin recovers the Gaussian marginal density at y0.
  const double y0 = 0.7;
  double sum_p = 0.0;
  for (int k = 0; k <= 50; ++k) {
    const double y[2] = {y0, static_cast<double>(k)};
    sum_p += std::exp(kern.value(kern.prepare(y, par, 0, 0, w.data())));
  }
  const double g_ref = std::exp(ld::gaussian1_distrib{par[0], par[1]}.logpdf(y0));
  CHECK(std::fabs(sum_p - g_ref) <= 1e-12);

  // Value with missing Gaussian equals the zero-inflated log-mass, and d1 matches central differences at y = 0, 1, 5.
  const zip_t zlaw{.parent = ld::poisson_distrib{par[2]}, .atom_alr = {par[3]}, .point = {0.0}};
  for (double yk : {0.0, 1.0, 5.0}) {
    const double y_m[2] = {nan_, yk};
    const double v_m = kern.value(kern.prepare(y_m, par, 0, 0, w.data()));
    CHECK(std::fabs(v_m - zlaw.logpmf(yk)) <= 1e-13);

    const double y[2] = {y0, yk};
    double g[5] = {};
    const auto u = kern.prepare(y, par, 1, 0, w.data());
    kern.d1(u, g);
    for (int p = 0; p < 5; ++p) {
      const double h = 1e-6 * std::fmax(1.0, std::fabs(par[p]));
      double pp[5], pm[5];
      for (int q = 0; q < 5; ++q) pp[q] = pm[q] = par[q];
      pp[p] += h;
      pm[p] -= h;
      const double fd = (kern.value(kern.prepare(y, pp, 0, 0, w.data())) -
                         kern.value(kern.prepare(y, pm, 0, 0, w.data()))) / (2.0 * h);
      CHECK(std::fabs(g[p] - fd) <= 1e-7 * std::fmax(1.0, std::fabs(g[p])));
    }
  }
}

TEST_CASE("copula unit count: Poisson mean 1e6 at y = 1000000") {
  const ld::mv_unit_kernel<count_one> kern(one_law);
  const double par[4] = {0.2, 1.1, 1e6, 0.35};
  const double y[2] = {0.5, 1000000.0};
  std::vector<double> w(static_cast<std::size_t>(kern.scratch_size(2, 0)));
  const auto u = kern.prepare(y, par, 2, 0, w.data());
  const double val = kern.value(u);
  double g[4] = {}, H[16] = {};
  kern.d1(u, g);
  kern.d2(u, H);
  CHECK(std::isfinite(val));
  for (double v : g) CHECK(std::isfinite(v));
  for (double v : H) CHECK(std::isfinite(v));

  for (int p = 0; p < 4; ++p) {
    const double h = (p == 2 ? 1e-3 : 1e-6) * std::fmax(1.0, std::fabs(par[p]));
    double pp[4], pm[4];
    for (int q = 0; q < 4; ++q) pp[q] = pm[q] = par[q];
    pp[p] += h;
    pm[p] -= h;
    const double fd = (kern.value(kern.prepare(y, pp, 0, 0, w.data())) -
                       kern.value(kern.prepare(y, pm, 0, 0, w.data()))) / (2.0 * h);
    CHECK(std::fabs(g[p] - fd) <= 1e-6 * std::fmax(1.0, std::fabs(g[p])));
  }
}

TEST_CASE("copula unit count: kept table with alternating interval and non-interval units") {
  const ld::mv_unit_kernel<count_one> kern(one_law);
  constexpr int P = 4;
  constexpr int A = 1;
  double par[P] = {0.2, 1.1, 2.5, 0.4};
  const double xi[P] = {0.5, -0.3, 0.7, -0.4};
  double M[P * P] = {};
  for (int i = 0; i < P; ++i)
    for (int j = 0; j < P; ++j) M[i * P + j] = (i == j ? 1.0 : 0.25) * (i + 1) * (j + 1) * 0.1;

  auto eval = [&](const double* y, int order, std::vector<double>& w, bool reuse) {
    std::vector<double> out(static_cast<std::size_t>(2 + 2 * P + 2 * P * P), 0.0);
    auto u = kern.prepare(y, par, order, A, w.data(), reuse);
    out[0] = kern.value(u);
    kern.d1(u, out.data() + 2);
    kern.d2(u, out.data() + 2 + P);
    if (order >= 3) {
      kern.set_directions(u, xi);
      kern.d3_contracted(u, M, out.data() + 2 + P + P * P, out.data() + 2 + 2 * P + P * P);
    }
    if (order == 4) kern.d4_contracted(u, M, out.data() + 1);
    return out;
  };

  const double y_seq[6][2] = {{0.1, 0.0}, {0.3, 3.0}, {-0.2, 0.0}, {0.5, 2.0}, {0.4, 5.0}, {-0.1, 0.0}};
  std::vector<double> kept(static_cast<std::size_t>(kern.scratch_size(4, A)), 0.0);
  for (int i = 0; i < 6; ++i) {
    par[0] += 0.05;
    if (i == 3) par[3] += 0.1;
    const int order = i < 2 ? 2 : i < 4 ? 3 : 4;
    std::vector<double> fresh(kept.size(), nan_);
    CHECK(eval(y_seq[i], order, kept, true) == eval(y_seq[i], order, fresh, false));
  }
}
