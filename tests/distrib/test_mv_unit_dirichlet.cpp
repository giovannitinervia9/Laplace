// Unit-level derivatives of dirichlet_distrib (mv_unit_kernel and
// mv_unit_block_kernel) against mpmath references and random units.
#include "mv_unit_common.hpp"

#include <laplace/math/special.hpp>

#include <cmath>
#include <cstdint>

namespace {

using Distrib = laplace::distrib::dirichlet_distrib;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n. The value is the law's own log-density, a sum that cancels to a small number at some points.
constexpr double bound_kernel[6] = {1449, 18, 37, 84, 123, 44};
constexpr double bound_blocks[6] = {1449, 8, 6, 8, 6, 26};
constexpr double bound_random[6] = {4, 80, 8, 33, 17, 204};
constexpr double bound_expected = 8;

std::vector<mv_unit_test::Case> make_random_cases(int c, int A, int n_units, std::mt19937_64& rng) {
  const int P = c;
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(0.5, 20.0);

  std::vector<mv_unit_test::Case> cases(n_units);
  std::vector<double> B(std::size_t(P) * P);
  std::vector<double> signs(P);
  std::vector<double> mu(c);

  for (int i = 0; i < n_units; ++i) {
    mv_unit_test::Case cs;
    cs.d = c;
    cs.A = A;
    cs.par.resize(P);
    double m_max = 0.0;
    for (int k = 0; k < c - 1; ++k) {
      cs.par[k] = nd(rng);
      if (cs.par[k] > m_max) m_max = cs.par[k];
    }
    const double phi = ud(rng);
    cs.par[c - 1] = phi;

    double s = 0.0;
    for (int j = 0; j < c; ++j) {
      mu[j] = std::exp((j < c - 1 ? cs.par[j] : 0.0) - m_max);
      s += mu[j];
    }
    for (int j = 0; j < c; ++j) mu[j] /= s;

    cs.y.resize(c);
    for (;;) {
      double ys = 0.0;
      for (int j = 0; j < c; ++j) {
        std::gamma_distribution<double> gd(phi * mu[j], 1.0);
        cs.y[j] = gd(rng);
        ys += cs.y[j];
      }
      if (!(ys > 0.0)) continue;
      bool ok = true;
      double chk = 0.0;
      for (int j = 0; j < c; ++j) {
        cs.y[j] /= ys;
        if (!(cs.y[j] > 0.0)) ok = false;
        chk += cs.y[j];
      }
      if (ok && std::fabs(chk - 1.0) <= 1e-8) break;
    }

    const double inv_s = 1.0 / std::sqrt(double(P));
    for (double& v : B) v = nd(rng) * inv_s;
    for (int k = 0; k < P; ++k) signs[k] = 1.0;
    signs[P - 1] = -1.0;
    if (P >= 3) signs[P - 2] = -1.0;

    cs.M.assign(std::size_t(P) * P, 0.0);
    for (int r = 0; r < P; ++r) {
      const double sr = (r == P - 1) ? phi : 1.0;
      for (int col = r; col < P; ++col) {
        const double sc = (col == P - 1) ? phi : 1.0;
        double acc = 0.0;
        for (int k = 0; k < P; ++k) acc += B[std::size_t(r) * P + k] * signs[k] * B[std::size_t(col) * P + k];
        cs.M[std::size_t(r) * P + col] = cs.M[std::size_t(col) * P + r] = sr * acc * sc;
      }
    }

    cs.xi.resize(std::size_t(A) * P);
    for (int a = 0; a < A; ++a) {
      for (int k = 0; k < P; ++k) {
        const double sk = (k == P - 1) ? phi : 1.0;
        cs.xi[std::size_t(a) * P + k] = nd(rng) * sk;
      }
    }
    cases[i] = std::move(cs);
  }
  return cases;
}

}  // namespace

TEST_CASE("mv_unit dirichlet: against mpmath") {
  mv_unit_test::run_mpmath_check<Distrib>(
      "mv_unit_simplex.csv", "dirichlet", "mean", "dirichlet", bound_kernel, bound_blocks,
      [](int c, const std::vector<double>&) { return Distrib(c); });
}

TEST_CASE("mv_unit dirichlet: against the blocks") {
  mv_unit_test::run_random_check<Distrib>(
      "dirichlet", {2, 3, 5}, 2026122302ULL, bound_random, [](int c) { return Distrib(c); }, make_random_cases);
}

TEST_CASE("mv_unit dirichlet: expected information") {
  std::mt19937_64 rng(2026122304ULL);
  double worst = 0.0;
  for (int c : {2, 3, 5}) {
    const Distrib law(c);
    const auto cases = make_random_cases(c, 0, 4, rng);
    const int m = c - 1;
    for (const auto& cs : cases) {
      double m_max = 0.0;
      for (int k = 0; k < m; ++k) {
        if (cs.par[k] > m_max) m_max = cs.par[k];
      }
      std::vector<double> mu(c);
      double s = 0.0;
      for (int j = 0; j < c; ++j) {
        mu[j] = std::exp((j < m ? cs.par[j] : 0.0) - m_max);
        s += mu[j];
      }
      const double phi = cs.par[m];
      const double psi_phi = laplace::math::digamma(phi);
      std::vector<double> y_star(c);
      for (int j = 0; j < c; ++j) {
        mu[j] /= s;
        y_star[j] = std::exp(laplace::math::digamma(phi * mu[j]) - psi_phi);
      }

      bool guard_ok = false;
      const double err = mv_unit_test::expected_info_error(law, cs.par, y_star, guard_ok);
      CHECK_MESSAGE(guard_ok, "dirichlet c=" << c << " expected_info workspace guard overwritten");
      worst = std::fmax(worst, err);
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    std::printf("dirichlet expected | %.3g\n", worst);
  }
  CHECK_MESSAGE(worst <= bound_expected, "dirichlet expected: " << worst << " ulp");
}
