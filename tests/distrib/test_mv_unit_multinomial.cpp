// Unit-level derivatives of multinomial_distrib (mv_unit_kernel and
// mv_unit_block_kernel) against mpmath references and random units.
#include "mv_unit_common.hpp"

#include <cmath>
#include <cstdint>

namespace {

using Distrib = laplace::distrib::multinomial_distrib;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n. The value is the law's own log-density, a sum that cancels to a small number at some points.
constexpr double bound_kernel[6] = {5970, 4, 4, 9, 8, 13};
constexpr double bound_blocks[6] = {5970, 4, 4, 7, 5, 13};
constexpr double bound_random[6] = {4, 4, 5, 18, 11, 34};
constexpr double bound_expected = 5;

std::vector<mv_unit_test::Case> make_random_cases(int c, double N_trials, int A, int n_units, std::mt19937_64& rng) {
  const int P = c - 1;
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(0.0, 1.0);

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
    for (int k = 0; k < P; ++k) {
      cs.par[k] = nd(rng);
      if (cs.par[k] > m_max) m_max = cs.par[k];
    }
    double s = 0.0;
    for (int j = 0; j < c; ++j) {
      mu[j] = std::exp((j < P ? cs.par[j] : 0.0) - m_max);
      s += mu[j];
    }
    for (int j = 0; j < c; ++j) mu[j] /= s;

    cs.y.assign(c, 0.0);
    const int n_int = int(std::llround(N_trials));
    for (int t = 0; t < n_int; ++t) {
      const double u = ud(rng);
      double acc = 0.0;
      int j = 0;
      for (; j + 1 < c; ++j) {
        acc += mu[j];
        if (u <= acc) break;
      }
      cs.y[j] += 1.0;
    }

    const double inv_s = 1.0 / std::sqrt(double(P));
    for (double& v : B) v = nd(rng) * inv_s;
    for (int k = 0; k < P; ++k) signs[k] = 1.0;
    signs[P - 1] = -1.0;
    if (P >= 3) signs[P - 2] = -1.0;

    cs.M.assign(std::size_t(P) * P, 0.0);
    for (int r = 0; r < P; ++r) {
      for (int col = r; col < P; ++col) {
        double acc = 0.0;
        for (int k = 0; k < P; ++k) acc += B[std::size_t(r) * P + k] * signs[k] * B[std::size_t(col) * P + k];
        cs.M[std::size_t(r) * P + col] = cs.M[std::size_t(col) * P + r] = acc;
      }
    }

    cs.xi.resize(std::size_t(A) * P);
    for (double& v : cs.xi) v = nd(rng);
    cases[i] = std::move(cs);
  }
  return cases;
}

}  // namespace

TEST_CASE("mv_unit multinomial: against mpmath") {
  mv_unit_test::run_mpmath_check<Distrib>(
      "mv_unit_simplex.csv", "multinomial", "mean", "multinomial", bound_kernel, bound_blocks,
      [](int c, const std::vector<double>& y) {
        double sum_y = 0.0;
        for (double v : y) sum_y += v;
        return Distrib(c, double(std::llround(sum_y)));
      },
      true);
}

TEST_CASE("mv_unit multinomial: against the blocks") {
  constexpr double N = 25.0;
  mv_unit_test::run_random_check<Distrib>(
      "multinomial", {2, 3, 5}, 2026122301ULL, bound_random, [](int c) { return Distrib(c, N); },
      [](int c, int A, int n_units, std::mt19937_64& rng) { return make_random_cases(c, N, A, n_units, rng); });
}

TEST_CASE("mv_unit multinomial: expected information") {
  constexpr double N = 25.0;
  std::mt19937_64 rng(2026122303ULL);
  double worst = 0.0;
  for (int c : {2, 3, 5}) {
    const Distrib law(c, N);
    const auto cases = make_random_cases(c, N, 0, 4, rng);
    const int m = c - 1;
    for (const auto& cs : cases) {
      double m_max = 0.0;
      for (int k = 0; k < m; ++k) {
        if (cs.par[k] > m_max) m_max = cs.par[k];
      }
      std::vector<double> y_star(c);
      double s = 0.0;
      for (int j = 0; j < c; ++j) {
        y_star[j] = std::exp((j < m ? cs.par[j] : 0.0) - m_max);
        s += y_star[j];
      }
      for (int j = 0; j < c; ++j) y_star[j] = N * (y_star[j] / s);

      bool guard_ok = false;
      const double err = mv_unit_test::expected_info_error(law, cs.par, y_star, guard_ok);
      CHECK_MESSAGE(guard_ok, "multinomial c=" << c << " expected_info workspace guard overwritten");
      worst = std::fmax(worst, err);
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    std::printf("multinomial expected | %.3g\n", worst);
  }
  CHECK_MESSAGE(worst <= bound_expected, "multinomial expected: " << worst << " ulp");
}
