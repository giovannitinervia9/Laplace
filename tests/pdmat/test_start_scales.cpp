// Start values of the matrix structures when the variables have standard
// deviations in a wide ratio:
//   - positive finite standard deviations in any ratio come back from
//     params_from_matrix(M) followed by matrix();
//   - where no floor acts, log-Cholesky params_from_matrix(M) matches
//     log_cholesky_bijector::forward(M) bit for bit;
//   - a singular correlation matrix keeps the standard deviations while
//     raising the correlation eigenvalues;
//   - a zero diagonal entry is raised to 1e-6 times the largest as before;
//   - the start of factor analysis changes with the units of the variables by the units only.
// Set LAPLACE_PRINT_ERRORS=1 to print the errors.
#include <doctest/doctest.h>

#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

namespace lp = laplace::pdmat;
namespace bj = laplace::bijector;

bool print_errors() {
  const char* e = std::getenv("LAPLACE_PRINT_ERRORS");
  return e && e[0] == '1';
}

template <class S>
std::vector<double> matrix_of(const S& s, const std::vector<double>& theta) {
  std::vector<double> m(lp::packed_size(s.dim)), w(std::max(s.scratch_size(), 1));
  s.matrix(theta.data(), m.data(), w.data());
  return m;
}

template <class S>
std::vector<double> params_of(const S& s, const std::vector<double>& m) {
  std::vector<double> t(s.n_params());
  s.params_from_matrix(m.data(), t.data());
  return t;
}

std::vector<double> base_corr() {
  std::vector<double> r(lp::packed_size(3), 1.0);
  r[lp::packed_index(1, 0)] = 0.6;
  r[lp::packed_index(2, 0)] = -0.3;
  r[lp::packed_index(2, 1)] = 0.2;
  return r;
}

std::array<std::array<double, 3>, 2> sd_pair(double q) {
  const double sq = std::sqrt(q);
  return {{{1.0, sq, q}, {q, sq, 1.0}}};
}

std::vector<double> scaled_matrix(const std::array<double, 3>& sd, const std::vector<double>& r) {
  std::vector<double> m(lp::packed_size(3));
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j <= i; ++j) m[lp::packed_index(i, j)] = sd[i] * sd[j] * r[lp::packed_index(i, j)];
  return m;
}

double max_scaled_diff(const std::vector<double>& m, const std::vector<double>& back, const std::array<double, 3>& sd,
                       bool diag_only = false) {
  double e = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = diag_only ? i : 0; j <= i; ++j) {
      const int k = lp::packed_index(i, j);
      const double d = (m[k] - back[k]) / (sd[i] * sd[j]);
      e = std::fmax(e, std::isfinite(d) ? std::fabs(d) : std::numeric_limits<double>::infinity());
    }
  return e;
}

}  // namespace

TEST_CASE("start scales: standard deviations in any ratio come back") {
  constexpr double bound_ratio = 1e-14;
  constexpr double bound_log = 2e-13;
  const auto r = base_corr();
  const lp::unstructured_pdmat<bj::log_cholesky_bijector> s_chol(3);
  const lp::unit_diagonal_scaled_pdmat<lp::unstructured_corr_pdmat> s_scaled(lp::unstructured_corr_pdmat(3));
  const lp::diagonal_pdmat s_diag(3);
  const lp::unstructured_pdmat<bj::matrix_log_bijector> s_log(3);

  double worst_chol = 0.0, worst_scaled = 0.0, worst_diag = 0.0, worst_log = 0.0;
  for (const double q : {1.0, 1e3, 1e4, 1e6}) {
    for (const auto& sd : sd_pair(q)) {
      const auto m = scaled_matrix(sd, r);
      worst_chol = std::fmax(worst_chol, max_scaled_diff(m, matrix_of(s_chol, params_of(s_chol, m)), sd));
      worst_scaled = std::fmax(worst_scaled, max_scaled_diff(m, matrix_of(s_scaled, params_of(s_scaled, m)), sd));
      worst_diag = std::fmax(worst_diag, max_scaled_diff(m, matrix_of(s_diag, params_of(s_diag, m)), sd, true));
    }
  }
  for (const double q : {1.0, 1e3}) {
    for (const auto& sd : sd_pair(q)) {
      const auto m = scaled_matrix(sd, r);
      worst_log = std::fmax(worst_log, max_scaled_diff(m, matrix_of(s_log, params_of(s_log, m)), sd));
    }
  }

  CHECK_MESSAGE(worst_chol <= bound_ratio, "unstructured<log_cholesky>: worst scaled diff = ", worst_chol);
  CHECK_MESSAGE(worst_scaled <= bound_ratio, "unit_diagonal_scaled<corr>: worst scaled diff = ", worst_scaled);
  CHECK_MESSAGE(worst_diag <= bound_ratio, "diagonal_pdmat: worst scaled diff = ", worst_diag);
  CHECK_MESSAGE(worst_log <= bound_log, "unstructured<matrix_log>: worst scaled diff = ", worst_log);
  if (print_errors()) {
    std::printf("start_scales unstructured<log_cholesky>     worst %.2e\n", worst_chol);
    std::printf("start_scales unit_diagonal_scaled<corr>     worst %.2e\n", worst_scaled);
    std::printf("start_scales diagonal_pdmat                 worst %.2e\n", worst_diag);
    std::printf("start_scales unstructured<matrix_log>       worst %.2e\n", worst_log);
  }
}

TEST_CASE("start scales: where no floor acts nothing changes") {
  const auto r = base_corr();
  const lp::unstructured_pdmat<bj::log_cholesky_bijector> s(3);
  const bj::log_cholesky_bijector b(3);
  for (const double q : {1.0, 1e2}) {
    for (const auto& sd : sd_pair(q)) {
      const auto m = scaled_matrix(sd, r);
      const auto t_param = params_of(s, m);
      std::vector<double> t_direct(b.free_size()), w(std::max(b.scratch_size(), 1));
      b.forward(m.data(), t_direct.data(), w.data());
      REQUIRE(t_param.size() == t_direct.size());
      for (std::size_t k = 0; k < t_param.size(); ++k) CHECK(t_param[k] == t_direct[k]);
    }
  }
}

TEST_CASE("start scales: a singular correlation keeps the standard deviations") {
  const std::vector<double> ones(lp::packed_size(3), 1.0);
  const lp::unstructured_pdmat<bj::log_cholesky_bijector> s(3);
  for (const double q : {1.0, 1e4, 1e6}) {
    for (const auto& sd : sd_pair(q)) {
      const auto m = scaled_matrix(sd, ones);
      const auto back = matrix_of(s, params_of(s, m));
      for (int i = 0; i < 3; ++i)
        CHECK(std::fabs(back[lp::packed_index(i, i)] / (sd[i] * sd[i]) - 1.0) <= 1e-5);
      std::vector<double> corr(lp::packed_size(3));
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j)
          corr[lp::packed_index(i, j)] = back[lp::packed_index(i, j)] / (sd[i] * sd[j]);
      std::vector<double> lam, V;
      lp::detail_pdmat::eigen_decreasing(3, corr.data(), lam, V);
      CHECK(lam[2] >= 1e-6);
    }
  }
}

TEST_CASE("start scales: a variance of zero is raised as before") {
  const lp::diagonal_pdmat s_diag(3);
  const lp::unstructured_pdmat<bj::log_cholesky_bijector> s_chol(3);
  struct target {
    std::array<double, 3> diag;
    std::array<double, 3> expected;
  };
  const target cases[2] = {
      {{4.0, 0.0, 1.0}, {4.0, 4e-6, 1.0}},
      {{1e8, 0.0, 1.0}, {1e8, 1e2, 1.0}},
  };
  for (const auto& c : cases) {
    std::vector<double> m(lp::packed_size(3), 0.0);
    for (int i = 0; i < 3; ++i) m[lp::packed_index(i, i)] = c.diag[i];
    const auto td = params_of(s_diag, m);
    const auto tc = params_of(s_chol, m);
    for (int i = 0; i < 3; ++i) {
      const double want = 0.5 * std::log(c.expected[i]);
      CHECK(std::fabs(td[i] - want) <= 1e-14);
      CHECK(std::fabs(tc[lp::packed_index(i, i)] - want) <= 1e-14);
    }
  }
}

TEST_CASE("start scales: factor analysis follows the units of the variables") {
  constexpr int p = 4;
  const std::vector<double> r = {1.0, 0.6, 1.0, -0.3, 0.2, 1.0, 0.5, 0.4, -0.1, 1.0};
  double worst = 0.0;
  for (const int d : {1, 2}) {
    const lp::factor_analytic_pdmat s(p, d);
    const lp::detail_pdmat::trapezoid_loadings tz{p, d};
    const auto t1 = params_of(s, r);
    for (const double q : {1e3, 1e4, 1e6, 1e8})
      for (const bool small_first : {true, false}) {
        double sd[p];
        std::vector<double> m(r);
        for (int i = 0; i < p; ++i) sd[i] = std::pow(q, (small_first ? i : p - 1 - i) / (p - 1.0));
        for (int i = 0; i < p; ++i)
          for (int j = 0; j <= i; ++j) m[lp::packed_index(i, j)] *= sd[i] * sd[j];
        const auto t = params_of(s, m);
        const auto check = [&](double e) {
          CHECK(e <= 1e-12);  // false for a NaN
          worst = std::fmax(worst, e);
        };
        for (int i = 0; i < p; ++i) {
          for (int c = 0; c <= std::min(i, d - 1); ++c) {
            const int k = tz.row_offset(i) + c;
            check(std::fabs(i == c ? t[k] - t1[k] - std::log(sd[i]) : t[k] / sd[i] - t1[k]));
          }
          const int k = s.n_loadings() + i;
          check(std::fabs(t[k] - t1[k] - std::log(sd[i])));
        }
      }
  }
  if (print_errors()) std::printf("start_scales factor_analytic                worst %.2e\n", worst);
}
