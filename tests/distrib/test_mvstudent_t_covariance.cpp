// Covariance of the multivariate Student t distributions (mvstudent_t1_distrib and
// mvstudent_t2_distrib, proper and rank-deficient classes) across nu <= 1,
// 1 < nu <= 2, and nu > 2, including constant components and proportional components.
#include <doctest/doctest.h>

#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/pdmat/weighted_sum.hpp>

#include <cmath>
#include <vector>

namespace mvstudent_t_covariance_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using pd_t = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using ws_t = lp::weighted_sum_psdmat;
using host_matrix = ws_t::host_matrix;

constexpr double nu_values[] = {0.5, 1.0, 1.5, 2.0, 2.5};

void check_entries(const std::vector<double>& cov, const std::vector<double>& scale,
                   const std::vector<char>& constant, double nu, int d) {
  const double f = nu > 2.0 ? nu / (nu - 2.0) : 0.0;
  for (int i = 0; i < d; ++i)
    for (int j = 0; j <= i; ++j) {
      const int k = i * (i + 1) / 2 + j;
      if (nu > 2.0) {
        CHECK(cov[k] == f * scale[k]);
      } else {
        const bool ci = constant[i] != 0;
        const bool cj = constant[j] != 0;
        if ((ci && cj) || (nu > 1.0 && i != j && (ci || cj))) {
          CHECK(cov[k] == 0.0);
        } else if (nu > 1.0 && i == j) {
          CHECK(cov[k] == ld::distrib_infinity);
        } else {
          CHECK(std::isnan(cov[k]));
        }
      }
    }
}

void proper_case() {
  const int d = 3, np = lp::packed_size(d);
  const pd_t s(d);
  const ld::mvstudent_t1_distrib<pd_t> t1(s);
  const ld::mvstudent_t2_distrib<pd_t> t2(s);
  const std::vector<char> no_const(d, 0);
  std::vector<double> w(s.scratch_size()), scale1(np), scale2(np), cov(np);
  const double base[6] = {0.0, -0.5, 0.0, 0.0, 0.3, 0.0};
  s.matrix(base, scale1.data(), w.data());
  s.inverse(base, scale2.data(), w.data());
  // Entry (1, 0) is negative and entry (2, 0) is zero in the scale matrix.
  CHECK(scale1[1] < 0.0);
  CHECK(scale1[3] == 0.0);
  for (double nu : nu_values) {
    const double theta[7] = {base[0], base[1], base[2], base[3], base[4], base[5], nu};
    t1.covariance(theta, cov.data(), w.data());
    check_entries(cov, scale1, no_const, nu, d);
    t2.covariance(theta, cov.data(), w.data());
    check_entries(cov, scale2, no_const, nu, d);
  }
}

void check_singular(const ws_t& s, const std::vector<char>& constant, const std::vector<double>& nus) {
  const int d = s.dim, np = lp::packed_size(d);
  const ld::mvstudent_t1_distrib<ws_t> t1(s);
  const ld::mvstudent_t2_distrib<ws_t> t2(s);
  const ld::mvgaussian2_distrib<ws_t> g2(s);
  const double th0 = 0.3;
  std::vector<double> w1(s.scratch_size()), scale1(np), cov(np);
  s.matrix(&th0, scale1.data(), w1.data());
  std::vector<double> wg(g2.state_size() + g2.scratch_size()), scale2(np);
  g2.constrained_covariance(g2.constrained_state(&th0, wg.data()), scale2.data());
  std::vector<double> w2(t2.state_size() + t2.scratch_size());
  for (double nu : nus) {
    const double theta[2] = {th0, nu};
    t1.covariance(theta, cov.data(), w1.data());
    check_entries(cov, scale1, constant, nu, d);
    t2.constrained_covariance(t2.constrained_state(theta, w2.data()), cov.data());
    check_entries(cov, scale2, constant, nu, d);
  }
}

void degenerate_block_case() {
  host_matrix m("A", 4, 4);
  m(0, 0) = 2.0;
  m(0, 1) = 1.0;
  m(1, 0) = 1.0;
  m(1, 1) = 2.0;
  const ws_t s(std::vector<host_matrix>{m});
  check_singular(s, {0, 0, 1, 1}, {0.5, 1.0, 1.5, 2.0, 2.5});
}

void degenerate_proportional_case() {
  const double a[4] = {1.0, 1.0, 0.0, 0.0};
  const double b[4] = {0.0, 0.0, 0.0, 1.0};
  host_matrix m("B", 4, 4);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) m(i, j) = a[i] * a[j] + b[i] * b[j];
  const ws_t s(std::vector<host_matrix>{m});
  check_singular(s, {0, 0, 1, 0}, {0.5, 1.0, 1.5, 2.0, 2.5});
}

void constant_null_vector_case() {
  host_matrix m("C", 3, 3);
  m(0, 0) = 1.0;
  m(0, 1) = -1.0;
  m(1, 0) = -1.0;
  m(1, 1) = 2.0;
  m(1, 2) = -1.0;
  m(2, 1) = -1.0;
  m(2, 2) = 1.0;
  const ws_t s(std::vector<host_matrix>{m});
  check_singular(s, {0, 0, 0}, {1.5});
}

}  // namespace mvstudent_t_covariance_test

TEST_CASE("mvstudent_t1 and mvstudent_t2 proper covariance across nu") {
  mvstudent_t_covariance_test::proper_case();
}

TEST_CASE("mvstudent_t1 degenerate and mvstudent_t2 improper covariance with constant components") {
  mvstudent_t_covariance_test::degenerate_block_case();
}

TEST_CASE("mvstudent_t1 degenerate and mvstudent_t2 improper covariance with proportional components") {
  mvstudent_t_covariance_test::degenerate_proportional_case();
}

TEST_CASE("mvstudent_t1 degenerate and mvstudent_t2 improper covariance with constant-vector null space") {
  mvstudent_t_covariance_test::constant_null_vector_case();
}
