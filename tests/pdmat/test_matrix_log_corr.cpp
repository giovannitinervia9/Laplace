// Tests for matrix_log_corr_pdmat (include/laplace/pdmat/matrix_log_corr.hpp).
#include <doctest/doctest.h>

#include <laplace/pdmat/matrix_log_corr.hpp>

#include "correlation_reference.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

namespace lp = laplace::pdmat;

void check_mlc_host(int p, const std::vector<double>& theta) {
  const lp::matrix_log_corr_pdmat s(p);
  const int np = lp::packed_size(p);
  std::vector<double> m(np), mi(np), w(s.scratch_size());
  s.matrix(theta.data(), m.data(), w.data());
  s.inverse(theta.data(), mi.data(), w.data());

  auto at = [&](const std::vector<double>& a, int i, int j) {
    return i >= j ? a[lp::packed_index(i, j)] : a[lp::packed_index(j, i)];
  };

  double err_inv = 0.0;
  for (int i = 0; i < p; ++i) {
    CHECK(m[lp::packed_index(i, i)] == 1.0);
    for (int j = 0; j < p; ++j) {
      double prod = 0.0;
      for (int k = 0; k < p; ++k) prod += at(m, i, k) * at(mi, k, j);
      err_inv = std::fmax(err_inv, std::fabs(prod - (i == j ? 1.0 : 0.0)));
    }
  }
  CHECK(err_inv < 1e-12);

  int i1[1] = {0};
  int i2[2] = {0, s.n_params() - 1};
  std::vector<double> d1(np), d2(np);
  CHECK(s.matrix_d1(theta.data(), i1, d1.data(), w.data()));
  CHECK(s.matrix_d2(theta.data(), i2, d2.data(), w.data()));
  for (int i = 0; i < p; ++i) {
    CHECK(d1[lp::packed_index(i, i)] == 0.0);
    CHECK(d2[lp::packed_index(i, i)] == 0.0);
  }

  std::vector<double> recovered(s.n_params());
  s.params_from_matrix(m.data(), recovered.data());
  for (int k = 0; k < s.n_params(); ++k) CHECK(std::fabs(recovered[k] - theta[k]) < 1e-9);
}

}  // namespace

TEST_CASE("correlation structures: matrix_log_corr_pdmat reference cases") {
  // about twice the errors measured with gcc; rows M, M^-1, L, log det, columns orders 0 to 6

  const lp::matrix_log_corr_pdmat s3(3);
  const double bound_log3[4][7] = {{4, 4.2, 5.3, 6.2, 9.8, 19, 23},
      {35, 12, 15, 17, 18, 28, 34},
      {0, 0, 0, 0, 0, 0, 0},
      {110, 12, 6.5, 4, 4.9, 4, 4}};
  laplace_test_corr::check_case("log3", s3, bound_log3);

  const lp::matrix_log_corr_pdmat s4(4);
  const double bound_log4[4][7] = {{11, 11, 8.1, 6.4, 25, 42, 32},
      {23, 12, 27, 19, 14, 25, 19},
      {0, 0, 0, 0, 0, 0, 0},
      {110, 9.2, 7.6, 4, 4, 5.5, 9.6}};
  laplace_test_corr::check_case("log4", s4, bound_log4);
}

TEST_CASE("correlation structures: matrix_log_corr_pdmat host identities and permutation equivariance") {
  check_mlc_host(3, {0.2, -0.15, 0.25});
  check_mlc_host(3, {0.7, -0.6, 0.8});
  check_mlc_host(4, {0.7, -0.6, 0.8, -0.5, 0.65, -0.75});

  // Permutation equivariance: M(P theta) = P M(theta) P^T.
  const int p = 4;
  const lp::matrix_log_corr_pdmat s(p);
  const std::vector<double> theta = {0.7, -0.6, 0.8, -0.5, 0.65, -0.75};
  const int perm[4] = {2, 0, 3, 1};
  std::vector<double> theta_p(s.n_params());
  for (int i = 1; i < p; ++i) {
    for (int j = 0; j < i; ++j) {
      const int pi = perm[i], pj = perm[j];
      const int hi = pi > pj ? pi : pj;
      const int lo = pi > pj ? pj : pi;
      theta_p[i * (i - 1) / 2 + j] = theta[hi * (hi - 1) / 2 + lo];
    }
  }
  const int np = lp::packed_size(p);
  std::vector<double> m(np), mp(np), w(s.scratch_size());
  s.matrix(theta.data(), m.data(), w.data());
  s.matrix(theta_p.data(), mp.data(), w.data());
  auto at = [&](const std::vector<double>& a, int i, int j) {
    return i >= j ? a[lp::packed_index(i, j)] : a[lp::packed_index(j, i)];
  };
  double max_diff = 0.0;
  for (int i = 0; i < p; ++i)
    for (int j = 0; j <= i; ++j)
      max_diff = std::fmax(max_diff, std::fabs(at(mp, i, j) - at(m, perm[i], perm[j])));
  CHECK(max_diff < 1e-14);
}
