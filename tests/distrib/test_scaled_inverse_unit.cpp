// Unit kernels of mvgaussian and mvstudent_t over unit_diagonal_scaled_pdmat<unit_diagonal_inverse_pdmat<C>>.
#include "structured_unit_common.hpp"

#include <laplace/pdmat/unit_diagonal_inverse.hpp>

#include <cmath>
#include <cstdlib>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace sut = structured_unit_test;

template <class C>
using scaled_inverse = sut::scaled<lp::unit_diagonal_inverse_pdmat<C>>;

// Where the errors on the card are larger, 1.5 times those.
// Three times the errors measured with gcc, at least 4, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n.
constexpr double bound_blocks[6] = {6, 15, 12, 34, 20, 270};

// 3 x 3 determinant and inverse by cofactors.
double invert_3x3(const double a[3][3], double inv[3][3]) {
  const double c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
  const double c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
  const double c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
  const double c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
  const double c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
  const double c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
  const double c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
  const double c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
  const double c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
  const double det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
  inv[0][0] = c00 / det;
  inv[0][1] = c10 / det;
  inv[0][2] = c20 / det;
  inv[1][0] = c01 / det;
  inv[1][1] = c11 / det;
  inv[1][2] = c21 / det;
  inv[2][0] = c02 / det;
  inv[2][1] = c12 / det;
  inv[2][2] = c22 / det;
  return det;
}

}  // namespace

TEST_CASE("mv_unit scaled_inverse mvgaussian: against the blocks") {
  sut::check_blocks<ld::mvgaussian2_distrib<scaled_inverse<lp::ar1_pdmat>>>(
      "prec scaled_inv_ar1", {2, 4}, false, 2026122640ULL, bound_blocks,
      [](int d) { return scaled_inverse<lp::ar1_pdmat>(lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>(lp::ar1_pdmat(d))); });
  sut::check_blocks<ld::mvgaussian2_distrib<scaled_inverse<lp::ar1_pdmat>>>(
      "prec common_scaled_inv_ar1", {2, 4}, false, 2026122641ULL, bound_blocks,
      [](int d) { return scaled_inverse<lp::ar1_pdmat>(lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>(lp::ar1_pdmat(d)), true); });
  sut::check_blocks<ld::mvgaussian1_distrib<scaled_inverse<lp::ar1_pdmat>>>(
      "cov scaled_inv_ar1", {2, 4}, false, 2026122642ULL, bound_blocks,
      [](int d) { return scaled_inverse<lp::ar1_pdmat>(lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>(lp::ar1_pdmat(d))); });
}

TEST_CASE("mv_unit scaled_inverse mvstudent_t2: against the blocks") {
  sut::check_blocks<ld::mvstudent_t2_distrib<scaled_inverse<lp::ar1_pdmat>>>(
      "prec scaled_inv_ar1", {2, 4}, true, 2026122643ULL, bound_blocks,
      [](int d) { return scaled_inverse<lp::ar1_pdmat>(lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>(lp::ar1_pdmat(d))); });
}

TEST_CASE("mv_unit scaled_inverse mvgaussian2: log-density at the covariance S R S") {
  using law_type = ld::mvgaussian2_distrib<scaled_inverse<lp::ar1_pdmat>>;
  using kernel = ld::mv_unit_kernel<law_type>;

  const law_type law{scaled_inverse<lp::ar1_pdmat>(lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>(lp::ar1_pdmat(3)))};
  const double mu[3] = {0.1, -0.2, 0.4};
  const double s[3] = {0.3, -0.5, 0.8};
  const double y[3] = {0.9, 0.3, -0.6};
  const double eta = 0.4;
  const double par[7] = {mu[0], mu[1], mu[2], s[0], s[1], s[2], eta};

  kernel k{law};
  std::vector<double> w(k.scratch_size(0, 0));
  auto u = k.prepare(y, par, 0, 0, w.data());
  const double got = k.value(u);

  const double rho = std::tanh(eta);
  double C[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) C[i][j] = std::pow(rho, std::abs(i - j));

  double Cinv[3][3];
  invert_3x3(C, Cinv);

  double Sigma[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      Sigma[i][j] = std::exp(s[i] + s[j]) * Cinv[i][j] / std::sqrt(Cinv[i][i] * Cinv[j][j]);

  double Sinv[3][3];
  const double det_sigma = invert_3x3(Sigma, Sinv);

  double quad = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) quad += (y[i] - mu[i]) * Sinv[i][j] * (y[j] - mu[j]);

  constexpr double two_pi = 6.283185307179586476925286766559;
  const double ref = -0.5 * (3.0 * std::log(two_pi) + std::log(det_sigma) + quad);

  CHECK(std::fabs(got - ref) <= 1e-13 * std::fabs(ref));
}
