// Student t radial part and mv_unit_kernel specializations for mvstudent_t1 and
// mvstudent_t2 over unstructured_pdmat<log_cholesky_bijector>.
//
// Radial part:
//   h(delta, nu) = c_d(nu) - (nu + d) / 2 * log1p(delta / nu),
// with derivatives H[7 * m + c] = d^m/d delta^m d^c/d nu^c h(delta, nu) for
// m + c <= order (order <= 4).
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/elliptical_unit.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>

namespace laplace::distrib::detail_mv_unit {

struct student_radial {
  static constexpr int n_shape = 1;
  static constexpr bool linear = false;
  double H[49]{};

  // Fill H[7 * m + c] = d^m/d delta^m d^c/d nu^c h(delta, nu) for m + c <= order.
  LAPLACE_HD void init(int d, double delta, const double* shape, int order) {
    for (int i = 0; i < 49; ++i) H[i] = 0.0;
    const double nu = shape[0];
    double cnu[7]{};
    detail_mvstudent_t::nu_constant_dk(nu, d, order, cnu);
    detail_mvstudent_t::g_table(delta, nu, d, order, order >= 1 ? 1 : 0, H);
    for (int c = 2; c <= order; ++c) {
      detail_mvstudent_t::g_table(delta, nu, d, 0, c, H);
    }
    for (int c = 0; c <= order; ++c) H[c] += cnu[c];
  }

  LAPLACE_HD double h(int m, int c) const { return H[7 * m + c]; }
};

}  // namespace laplace::distrib::detail_mv_unit

namespace laplace::distrib {

template <>
struct mv_unit_kernel<mvstudent_t1_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_unit<false, detail_mv_unit::student_radial> {
  LAPLACE_HD explicit mv_unit_kernel(const mvstudent_t1_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_unit<false, detail_mv_unit::student_radial>(law.dim()) {}
};

template <>
struct mv_unit_kernel<mvstudent_t2_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_unit<true, detail_mv_unit::student_radial> {
  LAPLACE_HD explicit mv_unit_kernel(const mvstudent_t2_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_unit<true, detail_mv_unit::student_radial>(law.dim()) {}
};

}  // namespace laplace::distrib
