// Power exponential radial part and mv_unit_kernel specializations for
// mvpowerexp1 and mvpowerexp2 over unstructured_pdmat<log_cholesky_bijector>.
//
// Radial part:
//   h(delta, b) = -log Z(d, b) - delta^b / 2,
// with derivatives H[7 * m + c] = d^m/d delta^m d^c/d b^c h(delta, b) for
// m + c <= order (order <= 5).
//
// Included at the end of multivariate_unit.hpp; uses mv_unit_block_kernel,
// defined there.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/elliptical_unit.hpp>
#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/mvpowerexp2.hpp>
#include <laplace/math/elementary.hpp>

namespace laplace::distrib::detail_mv_unit {

struct power_exponential_radial {
  static constexpr int n_shape = 1;
  static constexpr bool linear = false;
  double H[49]{};

  // Fill H[7 * m + c] = d^m/d delta^m d^c/d b^c h(delta, b) for m + c <= order.
  LAPLACE_HD void init(int d, double delta, const double* shape, int order) {
    for (int i = 0; i < 49; ++i) H[i] = 0.0;
    const double b = shape[0];
    double lz[7]{};
    detail_mvpowerexp::log_z_dk(d, b, order, lz);
    if (delta == 0.0) {
      // delta^b is homogeneous of degree 2 b in y - mu: a derivative of order
      // K <= order has the limit 0 at y = mu when 2 b > K, and otherwise none
      // is claimed.
      if (!(2.0 * b > order)) {
        const double qnan = math::detail::quiet_nan();
        for (int m = 1; m <= order; ++m) {
          for (int c = 0; c <= order - m; ++c) H[7 * m + c] = qnan;
        }
      }
    } else {
      for (int c = 0; c <= order; ++c) {
        double column[7];
        detail_mvpowerexp::kernel_table(delta, b, order - c, c, column);
        for (int m = 0; m <= order - c; ++m) H[7 * m + c] = column[m];
      }
    }
    for (int c = 0; c <= order; ++c) H[c] -= lz[c];
  }

  LAPLACE_HD double h(int m, int c) const { return H[7 * m + c]; }
};

// Unit kernel of a power exponential law D over log_chol.
//
// At y = mu the existence of a derivative depends on how many times mu occurs
// in it, entry by entry, which the table H cannot express; the general kernel
// decides it.
template <class D, bool Precision>
struct power_exponential_unit {
  elliptical_unit<Precision, power_exponential_radial> smooth;
  mv_unit_block_kernel<D> blocks;

  struct unit_type {
    typename elliptical_unit<Precision, power_exponential_radial>::unit_type smooth{};
    typename mv_unit_block_kernel<D>::unit_type blocks{};
    bool at_location = false;
  };

  LAPLACE_HD power_exponential_unit() = default;
  LAPLACE_HD explicit power_exponential_unit(const D& law) : smooth(law.dim()), blocks{law} {}

  LAPLACE_HD int param_size() const { return smooth.param_size(); }

  LAPLACE_HD int scratch_size(int order, int A) const {
    const int a = smooth.scratch_size(order, A);
    const int b = blocks.scratch_size(order, A);
    return a > b ? a : b;
  }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    unit_type u{};
    u.smooth = smooth.prepare(y, par, order, A, w);
    if (dot(smooth.d, u.smooth.z0, u.smooth.z0) == 0.0) {
      u.at_location = true;
      u.blocks = blocks.prepare(y, par, order, A, w);
    }
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const {
    return u.at_location ? blocks.value(u.blocks) : smooth.value(u.smooth);
  }

  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    if (u.at_location) {
      blocks.d1(u.blocks, g);
    } else {
      smooth.d1(u.smooth, g);
    }
  }

  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    if (u.at_location) {
      blocks.d2(u.blocks, H);
    } else {
      smooth.d2(u.smooth, H);
    }
  }

  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    if (u.at_location) {
      blocks.set_directions(u.blocks, xi);
    } else {
      smooth.set_directions(u.smooth, xi);
    }
  }

  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    if (u.at_location) {
      blocks.d3_contracted(u.blocks, M, c3, C);
    } else {
      smooth.d3_contracted(u.smooth, M, c3, C);
    }
  }

  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    if (u.at_location) {
      blocks.d4_contracted(u.blocks, M, n);
    } else {
      smooth.d4_contracted(u.smooth, M, n);
    }
  }
};

}  // namespace laplace::distrib::detail_mv_unit

namespace laplace::distrib {

template <>
struct mv_unit_kernel<mvpowerexp1_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::power_exponential_unit<mvpowerexp1_distrib<detail_mv_unit::log_chol>, false> {
  LAPLACE_HD explicit mv_unit_kernel(const mvpowerexp1_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::power_exponential_unit<mvpowerexp1_distrib<detail_mv_unit::log_chol>, false>(law) {}
};

template <>
struct mv_unit_kernel<mvpowerexp2_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::power_exponential_unit<mvpowerexp2_distrib<detail_mv_unit::log_chol>, true> {
  LAPLACE_HD explicit mv_unit_kernel(const mvpowerexp2_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::power_exponential_unit<mvpowerexp2_distrib<detail_mv_unit::log_chol>, true>(law) {}
};

}  // namespace laplace::distrib
