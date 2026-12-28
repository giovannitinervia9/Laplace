// Parameter derivatives of the distribution function F(y) and of the quantile Q(p) of a univariate distribution
// (laplace::distrib).
#pragma once

#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/truncated.hpp>

namespace laplace::distrib {

namespace detail_generic {

// Whether the lower tail is the one to read: the smaller of the two, and always the lower one for a law that loses
// values of its parent, whose F and S do not sum to 1.
template <class D>
LAPLACE_HD bool reads_lower_tail(const D& d, double log_lower, double log_upper) {
  if constexpr (has_loses_mass<D>) {
    if (d.loses_mass()) return true;
  }
  return !(log_upper < log_lower);
}

}  // namespace detail_generic

/**
 * \ingroup distrib_generic
 * \brief Derivatives \f$\partial F(y) / \partial \theta_j\f$ of the distribution function in the parameters.
 *
 * Reads whichever tail is smaller (always the lower tail for a law that loses mass) and multiplies its probability by
 * the first derivative of its logarithm, with opposite sign on the upper tail.
 * \tparam D Distribution type.
 * \param d The law.
 * \param y Observation point.
 * \return Order-1 symmetric tensor of derivatives; all NaN when \p y is NaN or the tail did not converge, 0 where the
 *         chosen tail has probability 0.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params, 1> distrib_cdf_d1(const D& d, double y) {
  sym_tensor<D::n_params, 1> out;
  if (y != y) {
    const double nan = math::detail::quiet_nan();
    for (int j = 0; j < D::n_params; ++j) out[j] = nan;
    return out;
  }
  const double lower = detail_truncated::tail_value(d, y, false);
  const double upper = detail_truncated::tail_value(d, y, true);
  const bool use_lower = detail_generic::reads_lower_tail(d, lower, upper);
  const auto t = detail_truncated::tail_term<1>(d, y, !use_lower);
  if (t.lv != t.lv) {
    for (int j = 0; j < D::n_params; ++j) out[j] = t.lv;
    return out;
  }
  if (!(t.lv > -distrib_infinity)) {
    for (int j = 0; j < D::n_params; ++j) out[j] = 0.0;
    return out;
  }
  const double s = use_lower ? math::exp(t.lv) : -math::exp(t.lv);
  for (int j = 0; j < D::n_params; ++j) {
    const double d1 = t.t.v[t.t.offset(1) + j];
    out[j] = d1 != d1 ? d1 : s * d1;
  }
  return out;
}

/**
 * \ingroup distrib_generic
 * \brief Derivatives \f$\partial Q(p) / \partial \theta_j\f$ of the quantile at a fixed probability, evaluated at \p q.
 *
 * Differentiating \f$F(Q(\theta); \theta) = p\f$ gives \f$\mathrm{d}Q = -\mathrm{d}F / f\f$.
 * \tparam D Distribution type.
 * \param d The law.
 * \param q Quantile point \f$Q(p)\f$.
 * \return Order-1 symmetric tensor of derivatives; all NaN for a discrete law, a non-finite \p q, an atom point, or a
 *         non-finite log-density; 0 at a finite support end.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params, 1> distrib_quantile_d1(const D& d, double q) {
  sym_tensor<D::n_params, 1> out;
  const double nan = math::detail::quiet_nan();
  if constexpr (D::kind == distrib_kind::discrete) {
    (void)d;
    (void)q;
    for (int j = 0; j < D::n_params; ++j) out[j] = nan;
    return out;
  } else {
    if (!(Kokkos::fabs(q) < distrib_infinity) || detail_generic::at_an_atom(d, q)) {
      for (int j = 0; j < D::n_params; ++j) out[j] = nan;
      return out;
    }
    if (q == d.support_lower() || q == d.support_upper()) {
      for (int j = 0; j < D::n_params; ++j) out[j] = 0.0;
      return out;
    }
    const double lf = d.logpdf(q);
    if (!(Kokkos::fabs(lf) < distrib_infinity)) {
      for (int j = 0; j < D::n_params; ++j) out[j] = nan;
      return out;
    }
    const double lower = detail_truncated::tail_value(d, q, false);
    const double upper = detail_truncated::tail_value(d, q, true);
    const bool use_lower = detail_generic::reads_lower_tail(d, lower, upper);
    const auto t = detail_truncated::tail_term<1>(d, q, !use_lower);
    if (t.lv != t.lv) {
      for (int j = 0; j < D::n_params; ++j) out[j] = t.lv;
      return out;
    }
    if (!(t.lv > -distrib_infinity)) {
      for (int j = 0; j < D::n_params; ++j) out[j] = 0.0;
      return out;
    }
    const double s = use_lower ? -math::exp(t.lv - lf) : math::exp(t.lv - lf);
    for (int j = 0; j < D::n_params; ++j) {
      const double d1 = t.t.v[t.t.offset(1) + j];
      out[j] = d1 != d1 ? d1 : s * d1;
    }
    return out;
  }
}

}  // namespace laplace::distrib
