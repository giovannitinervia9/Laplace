// The mean and the variance of a distribution (laplace::distrib): the law's own member when it has one, otherwise the
// quadrature or the sum of generic_expectation.hpp.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/math/elementary.hpp>

#include <type_traits>
#include <utility>

namespace laplace::distrib {

namespace detail_generic {

// the law that a wrapper holds: the member `parent`, or the type of the components of a mixture; void for any other law
template <class D>
constexpr auto wrapped_law() {
  if constexpr (requires(const D d) { d.parent; }) return std::type_identity<std::remove_cvref_t<decltype(std::declval<D>().parent)>>{};
  else if constexpr (requires(const D d) { d.component[0]; })
    return std::type_identity<std::remove_cvref_t<decltype(std::declval<D>().component[0])>>{};
  else return std::type_identity<void>{};
}
template <class D>
using wrapped_law_t = typename decltype(wrapped_law<D>())::type;

// Whether the law, or one that it wraps, is the law of an angle. A wrapper that holds the direction (fixed_distrib)
// does not list it among its parameters, so the wrapped laws are asked too.
template <class D>
constexpr bool wraps_an_angle() {
  if constexpr (std::is_void_v<D>) return false;
  else {
    for (int i = 0; i < D::n_params; ++i)
      if (D::params[i].circular) return true;
    return wraps_an_angle<wrapped_law_t<D>>();
  }
}

// The index a of a tail in which the density falls like |y|^-(a + 1): the moments of order a and above are infinite
// there. +infinity when the tail falls in another way, or when the support ends before it. The slope of the log-density
// in log|y| is read twice, from 1e40 to 1e80 and from 1e80 to 1e120: the two agree only for a power, and at that
// distance the location and the scale no longer count.
//
// A mixture has the smallest index among its components: two close powers, such as those of nu = 3 and 3.1, bend its
// slope at every distance, and it is never read there. A wrapper that leaves the values where they are has the tail of the
// law that it holds, unless it cuts it; a map changes the exponent, and its slope is read as that of any law.
template <class D>
LAPLACE_HD double power_tail_index(const D& d, bool upper) {
  const double s = upper ? 1.0 : -1.0, h = 92.10340371976182736;  // 40 log 10
  if constexpr (requires { d.component[0]; }) {
    double lw[D::n_components], least = distrib_infinity;
    d.log_weights(lw);
    for (int k = 0; k < D::n_components; ++k) {
      if (math::exp(lw[k]) == 0.0) continue;
      const double a = power_tail_index(d.component[k], upper);
      least = a < least ? a : least;
    }
    return least;
  } else if constexpr (requires { d.parent; } && !requires { d.map; }) {
    return d.logpdf(s * 1e120) > -distrib_infinity ? power_tail_index(d.parent, upper) : distrib_infinity;
  }
  const double l1 = d.logpdf(s * 1e40), l2 = d.logpdf(s * 1e80), l3 = d.logpdf(s * 1e120);
  const double a = (l1 - l2) / h - 1.0, b = (l2 - l3) / h - 1.0;
  return Kokkos::fabs(a - b) <= 1e-9 ? b : distrib_infinity;
}

}  // namespace detail_generic

/**
 * \ingroup distrib_generic
 * \brief The mean and the variance of a distribution.
 *
 * `d.mean_and_variance()` when the law declares it (declares_mean_and_variance); otherwise two calls of
 * moment_by_integral(), the second about the mean of the first. Before integrating, the two tails of a continuous law are
 * read: where the density falls like a power of \f$|y|\f$, its exponent says which moments are infinite.
 *
 * \tparam D Distribution type of one number, not censored and not the law of an angle.
 * \param d The law.
 * \return The two moments.
 *
 * \par Domain and special values
 * - An infinite moment is infinite, with its sign. The mean is NaN when both tails are infinite, because it does not
 *   exist, and the variance is NaN with it. The variance is \f$+\infty\f$ when the mean is infinite.
 * - A finite moment is NaN when its quadrature or sum does not converge. This happens when the exponent is close to the
 *   one of an infinite moment: the variance of a Student t with 2.05 degrees of freedom, truncated on one side.
 * - Both are NaN for a law that may lose mass (transformed_distrib): it may take no value, and then it has no mean.
 *   Truncating the parent to the domain of the map first gives a law that has them.
 *
 * \see moment_by_integral()
 */
template <class D>
LAPLACE_HD distrib_mean_variance distrib_mean_and_variance(const D& d) {
  static_assert(!distrib_is_censored<D>(), "distrib_mean_and_variance: a censored law is not a density over the response");
  static_assert(!detail_generic::wraps_an_angle<D>(), "distrib_mean_and_variance: an angle has no mean on the line");
  if constexpr (declares_mean_and_variance<D>) {
    return d.mean_and_variance();
  } else {
    if constexpr (requires { d.loses_mass(); }) {
      if (d.loses_mass()) return {math::detail::quiet_nan(), math::detail::quiet_nan()};
    }
    double index = distrib_infinity;
    if constexpr (D::kind == distrib_kind::continuous) {
      // an index equal to the order within its rounding makes the moment infinite
      const double lower = detail_generic::power_tail_index(d, false), upper = detail_generic::power_tail_index(d, true);
      const bool at_lower = lower <= 1.0 + 1e-12, at_upper = upper <= 1.0 + 1e-12;
      if (at_lower && at_upper) return {math::detail::quiet_nan(), math::detail::quiet_nan()};
      if (at_lower || at_upper) return {at_upper ? distrib_infinity : -distrib_infinity, distrib_infinity};
      index = lower < upper ? lower : upper;
    }
    const double m = moment_by_integral(d, 1);
    if (index <= 2.0 + 1e-12) return {m, distrib_infinity};
    if (m != m) return {m, m};
    return {m, moment_by_integral(d, 2, m)};
  }
}

/**
 * \ingroup distrib_generic
 * \brief Derivatives of the mean and the variance of a distribution in its parameters.
 *
 * Uses `d.mean_and_variance_d1()` when the law declares it (declares_mean_and_variance_d1); otherwise integrates the
 * centred moments against the score through expectation_by_integral(). The derivative of the density is the density
 * times the score, and the score has mean zero, so subtracting the mean and the variance changes nothing and removes
 * a cancellation.
 *
 * \tparam D Distribution type of one number, not censored and not the law of an angle.
 * \param d The law.
 * \return The derivatives of the mean and the variance; every derivative of a non-finite moment is NaN, and so is an
 *         integral that does not converge.
 *
 * \see distrib_mean_and_variance(), expectation_by_integral()
 */
template <class D>
LAPLACE_HD distrib_mean_variance_d1<D::n_params> distrib_mean_and_variance_d1(const D& d) {
  static_assert(!distrib_is_censored<D>(),
                "distrib_mean_and_variance_d1: a censored law is not a density over the response");
  static_assert(!detail_generic::wraps_an_angle<D>(),
                "distrib_mean_and_variance_d1: an angle has no mean on the line");
  constexpr int P = D::n_params;
  const double nan = math::detail::quiet_nan();
  const distrib_mean_variance m = distrib_mean_and_variance(d);
  const bool mean_fin = Kokkos::fabs(m.mean) < distrib_infinity;
  const bool var_fin = Kokkos::fabs(m.variance) < distrib_infinity;
  distrib_mean_variance_d1<P> r;
  if constexpr (declares_mean_and_variance_d1<D>) {
    r = d.mean_and_variance_d1();
  } else {
    for (int j = 0; j < P; ++j) {
      r.mean[j] = nan;
      r.variance[j] = nan;
      if (mean_fin) {
        const auto q = expectation_by_integral(d, [&](double y) {
          return (y - m.mean) * detail_generic::log_density_dk<1>(d, y)[j];
        });
        if (q.converged && Kokkos::fabs(q.value) < distrib_infinity) r.mean[j] = q.value;
      }
      if (var_fin) {
        const auto q = expectation_by_integral(d, [&](double y) {
          const double e = y - m.mean;
          return (e * e - m.variance) * detail_generic::log_density_dk<1>(d, y)[j];
        });
        if (q.converged && Kokkos::fabs(q.value) < distrib_infinity) r.variance[j] = q.value;
      }
    }
  }
  if (!mean_fin) {
    for (int j = 0; j < P; ++j) r.mean[j] = nan;
  }
  if (!var_fin) {
    for (int j = 0; j < P; ++j) r.variance[j] = nan;
  }
  return r;
}

}  // namespace laplace::distrib
