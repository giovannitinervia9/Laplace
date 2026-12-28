// negbin2_distrib (laplace::distrib): the negative binomial of mean mu > 0 and dispersion
// theta > 0 with Var(Y) = mu + mu^2 / theta, on y = 0, 1, 2, ...
//
//   p(y) = Gamma(y + theta) / (Gamma(theta) y!) (theta / (theta + mu))^theta (mu / (theta + mu))^y
//
// It is the shared mass of negbin_core.hpp at a shape r = theta and a mean m = mu, written in
// Loader's saddle-point form (the form of poisson.hpp and binomial.hpp), so that no term is
// larger than the result at any count; the Poisson limit is theta -> infinity. The partials in
// (mu, theta) are assembled by detail_negbin::negbin2_partials, which composes the deviance
// D(1 + w) and Stirling's error with the rational inner maps of this parametrization,
// b1 = mu (y + theta) / (theta + mu), b2 = theta (y + theta) / (theta + mu) and the one
// numerator Delta = theta (y - mu) / (theta + mu).
//
// The cumulative function is the classical incomplete beta identity F(k) = I_p(theta, k + 1),
// p = theta / (theta + mu), with 1 - F(k) from the complement routine so that the small side is
// never formed as a difference.
//
// The derivatives of log F and log(1 - F) in (mu, theta) come from the members log_cdf_dK and
// log_ccdf_dK, which take the quadrature over the mixing law of poisson_mixture_cdf.hpp when
// k >= mu and the predicted walk exceeds poisson_mixing_walk_cut, and the generic sum otherwise.
// The expected information is a member: I_mu_mu = theta / (mu (mu + theta)) and
// I_mu_theta = 0 in closed form, and I_theta_theta is the shape block of negbin_info.hpp at
// (r, m) = (theta, mu), the series in x = mu / theta at x <= 1/2 and the integral above, with its
// derivatives to order 4 from the same two forms.
// start_value inverts the moments, theta = mu^2 / (s^2 - mu) with the denominator floored at
// mu / 100, since an underdispersed sample puts the estimate past this family's Poisson limit.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/poisson_mixture_cdf.hpp>
#include <laplace/distrib/negbin_core.hpp>
#include <laplace/distrib/negbin_info.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/incomplete_beta.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib {

/**
 * \ingroup distrib_negbin2
 * \brief Negative binomial distribution with mean \f$\mu > 0\f$ and dispersion \f$\theta > 0\f$,
 * with variance \f$\mu + \mu^2/\theta\f$.
 *
 * Mass \f$p(y) = \frac{\Gamma(y + \theta)}{\Gamma(\theta)\, y!}
 * \left(\frac{\theta}{\theta + \mu}\right)^{\theta}\left(\frac{\mu}{\theta + \mu}\right)^{y}\f$
 * on \f$y = 0, 1, 2, \dots\f$, with the Poisson distribution as the limit \f$\theta \to \infty\f$.
 * The log-mass and its derivatives to order 6 come from the shape-and-mean core at
 * \f$(r, m) = (\theta, \mu)\f$; the cumulative function is closed through the regularized
 * incomplete beta function.
 * \see distrib_negbin2, distrib_core
 */
struct negbin2_distrib {
  /// Mean parameter \f$\mu \in (0, \infty)\f$.
  double mu;
  /// Dispersion parameter \f$\theta \in (0, \infty)\f$; the variance is \f$\mu + \mu^2/\theta\f$.
  double theta;

  /// Distribution kind (\c distrib_kind::discrete).
  static constexpr distrib_kind kind = distrib_kind::discrete;
  /// Number of natural parameters (2).
  static constexpr int n_params = 2;
  /// Declares that expected_info() and expected_info_dk() take no sum over the support (see \ref distrib_truncated "the truncated distribution page").
  static constexpr bool expected_info_support_free = true;
  /// Descriptors of \c mu and \c theta.
  static constexpr distrib_param_info params[2] = {
      {"mu", 0.0, distrib_infinity, false, infinitely_smooth, false, infinitely_smooth},
      {"theta", 0.0, distrib_infinity, false, infinitely_smooth, false, infinitely_smooth}};

  /**
   * \ingroup distrib_negbin2
   * \brief Evaluates the log-mass \f$\log p(y; \mu, \theta)\f$.
   *
   * Written in Loader's saddle-point form, so that no term is larger than the result at any
   * count, with the two deviances taken at the single numerator
   * \f$\Delta = \theta(y - \mu)/(\theta + \mu)\f$.
   * \param y Observation point \f$y \ge 0\f$.
   * \return Log-mass value; \f$-\infty\f$ when \p y is negative, not an integer, infinite, or NaN.
   * \see distrib_negbin2, logpmf_dk()
   */
  LAPLACE_HD double logpmf(double y) const {
    if (!(y >= 0.0 && y < distrib_infinity) || y != Kokkos::floor(y)) return -distrib_infinity;  // off the support
    double G[1];
    detail_negbin::negbin2_partials<0>(mu, theta, y, G);
    return G[0];
  }

  /**
   * \ingroup distrib_negbin2
   * \brief Evaluates partial derivatives of order \f$K\f$ of \f$\log p(y; \mu, \theta)\f$.
   *
   * Component \f$b\f$ of the packed tensor holds \f$\partial^K \log p / \partial\mu^{K-b}
   * \partial\theta^{b}\f$, assembled from the deviance and Stirling's error composed with the
   * rational inner maps of this parametrization.
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param y Observation point \f$y \ge 0\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   */
  template <int K>
  LAPLACE_HD sym_tensor<2, K> logpmf_dk(double y) const {
    double G[detail_negbin::pair_count(K)];
    detail_negbin::negbin2_partials<K>(mu, theta, y, G);
    sym_tensor<2, K> t;
    for (int b = 0; b <= K; ++b) t[b] = G[detail_negbin::pair_index(K - b, b)];
    return t;
  }
  /**
   * \name Derivatives of the log-mass
   * Parameter derivatives of \f$\log p(y; \mu, \theta)\f$ for orders \f$K = 1 \dots 6\f$.
   * @{
   */
  /// First-order derivatives of \f$\log p\f$ in \f$(\mu, \theta)\f$.
  LAPLACE_HD sym_tensor<2, 1> logpmf_d1(double y) const { return logpmf_dk<1>(y); }
  /// Second-order derivatives of \f$\log p\f$ in \f$(\mu, \theta)\f$.
  LAPLACE_HD sym_tensor<2, 2> logpmf_d2(double y) const { return logpmf_dk<2>(y); }
  /// Third-order derivatives of \f$\log p\f$ in \f$(\mu, \theta)\f$.
  LAPLACE_HD sym_tensor<2, 3> logpmf_d3(double y) const { return logpmf_dk<3>(y); }
  /// Fourth-order derivatives of \f$\log p\f$ in \f$(\mu, \theta)\f$.
  LAPLACE_HD sym_tensor<2, 4> logpmf_d4(double y) const { return logpmf_dk<4>(y); }
  /// Fifth-order derivatives of \f$\log p\f$ in \f$(\mu, \theta)\f$.
  LAPLACE_HD sym_tensor<2, 5> logpmf_d5(double y) const { return logpmf_dk<5>(y); }
  /// Sixth-order derivatives of \f$\log p\f$ in \f$(\mu, \theta)\f$.
  LAPLACE_HD sym_tensor<2, 6> logpmf_d6(double y) const { return logpmf_dk<6>(y); }
  /** @} */

  /**
   * \ingroup distrib_negbin2
   * \brief Evaluates the expected Fisher information, diagonal in this parametrization.
   *
   * \f$I_{\mu\mu} = \theta/(\mu(\mu + \theta))\f$ and \f$I_{\mu\theta} = 0\f$ are closed;
   * \f$I_{\theta\theta}\f$ switches at \f$x = \mu/\theta = 1/2\f$ between the alternating series
   * in \f$x\f$ below and the Laplace-transform integral above, returning quiet NaN if the adaptive
   * quadrature does not converge. Within \f$0.9\f$ eps (series) and \f$4.8\f$ eps (both builds)
   * of the order's scale against `mpmath`; see the "Expected information" section of
   * \ref distrib_negbin2 "distrib_negbin2" for the method.
   * \return Symmetric tensor \c sym_tensor<2, 2> of the information.
   * \see distrib_negbin2, expected_info_dk()
   */
  LAPLACE_HD sym_tensor<2, 2> expected_info() const {
    sym_tensor<2, 2> t;
    double Iq[1];
    detail_negbin::shape_info_dk<0>(theta, mu, Iq);
    t[0] = theta / (mu * (mu + theta));
    t[1] = 0.0;
    t[2] = Iq[0];
    return t;
  }
  /**
   * \ingroup distrib_negbin2
   * \brief Evaluates the \f$K\f$-th derivative of the expected Fisher information.
   *
   * Component \f$b\f$ of block \f$p\f$ holds \f$\partial^K I_p / \partial\mu^{K-b}\partial\theta^b\f$.
   * The \f$(\mu, \mu)\f$ block is closed from \f$1/\mu - 1/(\mu + \theta)\f$ with no difference
   * formed, the \f$(\mu, \theta)\f$ block is zero, and the \f$(\theta, \theta)\f$ block
   * differentiates the series of expected_info() term by term at \f$x \le 1/2\f$ or the
   * integrand under the sign above, returning quiet NaN if the quadrature does not converge.
   * Within \f$5.8\f$ eps of the order's largest component across orders \f$1\f$ to \f$4\f$ on both
   * builds; see the "Expected information" section of \ref distrib_negbin2 "distrib_negbin2" for
   * the method.
   * \tparam K Derivative order (\f$1 \le K \le 4\f$).
   * \return Container \c expected_info_tensor<2, K> of information derivatives.
   * \see distrib_negbin2, expected_info(), expected_info_d1(), expected_info_d2(),
   *   expected_info_d3(), expected_info_d4()
   */
  template <int K>
  LAPLACE_HD expected_info_tensor<2, K> expected_info_dk() const {
    expected_info_tensor<2, K> t;
    double Im[K + 1], Iq[K + 1];
    detail_negbin::shape_info_mm_dk<K>(theta, mu, Im);
    detail_negbin::shape_info_dk<K>(theta, mu, Iq);
    for (int b = 0; b <= K; ++b) {
      t.pair[0][b] = Im[b];
      t.pair[1][b] = 0.0;
      t.pair[2][b] = Iq[b];
    }
    return t;
  }
  /**
   * \name Derivatives of the expected Fisher information
   * Parameter derivatives of \f$I(\mu, \theta)\f$ for orders \f$K = 1 \dots 4\f$.
   * @{
   */
  /// First-order derivatives of the expected Fisher information in \f$(\mu, \theta)\f$; calls expected_info_dk().
  LAPLACE_HD expected_info_tensor<2, 1> expected_info_d1() const { return expected_info_dk<1>(); }
  /// Second-order derivatives of the expected Fisher information in \f$(\mu, \theta)\f$; calls expected_info_dk().
  LAPLACE_HD expected_info_tensor<2, 2> expected_info_d2() const { return expected_info_dk<2>(); }
  /// Third-order derivatives of the expected Fisher information in \f$(\mu, \theta)\f$; calls expected_info_dk().
  LAPLACE_HD expected_info_tensor<2, 3> expected_info_d3() const { return expected_info_dk<3>(); }
  /// Fourth-order derivatives of the expected Fisher information in \f$(\mu, \theta)\f$; calls expected_info_dk().
  LAPLACE_HD expected_info_tensor<2, 4> expected_info_d4() const { return expected_info_dk<4>(); }
  /** @} */

  /// The success probability \f$p = \theta/(\theta + \mu)\f$ of the incomplete beta identity.
  LAPLACE_HD double success_prob() const { return theta / (theta + mu); }
  /// The failure probability \f$q = \mu/(\theta + \mu)\f$ of the incomplete beta identity.
  LAPLACE_HD double failure_prob() const { return mu / (theta + mu); }

  /**
   * \ingroup distrib_negbin2
   * \brief Evaluates the cumulative distribution function \f$F(y) = I_p(\theta, \lfloor y \rfloor + 1)\f$.
   * \param y Observation point \f$y\f$.
   * \return Probability \f$F(y)\f$, 0 below the support.
   */
  LAPLACE_HD double cdf(double y) const {
    const double k = Kokkos::floor(y);
    return k < 0.0 ? 0.0 : detail_negbin::cdf_sides(theta, k, success_prob(), failure_prob()).i;
  }
  /**
   * \ingroup distrib_negbin2
   * \brief Evaluates the complementary cumulative distribution function \f$1 - F(y)\f$.
   * \param y Observation point \f$y\f$.
   * \return \f$1 - F(y)\f$, 1 below the support.
   */
  LAPLACE_HD double ccdf(double y) const {
    const double k = Kokkos::floor(y);
    return k < 0.0 ? 1.0 : detail_negbin::cdf_sides(theta, k, success_prob(), failure_prob()).ic;
  }
  /**
   * \ingroup distrib_negbin2
   * \brief Evaluates \f$\log F(y)\f$; the derivatives in the parameters come from distrib_log_cdf_dk().
   * \param y Observation point \f$y\f$.
   * \return Log-probability \f$\log F(y)\f$, \f$-\infty\f$ below the support.
   */
  LAPLACE_HD double log_cdf(double y) const {
    const double k = Kokkos::floor(y);
    return k < 0.0 ? -distrib_infinity : detail_negbin::cdf_sides(theta, k, success_prob(), failure_prob()).log_i;
  }
  /**
   * \ingroup distrib_negbin2
   * \brief Evaluates \f$\log(1 - F(y))\f$; the derivatives come from distrib_log_ccdf_dk().
   * \param y Observation point \f$y\f$.
   * \return Log-probability \f$\log(1 - F(y))\f$, 0 below the support.
   */
  LAPLACE_HD double log_ccdf(double y) const {
    const double k = Kokkos::floor(y);
    return k < 0.0 ? 0.0 : detail_negbin::cdf_sides(theta, k, success_prob(), failure_prob()).log_ic;
  }

  /// \ingroup distrib_negbin2
  /// \brief Declares the law a Poisson mixture over a gamma rate (see \ref distrib_poisson_mixing_law).
  static constexpr distrib_poisson_mixing_law poisson_mixing_law = distrib_poisson_mixing_law::gamma;
  /// The predicted length of the generic sum's walk above which log_cdf_dK and log_ccdf_dK take the quadrature.
  static constexpr double poisson_mixing_walk_cut = 150.0;
  /// \ingroup distrib_negbin2
  /// \brief Fills \p shape and \p ratio with the gamma shape \f$\omega = \theta\f$ and the rate \f$\omega/\mu = \theta/\mu\f$,
  /// each with its partials to order \p K in the pair layout of chain_rule_pair_dk() (index 0 the value).
  template <int K>
  LAPLACE_HD void poisson_mixing_shape_dk(double* shape, double* ratio) const {
    for (int i = 0; i < ((K + 1) * (K + 2)) / 2; ++i) shape[i] = ratio[i] = 0.0;
    shape[0] = theta;
    if constexpr (K >= 1) shape[math::detail_chain_pair::pair_index(0, 1)] = 1.0;
    double f = 1.0, p = 1.0 / mu;  // theta / mu: (-1)^i i! theta mu^-(i+1), and (-1)^i i! mu^-(i+1) in theta
    for (int i = 0; i <= K; ++i) {
      ratio[math::detail_chain_pair::pair_index(i, 0)] = theta * f * p;
      if (i + 1 <= K) ratio[math::detail_chain_pair::pair_index(i, 1)] = f * p;
      f *= -(i + 1.0);
      p /= mu;
    }
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 1 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 1> log_cdf_d1(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<1>(*this, y, false);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 2 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 2> log_cdf_d2(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<2>(*this, y, false);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 3 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 3> log_cdf_d3(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<3>(*this, y, false);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 4 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 4> log_cdf_d4(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<4>(*this, y, false);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 5 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 5> log_cdf_d5(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<5>(*this, y, false);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 6 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 6> log_cdf_d6(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<6>(*this, y, false);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 1 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 1> log_ccdf_d1(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<1>(*this, y, true);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 2 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 2> log_ccdf_d2(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<2>(*this, y, true);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 3 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 3> log_ccdf_d3(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<3>(*this, y, true);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 4 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 4> log_ccdf_d4(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<4>(*this, y, true);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 5 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 5> log_ccdf_d5(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<5>(*this, y, true);
  }
  /// \ingroup distrib_negbin2
  /// \brief Derivatives of order 6 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 6> log_ccdf_d6(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<6>(*this, y, true);
  }

  /// \ingroup distrib_negbin2
  /// \brief Lower bound of the discrete support (0).
  LAPLACE_HD double support_lower() const { return 0.0; }
  /// \ingroup distrib_negbin2
  /// \brief Upper bound of the discrete support (\f$+\infty\f$).
  LAPLACE_HD double support_upper() const { return distrib_infinity; }
  /// \ingroup distrib_negbin2
  /// \brief Central location (the mean \f$\mu\f$).
  LAPLACE_HD double center() const { return mu; }
  /// \ingroup distrib_negbin2
  /// \brief Typical spread \f$\sqrt{\mu + \mu^2/\theta}\f$.
  LAPLACE_HD double scale() const { return Kokkos::sqrt(mu + mu * mu / theta); }
  /**
   * \ingroup distrib_negbin2
   * \brief Mean \f$\mu\f$ and variance \f$\mu(1 + \mu/\theta)\f$ of the law.
   * \return The two moments.
   */
  LAPLACE_HD distrib_mean_variance mean_and_variance() const { return {mu, mu * (1.0 + mu / theta)}; }
  /// Derivatives of mean_and_variance() in the parameters, in their order.
  LAPLACE_HD distrib_mean_variance_d1<2> mean_and_variance_d1() const {
    return {{1.0, 0.0}, {1.0 + 2.0 * mu / theta, -(mu / theta) * (mu / theta)}};
  }
  /// \ingroup distrib_negbin2
  /// \brief Non-smooth points in the parameters (none).
  LAPLACE_HD distrib_kinks param_kinks(int, double) const { return {}; }

  /**
   * \ingroup distrib_negbin2
   * \brief Starting value from a sample summary: \f$\mu = \bar{y}\f$ (`s.mean`, the mean's moment
   * estimate and its maximum likelihood estimate) and \f$\theta = \mu^2/(s^2 - \mu)\f$
   * (`s.variance`), the moment estimate inverted from \f$\mathrm{Var} = \mu + \mu^2/\theta\f$.
   *
   * The denominator is floored at \f$\mu/100\f$, so a sample with no overdispersion
   * (\f$s^2 \le \mu\f$, where the estimate is negative or infinite) starts at
   * \f$\theta = 100\mu\f$, a variance of \f$1.01\mu\f$, instead of at an end of the domain.
   * \param s Sample summary computed by summarize_sample().
   * \return A \c negbin2_distrib with both parameters strictly inside their open domains.
   * \see distrib_start_value(), distrib_sample_summary, start_inside(), distrib_start
   */
  negbin2_distrib start_value(const distrib_sample_summary& s) const {
    const double m = start_inside(s.mean, params[0]);
    const double floor_d = 0.01 * m, d = s.variance - m;
    return {m, start_inside(m * m / (d > floor_d ? d : floor_d), params[1])};
  }
};

}  // namespace laplace::distrib
