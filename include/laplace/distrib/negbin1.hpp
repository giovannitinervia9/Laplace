// negbin1_distrib (laplace::distrib): the negative binomial of mean mu > 0 and dispersion
// theta > 0 with Var(Y) = mu (1 + theta), on y = 0, 1, 2, ...
//
//   p(y) = Gamma(y + r) / (Gamma(r) y!) (1 / (1 + theta))^r (theta / (1 + theta))^y,  r = mu / theta
//
// It is the shared mass of negbin_core.hpp at a shape r = mu / theta and a mean m = mu,
// written in Loader's saddle-point form (the form of poisson.hpp and binomial.hpp), so that no
// term is larger than the result at any count. The partials in (mu, theta) are assembled by
// detail_negbin::negbin1_partials.
//
// The Poisson limit is theta -> 0, where the shape grows without bound, and it decides how the
// partials are taken. The shape itself must not be the inner variable of the composition: with
// r = mu / theta the chain rule's terms are of the size of theta^(1-K) while
// d^K l / d theta^K is of the size of one, a relative loss of theta^(K-1) (measured on a first
// version written that way: order 6 at theta = 1e-6 was noise, 6e23 ulp). Every quantity is
// therefore written as a rational function of (mu, theta) that is regular at theta = 0:
// (y + r) / r = 1 + u with u = y theta / mu, b1 = (y theta + mu) / (1 + theta),
// w1 = (y - mu) / (y theta + mu), and the second deviance
//
//   bd0(r, b2) = mu (1 + kappa(theta)) - y (1 + kappa(u)) + (y - mu) / (1 + theta),
//   kappa(z) = (log1p(z) - z) / z,
//
// which follows from r log(r / b2) = (mu / theta) [log1p(theta) - log1p(u)] and
// log1p(z) = z (1 + kappa(z)), and has no 1/theta left in it. The difference of Stirling's
// errors delta(y + r) - delta(r) is taken as a function of s = theta / mu above r = 10, where
// both arguments are in the range of the asymptotic series. The corner of large mu with small
// theta (statmodels7's worst case, mu = 2242 and theta = 0.028) is in the reference grid.
//
// The cumulative function is the incomplete beta identity F(k) = I_p(r, k + 1) with
// p = 1 / (1 + theta) formed directly. The derivatives of log F and log(1 - F) in
// (mu, theta) come from the members log_cdf_dK and log_ccdf_dK, which take the quadrature
// over the mixing law of poisson_mixture_cdf.hpp when k >= mu and the predicted walk exceeds
// poisson_mixing_walk_cut, and the generic sum otherwise. The expected information and its derivatives to
// order 4 are the distrib's own (detail_negbin::nb1_info_dk of negbin_info.hpp): no block is
// orthogonal or closed, but all three are one function of the shape block I_rr through the
// Jacobian, taken at theta <= 1/2 from series in theta regular at theta = 0 and above from the
// integral of negbin_info.hpp composed through r = mu / theta.
// start_value inverts the moments, theta = s^2 / mu - 1, which needs no floor: an
// underdispersed sample puts it at the lower end of theta, which is this family's Poisson limit.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/poisson_mixture_cdf.hpp>
#include <laplace/distrib/negbin_core.hpp>
#include <laplace/distrib/negbin_info.hpp>
#include <laplace/math/chain_pair.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/incomplete_beta.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib {

/**
 * \ingroup distrib_negbin1
 * \brief Negative binomial distribution with mean \f$\mu > 0\f$ and dispersion \f$\theta > 0\f$,
 * with variance \f$\mu(1 + \theta)\f$.
 *
 * Mass \f$p(y) = \frac{\Gamma(y + r)}{\Gamma(r)\, y!}\left(\frac{1}{1 + \theta}\right)^{r}
 * \left(\frac{\theta}{1 + \theta}\right)^{y}\f$ with shape \f$r = \mu/\theta\f$, on
 * \f$y = 0, 1, 2, \dots\f$, with the Poisson distribution as the limit \f$\theta \to 0\f$.
 * The variance is proportional to the mean, which is what distinguishes this parametrization
 * from the quadratic one. The log-mass comes from the shape-and-mean core at
 * \f$(r, m) = (\mu/\theta, \mu)\f$ and its derivatives from the pair chain rule.
 * \see distrib_negbin1, distrib_core, chain_pair
 */
struct negbin1_distrib {
  /// Mean parameter \f$\mu \in (0, \infty)\f$.
  double mu;
  /// Dispersion parameter \f$\theta \in (0, \infty)\f$; the variance is \f$\mu(1 + \theta)\f$.
  double theta;

  /// Distribution kind (\c distrib_kind::discrete).
  static constexpr distrib_kind kind = distrib_kind::discrete;
  /// Number of natural parameters (2).
  static constexpr int n_params = 2;
  /// Descriptors of \c mu and \c theta.
  static constexpr distrib_param_info params[2] = {
      {"mu", 0.0, distrib_infinity, false, infinitely_smooth, false, infinitely_smooth},
      {"theta", 0.0, distrib_infinity, false, infinitely_smooth, false, infinitely_smooth}};

  /// The shape \f$r = \mu/\theta\f$ of the core parametrization.
  LAPLACE_HD double shape() const { return mu / theta; }
  /// The success probability \f$p = 1/(1 + \theta)\f$ of the incomplete beta identity.
  LAPLACE_HD double success_prob() const { return 1.0 / (1.0 + theta); }
  /// The failure probability \f$q = \theta/(1 + \theta)\f$ of the incomplete beta identity.
  LAPLACE_HD double failure_prob() const { return theta / (1.0 + theta); }

  /**
   * \ingroup distrib_negbin1
   * \brief Evaluates the log-mass \f$\log p(y; \mu, \theta)\f$.
   *
   * Written in Loader's saddle-point form, so that no term is larger than the result at any
   * count, with the deviance taken at the single numerator \f$\Delta = (y - \mu)/(1 + \theta)\f$. Where
   * \f$\mu/\theta\f$ underflows to \f$0\f$ all the mass is at \f$0\f$.
   * \param y Observation point \f$y \ge 0\f$.
   * \return Log-mass value; \f$-\infty\f$ when \p y is negative, not an integer, infinite, or NaN.
   * \see distrib_negbin1, logpmf_dk()
   */
  LAPLACE_HD double logpmf(double y) const {
    if (!(y >= 0.0 && y < distrib_infinity) || y != Kokkos::floor(y)) return -distrib_infinity;  // off the support
    double G[1];
    detail_negbin::negbin1_partials<0>(mu, theta, y, G);
    return G[0];
  }

  /**
   * \ingroup distrib_negbin1
   * \brief Evaluates partial derivatives of order \f$K\f$ of \f$\log p(y; \mu, \theta)\f$.
   *
   * Composes the deviance and Stirling's error with inner maps that are regular at
   * \f$\theta = 0\f$ (never with the shape \f$\mu/\theta\f$ itself), and at \f$y \ge 1\f$ with
   * \f$\mu/\theta < 1\f$ differentiates a form regular at \f$\mu/\theta = 0\f$; component \f$b\f$ holds
   * \f$\partial^K \log p / \partial\mu^{K-b}\partial\theta^{b}\f$.
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param y Observation point \f$y \ge 0\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   */
  template <int K>
  LAPLACE_HD sym_tensor<2, K> logpmf_dk(double y) const {
    double G[detail_negbin::pair_count(K)];
    if (y > 0.0 && shape() < detail_negbin::negbin1_small_shape_cut)
      detail_negbin::negbin1_small_shape_partials<K>(mu, theta, y, G);
    else
      detail_negbin::negbin1_partials<K>(mu, theta, y, G);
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
   * \ingroup distrib_negbin1
   * \brief Evaluates the expected Fisher information, with all three blocks nonzero.
   *
   * All three blocks come from the shape block \f$I_{rr}\f$ of the quadratic parametrization at
   * \f$(r, m) = (\mu/\theta, \mu)\f$ (plus \f$1/(\mu(1 + \theta))\f$ in \f$I_{\mu\mu}\f$).
   * Switches at \f$\theta = 1/2\f$ between the series in \f$\theta\f$ regular at \f$\theta = 0\f$
   * below and the Laplace-transform integral through \f$r = \mu/\theta\f$ above, returning quiet
   * NaN if the adaptive quadrature does not converge. Within \f$3.2\f$ eps of the largest component
   * on both builds against `mpmath`; see the "Expected information" section of
   * \ref distrib_negbin1 "distrib_negbin1" for the method.
   * \return Symmetric tensor \c sym_tensor<2, 2> of the information.
   * \see distrib_negbin1, expected_info_dk()
   */
  LAPLACE_HD sym_tensor<2, 2> expected_info() const {
    double a[1], b[1], c[1];
    detail_negbin::nb1_info_dk<0>(mu, theta, a, b, c);
    sym_tensor<2, 2> t;
    t[0] = a[0];
    t[1] = b[0];
    t[2] = c[0];
    return t;
  }
  /**
   * \ingroup distrib_negbin1
   * \brief Evaluates the \f$K\f$-th derivative of the expected Fisher information.
   *
   * Component \f$b\f$ of block \f$p\f$ holds \f$\partial^K I_p / \partial\mu^{K-b}\partial\theta^b\f$.
   * At \f$\theta \le 1/2\f$, each summand of expected_info() is differentiated in closed form with
   * exact integer coefficients and running sums of one sign; above \f$1/2\f$, the partials of
   * \f$I_{rr}\f$ from the integral in \f$(m, r)\f$ are multiplied by the prefactor by Leibniz's
   * rule and composed into \f$(\mu, \theta)\f$, returning quiet NaN if the quadrature does not
   * converge. Within \f$4960\f$ eps on `gcc` (\f$207\f$ eps on the series side) and \f$3760\f$ eps
   * on CUDA of the order's largest component across orders \f$1\f$ to \f$4\f$; see the
   * "Expected information" section of \ref distrib_negbin1 "distrib_negbin1" for the method.
   * \tparam K Derivative order (\f$1 \le K \le 4\f$).
   * \return Container \c expected_info_tensor<2, K> of information derivatives.
   * \see distrib_negbin1, expected_info(), expected_info_d1(), expected_info_d2(),
   *   expected_info_d3(), expected_info_d4()
   */
  template <int K>
  LAPLACE_HD expected_info_tensor<2, K> expected_info_dk() const {
    double a[K + 1], b[K + 1], c[K + 1];
    detail_negbin::nb1_info_dk<K>(mu, theta, a, b, c);
    expected_info_tensor<2, K> t;
    for (int q = 0; q <= K; ++q) {
      t.pair[0][q] = a[q];
      t.pair[1][q] = b[q];
      t.pair[2][q] = c[q];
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

  /**
   * \ingroup distrib_negbin1
   * \brief Evaluates the cumulative distribution function \f$F(y) = I_p(r, \lfloor y \rfloor + 1)\f$.
   * \param y Observation point \f$y\f$.
   * \return Probability \f$F(y)\f$, 0 below the support.
   */
  LAPLACE_HD double cdf(double y) const {
    const double k = Kokkos::floor(y);
    return k < 0.0 ? 0.0 : detail_negbin::cdf_sides(shape(), k, success_prob(), failure_prob()).i;
  }
  /**
   * \ingroup distrib_negbin1
   * \brief Evaluates the complementary cumulative distribution function \f$1 - F(y)\f$.
   * \param y Observation point \f$y\f$.
   * \return \f$1 - F(y)\f$, 1 below the support.
   */
  LAPLACE_HD double ccdf(double y) const {
    const double k = Kokkos::floor(y);
    return k < 0.0 ? 1.0 : detail_negbin::cdf_sides(shape(), k, success_prob(), failure_prob()).ic;
  }
  /**
   * \ingroup distrib_negbin1
   * \brief Evaluates \f$\log F(y)\f$; the derivatives in the parameters come from distrib_log_cdf_dk().
   * \param y Observation point \f$y\f$.
   * \return Log-probability \f$\log F(y)\f$, \f$-\infty\f$ below the support.
   */
  LAPLACE_HD double log_cdf(double y) const {
    const double k = Kokkos::floor(y);
    return k < 0.0 ? -distrib_infinity : detail_negbin::cdf_sides(shape(), k, success_prob(), failure_prob()).log_i;
  }
  /**
   * \ingroup distrib_negbin1
   * \brief Evaluates \f$\log(1 - F(y))\f$; the derivatives come from distrib_log_ccdf_dk().
   * \param y Observation point \f$y\f$.
   * \return Log-probability \f$\log(1 - F(y))\f$, 0 below the support.
   */
  LAPLACE_HD double log_ccdf(double y) const {
    const double k = Kokkos::floor(y);
    return k < 0.0 ? 0.0 : detail_negbin::cdf_sides(shape(), k, success_prob(), failure_prob()).log_ic;
  }

  /// \ingroup distrib_negbin1
  /// \brief Declares the law a Poisson mixture over a gamma rate (see \ref distrib_poisson_mixing_law).
  static constexpr distrib_poisson_mixing_law poisson_mixing_law = distrib_poisson_mixing_law::gamma;
  /// The predicted length of the generic sum's walk above which log_cdf_dK and log_ccdf_dK take the quadrature.
  static constexpr double poisson_mixing_walk_cut = 240.0;
  /// \ingroup distrib_negbin1
  /// \brief Fills \p shape and \p ratio with the gamma shape \f$\omega = \mu/\theta\f$ and the rate \f$\omega/\mu = 1/\theta\f$,
  /// each with its partials to order \p K in the pair layout of chain_rule_pair_dk() (index 0 the value).
  template <int K>
  LAPLACE_HD void poisson_mixing_shape_dk(double* shape, double* ratio) const {
    for (int i = 0; i < ((K + 1) * (K + 2)) / 2; ++i) shape[i] = ratio[i] = 0.0;
    double f = 1.0, p = 1.0 / theta;  // (-1)^j j! theta^-(j+1)
    for (int j = 0; j <= K; ++j) {
      shape[math::detail_chain_pair::pair_index(0, j)] = mu * f * p;
      if (j + 1 <= K) shape[math::detail_chain_pair::pair_index(1, j)] = f * p;
      ratio[math::detail_chain_pair::pair_index(0, j)] = f * p;
      f *= -(j + 1.0);
      p /= theta;
    }
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 1 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 1> log_cdf_d1(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<1>(*this, y, false);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 2 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 2> log_cdf_d2(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<2>(*this, y, false);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 3 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 3> log_cdf_d3(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<3>(*this, y, false);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 4 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 4> log_cdf_d4(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<4>(*this, y, false);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 5 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 5> log_cdf_d5(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<5>(*this, y, false);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 6 of \f$\log F(y)\f$: by log_cdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_cdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 6> log_cdf_d6(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<6>(*this, y, false);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 1 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 1> log_ccdf_d1(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<1>(*this, y, true);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 2 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 2> log_ccdf_d2(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<2>(*this, y, true);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 3 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 3> log_ccdf_d3(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<3>(*this, y, true);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 4 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 4> log_ccdf_d4(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<4>(*this, y, true);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 5 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 5> log_ccdf_d5(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<5>(*this, y, true);
  }
  /// \ingroup distrib_negbin1
  /// \brief Derivatives of order 6 of \f$\log(1 - F(y))\f$: by log_ccdf_dk_by_poisson_mixture() where the
  /// generic sum's walk is long and \f$y \ge \mu\f$, by log_ccdf_dk_by_sum() otherwise.
  LAPLACE_HD sym_tensor<2, 6> log_ccdf_d6(double y) const {
    return detail_poisson_mixture::log_side_dk_by_rule<6>(*this, y, true);
  }

  /// \ingroup distrib_negbin1
  /// \brief Lower bound of the discrete support (0).
  LAPLACE_HD double support_lower() const { return 0.0; }
  /// \ingroup distrib_negbin1
  /// \brief Upper bound of the discrete support (\f$+\infty\f$).
  LAPLACE_HD double support_upper() const { return distrib_infinity; }
  /// \ingroup distrib_negbin1
  /// \brief Central location (the mean \f$\mu\f$).
  LAPLACE_HD double center() const { return mu; }
  /// \ingroup distrib_negbin1
  /// \brief Typical spread \f$\sqrt{\mu(1 + \theta)}\f$.
  LAPLACE_HD double scale() const { return Kokkos::sqrt(mu * (1.0 + theta)); }
  /**
   * \ingroup distrib_negbin1
   * \brief Mean \f$\mu\f$ and variance \f$\mu(1 + \theta)\f$ of the law.
   * \return The two moments.
   */
  LAPLACE_HD distrib_mean_variance mean_and_variance() const { return {mu, mu * (1.0 + theta)}; }
  /// Derivatives of mean_and_variance() in the parameters, in their order.
  LAPLACE_HD distrib_mean_variance_d1<2> mean_and_variance_d1() const { return {{1.0, 0.0}, {1.0 + theta, mu}}; }
  /// \ingroup distrib_negbin1
  /// \brief Non-smooth points in the parameters (none).
  LAPLACE_HD distrib_kinks param_kinks(int, double) const { return {}; }

  /**
   * \ingroup distrib_negbin1
   * \brief Starting value from a sample summary: \f$\mu = \bar{y}\f$ (`s.mean`, the mean's moment
   * estimate and its maximum likelihood estimate) and \f$\theta = s^2/\mu - 1\f$ (`s.variance`),
   * the moment estimate inverted from \f$\mathrm{Var} = \mu(1 + \theta)\f$.
   *
   * A sample with no overdispersion gives \f$\theta \le 0\f$, which start_inside() moves to the
   * lower end of the domain: that is the Poisson limit of this parametrization, so the estimate
   * needs no floor of its own.
   * \param s Sample summary computed by summarize_sample().
   * \return A \c negbin1_distrib with both parameters strictly inside their open domains.
   * \see distrib_start_value(), distrib_sample_summary, start_inside(), distrib_start
   */
  negbin1_distrib start_value(const distrib_sample_summary& s) const {
    const double m = start_inside(s.mean, params[0]);
    return {m, start_inside(s.variance / m - 1.0, params[1])};
  }
};

}  // namespace laplace::distrib
