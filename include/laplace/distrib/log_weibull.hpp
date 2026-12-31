// log_weibull_distrib (laplace::distrib): the law of b = log(u) where u is Weibull
// with mean exp(m) and shape sigma > 0. With w = b - m, x = 1/sigma,
// phi(x) = lgamma(1 + x)/x, h = sigma w + phi(x), T = e^h (standard exponential)
// and P(sigma) = log sigma + phi(1/sigma):
//
//   log f(b; m, sigma) = P(sigma) + sigma w - T,
//   log(1 - F(b))      = -T,
//   log F(b)           = h + log exprel(-T)  (T < 1),   log1p(-e^-T)  (T >= 1).
//
// Derivatives of phi(1/sigma) and P(sigma) come from detail_weibull::sigma_derivs,
// where log sigma and the log x of phi cancel analytically at small sigma. For any
// function f(h), Leibniz's rule on sigma^N f^(N)(h) and Faa di Bruno's formula in
// sigma give d^N/dw^N d^Q/dsigma^Q f(h) = sum_{i=0}^{min(N,Q)} C(Q,i) N!/(N-i)!
// sigma^(N-i) d^(Q-i)/dsigma^(Q-i) f^(N)(h), with a factor (-1)^A for order A in m.
//
// For logpdf_dy_dk, f[k] = -T and the n = 1, q = 0 component is assigned as
// sign * (-sigma * expm1(h)) so that nothing cancels at the mode h = 0. For log F,
// the derivatives in h are sum_{j=1}^k S(k,j) T^j G[j] (Stirling numbers of the
// second kind), adding 1 to f[1] for T < 1 so the pole h = log T is kept exact;
// for T >= 750 every derivative is zero. Expected information equals that of
// weibull_distrib{1, sigma} and does not depend on m. The law is log-concave
// (weak-convexity constant 0).
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/weak_convexity.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/exprel.hpp>
#include <laplace/math/faa_di_bruno.hpp>
#include <laplace/math/special.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <utility>

namespace laplace::distrib {

namespace detail_log_weibull {

// C(Q, I) * N! / (N - I)! for 0 <= I <= min(N, Q), evaluated at compile time
LAPLACE_HD_FORCEINLINE constexpr double falling_binom(int N, int Q, int I) {
  double c = 1.0;
  for (int k = 1; k <= I; ++k) c = c * (Q - I + k) / k;
  for (int k = 0; k < I; ++k) c *= (N - k);
  return c;
}

// x^p by repeated multiplication for non-negative integer p
LAPLACE_HD double pow_int(double x, int p) {
  double r = 1.0;
  for (int k = 0; k < p; ++k) r *= x;
  return r;
}

// d^R/dsigma^R f(h(sigma)): f[0] when R == 0, else Faa di Bruno composition with g
template <int R>
LAPLACE_HD double shape_chain(const double* f, const double* g) {
  if constexpr (R == 0) {
    return f[0];
  } else {
    return math::detail_faa::compose<R>(f, g);
  }
}

template <int N, int Q, int... I>
LAPLACE_HD double of_exponent_sum(const double* f, double sigma, const double* g,
                                  std::integer_sequence<int, I...>) {
  return ((falling_binom(N, Q, I) * pow_int(sigma, N - I) * shape_chain<Q - I>(f + N, g)) + ...);
}

// d^N/dw^N d^Q/dsigma^Q f(h) with f[0..N+Q] derivatives in h and g[k] = d^k h / dsigma^k
template <int N, int Q>
LAPLACE_HD double of_exponent(const double* f, double sigma, const double* g) {
  constexpr int M = (N < Q ? N : Q) + 1;
  return of_exponent_sum<N, Q>(f, sigma, g, std::make_integer_sequence<int, M>{});
}

template <int J, int K, int... Q>
LAPLACE_HD void fill_components(sym_tensor<2, K>& t, const double* f, double sigma, const double* g,
                                std::integer_sequence<int, Q...>) {
  ((t[Q] = (((K - Q) % 2 == 0) ? 1.0 : -1.0) * of_exponent<J + K - Q, Q>(f, sigma, g)), ...);
}

// Packed symmetric tensor of d^(J+K) f(h) / db^J dm^(K-q) dsigma^q for q = 0..K
template <int J, int K>
LAPLACE_HD sym_tensor<2, K> all_components(const double* f, double sigma, const double* g) {
  sym_tensor<2, K> t;
  fill_components<J, K>(t, f, sigma, g, std::make_integer_sequence<int, K + 1>{});
  return t;
}

// h = sigma w + phi(1/sigma), g[k] = d^k h / dsigma^k (g[0] = 0), P[k] = d^k (log sigma + phi(1/sigma)) / dsigma^k
template <int K>
LAPLACE_HD void exponent_derivs(double sigma, double w, double* g, double* P, double& h) {
  double phi_d[K + 1];
  detail_weibull::sigma_derivs<K>(sigma, phi_d, P);
  h = sigma * w + phi_d[0];
  g[0] = 0.0;
  if constexpr (K >= 1) {
    g[1] = w + phi_d[1];
    for (int k = 2; k <= K; ++k) g[k] = phi_d[k];
  }
}

// Derivatives f[1..K] of log F in h (f[0] = 0), converting derivatives G[1..K] in T = e^h
// via Stirling numbers of the second kind: f[k] = sum_{j=1}^k S(k, j) T^j G[j] (+ 1 for k = 1 when T < 1)
template <int K>
LAPLACE_HD void log_cdf_in_exponent(double T, double* f) {
  for (int k = 0; k <= K; ++k) f[k] = 0.0;
  if (T >= 750.0) return;
  double G[K + 1] = {};
  const bool small = T < 1.0;
  if (small) {
    detail_weibull::log_exprel_derivs_small<K>(T, G);
  } else {
    detail_weibull::log_one_minus_exp_derivs_large<K>(T, G);
  }
  double S[K + 1][K + 1] = {};
  S[0][0] = 1.0;
  for (int k = 1; k <= K; ++k) {
    for (int j = 1; j <= k; ++j) {
      S[k][j] = j * S[k - 1][j] + S[k - 1][j - 1];
    }
  }
  double Tj[K + 1];
  Tj[0] = 1.0;
  for (int j = 1; j <= K; ++j) Tj[j] = Tj[j - 1] * T;
  for (int k = 1; k <= K; ++k) {
    double acc = 0.0;
    for (int j = 1; j <= k; ++j) acc += S[k][j] * Tj[j] * G[j];
    f[k] = acc;
  }
  if constexpr (K >= 1) {
    if (small) f[1] += 1.0;
  }
}

}  // namespace detail_log_weibull

/**
 * \ingroup distrib_log_weibull
 * \brief Univariate log-Weibull distribution: the law of \f$b = \log u\f$ where \f$u\f$ is Weibull with mean \f$e^m\f$ and shape \f$\sigma > 0\f$.
 *
 * Implements the continuous log-density \f$\ell(m, \sigma; b) = P(\sigma) + \sigma(b - m) - e^h\f$ with
 * \f$h = \sigma(b - m) + \phi(1/\sigma)\f$, \f$\phi(x) = \log\Gamma(1 + x)/x\f$ and
 * \f$P(\sigma) = \log\sigma + \phi(1/\sigma)\f$, its mixed observation and parameter derivatives
 * to order 6, expected Fisher information, cumulative distribution functions and their derivatives
 * to order 6, and quantile function.
 * \see distrib_log_weibull, distrib_weibull, distrib_core
 */
struct log_weibull_distrib {
  /// Log-mean parameter \f$m \in (-\infty, \infty)\f$ (mean of \f$e^b\f$ is \f$e^m\f$).
  double m;
  /// Shape parameter \f$\sigma \in (0, \infty)\f$.
  double sigma;

  /// Distribution kind (\c distrib_kind::continuous).
  static constexpr distrib_kind kind = distrib_kind::continuous;
  /// Number of natural parameters (2).
  static constexpr int n_params = 2;
  /**
   * \ingroup distrib_log_weibull
   * \brief Differentiability order of the log-density in the observation \f$b\f$ (\c infinitely_smooth).
   */
  static constexpr int y_regularity = infinitely_smooth;
  /// Descriptors of \c m and \c sigma.
  static constexpr distrib_param_info params[2] = {
      {"m", -distrib_infinity, distrib_infinity, false, infinitely_smooth, false, infinitely_smooth},
      {"sigma", 0.0, distrib_infinity, false, infinitely_smooth, false, infinitely_smooth}};

  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates the log-density \f$\log f(b; m, \sigma)\f$.
   * \param b Observation point \f$b \in (-\infty, \infty)\f$.
   * \return Log-density value, or \f$-\infty\f$ when \f$b - m = \pm\infty\f$.
   */
  LAPLACE_HD double logpdf(double b) const {
    const double w = b - m;
    if (w == distrib_infinity || w == -distrib_infinity) return -distrib_infinity;
    double g[1], P[1], h;
    detail_log_weibull::exponent_derivs<0>(sigma, w, g, P, h);
    return P[0] + sigma * w - math::exp(h);
  }

  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates mixed partial derivatives of \f$\log f(b; m, \sigma)\f$ with \f$J\f$ derivatives in \f$b\f$ and order \f$K\f$ in parameters.
   *
   * Evaluates \f$\frac{\partial^{J+K}}{\partial b^J \partial\theta^K} \log f(b; m, \sigma)\f$ as a symmetric tensor of order \f$K\f$ in \f$(m, \sigma)\f$.
   * For \f$J = K = 0\f$, returns the log-density value.
   *
   * \tparam J Derivative order with respect to observation \f$b\f$ (\f$J \ge 0\f$, \f$J + K \le 6\f$).
   * \tparam K Derivative order with respect to parameters \f$(m, \sigma)\f$ (\f$K \ge 0\f$, \f$J + K \le 6\f$).
   * \param b Observation point \f$b \in (-\infty, \infty)\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   * \see distrib_log_weibull, logpdf(), logpdf_dk()
   */
  template <int J, int K>
  LAPLACE_HD sym_tensor<2, K> logpdf_dy_dk(double b) const {
    static_assert(J >= 0 && K >= 0 && J + K <= 6, "J + K must be at most 6");
    if constexpr (J == 0 && K == 0) {
      sym_tensor<2, K> t;
      t[0] = logpdf(b);
      return t;
    } else {
      const double w = b - m;
      double g[K + 1], P[K + 1], h;
      detail_log_weibull::exponent_derivs<K>(sigma, w, g, P, h);
      const double T = math::exp(h);
      double f[J + K + 1];
      for (int k = 0; k <= J + K; ++k) f[k] = -T;
      sym_tensor<2, K> t = detail_log_weibull::all_components<J, K>(f, sigma, g);
      for (int q = 0; q <= K; ++q) {
        const int n = J + K - q;
        const double sign = ((K - q) % 2 == 0) ? 1.0 : -1.0;
        if (n == 0) {
          t[q] += P[q] + (q == 1 ? w : 0.0);
        } else if (n == 1 && q == 0) {
          t[q] = sign * (-sigma * Kokkos::expm1(h));
        } else if (n == 1 && q == 1) {
          t[q] += sign;
        }
      }
      return t;
    }
  }

  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates partial derivatives of order \f$K\f$ of \f$\log f(b; m, \sigma)\f$ in parameters \f$(m, \sigma)\f$.
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param b Observation point \f$b\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   */
  template <int K>
  LAPLACE_HD sym_tensor<2, K> logpdf_dk(double b) const { return logpdf_dy_dk<0, K>(b); }
  /**
   * \name Derivatives of the log-density
   * Parameter derivatives \f$\frac{\partial^K}{\partial\theta^K} \log f(b; m, \sigma)\f$ for orders \f$K = 1 \dots 6\f$.
   * @{
   */
  /// First-order partial derivatives of \f$\log f\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 1> logpdf_d1(double b) const { return logpdf_dk<1>(b); }
  /// Second-order partial derivatives of \f$\log f\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 2> logpdf_d2(double b) const { return logpdf_dk<2>(b); }
  /// Third-order partial derivatives of \f$\log f\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 3> logpdf_d3(double b) const { return logpdf_dk<3>(b); }
  /// Fourth-order partial derivatives of \f$\log f\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 4> logpdf_d4(double b) const { return logpdf_dk<4>(b); }
  /// Fifth-order partial derivatives of \f$\log f\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 5> logpdf_d5(double b) const { return logpdf_dk<5>(b); }
  /// Sixth-order partial derivatives of \f$\log f\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 6> logpdf_d6(double b) const { return logpdf_dk<6>(b); }
  /** @} */

  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates the expected Fisher information matrix \f$I(m, \sigma)\f$.
   * \return Symmetric tensor \c sym_tensor<2, 2> matching `weibull_distrib{1.0, sigma}.expected_info()`.
   */
  LAPLACE_HD sym_tensor<2, 2> expected_info() const { return weibull_distrib{1.0, sigma}.expected_info(); }
  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates partial derivatives of order \f$K\f$ of the expected Fisher information in \f$(m, \sigma)\f$.
   * \tparam K Derivative order (\f$1 \le K \le 4\f$).
   * \return Container \c expected_info_tensor<2, K> of information derivatives.
   */
  template <int K>
  LAPLACE_HD expected_info_tensor<2, K> expected_info_dk() const {
    const auto w = weibull_distrib{1.0, sigma}.template expected_info_dk<K>();
    expected_info_tensor<2, K> t{};
    for (int p = 0; p < 3; ++p) t.pair[p][K] = w.pair[p][K];
    return t;
  }
  /**
   * \name Derivatives of the expected Fisher information
   * Parameter derivatives \f$\frac{\partial^K}{\partial\theta^K} I_{ab}(m, \sigma)\f$ for orders \f$K = 1 \dots 4\f$.
   * @{
   */
  /// First-order derivatives of the expected Fisher information in \f$(m, \sigma)\f$.
  LAPLACE_HD expected_info_tensor<2, 1> expected_info_d1() const { return expected_info_dk<1>(); }
  /// Second-order derivatives of the expected Fisher information in \f$(m, \sigma)\f$.
  LAPLACE_HD expected_info_tensor<2, 2> expected_info_d2() const { return expected_info_dk<2>(); }
  /// Third-order derivatives of the expected Fisher information in \f$(m, \sigma)\f$.
  LAPLACE_HD expected_info_tensor<2, 3> expected_info_d3() const { return expected_info_dk<3>(); }
  /// Fourth-order derivatives of the expected Fisher information in \f$(m, \sigma)\f$.
  LAPLACE_HD expected_info_tensor<2, 4> expected_info_d4() const { return expected_info_dk<4>(); }
  /** @} */

  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates the logarithm of the cumulative distribution function, \f$\log F(b)\f$.
   * \param b Observation point \f$b\f$.
   * \return Log-probability \f$\log F(b)\f$.
   * \see distrib_log_weibull, cdf(), log_cdf_dk()
   */
  LAPLACE_HD double log_cdf(double b) const {
    const double w = b - m;
    if (w == distrib_infinity) return 0.0;
    if (w == -distrib_infinity) return -distrib_infinity;
    const double h = sigma * w + detail_weibull::phi_value(1.0 / sigma);
    const double T = math::exp(h);
    if (T < 1.0) return h + math::log(math::exprel(-T));
    return Kokkos::log1p(-Kokkos::exp(-T));
  }
  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates the logarithm of the complementary cumulative distribution function, \f$\log(1 - F(b)) = -e^h\f$.
   * \param b Observation point \f$b\f$.
   * \return Log-probability \f$\log(1 - F(b))\f$.
   * \see distrib_log_weibull, ccdf(), log_ccdf_dk()
   */
  LAPLACE_HD double log_ccdf(double b) const {
    const double w = b - m;
    if (w == distrib_infinity) return -distrib_infinity;
    if (w == -distrib_infinity) return 0.0;
    const double h = sigma * w + detail_weibull::phi_value(1.0 / sigma);
    return -math::exp(h);
  }
  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates the cumulative distribution function \f$F(b) = 1 - e^{-e^h}\f$.
   * \param b Observation point \f$b\f$.
   * \return Probability \f$\mathbb{P}(B \le b)\f$.
   * \see distrib_log_weibull, ccdf(), log_cdf(), quantile()
   */
  LAPLACE_HD double cdf(double b) const {
    const double w = b - m;
    if (w == distrib_infinity) return 1.0;
    if (w == -distrib_infinity) return 0.0;
    const double h = sigma * w + detail_weibull::phi_value(1.0 / sigma);
    return -Kokkos::expm1(-math::exp(h));
  }
  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates the complementary cumulative distribution function \f$1 - F(b)\f$.
   * \param b Observation point \f$b\f$.
   * \return Probability \f$\mathbb{P}(B > b)\f$.
   * \see distrib_log_weibull, cdf(), log_ccdf()
   */
  LAPLACE_HD double ccdf(double b) const { return math::exp(log_ccdf(b)); }
  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates partial derivatives of order \f$K\f$ of \f$\log F(b)\f$ in \f$(m, \sigma)\f$.
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param b Observation point \f$b\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   */
  template <int K>
  LAPLACE_HD sym_tensor<2, K> log_cdf_dk(double b) const {
    static_assert(K >= 1 && K <= 6, "K must be 1..6");
    const double w = b - m;
    if (w == distrib_infinity || w == -distrib_infinity) return sym_tensor<2, K>{};
    double g[K + 1], P[K + 1], h;
    detail_log_weibull::exponent_derivs<K>(sigma, w, g, P, h);
    const double T = math::exp(h);
    double f[K + 1];
    detail_log_weibull::log_cdf_in_exponent<K>(T, f);
    return detail_log_weibull::all_components<0, K>(f, sigma, g);
  }
  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates partial derivatives of order \f$K\f$ of \f$\log(1 - F(b))\f$ in \f$(m, \sigma)\f$.
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param b Observation point \f$b\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   */
  template <int K>
  LAPLACE_HD sym_tensor<2, K> log_ccdf_dk(double b) const {
    static_assert(K >= 1 && K <= 6, "K must be 1..6");
    const double w = b - m;
    if (w == distrib_infinity || w == -distrib_infinity) return sym_tensor<2, K>{};
    double g[K + 1], P[K + 1], h;
    detail_log_weibull::exponent_derivs<K>(sigma, w, g, P, h);
    const double T = math::exp(h);
    double f[K + 1];
    for (int k = 0; k <= K; ++k) f[k] = -T;
    return detail_log_weibull::all_components<0, K>(f, sigma, g);
  }
  /**
   * \name Derivatives of the log-CDF
   * Parameter derivatives \f$\frac{\partial^K}{\partial\theta^K} \log F(b)\f$ for orders \f$K = 1 \dots 6\f$.
   * @{
   */
  /// First-order partial derivatives of \f$\log F\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 1> log_cdf_d1(double b) const { return log_cdf_dk<1>(b); }
  /// Second-order partial derivatives of \f$\log F\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 2> log_cdf_d2(double b) const { return log_cdf_dk<2>(b); }
  /// Third-order partial derivatives of \f$\log F\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 3> log_cdf_d3(double b) const { return log_cdf_dk<3>(b); }
  /// Fourth-order partial derivatives of \f$\log F\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 4> log_cdf_d4(double b) const { return log_cdf_dk<4>(b); }
  /// Fifth-order partial derivatives of \f$\log F\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 5> log_cdf_d5(double b) const { return log_cdf_dk<5>(b); }
  /// Sixth-order partial derivatives of \f$\log F\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 6> log_cdf_d6(double b) const { return log_cdf_dk<6>(b); }
  /** @} */
  /**
   * \name Derivatives of the log-CCDF
   * Parameter derivatives \f$\frac{\partial^K}{\partial\theta^K} \log(1 - F(b))\f$ for orders \f$K = 1 \dots 6\f$.
   * @{
   */
  /// First-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 1> log_ccdf_d1(double b) const { return log_ccdf_dk<1>(b); }
  /// Second-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 2> log_ccdf_d2(double b) const { return log_ccdf_dk<2>(b); }
  /// Third-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 3> log_ccdf_d3(double b) const { return log_ccdf_dk<3>(b); }
  /// Fourth-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 4> log_ccdf_d4(double b) const { return log_ccdf_dk<4>(b); }
  /// Fifth-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 5> log_ccdf_d5(double b) const { return log_ccdf_dk<5>(b); }
  /// Sixth-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \sigma)\f$.
  LAPLACE_HD sym_tensor<2, 6> log_ccdf_d6(double b) const { return log_ccdf_dk<6>(b); }
  /** @} */
  /**
   * \ingroup distrib_log_weibull
   * \brief Evaluates the quantile function \f$F^{-1}(p) = m + (\log(-\log(1 - p)) - \phi(1/\sigma))/\sigma\f$.
   * \param p Probability \f$p \in (0, 1)\f$.
   * \return Quantile value \f$b\f$, or \f$-\infty\f$ for \f$p \le 0\f$ and \f$+\infty\f$ for \f$p \ge 1\f$.
   */
  LAPLACE_HD double quantile(double p) const {
    if (p <= 0.0) return -distrib_infinity;
    if (p >= 1.0) return distrib_infinity;
    return m + (math::log(-Kokkos::log1p(-p)) - detail_weibull::phi_value(1.0 / sigma)) / sigma;
  }

  /// \ingroup distrib_log_weibull
  /// \brief Lower bound of support (\f$-\infty\f$).
  LAPLACE_HD double support_lower() const { return -distrib_infinity; }
  /// \ingroup distrib_log_weibull
  /// \brief Upper bound of support (\f$+\infty\f$).
  LAPLACE_HD double support_upper() const { return distrib_infinity; }
  /// \ingroup distrib_log_weibull
  /// \brief Central location (\f$m\f$).
  LAPLACE_HD double center() const { return m; }
  /// \ingroup distrib_log_weibull
  /// \brief Typical spread (\f$\sqrt{\pi^2 / 6} / \sigma\f$).
  LAPLACE_HD double scale() const { return Kokkos::sqrt(detail_weibull::pi2_over_6) / sigma; }
  /**
   * \ingroup distrib_log_weibull
   * \brief Mean \f$m - (\gamma + \phi(1/\sigma))/\sigma\f$ and variance \f$\pi^2/(6\sigma^2)\f$ of the law.
   * \return The two moments.
   */
  LAPLACE_HD distrib_mean_variance mean_and_variance() const {
    return {m - (detail_weibull::euler_gamma + detail_weibull::phi_value(1.0 / sigma)) / sigma,
            detail_weibull::pi2_over_6 / (sigma * sigma)};
  }
  /// Derivatives of mean_and_variance() in the parameters \f$(m, \sigma)\f$, in their order.
  LAPLACE_HD distrib_mean_variance_d1<2> mean_and_variance_d1() const {
    double phi_d[2], P_d[2];
    detail_weibull::sigma_derivs<1>(sigma, phi_d, P_d);
    const double s2 = sigma * sigma;
    return {{1.0, (detail_weibull::euler_gamma + phi_d[0]) / s2 - phi_d[1] / sigma},
            {0.0, -2.0 * detail_weibull::pi2_over_6 / (s2 * sigma)}};
  }
  /// \ingroup distrib_log_weibull
  /// \brief Kinks in parameter \f$\theta_j\f$ for observation \f$b\f$ (none).
  LAPLACE_HD distrib_kinks param_kinks(int, double) const { return {}; }
  /// \ingroup distrib_log_weibull
  /// \brief Kinks in observation \f$b\f$ (none).
  LAPLACE_HD distrib_kinks y_kinks() const { return {}; }
  /**
   * \ingroup distrib_log_weibull
   * \brief Starting value from a sample summary: moment estimate \f$\sigma = \sqrt{\pi^2 / (6 v)}\f$ from `s.variance` (or 1 if non-positive or non-finite) and \f$m = \bar{b} + (\gamma + \phi(1/\sigma))/\sigma\f$, kept strictly inside the open domain.
   * \param s Sample summary computed by summarize_sample().
   * \return A \c log_weibull_distrib with parameters strictly inside their open domains.
   * \see distrib_start_value(), distrib_sample_summary, start_inside(), distrib_start
   */
  log_weibull_distrib start_value(const distrib_sample_summary& s) const {
    const double raw_sigma =
        (std::isfinite(s.variance) && s.variance > 0.0) ? Kokkos::sqrt(detail_weibull::pi2_over_6 / s.variance) : 1.0;
    const double sig = start_inside(raw_sigma, params[1]);
    const double loc =
        start_inside(s.mean + (detail_weibull::euler_gamma + detail_weibull::phi_value(1.0 / sig)) / sig, params[0]);
    return {loc, sig};
  }
};

/// \cond LAPLACE_WEAK_CONVEXITY_SPECIALIZATIONS
template <>
struct distrib_weak_convexity_reading<log_weibull_distrib> {
  template <class T = log_weibull_distrib>
  LAPLACE_HD static double value(const T&) { return 0.0; }
};
/// \endcond

}  // namespace laplace::distrib
