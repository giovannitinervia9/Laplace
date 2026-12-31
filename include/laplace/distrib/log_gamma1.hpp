// log_gamma1_distrib (laplace::distrib): the law of b = log(u) where u is gamma
// of mean exp(m) and dispersion phi > 0 (shape s = 1/phi, w = b - m):
//
//   l(m, phi; b) = s G(w) + H(phi),
//   G(w)   = -(e^w - 1 - w),
//   H(phi) = (1/2) log(s / (2 pi)) - delta(s),  s = 1/phi,
//
// with delta Stirling's error (laplace::math::stirling_error). Near w = 0 the
// shape term G(w) is written as -w^2 (exprel(w) - exprel'(w)) so that it does
// not cancel; its first derivative is -(e^w - 1) and every higher derivative is
// -e^w. H(phi) and its derivatives are read from gamma1_distrib{1, phi} at y = 1.
//
// Mixed derivatives d^(J+K) l / db^J dm^A dphi^q (A = K - q, position q in the
// packed tensor) are (-1)^A s^(q) G^(J+A)(w) plus H^(q)(phi) when J + A = 0.
//
// Expected information: I_mm = s, I_mphi = 0, and I_phiphi is that of
// gamma1_distrib{1, phi}; its derivatives in (m, phi) are d^K s / dphi^K in the
// (m, m) pair and gamma1's in the (phi, phi) pair.
//
// F(b) = P(s, s c) with c = e^w. Above limit_log_ratio (-27 log 2) the log-CDF,
// log-CCDF and their derivatives use log_gamma_p, log_gamma_q and
// detail_gamma_cdf::compose_ratio_dk with gc[n] = (-1)^n c. At or below
// limit_log_ratio, where e^w may underflow, log F has the limit form
// L(a, w) = a (w + log a) - lgamma(a + 1) - c a^2 / (a + 1) (written through
// Stirling's error for a >= 1 to avoid cancellation), differentiated in (m, a)
// and composed with a(phi) = 1/phi by Faa di Bruno's formula; log(1 - F) and
// its derivatives are carried from those of log F by Leibniz's rule.
//
// Mean and variance of b: E[b] = m - 1/(2 s) + delta'(s) and
// Var(b) = 1/s + 1/(2 s^2) + delta''(s).
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/detail/gamma_cdf.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/exprel.hpp>
#include <laplace/math/faa_di_bruno.hpp>
#include <laplace/math/incomplete_gamma.hpp>
#include <laplace/math/incomplete_inverse.hpp>
#include <laplace/math/polygamma.hpp>
#include <laplace/math/special.hpp>
#include <laplace/math/stirling.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib {

namespace detail_log_gamma1 {

// log F of the gamma law at the ratio c = e^w below this has its limit form; -27 log 2
inline constexpr double limit_log_ratio = -18.714973875118524;

// H(phi) = (1/2) log(s / (2 pi)) - delta(s) and its derivative of order N: the terms of gamma1 without u, at u = mean = 1
template <int N>
LAPLACE_HD double free_term(double phi) {
  const gamma1_distrib one{1.0, phi};
  if constexpr (N == 0) return one.logpdf(1.0);
  else return one.template logpdf_dk<N>(1.0)[N];
}

// G(w) = -(e^w - 1 - w) and its derivatives: k = 1 gives -(e^w - 1), k >= 2 gives -e^w
LAPLACE_HD double shape_term(int k, double w) {
  if (k >= 2) return -math::exp(w);
  if (k == 1) return -Kokkos::expm1(w);
  if (Kokkos::fabs(w) <= 1.0) return -(w * w) * (math::exprel(w) - math::exprel_d1(w));
  return -(Kokkos::expm1(w) - w);
}

// Binomial coefficient C(n, k) as a double (n <= 6)
LAPLACE_HD_FORCEINLINE constexpr double binom(int n, int k) {
  if (k < 0 || k > n) return 0.0;
  double r = 1.0;
  for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
  return r;
}

// L[r][q] = d^(r+q) log F / dm^r dphi^q for r + q <= K, in the limit form
template <int K>
LAPLACE_HD void limit_log_cdf(double w, double phi, double (*L)[7]) {
  using detail_gamma1::fact;
  const double a = 1.0 / phi;
  const double c = math::exp(w);
  const double ap1 = a + 1.0;
  double g[7] = {};
  if constexpr (K >= 1) {
    detail_gamma1::reciprocal_derivs<K>(a, g);
  }
  double dl[7] = {};
  if constexpr (K >= 1) {
    if (a >= 1.0) detail_gamma1::stirling_upto<K>(a, dl);
  }
  for (int r = 0; r <= K; ++r) {
    const int max_i = K - r;
    double f[7] = {};
    const double sign_r = (r % 2 == 0) ? 1.0 : -1.0;
    if (r == 0) {
      if (a >= 1.0) {
        f[0] = a * (1.0 + w) + free_term<0>(phi) - math::log(a) - c * a * a / ap1;
        if (max_i >= 1) f[1] = 1.0 + w - 0.5 / a - dl[1] - c * a * (a + 2.0) / (ap1 * ap1);
        double ap = a;
        double ap1p = ap1 * ap1;
        for (int i = 2; i <= max_i; ++i) {
          ap *= a;
          ap1p *= ap1;
          const double s_i = (i % 2 == 0) ? 1.0 : -1.0;
          const double s_im1 = -s_i;
          f[i] = -0.5 * s_im1 * fact(i - 1) / ap - dl[i] - c * s_i * fact(i) / ap1p;
        }
      } else {
        f[0] = a * (w + math::log(a)) - math::lgamma(ap1) - c * a * a / ap1;
        if (max_i >= 1) f[1] = w + 1.0 + (math::log(a) - math::polygamma(0, ap1)) - c * a * (a + 2.0) / (ap1 * ap1);
        double ap = 1.0;
        double ap1p = ap1 * ap1;
        for (int i = 2; i <= max_i; ++i) {
          ap *= a;
          ap1p *= ap1;
          const double s_i = (i % 2 == 0) ? 1.0 : -1.0;
          f[i] = s_i * fact(i - 2) / ap - math::polygamma(i - 1, ap1) - c * s_i * fact(i) / ap1p;
        }
      }
    } else {
      f[0] = -(r == 1 ? a : 0.0) - sign_r * c * a * a / ap1;
      if (max_i >= 1) f[1] = -(r == 1 ? 1.0 : 0.0) - sign_r * c * a * (a + 2.0) / (ap1 * ap1);
      double ap1p = ap1 * ap1;
      for (int i = 2; i <= max_i; ++i) {
        ap1p *= ap1;
        const double s_i = (i % 2 == 0) ? 1.0 : -1.0;
        f[i] = -sign_r * c * s_i * fact(i) / ap1p;
      }
    }
    L[r][0] = f[0];
    if constexpr (K >= 1) {
      if (max_i >= 1) L[r][1] = math::detail_faa::compose<1>(f, g);
    }
    if constexpr (K >= 2) {
      if (max_i >= 2) L[r][2] = math::detail_faa::compose<2>(f, g);
    }
    if constexpr (K >= 3) {
      if (max_i >= 3) L[r][3] = math::detail_faa::compose<3>(f, g);
    }
    if constexpr (K >= 4) {
      if (max_i >= 4) L[r][4] = math::detail_faa::compose<4>(f, g);
    }
    if constexpr (K >= 5) {
      if (max_i >= 5) L[r][5] = math::detail_faa::compose<5>(f, g);
    }
    if constexpr (K >= 6) {
      if (max_i >= 6) L[r][6] = math::detail_faa::compose<6>(f, g);
    }
  }
}

// U[r][q] = the same derivatives of log(1 - F), from those of log F
template <int K>
LAPLACE_HD void complement_log(const double (*L)[7], double (*U)[7]) {
  const double t = 1.0 / Kokkos::expm1(-L[0][0]);  // F / (1 - F)
  if (t == 0.0) {
    for (int i = 0; i <= K; ++i)
      for (int j = 0; j <= K - i; ++j) U[i][j] = 0.0;
    return;
  }
  double R[7][7] = {};
  double V[7][7] = {};
  R[0][0] = 1.0;
  V[0][0] = 1.0;
  U[0][0] = detail_generic::log1mexp(L[0][0]);
  for (int ord = 1; ord <= K; ++ord) {
    for (int i = 0; i <= ord; ++i) {
      const int j = ord - i;
      double r_acc = 0.0;
      if (i > 0) {
        for (int p = 0; p <= i - 1; ++p)
          for (int q = 0; q <= j; ++q) r_acc += binom(i - 1, p) * binom(j, q) * R[p][q] * L[i - p][j - q];
      } else {
        for (int q = 0; q <= j - 1; ++q) r_acc += binom(j - 1, q) * R[0][q] * L[0][j - q];
      }
      R[i][j] = r_acc;
      V[i][j] = -t * r_acc;
      double u_sub = 0.0;
      if (i > 0) {
        for (int p = 0; p <= i - 1; ++p)
          for (int q = 0; q <= j; ++q) {
            if (p == 0 && q == 0) continue;
            u_sub += binom(i - 1, p) * binom(j, q) * V[p][q] * U[i - p][j - q];
          }
      } else {
        for (int q = 1; q <= j - 1; ++q) u_sub += binom(j - 1, q) * V[0][q] * U[0][j - q];
      }
      U[i][j] = V[i][j] - u_sub;
    }
  }
}

}  // namespace detail_log_gamma1

/**
 * \ingroup distrib_log_gamma1
 * \brief Univariate log-gamma distribution: the law of \f$b = \log u\f$ where \f$u\f$ is gamma with mean \f$e^m\f$ and dispersion \f$\phi > 0\f$.
 *
 * Implements the continuous density \f$\ell(m, \phi; b) = s G(b - m) + H(\phi)\f$ with shape
 * \f$s = 1/\phi\f$, \f$G(w) = -(e^w - 1 - w)\f$ and \f$H(\phi) = \frac{1}{2}\log(s/(2\pi)) - \delta(s)\f$,
 * its mixed observation and parameter derivatives to order 6, expected Fisher information,
 * cumulative distribution functions and their derivatives to order 6, and quantile function.
 * \see distrib_log_gamma1, distrib_gamma1, distrib_core, stirling, incomplete_gamma
 */
struct log_gamma1_distrib {
  /// Log-mean parameter \f$m \in (-\infty, \infty)\f$ (mean of \f$e^b\f$ is \f$e^m\f$).
  double m;
  /// Dispersion parameter \f$\phi \in (0, \infty)\f$ (shape \f$s = 1/\phi\f$).
  double phi;

  /// Distribution kind (\c distrib_kind::continuous).
  static constexpr distrib_kind kind = distrib_kind::continuous;
  /// Number of natural parameters (2).
  static constexpr int n_params = 2;
  /**
   * \ingroup distrib_log_gamma1
   * \brief Differentiability order of the log-density in the observation \f$b\f$ (\c infinitely_smooth).
   */
  static constexpr int y_regularity = infinitely_smooth;
  /// Descriptors of \c m and \c phi.
  static constexpr distrib_param_info params[2] = {
      {"m", -distrib_infinity, distrib_infinity, false, infinitely_smooth, false, infinitely_smooth},
      {"phi", 0.0, distrib_infinity, false, infinitely_smooth, false, infinitely_smooth}};

  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates the log-density \f$\log f(b; m, \phi)\f$.
   * \param b Observation point \f$b \in (-\infty, \infty)\f$.
   * \return Log-density value, or \f$-\infty\f$ when \f$b - m = \pm\infty\f$.
   */
  LAPLACE_HD double logpdf(double b) const {
    const double w = b - m;
    if (w == distrib_infinity || w == -distrib_infinity) return -distrib_infinity;
    const double s = 1.0 / phi;
    return s * detail_log_gamma1::shape_term(0, w) + detail_log_gamma1::free_term<0>(phi);
  }

  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates mixed partial derivatives of \f$\log f(b; m, \phi)\f$ with \f$J\f$ derivatives in \f$b\f$ and order \f$K\f$ in parameters.
   *
   * Evaluates \f$\frac{\partial^{J+K}}{\partial b^J \partial\theta^K} \log f(b; m, \phi)\f$ as a symmetric tensor of order \f$K\f$ in \f$(m, \phi)\f$.
   * For \f$J = K = 0\f$, returns the log-density value.
   *
   * \tparam J Derivative order with respect to observation \f$b\f$ (\f$J \ge 0\f$, \f$J + K \le 6\f$).
   * \tparam K Derivative order with respect to parameters \f$(m, \phi)\f$ (\f$K \ge 0\f$, \f$J + K \le 6\f$).
   * \param b Observation point \f$b \in (-\infty, \infty)\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   * \see distrib_log_gamma1, logpdf(), logpdf_dk()
   */
  template <int J, int K>
  LAPLACE_HD sym_tensor<2, K> logpdf_dy_dk(double b) const {
    sym_tensor<2, K> t;
    if constexpr (J == 0 && K == 0) {
      t[0] = logpdf(b);
      return t;
    } else {
      const double s = 1.0 / phi;
      const double w = b - m;
      double g[K + 1];
      if constexpr (K >= 1) detail_gamma1::reciprocal_derivs<K>(s, g);
      g[0] = s;
      for (int q = 0; q <= K; ++q) {
        const int A = K - q;
        const double sign = (A % 2 == 0) ? 1.0 : -1.0;
        double v = sign * g[q] * detail_log_gamma1::shape_term(J + A, w);
        if constexpr (J == 0) {
          if (q == K) v += detail_log_gamma1::free_term<K>(phi);
        }
        t[q] = v;
      }
      return t;
    }
  }

  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates partial derivatives of order \f$K\f$ of \f$\log f(b; m, \phi)\f$ in parameters \f$(m, \phi)\f$.
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param b Observation point \f$b\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   */
  template <int K>
  LAPLACE_HD sym_tensor<2, K> logpdf_dk(double b) const { return logpdf_dy_dk<0, K>(b); }
  /**
   * \name Derivatives of the log-density
   * Parameter derivatives \f$\frac{\partial^K}{\partial\theta^K} \log f(b; m, \phi)\f$ for orders \f$K = 1 \dots 6\f$.
   * @{
   */
  /// First-order partial derivatives of \f$\log f\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 1> logpdf_d1(double b) const { return logpdf_dk<1>(b); }
  /// Second-order partial derivatives of \f$\log f\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 2> logpdf_d2(double b) const { return logpdf_dk<2>(b); }
  /// Third-order partial derivatives of \f$\log f\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 3> logpdf_d3(double b) const { return logpdf_dk<3>(b); }
  /// Fourth-order partial derivatives of \f$\log f\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 4> logpdf_d4(double b) const { return logpdf_dk<4>(b); }
  /// Fifth-order partial derivatives of \f$\log f\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 5> logpdf_d5(double b) const { return logpdf_dk<5>(b); }
  /// Sixth-order partial derivatives of \f$\log f\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 6> logpdf_d6(double b) const { return logpdf_dk<6>(b); }
  /** @} */

  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates the expected Fisher information matrix \f$I(m, \phi)\f$.
   * \return Symmetric tensor \c sym_tensor<2, 2> with \f$I_{mm} = 1/\phi\f$ at index 0 and \f$I_{\phi\phi}\f$ at index 2.
   */
  LAPLACE_HD sym_tensor<2, 2> expected_info() const {
    sym_tensor<2, 2> t;
    t[0] = 1.0 / phi;
    t[1] = 0.0;
    t[2] = gamma1_distrib{1.0, phi}.expected_info()[2];
    return t;
  }
  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates partial derivatives of order \f$K\f$ of the expected Fisher information in \f$(m, \phi)\f$.
   * \tparam K Derivative order (\f$1 \le K \le 4\f$).
   * \return Container \c expected_info_tensor<2, K> of information derivatives.
   */
  template <int K>
  LAPLACE_HD expected_info_tensor<2, K> expected_info_dk() const {
    const double s = 1.0 / phi;
    double g[K + 1];
    detail_gamma1::reciprocal_derivs<K>(s, g);
    expected_info_tensor<2, K> t;
    t.pair[0][K] = g[K];
    t.pair[2] = gamma1_distrib{1.0, phi}.expected_info_dk<K>().pair[2];
    return t;
  }
  /**
   * \name Derivatives of the expected Fisher information
   * Parameter derivatives \f$\frac{\partial^K}{\partial\theta^K} I_{ab}(m, \phi)\f$ for orders \f$K = 1 \dots 4\f$.
   * @{
   */
  /// First-order derivatives of the expected Fisher information in \f$(m, \phi)\f$.
  LAPLACE_HD expected_info_tensor<2, 1> expected_info_d1() const { return expected_info_dk<1>(); }
  /// Second-order derivatives of the expected Fisher information in \f$(m, \phi)\f$.
  LAPLACE_HD expected_info_tensor<2, 2> expected_info_d2() const { return expected_info_dk<2>(); }
  /// Third-order derivatives of the expected Fisher information in \f$(m, \phi)\f$.
  LAPLACE_HD expected_info_tensor<2, 3> expected_info_d3() const { return expected_info_dk<3>(); }
  /// Fourth-order derivatives of the expected Fisher information in \f$(m, \phi)\f$.
  LAPLACE_HD expected_info_tensor<2, 4> expected_info_d4() const { return expected_info_dk<4>(); }
  /** @} */

  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates the logarithm of the cumulative distribution function, \f$\log F(b) = \log P(s, s e^{b - m})\f$.
   * \param b Observation point \f$b\f$.
   * \return Log-probability \f$\log F(b)\f$.
   * \see distrib_log_gamma1, cdf(), log_cdf_dk()
   */
  LAPLACE_HD double log_cdf(double b) const {
    const double w = b - m;
    if (w == distrib_infinity) return 0.0;
    if (w == -distrib_infinity) return -distrib_infinity;
    if (w > detail_log_gamma1::limit_log_ratio) {
      const double s = 1.0 / phi;
      return math::log_gamma_p(s, s * math::exp(w));
    }
    double L[7][7] = {};
    detail_log_gamma1::limit_log_cdf<0>(w, phi, L);
    return L[0][0];
  }
  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates the logarithm of the complementary cumulative distribution function, \f$\log(1 - F(b))\f$.
   * \param b Observation point \f$b\f$.
   * \return Log-probability \f$\log(1 - F(b))\f$.
   * \see distrib_log_gamma1, ccdf(), log_ccdf_dk()
   */
  LAPLACE_HD double log_ccdf(double b) const {
    const double w = b - m;
    if (w == distrib_infinity) return -distrib_infinity;
    if (w == -distrib_infinity) return 0.0;
    if (w > detail_log_gamma1::limit_log_ratio) {
      const double s = 1.0 / phi, x = s * math::exp(w);
      const double log_f = math::log_gamma_p(s, x);
      return log_f < detail_generic::log_half ? detail_generic::log1mexp(log_f) : math::log_gamma_q(s, x);
    }
    double L[7][7] = {}, U[7][7] = {};
    detail_log_gamma1::limit_log_cdf<0>(w, phi, L);
    detail_log_gamma1::complement_log<0>(L, U);
    return U[0][0];
  }
  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates the cumulative distribution function \f$F(b)\f$.
   * \param b Observation point \f$b\f$.
   * \return Probability \f$\mathbb{P}(B \le b)\f$.
   * \see distrib_log_gamma1, ccdf(), log_cdf(), quantile()
   */
  LAPLACE_HD double cdf(double b) const { return math::exp(log_cdf(b)); }
  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates the complementary cumulative distribution function \f$1 - F(b)\f$.
   * \param b Observation point \f$b\f$.
   * \return Probability \f$\mathbb{P}(B > b)\f$.
   * \see distrib_log_gamma1, cdf(), log_ccdf()
   */
  LAPLACE_HD double ccdf(double b) const { return math::exp(log_ccdf(b)); }
  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates partial derivatives of order \f$K\f$ of \f$\log F(b)\f$ in \f$(m, \phi)\f$.
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param b Observation point \f$b\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   */
  template <int K>
  LAPLACE_HD sym_tensor<2, K> log_cdf_dk(double b) const {
    const double w = b - m;
    if (w == distrib_infinity || w == -distrib_infinity) return sym_tensor<2, K>{};
    if (w > detail_log_gamma1::limit_log_ratio) {
      const double s = 1.0 / phi, c = math::exp(w);
      double ga[7], gc[7];
      detail_gamma1::reciprocal_derivs<K>(s, ga);
      for (int n = 1; n <= K; ++n) gc[n] = (n % 2 == 0) ? c : -c;
      return detail_gamma_cdf::compose_ratio_dk<K>(true, s, c, ga, gc);
    }
    double L[7][7] = {};
    detail_log_gamma1::limit_log_cdf<K>(w, phi, L);
    sym_tensor<2, K> t;
    for (int q = 0; q <= K; ++q) t[q] = L[K - q][q];
    return t;
  }
  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates partial derivatives of order \f$K\f$ of \f$\log(1 - F(b))\f$ in \f$(m, \phi)\f$.
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param b Observation point \f$b\f$.
   * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives.
   */
  template <int K>
  LAPLACE_HD sym_tensor<2, K> log_ccdf_dk(double b) const {
    const double w = b - m;
    if (w == distrib_infinity || w == -distrib_infinity) return sym_tensor<2, K>{};
    if (w > detail_log_gamma1::limit_log_ratio) {
      const double s = 1.0 / phi, c = math::exp(w);
      double ga[7], gc[7];
      detail_gamma1::reciprocal_derivs<K>(s, ga);
      for (int n = 1; n <= K; ++n) gc[n] = (n % 2 == 0) ? c : -c;
      return detail_gamma_cdf::compose_ratio_dk<K>(false, s, c, ga, gc);
    }
    double L[7][7] = {}, U[7][7] = {};
    detail_log_gamma1::limit_log_cdf<K>(w, phi, L);
    detail_log_gamma1::complement_log<K>(L, U);
    sym_tensor<2, K> t;
    for (int q = 0; q <= K; ++q) t[q] = U[K - q][q];
    return t;
  }
  /**
   * \name Derivatives of the log-CDF
   * Parameter derivatives \f$\frac{\partial^K}{\partial\theta^K} \log F(b)\f$ for orders \f$K = 1 \dots 6\f$.
   * @{
   */
  /// First-order partial derivatives of \f$\log F\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 1> log_cdf_d1(double b) const { return log_cdf_dk<1>(b); }
  /// Second-order partial derivatives of \f$\log F\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 2> log_cdf_d2(double b) const { return log_cdf_dk<2>(b); }
  /// Third-order partial derivatives of \f$\log F\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 3> log_cdf_d3(double b) const { return log_cdf_dk<3>(b); }
  /// Fourth-order partial derivatives of \f$\log F\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 4> log_cdf_d4(double b) const { return log_cdf_dk<4>(b); }
  /// Fifth-order partial derivatives of \f$\log F\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 5> log_cdf_d5(double b) const { return log_cdf_dk<5>(b); }
  /// Sixth-order partial derivatives of \f$\log F\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 6> log_cdf_d6(double b) const { return log_cdf_dk<6>(b); }
  /** @} */
  /**
   * \name Derivatives of the log-CCDF
   * Parameter derivatives \f$\frac{\partial^K}{\partial\theta^K} \log(1 - F(b))\f$ for orders \f$K = 1 \dots 6\f$.
   * @{
   */
  /// First-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 1> log_ccdf_d1(double b) const { return log_ccdf_dk<1>(b); }
  /// Second-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 2> log_ccdf_d2(double b) const { return log_ccdf_dk<2>(b); }
  /// Third-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 3> log_ccdf_d3(double b) const { return log_ccdf_dk<3>(b); }
  /// Fourth-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 4> log_ccdf_d4(double b) const { return log_ccdf_dk<4>(b); }
  /// Fifth-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 5> log_ccdf_d5(double b) const { return log_ccdf_dk<5>(b); }
  /// Sixth-order partial derivatives of \f$\log(1 - F)\f$ in \f$(m, \phi)\f$.
  LAPLACE_HD sym_tensor<2, 6> log_ccdf_d6(double b) const { return log_ccdf_dk<6>(b); }
  /** @} */
  /**
   * \ingroup distrib_log_gamma1
   * \brief Evaluates the quantile function \f$F^{-1}(p) = m + \log(\phi\, P^{-1}(1/\phi, p))\f$.
   * \param p Probability \f$p \in (0, 1)\f$.
   * \return Quantile value \f$b\f$, or \f$-\infty\f$ for \f$p \le 0\f$ and \f$+\infty\f$ for \f$p \ge 1\f$.
   */
  LAPLACE_HD double quantile(double p) const {
    if (p <= 0.0) return -distrib_infinity;
    if (p >= 1.0) return distrib_infinity;
    const double a = 1.0 / phi;
    const double log_p = math::log(p);
    const double w0 = a < 1.0 ? (log_p + math::lgamma(a + 1.0)) / a - math::log(a)
                              : (log_p - detail_log_gamma1::free_term<0>(phi) + math::log(a)) / a - 1.0;
    if (w0 <= detail_log_gamma1::limit_log_ratio) return m + w0 + math::exp(w0) * a / (a + 1.0);
    return m + math::log(phi * math::gamma_p_inv(a, p));
  }

  /// \ingroup distrib_log_gamma1
  /// \brief Lower bound of support (\f$-\infty\f$).
  LAPLACE_HD double support_lower() const { return -distrib_infinity; }
  /// \ingroup distrib_log_gamma1
  /// \brief Upper bound of support (\f$+\infty\f$).
  LAPLACE_HD double support_upper() const { return distrib_infinity; }
  /// \ingroup distrib_log_gamma1
  /// \brief Central location (\f$m\f$).
  LAPLACE_HD double center() const { return m; }
  /// \ingroup distrib_log_gamma1
  /// \brief Typical spread (\f$\sqrt{\psi'(1/\phi)}\f$).
  LAPLACE_HD double scale() const { return Kokkos::sqrt(math::trigamma(1.0 / phi)); }
  /**
   * \ingroup distrib_log_gamma1
   * \brief Mean \f$m - \frac{1}{2s} + \delta'(s)\f$ and variance \f$\frac{1}{s} + \frac{1}{2s^2} + \delta''(s)\f$ of the law, with \f$s = 1/\phi\f$.
   * \return The two moments.
   */
  LAPLACE_HD distrib_mean_variance mean_and_variance() const {
    const double s = 1.0 / phi;
    return {m - 0.5 / s + math::stirling_error_d1(s), 1.0 / s + 0.5 / (s * s) + math::stirling_error_d2(s)};
  }
  /// Derivatives of mean_and_variance() in the parameters \f$(m, \phi)\f$, in their order.
  LAPLACE_HD distrib_mean_variance_d1<2> mean_and_variance_d1() const {
    const double s = 1.0 / phi, s2 = s * s;
    return {{1.0, -s2 * (0.5 / s2 + math::stirling_error_d2(s))},
            {0.0, -s2 * (-1.0 / s2 - 1.0 / (s2 * s) + math::stirling_error_d3(s))}};
  }
  /// \ingroup distrib_log_gamma1
  /// \brief Kinks in parameter \f$\theta_j\f$ for observation \f$b\f$ (none).
  LAPLACE_HD distrib_kinks param_kinks(int, double) const { return {}; }
  /// \ingroup distrib_log_gamma1
  /// \brief Kinks in observation \f$b\f$ (none).
  LAPLACE_HD distrib_kinks y_kinks() const { return {}; }
  /**
   * \ingroup distrib_log_gamma1
   * \brief Starting value from a sample summary: moment estimate \f$\phi = 2 v / (\sqrt{1 + 2 v} + 1)\f$ from `s.variance` and \f$m = \bar{b} + \frac{1}{2a} - \delta'(a)\f$ with \f$a = 1/\phi\f$, kept strictly inside the open domain.
   * \param s Sample summary computed by summarize_sample().
   * \return A \c log_gamma1_distrib with parameters strictly inside their open domains.
   * \see distrib_start_value(), distrib_sample_summary, start_inside(), distrib_start
   */
  log_gamma1_distrib start_value(const distrib_sample_summary& s) const {
    const double v = s.variance;
    const double p = start_inside(2.0 * v / (Kokkos::sqrt(1.0 + 2.0 * v) + 1.0), params[1]);
    const double a = 1.0 / p;
    return {start_inside(s.mean + 0.5 / a - math::stirling_error_d1(a), params[0]), p};
  }
};

}  // namespace laplace::distrib
