// Tail of one standardized component of the multivariate power exponential law.
//
// Y has dimension d, location mu, scale matrix Sigma and shape beta, with log-density -1/2 delta^beta
// plus a constant, delta = (y - mu)' Sigma^-1 (y - mu). The component T = (Y_j - mu_j) / sqrt(Sigma_jj) has a law
// that depends on d and beta only. T = r u, with r^2 = delta, W = r^(2 beta) / 2 ~ Gamma(a, 1), a = d / (2 beta), and
// u a coordinate of a uniform direction, u^2 ~ Beta(1/2, (d - 1)/2), independent of r. For t > 0, w0 = t^(2 beta) / 2,
//
//   P(T > t) = 1/2 int_{w0}^inf g(w) I_{1 - (w0/w)^(1/beta)}((d - 1)/2, 1/2) dw,
//
// g the density of W and I the regularized incomplete beta function. With m = max(w0, a), where w g(w) has its maximum
// over w >= w0, and w = m e^s,
//
//   w g(w) = m g(m) exp(a s - m (e^s - 1)),   1 - (w0/w)^(1/beta) = 1 - exp(-(s + L)/beta),   L = log(m / w0),
//
// so the integral over s >= -L is of order one or a power of m, and log(m g(m)) is added outside it.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/incomplete_beta.hpp>
#include <laplace/math/incomplete_gamma.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/math/quadrature.hpp>

namespace laplace::distrib {

/**
 * \ingroup distrib_mvpowerexp1
 * \brief Log-probability that one standardized component of a multivariate power exponential law exceeds \f$t\f$.
 *
 * For \f$Y \sim \mathrm{PE}_d(\mu, \Sigma, \beta)\f$ and any component \f$j\f$, gives
 * \f$\log P\{(Y_j - \mu_j)/\sqrt{\Sigma_{jj}} > t\}\f$, which depends on \f$d\f$ and \f$\beta\f$ only. The law of the component
 * is symmetric about 0, so the lower tail at \f$-t\f$ is the same number.
 *
 * \param t Standardized value.
 * \param d Dimension of the law, at least 1.
 * \param beta Shape \f$\beta > 0\f$.
 * \return The logarithm of the probability; NaN for a NaN \p t, for \p d below 1 or \p beta outside \f$(0, \infty)\f$.
 */
LAPLACE_HD double mvpowerexp_marginal_log_ccdf(double t, int d, double beta) {
  constexpr double log_half = -0.69314718055994530942;
  if (t != t || d < 1 || !(beta > 0.0) || !(beta < 1.7976931348623157e308)) return math::detail::quiet_nan();
  if (t < 0.0) return Kokkos::log1p(-math::exp(mvpowerexp_marginal_log_ccdf(-t, d, beta)));
  if (beta == 1.0) return math::log_Phi(-t);
  const double a = 0.5 * d / beta;
  const double w0 = 0.5 * Kokkos::pow(t, 2.0 * beta);
  if (w0 == 0.0) return log_half;
  if (!(w0 < 1.7976931348623157e308)) return -Kokkos::Experimental::infinity_v<double>;
  if (d == 1) return log_half + math::log_gamma_q(a, w0);

  const double m = Kokkos::fmax(w0, a);
  const double L = m > w0 ? math::log(m / w0) : 0.0;
  const double p = 0.5 * (d - 1);
  const auto f = [&](double u) {  // u = s + L
    const double s = u - L;
    return math::exp(a * s - m * Kokkos::expm1(s)) * math::ibeta(p, 0.5, -Kokkos::expm1(-u / beta));
  };
  // the integrand is cut where its exponent is below -K
  const double K = 50.0 + 5.0 * d;
  const double near = Kokkos::sqrt(3.0 * K / a);
  const double low = Kokkos::fmax(0.0, L - (near <= 1.0 ? near : 1.0 + K / a));
  double high = 2.0 * K / ((m - a) + Kokkos::sqrt((m - a) * (m - a) + 2.0 * K * m));
  for (int i = 0; i < 4; ++i) high = Kokkos::fmin(high, Kokkos::log1p((K + a * high) / m));
  const double area = math::quad::tanh_sinh_quad(f, low, L).value + math::quad::tanh_sinh_quad(f, L, L + high).value;
  // log(m g(m)) = log a + log(m^a e^-m / Gamma(a + 1))
  return log_half + math::log(a) + math::own::detail_igamma::log_prefactor(a, m) + math::log(area);
}

}  // namespace laplace::distrib
