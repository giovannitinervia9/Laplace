#pragma once

// The one-dimensional Gaussian-lasso integral continued to a negative variance
// (laplace::math), for the kinked Laplace criterion at a mode whose curvature
// along the held coordinate (the Schur complement S) is negative.
//
// For Sigma > 0, I(m, Sigma) = int N(b; m, Sigma) exp(-lambda |b|) db, and with
// S = 1/Sigma and the slacks a_+ = lambda - S m, a_- = lambda + S m,
//
//   I = sqrt(S / 2pi) exp(-S m^2 / 2) (J(a_+, S) + J(a_-, S)),
//   J(a, S) = int_0^inf exp(-a t - S t^2 / 2) dt
//           = sqrt(pi / (2S)) erfcx(a / sqrt(2S)).
//
// For Sigma < 0 (s = -S > 0) the integral over the line diverges; its basin
// form takes each half line up to the saddle a/s of the exponent:
//
//   J(a, S) = int_0^(a/s) exp(-a t + s t^2 / 2) dt = sqrt(2/s) Daw(x),
//   x = a / sqrt(2 s),
//   I = sqrt(s / 2pi) exp(s m^2 / 2) (J(a_+, S) + J(a_-, S))
//     = exp(s m^2 / 2) (Daw(x_+) + Daw(x_-)) / sqrt(pi).
//
// This I is the imaginary part of the analytic continuation of the Sigma > 0
// integral (erfcx(-i x) = exp(-x^2) + (2i / sqrt pi) Daw(x)), so it satisfies the
// same heat equation dI/dSigma = (1/2) d2I/dm2 and joins the Sigma > 0 branch
// with all its derivatives at S = 0 (the difference is of order
// exp(-a^2 / (2|S|))). Its "cumulants" are defined, as on the Sigma > 0 branch,
// by the derivatives of l = log I in m:
//
//   kappa_1 = m + Sigma l',  kappa_2 = Sigma + Sigma^2 l'',  kappa_r = Sigma^r l^(r)  (r >= 3),
//
// so that every formula of the kinked criterion written in the cumulants holds
// unchanged; kappa_2 is negative near a saddle and the kappas are not those of a
// law. With G(m) = Daw(x_+) + Daw(x_-), dx_+/dm = -dx_-/dm = sqrt(s/2), the ratios
// g_r = G^(r) / G = (s/2)^(r/2) (Daw^(r)(x_+) + (-1)^r Daw^(r)(x_-)) / G give the
// derivatives of log G by l_n = g_n - sum_{k=1}^{n-1} C(n-1, k-1) l_k g_(n-k),
// and l' = s m + (log G)', l'' = s + (log G)'', l^(r) = (log G)^(r) for r >= 3.
// Daw^(r) for r <= 6 come from math/dawson.hpp; Daw^(7) = -2x Daw^(6) - 12 Daw^(5)
// (from Daw' = 1 - 2x Daw).

#include <limits>
#include <numbers>

#include <laplace/core/config.hpp>
#include <laplace/math/dawson.hpp>
#include <laplace/math/elementary.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::math {

/**
 * \ingroup gaussian_laplace
 * \brief Cumulants up to order 7 of the one-dimensional Gaussian-lasso integral continued to a negative variance (the basin form), returning \f$\log I\f$.
 *
 * For \f$\Sigma < 0\f$, \f$s = -1/\Sigma\f$, and the slacks \f$a_\pm = \lambda \pm s m\f$,
 * \f$I = e^{s m^2/2} (\mathrm{Daw}(x_+) + \mathrm{Daw}(x_-))/\sqrt\pi\f$ with \f$x_\pm = a_\pm/\sqrt{2s}\f$ and
 * \f$\mathrm{Daw}\f$ Dawson's integral: each half line integrated up to the saddle \f$a_\pm / s\f$ of its
 * exponent. \f$I\f$ is the imaginary part of the analytic continuation of \f$\int N(b; m, \Sigma)
 * e^{-\lambda|b|}\,db\f$ from \f$\Sigma > 0\f$, so it satisfies the same heat equation; with \f$l = \log I\f$,
 * the outputs are the derivatives of \f$l\f$ in \f$m\f$ written as the cumulants of the \f$\Sigma > 0\f$ branch
 * (\f$\kappa_1 = m + \Sigma l'\f$, \f$\kappa_2 = \Sigma + \Sigma^2 l''\f$, \f$\kappa_r = \Sigma^r l^{(r)}\f$ for
 * \f$r \ge 3\f$), in the layout of gaussian_laplace_cumulants() at \f$k = 1\f$: `kap[0] = 0`,
 * `kap[r]` \f$= \kappa_r\f$. Near a saddle, \f$\kappa_2 < 0\f$ and the outputs are not the cumulants of a law.
 *
 * Against 26 mpmath references on gcc with 8 threads, the measured worst relative error is \f$5.59 \times
 * 10^{-15}\f$ on \f$\log I\f$ and at most \f$5.18 \times 10^{-15}\f$ of \f$\max(|\Sigma|^{r/2}, |\kappa_r|)\f$
 * across \f$r = 1, \dots, 7\f$.
 *
 * \param order Highest order, from `1` to `7`.
 * \param m Mean of the Gaussian.
 * \param sigma Its variance, negative and finite.
 * \param lam Rate \f$\lambda\f$, finite.
 * \param kap Output array of `order + 1` doubles.
 * \return \f$\log I\f$; quiet NaN when `order` is outside `1` to `7` (setting `kap[0]` to quiet NaN), when
 *         `sigma` is not negative and finite, when `lam` is not finite, or when a slack \f$a_\pm\f$ is not
 *         positive (no basin; filling `kap[0..order]` with quiet NaN).
 * \see gaussian_laplace_cumulants(), dawson(), \ref gaussian_laplace
 */
LAPLACE_HD double gaussian_laplace_basin_cumulants(int order, double m, double sigma, double lam, double* kap) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const int n = order < 1 || order > 7 ? 0 : order;
  const double s = -1.0 / sigma;
  const double ap = lam + s * m, am = lam - s * m;
  if (n == 0 || !(sigma < 0.0) || !Kokkos::isfinite(sigma) || !(ap > 0.0) || !(am > 0.0) || !Kokkos::isfinite(lam)) {
    for (int r = 0; r <= n; ++r) kap[r] = nan;
    return nan;
  }
  const double c = 1.0 / Kokkos::sqrt(2.0 * s), xp = ap * c, xm = am * c;
  double dp[8], dm[8];
  dp[0] = dawson(xp), dm[0] = dawson(xm);
  dp[1] = dawson_d1(xp), dm[1] = dawson_d1(xm);
  dp[2] = dawson_d2(xp), dm[2] = dawson_d2(xm);
  dp[3] = dawson_d3(xp), dm[3] = dawson_d3(xm);
  dp[4] = dawson_d4(xp), dm[4] = dawson_d4(xm);
  dp[5] = dawson_d5(xp), dm[5] = dawson_d5(xm);
  dp[6] = dawson_d6(xp), dm[6] = dawson_d6(xm);
  // ponytail: Daw^(7) by the ODE (one cancellation of order x^2 eps); a dawson_d7 if large x ever matters here
  dp[7] = -2.0 * xp * dp[6] - 12.0 * dp[5], dm[7] = -2.0 * xm * dm[6] - 12.0 * dm[5];
  const double G = dp[0] + dm[0];
  const double h = Kokkos::sqrt(0.5 * s);  // dx_+/dm
  double g[8], l[8];
  double hr = 1.0;
  for (int r = 1; r <= n; ++r) {
    hr *= h;
    g[r] = hr * (dp[r] + ((r & 1) ? -dm[r] : dm[r])) / G;
  }
  for (int r = 1; r <= n; ++r) {
    double v = g[r], binom = 1.0;  // C(r - 1, k - 1), k = 1 ...
    for (int k = 1; k < r; ++k) {
      v -= binom * l[k] * g[r - k];
      binom = binom * (r - k) / k;
    }
    l[r] = v;
  }
  kap[0] = 0.0;
  kap[1] = m + sigma * (s * m + l[1]);
  if (n >= 2) kap[2] = sigma + sigma * sigma * (s + l[2]);
  double sr = sigma * sigma;
  for (int r = 3; r <= n; ++r) {
    sr *= sigma;
    kap[r] = sr * l[r];
  }
  return 0.5 * s * m * m + log(G) - 0.5 * log(std::numbers::pi);
}

}  // namespace laplace::math
