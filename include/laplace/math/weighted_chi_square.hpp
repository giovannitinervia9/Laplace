// Distribution function of a sum of independent chi-square variables with positive weights,
//
//     Q = sum_j w_j X_j,   X_j ~ chi-square with nu_j degrees of freedom, w_j > 0,
//
// with both tails and their logarithms. Write K(s) = -sum_j (nu_j / 2) log(1 - 2 w_j s) for the logarithm of
// E exp(s Q), which is analytic outside the cut s >= sigma, sigma = 1 / (2 max w). Then
//
//     P(Q > q)  =  (1 / 2 pi i) int exp(K(s) - s q) / s ds,       path between 0 and sigma,
//     P(Q <= q) = -(1 / 2 pi i) int exp(K(s) - s q) / s ds,       path to the left of 0.
//
// Each path crosses the real axis at the saddle point s0 of the whole integrand, the minimum of its modulus on
// that piece of the axis, and is then a branch of a hyperbola that opens to the right around the singularities,
// with its focus at the first of them (sigma, or 0):
//
//     s(t) = s0 + mu (sin(phi) (cosh t - 1) + i cos(phi) sinh t),   mu = |tip - s0| / (1 - sin phi).
//
// On it the integrand decreases like exp(-q mu sin(phi) cosh t), and the singularities stay away from the path
// on the scale of t whatever the ratios of the weights, so the trapezoidal rule converges geometrically. The
// value at s0 is a factor of the integral: a tail of any size keeps its relative accuracy.
// Why not Ruben's series or Imhof's integral: docs/numerics.md.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/incomplete_gamma.hpp>

namespace laplace::math {

/**
 * \ingroup weighted_chi_square
 * \brief Both tails of a weighted sum of chi-square variables, returned by weighted_chi_square_cdf().
 *
 * Holds `cdf` (\f$P(Q \le q)\f$), `ccdf` (\f$P(Q > q)\f$), their logarithms `log_cdf` and `log_ccdf`, and `converged`,
 * which is false when the arguments are outside the domain or the integral did not reach its tolerance.
 */
struct weighted_chi_square_probabilities {
  double cdf, ccdf;
  double log_cdf, log_ccdf;
  bool converged;
};

namespace detail_weighted_chi_square {

// constants of the method, measured in docs/numerics.md
struct contour_options {
  double phi = 0.8;         // angle of the hyperbola
  double tolerance = 1e-9;  // relative change at the last halving of the step; the error left is far below it
  int max_halvings = 12;
};

struct log_tail {
  double value;    // logarithm of the tail probability
  bool converged;
  int points;      // evaluations of the integrand
};

// log P(Q > x top) (Upper) or log P(Q <= x top), top the largest weight
template <bool Upper>
LAPLACE_HD log_tail contour_tail(double x, const double* weight, const double* df, int m, double top,
                                 const contour_options& o = {}) {
  // the saddle point, by bisection: s0 and its distance d0 from the tip of the singularities, each without
  // cancellation. Three digits are enough, because any point near the saddle gives a good path.
  double s0 = 0.0, d0 = 0.0;
  if constexpr (Upper) {  // sum_j nu_j w_j / (1 - 2 w_j s) = x + 1 / s, 0 < s < 1/2, in the logit of 2 s
    double lo = -700.0, hi = 700.0;
    for (int it = 0; it < 24; ++it) {
      const double z = 0.5 * (lo + hi);
      s0 = 0.5 / (1.0 + Kokkos::exp(-z));
      d0 = 0.5 / (1.0 + Kokkos::exp(z));
      double g = -1.0 / s0 - x;
      for (int j = 0; j < m; ++j) {
        const double w = weight[j] / top;
        g += df[j] * w / ((1.0 - w) + 2.0 * w * d0);
      }
      (g > 0.0 ? hi : lo) = z;
    }
  } else {  // sum_j nu_j w_j / (1 + 2 w_j d) + 1 / d = x, d = -s between 1 / x and (1 + sum_j nu_j / 2) / x
    double n = 0.0;
    for (int j = 0; j < m; ++j) n += df[j];
    double lo = 0.0, hi = Kokkos::log1p(0.5 * n);
    for (int it = 0; it < 24; ++it) {
      const double z = 0.5 * (lo + hi);
      d0 = Kokkos::exp(z) / x;
      double g = 1.0 / d0 - x;
      for (int j = 0; j < m; ++j) {
        const double w = weight[j] / top;
        g += df[j] * w / (1.0 + 2.0 * w * d0);
      }
      (g > 0.0 ? lo : hi) = z;
    }
    s0 = -d0;
  }

  const double sn = Kokkos::sin(o.phi), cs = Kokkos::cos(o.phi), mu = d0 / (1.0 - sn);
  // real and imaginary part of K(s0 + a + i b) - x (s0 + a)
  const auto exponent = [&](double a, double b, double& re, double& im) {
    const double s = s0 + a;
    re = -s * x;
    im = -b * x;
    for (int j = 0; j < m; ++j) {
      const double w = weight[j] / top;
      const double u = -2.0 * w * s, v = -2.0 * w * b;  // 1 + u + i v = 1 - 2 w s
      double r = 1.0 + u, l;
      if (u * u < 0.25 && v * v < 0.25) {
        l = 0.5 * Kokkos::log1p(2.0 * u + u * u + v * v);
      } else {
        if constexpr (Upper) r = (1.0 - w) + 2.0 * w * (d0 - a);
        l = Kokkos::log(Kokkos::hypot(r, v));
      }
      re -= 0.5 * df[j] * l;
      im -= 0.5 * df[j] * Kokkos::atan2(v, r);
    }
  };
  double base, unused;
  exponent(0.0, 0.0, base, unused);
  // the integrand in t over exp(base): its imaginary part is what the symmetry of the path leaves; size = modulus
  const auto integrand = [&](double t, double& size) {
    const double sh = Kokkos::sinh(t), ch = Kokkos::cosh(t), half = Kokkos::sinh(0.5 * t);
    const double a = mu * sn * 2.0 * half * half, b = mu * cs * sh;
    double re, im;
    exponent(a, b, re, im);
    // (ds/dt) / s, divided through by mu so that nothing overflows
    const double p = (s0 + a) / mu, q = b / mu, dp = sn * sh, dq = cs * ch, n2 = p * p + q * q;
    const double fr = (dp * p + dq * q) / n2, fi = (dq * p - dp * q) / n2;
    const double e = Kokkos::exp(re - base);
    size = e * Kokkos::hypot(fr, fi);
    return e * (fr * Kokkos::sin(im) + fi * Kokkos::cos(im));
  };

  // first step: the width of the integrand at s0, from the second derivative of its logarithm
  double curvature = (mu / s0) * (mu / s0);
  for (int j = 0; j < m; ++j) {
    const double w = weight[j] / top, r = Upper ? (1.0 - w) + 2.0 * w * d0 : 1.0 + 2.0 * w * d0;
    curvature += 2.0 * df[j] * (w * mu / r) * (w * mu / r);
  }
  double h = Kokkos::fmin(0.5, 1.0 / (Kokkos::sqrt(curvature) * cs)), peak = 0.0;
  double sum = 0.5 * integrand(0.0, peak);
  int points = 1;
  const auto add = [&](double start, double step) {
    for (double t = start;; t += step) {
      double size;
      const double f = integrand(t, size);
      sum += f;
      ++points;
      if (!(size > 1e-18 * Kokkos::fabs(peak))) return;  // also ends on NaN
    }
  };
  add(h, h);
  double old = sum * h;
  bool converged = false;
  for (int k = 0; k < o.max_halvings && !converged; ++k) {
    add(0.5 * h, h);
    h *= 0.5;
    const double now = sum * h;
    converged = Kokkos::fabs(now - old) <= o.tolerance * Kokkos::fabs(now);
    old = now;
  }
  constexpr double pi = 3.14159265358979323846;
  return {base + Kokkos::log((Upper ? old : -old) / pi), converged, points};
}

}  // namespace detail_weighted_chi_square

/**
 * \ingroup weighted_chi_square
 * \brief Distribution function of \f$Q = \sum_j w_j X_j\f$, with \f$X_j\f$ independent chi-square variables, in both tails.
 *
 * \param q Point \f$q\f$ at which the probabilities are evaluated.
 * \param weight The \f$m\f$ weights \f$w_j > 0\f$.
 * \param df The \f$m\f$ degrees of freedom \f$\nu_j > 0\f$, not necessarily whole.
 * \param m Number of terms, at least 1.
 * \return A weighted_chi_square_probabilities with \f$P(Q \le q)\f$, \f$P(Q > q)\f$ and their logarithms.
 *
 * \par Special values
 * \f$(0, 1, -\infty, 0)\f$ for \f$q \le 0\f$ and \f$(1, 0, 0, -\infty)\f$ for \f$q = +\infty\f$. NaN in the four values, with `converged`
 * false, when an argument is NaN, \f$m < 1\f$, a weight or its degrees of freedom are not positive and finite, or
 * \f$q\f$ or a weight, divided by the largest weight, is outside \f$[10^{-290}, 10^{290}]\f$.
 *
 * \par Measured accuracy
 * At most 11.4 ulp on the logarithm of the smaller probability, over 617 references computed with mpmath (CPU).
 *
 * \see weighted_chi_square, own::gamma_inc()
 */
LAPLACE_HD weighted_chi_square_probabilities weighted_chi_square_cdf(double q, const double* weight, const double* df,
                                                                     int m) {
  using namespace detail_weighted_chi_square;
  const double nan = detail::quiet_nan(), inf = detail::pos_inf();
  const weighted_chi_square_probabilities invalid{nan, nan, nan, nan, false};
  double top = 0.0;
  bool ok = m >= 1 && q == q;
  for (int j = 0; j < m; ++j) {
    ok = ok && weight[j] > 0.0 && weight[j] < inf && df[j] > 0.0 && df[j] < inf;
    top = Kokkos::fmax(top, weight[j]);
  }
  if (!ok) return invalid;
  if (q <= 0.0) return {0.0, 1.0, -inf, 0.0, true};
  if (q == inf) return {1.0, 0.0, 0.0, -inf, true};
  const double x = q / top;
  double mean = 0.0, n = 0.0;
  bool equal = true;
  for (int j = 0; j < m; ++j) {
    const double w = weight[j] / top;
    ok = ok && w >= 1e-290;
    equal = equal && w == 1.0;
    mean += w * df[j];
    n += df[j];
  }
  if (!ok || !(x >= 1e-290 && x <= 1e290)) return invalid;
  if (equal) {  // a chi-square variable times its weight
    const own::gamma_inc_result g = own::gamma_inc(0.5 * n, 0.5 * x);
    return {g.p, g.q, g.log_p, g.log_q, true};
  }
  // the tail that is probably the smaller one; the other is its complement, or, when the guess was wrong, the
  // smaller one is computed in its place
  bool upper = x > mean;
  log_tail tail = upper ? contour_tail<true>(x, weight, df, m, top) : contour_tail<false>(x, weight, df, m, top);
  if (tail.value > -0.69314718055994531) {
    upper = !upper;
    tail = upper ? contour_tail<true>(x, weight, df, m, top) : contour_tail<false>(x, weight, df, m, top);
  }
  const double p = Kokkos::exp(tail.value), log_other = Kokkos::log1p(-p);
  if (upper) return {1.0 - p, p, log_other, tail.value, tail.converged};
  return {p, 1.0 - p, tail.value, log_other, tail.converged};
}

}  // namespace laplace::math
