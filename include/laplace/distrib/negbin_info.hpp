// The expected information of the negative binomial in a shape r > 0 and a mean m > 0, and its
// partial derivatives to order 4 (laplace::distrib::detail_negbin). Both families of the library
// are this mass (negbin_core.hpp): negbin2 at (r, m) = (theta, mu), negbin1 at (mu / theta, mu).
//
// With x = m / r, the information has two closed blocks and one series,
//
//   I_mm = r / (m (m + r)),   I_mr = 0,
//   I_rr = psi_1(r) - E psi_1(Y + r) - m / (r (r + m)) = sum_(k >= 0) P(Y > k) / (r + k)^2 - m / (r (r + m)).
//
// The two terms of I_rr are of the size of m / r^2 while I_rr is of the size of m^2 / (2 r^4) near
// the Poisson limit (x -> 0), so any form that adds them loses a factor of 2 r^2 / m; the generic
// sum over the support loses it, and is also slow where the spread is large. I_rr is taken here
// from one of two forms, each free of that cancellation on its own side of x = shape_info_cut:
//
//   x <= 1/2, the series in x (exact; Newton's forward series of psi_1(Y + r) in Y, with the
//   factorial moments E C(Y, j) = (r)_j x^j / j! of the negative binomial and
//   Delta^j psi_1(r) = (-1)^j B(r, j) (psi(r + j) - psi(r)); the j = 1 term cancels the closed one
//   exactly):
//
//     I_rr = sum_(j >= 2) (-x)^j A_j / (j r),   A_j = sum_(i=1)^(j-1) i / (r + i),
//
//   whose terms alternate with a ratio near x, so that at most about 55 are needed at x = 1/2;
//
//   x > 1/2, the integral
//
//     I_rr = int_0^inf e^(-rt) B(t) dt,   B = (t - u)/u (1 - P) - (P - e^(-mt)),
//     u = 1 - e^(-t),  z = x u,  P = (1 + z)^(-r),  P - e^(-mt) = e^(-mt) expm1(D),
//     D = m (t - u) + r (z - log1p(z)),
//
//   from psi_1(z) = int t e^(-zt) / (1 - e^(-t)) dt, the probability generating function
//   E s^Y = (1 + x (1 - s))^(-r) at s = e^(-t), and m / (r (r + m)) = int e^(-rt) (1 - e^(-mt)) dt.
//   D is a sum of two terms of one sign; t - u and z - log1p(z) are taken by their series where
//   small. At x << 1 the two parts of B still cancel by about 1/x, which is why the series takes
//   that side.
//
// The derivatives. On the series side every term is differentiated in closed form:
//
//   d^(p+q) I_rr / dm^p dr^q = (-1)^q / (m^p r^(q+1)) sum_(j >= max(2, p)) (-x)^j (j-1)!/(j-p)!
//                              * sum_(s=0)^q C(q, s) (j+1)_(q-s) s! A_(j,s),
//   A_(j,s) = sum_(i=1)^(j-1) i/(r+i) (r/(r+i))^s,   (j)_n = j (j+1) ... (j+n-1), (j-1)!/(j-p)! = 1/j at p = 0,
//
// with A_(j,s) running sums of terms of one sign. On the integral side the integrand is
// differentiated under the sign. With Q = e^(-rt) P = e^(-(r+m)t) e^D, beta_(p,q) the complete Bell
// polynomials of the partials of D (beta_(0,0) = 1) and
// S'_(p,q) = sum_((p',q') != (0,0), p' <= p, q' <= q) C(p,p') C(q,q') (-t)^(p+q-p'-q') beta_(p',q'),
//
//   d^(p+q) f / dm^p dr^q = (-t)^(p+q) e^(-rt) B - (t/u) e^(-rt) P S'_(0,q)                       (p = 0),
//                          = -(-t)^(p+q) e^(-(r+m)t) expm1(D + log(t/u)) - (t/u) e^(-rt) P S'_(p,q)  (p >= 1),
//
// where the leading term of S, (-t)^(p+q), has been taken out and joined to the other terms of
// f = (t-u)/u e^(-rt) - (t/u) Q + e^(-(r+m)t) by expm1. That joined form is used at every t in the
// pure r direction (p = 0), where the rest S' holds only terms of the size of g(z)/t against the
// leading one, and for p >= 1 wherever |D + log(t/u)| < 1/2; elsewhere (t away from 0, where D_m
// approaches t and S' would cancel against the leading term) f is differentiated as written, through
// the Bell polynomials of phi = D - (r+m) t, whose first partials phi_m = -u/(1+z) and
// phi_r = -t - g(z) are single-signed. The partials of D = m (t - u) + r psi1(m u / r) are single
// rational terms, u^p r^(1-p-q) R_pq(z) (shape_info_rpsi1_partial): composing them by the product
// rule instead loses a factor of z (measured: 2e4 eps at mu / theta = 1e6).
//
// The forms are derived and checked against SymPy in tools/reference/distrib_negbin_info_forms.py,
// and the references, from the definition, are written by tools/reference/distrib_negbin_info.py.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/negbin_core.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/quadrature.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib {

namespace detail_negbin {

// the cut between the series in x = m / r and the integral (x <= cut: the series)
inline constexpr double shape_info_cut = 0.5;

// e^d - 1 - d without cancellation, d^2 sum_(n >= 0) d^n / (n + 2)! below |d| = 1/2
LAPLACE_HD_FORCEINLINE double info_expm1mx(double d) {
  if (Kokkos::fabs(d) <= 0.5) {
    double s = 0.0, p = 0.5 * d * d;
    for (int n = 2; n < 30; ++n) {
      s += p;
      p *= d / (n + 1);
      if (Kokkos::fabs(p) < 0x1p-60 * Kokkos::fabs(s)) break;
    }
    return s;
  }
  return Kokkos::expm1(d) - d;
}

// (j)_n, the rising factorial
LAPLACE_HD_FORCEINLINE double rising_of(double j, int n) {
  double f = 1.0;
  for (int i = 0; i < n; ++i) f *= j + i;
  return f;
}

// d^K I_rr / dm^(K-q) dr^q, q = 0..K, by the series in x = m / r (x <= shape_info_cut)
template <int K>
LAPLACE_HD void shape_info_series_dk(double r, double m, double* out) {
  const double x = m / r;
  double A[K + 1] = {};  // A_(j,s), s = 0..K, at the current j
  double sum[K + 1] = {};
  double xp = 1.0;  // (-x)^j
  int quiet = 0;
  for (int j = 1; j < 4000; ++j) {
    xp *= -x;
    if (j >= 2) {
      const double i = j - 1;  // the term i = j - 1 enters A_(j, s)
      const double w = r / (r + i);
      double ws = 1.0;
      for (int s = 0; s <= K; ++s, ws *= w) A[s] += i / (r + i) * ws;
      double largest = 0.0, total = 0.0;
      for (int q = 0; q <= K; ++q) {
        const int p = K - q;
        if (j < p) continue;
        double fall = 1.0 / j;  // (j-1)! / (j-p)!
        for (int k = 1; k < p; ++k) fall *= (j - k);
        if (p >= 1) fall *= j;
        double c = 0.0;
        for (int s = 0; s <= q; ++s)
          c += binom(q, s) * rising_of(j + 1.0, q - s) * factorial_of(s) * A[s];
        const double t = xp * fall * c;
        sum[q] += t;
        largest = Kokkos::fmax(largest, Kokkos::fabs(t));
        total = Kokkos::fmax(total, Kokkos::fabs(sum[q]));
      }
      // stop after three successive terms below 2^-60 of the sums, past the order
      quiet = (j > K + 2 && largest <= 0x1p-60 * total) ? quiet + 1 : 0;
      if (quiet >= 3) break;
    }
  }
  for (int q = 0; q <= K; ++q) {
    const int p = K - q;
    double scale = ((q % 2) ? -1.0 : 1.0) / r;
    for (int k = 0; k < p; ++k) scale /= m;
    for (int k = 0; k < q; ++k) scale /= r;
    out[q] = scale * sum[q];
  }
}

// g(z) = log1p(z) - z / (1 + z) = sum_(n >= 2) (-1)^n (n - 1) z^n / n, by its series below 1/8
LAPLACE_HD_FORCEINLINE double info_gfun(double z) {
  if (Kokkos::fabs(z) >= 0.125) return Kokkos::log1p(z) - z / (1.0 + z);
  double p = z * z, s = 0.0;
  for (int n = 2; n <= 60; ++n, p *= -z) {
    const double t = p * (n - 1) / n;
    s += t;
    if (Kokkos::fabs(t) <= 0x1p-56 * Kokkos::fabs(s)) break;
  }
  return s;
}

// R_pq(z) with d^(p+q) [r psi1(m u / r)] / dm^p dr^q = u^p r^(1-p-q) R_pq(z), z = m u / r, for
// 1 <= p + q <= 4 (SymPy, tools/reference/distrib_negbin_info_forms.py): single rational terms whose
// numerators vanish only where the partial does. gz = g(z) = log1p(z) - z / (1 + z) is R_01 up to sign.
LAPLACE_HD_FORCEINLINE double shape_info_rpsi1_partial(int p, int q, double z, double gz) {
  const double w = 1.0 / (1.0 + z), w2 = w * w, w3 = w2 * w, w4 = w3 * w;
  switch (p * 10 + q) {
    case 10: return z * w;
    case 1: return -gz;
    case 20: return w2;
    case 11: return -z * w2;
    case 2: return z * z * w2;
    case 30: return -2.0 * w3;
    case 21: return (z - 1.0) * w3;
    case 12: return 2.0 * z * w3;
    case 3: return -z * z * (z + 3.0) * w3;
    case 40: return 6.0 * w4;
    case 31: return -2.0 * (z - 2.0) * w4;
    case 22: return -2.0 * (2.0 * z - 1.0) * w4;
    case 13: return -6.0 * z * w4;
    default: return 2.0 * z * z * (z * z + 4.0 * z + 6.0) * w4;  // (0, 4)
  }
}

// the integrands of d^K I_rr / dm^(K-q) dr^q at t, q = 0..K, written to out[0..K]: everything but
// the last combination is shared by the components of the order
template <int K>
LAPLACE_HD void shape_info_integrands(double r, double m, double t, double* out) {
  if (!(t > 0.0)) {
    for (int q = 0; q <= K; ++q) out[q] = 0.0;
    return;
  }
  const double x = m / r;
  const double u = -Kokkos::expm1(-t), tu = info_expm1mx(-t);  // u = 1 - e^-t, t - u
  const double z = x * u;
  const double lp = -r * Kokkos::log1p(z);  // log P
  const double D = m * tu + r * psi1(z);
  const double ert = math::exp(-r * t);
  const double P = math::exp(lp);
  const double emt = math::exp(-m * t);
  const double E = D + Kokkos::log1p(tu / u);  // D + log(t/u)
  const bool near = Kokkos::fabs(E) < 0.5;
  double mt = 1.0;  // (-t)^K
  for (int k = 0; k < K; ++k) mt *= -t;
  // B = (t-u)/u (1 - P) - (P - e^-mt), with P - e^-mt by expm1 where the two are close
  const double PmE = Kokkos::fabs(D) < 0.5 ? emt * Kokkos::expm1(D) : P - emt;
  const double leadB = mt * ert * (tu / u * (-Kokkos::expm1(lp)) - PmE);
  if constexpr (K == 0) {
    out[0] = leadB;
  } else {
    // e^(-(r+m)t) - (t/u) e^(-rt) P = -e^(-(r+m)t) expm1(D + log(t/u)), near t = 0
    const double leadE = -mt * ert * emt * Kokkos::expm1(E);
    // the partials of D = m (t - u) + r psi1(z), z = m u / r: those of r psi1(z) are
    // u^p r^(1-p-q) R_pq(z) with R_pq rational (shape_info_rpsi1_partial), single terms
    double Dp[pair_count(K)];
    const double gz = info_gfun(z);
    for (int a = 0; a <= K; ++a)
      for (int b = 0; a + b <= K; ++b) {
        double s = 1.0;
        for (int k = 0; k < a; ++k) s *= u;
        for (int k = 1; k < a + b; ++k) s /= r;
        Dp[pair_index(a, b)] = (a + b == 0) ? 0.0 : s * shape_info_rpsi1_partial(a, b, z, gz);
      }
    double ones[K + 1], beta[pair_count(K)];
    for (int k = 0; k <= K; ++k) ones[k] = 1.0;
    // the joined form: the leading (-t)^K of the Bell polynomial of phi = D - (r + m) t is joined to
    // the other terms of f (by B in the pure r direction, at every t; by expm1 near t = 0 otherwise),
    // and only the rest, S', is added. In the pure r direction D_r^(k) = (-r log1p z)_r^(k), so S'
    // holds only terms of the size of g(z) / t against the leading one, at every t.
    Dp[pair_index(1, 0)] += tu;
    pair_compose<K>(ones, Dp, beta);
    for (int q = 0; q <= K; ++q) {
      const int p = K - q;
      if (p > 0 && !near) continue;
      double Sp = 0.0;
      for (int a = 0; a <= p; ++a)
        for (int b = 0; b <= q; ++b) {
          if (a + b == 0) continue;
          double tk = 1.0;
          for (int k = 0; k < K - a - b; ++k) tk *= -t;
          Sp += binom(p, a) * binom(q, b) * tk * beta[pair_index(a, b)];
        }
      out[q] = (p == 0 ? leadB : leadE) - t / u * ert * P * Sp;
    }
    if (!near) {
      // away from t = 0, where D is not small: f = (t-u)/u e^(-rt) - (t/u) e^(-rt) P + e^(-(r+m)t) with
      // e^(-rt) P = e^phi differentiated through the Bell polynomials of phi, whose first partials
      // phi_m = -u/(1 + z) and phi_r = -t - g(z) are single-signed (D_m - t written out)
      Dp[pair_index(1, 0)] = -u / (1.0 + z);
      Dp[pair_index(0, 1)] = -t - gz;
      pair_compose<K>(ones, Dp, beta);
      for (int q = 0; q < K; ++q) out[q] = -t / u * ert * P * beta[pair_index(K - q, q)] + mt * ert * emt;
    }
  }
}

// the integrand of d^K I_rr / dm^(K-q) dr^q at t, for one q
template <int K>
LAPLACE_HD double shape_info_integrand(double r, double m, double t, int q) {
  double out[K + 1];
  shape_info_integrands<K>(r, m, t, out);
  return out[q];
}

// d^K I_rr / dm^(K-q) dr^q, q = 0..K, by the integral (x > shape_info_cut); NaN where the
// quadrature does not converge
// the stopping test of the double-exponential rule: successive levels within 1e-12 of the integral
// of |f| (the default 1e-9 stopped one level early at mu / theta = 1e6: 64 eps against 1.4)
inline constexpr double shape_info_quad_stop = 1e-12;

template <int K>
LAPLACE_HD void shape_info_integral_dk(double r, double m, double* out) {
  math::quad::de_quad_options o;
  o.stop = shape_info_quad_stop;
  for (int q = 0; q <= K; ++q) {
    const auto f = [=](double t) { return shape_info_integrand<K>(r, m, t, q); };
    const auto res = math::quad::exp_sinh_quad(f, 0.0, 1.0 / r, o);
    out[q] = res.converged ? res.value : math::detail::quiet_nan();
  }
}

// d^K I_mm / dm^(K-q) dr^q, q = 0..K, with I_mm = r / (m (m + r)) = 1/m - 1/(m + r): with a derivative
// in r only -1/(m + r) is left, a single term; the pure derivatives in m are
// (-1)^K K! m^-(K+1) (1 - rho^(K+1)), rho = m / (m + r), with 1 - rho^n = sum_(k<n) (r/(m+r)) rho^k
// built by terms of one sign, so that m^-(K+1) - (m + r)^-(K+1) is never formed
template <int K>
LAPLACE_HD void shape_info_mm_dk(double r, double m, double* out) {
  const double L = m + r, rho = m / L;
  double fk = factorial_of(K), Lk = L, mk = m;
  for (int k = 0; k < K; ++k) Lk *= L, mk *= m;
  const double sgn = (K % 2) ? -1.0 : 1.0;
  for (int q = 1; q <= K; ++q) out[q] = -sgn * fk / Lk;
  double E = 0.0, rp = 1.0;
  for (int k = 0; k <= K; ++k, rp *= rho) E += (r / L) * rp;
  out[0] = sgn * fk * E / mk;
}

// d^K I_rr / dm^(K-q) dr^q, q = 0..K, by the side of shape_info_cut that x = m / r is on
template <int K>
LAPLACE_HD void shape_info_dk(double r, double m, double* out) {
  if (m <= shape_info_cut * r) shape_info_series_dk<K>(r, m, out);
  else shape_info_integral_dk<K>(r, m, out);
}

}  // namespace detail_negbin

}  // namespace laplace::distrib
